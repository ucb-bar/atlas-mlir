#!/usr/bin/env python3
"""Compare native host callbacks on compiled images using the Rust NPU model.

Device cycles exclude host copies and launch overhead. This is a development
microbenchmark, not a TL100 performance measurement or full-model qualification.
"""

import argparse
import ctypes
from dataclasses import asdict
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "test"), str(ROOT / "tools")]

from atlas_mlir_native import authored_application as candidate
from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane
from atlas_mlir_native.tile_abi import TileABI
from check_dma_ring import check_binary
from merlin.contracts import load_design
from rust_model import Application, execute as legacy_execute
from penguin_model import build_record, execute as penguin_execute


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def revision(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args])
    return {"commit": git("rev-parse", "HEAD").decode().strip(),
            "tracked_diff_sha256": sha256(git("diff", "HEAD")).hexdigest()}


def baseline_module(ref, out):
    path = "python/atlas_mlir_native/authored_application.py"
    contents = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"])
    saved = out / "baseline.py"
    saved.write_bytes(contents)
    spec = importlib.util.spec_from_file_location("atlas_mlir_native._read_baseline", saved)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, digest(saved)


def tile_ir(panels, seeded):
    fp8, bf16 = "tensor<32x32xf8E4M3FN>", "tensor<32x32xbf16>"
    arguments = [f"%{role}{i}: {fp8}" for i in range(panels) for role in ("a", "w")]
    if seeded:
        arguments.append(f"%seed: {bf16}")
    ops, previous = [], "%seed" if seeded else None
    for i in range(panels):
        operands = f"%a{i}, %w{i}" + (f", {previous}" if previous else "")
        types = f"{fp8}, {fp8}" + (f", {bf16}" if previous else "")
        ops.append(f'    %r{i} = "atlas_tile.mxu1_matmul"({operands}) : ({types}) -> {bf16}')
        previous = f"%r{i}"
    return (f"module {{\n  func.func @forward({', '.join(arguments)}) -> {bf16} {{\n"
            + "\n".join(ops) + f"\n    return {previous} : {bf16}\n  }}\n}}\n")


def segments(geometry, k, limit):
    """A smaller legal K group is a diagnostic control, never a larger ABI window."""
    remaining = (k + geometry.tile_k - 1) // geometry.tile_k
    seeded = False
    while remaining:
        capacity = (geometry.input_slots - int(seeded)) // 2
        panels = min(remaining, capacity, limit if limit is not None else capacity)
        if panels < 1:
            raise ValueError("ABI cannot hold an ordered K32 continuation")
        yield panels, seeded
        remaining -= panels
        seeded = True


def compile_tiles(geometry, selected_segments, binaries, out, pipeline):
    keys = list(dict.fromkeys(selected_segments))
    images, ports = [], []
    for panels, seeded in keys:
        work = out / f"panels-{panels}-seed-{int(seeded)}"
        work.mkdir(parents=True)
        source = work / "tile.mlir"
        source.write_text(tile_ir(panels, seeded))
        virtual, machine = work / "virtual.mlir", work / "machine.mlir"
        abi_path = work / "abi.json"
        subprocess.run([binaries / "atlas-opt", source,
                        f"--lower-atlas-tile-to-virtual=abi-report={abi_path} window-base={geometry.input_base}",
                        "--reuse-atlas-immutable-weights", "-o", virtual], check=True)
        subprocess.run([binaries / "atlas-opt", virtual, f"--{pipeline}", "-o", machine], check=True)
        words = subprocess.check_output([binaries / "atlas-emit", machine], text=True).splitlines()
        image = b"".join(int(word, 16).to_bytes(4, "little") for word in words)
        if not image or len(image) > geometry.imem_bytes or check_binary(image)["status"] != "PASS":
            raise ValueError("image failed IMEM or DMA-ring validation")
        (work / "program.bin").write_bytes(image)
        abi = json.loads(abi_path.read_text())
        abi["geometry"] = asdict(geometry)
        abi_path.write_text(json.dumps(abi, indent=2) + "\n")
        images.append(image)
        ports.append(candidate._tile_ports(abi, geometry, panels, seeded))
    return keys, images, ports


def package(module, geometry, shape, keys, selected_segments, images, ports, out, *, groups=1):
    m, n, k = shape
    selected = [keys.index(segment) for segment in selected_segments]
    header = (ROOT / "runtime/atlas_host.h").read_text()
    header = header.replace('#include "atlas_host_layout.h"',
                            (ROOT / "runtime/atlas_host_layout.h").read_text())
    header += """
typedef struct { int unused; } profile_context;
int profile_bind(profile_context *, atlas_host *, atlas_tile_memory_io, size_t);
int profile_run(profile_context *, const void *const *, void *const *);
"""
    runtime = (ROOT / "runtime/atlas_host.c").read_text().replace(
        '#include "atlas_host.h"', '#include "profile_combined.h"')
    source = runtime + module._tile_source(geometry, images, ports)
    source += module._attention(geometry, (1, m, n, k, 0), selected, [key[0] for key in keys],
                                "contract", **({"groups": groups} if groups != 1 else {}))
    source += """
static atlas_authored_context current;
int profile_bind(profile_context *unused, atlas_host *host, atlas_tile_memory_io io, size_t polls) {
  (void)unused;
  memset(&current, 0xa5, sizeof(current));
  current.host = host; current.io = io; current.polls = polls;
  return 0;
}
int profile_run(profile_context *unused, const void *const *inputs, void *const *outputs) {
  (void)unused;
  return contract(&current, inputs, outputs);
}
"""
    combined = out / "combined"
    combined.mkdir(parents=True)
    (combined / "profile_combined.c").write_text(source)
    (combined / "profile_combined.h").write_text(header)


def oracle(lhs, rhs):
    m, k = lhs.shape
    n = len(rhs)
    lhs, rhs = [np.pad(x, ((0, 0), (0, (-k) % 32))).reshape(len(x), -1, 32).tolist()
                for x in (lhs, rhs)]
    words = np.zeros((m, n), np.uint16)
    for row, left in enumerate(lhs):
        for col, right in enumerate(rhs):
            word = 0
            for a, w in zip(left, right, strict=True):
                word = mxu1_cap448_lane(a, w, word)
            words[row, col] = word
    return (words.astype(np.uint32) << 16).view(np.float32)


def measure(module, geometry, shape, keys, selected_segments, images, ports, lhs, rhs, expected, out, executor, *, groups=1):
    package(module, geometry, shape, keys, selected_segments, images, ports, out, groups=groups)
    base = geometry.input_base
    outputs = lambda p: [p] if isinstance(p, dict) else p
    extent = max(port["address"] + port["bytes"] for _, ports_ in ports for port in outputs(ports_)) - base
    size = (extent + 4096 + 4095) // 4096 * 4096
    app = Application(out, "profile", out / "run", base=base, size=size, executor=executor)
    exponent = ctypes.c_int32(0)
    inputs = [ctypes.create_string_buffer(lhs.tobytes()), exponent,
              ctypes.create_string_buffer(rhs.tobytes()), exponent]
    # Sentinels around the caller-owned logical output detect out-of-bounds writes.
    output = np.full(expected.size + 2, 0x4f123456, np.uint32)
    view = output[1:-1].view(np.float32).reshape(expected.shape)
    buffer = (ctypes.c_float * expected.size).from_address(view.ctypes.data)
    app.invoke(inputs, [buffer])
    if not np.array_equal(view.view(np.uint32), expected.view(np.uint32)):
        raise ValueError("Rust-backed callback differs from independent ordered-K32 oracle")
    if output[0] != 0x4f123456 or output[-1] != 0x4f123456:
        raise ValueError("logical output guard was overwritten")
    image_ports = {sha256(image).hexdigest(): port for image, (_, port) in zip(images, ports, strict=True)}
    for index in range(len(app.stats)):
        launch = out / "run" / f"launch-{index}"
        bundle = json.loads((launch / "program.json").read_text())
        image = b"".join(word.to_bytes(4, "little") for word in bundle["words"])
        returned = outputs(image_ports[sha256(image).hexdigest()])
        before = (launch / "input.bin").read_bytes()
        after = b"".join((launch / "state" / f"dram_{address:016x}.bin").read_bytes()
                         for address in range(base, base + size, 4096))
        masked = bytearray(after)
        for port in returned:
            begin, end = port["address"] - base, port["address"] - base + port["bytes"]
            masked[begin:end] = before[begin:end]
        if bytes(masked) != before:
            raise ValueError("device wrote outside its declared output port")
    (out / "output.bin").write_bytes(view.tobytes())
    return {"exact": True, "output_sha256": digest(out / "output.bin"),
            "final_memory_sha256": sha256(app.memory).hexdigest(),
            "launches": len(app.stats), "device_cycles": sum(s["cycles"] for s in app.stats),
            "host_upload_bytes": app.upload_bytes, "host_download_bytes": app.download_bytes,
            "host_upload_calls": app.upload_calls, "host_download_calls": app.download_calls,
            "device_dma_read_bytes": sum(s["dram_read_bytes"] for s in app.stats),
            "device_dma_write_bytes": sum(s["dram_write_bytes"] for s in app.stats),
            "device_stats": app.stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--shape", nargs=3, type=int, metavar=("M", "N", "K"), default=(1, 32, 64))
    parser.add_argument("--design", type=Path, default=os.environ.get("MERLIN_OOT_DESIGN"))
    parser.add_argument("--native-bin", type=Path, default=os.environ.get("ATLAS_OOT_BIN_DIR"))
    parser.add_argument("--rust-model", type=Path, default=os.environ.get("ATLAS_RUST_NPU_MODEL"))
    parser.add_argument("--simulator", choices=("penguin", "legacy"), default="penguin",
                        help="Penguin adapter by default; legacy reproduces the earlier npu_model_rs checkpoint")
    parser.add_argument("--pipeline", choices=("atlas-compile-unscheduled", "atlas-compile"),
                        default="atlas-compile-unscheduled")
    parser.add_argument("--panels-per-launch", type=int,
                        help="diagnostic cap on K32 panels per image; default uses the selected ABI capacity")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.shape) < 1 or args.panels_per_launch is not None and args.panels_per_launch < 1
            or any(value is None for value in (args.design, args.native_bin, args.rust_model))):
        parser.error("positive shape, design, native binaries, and Rust model are required")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    args.native_bin, args.rust_model = args.native_bin.resolve(), args.rust_model.resolve()
    os.environ["ATLAS_RUST_NPU_MODEL"] = str(args.rust_model)
    adapter = build_record(args.rust_model) if args.simulator == "penguin" else None
    executor = penguin_execute if args.simulator == "penguin" else legacy_execute
    args.baseline_ref = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--verify", f"{args.baseline_ref}^{{commit}}"], text=True).strip()
    baseline, baseline_sha = baseline_module(args.baseline_ref, args.out)
    design = load_design(args.design)
    geometry = TileABI.selected(design, args.native_bin)
    if (geometry.tile_m, geometry.tile_n, geometry.tile_k, geometry.result_registers) != (32, 32, 32, 2):
        raise ValueError("this native MXU1 fixture requires the checked 32x32x32 column-half ABI")
    selected_segments = list(segments(geometry, args.shape[2], args.panels_per_launch))
    if args.panels_per_launch is None and selected_segments != list(geometry.segments(args.shape[2])):
        raise ValueError("profiler segmentation differs from the native deployment policy")
    keys, images, ports = compile_tiles(geometry, selected_segments, args.native_bin, args.out, args.pipeline)
    rng = np.random.default_rng(20261202)
    codes = np.array([0, 8, 30, 44, 53, 55, 56, 68, 162, 181, 184, 193], np.uint8)
    lhs, rhs = [rng.choice(codes, (rows, args.shape[2])) for rows in args.shape[:2]]
    lhs[-1, :min(7, args.shape[2])] = 0
    expected = oracle(lhs, rhs)
    np.savez(args.out / "inputs.npz", lhs=lhs, rhs=rhs)
    rows = {name: measure(module, geometry, args.shape, keys, selected_segments, images, ports,
                         lhs, rhs, expected, args.out / name, executor)
            for name, module in (("baseline", baseline), ("candidate", candidate))}
    if rows["baseline"]["final_memory_sha256"] != rows["candidate"]["final_memory_sha256"]:
        raise ValueError("host-read optimization changed complete final device memory")
    import merlin
    import m2m
    report = {"schema": "atlas.native-tile-read-profile.v1", "shape": args.shape, "pipeline": args.pipeline,
              "simulator": args.simulator,
              "panels_per_launch_limit": args.panels_per_launch, "segments": selected_segments,
              "images": [{"panels": p, "seeded": s, "sha256": sha256(image).hexdigest(), "ports": port}
                         for (p, s), image, port in zip(keys, images, ports, strict=True)],
              "scope": "Rust RTL-numerics native callback microbenchmark; device cycles exclude host work; not TL100",
              "provenance": {"atlas": revision(ROOT), "merlin": revision(Path(merlin.__file__).parent),
                             "model2mlir": revision(Path(m2m.__file__).parent), "design_sha256": design.sha256,
                             "baseline_ref": args.baseline_ref, "baseline_module_sha256": baseline_sha,
                             "candidate_module_sha256": digest(Path(candidate.__file__)),
                             "rust": revision(Path(adapter["simulator_source"]) if adapter else args.rust_model.parent),
                             "rust_binary_sha256": digest(args.rust_model), "penguin_adapter": adapter,
                             "evaluator_sha256": digest(Path(__file__)),
                             "python": sys.version,
                             "packages": {name: version(name) for name in ("torch", "xdsl", "numpy")},
                             "tools": {name: digest(args.native_bin / name) for name in ("atlas-opt", "atlas-emit")},
                             "input_sha256": digest(args.out / "inputs.npz")},
              "measurements": rows}
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"shape": args.shape, "pipeline": args.pipeline,
                      "measurements": {name: {key: val for key, val in row.items() if key != "device_stats"}
                                       for name, row in rows.items()}}, indent=2))


if __name__ == "__main__":
    main()
