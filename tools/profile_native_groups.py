#!/usr/bin/env python3
"""Measure Atlas output-tile grouping and immutable operand reuse on Penguin.

Runs device images directly. Counts modeled device cycles, DMA bytes, and
launches; does not model host costs or qualify a full-model deployment.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "test"), str(ROOT / "tools")]

from atlas_mlir_native.tile_abi import TileABI
from check_dma_ring import check_binary
from merlin.contracts import load_design
from penguin_model import build_record, execute
from profile_native_tile_reads import digest, oracle, revision


def source(groups, panels, axis):
    fp8, bf16 = "tensor<32x32xf8E4M3FN>", "tensor<32x32xbf16>"
    names = [f"s{p}" for p in range(panels)]
    names += [f"u{g}_{p}" for g in range(groups) for p in range(panels)]
    ops, returns = [], []
    for g in range(groups):
        previous = None
        for p in range(panels):
            a, w = (f"s{p}", f"u{g}_{p}") if axis == "n" else (f"u{g}_{p}", f"s{p}")
            args = f"%{a}, %{w}" + (f", %{previous}" if previous else "")
            types = f"{fp8}, {fp8}" + (f", {bf16}" if previous else "")
            previous = f"r{g}_{p}"
            ops.append(f'    %{previous} = "atlas_tile.mxu1_matmul"({args}) : ({types}) -> {bf16}')
        returns.append(f"%{previous}")
    arguments = ", ".join(f"%{name}: {fp8}" for name in names)
    types = ", ".join([bf16] * groups)
    result = bf16 if groups == 1 else f"({types})"
    return (f"module {{\n  func.func @forward({arguments}) -> {result} {{\n"
            + "\n".join(ops) + f"\n    return {', '.join(returns)} : {types}\n  }}\n}}\n")


def compile_image(groups, panels, axis, reuse, geometry, binaries, pipeline, out):
    inputs = panels * (groups + 1)
    if inputs > geometry.input_slots or groups > geometry.output_slots:
        raise ValueError("group exceeds the selected ABI capacity")
    out.mkdir(parents=True)
    (out / "tile.mlir").write_text(source(groups, panels, axis))
    commands = [
        [binaries / "atlas-opt", out / "tile.mlir",
         f"--lower-atlas-tile-to-virtual=abi-report={out / 'abi.json'} window-base={geometry.input_base}",
         "-o", out / "virtual.mlir"],
        [binaries / "atlas-opt", out / "virtual.mlir", f"--reuse-atlas-immutable-{reuse}",
         "-o", out / "reused.mlir"],
        [binaries / "atlas-opt", out / "reused.mlir", f"--{pipeline}", "-o", out / "machine.mlir"],
    ]
    for command in commands:
        subprocess.run(command, check=True, timeout=120)
    words = subprocess.check_output([binaries / "atlas-emit", out / "machine.mlir"], text=True).splitlines()
    image = b"".join(int(word, 16).to_bytes(4, "little") for word in words)
    if not image or len(image) > geometry.imem_bytes or check_binary(image)["status"] != "PASS":
        raise ValueError("grouped image failed IMEM or DMA-ring validation")
    (out / "program.bin").write_bytes(image)
    abi = json.loads((out / "abi.json").read_text())
    expected = {"schema": "atlas.oot.tile-abi.v1", "entry": "forward"}
    expected["inputs"] = [dict(index=i, address=geometry.input_base + i * geometry.result_bytes,
                                bytes=geometry.register_bytes, dtype="fp8_e4m3fn", layout="row_major")
                          for i in range(inputs)]
    expected["outputs"] = [dict(index=i, address=geometry.input_base + (inputs + i) * geometry.result_bytes,
                                 bytes=geometry.result_bytes, dtype="bf16", layout="bf16_column_halves")
                           for i in range(groups)]
    if abi != expected:
        raise ValueError("grouped ABI differs from ordered typed operands and returned tiles")
    record = {"program_sha256": digest(out / "program.bin"), "abi_sha256": digest(out / "abi.json"),
              "encoded_bytes": len(image),
              "fp8_loads_before": (out / "virtual.mlir").read_text().count('"atlas.virtual_input_fp8"'),
              "fp8_loads_after": (out / "reused.mlir").read_text().count('"atlas.virtual_input_fp8"')}
    return {"instructions": [{"word_u32": int(word, 16)} for word in words]}, abi, record


def run_image(physical, abi, shared, unique, expected, base, out):
    inputs = [operand[:, start:start + 32].copy().tobytes()
              for operand in (shared, *unique) for start in range(0, shared.shape[1], 32)]
    end = abi["outputs"][-1]["address"] - base + 2048
    memory = bytearray([0xa5]) * ((end + 4096 + 4095) // 4096 * 4096)
    for port, value in zip(abi["inputs"], inputs, strict=True):
        if len(value) != port["bytes"]:
            raise ValueError("invalid input tile length")
        start = port["address"] - base
        memory[start:start + len(value)] = value
    actual, stats = execute(physical, memory, base, out)
    wanted = bytearray(memory)
    outputs = []
    for port, value in zip(abi["outputs"], expected, strict=True):
        start = port["address"] - base
        wanted[start:start + len(value)] = value
        outputs.append(actual[start:start + port["bytes"]])
    if actual != wanted:
        raise ValueError(f"output or surrounding memory differs from independent ordered-K32 oracle: {out}")
    return outputs, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=("m", "n"), default="n")
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--panels", type=int, default=2)
    parser.add_argument("--pipeline", choices=("atlas-compile-unscheduled", "atlas-compile"),
                        default="atlas-compile-unscheduled")
    parser.add_argument("--design", type=Path, default=os.environ.get("MERLIN_OOT_DESIGN"))
    parser.add_argument("--native-bin", type=Path, default=os.environ.get("ATLAS_OOT_BIN_DIR"))
    parser.add_argument("--rust-model", type=Path, default=os.environ.get("ATLAS_RUST_NPU_MODEL"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.groups < 2 or args.panels < 1 or any(v is None for v in (args.design, args.native_bin, args.rust_model)):
        parser.error("at least two groups, positive panels, and explicit tool/design paths are required")
    out, binaries, runner = args.out.resolve(), args.native_bin.resolve(), args.rust_model.resolve()
    build = build_record(runner)
    os.environ["ATLAS_RUST_NPU_MODEL"] = str(runner)
    design = load_design(args.design)
    geometry = TileABI.selected(design, binaries)
    if (geometry.tile_m, geometry.tile_n, geometry.tile_k) != (32, 32, 32):
        raise ValueError("benchmark requires the native 32x32x32 contract")
    if (args.groups + 1) * args.panels > geometry.input_slots or args.groups > geometry.output_slots:
        parser.error("group exceeds native ABI capacity")
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261202)
    codes = np.array([0, 8, 30, 44, 53, 55, 56, 68, 162, 181, 184, 193], np.uint8)
    shared = rng.choice(codes, (32, 32 * args.panels))
    unique = [rng.choice(codes, shared.shape) for _ in range(args.groups)]
    np.savez(out / "inputs.npz", shared=shared, **{f"unique{i}": v for i, v in enumerate(unique)})
    expected = []
    for operand in unique:
        a, w = (shared, operand) if args.axis == "n" else (operand, shared)
        words = (oracle(a, w).view(np.uint32) >> 16).astype("<u2")
        expected.append(words[:, :16].copy().tobytes() + words[:, 16:].copy().tobytes())
    measurements = {}
    for name, count, reuse in (("separate", 1, "weights"), ("grouped_weights", args.groups, "weights"),
                                ("grouped_operands", args.groups, "operands")):
        folder = out / name
        physical, abi, image = compile_image(count, args.panels, args.axis, reuse, geometry,
                                             binaries, args.pipeline, folder / "image")
        results, launches = [], []
        for start in range(0, args.groups, count):
            values, stats = run_image(physical, abi, shared, unique[start:start + count],
                                      expected[start:start + count], geometry.input_base,
                                      folder / f"launch-{len(launches)}")
            results += values
            launches.append(stats)
        output = b"".join(results)
        (folder / "output.bin").write_bytes(output)
        measurements[name] = {"exact": True, "output_sha256": sha256(output).hexdigest(),
                              "launches": len(launches), "device_cycles": sum(s["cycles"] for s in launches),
                              "dma_read_bytes": sum(s["dram_read_bytes"] for s in launches),
                              "dma_write_bytes": sum(s["dram_write_bytes"] for s in launches),
                              "image": image, "runs": launches}
    if len({r["output_sha256"] for r in measurements.values()}) != 1:
        raise ValueError("grouping changed the returned tiles")
    report = {"schema": "atlas.penguin-group-profile.v1", "axis": args.axis, "groups": args.groups,
              "panels": args.panels, "pipeline": args.pipeline,
              "scope": "Atlas device-only microbenchmark; Penguin RTL numerics, static hazards, no host or TL100 claims",
              "provenance": {"atlas": revision(ROOT), "design_sha256": design.sha256,
                             "penguin": build, "evaluator_sha256": digest(Path(__file__)),
                             "oracle_sha256": digest(ROOT / "python/atlas_mlir_native/mxu1_lane.py"),
                             "tools": {n: digest(binaries / n) for n in ("atlas-opt", "atlas-emit")},
                             "input_sha256": digest(out / "inputs.npz")}, "measurements": measurements}
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: {k: v for k, v in value.items() if k not in ("image", "runs")}
                      for name, value in measurements.items()}, indent=2))


if __name__ == "__main__":
    main()
