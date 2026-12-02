#!/usr/bin/env python3
"""Compile an offline Atlas board-test ladder; this program never opens hardware."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

from fixtures import make_fixtures

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
IMEM_BYTES = 128 * 1024
VMEM_BYTES = 1536 * 1024
IO_BYTES = 1024 * 1024

MACHINE = (
    ("ecall", HERE / "ecall.mlir", "control"),
    ("addi_ecall", HERE / "addi_ecall.mlir", "control"),
    ("scalar_add_dbg1", HERE / "scalar_add_dbg1.mlir", "control"),
    ("counter_snapshot", HERE / "counter_snapshot.mlir", "control"),
    ("gemm32_vmem_counter", HERE / "gemm32_vmem_counter.mlir", "machine"),
    ("gemm32_scaled_vmem_counter", HERE / "gemm32_scaled_vmem_counter.mlir", "machine"),
    ("gemm32_runtime_pack_vmem_counter", HERE / "gemm32_runtime_pack_vmem_counter.mlir", "machine"),
    ("gemm32_runtime_pack_mxu1_vmem_counter", HERE / "gemm32_runtime_pack_mxu1_vmem_counter.mlir", "machine"),
    ("patch32_runtime_pack_vmem_counter", HERE / "patch32_runtime_pack_vmem_counter.mlir", "machine"),
    ("gemm32_two_panel_interleaved", HERE / "gemm32_two_panel_interleaved.mlir", "machine"),
    ("scalar_vmem_roundtrip", HERE / "scalar_vmem_roundtrip.mlir", "control"),
    ("vpu_add_onchip", HERE / "vpu_add_onchip.mlir", "machine"),
    ("mxu0_onchip", HERE / "mxu0_onchip.mlir", "machine"),
    ("mxu1_onchip", HERE / "mxu1_onchip.mlir", "machine"),
    ("vpu_relu", ROOT / "test/examples/vpu_relu_pair.mlir", "machine"),
    ("mxu0", ROOT / "test/examples/mxu0_pair.mlir", "machine"),
    ("mxu1", ROOT / "test/examples/mxu1_pair.mlir", "machine"),
    ("attention_tile", ROOT / "test/examples/virtual_attention_tile.mlir", "virtual"),
    ("two_layer_mlp", ROOT / "test/examples/virtual_fp8_two_layer_mlp.mlir", "virtual"),
    ("attention_16_tiles", ROOT / "test/examples/virtual_attention_16_tiles.mlir", "virtual"),
    ("mlp_16_tiles", ROOT / "test/examples/virtual_fp8_mlp_16_tiles.mlir", "virtual"),
)
NATIVE = (
    ("gemm_tile", 32, 32, 32),
    ("gemm_64_512_128", 64, 512, 128),
    ("gemm_128_512_128", 128, 512, 128),
    # Shape witnesses from Merlin's SmolVLA M00/M01/M02 capsules. The source
    # capsules are i8; these diagnostic Atlas requests use signed E4M3.
    ("smolvla_m00_shape_fp8", 16, 32, 960),
    ("smolvla_m01_shape_fp8", 64, 720, 32),
    ("smolvla_m02_shape_fp8", 64, 32, 720),
    # NHWC 1x8x8x96, 3x3 valid convolution, 32 output channels.
    # im2col gives 36 output positions and a 3*3*96 reduction.
    ("conv3x3_8x8_c96_c32", 36, 864, 32),
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def run(argv: list[str], *, env: dict[str, str] | None = None) -> str:
    completed = subprocess.run(argv, cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    if completed.returncode:
        raise RuntimeError(f"{' '.join(argv)}\n{completed.stdout}\n{completed.stderr}")
    return completed.stdout


def checked_program(binary: bytes, program: dict) -> dict:
    rows = program["instructions"]
    words = [row["word_u32"] for row in rows]
    if program["word_count"] != len(words) or binary != b"".join(struct.pack("<I", word) for word in words):
        raise ValueError("binary does not match the decoded physical program")
    if len(binary) > IMEM_BYTES:
        raise ValueError("program exceeds 128 KiB IMEM")
    ops = Counter(row["operation"] for row in rows)
    units = Counter()
    for row in rows:
        if row["operation"] == "atlas.mxu_matmul":
            units[f"mxu{row['fields']['unit']}_matmul"] += 1
        elif row["operation"].startswith("atlas.vpu_"):
            units["vpu_operations"] += 1
        elif row["operation"] == "atlas.dma":
            units["dma_transfers"] += 1
    if not rows or rows[-1]["operation"] != "atlas.trap" or rows[-1]["fields"]["kind"] != "ecall":
        raise ValueError("program must end in ECALL")
    return {
        "bytes": len(binary), "words": len(words), "sha256": sha(binary),
        "operations": dict(sorted(ops.items())),
        "static_dispatch_counts": dict(sorted(units.items())),
        "utilization": "not measured; requires a running model or board counters",
        "requires_dram": bool(ops["atlas.dma"]),
        "timing_scope": program.get("timing_scope"),
        "selected_rtl_revision": program["selected_rtl_revision"],
    }


def machine_case(name: str, source: Path, kind: str, target: Path, atlas_bin: Path) -> dict:
    target.mkdir()
    image = source
    if kind == "virtual":
        image = target / "machine.mlir"
        run([str(atlas_bin / "atlas-opt"), "--atlas-compile", str(source), "-o", str(image)])
    else:
        run([str(atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source)])
    flags = ["--allow-untimed"] if kind == "control" else []
    program = json.loads(run([str(atlas_bin / "atlas-emit"), *flags, "--program-json", str(image)]))
    words = run([str(atlas_bin / "atlas-emit"), *flags, str(image)]).splitlines()
    # The text contains 32-bit words in human-readable hex, not memory byte order.
    binary = b"".join(struct.pack("<I", int(word, 16)) for word in words)
    record = checked_program(binary, program)
    (target / "program.bin").write_bytes(binary)
    (target / "words.txt").write_text("\n".join(words) + "\n")
    (target / "physical-program.json").write_text(json.dumps(program, indent=2) + "\n")
    return {"name": name, "kind": kind, "source": str(source.relative_to(ROOT)),
            "source_sha256": sha(source.read_bytes()), **record,
            "vmem_proof": "compiler verifier; board capacity unconfirmed" if kind == "virtual" else "board preflight required"}


def native_case(name: str, m: int, k: int, n: int, target: Path, python: Path, snapshot: Path,
                pipeline: str, env: dict[str, str]) -> dict:
    target.mkdir()
    request = target / "request.json"
    run([str(python), str(ROOT / "examples/handoff/resident_layers/matmul_request.py"),
         "--m", str(m), "--k", str(k), "--n", str(n), "--out", str(request)], env=env)
    compiled = target / "compiled"
    common = ["--engine", "merlin_native", "--support", "atlas", "--snapshot", str(snapshot),
              "--request", str(request), "--mode", "diagnostic", "--io-memory-bytes", str(IO_BYTES)]
    run([str(python), "-m", "merlin.targetgen.cli", "native-compile", *common, "--abi", "auto",
         "--target-source", str(ROOT), "--search-limits",
         str(ROOT / "test/examples/attention_mlp_graph_search_limits.json"),
         "--reduction-unroll", "4", "--out", str(compiled)], env=env)
    verification = target / "verification.json"
    run([str(python), "-m", "merlin.targetgen.cli", "native-verify", *common,
         "--artifact", str(compiled), "--out", str(verification)], env=env)
    if json.loads(verification.read_text())["status"] != "verified_artifacts":
        raise ValueError("Merlin did not verify the compiled artifact")
    program = json.loads((compiled / "physical-program.json").read_text())
    record = checked_program((compiled / "program.bin").read_bytes(), program)
    manifest = json.loads((compiled / "manifest.json").read_text())
    from atlas_mlir_native.binding import check_io_memory_manifest
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
    with codegen_options(CodegenOptions(io_memory_bytes=IO_BYTES)):
        check_io_memory_manifest(manifest)
    if manifest["io_memory_bytes"] != IO_BYTES or manifest["lowering_pipeline"] != pipeline:
        raise ValueError("compiled artifact has the wrong I/O window or pipeline")
    fixture = make_fixtures(compiled, target / "fixtures", convolution=name.startswith("conv3x3"))
    c_package = None
    if max(m, k, n) > 32:
        from atlas_mlir_native.looped_c import prepare_c_package
        from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

        with codegen_options(CodegenOptions(io_memory_bytes=IO_BYTES)):
            package, files = prepare_c_package(
                compiled / "source-request.json", compiled, name,
                target_source=ROOT, runtime_linkage="separate")
        exported = target / "c"
        exported.mkdir()
        for filename, payload in files.items():
            member = exported / filename
            member.parent.mkdir(parents=True, exist_ok=True)
            member.write_bytes(payload)
        (exported / "manifest.json").write_text(json.dumps(package, indent=2) + "\n")
        c_package = str(exported.relative_to(target))
    return {"name": name, "kind": "merlin_gemm", "shape_mkn": [m, k, n], "pipeline": pipeline,
            "request_sha256": sha(request.read_bytes()), "manifest_sha256": sha((compiled / "manifest.json").read_bytes()),
            "verification": "verified_artifacts", "vmem_proof": "compiler verifier; board capacity unconfirmed",
            "fixture_sha256": sha((target / "fixtures/fixture.json").read_bytes()),
            "fixture_samples": len(fixture["samples"]), "c_package": c_package, **record}


def graph_case(target: Path, python: Path, snapshot: Path, pipeline: str,
               env: dict[str, str]) -> dict:
    target.mkdir()
    source = ROOT / "test/examples/captured_attention_mlp32_linalg.mlir"
    policy = ROOT / "test/examples/attention_mlp_graph_scaled_arithmetic.json"
    compiled = target / "compiled"
    common = ["--engine", "merlin_native", "--support", "atlas", "--snapshot", str(snapshot),
              "--linalg", str(source), "--linalg-entry", "forward",
              "--diagnostic-graph-policy", str(policy), "--mode", "diagnostic",
              "--io-memory-bytes", str(IO_BYTES)]
    run([str(python), "-m", "merlin.targetgen.cli", "native-compile", *common, "--abi", "auto",
         "--target-source", str(ROOT), "--search-limits",
         str(ROOT / "test/examples/attention_mlp_graph_search_limits.json"),
         "--reduction-unroll", "4", "--out", str(compiled)], env=env)
    verification = target / "verification.json"
    run([str(python), "-m", "merlin.targetgen.cli", "native-verify", *common,
         "--artifact", str(compiled), "--out", str(verification)], env=env)
    if json.loads(verification.read_text())["status"] != "verified_artifacts":
        raise ValueError("Merlin did not verify the captured graph")
    program = json.loads((compiled / "physical-program.json").read_text())
    record = checked_program((compiled / "program.bin").read_bytes(), program)
    manifest = json.loads((compiled / "manifest.json").read_text())
    from atlas_mlir_native.binding import check_io_memory_manifest
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
    with codegen_options(CodegenOptions(io_memory_bytes=IO_BYTES)):
        check_io_memory_manifest(manifest)
    if manifest["io_memory_bytes"] != IO_BYTES or manifest["lowering_pipeline"] != pipeline:
        raise ValueError("compiled graph has the wrong I/O window or pipeline")
    bridge = target / "host-bridge"
    run([str(python), "-m", "merlin.targetgen.cli", "native-bridge-graph",
         "--linalg", str(source), "--entry", "forward", "--compiled", str(compiled),
         "--device-symbol", "merlin_native_graph", "--out", str(bridge)], env=env)
    exported = target / "c"
    run([str(python), str(ROOT / "tools/atlas_graph_model_bridge.py"),
         "--linalg", str(source), "--host-bridge", str(bridge),
         "--compiled", str(compiled), "--c-package-name", "attention_mlp",
         "--out", str(exported)], env=env)
    package = json.loads((exported / "manifest.json").read_text())
    if package["program_sha256"] != record["sha256"] or package["lowering_pipeline"] != pipeline:
        raise ValueError("captured graph C export differs from verified binary")
    return {"name": "captured_attention_mlp32", "kind": "merlin_source_graph",
            "pipeline": pipeline, "source": str(source.relative_to(ROOT)),
            "source_sha256": sha(source.read_bytes()), "policy_sha256": sha(policy.read_bytes()),
            "manifest_sha256": sha((compiled / "manifest.json").read_bytes()),
            "verification": "verified_artifacts", "vmem_proof": "compiler verifier; board capacity unconfirmed",
            "c_package": "c", **record}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--tier", choices=("machine", "native", "all"), default="all")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists():
        parser.error("output directory must be fresh")
    if args.tier != "machine" and args.snapshot is None:
        parser.error("native cases need --snapshot")
    atlas_bin = args.atlas_bin.resolve(strict=True)
    python = args.python.absolute()
    if not python.is_file():
        parser.error(f"Python executable does not exist: {python}")
    snapshot = args.snapshot.resolve(strict=True) if args.snapshot else None
    output.mkdir(parents=True)
    env = {**os.environ, "ATLAS_OOT_BIN_DIR": str(atlas_bin)}
    result = {"schema": "atlas.offline_board_suite.v1", "board_executed": False,
              "limits": {"imem_bytes": IMEM_BYTES, "vmem_bytes": VMEM_BYTES, "external_io_bytes": IO_BYTES},
              "cases": [], "failures": [], "comparisons": []}
    if args.tier in ("machine", "all"):
        for name, source, kind in MACHINE:
            try:
                result["cases"].append(machine_case(name, source, kind, output / name, atlas_bin))
            except Exception as error:
                result["failures"].append({"name": name, "error": str(error)})
    if args.tier in ("native", "all"):
        for name, m, k, n in NATIVE:
            for pipeline in ("mandatory", "optimized"):
                label = f"{name}_{pipeline}"
                try:
                    result["cases"].append(native_case(name, m, k, n, output / label, python,
                                                       snapshot, pipeline,
                                                       {**env, "ATLAS_NATIVE_PIPELINE": pipeline}))
                except Exception as error:
                    result["failures"].append({"name": label, "error": str(error)})
        for pipeline in ("mandatory", "optimized"):
            label = f"captured_attention_mlp32_{pipeline}"
            try:
                result["cases"].append(graph_case(output / label, python, snapshot, pipeline,
                                                  {**env, "ATLAS_NATIVE_PIPELINE": pipeline}))
            except Exception as error:
                result["failures"].append({"name": label, "error": str(error)})
        grouped = {}
        for case in result["cases"]:
            if "pipeline" in case:
                grouped.setdefault(case["name"], {})[case["pipeline"]] = case
        for name, pair in sorted(grouped.items()):
            if set(pair) != {"mandatory", "optimized"}:
                continue
            base, candidate = pair["mandatory"], pair["optimized"]
            keys = sorted(set(base["static_dispatch_counts"]) | set(candidate["static_dispatch_counts"]))
            result["comparisons"].append({
                "name": name, "scope": "static instruction counts only; no utilization or speedup claim",
                "optimized_minus_mandatory_words": candidate["words"] - base["words"],
                "optimized_minus_mandatory_dispatch": {
                    key: candidate["static_dispatch_counts"].get(key, 0) -
                    base["static_dispatch_counts"].get(key, 0) for key in keys},
            })
    (output / "suite-index.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(result['cases'])} checked cases; {len(result['failures'])} failures; {output}")
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
