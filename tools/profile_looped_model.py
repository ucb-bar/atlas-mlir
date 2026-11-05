#!/usr/bin/env python3
"""Check a compact contraction or one streamed body on npu_model."""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def model_source_identity(args):
    """Bind an extracted model source tree to the requested Git commit.

    The historical installed-package route retains its direct-url check. An
    archive extracted for this profiler has no distribution metadata, so its
    complete source tree is checked against Git blobs instead.
    """
    source = getattr(args, "model_root", None)
    git_dir = getattr(args, "model_git_dir", None)
    revision = getattr(args, "model_revision", "337e9f249f938a1dff007ddf8a763e5cd4b3aa2b")
    if bool(source) != bool(git_dir):
        raise ValueError("model root and Git object directory must be supplied together")
    if source is None:
        origin = json.loads(importlib.metadata.distribution("npu-model").read_text("direct_url.json") or "{}")
        if revision not in origin.get("url", "") and origin.get("vcs_info", {}).get("commit_id") != revision:
            raise ValueError("install the documented model revision before profiling")
        return {"revision": revision, "source_check": "installed_distribution_direct_url"}
    source = Path(source).resolve(strict=True)
    git_dir = Path(git_dir).resolve(strict=True)
    if not source.is_dir() or not git_dir.is_dir():
        raise ValueError("model source and Git object directory must be directories")
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError("model revision must be a complete lowercase Git commit ID")
    command = ["git", f"--git-dir={git_dir}"]
    try:
        kind = subprocess.run([*command, "cat-file", "-t", revision], check=True, capture_output=True, text=True)
        if kind.stdout.strip() != "commit":
            raise ValueError("model revision is not a commit")
        tree = subprocess.run(
            [*command, "rev-parse", f"{revision}^{{tree}}"], check=True, capture_output=True, text=True
        ).stdout.strip()
        entries = subprocess.run([*command, "ls-tree", "-rz", revision], check=True, capture_output=True).stdout
    except subprocess.CalledProcessError as error:
        raise ValueError("model revision is unavailable in the selected Git object store") from error
    expected = set()
    for item in entries.split(b"\0"):
        if not item:
            continue
        metadata, member = item.split(b"\t", 1)
        mode, kind, blob = metadata.decode().split()
        relative = Path(os.fsdecode(member))
        if kind != "blob" or mode not in ("100644", "100755") or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsupported model source tree entry")
        path = source / relative
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError("model source member is missing or redirected: " + relative.as_posix())
        raw = path.read_bytes()
        digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if digest != blob:
            raise ValueError("model source member differs from Git commit: " + relative.as_posix())
        expected.add(relative.as_posix())
    actual = {
        path.relative_to(source).as_posix()
        for path in source.rglob("*")
        if path.is_file() and "__pycache__" not in path.relative_to(source).parts
    }
    if actual != expected:
        raise ValueError("model source tree has missing or untracked files")
    return {"revision": revision, "source_check": "complete_git_tree", "source_tree": tree}


def measure(args):
    model_identity = model_source_identity(args)
    import npu_model
    import torch
    from atlas_mlir_native.binding import check_io_memory_manifest
    from atlas_mlir_native.looped_tiling import prepare_execution_plan
    from merlin.semantic_compiler.model import KernelRequest
    from merlin.semantic_compiler.ordered_mnk_tiling import (
        materialize_looped_mnk_inputs,
    )
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.hardware.memory_backend import CurveMemoryBackend
    from npu_model.logging import LoggerConfig
    from npu_model.simulation import Simulation
    from npu_model.software.program import InstantiableProgram

    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction

    root = args.compiled
    check_io_memory_manifest(json.loads((root / "manifest.json").read_text()))
    request = KernelRequest.from_record(json.loads((root / "source-request.json").read_text()))
    full, plan, streaming = prepare_execution_plan(request)
    if len(request.nodes) != 3 or request.nodes[-1].op != "matmul":
        raise ValueError("model profiler currently admits one unseeded contraction")
    m, n, k = plan.extents
    execution = json.loads((root / "execution_plan.json").read_text())
    if execution["shape"] != [m, n] or bool(execution.get("streaming")) != bool(streaming):
        raise ValueError("compiled plan differs from selected model probe body")
    binary = (root / "program.bin").read_bytes()
    inventory = json.loads((ROOT / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    if getattr(args, "model_root", None) is not None:
        source = Path(args.model_root).resolve(strict=True)
        if not Path(npu_model.__file__).resolve().is_relative_to(source / "npu_model"):
            raise ValueError("imported model does not come from the checked source tree")
    torch.set_num_threads(1)
    samples = []
    memory_contract = None
    for iteration in range(args.warmup + args.repetitions):
        variant = iteration % 2
        # Two sparse, signed witnesses. Nonzero terms in the first and final
        # K tiles exercise reset and continuation; their sums are exactly BF16.
        active = sorted({0, k - 1})
        a = bytes((0x38 if variant == 0 else 0x40) if i in active else 0 for _ in range(m) for i in range(k))
        w = bytes((0xB8 if c % 2 else 0x38) if i in active else 0 for c in range(n) for i in range(k))
        packed = materialize_looped_mnk_inputs(plan, {plan.source.nodes[0].id: a, plan.source.nodes[1].id: w})
        expected = bytearray(plan.buffer_bytes[2])
        for r in range(m):
            for c in range(n):
                value = len(active) * (1 + variant) * (-1 if c % 2 else 1)
                bits = struct.unpack("<I", struct.pack("<f", value))[0] >> 16
                tile = (r // 32) * plan.counts[1] + c // 32
                lane = ((c % 32) // 16) * 512 + (r % 32) * 16 + c % 16
                struct.pack_into("<H", expected, tile * 2048 + lane * 2, bits)
        output = execution["output_addresses"][0]
        base = min([*execution["input_addresses"], output]) - 64
        end = (
            max(
                [
                    output + len(expected),
                    *(addr + len(data) for addr, data in zip(execution["input_addresses"], packed, strict=True)),
                ]
            )
            + 64
        )
        initial = bytearray((i * 13 + 71) % 256 for i in range(end - base))
        for addr, data in zip(execution["input_addresses"], packed, strict=True):
            initial[addr - base : addr - base + len(data)] = data
        program = InstantiableProgram(instructions)
        program.dram_base = base
        program.memory_regions = [(0, torch.tensor(list(initial), dtype=torch.uint8))]
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317 + iteration
        )
        if config.dma_memory_backend != "curve" or config.dma_memory_params != {
            "curves": "ee290sim_vcs_probe.json"
        }:
            raise ValueError("model profiling requires the VCS-calibrated curve memory backend")
        curve_path = Path(npu_model.__file__).resolve().parent / "configs/memory_curves/ee290sim_vcs_probe.json"
        curve = json.loads(curve_path.read_text())
        if curve.get("accessBytes") != config.dma_beat_bytes:
            raise ValueError("memory curve beat size differs from the selected DMA")
        simulation = Simulation(
            config, LoggerConfig(filename=str(args.out.with_suffix(f".{iteration}.log"))), program, verbose=False
        )
        dma = next(exu for exu in simulation.core.exus if isinstance(exu, DmaExecutionUnit))
        if not isinstance(dma.backend, CurveMemoryBackend):
            raise ValueError("simulator did not instantiate the curve memory backend")  # noqa: TRY004
        selected_memory = {
            "backend": config.dma_memory_backend,
            "backend_class": type(dma.backend).__name__,
            "parameters": dict(config.dma_memory_params),
            "curve_sha256": hashlib.sha256(curve_path.read_bytes()).hexdigest(),
            "curve_source": curve.get("source"),
            "curve_latency_mode": curve.get("latencyMode"),
            "numerics": config.arch_state_config.numerics,
            "dram_base": config.arch_state_config.dram_base,
            "dram_size": config.arch_state_config.dram_size,
            "vmem_size": config.arch_state_config.vmem_size,
            "dma_beat_bytes": config.dma_beat_bytes,
            "dma_channels": config.dma_num_channels,
            "dma_max_in_flight": config.dma_max_in_flight,
            "dma_max_transfer_bytes": config.dma_max_transfer_bytes,
        }
        if memory_contract is not None and selected_memory != memory_contract:
            raise ValueError("model memory or numeric contract changed between repetitions")
        memory_contract = selected_memory
        state = simulation.core.arch_state
        try:
            state.vmem.fill_(0xCD)
            simulation.run(max_cycles=max(500000, 8000 * math.prod(plan.counts)))
            stats = simulation.get_stats()
            if not state.halted or stats.runtime_errors:
                raise ValueError("model failed to finish the selected program")
            initial[output - base : output - base + len(expected)] = expected
            if bytes(state.read_dram(base, len(initial)).tolist()) != initial:
                raise ValueError("model output, preserved input or surrounding memory differs")
            if iteration >= args.warmup:
                samples.append(stats.cycles)
        finally:
            state.close()
    if model_source_identity(args) != model_identity:
        raise ValueError("model source changed during profiling")
    return {
        "program_sha256": hashlib.sha256(binary).hexdigest(),
        "correctness": "passed",
        "device_cycles": samples,
        "warm_host_ticks": None,
        "launch_overhead_ticks": None,
        "execution_tier": "npu_model",
        "probe_scope": "one_streamed_body" if streaming else "whole_shape_nonstreamed",
        "source_shape": list(full.extents),
        "probe_shape": [m, n, k],
        "model_revision": model_identity["revision"],
        "model_source_check": model_identity["source_check"],
        "model_source_tree": model_identity.get("source_tree"),
        "memory_contract": memory_contract,
        "profiler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checks": {"input_sets": 2, "output": "exact", "inputs_and_guards": "unchanged"},
        "spills": json.loads((root / "physical-program.json").read_text()).get("spill_stores"),
        "reloads": json.loads((root / "physical-program.json").read_text()).get("spill_reloads"),
        "host_timing": "unavailable: model instruction execution excludes CPU dispatch",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--io-memory-bytes", type=int, help="same external-buffer window used for compilation")
    parser.add_argument("--model-root", type=Path, help="extracted source tree for an explicit model revision")
    parser.add_argument("--model-git-dir", type=Path, help="Git object store containing that revision")
    parser.add_argument("--model-revision", default="337e9f249f938a1dff007ddf8a763e5cd4b3aa2b")
    args = parser.parse_args()
    if args.warmup < 0 or args.repetitions < 2:
        parser.error("profiling needs nonnegative warmup and at least two checked repetitions")
    if args.out.exists():
        parser.error("fresh measurement output required")
    try:
        from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

        with codegen_options(CodegenOptions(io_memory_bytes=args.io_memory_bytes)):
            report = measure(args)
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
