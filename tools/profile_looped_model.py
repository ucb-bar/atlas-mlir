#!/usr/bin/env python3
"""Check and measure a compact contraction on the pinned penguin-perfmodel; not a compiler input."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def measure(args):
    from atlas_mlir_native.binding import check_io_memory_manifest
    from atlas_mlir_native.looped_tiling import prepare_execution_plan
    from tools.check_program_decode import decode_binary

    sys.path.insert(0, str(ROOT / "python/atlas_mlir/exactness"))
    import penguin_model

    from merlin.semantic_compiler.model import KernelRequest
    from merlin.semantic_compiler.ordered_mnk_tiling import materialize_looped_mnk_inputs

    root = args.compiled
    check_io_memory_manifest(json.loads((root / "manifest.json").read_text()))
    request = KernelRequest.from_record(json.loads((root / "source-request.json").read_text()))
    plan, _, streaming = prepare_execution_plan(request)
    if streaming or len(request.nodes) != 3 or request.nodes[-1].op != "matmul":
        raise ValueError("model profiler currently admits one non-streamed, unseeded contraction")
    m, n, k = plan.extents
    execution = json.loads((root / "execution_plan.json").read_text())
    binary = (root / "program.bin").read_bytes()
    inventory = json.loads((ROOT / "docs/selected-variant-inventory.json").read_text())
    decode_binary(inventory, binary)  # every word decodes as a selected variant
    identity = penguin_model.penguin_identity()
    samples, busy = [], []
    for iteration in range(args.warmup + args.repetitions):
        variant = iteration % 2
        # Two sparse, signed witnesses. Nonzero terms in the first and final
        # K tiles exercise reset and continuation; their sums are exactly BF16.
        active = sorted({0, k - 1})
        a = bytes((0x38 if variant == 0 else 0x40) if i in active else 0 for _ in range(m) for i in range(k))
        w = bytes((0xB8 if c % 2 else 0x38) if i in active else 0 for c in range(n) for i in range(k))
        packed = materialize_looped_mnk_inputs(plan, {request.nodes[0].id: a, request.nodes[1].id: w})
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
        kind, at = penguin_model.bus_target(base, len(initial))
        run = penguin_model.run_program(
            binary, interlocked=True, max_cycles=500000, trace=True,
            **{kind: [(at, bytes(initial))], f"dump_{kind}": [(at, len(initial))]},
        )
        args.out.with_suffix(f".{iteration}.log").write_text(run.trace or "")
        if not run.halted or run.halt != "ecall":
            raise ValueError(f"model failed to finish the selected program: stop={run.stop} halt={run.halt} "
                             f"error={run.error}")
        initial[output - base : output - base + len(expected)] = expected
        if getattr(run, kind)[0] != bytes(initial):
            raise ValueError("model output, preserved input or surrounding memory differs")
        if iteration >= args.warmup:
            samples.append(run.cycles)
            busy.append(run.busy_cycles())
    return {
        "program_sha256": hashlib.sha256(binary).hexdigest(),
        "correctness": "passed",
        "device_cycles": samples,
        "unit_busy_cycles": busy,
        "warm_host_ticks": None,
        "launch_overhead_ticks": None,
        "execution_tier": "penguin-perfmodel",
        "model_revision": identity["revision"],
        "reference_model": identity,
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
