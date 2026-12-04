#!/usr/bin/env python3
"""Qualify every admitted grouped image signature through the native entry.

Checks selected two/four/eight-output groups, all legal panel counts, and reset/seeded
entry with Penguin's RTL numerics and strict hazards. This qualifies image
signatures, not a complete model checkpoint or hardware timing.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "test")]
from atlas_mlir_native.authored_application import _tile_ports
from atlas_mlir_native.model_executor import _compile, _compiler_inputs
from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane
from atlas_mlir_native.tile_abi import TileABI
from atlas_mlir_native.tile_groups import EXTENDED_MAX_PANELS, IMAGE_POLICY, MAX_PANELS
from merlin.contracts import load_design
from penguin_model import build_record, execute


def halves(words):
    return words[:, :16].copy().tobytes() + words[:, 16:].copy().tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", type=int, choices=(2, 4, 8), default=(2, 4))
    parser.add_argument("--matrices", type=int, choices=(1, 2, 4), default=1,
                        help="number of independent attention matrices in the output group")
    parser.add_argument("--panels", nargs="+", type=int)
    parser.add_argument("--activation-rows", type=int, choices=range(1, 32),
                        help="qualify zero-padded activation prefixes with poisoned input tails")
    parser.add_argument("--compact-results", action="store_true", help="qualify packed BF16 outputs and short seeds")
    parser.add_argument("--extended-continuations", action="store_true", help="include larger packed-input K images")
    parser.add_argument("--pack-activation-rows", action="store_true", help="place the live FP8 activation prefixes in consecutive DRAM addresses")
    parser.add_argument("--trim-prefills", action="store_true", help="zero only the needed register halves before prefix loads")
    parser.add_argument("--banked-staging", action="store_true", help="rotate explicit DMA staging across three free VMEM banks")
    parser.add_argument("--shared-weights", action="store_true", help="qualify one common set of RHS tiles across query matrices")
    parser.add_argument("--relative-literals", action="store_true", help="form scalar setup constants from nearby known values")
    parser.add_argument("--packed-inputs", action="store_true", help="qualify packed FP8 input slots")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.shared_weights and args.matrices == 1:
        parser.error("--shared-weights requires multiple query matrices")
    if args.matrices > 1 and any(g < 2 * args.matrices or g % args.matrices for g in args.groups):
        parser.error("each independent matrix requires at least two outputs")
    if args.extended_continuations and not args.packed_inputs:
        parser.error("--extended-continuations requires --packed-inputs")
    cap = EXTENDED_MAX_PANELS if args.extended_continuations else MAX_PANELS
    if args.panels is None:
        args.panels = range(1, cap + 1)
    if any(p < 1 or p > cap for p in args.panels):
        parser.error("panel count exceeds the deployment policy")
    if args.compact_results and args.activation_rows is None:
        parser.error("--compact-results requires --activation-rows")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    geometry = TileABI.selected(design, os.environ["ATLAS_OOT_BIN_DIR"])
    if (geometry.tile_m, geometry.tile_n, geometry.tile_k) != (32, 32, 32):
        raise ValueError("qualification requires the selected 32x32x32 Atlas geometry")
    compiler = _compiler_inputs()
    model = build_record(Path(os.environ["ATLAS_RUST_NPU_MODEL"]))
    codes = np.array([0, 8, 30, 44, 53, 55, 56, 68, 162, 181, 184, 193], np.uint8)
    report = dict(schema="atlas.native-group-qualification.v1", image_policy=IMAGE_POLICY,
                  geometry=asdict(geometry), compiler=compiler, penguin=model,
                  evaluator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  oracle_sha256=sha256((ROOT / "python/atlas_mlir_native/mxu1_lane.py").read_bytes()).hexdigest(),
                  cases=[])
    if args.activation_rows is not None:
        report["activation_rows"] = args.activation_rows
    if args.compact_results:
        report["compact_results"] = True
    if args.pack_activation_rows:
        report["activation_slots"] = "consecutive"
    if args.trim_prefills:
        report["trim_dma_prefills"] = True
    if args.banked_staging:
        report["dma_staging"] = "banked"
    if args.shared_weights:
        report["shared_rhs"] = True
        report["unretained"] = []
    if args.relative_literals:
        report["scalar_literals"] = "relative"
    if args.matrices > 1:
        report["matrices_per_image"] = args.matrices
    if args.extended_continuations:
        report["panel_limit"] = cap
    if args.packed_inputs:
        report["input_slots"] = "packed-fp8"

    def fits(groups, panels, seeded):
        if args.matrices > 1 and seeded:
            return False
        fp8_stride = geometry.register_bytes if args.packed_inputs else geometry.result_bytes
        reserved = (groups + args.matrices) * panels * fp8_stride + groups * int(seeded) * geometry.result_bytes
        return groups <= geometry.output_slots and reserved <= geometry.input_slots * geometry.result_bytes

    live_rows = args.activation_rows or 2
    # Probe both physical column halves with independent weights and seeds.
    columns = (0, 1, 2, 16, 23, 31) if args.compact_results else (0, 1, 2)
    for groups in args.groups:
        weight_tiles = groups // args.matrices if args.shared_weights else groups
        for panels in args.panels:
            for seeded in (False, True):
                if not fits(groups, panels, seeded):
                    continue
                name = f"g{groups}-p{panels}-seed{int(seeded)}"
                folder = root / name
                _compile(design, geometry, panels, seeded, folder, groups=groups, activation_rows=args.activation_rows,
                         compact_results=args.compact_results, packed_inputs=args.packed_inputs, matrices=args.matrices,
                         relative_literals=args.relative_literals, shared_weights=args.shared_weights, banked_staging=args.banked_staging,
                         trim_prefills=args.trim_prefills, pack_activation_rows=args.pack_activation_rows)
                compiled = folder / "compiled"
                record = json.loads((compiled / "compile.json").read_text())
                if record["atlas_image_policy"] != IMAGE_POLICY:
                    raise ValueError(f"{name}: grouped image policy missing")
                if record["immutable_fp8_loads"] != (weight_tiles + args.matrices) * panels:
                    if not args.shared_weights:
                        raise ValueError(f"{name}: required operand reuse missing")
                    # The publication selector rejects this image before it reaches the driver.
                    report["unretained"].append(dict(name=name, groups=groups, panels=panels, seeded=seeded,
                        loads=record["immutable_fp8_loads"], required=(weight_tiles + args.matrices) * panels,
                        compile_sha256=sha256((compiled / "compile.json").read_bytes()).hexdigest()))
                    (root / "qualification.partial.json").write_text(json.dumps(report, indent=2) + "\n")
                    print(name, "UNRETAINED", flush=True)
                    continue
                abi = json.loads((compiled / "abi.json").read_text())
                inputs, outputs = _tile_ports(abi, geometry, panels, seeded, groups, args.activation_rows, args.compact_results, args.packed_inputs, args.matrices, args.shared_weights, args.pack_activation_rows)
                image = (compiled / "program.bin").read_bytes()
                physical = {"instructions": [{"word_u32": int.from_bytes(image[i:i+4], "little")}
                                               for i in range(0, len(image), 4)]}
                rng = np.random.default_rng(20261202 + (args.matrices - 1) * 10000 + groups * 1000 + panels * 2 + seeded)
                activation = np.zeros((args.matrices, panels, 32, 32), np.uint8)
                weight = np.zeros((weight_tiles, panels, 32, 32), np.uint8)
                activation[:, :, :live_rows] = rng.choice(codes, (args.matrices, panels, live_rows, 32))
                weight[:, :, columns, :] = rng.choice(codes, (weight_tiles, panels, len(columns), 32))
                # A K tail and zero-contribution last row exercise padding and
                # live seeded state without relying on all-zero inputs.
                activation[:, -1, :, -1] = 0
                weight[:, -1, :, -1] = 0
                activation[:, -1, 1] = 0
                seed = np.zeros((groups, 32, 32), dtype="<u2")
                if seeded:
                    floats = rng.choice(np.array([-4., -1., 1., 3.], np.float32), (groups, 2, len(columns)))
                    seed[:, :2, columns] = (floats.view(np.uint32) >> 16).astype("<u2")
                operands = [v.tobytes() for matrix in activation for v in matrix]
                operands += [v.tobytes() for per_group in weight for v in per_group]
                if seeded:
                    operands += [halves(words) for words in seed]
                base = geometry.input_base
                extent = outputs[-1]["address"] + outputs[-1]["bytes"] - base
                memory = bytearray([0xa5]) * ((extent + 8191) // 4096 * 4096)
                for port, value in zip(inputs, operands, strict=True):
                    start = port["address"] - base
                    # Transfer only the live prefix; unread payload tails retain poison.
                    memory[start:start + port["bytes"]] = value[:port["bytes"]]
                actual, stats = execute(physical, memory, base, folder / "execution")
                wanted = bytearray(memory)
                for group, port in enumerate(outputs):
                    result = seed[group].copy()
                    matrix = group // (groups // args.matrices)
                    for row in range(live_rows):
                        for col in columns:
                            word = int(result[row, col])
                            for panel in range(panels):
                                word = mxu1_cap448_lane(activation[matrix, panel, row].tolist(),
                                                       weight[group % weight_tiles, panel, col].tolist(), word)
                            result[row, col] = word
                    start = port["address"] - base
                    wanted[start:start + port["bytes"]] = halves(result[:live_rows] if args.compact_results else result)
                if actual != wanted:
                    raise ValueError(f"{name}: full output or protected DRAM differs from independent oracle")
                seed_bytes = 1024 + live_rows * 32 if args.compact_results else 2048
                result_bytes = live_rows * 64 if args.compact_results else 2048
                if (stats["dram_read_bytes"] != (weight_tiles * panels * 1024 + args.matrices * panels * (args.activation_rows or 32) * 32
                                                + (groups * seed_bytes if seeded else 0))
                        or stats["dram_write_bytes"] != groups * result_bytes):
                    raise ValueError(f"{name}: unexpected DMA traffic or spills")
                report["cases"].append(dict(name=name, groups=groups, panels=panels, seeded=seeded,
                    exact=True, program_sha256=sha256(image).hexdigest(),
                    abi_sha256=sha256((compiled / "abi.json").read_bytes()).hexdigest(),
                    input_sha256=sha256(memory).hexdigest(), output_sha256=sha256(actual).hexdigest(),
                    compile_sha256=sha256((compiled / "compile.json").read_bytes()).hexdigest(),
                    cycles=stats["cycles"], dma_read_bytes=stats["dram_read_bytes"], dma_write_bytes=stats["dram_write_bytes"]))
                (root / "qualification.partial.json").write_text(json.dumps(report, indent=2) + "\n")
                print(name, "PASS", stats["cycles"], flush=True)
    report['complete_group_coverage'] = {}
    for groups in args.groups:
        allowed = {(panels, seeded) for panels in range(1, cap + 1) for seeded in (False, True)
                   if fits(groups, panels, seeded)}
        actual = {(row['panels'], row['seeded']) for row in report['cases'] if row['groups'] == groups}
        report['complete_group_coverage'][str(groups)] = bool(allowed) and actual == allowed
    report['max_output_groups'] = max(args.groups)
    required_groups = {2, 4} if max(args.groups) == 4 else {2, 4, 8}
    required_groups = {g for g in required_groups if g >= 2 * args.matrices}
    report['complete_policy_coverage'] = (required_groups <= set(args.groups)
                                        and all(report['complete_group_coverage'].values()))
    if args.shared_weights:
        report["complete_admission_coverage"] = all(
            {(p, seeded) for p in range(1, cap + 1) for seeded in (False, True) if fits(g, p, seeded)}
            == {(row["panels"], row["seeded"]) for row in report["cases"] + report["unretained"] if row["groups"] == g}
            for g in required_groups
        )
    if _compiler_inputs() != compiler:
        raise ValueError("compiler inputs changed during qualification")
    (root / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
