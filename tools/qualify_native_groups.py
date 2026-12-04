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
from atlas_mlir_native.tile_groups import IMAGE_POLICY, MAX_PANELS
from merlin.contracts import load_design
from penguin_model import build_record, execute


def halves(words):
    return words[:, :16].copy().tobytes() + words[:, 16:].copy().tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", type=int, choices=(2, 4, 8), default=(2, 4))
    parser.add_argument("--panels", nargs="+", type=int, default=range(1, MAX_PANELS + 1))
    parser.add_argument("--activation-rows", type=int, choices=range(1, 32),
                        help="qualify zero-padded activation prefixes with poisoned input tails")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(p < 1 or p > MAX_PANELS for p in args.panels):
        parser.error("panel count exceeds the deployment policy")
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
    live_rows = args.activation_rows or 2
    for groups in args.groups:
        for panels in args.panels:
            for seeded in (False, True):
                if ((groups + 1) * panels + groups * int(seeded) > geometry.input_slots
                        or groups > geometry.output_slots):
                    continue
                name = f"g{groups}-p{panels}-seed{int(seeded)}"
                folder = root / name
                _compile(design, geometry, panels, seeded, folder, groups=groups, activation_rows=args.activation_rows)
                compiled = folder / "compiled"
                record = json.loads((compiled / "compile.json").read_text())
                if (record["atlas_image_policy"] != IMAGE_POLICY
                        or record["immutable_fp8_loads"] != (groups + 1) * panels):
                    raise ValueError(f"{name}: grouped policy or required reuse missing")
                abi = json.loads((compiled / "abi.json").read_text())
                inputs, outputs = _tile_ports(abi, geometry, panels, seeded, groups, args.activation_rows)
                image = (compiled / "program.bin").read_bytes()
                physical = {"instructions": [{"word_u32": int.from_bytes(image[i:i+4], "little")}
                                               for i in range(0, len(image), 4)]}
                rng = np.random.default_rng(20261202 + groups * 1000 + panels * 2 + seeded)
                activation = np.zeros((panels, 32, 32), np.uint8)
                weight = np.zeros((groups, panels, 32, 32), np.uint8)
                activation[:, :live_rows] = rng.choice(codes, (panels, live_rows, 32))
                weight[:, :, :3] = rng.choice(codes, (groups, panels, 3, 32))
                # A K tail and zero-contribution last row exercise padding and
                # live seeded state without relying on all-zero inputs.
                activation[-1, :, -1] = 0
                weight[:, -1, :, -1] = 0
                activation[-1, 1] = 0
                seed = np.zeros((groups, 32, 32), dtype="<u2")
                if seeded:
                    floats = rng.choice(np.array([-4., -1., 1., 3.], np.float32), (groups, 2, 3))
                    seed[:, :2, :3] = (floats.view(np.uint32) >> 16).astype("<u2")
                operands = [v.tobytes() for v in activation]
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
                    for row in range(live_rows):
                        for col in range(3):
                            word = int(result[row, col])
                            for panel in range(panels):
                                word = mxu1_cap448_lane(activation[panel, row].tolist(),
                                                       weight[group, panel, col].tolist(), word)
                            result[row, col] = word
                    start = port["address"] - base
                    wanted[start:start + port["bytes"]] = halves(result)
                if actual != wanted:
                    raise ValueError(f"{name}: full output or protected DRAM differs from independent oracle")
                if (stats["dram_read_bytes"] != (groups * panels * 1024 + panels * (args.activation_rows or 32) * 32
                                                + (groups * 2048 if seeded else 0))
                        or stats["dram_write_bytes"] != groups * 2048):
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
        allowed = {(panels, seeded) for panels in range(1, MAX_PANELS + 1) for seeded in (False, True)
                   if groups <= geometry.output_slots
                   and (groups + 1) * panels + groups * int(seeded) <= geometry.input_slots}
        actual = {(row['panels'], row['seeded']) for row in report['cases'] if row['groups'] == groups}
        report['complete_group_coverage'][str(groups)] = bool(allowed) and actual == allowed
    report['max_output_groups'] = max(args.groups)
    required_groups = {2, 4} if max(args.groups) == 4 else {2, 4, 8}
    report['complete_policy_coverage'] = (required_groups <= set(args.groups)
                                        and all(report['complete_group_coverage'].values()))
    if _compiler_inputs() != compiler:
        raise ValueError("compiler inputs changed during qualification")
    (root / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
