#!/usr/bin/env python3
"""Compare the actual authored deployment tile selector and callbacks on Penguin.

Both variants compile through Torch export, model2MLIR, Merlin, and the native
Atlas compiler. This is a deployment-path contraction fixture, not TinyLlama
checkpoint replay or a host-cycle model.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from profile_native_tile_reads import ROOT, digest, measure, oracle, revision
from atlas_mlir_native import authored_application as application
from atlas_mlir_native.model_executor import _compiler_inputs
from atlas_mlir_native.tile_abi import TileABI
from merlin.contracts import load_design
from penguin_model import build_record, execute
from penguin_utilization import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, required=True, metavar=("M", "N", "K"))
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    m, n, k = args.shape
    if min(m, n, k) < 1:
        parser.error("positive extents required")
    runner = build_record(Path(os.environ["ATLAS_RUST_NPU_MODEL"]))
    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    bins = Path(os.environ["ATLAS_OOT_BIN_DIR"])
    geometry = TileABI.selected(design, bins)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    codes = np.array([0, 8, 30, 44, 53, 55, 56, 68, 162, 181, 184, 193], np.uint8)
    lhs, rhs = (rng.choice(codes, (rows, k)) for rows in (m, n))
    # For segmented K, ensure a nonzero partial has to survive a final zero
    # panel. A different row (when present) exercises a fully zero result.
    if k > 768:
        lhs[0, 768:] = 0
    if m > 1:
        lhs[-1] = 0
    np.savez(out / "inputs.npz", lhs=lhs, rhs=rhs)
    expected = oracle(lhs, rhs)
    reports, cache = {}, {}
    for name, enabled in (("baseline", False), ("grouped", True)):
        tiles = {}
        plan, selected = application._select_tiles(design, geometry, n, k, out / "images", tiles,
                                                   onchip=False, cache=cache, enabled=enabled)
        keys = list(tiles)
        _, images, ports = zip(*tiles.values(), strict=True)
        segments = [(p, s, plan.groups) for p, s in plan.segments]
        assert selected == [keys.index(segment) for segment in segments]
        reports[name] = measure(application, geometry, args.shape, keys, segments,
                                images, ports, lhs, rhs, expected, out / name, execute, groups=plan.groups)
        reports[name]["selection"] = plan.record()
        reports[name]["utilization"] = summarize(reports[name]["device_stats"], dict(mxu0=0, mxu1=m*n*k))
        rows = (m + geometry.tile_m - 1) // geometry.tile_m
        if (reports[name]["launches"] != rows * plan.launches
                or reports[name]["device_dma_read_bytes"] != rows * plan.read_bytes
                or reports[name]["device_dma_write_bytes"] != rows * plan.write_bytes):
            raise ValueError("executed launches or DMA counts differ from the selected deployment plan")
        reports[name]["images"] = [dict(key=key, program_sha256=sha256(image).hexdigest(), ports=port)
                                  for key, image, port in zip(keys, images, ports, strict=True)]
    if reports["baseline"]["output_sha256"] != reports["grouped"]["output_sha256"]:
        raise ValueError("grouping changed the logical contraction output")
    report = dict(schema="atlas.penguin-deployment-profile.v1", shape=args.shape, seed=args.seed,
                  scope="Actual deployment selector, compiler and C callbacks; synthetic contraction inputs",
                  provenance=dict(atlas=revision(ROOT), penguin=runner, design_sha256=design.sha256,
                                  compiler_inputs=_compiler_inputs(),
                                  authored_application_sha256=digest(Path(application.__file__)),
                                  oracle_sha256=digest(ROOT / "python/atlas_mlir_native/mxu1_lane.py"),
                                  inputs_sha256=digest(out / "inputs.npz"), evaluator_sha256=digest(Path(__file__)),
                                  tools={name: digest(bins / name) for name in ("atlas-opt", "atlas-emit")}),
                  measurements=reports)
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: {key: value for key, value in result.items() if key not in ("device_stats", "images")}
                      for name, result in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
