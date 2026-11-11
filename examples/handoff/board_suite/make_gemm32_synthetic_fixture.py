#!/usr/bin/env python3
"""Create a deterministic unity-scale FP8 GEMM panel for offline harness checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    task = Path(__file__).resolve().parents[4]
    out = args.out.resolve()
    if not out.is_relative_to(task):
        raise ValueError("output must be task-local")
    out.mkdir(parents=True, exist_ok=False)
    activation = np.full((32, 32), 0x38, dtype=np.uint8)
    weight = np.full((32, 32), 0x38, dtype=np.uint8)
    expected = np.full((32, 32), 0x4200, dtype="<u2")
    fixture = out / "panel.npz"
    np.savez(fixture, activation_fp8=activation, weight_fp8=weight,
             expected_bf16_words=expected)
    sha = lambda raw: hashlib.sha256(raw).hexdigest()
    receipt = {
        "schema": "atlas.synthetic_gemm32_panel.v1",
        "panel_mnk": [32, 32, 32],
        "activation_e8m0_code": 127,
        "weight_e8m0_code": 127,
        "oracle": "atlas_exact_fp8_ones_bf16_32",
        "ready_for_board": True,
        "fixture_sha256": sha(fixture.read_bytes()),
        "arrays": {
            name: {"shape": [32, 32], "sha256": sha(array.tobytes())}
            for name, array in (("activation_fp8", activation),
                                ("weight_fp8", weight),
                                ("expected_bf16_words", expected))
        },
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(fixture)


if __name__ == "__main__":
    main()
