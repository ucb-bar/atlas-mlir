"""Capture and inspect the numerical contract consumed by the Atlas OOT compiler."""

from atlas_mlir_native import mxu1_capture
from atlas_mlir_native.tile_abi import MAPPINGS

DESCRIPTIONS = {"mxu0_matmul": "mxu0_matmul / systolic cap448 / signed power-of-two exponents / BF16 per step",
                "mxu1_matmul": "mxu1_matmul / model47 cap448 / signed power-of-two exponents / BF16 K32"}


def recipe_for(design, mapping):
    """Return the native compiler's numerical policy for a design mapping."""
    if mapping not in MAPPINGS.values():
        raise ValueError(f"the native Atlas OOT compiler does not implement {mapping}")
    return mxu1_capture.recipe(design, mapping)


def capture_section(oot, design, mapping, lhs, rhs, directory):
    """Encode logical float32 panels A[M,K] and B[K,N] and capture a typed device tile."""
    if mapping not in MAPPINGS.values():
        raise ValueError(f"the native Atlas OOT compiler does not implement {mapping}")
    return mxu1_capture.capture(oot, design, lhs, rhs, directory, mapping=mapping)


def capture_full_reduction(oot, design, mapping, lhs, rhs, directory):
    """Observe entire logical source operands and execute a 32x32 output tile across all of K."""
    if mapping not in MAPPINGS.values():
        raise ValueError(f"the native Atlas OOT compiler does not implement {mapping}")
    return mxu1_capture.capture(oot, design, lhs, rhs, directory, mapping=mapping, full_reduction=True)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from merlin.contracts import load_design
    from merlin.oot.repository.scheme_contracts import SCHEMA, contract_digest

    parser = argparse.ArgumentParser(description="Inspect the Atlas OOT recipe digests for a selected design")
    parser.add_argument("design", type=Path)
    args = parser.parse_args()
    design = load_design(args.design)
    from merlin.compiler.interface.tiles import reference_recipe

    contracts = {contract_digest(recipe_for(design, mapping)): DESCRIPTIONS[mapping] for mapping in sorted(DESCRIPTIONS)}
    contracts[contract_digest(reference_recipe(design, "mxu0_matmul"))] = (
        "mxu0_matmul / raw finite FP8 / per-step BF16 RNE / K32")
    print(json.dumps({"schema": SCHEMA, "design_sha256": design.sha256, "contracts": contracts}, indent=2))
