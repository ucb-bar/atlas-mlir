"""Write the numerical recipes that the Atlas OOT compiler admits."""

from atlas_mlir_native import mxu1_capture


def schemes(design):
    """Return schemes.json for a design: the digest of every numerical recipe that this compiler admits for it."""
    from merlin.oot.repository.scheme_contracts import MULTI_DESIGN, contract_digest, design_schemes

    contracts = design_schemes(design)["contracts"] | {
        contract_digest(mxu1_capture.recipe(design)):
            "mxu1_matmul / model47 cap448 / signed power-of-two exponents / BF16 K32"}
    return {"schema": MULTI_DESIGN, "designs": {design.sha256: contracts}}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from merlin.contracts import load_design

    parser = argparse.ArgumentParser(description="Print schemes.json for a design, or write it")
    parser.add_argument("design", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(schemes(load_design(args.design)), indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
