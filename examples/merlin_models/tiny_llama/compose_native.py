"""Compose two verified TinyLlama phases and their static K/V writes into one application."""

import argparse
from collections import Counter
from pathlib import Path

from atlas_mlir_native.compose_native import prepare_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compile-f2", action="store_true",
                        help="publish native host objects and Atlas images for the selected F2 profile")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    mixed, _ = prepare_session(args.root, args.out)
    print({
        "inputs": len(mixed.adapter.inputs),
        "constants": len(mixed.adapter.constants),
        "constant_bytes": sum(value.nbytes for value in mixed.adapter.constants.values()),
        "outputs": len(mixed.adapter.returns),
        "regions": dict(Counter(step.target for step in mixed.graph.steps)),
        "mlir": mixed.source_mlir_sha256,
        "program": mixed.program_sha256,
    }, flush=True)
    if args.compile_f2:
        from atlas_mlir.deploy import Refusal
        from atlas_mlir.deploy_authored import deployment_design
        from atlas_mlir.deploy_session import publish_f2
        from atlas_mlir.deployment_pmu import export_profile

        selection = export_profile(args.root)
        if selection is None:
            raise Refusal("F2 publication requires a staged F2 memory profile")
        profile, _ = selection
        publish_f2(mixed, args.out, profile=profile, design=deployment_design(profile))


if __name__ == "__main__":
    main()
