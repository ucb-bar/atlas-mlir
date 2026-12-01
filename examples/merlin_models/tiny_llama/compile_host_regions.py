"""Compile the host regions of a saved, typed Atlas phase to RV64 and record refusals."""

import argparse
import json
from pathlib import Path

from atlas_mlir_native.authored_host import compile_region
from atlas_mlir_native.mixed_authored import TypedSource
from atlas_mlir_native.native_fx import load_plan
from merlin.runtime import assemble_regions
from merlin.runtime.host_phase import HostProfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    _, source_digest = load_plan(args.phase)
    source = args.phase / "model2mlir"
    if json.loads((source / "import.json").read_text())["opaque_host_calls"]:
        raise ValueError("native outlining requires a fully typed source phase")
    # The import receipt authenticates the typed IR. This probe checks region
    # code generation and does not bind model weights, inputs, or expected outputs.
    adapter = TypedSource(source / "model.mlir")
    regions = assemble_regions(adapter.commands, adapter.returns, inputs=adapter.inputs)
    profile = HostProfile.load(Path(__file__).resolve().parents[3])
    args.out.mkdir(parents=True)
    result = {"mlir_sha256": source_digest, "regions": []}
    for index, region in enumerate(regions):
        if region["target"] != "host" or any(key in adapter.intrinsics for key in region["operations"]):
            continue
        row = {"index": index, "operations": region["operations"]}
        try:
            reads = [adapter.slots[key] for key in region["inputs"]]
            writes = [adapter.slots[key] for key in region["outputs"]]
            operations = [adapter.nodes[key] for key in region["operations"]]
            obj, _, _ = compile_region(args.out / str(index), f"atlas_phase_{index}", reads, writes, operations, profile)
            row["object"] = str(obj.relative_to(args.out))
        except (ValueError, RuntimeError, AttributeError) as error:
            row["error"] = str(error)
        result["regions"].append(row)
    (args.out / "host-regions.json").write_text(json.dumps(result, indent=2) + "\n")
    return any("error" in row for row in result["regions"])


if __name__ == "__main__":
    raise SystemExit(main())
