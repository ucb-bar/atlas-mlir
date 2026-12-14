#!/usr/bin/env python3
"""Measure a Merlin whole-interface dispatch trial using the selected Atlas Arc core."""

import json
import os
from pathlib import Path
import sys
import tempfile

from check_compiled_tile import check
from compile import ROOT, compile_image

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.contracts import load_design
from merlin.oot.repository.hooks import context, load, recipe_of
from merlin.oot.repository.manifest import load as load_manifest
from merlin.verification.numerical import load_program


def measure(request):
    if request.get("schema") != "merlin.dispatch_trial.v1" or request.get("scope") != "whole_program":
        raise ValueError("expected a whole-program Merlin dispatch request")
    bundle = Path(request["bundle"])
    interface = Path(request["interface"])
    if (sha256_file(bundle / "bundle.json") != request["bundle_sha256"]
            or sha256_file(interface) != request["interface_sha256"]):
        raise ValueError("trial interface or PyTorch bundle differs from its pin")
    spec = Path(os.environ["MERLIN_ATLAS_MEASURE_SPEC"])
    if load_design(spec).sha256 != request["designs"].get("atlas"):
        raise ValueError("trial does not select the configured Atlas design")

    modelir, model, state = (Path(os.environ[key]).resolve(strict=True) for key in
                            ("ATLAS_MODELIR_ROOT", "ATLAS_ARC_MODEL", "ATLAS_ARC_STATE"))
    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin"))
    tensors = load_program(bundle, request["program"], io_only=True)
    if request["normalized"]["weight_layouts"]:
        from merlin.compiler.normalize.weights import WeightLayout, bind_layouts

        layouts = [WeightLayout(row["argument"], row["name"], tuple(row["permutation"]),
                                tuple(row["stored_shape"]), tuple(row["bound_shape"]))
                   for row in request["normalized"]["weight_layouts"]]
        arguments = bind_layouts(layouts, tensors.arguments)
    else:
        arguments = tensors.arguments
    with tempfile.TemporaryDirectory(prefix="atlas-dispatch-") as temporary:
        directory = Path(temporary)
        selected = directory / "context.json"
        selected.write_text(json.dumps(context(load(ROOT, load_manifest(ROOT)), recipe=recipe_of(bundle),
                                               designs={"atlas": str(spec.resolve())})))
        compiled = directory / "compiled"
        compile_image(interface, selected, compiled, tools)
        record = json.loads((compiled / "compile.json").read_text())
        desired = [row["id"] for row in request.get("tile_reuse", ())]
        applied = [row["id"] for row in record["physical_weight_residency"] + record.get("physical_partial_residency", [])]
        if applied != desired:
            raise ValueError("encoded residency does not match the trial")
        receipt = check(compiled, [arg.tobytes() for arg in arguments],
                        [golden.tobytes() for golden in tensors.goldens], directory / "arc",
                        modelir=modelir, model=model, state=state)

    identity = [receipt["arc_model_sha256"], receipt["arc_state_sha256"], request["designs"]["atlas"],
                *(sha256_file(tools / name) for name in ("atlas-opt", "atlas-emit")),
                *(sha256_file(ROOT / "tools" / name) for name in ("compile.py", "check_compiled_tile.py"))]
    return {"schema": "merlin.dispatch_measurement.v1", "trial_sha256": request["trial_sha256"],
            "exact": receipt["passed"], "cycles": receipt["core_cycles"],
            "context_sha256": canonical_sha256(identity), "engine": "circt-arc", "fidelity": "cycle-accurate",
            "device_image_sha256": receipt["image_sha256"], "dma_read_beats": receipt["dma_read_beats"]}


if __name__ == "__main__":
    try:
        print(json.dumps(measure(json.loads(Path(sys.argv[1]).read_text()))))
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        sys.exit(f"Atlas dispatch measurement: {error}")
