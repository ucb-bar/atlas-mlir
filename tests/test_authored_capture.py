"""Check real saved exports at the typed capture and placement boundaries."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from atlas_mlir_native.authored_capture import capture_authored
from atlas_mlir_native.mixed import compile_mixed
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.source_ops import Atlas
from merlin.contracts import load_design
from merlin.compiler.frontend import open_bundle
from merlin.verification.numerical import load_arguments


def test_typed_capture_refuses_rebound_weight(tmp_path):
    if not (fixtures := os.environ.get("ATLAS_AUTHORED_EXPORTS")):
        pytest.skip("set ATLAS_AUTHORED_EXPORTS to the K32 and K64 archive root")
    root = capture_authored(Path(fixtures) / "k64", tmp_path / "authored")
    binding = json.loads((root.parent / "source.json").read_text())["adapter"]
    mixed = tmp_path / "mixed"
    compile_mixed(root, mixed, design=load_design(Path(os.environ["MERLIN_OOT_DESIGN"])),
                  program="forward", authored=True, policy_sha=binding["policy_sha256"])
    program = open_bundle(root, dialects=(Atlas,)).program("forward")
    changed = [replace(arg, target="linear.weight_codes") if arg.target == "linear.bias" else arg
               for arg in program.arguments]
    with pytest.raises(ValueError, match="authenticated argument"):
        AuthoredSource(mixed / "program.mlir", arguments=changed, values=load_arguments(program), receipt=binding)
