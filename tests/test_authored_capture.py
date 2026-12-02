"""Check real saved exports at the typed capture and placement boundaries."""

import json
import os
import operator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from atlas_m2m_adapter.adapter import _authored_operand_source
from atlas_mlir_native.authored_capture import capture_authored
from atlas_mlir_native.mixed import compile_mixed
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.source_ops import Atlas
from merlin.contracts import load_design
from merlin.compiler.frontend import open_bundle
from merlin.verification.numerical import load_arguments


def test_identity_operand_keeps_tuple_producer_and_result():
    graph = torch.fx.Graph()
    pair = graph.placeholder("pair")
    pair.meta["val"] = (torch.zeros(2), torch.ones(2))
    result = graph.call_function(operator.getitem, (pair, 1))
    cast = graph.call_function(torch.ops.aten.to.dtype, (result, torch.float32))
    alias = graph.call_function(torch.ops.aten.alias.default, (cast,))
    for node in (result, cast, alias):
        node.meta["val"] = pair.meta["val"][1]
    assert _authored_operand_source(alias) == (pair, 1)

    cast.args = (result, torch.float64)
    cast.meta["val"] = alias.meta["val"] = torch.ones(2, dtype=torch.float64)
    assert _authored_operand_source(alias) == (cast, 0)

    alias.meta["val"] = torch.ones(1, dtype=torch.float64)
    assert _authored_operand_source(alias) == (alias, 0)


def _authored_fixture(name):
    fixtures = os.environ.get("ATLAS_AUTHORED_EXPORTS")
    path = Path(fixtures) / name if fixtures else None
    if path is None or not path.is_dir():
        message = f"authenticated {name} fixture is required in ATLAS_AUTHORED_EXPORTS"
        if os.environ.get("ATLAS_CHECKER_QUALIFICATION"):
            pytest.fail(message)
        pytest.skip(message)
    return path


def test_typed_capture_refuses_rebound_weight(tmp_path):
    root = capture_authored(_authored_fixture("k64"), tmp_path / "authored")
    binding = json.loads((root.parent / "source.json").read_text())["adapter"]
    mixed = tmp_path / "mixed"
    compile_mixed(root, mixed, design=load_design(Path(os.environ["MERLIN_OOT_DESIGN"])),
                  program="forward", authored=True, policy_sha=binding["policy_sha256"])
    program = open_bundle(root, dialects=(Atlas,)).program("forward")
    changed = [replace(arg, target="linear.weight_codes") if arg.target == "linear.bias" else arg
               for arg in program.arguments]
    with pytest.raises(ValueError, match="authenticated argument"):
        AuthoredSource(mixed / "program.mlir", arguments=changed, values=load_arguments(program), receipt=binding)


def test_mixed_compiler_binds_both_split_results(tmp_path):
    root = capture_authored(_authored_fixture("resize-split"), tmp_path / "authored")
    binding_path = root.parent / "source.json"
    binding = json.loads(binding_path.read_text())
    calls = binding["adapter"]["atlas"]["calls"]
    uses = [item for call in calls for item in call["operands"] if item["node_id"].startswith("split")]
    assert len({item["node_id"] for item in uses}) == 1
    assert [item["result_index"] for item in uses] == [0, 1]
    options = dict(design=load_design(Path(os.environ["MERLIN_OOT_DESIGN"])), program="forward",
                   authored=True, policy_sha=binding["adapter"]["policy_sha256"])
    compile_mixed(root, tmp_path / "mixed", **options)
    for i, use in enumerate(uses):
        original = use["result_index"]
        use["result_index"] = 1 - original
        binding_path.write_text(json.dumps(binding))
        with pytest.raises(ValueError, match="authenticated producer result"):
            compile_mixed(root, tmp_path / f"rebound_{i}", **options)
        use["result_index"] = original
