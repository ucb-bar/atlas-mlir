import json
from pathlib import Path
from types import SimpleNamespace

from m2m import convert
from merlin.contracts import load_design
import numpy as np
import pytest
import torch

from atlas_mlir_native.mixed import compile_mixed, load_mixed
from atlas_mlir_native.mxu1_capture import recipe


@pytest.fixture
def calculation(tmp_path):
    class Work(torch.nn.Module):
        def forward(self, a, b):
            return (a @ b) + 2.

    design = load_design(Path(__file__).resolve().parents[2] / "merlin/examples/designs/atlas/spec")
    args = (torch.tensor([[0., 1.], [-1., 1.]]), torch.tensor([[2., 1.], [1., -1.]]))
    source = tmp_path / "unrelated_name.mlir"
    source.write_text(convert(Work(), args).mlir_text)
    return source, design, args


def test_same_source_reloads_under_two_explicit_policies(calculation, tmp_path):
    source, design, args = calculation
    for name, precision, expected in (("host", None, 0), ("quantized", recipe(design), 1)):
        out = tmp_path / name
        compile_mixed(source, out, design=design, recipe=precision)
        linked = load_mixed(source, out)
        assert sum(r["target"] == "device" for r in linked.manifest["regions"]) == expected
        if not expected:
            result, evidence = linked.run([x.numpy() for x in args], SimpleNamespace(design=design))
            np.testing.assert_array_equal(result, (args[0] @ args[1] + 2).numpy())
            assert evidence["region_counts"] == {"host": 1}
            with pytest.raises(ValueError, match="ABI"):
                linked.run([args[0].double().numpy(), args[1].numpy()], SimpleNamespace(design=design))


def test_rejects_edited_partition_and_unrelated_precision(calculation, tmp_path):
    source, design, _ = calculation
    out = tmp_path / "build"
    policy = recipe(design)
    with pytest.raises(ValueError, match="precision"):
        compile_mixed(source, out, design=design, recipe={**policy, "quantizer": "another"})
    assert not out.exists()
    compile_mixed(source, out, design=design, recipe=policy)
    manifest = out / "program.json"
    saved = json.loads(manifest.read_text())
    altered = json.loads(manifest.read_text())
    altered["regions"].reverse()
    manifest.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="placement"):
        load_mixed(source, out)
    manifest.write_text(json.dumps(saved))
    file = out / "program.mlir"
    file.write_text(file.read_text().replace("host_batch_norm", "invalid") + "\n")
    with pytest.raises(ValueError, match="placement"):
        load_mixed(source, out)


def test_no_pattern_or_opaque_fallback_for_external_call(calculation, tmp_path):
    _, design, _ = calculation
    source = tmp_path / "opaque.mlir"
    source.write_text('''builtin.module {
      func.func private @unknown(tensor<1xf32>) -> tensor<1xf32>
      func.func @main(%a: tensor<1xf32>) -> tensor<1xf32> {
        %r = func.call @unknown(%a) : (tensor<1xf32>) -> tensor<1xf32>
        func.return %r : tensor<1xf32>
      }
    }''')
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="external call"):
        compile_mixed(source, out, design=design)
    assert not out.exists()


def test_runtime_forwards_and_reuses_live_results(calculation, tmp_path):
    """Caller-owned state and an untouched return both survive a compiled phase."""
    _, design, _ = calculation

    class Update(torch.nn.Module):
        def forward(self, state, increment):
            return state + increment, increment

    a = torch.tensor([1., -5.])
    b = torch.tensor([3., 2.])
    source = tmp_path / "update.mlir"
    source.write_text(convert(Update(), (a, b)).mlir_text)
    out = tmp_path / "compiled-update"
    compile_mixed(source, out, design=design)
    phase = load_mixed(source, out)
    executor = SimpleNamespace(design=design)
    first, _ = phase.run([a.numpy(), b.numpy()], executor)
    second, trace = phase.run(first, executor)

    np.testing.assert_array_equal(second[0], (a + b + b).numpy())
    np.testing.assert_array_equal(second[1], b.numpy())
    assert trace["regions_executed"] == 1
