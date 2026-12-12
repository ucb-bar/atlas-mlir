import json
import os
from pathlib import Path
from types import SimpleNamespace

from m2m import convert
from m2m.bundle import write_manifest, write_program
from merlin.compiler.frontend import BundleError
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

    assert os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec"
    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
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


def test_manifest_without_affine_views_reloads_unchanged(tmp_path, monkeypatch):
    from atlas_mlir_native import mixed
    from atlas_mlir_native.mixed_authored import AuthoredSource

    class Source(AuthoredSource):
        device_operations = ("func.call",)

        def implementation(self, op, decls):
            return op.name if op.name in self.device_operations else None

    source = tmp_path / "views.mlir"
    source.write_text("""builtin.module {
      func.func private @make() -> tensor<2x4xi32>
      func.func private @read(tensor<8xi32>, tensor<1x4xi32>) -> tensor<4xi32>
      func.func @main() -> tensor<4xi32> {
        %base = func.call @make() : () -> tensor<2x4xi32>
        %flat = tensor.collapse_shape %base [[0, 1]] {prov.aten = "aten.reshape.default"}
          : tensor<2x4xi32> into tensor<8xi32>
        %half = tensor.extract_slice %base[1, 0] [1, 4] [1, 1] {prov.aten = "aten.slice.Tensor"}
          : tensor<2x4xi32> to tensor<1x4xi32>
        %out = func.call @read(%flat, %half) : (tensor<8xi32>, tensor<1x4xi32>) -> tensor<4xi32>
        func.return %out : tensor<4xi32>
      }
    }""")
    # Isolate the typed placement from capture and target image preparation.
    def typed_source(forward):
        def bind(path, _output, *, build, manifest, design, views=False):
            return Source(path, arguments=(), values=(), receipt={"atlas": {"calls": []}},
                          image_selection=SimpleNamespace(onchip=False, excluded=frozenset(), optional=set()),
                          views=forward if build else views)
        return bind

    design = SimpleNamespace(sha256="test")
    output = tmp_path / "pinned"
    monkeypatch.setattr(mixed, "_source", typed_source(False))
    compile_mixed(source, output, design=design)

    monkeypatch.setattr(mixed, "_source", typed_source(True))
    reloaded = load_mixed(source, output)
    assert "affine_views" not in reloaded.manifest and reloaded.graph.aliases == {}
    assert [region["target"] for region in reloaded.manifest["regions"]] == ["device", "host", "device"]

    upgraded = tmp_path / "affine"
    compile_mixed(source, upgraded, design=design)
    assert set(load_mixed(source, upgraded).manifest["affine_views"]) == {"op1_0", "op2_0"}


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


def test_bundle_handoff_keeps_lifted_tensors_and_refuses_tampering(calculation, tmp_path, monkeypatch):
    class Bound(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("offset", torch.tensor([2., -4.]), persistent=False)
            self.scale = torch.tensor([3., 5.])

        def forward(self, x):
            return x * self.scale, x + self.offset

    _, design, _ = calculation
    model = Bound()
    x = torch.tensor([7., -2.])
    converted = convert(model, (x,))
    bundle = tmp_path / "bundle"
    directory = bundle / "programs" / "selected"
    program = write_program(directory, mlir_text=converted.mlir_text, arguments=converted.arguments,
                            outputs=model(x))
    write_manifest(bundle, {"format": "fp32", "workload": {"name": "mixed"}, "programs": [
        {"name": "selected", "dir": "programs/selected", **program}]})

    from merlin.verification import numerical

    argument_files = {row["source"] for row in program["arguments"]}

    def arguments_only(read):
        def read_argument_archive(path):
            assert path.name in argument_files, "mixed compilation must only materialize arguments"
            return read(path)
        return read_argument_archive

    monkeypatch.setattr(numerical, "read_npz", arguments_only(numerical.read_npz))
    monkeypatch.setattr(numerical, "read_safetensors", arguments_only(numerical.read_safetensors))
    output = tmp_path / "linked"
    compile_mixed(bundle, output, design=design, program="selected")
    linked = load_mixed(bundle, output)
    np.testing.assert_array_equal(linked.fixture[0], x.numpy())
    assert len(linked.manifest["bindings"]) == 2
    fresh_input = torch.tensor([-1., 8.])
    values, evidence = linked.run([fresh_input.numpy()], SimpleNamespace(design=design))
    for actual, expected in zip(values, model(fresh_input), strict=True):
        np.testing.assert_array_equal(actual, expected.numpy())
    assert evidence["region_counts"] == {"host": 1}

    weight_file = directory / "weights.safetensors"
    weight_file.write_bytes(weight_file.read_bytes() + b"x")
    with pytest.raises(BundleError, match="weights.safetensors differs from its recorded sha256"):
        load_mixed(bundle, output)
