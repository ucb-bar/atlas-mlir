"""Forward a view only after the AuthoredSource reader's image passes proof."""
import json
import os

import pytest
import torch
from m2m import convert
from m2m.ir.text import module_to_text
from merlin.contracts import load_design

from atlas_mlir.toolchain import bin_dir, data_root
from atlas_mlir_native import device_image
from atlas_mlir_native.authored_application import publish_application
from atlas_mlir_native.authored_capture import _live_export_nodes
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.dense_alias import IMPLEMENTATION, saved_sites
from atlas_mlir_native.mixed import MixedProgram, _describe
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.model_import import decompositions


def test_refused_vpu_reader_keeps_strided_slice(tmp_path, monkeypatch):
    class Probe(torch.nn.Module):
        def forward(self, x):
            return x.relu()[:, 16:].neg()

    args = (torch.arange(-32, 32, dtype=torch.bfloat16).reshape(2, 32),)
    exported = torch.export.export(Probe(), args)
    imported = convert(exported, args, decompositions=decompositions())
    path = tmp_path / "probe.mlir"
    path.write_text(module_to_text(imported.module))
    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    binaries = bin_dir()

    def bind():
        adapter = AuthoredSource(path, arguments=imported.arguments, values=args,
                                 receipt={"atlas": {"calls": []}}, image_selection=ImageSelection(design, binaries))
        return adapter, _describe(adapter, views=True)

    admitted, placed = bind()
    reader, = [row for row in placed["instructions"] if row["op"] == "aten.neg.default"]
    view, = reader["reads"]
    assert reader["target"] == "device"
    assert placed["affine_views"][view]["offset"] == 16
    assert placed["affine_views"][view]["strides"] == [32, 1]
    assert not any(view in row["writes"] for row in placed["instructions"])

    original = device_image.prove_instruction_budget
    refusals = []

    def refuse_reader(work, binaries):
        if 'kind = "sub"' in (work / "virtual.mlir").read_text():
            refusals.append(work)
            raise ValueError("injected negation image refusal")
        original(work, binaries)

    monkeypatch.setattr(device_image, "prove_instruction_budget", refuse_reader)
    fallback, materialized = bind()
    assert len(refusals) == 1
    assert view not in materialized.get("affine_views", {})
    slice_row, = [row for row in materialized["instructions"] if view in row["writes"]]
    assert slice_row["target"] == "host" and slice_row["op"] == "tensor.extract_slice"
    targets = {row["key"]: row["target"] for row in materialized["instructions"]}
    assert targets[reader["key"]] == "host"

    def refuse_rebuild(*args, **kwargs):
        pytest.fail("publication must use the previously proved images")

    monkeypatch.setattr(device_image, "prove_instruction_budget", refuse_rebuild)
    for name, adapter, manifest, image_count in (
        ("affine", admitted, placed, 2),
        ("fallback", fallback, materialized, 1),
    ):
        output = tmp_path / name / "application"
        publish_application(MixedProgram(adapter, manifest, "test"), design, output, clock=1, binaries=binaries,
                            runtime=data_root() / "runtime")
        deployment = json.loads((output / "deployment.json").read_bytes())
        assert len(deployment["provider"]["images"]) == image_count


def test_view_over_dense_alias_stays_on_host(tmp_path):
    from m2m.api import _convert_exported_program

    class Probe(torch.nn.Module):
        def forward(self, x):
            return x.unsqueeze(0)[..., 16:].neg()

    args = (torch.arange(-32, 32, dtype=torch.bfloat16).reshape(2, 32),)
    saved = torch.export.export(Probe(), args)
    sites = saved_sites(saved, _live_export_nodes(saved))
    (site, binding), = sites.items()
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions(),
                                         source_results=((site, 0), (binding["operand"], 0)))
    path = tmp_path / "probe.mlir"
    path.write_text(module_to_text(imported.module))
    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    adapter = AuthoredSource(path, arguments=imported.arguments, values=args,
                             receipt={"atlas": {"calls": [], "dense_alias_sites": sites}},
                             image_selection=ImageSelection(design, bin_dir()))
    placed = _describe(adapter, views=True)
    output = tmp_path / "application"
    publish_application(MixedProgram(adapter, placed, "test"), design, output, clock=1, binaries=bin_dir(),
                        runtime=data_root() / "runtime")
    assert json.loads((output / "deployment.json").read_bytes())["provider"]["images"]
    targets = {row["op"]: row["target"] for row in placed["instructions"]}
    assert targets == {IMPLEMENTATION: "device", "tensor.extract_slice": "host", "aten.neg.default": "device"}
    assert placed["affine_views"] == {}
