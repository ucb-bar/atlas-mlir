from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atlas_mlir_native.authored_constants import fold_constants, prove_constants
from atlas_mlir_native.authored_gather import gather_sites
from atlas_mlir_native.reference_eval.constant_rows import authenticate_constant_rows
from atlas_mlir_native.reference_eval.gather_rows import authenticate_gather_rows, gather_map


class Indexed(torch.nn.Module):
    def forward(self, data, indices):
        ramp = torch.arange(1, 7, 2)
        mask = torch.cumsum(torch.diff(ramp, prepend=ramp[:1]) != 1, 0)
        return data[ramp], torch.embedding(data, ramp), data[indices], mask


def test_closed_mask_and_indices_ignore_runtime_inputs():
    data = torch.arange(8 * 32, dtype=torch.int32).reshape(8, 32)
    indices = torch.tensor([0, 1, 2])
    saved = torch.export.export(Indexed(), (data, indices))
    proof = prove_constants(saved.graph)
    assert {str(node.target) for node in proof} >= {"aten.diff.default", "aten.cumsum.default"}
    gathers = gather_sites(saved.graph, proof)
    assert sorted(claim["target"] for claim in gathers.values()) == ["aten.embedding.default", "aten.index.Tensor"]
    receipt = fold_constants(saved, (), proof)
    assert receipt
    saved.validate()
    for args in ((data, indices), (data.flip(0), indices.flip(0))):
        for folded, original in zip(saved.module()(*args), Indexed()(*args), strict=True):
            assert torch.equal(folded, original)


def test_unproved_and_out_of_bounds_gather_maps_refuse():
    for indices in ([1, 3, 4], [1, 8], [-1, 2]):
        with pytest.raises(ValueError):
            gather_map("aten.index.Tensor", (8, 32), "i32", [np.asarray(indices, dtype="int64")],
                       (len(indices), 32))


def test_mutable_source_is_never_lifted():
    class Writes(torch.nn.Module):
        def forward(self, data):
            ramp = torch.arange(8)
            ramp[0:1].copy_(data)
            return ramp + 0

    saved = torch.export.export(Writes(), (torch.ones(1, dtype=torch.int64),))
    assert not prove_constants(saved.graph)


def _serialized_nodes(archive, *arguments):
    from atlas_mlir_native.export_loader import TensorRecord
    from atlas_mlir_native.reference_eval.export_io import export_sources

    fixtures = []
    for name, value, dtype in arguments:
        payload = value.numpy().tobytes()
        path = archive.with_name(f"{name}.raw")
        path.write_bytes(payload)
        fixtures.append(TensorRecord(name, dtype, tuple(value.shape), path, 0, len(payload)))
    bundle = SimpleNamespace(graph_path=archive, fixtures=[SimpleNamespace(inputs=fixtures)],
                             verify_unchanged=lambda: None)
    nodes, _, _ = export_sources(bundle)
    return nodes


@pytest.mark.parametrize("alias", [
    lambda value: torch.ops.aten._unsafe_view.default(value, value.shape),
    lambda value: torch.ops.aten.dropout.default(value, 0.5, False),
    torch.ops.aten.atleast_1d.default,
], ids=["unsafe-view", "dropout", "atleast-1d"])
def test_unannotated_alias_write_invalidates_constant_and_static_gather(tmp_path, alias):
    class Writes(torch.nn.Module):
        def forward(self, table, live):
            scalar_ramp = torch.arange(8)
            alias(scalar_ramp)[:1].copy_(live + 17)
            ramp = torch.arange(1, 7, 2)
            alias(ramp)[:].copy_(live + torch.tensor([0, 2, 4]))
            return table[ramp], scalar_ramp + 0

    table = torch.arange(8 * 32, dtype=torch.int32).reshape(8, 32)
    live = torch.tensor([0])
    saved = torch.export.export(Writes(), (table, live), strict=False)
    archive = tmp_path / "model.pt2"
    torch.export.save(saved, archive)
    for source in (saved, torch.export.load(archive)):
        proof = prove_constants(source.graph)
        assert not gather_sites(source.graph, proof)
        assert not fold_constants(source, (), proof)
        torch.testing.assert_close(source.module()(table, live),
                                   (table[[0, 2, 4]], torch.tensor([17, 1, 2, 3, 4, 5, 6, 7])))
    nodes = _serialized_nodes(archive, ("table", table, "I32"), ("live", live, "I64"))
    ramp, = [node for node in nodes if node["target"] == "aten.arange.start_step"]
    index, = [node for node in nodes if node["target"] == "aten.index.Tensor"]
    claim = dict(target=ramp["target"], operands=[], dtype="i64", shape=[3],
                 sha256=sha256(np.asarray([1, 3, 5], dtype="<i8").tobytes()).hexdigest())
    with pytest.raises(ValueError, match="storage can be written"):
        authenticate_constant_rows(nodes, {ramp["results"][0]["id"].removeprefix("value:"): claim})
    with pytest.raises(ValueError, match="index storage can be written"):
        authenticate_gather_rows(nodes, {index["results"][0]["id"].removeprefix("value:"): {}}, {})


@pytest.mark.parametrize("offset", [0, 2])
def test_constant_slice_keeps_backing_storage_for_live_view(tmp_path, offset):
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text

    class View(torch.nn.Module):
        def forward(self, live):
            sliced = torch.arange(8)[offset:offset + 4]
            return sliced.as_strided((4,), (1,), offset) + live

    live = torch.tensor([5, 4, 3, 2])
    saved = torch.export.export(View(), (live,), strict=False)
    archive = tmp_path / "model.pt2"
    torch.export.save(saved, archive)
    for source in (saved, torch.export.load(archive)):
        proof = prove_constants(source.graph)
        assert all(str(node.target) != "aten.slice.Tensor" for node in proof)
        fold_constants(source, (), proof)
        source.validate()
        assert torch.equal(source.module()(live), View()(live))
    compiled = _convert_exported_program(saved, (live,), conv_lowering=None, decompositions=None)
    assert "aten_as_strided_default" not in module_to_text(compiled.module)
    nodes = _serialized_nodes(archive, ("live", live, "I64"))
    ramp, sliced = [node for node in nodes if node["target"] in {"aten.arange.default", "aten.slice.Tensor"}]
    ramp_name, slice_name = (node["results"][0]["id"].removeprefix("value:") for node in (ramp, sliced))
    claims = {
        ramp_name: dict(target=ramp["target"], operands=[], dtype="i64", shape=[8],
                        sha256=sha256(np.arange(8, dtype="<i8").tobytes()).hexdigest()),
        slice_name: dict(target=sliced["target"], operands=[ramp_name], dtype="i64", shape=[4],
                         sha256=sha256(np.arange(offset, offset + 4, dtype="<i8").tobytes()).hexdigest(),
                         binding="_atlas_constant_slice"),
    }
    with pytest.raises(ValueError, match="binding loses source storage geometry"):
        authenticate_constant_rows(nodes, claims)


@pytest.mark.parametrize("dtype", ("bool", "u8", "i32", "i64", "f32"))
def test_counted_gather_has_exact_positive_and_byte_mutation(tmp_path, dtype):
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_gather import _plan, gather_phase
    from atlas_mlir_native.authored_images import ImageSelection
    from merlin.compiler.semantic.model import IndexMap

    indices = np.asarray([1, 3, 5], dtype="<i8")
    mapping = gather_map("aten.index.Tensor", (8, 32), dtype, [indices], (3, 32))
    plan = _plan((8, 32), (3, 32), IndexMap.from_record(mapping), dtype)
    selection = ImageSelection(deployment_design(None), bin_dir())
    assert selection.allows(gather_phase, plan, "proof")
    tiles = selection.publication(selection.design, selection.binaries, onchip=False, target_memory=None)
    _, launches, dma = gather_phase(tiles, plan, "test_gather")
    _, image, ([source], output), _, _ = next(iter(tiles.values()))
    storage = {"bool": "?", "u8": "u1", "i32": "<i4", "i64": "<i8", "f32": "<f4"}[dtype]
    data = np.arange(8 * 32).reshape(8, 32).astype(storage)
    binary = penguin_identity()["binary"]
    offset = 32 * data.itemsize
    before = data.tobytes()
    positive = None
    for mutate in (False, True):
        if mutate:
            data.view("u1").reshape(-1)[offset] ^= 1
            assert sum(a != b for a, b in zip(before, data.tobytes(), strict=True)) == 1
        run = run_program(image, binary=binary, scratch=tmp_path, interlocked=True,
                          dram=[(source["address"], data.tobytes())],
                          dump_dram=[(output["address"], output["bytes"])])
        assert run.halted and run.dram == [data[indices].tobytes()]
        assert launches == [0] and dma == output["bytes"]
        assert sum(event["bytes"] for event in run.dma if event["op"] == "store") == dma
        assert sum(event["bytes"] for event in run.dma if event["op"] == "load") == dma
        if mutate:
            assert run.dram != positive
        else:
            positive = run.dram


def test_prepared_static_gathers_claim_only_proved_images(tmp_path):
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text

    from atlas_mlir_native.mixed_authored import AuthoredSource

    data = torch.arange(8 * 32, dtype=torch.int32).reshape(8, 32)
    indices = torch.tensor([0, 1, 2])
    saved = torch.export.export(Indexed(), (data, indices))
    proof = prove_constants(saved.graph)
    gathers = gather_sites(saved.graph, proof)
    retained = sorted({(name, 0) for site, claim in gathers.items()
                       for name in (site, claim["source"], *claim["indices"])})
    constants = fold_constants(saved, retained, proof)
    compiled = _convert_exported_program(saved, (data, indices), conv_lowering=None, decompositions=None,
                                         source_results=retained)
    path = tmp_path / "gathers.mlir"
    path.write_text(module_to_text(compiled.module))
    receipt = {"atlas": {"calls": [], "static_gathers": gathers, "folded_constants": constants}}
    values = [arg.value.numpy() for arg in compiled.arguments]

    for allowed in (True, False):
        selection = SimpleNamespace(allows=lambda *_args, **_kwargs: allowed, onchip=False, optional={}, excluded=set())
        adapter = AuthoredSource(path, arguments=compiled.arguments, values=values, receipt=receipt,
                                 image_selection=selection)
        assert len(adapter.gathers) == (2 if allowed else 0)
        assert sum(command["target"] == "device" for command in adapter.commands) == (2 if allowed else 0)
