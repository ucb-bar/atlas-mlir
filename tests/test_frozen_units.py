"""Check export authority through authored placement and compiled, restored hardware words."""
from collections import Counter, OrderedDict
import copy
from contextlib import nullcontext
from functools import partial
import itertools
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import warnings

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import dropout, silu

from atlas_mlir.deploy import Refusal
from atlas_mlir.deploy_placed import PlacedStages
from atlas_mlir.exactness import goldens
from atlas_mlir.torchao import activate
from atlas_mlir_native import export_capture, mxu1_capture, row_capture, window_panels
from atlas_mlir_native.export_capture import (_cast, _crop, _matrix, _Reference, _signature_tables_once, assemble, capture,
                                              discharge_metadata_checks, lineage, panels, pure_program)
from atlas_mlir_native.export_loader import load_export
from atlas_mlir_native.window_panels import _MASKED, _PEAK, _blocks
from atlas_mlir_native.row_capture import spelled
from merlin.contracts import load_design
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import hooks
from merlin.verification.numerical import load_program
from merlin.verification.row_programs import RowPrograms
from test_mixed_matrix_image import ROOT, check_pair
from atlas_mlir.exactness.goldens import difference
from hashlib import sha256
from torch.export import ExportGraphSignature
from torch.fx.experimental.proxy_tensor import make_fx

design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
rows = RowPrograms(design)


def output_ports(value, authored):
    """Overlay a logical result on the authored output panels. Their padded tails are layout, not results."""
    *leading, width = value.shape
    full = _matrix(authored, width).clone()
    full[:math.prod(leading), :width] = value.reshape(-1, width)
    return panels(full)


def _export(path, *, width=32, allowed=None, sites=None, shape=None, row=None, before=False, module=None,
            shapes=None, dtype=torch.bfloat16, cases=None):
    activate()
    from exporter import quant_export
    from scripts.tile_flow.export_module import export_module

    def build():
        if module:
            layer = module()
            with torch.no_grad():
                layer.linear.weight[32:] *= 16
            return layer.to(dtype)
        if shape:
            layer = torch.nn.Linear(shape[-1], 50)
            with torch.no_grad():
                layer.weight[32:] *= 16  # a distinct exponent for the tail panel
            layers = [layer]
            if row is not None:
                layers.insert(0 if before else 1, row)
            return torch.nn.Sequential(*layers).bfloat16()
        if row is not None:
            return torch.nn.Sequential(torch.nn.Linear(32, 32, bias=False), row).bfloat16()
        if width == 64:
            return torch.nn.Sequential(torch.nn.Linear(64, 32, bias=False)).bfloat16()
        return torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU(),
                                   torch.nn.Linear(32, 32), torch.nn.ReLU()).bfloat16()

    cases = cases or [tuple(torch.randn(s, dtype=dtype, generator=torch.Generator().manual_seed(seed + 10 * i))
                   for i, s in enumerate(shapes or [shape or (32, width)])) for seed in (41, 42)]
    # Use the exporter's actual permission arguments, which export_module does not expose.
    export = partial(quant_export.export, allowed_mxu=allowed, site_allowed_mxu=sites)
    with torch.random.fork_rng(devices=[]), patch.object(quant_export, "export", export):
        torch.manual_seed(17)
        assert export_module(build, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=path)["ok"]
    return load_export(path)


def _captured(path, panels=False, **export):
    """The placed folder of an export and its record. The capture is EXACT or raises."""
    out = path / "placed"
    capture(ROOT, design, _export(path / "source", **export).root, out, panels=panels)
    return out, json.loads((out / "source.json").read_text())


def _place(source, out, expected, *, selected=None, fixture=0):
    bundle = capture(ROOT, design, source.root, out, selected=selected, fixture=fixture)
    seal = json.loads((out / "goldens/seal.json").read_text())
    assert seal["units"] == expected
    record = json.loads((out / "source.json").read_text())
    assert {b["site"]: b["unit"] for b in record["bindings"].values()} == expected
    lowered = out / "lowered"
    report = hooks.lower(ROOT, bundle, [design], lowered, check_level="final", elements=frozenset({"bf16", "f8E4M3FN"}))
    assert report["ok"] and report["quantization"]["admitted"] and report["programs"]["forward"]["check"]
    interface = lowered / "forward/interface.mlir"
    placed = PlacedProgram(interface.read_text(), design)
    mappings = [d.mapping for d in placed.dispatches if d.is_tile]
    case = source.fixtures[fixture]
    rows = -(-math.prod(case.inputs[0].shape[:-1]) // 32)
    assert mappings == [unit + "_matmul" for site, unit in expected.items()
                        for _ in range(rows * math.prod(-(-n // 32) for n in
                                                        source.metadata["policy"]["sites"][site]["weight"]["codes_shape"]))]
    compiled = out / "compiled"
    compile_oot(ROOT, interface, compiled, context=interface.with_name("context.json"))
    data = load_program(bundle, "forward", io_only=True)
    arguments = tuple(v.tobytes() for v in data.arguments)
    live = [a["index"] for a in json.loads((bundle / "bundle.json").read_text())["programs"][0]["arguments"]
            if a["kind"] == "input"]
    x = torch.frombuffer(bytearray(case.inputs[0].read_bytes()), dtype=torch.bfloat16).reshape(case.inputs[0].shape)
    ports = panels(x) if record["panels"]["input"] else (x,)
    assert [arguments[i] for i in live] == [_bytes(p) for p in ports]
    tensor = load_file(out / "goldens/goldens.safetensors")[case.outputs[0].name]
    authored = [torch.from_numpy(v.view("uint16")).view(torch.bfloat16) for v in data.goldens]
    golden = tuple(_bytes(p) for p in (output_ports(tensor, authored) if record["panels"]["output"] else (tensor,)))
    graph = torch.export.load(source.graph_path).module()
    hw = goldens.hardware()
    units = goldens.select_units(hw, graph, source.metadata["fx_policy"], expected)

    def replay(changed):
        value = (torch.frombuffer(bytearray(changed), dtype=torch.bfloat16).reshape(32, 32), *ports[1:])
        result = goldens.replay(hw, graph, units).run(assemble(value, tuple(x.shape)))
        if not record["panels"]["output"]:
            return (_bytes(result),)
        # Padded output lanes are layout, and can depend on the input.
        padding = torch.utils._pytree.tree_leaves(torch.export.load(out / "deployed.pt2").module()(*value))
        return tuple(_bytes(p) for p in output_ports(result, padding))

    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"]).resolve()
    image, _, _, grade = check_pair(out, interface, compiled, design, runner, arguments, golden, replay, 0, live=live[0])
    if len(live) > 1 and set(expected.values()) == {"mxu0"}:
        wrong = (_bytes(goldens.replay(hw, graph).run(x)),)
        assert wrong != golden
        assert not grade("wrong-unit", arguments, wrong)["passed"]
    return golden, image.record["device_image"]["instruction_counts"]


def _bytes(value):
    return value.contiguous().view(torch.uint8).numpy().tobytes()


def test_leading_dimension_and_tails_reach_placed_tiles(tmp_path):
    # Five rows under one leading dimension, K 40 and N 50: every panel edge has a tail.
    source = _export(tmp_path / "tails", shape=(1, 5, 40))
    for case in source.fixtures:
        golden, counts = _place(source, tmp_path / str(case.index), {"0": "mxu1"}, fixture=case.index)
        assert len(golden) == 2 and counts["VFP8PACK"] == counts["VADD_BF16"] == 2
        assert counts["VMATMUL_MXU1"] == counts["VMATMUL_ACC_MXU1"] == 2


class _Fp32Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50, bias=False)
        self.bias = torch.nn.Parameter(torch.randn(50))

    def forward(self, x):
        return self.linear(x) + self.bias


def test_fp32_linear_casts_once_around_its_bf16_tiles(tmp_path):
    out, record = _captured(tmp_path, module=_Fp32Head, shapes=[(1, 50, 40)], dtype=torch.float32)
    casts = {site: sum(name.startswith("_to_copy") for name in names) for site, names in record["lineage"].items()}
    assert casts == {"quantize_act_default": 1, "qlinear": 1, "add": 3}  # both operands and the sum
    assert not record["host_operations"]
    sizes = [n.meta["val"].numel() for n in torch.export.load(out / "deployed.pt2").graph.nodes
             if n.name in record["lineage"]["add"] and n.name.startswith("_to_copy")]
    assert sorted(sizes) == [50, 2500, 2500]  # the bias is rounded before it is repeated
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        row = case["bf16_vpu_rows"]["add"]
        assert row["departure"] == goldens.WIDE and not row["approved_departure"] and row["input_cast"] == "bfloat16"
        assert row["words"] == 2500 and 0 < row["words_changed"] < 2500 and 0 < row["relative_rms_error"] < 0.01


@pytest.mark.parametrize("fault,reason", [
    (lambda x: x, "changed operand edge for aten.expand.default"),
    (lambda x: _cast(_cast(x, torch.float16), torch.bfloat16), "changed frozen operand"),
], ids=["order", "type"])
def test_an_operand_that_is_rounded_otherwise_is_refused(tmp_path, monkeypatch, fault, reason):
    source = _export(tmp_path / "source", module=_Fp32Head, shapes=[(1, 50, 40)], dtype=torch.float32)
    right = export_capture._round
    monkeypatch.setattr(export_capture, "_round", lambda x: fault(x) if x.ndim == 1 else right(x))  # the bias alone
    with pytest.raises(ValueError, match=reason):
        capture(ROOT, design, source.root, tmp_path / "placed")


def test_an_operand_that_is_repeated_to_another_size_is_refused(tmp_path, monkeypatch):
    source = _export(tmp_path / "source", module=_Fp32Head, shapes=[(1, 50, 40)], dtype=torch.float32)

    def planted(original, deployed, *args, **kwargs):
        repeat, = (n for n in deployed.graph.nodes if n.target == torch.ops.aten.expand.default)
        repeat.args = repeat.args[0], [1, 49, 50]
        return lineage(original, deployed, *args, **kwargs)

    monkeypatch.setattr(export_capture, "lineage", planted)
    with pytest.raises(ValueError, match="changed lane broadcast"):
        capture(ROOT, design, source.root, tmp_path / "placed")


def _edges(dtype, shape):
    """A tensor whose words repeat both zeros, the infinities, NaNs with other payloads, and values that round."""
    if dtype == torch.int64:
        words = torch.tensor([0, -1, 257, 16777217, 16842753, -(2**40) - 1, 2**62 + 3])
    elif dtype == torch.bfloat16:
        words = torch.tensor([0, -32768, 0x7f80, -128, 0x7fc0, 0x7f81, -1, 1, 0x3f81], dtype=torch.int16).view(dtype)
    else:
        words = torch.tensor([0, -2**31, 0x7f800000, -0x800000, 0x7fc00000, 0x7f800001, -1, 0x7f7fffff, 1, 0x3f808000,
                              0x3f818000, 0x3f808001], dtype=torch.int32).view(dtype)
    return words.repeat(-(-math.prod(shape) // len(words)))[:math.prod(shape)].reshape(shape)


@pytest.mark.parametrize("lane", ["_product", "_sum", "_difference"])
@pytest.mark.parametrize("x,y", [((3, 40, 50), (50,)), ((50,), (40, 50)), ((40, 1), (1, 50)), ((2, 1, 50), (40, 1)),
                                 ((40, 50), ()), ((), (40, 50))])
def test_a_lane_rounds_an_operand_before_it_repeats_it(lane, x, y):
    """Each element is rounded once, and every word is that of operands that were repeated first."""
    run, shape = getattr(export_capture, lane), torch.broadcast_shapes(x, y)
    for types in itertools.product((torch.bfloat16, torch.float32, torch.int64), repeat=2):
        operands = [_edges(dtype, size) for dtype, size in zip(types, (x, y))]
        whole = run(*(v.expand(shape).contiguous() for v in operands))
        read = [n.meta["val"].numel() for n in make_fx(run)(*operands).graph.nodes
                if n.target == torch.ops.aten._to_copy.default and n.args[0].op == "placeholder"]
        assert sorted(read) == sorted(v.numel() for v in operands if v.dtype != torch.bfloat16), types
        made = run(*operands).to(whole.dtype)  # a scalar tensor does not widen it
        assert _bytes(made) == _bytes(whole), types


class _Scores(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 40, bias=False)
        self.register_buffer("mask", torch.full((40, 40), -math.inf).triu(1))

    def forward(self, x):
        return torch.softmax(self.linear(x) * 0.3 + self.mask, -1).to(torch.bfloat16)


def test_a_score_chain_stays_in_bf16_between_atlas_sites(tmp_path):
    source = _export(tmp_path / "source", module=_Scores, shapes=[(1, 40, 40)], dtype=torch.float32)
    for panels, expected in ((False, {"qlinear": 1, "mul": 2, "add": 3, "softmax": 2}),
                             (True, {"qlinear": 0, "mul": 0, "add": 1, "softmax": 1})):
        out = tmp_path / str(panels)
        capture(ROOT, design, source.root, out, panels=panels)  # EXACT or raises
        record = json.loads((out / "source.json").read_text())
        assert {op["target"] for op in record["host_operations"]} == {"aten.to.dtype"}
        casts = {site: sum(name.startswith("_to_copy") for name in names) for site, names in record["lineage"].items()}
        assert {site: casts[site] for site in expected} == expected  # the mask and the FP32 result keep theirs


class _MixedInPlace(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 40, bias=False)

    def forward(self, x):
        y = self.linear(x)
        y += x.float() * 0.3
        return y


def test_an_fp32_value_added_in_place_keeps_the_bf16_result(tmp_path):
    out, _ = _captured(tmp_path, module=_MixedInPlace, shapes=[(1, 5, 40)])
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        output, = case["outputs_against_export"].values()
        assert output["words"] == 200 and output["relative_rms_error"] < 0.02


def test_fp32_linear_binds_the_bias_its_policy_records(tmp_path):
    from exporter import quant_export
    build = quant_export.build_policy

    class Doubled(_Fp32Head):
        def forward(self, x):
            return torch.add(self.linear(x), self.bias, alpha=2)

    def recorded(name, module=_Fp32Head):
        def policy(*args, **kwargs):
            result = build(*args, **kwargs)
            result["sites"]["linear"]["bias"] = {"tensor": name, "dtype": "float32"}
            return result
        with patch.object(quant_export, "build_policy", policy):
            return _export(tmp_path / module.__name__ / name, module=module, shapes=[(1, 50, 40)], dtype=torch.float32)

    capture(ROOT, design, recorded("bias").root, tmp_path / "capture", panels=True)
    record = json.loads((tmp_path / "capture/source.json").read_text())
    assert "atlas.qlinear.default" in {r["overload"] for r in record["reports"]}
    with pytest.raises(ValueError, match="linear: "):
        capture(ROOT, design, recorded("linear.weight").root, tmp_path / "other", panels=True)
    with pytest.raises(ValueError, match="linear: missing bias evidence"):  # twice the bias is not the recorded one
        capture(ROOT, design, recorded("bias", Doubled).root, tmp_path / "doubled", panels=True)


class _Fp32Silu(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50, bias=False)
        self.bias = torch.nn.Parameter(torch.randn(50))
        self.out = torch.nn.Linear(50, 32, bias=False)

    def forward(self, x):
        return self.out(torch.nn.functional.silu(self.linear(x) + self.bias))


def test_fp32_activation_rounds_once_and_seals_its_difference(tmp_path):
    out, record = _captured(tmp_path, module=_Fp32Silu, shapes=[(1, 50, 40)], dtype=torch.float32)
    # The table output is BF16, so the pack that follows it needs no cast.
    casts = {site: sum(name.startswith("_to_copy") for name in names) for site, names in record["lineage"].items()}
    assert casts == {"quantize_act_default": 1, "qlinear": 1, "add": 3, "silu": 1, "quantize_act_default_1": 0,
                     "qlinear_1": 1}
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        row = case["bf16_vpu_rows"]["silu"]
        assert row["input_cast"] == "bfloat16" and row["words"] == 2500
        assert row["departure"] == goldens.ENTRY and not row["approved_departure"]
        assert 0 < row["words_changed"] < 2500 and 0 < row["relative_rms_error"] < 0.01
        output, = case["outputs_against_export"].values()
        assert output["words"] == 1600 and output["words_changed"] > 0


class _Fp32SiluSum(_Fp32Silu):
    def forward(self, x):
        y = torch.nn.functional.silu(self.linear(x) + self.bias)
        return self.out(y), y.abs()


def test_fp32_activation_with_a_host_consumer_returns_its_exported_type(tmp_path):
    _, record = _captured(tmp_path, module=_Fp32SiluSum, shapes=[(1, 50, 40)], dtype=torch.float32)
    casts = {site: sum(name.startswith("_to_copy") for name in names) for site, names in record["lineage"].items()}
    assert [op["site"] for op in record["host_operations"]] == ["abs_1"]
    assert casts == {"quantize_act_default": 1, "qlinear": 1, "add": 3, "silu": 2, "quantize_act_default_1": 1,
                     "qlinear_1": 1, "abs_1": 0}


class _Fp32Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.RMSNorm(40, eps=1e-5, elementwise_affine=False)
        self.linear = torch.nn.Linear(40, 50, bias=False)

    def forward(self, x):
        return self.linear(self.norm(x))


class _Fp32NormSum(_Fp32Norm):
    def forward(self, x):
        y = self.norm(x)
        return self.linear(y), y.abs()


@pytest.mark.parametrize("module,expected", [
    (_Fp32Norm, {"rms_norm": 1, "quantize_act_default": 0, "qlinear": 1}),
    # A host reader takes the result in the exported type.
    (_Fp32NormSum, {"rms_norm": 2, "quantize_act_default": 1, "qlinear": 1, "abs_1": 0})])
def test_fp32_rms_norm_rounds_once_before_its_spelled_rows(tmp_path, module, expected):
    out, record = _captured(tmp_path, module=module, shapes=[(1, 5, 40)], dtype=torch.float32)
    casts = {site: sum(name.startswith("_to_copy") for name in names) for site, names in record["lineage"].items()}
    assert casts == expected
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        row = case["bf16_vpu_rows"]["rms_norm"]
        assert row["input_cast"] == "bfloat16" and row["words"] == 200
        assert row["departure"] == goldens.DECIDED[torch.ops.aten.rms_norm.default] and row["approved_departure"]
        assert 0 < row["words_changed"] <= 200 and 0 < row["relative_rms_error"] < 0.01


class _CastNorm(_Fp32Norm):
    def forward(self, x):
        return self.linear(self.norm(x.float()).to(torch.bfloat16))


class _CastResult(_Fp32Norm):
    def forward(self, x):
        y = self.linear(x)
        return y, y.float()


@pytest.mark.parametrize("module,hosts", [(_CastNorm, ["to", "to_1"]), (_CastResult, ["to"])])
def test_exported_casts_stay_on_the_host_beside_atlas_sites(tmp_path, module, hosts):
    out, record = _captured(tmp_path, module=module, shapes=[(1, 5, 40)], panels=True)
    assert record["host_operations"] == [{"site": site, "target": "aten.to.dtype"} for site in hosts]
    calls = [n for n in torch.export.load(out / "deployed.pt2").graph.nodes if n.op == "call_function"]
    assert sorted(n.name for n in calls) == sorted(name for names in record["lineage"].values() for name in names)


def test_a_metadata_check_is_removed_only_when_its_input_satisfies_it():
    check = torch.ops.aten._assert_tensor_metadata.default

    def discharge(*args, **kwargs):
        program = torch.export.export(torch.nn.Identity(), (torch.zeros(2, 3, dtype=torch.bfloat16),))
        x, = (n for n in program.graph.nodes if n.op == "placeholder")
        with program.graph.inserting_after(x):
            node = program.graph.call_function(check, (x, *args), kwargs)
        discharge_metadata_checks(program)
        return node not in program.graph.nodes

    assert discharge([2, 3], [3, 1], torch.bfloat16, device=torch.device("cpu"), layout=torch.strided)
    assert discharge(None, None, torch.bfloat16) and discharge(dtype=torch.bfloat16)
    for key, wrong in (("dtype", torch.float32), ("size", [3, 2]), ("stride", [1, 2]),
                       ("device", torch.device("meta")), ("layout", torch.sparse_coo)):
        with pytest.raises(ValueError, match=f"does not have the declared {key}"):
            discharge(**{key: wrong})


@pytest.mark.parametrize("before", [False, True])
def test_activation_on_padded_panels(tmp_path, before):
    source = _export(tmp_path / "source", shape=(1, 5, 40), row=torch.nn.SiLU(), before=before)
    golden, counts = _place(source, tmp_path / "placed", {"1" if before else "0": "mxu1"})
    assert len(golden) == counts["VEXP"] == counts["VRECIP_BF16"] == 2


def test_terminal_activation_on_one_padded_panel(tmp_path):
    source = _export(tmp_path / "source", module=lambda: torch.nn.Sequential(
        OrderedDict(linear=torch.nn.Linear(32, 16), sigmoid=torch.nn.Sigmoid())))
    golden, counts = _place(source, tmp_path / "placed", {"linear": "mxu1"})
    assert len(golden) == counts["VEXP"] == counts["VRECIP_BF16"] == 1


@pytest.mark.parametrize("row,shape,before", [
    (torch.nn.RMSNorm(50, elementwise_affine=False), (1, 5, 40), False),
    (torch.nn.LayerNorm(40, elementwise_affine=False), (1, 5, 40), True),
    (torch.nn.RMSNorm(20, elementwise_affine=False), (1, 5, 20), True),
    (torch.nn.Softmax(-1), (1, 5, 40), False),
])
def test_row_reduction_over_a_partial_or_wide_row(tmp_path, row, shape, before):
    source = _export(tmp_path / "source", shape=shape, row=row, before=before)
    out = tmp_path / "placed"
    golden, counts = _place(source, out, {"1" if before else "0": "mxu1"})
    assert not json.loads((out / "source.json").read_text())["host_operations"]
    program = {torch.nn.RMSNorm: "rms_norm", torch.nn.LayerNorm: "layer_norm"}.get(type(row), "softmax")
    stages = spelled(program, 50 if program == "softmax" else row.normalized_shape[0], design.sha256)["stages"]
    # Five rows are one row group, so each spelled stage runs once.
    assert len(golden) == 2 and counts["VREDSUM_ROW_BF16"] == sum(s[1] == "VREDSUM_ROW_BF16" for s in stages)


class _EntryCastRMSNorm(torch.nn.Module):
    """The Llama RMSNorm body: FP32 statistics entered and left by casts."""

    def forward(self, x):
        h = x.to(torch.float32)
        return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)


def test_difference_counts_changed_words_across_zero():
    got, want = (torch.tensor(w, dtype=torch.int16).view(torch.bfloat16) for w in (
        [0x3f80, 0x3f82, -0x7fff, -0x8000, 0x7f80, 0x3f80], [0x3f80, 0x3f80, 1, 0, 0x3f80, 0x7fc0]))
    measured = difference(got, want)
    assert (measured["words"], measured["words_changed"]) == (6, 5)
    assert (measured["largest_bf16_steps"], measured["finiteness_changed"]) == (2, 2)


def test_entry_cast_rms_chain_places_the_row_program(tmp_path):
    source = _export(tmp_path / "source", shape=(1, 5, 40), row=_EntryCastRMSNorm())
    out = tmp_path / "placed"
    golden, counts = _place(source, out, {"0": "mxu1"})
    record = json.loads((out / "source.json").read_text())
    assert not record["host_operations"]
    assert set(record["lineage"]) == {r["site"] for r in record["reports"]}  # deploy requires every site covered
    report, = (r for r in record["reports"] if r["overload"] == "aten.rms_norm.default")
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        entry, = case["bf16_vpu_rows"].values()  # the chain's own FP32 sum and product have no row
        assert entry == case["bf16_vpu_rows"][report["site"]]
        assert entry["target"] == "fp32_rms_chain" and entry["program"] == "rms_norm"
        assert not entry["approved_departure"] and "applied to this chain" in entry["departure"]
        assert entry["words"] == 250 and 0 < entry["words_changed"] < 250 and 0 < entry["largest_bf16_steps"] <= 8
    stages = spelled("rms_norm", 50, design.sha256)["stages"]
    assert len(golden) == 2 and counts["VREDSUM_ROW_BF16"] == sum(s[1] == "VREDSUM_ROW_BF16" for s in stages)


class _WideSoftmax(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 40)

    def forward(self, x):
        return torch.softmax(self.linear(x).to(torch.float32), -1).to(torch.bfloat16)


def test_fp32_softmax_casts_around_its_bf16_rows(tmp_path):
    out, record = _captured(tmp_path, module=_WideSoftmax, shapes=[(1, 5, 32)])
    assert {op["target"] for op in record["host_operations"]} == {"aten.to.dtype"}
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        row = case["bf16_vpu_rows"]["softmax"]
        assert row["input_cast"] == "bfloat16" and row["departure"] == goldens.SOFTMAX and row["approved_departure"]


class _Fp32Chain(torch.nn.Module):
    """An FP32 RMSNorm body whose result meets an FP32 weight and whose input has another reader."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50, bias=False)
        self.weight = torch.nn.Parameter(torch.randn(40))

    def forward(self, x):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        return self.linear(self.weight * y), x + 1.0


def test_fp32_rms_chain_without_casts_rounds_its_input_once(tmp_path):
    out, record = _captured(tmp_path, module=_Fp32Chain, shapes=[(1, 5, 40)], dtype=torch.float32, panels=True)
    report, = (r for r in record["reports"] if r["overload"] == "aten.rms_norm.default")
    assert not record["host_operations"]
    assert not any("pow" in name or "rsqrt" in name for name in record["lineage"])
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        row = case["bf16_vpu_rows"][report["site"]]
        assert row["target"] == "fp32_rms_chain" and row["input_cast"] == "bfloat16" and not row["approved_departure"]
        assert row["words"] == 200 and 0 < row["words_changed"] <= 200 and 0 < row["relative_rms_error"] < 0.01


class SmolVLMWithExpertModel(torch.nn.Module):
    """An attention routine that several layers call. The exporter finds it by this name, and it never runs forward."""
    num_attention_heads = num_key_value_heads = 1

    def eager_attention_forward(self, mask, batch, width, *states):
        q, k, v = (state.transpose(1, 2) for state in states)
        return (torch.softmax(q @ k.mT * width ** -.5, -1) @ v).transpose(1, 2).reshape(batch, q.shape[2], -1)


class _SharedAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = SmolVLMWithExpertModel()
        self.linear, self.second = torch.nn.Linear(32, 32, bias=False), torch.nn.Linear(32, 32, bias=False)

    def forward(self, x):
        for layer in (self.linear, self.second):
            x = layer(x).view(1, 32, 1, 32)
            x = self.attn.eager_attention_forward(None, 1, 32, x, x, x)
        return x


def test_an_attention_site_that_two_layers_call_is_named_by_its_packs(tmp_path):
    source = _export(tmp_path / "source", module=_SharedAttention, shapes=[(1, 32, 32)])
    capture(ROOT, design, source.root, tmp_path / "capture", panels=True)
    reports = json.loads((tmp_path / "capture/source.json").read_text())["reports"]
    assert [r["overload"] for r in reports].count("atlas.qk_matmul.default") == 2
    assert [r["overload"] for r in reports].count("atlas.pv_matmul.default") == 2


def _chains(path, module, shapes):
    """Return the exponent calls of a captured module and their tiles, once its lowered program has no split chain."""
    source = _export(path / "source", module=module, shapes=shapes)
    bundle = capture(ROOT, design, source.root, path / "capture", panels=True)
    hooks.lower(ROOT, bundle, [design], path / "lowered", check_level="final", elements=frozenset({"bf16", "f8E4M3FN"}))
    program = PlacedProgram((path / "lowered/forward/interface.mlir").read_text(), design)
    calls = [d.call for d in program.dispatches if d.mapping == "peak_exponent"]
    seeds = [call.operands[1] for call in calls if len(call.operands) > 1]
    assert seeds and len(seeds) == len(set(seeds))  # An image runs each chain straight.
    graph = torch.export.load(path / "capture/deployed.pt2").graph
    tiles = [n.args[0] for n in graph.nodes if n.target is torch.ops.atlas_contract.peak_exponent.default]
    return tiles, set(tiles)


class _SharedKey(torch.nn.Module):
    """Two query heads on one key head whose cached rows end inside a tile."""

    def __init__(self):
        super().__init__()
        self.attn = SmolVLMWithExpertModel()
        self.attn.num_attention_heads = 2
        self.linear = torch.nn.Linear(32, 64, bias=False)
        self.key, self.value = torch.nn.Linear(32, 32, bias=False), torch.nn.Linear(32, 32, bias=False)

    def forward(self, x, past):
        q, k, v = (layer(x).view(1, 64, -1, 32) for layer in (self.linear, self.key, self.value))
        k, v = (torch.cat((rows[:, :, None], live), dim=1) for rows, live in zip(past.unbind(1), (k, v)))
        return self.attn.eager_attention_forward(None, 1, 32, q, k, v)


def test_heads_that_share_a_key_share_all_its_tiles(tmp_path):
    """Heads that share only the first tile would split one exponent chain, and an image runs each chain straight."""
    calls, tiles = _chains(tmp_path, _SharedKey, [(1, 64, 32), (1, 2, 17, 32)])
    # Two heads of two query tiles, and of three tiles of one key and one value.
    assert len(calls) == 16 and len(tiles) == 10


class _SharedRows(torch.nn.Module):
    """Three key heads. The last two have the same cached rows, a whole tile, and live rows of their own."""

    def __init__(self):
        super().__init__()
        self.attn = SmolVLMWithExpertModel()
        self.attn.num_attention_heads = self.attn.num_key_value_heads = 3
        self.linear, self.key, self.value = (torch.nn.Linear(32, 96, bias=False) for _ in range(3))

    def forward(self, x, past):
        q, k, v = (layer(x).view(1, 64, 3, 32) for layer in (self.linear, self.key, self.value))
        past = past.view(1, 2, 32, 2, 32)
        k, v = (torch.cat((torch.cat((rows, rows[:, :, 1:]), dim=2), live), dim=1)
                for rows, live in zip(past.unbind(1), (k, v)))
        return self.attn.eager_attention_forward(None, 1, 32, q, k, v)


def test_heads_that_share_only_some_rows_keep_their_own_tiles(tmp_path):
    calls, tiles = _chains(tmp_path, _SharedRows, [(1, 64, 32), (1, 2, 32, 64)])
    assert len(calls) == len(tiles) == 24


class _Split(torch.nn.Module):
    """One product makes query, key, and value for two heads of 32 over 24 tokens."""
    def __init__(self):
        super().__init__()
        self.attn, self.linear = SmolVLMWithExpertModel(), torch.nn.Linear(40, 192)
        self.attn.num_attention_heads = self.attn.num_key_value_heads = 2
        self.last = torch.nn.Linear(64, 32)

    def forward(self, x):
        states = self.linear(x).view(1, 24, 3, 2, 32).permute(2, 0, 1, 3, 4)
        return self.last(self.attn.eager_attention_forward(None, 1, 64, states[0], states[1], states[2]))


def test_an_attention_over_padding_stays_on_the_device(tmp_path):
    """No tile of 24 rows or columns is padded on the host between two device calls."""
    source = _export(tmp_path / "source", module=_Split, shapes=[(1, 24, 40)])
    out = tmp_path / "capture"
    capture(ROOT, design, source.root, out, panels=True)  # EXACT or raises
    steps = {}  # odd on the device and even on the host
    for node in torch.export.load(out / "deployed.pt2").graph.nodes:
        step = max((steps[arg] for arg in node.all_input_nodes), default=0)
        device = "_contract." in str(node.target) or node.target == torch.ops.aten.mul.Tensor and (
            "_contract.tile" in str(node.args[0].target))
        steps[node] = step + (step % 2 != device) if step or device else 0
    # The one host step after the device step crops the result.
    assert max(steps.values()) == 2


class _InPlace(torch.nn.Module):
    """Operations that overwrite a linear's result, and a buffer filled slice by slice."""

    def __init__(self):
        super().__init__()
        self.linear, self.out = torch.nn.Linear(40, 40, bias=False), torch.nn.Linear(40, 40, bias=False)
        with torch.no_grad():
            self.out.weight[32:] *= 16

    def forward(self, x, wide):
        y = self.linear(x)
        y += x
        y *= 1.7
        z = self.out(silu(y, inplace=True))
        z += wide
        whole = torch.empty_like(z)
        whole[..., :8] = z[..., 32:]
        whole[..., 8:] = z[..., :32]
        return whole


def test_in_place_sums_and_slice_writes_become_pure_operations(tmp_path):
    out, record = _captured(tmp_path, module=_InPlace, shapes=[(1, 5, 40), (1, 5, 40)], panels=True)
    assert [r["overload"] for r in record["reports"]].count("aten.add.Tensor") == 2
    assert [op["target"] for op in record["host_operations"]] == [
        "aten.slice.Tensor", "aten.slice.Tensor", "aten.cat.default"]
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        rows = case["bf16_vpu_rows"]
        assert rows["add_"]["departure"] == goldens.NAMED and rows["add_"]["words_changed"] > 0
        assert [rows[name]["program"] for name in ("add_", "mul_", "silu_")] == ["add", "mul", "silu"]


def test_a_golden_splits_each_write_once_and_keeps_its_aliases():
    class Body(torch.nn.Module):
        def forward(self, x):
            z = x * 2
            view = z.view(8, 4)
            silu(z, inplace=True).add_(1)
            return view, z

    x = torch.randn(4, 8)
    graph = torch.export.export(Body(), (x,)).module()
    expected = graph(x)
    for _ in range(2):  # one graph serves several replays
        goldens._split_writes(graph.graph)
        assert [str(n.target) for n in graph.graph.nodes if n.op == "call_function"][-5:] == [
            "aten.view.default", "aten.silu.default", "aten.copy_.default", "aten.add.Tensor", "aten.copy_.default"]
        assert all(map(torch.equal, torch.fx.Interpreter(graph).run(x), expected))


@pytest.mark.parametrize("name, write", [
    ("pow_.Scalar", lambda z: z.pow_(2)),  # pow.Scalar takes a number first
    ("t_.default", lambda z: z.t_()), ("fill_diagonal_.default", lambda z: z.fill_diagonal_(3)),
])
def test_a_golden_refuses_a_write_without_a_pure_call_of_its_arguments(name, write):
    class Body(torch.nn.Module):
        def forward(self, x):
            return write(x * 2)

    graph = torch.export.export(Body(), (torch.randn(4, 8),)).module()
    with pytest.raises(ValueError, match=rf"aten\.{name} has no pure call"):
        goldens._split_writes(graph.graph)


@pytest.mark.parametrize("body", [
    lambda x, y, b: (x * 2).add_(y),
    lambda x, y, b: (x.bfloat16() * 2).add_(y),  # formed in FP32, stored in BF16
    lambda x, y, b: [z := x * 2, v := z.view(8, 4), z.add_(y), v][2:],  # a view also sees the write
    lambda x, y, b: [z := x * 2, h := dropout(z, 0.1, False), h.add_(y), z + 1][2:],  # h is z
    lambda x, y, b: [z := x * 2, h := dropout(z, 0.0, True), h.add_(y), z + 1][2:],
    lambda x, y, b: [z := x * 2, h := torch.ops.aten.data.default(z), h.add_(y), z + 1][2:],
    lambda x, y, b: [z := y * 2, b[:, :3].copy_(z[:, 5:]), b[:, 3:].copy_(z[:, :5]), z.mul_(3), b + 1][3:],
    lambda x, y, b: [b[:, 5:].copy_(x[:, 5:]), b[:, :5].copy_(y[:, :5]), b][-1],
    lambda x, y, b: [b[:, :5].copy_(x[:, :5]), b[:, 3:].copy_(y[:, 3:]), b][-1],  # an overlap
    lambda x, y, b: [b[:, :4].copy_(x[:, :1]), b[:, 4:].copy_(y[:, 4:]), b.view(8, 4).add_(1), b][-1],
    lambda x, y, b: [b[:, :4].copy_(x[:, :4].double()), b[:, 4:].copy_(y[:, 4:]), b][-1],
    lambda x, y, b: [b.copy_(x.double() / 3), b + 1][1:],  # the buffer rounds
    lambda x, y, b: [x.t().reshape(4, 8), (x * 2).add_(y)],
    lambda x, y, b: [p + q for p, q in zip(x.split(3, -1), y.chunk(3, 1))],
    lambda x, y, b: torch.ops.aten.alias.default(x.clone()).to(torch.float32) + y,
    lambda x, y, b: (x + y).clone(),
    lambda x, y, b: x.view(8, 4).add_(y.view(8, 4)),  # the target is a view of an input
    lambda x, y, b: [y[:, :4].copy_(x[:, :4]), x + y][-1:],
])
def test_a_pure_program_has_the_values_of_its_export(body):
    class Body(torch.nn.Module):
        def forward(self, x, y):
            return body(x, y, torch.empty_like(x))

    inputs = tuple(torch.randn(4, 8, generator=torch.Generator().manual_seed(k)) for k in (1, 2))
    program = torch.export.export(Body(), inputs)
    changed = tuple(v.clone() for v in inputs)
    expected = program.module()(*changed)
    if not all(map(torch.equal, changed, inputs)):
        with pytest.raises(ValueError, match=r"in-place operations \['(add|copy)_'\] write an input"):
            pure_program(program)
        return
    program = pure_program(program)
    program.validate()
    calls = [n for n in program.graph.nodes if n.op == "call_function"]
    assert not any(n.target._schema.is_mutable for n in calls)
    returned = {spec.arg.name for spec in program.graph_signature.output_specs}
    assert not {str(n.target) for n in calls if n.name not in returned} & {
        "aten.alias.default", "aten.clone.default", "aten.split.Tensor", "aten.chunk.default", "aten._to_copy.default",
        "aten._unsafe_view.default"}
    assert not any(str(n.target) == "aten.to.dtype" and n.args[1] == n.args[0].meta["val"].dtype for n in calls)
    actual, expected = (v if isinstance(v, (list, tuple)) else [v] for v in (program.module()(*inputs), expected))
    assert len(actual) == len(expected) and all(map(torch.equal, actual, expected))


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_stack_exposes_each_input_to_the_operand_check(dim):
    class Body(torch.nn.Module):
        def forward(self, x, y):
            return torch.stack([y, x, y], dim)

    inputs = (torch.arange(6).reshape(2, 3), torch.arange(6, 12).reshape(2, 3))
    program = pure_program(torch.export.export(Body(), inputs))
    program.validate()
    cat, = [n for n in program.graph.nodes if n.target is torch.ops.aten.cat.default]
    assert all(n.target is torch.ops.aten.unsqueeze.default for n in cat.args[0])
    assert [n.args[0].name for n in cat.args[0]] == ["y", "x", "y"]
    assert torch.equal(program.module()(*inputs), Body()(*inputs))


@pytest.mark.parametrize("cats, writes, body", [
    (1, 0, lambda b, x: [b[:, 5:].copy_(x[:, 5:]), b[:, :2].copy_(x[:, :2]), b[:, 2:5].copy_(x[:, 1:4])]),
    (1, 0, lambda b, x: [b[1:].copy_(x[1:]), b[:1].copy_(x[2:3])]),
    (0, 2, lambda b, x: [b[:, :3].copy_(x[:, :3]), b[:, 5:].copy_(x[:, 5:])]),  # a part is left out
    (0, 2, lambda b, x: [b[:, :5].copy_(x[:, :5]), b[:, 3:].copy_(x[:, 3:])]),  # an overlap
    (0, 3, lambda b, x: [b[:, :4].copy_(x[:, :4]), b[:, :4].copy_(x[:, 1:5]), b[:, 4:].copy_(x[:, 4:])]),
    (1, 1, lambda b, x: [b[:, :4].copy_(x[:, :4]), b[:, 4:].copy_(x[:, 4:]), b[:, :4].copy_(x[:, 1:5])]),
    (0, 2, lambda b, x: [b[:, ::2].copy_(x[:, :4]), b[:, 1::2].copy_(x[:, 4:])]),
    (0, 2, lambda b, x: [b[:2].copy_(x[:2]), b[:, 2:].copy_(x[:, 2:])]),  # parts of two dimensions
])
def test_slice_writes_that_fill_a_value_once_are_a_concatenation(cats, writes, body):
    class Body(torch.nn.Module):
        def forward(self, x):
            value = x * 2
            body(value, x)
            return value

    x = torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
    program = pure_program(torch.export.export(Body(), (x,)))
    program.validate()
    targets = [n.target for n in program.graph.nodes]
    assert targets.count(torch.ops.aten.cat.default) == cats
    assert targets.count(torch.ops.aten.slice_scatter.default) == writes
    assert torch.equal(program.module()(x), Body()(x))


def test_a_slice_write_that_gives_its_place_by_keyword_is_no_concatenation():
    graph = torch.fx.Graph()
    value, part = graph.placeholder("value"), graph.placeholder("part")
    write = graph.call_function(torch.ops.aten.slice_scatter.default, (value, part), {"dim": 1, "start": 0, "end": 4})
    value.meta["val"], part.meta["val"], write.meta["val"] = torch.zeros(4, 8), torch.zeros(4, 4), torch.zeros(4, 8)
    assert export_capture._written_parts(write) is None


def test_a_pure_program_refuses_a_write_that_is_left_and_keeps_an_active_dropout():
    class Body(torch.nn.Module):
        def forward(self, x):
            return (x * 2).add_(dropout(x, 0.5, True))

    program = torch.export.export(Body(), (torch.randn(4, 8),))
    with patch.object(torch.export.ExportedProgram, "run_decompositions", lambda self, table: self):
        with pytest.raises(ValueError, match=r"in-place operations \['add_'\]"):
            pure_program(program)
    assert any("dropout" in str(n.target) or "bernoulli" in str(n.target) for n in pure_program(program).graph.nodes)


class _HostSigmoid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 40)

    def forward(self, x):
        y = self.linear(x)
        return y * torch.sigmoid(y / 1.702)


class _CatSigmoid(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50)

    def forward(self, t, c):
        return self.linear(torch.sigmoid(torch.cat([t, c], -1)))


@pytest.mark.parametrize("module,shapes,host", [
    (_HostSigmoid, [(1, 5, 32)], ["div"]),
    (_CatSigmoid, [(5, 24), (5, 16)], ["cat"]),
])
def test_activation_at_a_host_boundary_takes_padded_panels(tmp_path, module, shapes, host):
    source = _export(tmp_path / "source", module=module, shapes=shapes)
    out = tmp_path / "placed"
    capture(ROOT, design, source.root, out)  # EXACT or raises
    record = json.loads((out / "source.json").read_text())
    assert [op["site"] for op in record["host_operations"]] == host
    program = torch.export.load(out / "deployed.pt2").module()
    inputs = [torch.frombuffer(bytearray(t.read_bytes()), dtype=torch.bfloat16).reshape(t.shape)
              for t in source.fixtures[0].inputs]
    engine = torch.fx.Interpreter(program, garbage_collect_values=False)
    engine.run(*(panels(inputs[0]) if record["panels"]["input"] else inputs))
    rows = [engine.env[n] for n in program.graph.nodes if n.target is torch.ops.atlas_contract.unary.default]
    # Sigmoid sends each zero-padded lane to 0.5. A crop or a zero weight column discards it.
    matrix = assemble(rows, (32, 64))
    assert len(rows) == 2 and torch.all(matrix[5:] == 0.5) and torch.all(matrix[:, 40:] == 0.5)


class _Timestep(torch.nn.Module):
    """The sinusoidal embedding of live integer steps beside one of fixed positions."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(160, 50)
        self.register_buffer("positions", torch.arange(5))

    def forward(self, steps):
        frequencies = torch.exp(torch.arange(40) * -0.2)[None]
        angles, fixed = steps[:, None] * frequencies, self.positions[:, None] * frequencies
        table = torch.cat([angles.sin(), angles.cos(), fixed.sin(), fixed.cos()], -1)
        return self.linear(table.to(torch.bfloat16))


# Penguin and atlas-torchao disagree on the sine and cosine of 100000. Only the last case lies within steps 0 to 99.
STEPS = [(torch.tensor(steps),) for steps in ([0, 1, 97, 500, 999], [3, 40, 250, 100000, 80], [0, 25, 62, 88, 99])]


@pytest.mark.parametrize("panels", [False, True])
def test_a_live_timestep_takes_its_sine_and_cosine_from_the_tables(tmp_path, panels):
    source = _export(tmp_path / "source", module=_Timestep, cases=STEPS)
    for fixture in range(2):
        out = tmp_path / str(fixture)
        capture(ROOT, design, source.root, out, fixture=fixture, panels=panels)  # EXACT or raises
    record = json.loads((out / "source.json").read_text())
    assert record["last_steps"] == [99]
    rules = {r["site"]: r["rule"] for r in record["reports"]}
    assert [rules.get(site) for site in ("mul_1", "sin", "cos")] == ["atlas.mul_bf16", "sin", "cos"]
    # No step reaches the frequencies or the fixed positions, so they stay on the host.
    reasons = {op["site"]: op["reason"] for op in record["host_operations"] if "reason" in op}
    assert reasons.keys() == {"mul", "mul_2", "sin_1", "cos_1"} and all(reasons.values())
    assert "live timestep" in reasons["sin_1"]
    cases = json.loads((out / "goldens/seal.json").read_text())["cases"]
    for case, approved in zip(cases, (False, False, True), strict=True):
        rows = case["bf16_vpu_rows"]
        assert [rows[site]["program"] for site in ("mul_1", "sin", "cos")] == ["mul", "sin", "cos"]
        assert not rows.keys() & reasons.keys()
        for site in ("mul_1", "sin", "cos"):
            assert rows[site]["departure"].startswith(goldens.STEP)
            assert rows[site]["approved_departure"] is approved
            assert rows[site]["input_cast"] == "bfloat16" and rows[site]["words"] == 200
        assert rows["sin"]["words_changed"] and rows["cos"]["words_changed"]


class _DivLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50)

    def forward(self, x, y):
        return self.linear(x / y)


def test_pack_of_a_host_value_takes_padded_panels(tmp_path):
    out, record = _captured(tmp_path, module=_DivLinear, shapes=[(1, 5, 40), (1, 5, 40)])
    assert [op["site"] for op in record["host_operations"]] == ["div"]
    program = torch.export.load(out / "deployed.pt2")
    packs = [n for n in program.graph.nodes if n.target is torch.ops.atlas_contract.pack_fp8.default]
    assert [tuple(n.args[0].meta["val"].shape) for n in packs] == [(32, 32)] * 2


def test_consecutive_spelled_rows_keep_their_panels(tmp_path):
    norms = torch.nn.Sequential(torch.nn.LayerNorm(20, elementwise_affine=False),
                                torch.nn.RMSNorm(20, elementwise_affine=False))
    out = tmp_path / "placed"
    _place(_export(tmp_path / "source", shape=(1, 5, 20), row=norms, before=True), out, {"1": "mxu1"})
    # Deploy generates each recorded program again and refuses any difference.
    source = json.loads((out / "source.json").read_text())
    layer, rms = source["row_programs"]
    assert [(r["program"], r["width"]) for r in (layer, rms)] == [("layer_norm", 20), ("rms_norm", 20)]

    def check(records, design=design):
        PlacedStages._check_rows(SimpleNamespace(design=design), {"row_programs": records}, out / "deployed.pt2")

    check([layer, rms])
    for records in ([layer], [], [layer, {**rms, "width": 21}], [layer, {**rms, "stages_sha256": "0" * 64}],
                    [layer, {**rms, "design_sha256": "0" * 64}]):
        with pytest.raises(Refusal, match="generated row programs differ"):
            check(records)
    first, *stages = rows.span("rms_norm", 20)["stages"]
    changed = {**rows.span("rms_norm", 20), "stages": [[*first[:-1], 0], *stages]}
    with patch.object(RowPrograms, "span", lambda *_: changed), pytest.raises(Refusal, match="generated row programs differ"):
        check([layer, rms])
    other = {k: v for k, v in design.software["row_programs"].items() if k != "silu"}
    with pytest.raises(Refusal, match="design mismatch"):
        check([layer, rms], replace(design, software={**design.software, "row_programs": other}))


class _Chunk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 64)

    def forward(self, x):
        scale, shift = self.linear(x).chunk(2, -1)
        return x * scale + shift


def test_projections_of_a_host_operation_keep_their_index(tmp_path):
    _, record = _captured(tmp_path, module=_Chunk, shapes=[(32, 32)])
    assert [op["target"] for op in record["host_operations"]] == ["aten.slice.Tensor"] * 2


class _SelfLanes(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50)

    def forward(self, x):
        y = x + x
        return self.linear(y * y - x)


def test_a_tensor_combined_with_itself_is_placed(tmp_path):
    source = _export(tmp_path / "source", module=_SelfLanes, shapes=[(1, 5, 40)])
    bundle = capture(ROOT, design, source.root, tmp_path / "placed", panels=True)
    assert not json.loads((tmp_path / "placed/source.json").read_text())["host_operations"]
    lowered = tmp_path / "lowered"
    assert hooks.lower(ROOT, bundle, [design], lowered, check_level="final", elements=frozenset({"bf16", "f8E4M3FN"}))["ok"]
    placed = PlacedProgram((lowered / "forward/interface.mlir").read_text(), design)
    # Two column panels each, for the sum, the product, the difference, and the linear's restore and bias.
    assert Counter(d.mapping for d in placed.dispatches) == {
        "bias": 4, "scale": 4, "subtract": 2, "pack_fp8": 2, "mxu1_matmul": 4}



class _LaneRelu(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50)

    def forward(self, x, z):
        return torch.relu(torch.relu(torch.relu(self.linear(x) * z) + z) - 0.25 * z)


def test_a_relu_stays_on_the_panels_of_the_lane_before_it(tmp_path):
    out, _ = _captured(tmp_path, module=_LaneRelu, shapes=[(1, 5, 40), (1, 5, 50)], panels=True)
    program = torch.export.load(out / "deployed.pt2")
    relus = [n for n in program.graph.nodes if n.target is torch.ops.atlas_contract.relu_bf16.default]
    contract = torch.ops.atlas_contract
    assert [n.args[0].target for n in relus] == [
        contract.mul_bf16.default, contract.bias_bf16.default] * 2 + [contract.sub_bf16.default] * 2
    differences = [n for n in program.graph.nodes if n.target is contract.sub_bf16.default]
    assert [n.args[0].target for n in differences] == [contract.relu_bf16.default] * 2


class _Difference(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50, bias=False)

    def forward(self, x, y):
        z = self.linear(x)
        return z, torch.relu(z - y)


def test_a_seal_has_the_exported_rounding_of_a_difference(tmp_path):
    source = _export(tmp_path / "source", module=_Difference, shapes=[(1, 5, 40), (1, 5, 50)])
    # The clamp reads the panels of the difference, or capture refuses it.
    capture(ROOT, design, source.root, tmp_path / "capture", panels=True)
    for case in json.loads((tmp_path / "capture/goldens/seal.json").read_text())["cases"]:
        assert case["bf16_vpu_rows"]["sub"]["words_changed"] > 0
        pairs = zip(case["outputs"].values(), case["outputs_with_exported_rounding"].values(), strict=True)
        assert [sealed == exported for sealed, exported in pairs] == [True, False]


class _Prefixes(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50, bias=False)
        self.last = torch.nn.Linear(24, 32)

    def forward(self, x):
        y = self.linear(x)
        return self.last(y[..., :24].cumsum(-1)), y.cumsum(-1), y.cumsum(1), y[..., :1].cumsum(-1)


@pytest.fixture(scope="module")
def prefixes(tmp_path_factory):
    """An export, its capture without panels, and what that capture gave to the lineage check."""
    root, calls = tmp_path_factory.mktemp("prefixes"), []

    def check(source, *args, **options):
        calls.append((source, options))
        return lineage(source, *args, **options)

    source = _export(root / "source", module=_Prefixes, shapes=[(2, 35, 40)])
    with patch.object(export_capture, "lineage", check):
        capture(ROOT, design, source.root, root / "capture")
    return source, root / "capture", *calls[0]


def test_a_cumulative_sum_runs_on_atlas_when_its_rows_fit_in_a_tile(prefixes, tmp_path):
    # EXACT or raises
    capture(ROOT, design, prefixes[0].root, tmp_path / "capture", panels=True)
    record = json.loads((tmp_path / "capture/source.json").read_text())
    assert {(r["site"], r.get("reason")) for r in record["host_operations"] if "cumsum" in r["site"]} == {
        ("cumsum_1", "requires rows of at most 32 lanes, not 50"),
        ("cumsum_2", "requires a sum along the last dimension, not 1 of 3")}
    assert sum(r["target"] == "atlas_contract.row_span.default" for r in record["occurrences"].values()) == 3 + 3
    assert [(r["program"], r["width"]) for r in record["row_programs"]] == [("cumsum", 1), ("cumsum", 24)]


class _Mixed(torch.nn.Module):
    """Sums beside rows that take one whole tile, at the borders of the program and between its products."""

    def __init__(self, width):
        super().__init__()
        self.linear, self.last = torch.nn.Linear(width, width), torch.nn.Linear(width, width)

    def forward(self, x):
        silu = torch.nn.functional.silu
        y = self.linear(torch.softmax(silu(x).cumsum(-1), -1))
        return silu(self.last(y.cumsum(-1).cumsum(-1))).cumsum(-1)


@pytest.mark.parametrize("shape", [(32, 32), (2, 35, 24)])
def test_a_cumulative_sum_joins_the_panels_of_its_neighbours(shape, tmp_path):
    source = _export(tmp_path / "source", module=lambda: _Mixed(shape[-1]), shapes=[shape])
    # EXACT or raises
    capture(ROOT, design, source.root, tmp_path / "capture", panels=True)
    record = json.loads((tmp_path / "capture/source.json").read_text())
    assert not record["host_operations"]


@pytest.mark.parametrize("fault, reason", [
    (None, None), ("lanes", "changed lane tile"), ("width", "changed spelled row"), ("program", "changed spelled row"),
    ("tile", "changed activation slice")])
def test_a_changed_cumulative_sum_is_refused(prefixes, fault, reason):
    _, root, source, options = prefixes
    record = json.loads((root / "source.json").read_text())
    program = torch.export.load(root / "deployed.pt2")
    first, second, *_ = [n for n in program.graph.nodes if n.target is torch.ops.atlas_contract.row_span.default]
    if fault == "lanes":
        name = program.graph_signature.inputs_to_buffers[first.args[0][1].name]
        program.state_dict[name].view(torch.uint8)[0, 0] ^= 1
    elif fault == "width":
        first.update_arg(2, 23)
    elif fault == "program":
        first.update_arg(1, "softmax")
    elif fault == "tile":
        first.update_arg(0, second.args[0])
    with pytest.raises(ValueError, match=reason) if fault else nullcontext():
        lineage(source, program, record["reports"], record["bindings"],
                design, **options)


class _RowSum(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50)

    def forward(self, x, z):
        return self.linear(x) + z


def test_a_row_repeated_over_all_rows_is_split_once(tmp_path):
    out, _ = _captured(tmp_path, module=_RowSum, shapes=[(1, 64, 40), (50,)], panels=True)
    graph = torch.export.load(out / "deployed.pt2").graph
    rows = [n.args[1] for n in graph.nodes if n.target is torch.ops.atlas_contract.bias_bf16.default]
    rows = [row for row in rows if row.op == "call_function"]  # The linear's own bias is a parameter.
    assert len(rows) == 4 and len(set(rows)) == 2


class _SlicedSum(torch.nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.linear, self.rows = torch.nn.Linear(40, 50), rows

    def forward(self, x, z):
        return self.linear(x)[self.rows] + z


@pytest.mark.parametrize("rows, kept", [(slice(1, None, 2), 35), (slice(1, None), 69), (slice(-40, None), 40)])
def test_a_slice_of_the_model_is_not_a_row_of_panels(tmp_path, rows, kept):
    out, _ = _captured(tmp_path, module=partial(_SlicedSum, rows), shapes=[(70, 40), (50,)], panels=True)
    graph = torch.export.load(out / "deployed.pt2").graph
    result, = next(node for node in graph.nodes if node.op == "output").args[0]
    assert result.meta["val"].shape == (kept, 50)


class _Joined(torch.nn.Module):
    def __init__(self, use):
        super().__init__()
        self.linear, self.second, self.use = torch.nn.Linear(40, 50), torch.nn.Linear(50, 40), use

    def forward(self, x, z):
        return self.second(self.use(self.linear(x), z))


def _alone(y, z):
    return torch.relu(y * z + z) - z


def _read_twice(y, z):
    product = y * z
    return product + z - product


def _packed(y, z):
    return torch.relu(torch.sigmoid(y * z))  # The sigmoid of the padding is 0.5.


def _reshaped(y, z):
    return (y.reshape(5, 1, 50) * z.reshape(5, 1, 50) - 1).reshape(1, 5, 50)


def _clamped_join(y, z):
    return torch.relu(torch.cat([y * z, y + z], 1))


def _clamped_beside(y, z):
    return torch.relu(y) + y


@pytest.mark.parametrize("use, joined", [
    (_alone, {"mul": True, "add": True, "relu": True}), (_read_twice, {"mul": True, "add": True}),
    (_packed, {"mul": True, "relu": True}), (_reshaped, {"mul": True}),
    (_clamped_join, {}), (_clamped_beside, {"relu": True})])
def test_a_lane_reads_the_panels_before_it(tmp_path, use, joined):
    """Also beside a second reader, before a PACK, after a layout site, and when a ReLU moves before a join
    or something else reads the value that it clamps."""
    source = _export(tmp_path / "source", module=partial(_Joined, use), shapes=[(1, 5, 40), (1, 5, 50)])
    out = tmp_path / "placed"
    capture(ROOT, design, source.root, out, panels=True)  # EXACT or raises
    nodes = {n.name: n for n in torch.export.load(out / "deployed.pt2").graph.nodes}
    origins = json.loads((out / "source.json").read_text())["lineage"]
    for site, direct in joined.items():
        calls = [nodes[name] for name in origins[site] if not str(nodes[name].target).startswith("aten.")]
        feeds = [call.args[0] for call in calls]
        assert len(calls) == 2 and all(str(feed.target).startswith("aten.") != direct for feed in feeds), site
        # The first panel's chain is complete before the second one starts.
        assert not direct or calls[0] < feeds[1]


class _Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 50)

    def forward(self, x, z):
        return torch.relu(self.linear(x) * z + z) * z


@pytest.mark.parametrize("site, named", [
    ("mul", "'mul'"), ("add", "'add'"), ("relu", "'add', 'relu'"), ("mul_1", "'mul_1'")])
def test_a_wrong_panel_in_a_joined_chain_names_its_site(tmp_path, monkeypatch, site, named):
    """Each site is compared, also without a join. A clamped sum holds the ReLU's value, so both are named."""
    panelize = window_panels.panelize

    def faulty(program, *args):
        origins, joined = args[0], panelize(program, *args)
        assert set(joined) == {"qlinear", "mul", "add", "relu"}
        first, second = (n for n in program.graph.nodes if n.name in origins[site] and n.target in window_panels._LANES)
        second.args = (first.args[0], *second.args[1:])
        program.graph_module.recompile()
        return joined

    source = _export(tmp_path / "source", module=_Chain, shapes=[(1, 5, 40), (1, 5, 50)])
    monkeypatch.setattr(window_panels, "panelize", faulty)
    with pytest.raises(ValueError, match=rf"source sites \[{named}"):
        capture(ROOT, design, source.root, tmp_path / "placed", panels=True)


def test_a_join_that_is_put_together_from_its_reader_is_named():
    """The reader is right and is in the lineage too, so nothing but the value of the join shows the fault."""
    class Read(torch.nn.Module):
        def forward(self, row):
            return torch.cat([row, row], -1) + 1

    row = torch.ones(1, 20, dtype=torch.bfloat16)
    replay = torch.fx.Interpreter(torch.export.export(Read(), (row,)).module(), garbage_collect_values=False)
    replay.run(row)
    assert not window_panels.check_sites(replay, replay, {"cat": ["cat"], "add": ["add"]}, {})
    planted = {"cat": (["add"], torch.arange(1, 41))}
    assert window_panels.check_sites(replay, replay, {"cat": [], "add": ["add"]}, planted) == ["cat"]


def test_a_relu_that_leaves_out_its_first_panel_names_its_site(tmp_path, monkeypatch):
    """Such a ReLU has a value, one panel without a clamp and one with it. Only a ReLU that a PACK takes has none."""
    panelize = window_panels.panelize

    def faulty(program, *args):
        origins, joined = args[0], panelize(program, *args)
        first = next(n for n in program.graph.nodes if n.name in origins["relu"] and n.target in window_panels._LANES)
        for names, _ in joined.values():
            names[:] = [first.args[0].name if name == first.name else name for name in names]
        origins["relu"].remove(first.name)
        first.replace_all_uses_with(first.args[0])
        program.graph.erase_node(first)
        program.graph_module.recompile()
        return joined

    source = _export(tmp_path / "source", module=_Chain, shapes=[(1, 5, 40), (1, 5, 50)])
    monkeypatch.setattr(window_panels, "panelize", faulty)
    with pytest.raises(ValueError, match=r"source sites \['add', 'relu'"):
        capture(ROOT, design, source.root, tmp_path / "placed", panels=True)


class _Residual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear, self.second = torch.nn.Linear(40, 40), torch.nn.Linear(40, 40)

    def forward(self, x):
        y = self.linear(x)
        return self.second(torch.relu(y)) + y


def test_a_relu_that_a_pack_takes_leaves_its_operand_unclamped(tmp_path):
    source = _export(tmp_path / "source", module=_Residual, shapes=[(1, 5, 40)])
    capture(ROOT, design, source.root, tmp_path / "placed",
            panels=True)  # EXACT or raises


class _Beside(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 40)

    def forward(self, x):
        y = self.linear(x) * x
        return torch.relu(y) + x, y


def test_a_value_that_a_relu_does_not_read_alone_is_not_clamped(tmp_path, monkeypatch):
    """The program returns the clamped product. No other site reads it, so only its own comparison can name it."""
    panelize = window_panels.panelize

    def faulty(program, *args):
        joined = panelize(program, *args)
        for relu in [n for n in program.graph.nodes if n.target is torch.ops.atlas_contract.relu_bf16.default]:
            value = relu.args[0]
            value.append(relu)
            value.replace_all_uses_with(relu, delete_user_cb=lambda user: user is not relu)
        program.graph_module.recompile()
        return joined

    source = _export(tmp_path / "source", module=_Beside, shapes=[(1, 5, 40)])
    monkeypatch.setattr(window_panels, "panelize", faulty)
    with pytest.raises(ValueError, match=r"source sites \['mul'\]"):
        capture(ROOT, design, source.root, tmp_path / "placed", panels=True)


class _Heads(torch.nn.Module):
    def __init__(self, use, width=128, last=None):
        super().__init__()
        self.linear, self.use = torch.nn.Linear(40, width), use
        self.last = torch.nn.Linear(last, 40) if last else torch.nn.Identity()

    def forward(self, x, cos, sin):
        return self.last(self.use(self.linear(x), cos, sin))


def _heads(y, count=2):
    return y.view(1, -1, count, 64).transpose(1, 2)


def _rotary(y, cos, sin, count=2):
    heads = _heads(y, count)
    return heads * cos + torch.cat([-heads[..., 32:], heads[..., :32]], -1) * sin


def _capture_heads(tmp_path, use, rows=5, table=None, **module):
    shapes = [(1, rows, 40), *[table or (1, 1, rows, 64)] * 2]
    source = _export(tmp_path / "source", module=partial(_Heads, use, **module), shapes=shapes)
    out = tmp_path / "placed"
    capture(ROOT, design, source.root, out, panels=True)  # EXACT or raises
    nodes = {n.name: n for n in torch.export.load(out / "deployed.pt2").graph.nodes}
    origins = json.loads((out / "source.json").read_text())["lineage"]
    return origins, lambda site: [nodes[name] for name in origins[site] if not str(nodes[name].target).startswith("aten.")]


@pytest.mark.parametrize("rows, tall", [(5, 1), (64, 2)])
def test_a_lane_runs_on_the_panels_that_hold_its_operand(tmp_path, rows, tall):
    """The linear cuts two heads into panels of 32 columns, and their readers would cut each head on its own."""
    origins, lanes = _capture_heads(tmp_path, _rotary, rows)
    count = {site: len(lanes(site)) // tall for site in ("neg", "mul", "mul_1", "add")}
    assert count == {"neg": 2, "mul": 4, "mul_1": 4, "add": 4}
    for site in ("neg", "mul", "mul_1", "add"):
        assert all(not str(call.args[0].target).startswith("aten.") for call in lanes(site)), site
    # A sum takes the panel that holds the same lanes, and each half of a table is cut once for both heads.
    assert all(not str(call.args[1].target).startswith("aten.") for call in lanes("add"))
    assert len({call.args[1] for call in lanes("mul")}) == 2 * tall
    # The layout between the sites is folded. Its values are still compared on the panels.
    assert [origins[site] for site in ("view", "transpose", "slice_1", "slice_2", "cat")] == [[]] * 5


@pytest.mark.parametrize("use, layout", [
    (lambda y, cos, sin: -torch.cat([y.view(1, 1, 10, 64), cos], 2), "cat"),  # lanes that no panel holds
    (lambda y, cos, sin: -torch.cat([y, y], 1), "cat"),  # each lane twice
    (lambda y, cos, sin: -y.transpose(1, 2), "transpose")])  # elements that move within their lanes
def test_a_lane_keeps_its_grid_unless_panels_hold_each_lane_once(tmp_path, use, layout):
    origins, lanes = _capture_heads(tmp_path, use)
    assert origins[layout] and all(str(call.args[0].target).startswith("aten.") for call in lanes("neg"))


@pytest.mark.parametrize("heads", [2, 3, 4, 8])
def test_a_lane_runs_on_the_panels_of_any_number_of_heads(tmp_path, heads):
    """A tile of 32 rows takes rows of 40 from up to eight heads, one box of each panel."""
    _, lanes = _capture_heads(tmp_path, partial(_rotary, count=heads), 40, width=64 * heads)
    for site in ("neg", "mul", "mul_1", "add"):
        assert all(not str(call.args[0].target).startswith("aten.") for call in lanes(site)), site


def test_a_lane_runs_on_the_panels_of_a_head_that_a_model_selects(tmp_path):
    def use(y, cos, sin):
        heads = y.view(1, -1, 2, 64).permute(2, 0, 1, 3)
        return heads[0] * cos + heads[1] * sin

    _, lanes = _capture_heads(tmp_path, use)
    for site in ("mul", "mul_1"):
        assert all(not str(call.args[0].target).startswith("aten.") for call in lanes(site)), site


def test_a_lane_reads_the_lanes_that_a_model_pads(tmp_path):
    """They are values, unlike the padding of a tile. Eight rows under 24 fill the panels of the linear."""
    use = lambda y, z, _: torch.nn.functional.pad(y, (0, 0, 0, 8)) * z  # noqa: E731
    _capture_heads(tmp_path, use, 24, (1, 32, 64), width=64)  # EXACT or raises


def _beside(y, z, _):
    rows = torch.cat((_heads(y)[:, :1], z), 2)
    return rows * 2.0 + rows


def test_a_lane_reads_the_lanes_that_the_host_joins(tmp_path):
    """Rows of the host under one head are on no panel, so the product keeps its grid."""
    origins, lanes = _capture_heads(tmp_path, _beside, 24, (1, 1, 8, 64))
    assert origins["cat"] and all(str(call.args[0].target).startswith("aten.") for call in lanes("mul"))


def _halves(y, cos, sin):
    for _ in range(2):
        y = torch.cat((-y[..., 100:], y[..., :100]), -1)
    return y


def test_a_lane_keeps_its_grid_when_the_host_would_get_more_calls(tmp_path):
    """Halves of 100 columns lie across the panels, so the host would put each negated tile together from parts."""
    with pytest.warns(UserWarning, match=r"sites \['neg'\] keep their tiles, .* 62 calls for 51"):
        _, lanes = _capture_heads(tmp_path, _halves, 20, width=200)
    assert all(str(call.args[0].target).startswith("aten.") for call in lanes("neg"))


def test_a_lane_reads_a_panel_once(tmp_path):
    """Both halves of the rows are the same panel, and a call on it has one other operand."""
    _capture_heads(tmp_path, lambda y, z, _: torch.cat((y, y), 1) * z, 32, (1, 64, 64), width=64)  # EXACT or raises


@pytest.mark.parametrize("left, right, cut", [(16, 16, True), (8, 24, False)])
def test_a_tile_is_cut_into_boxes_only_on_one_grid(left, right, cut):
    """Two rows of two boxes from four panels. The lower boxes must meet under the place where the upper ones do."""
    def box(panel, tall, wide):
        return 1 + 1024 * panel + 32 * torch.arange(tall)[:, None] + torch.arange(wide)

    upper, lower = (box(0, 16, 16), box(1, 16, 16)), (box(2, 16, left), box(3, 16, right))
    tile = torch.cat((torch.cat(upper, 1), torch.cat(lower, 1)))
    blocks = _blocks(tile)
    assert blocks == ([[(0, 16, 16), (1024, 16, 16)], [(2048, 16, 16), (3072, 16, 16)]] if cut else None)


def test_a_site_that_cuts_no_tile_runs_beside_one_that_keeps_its_grid(tmp_path):
    """The product would cut tiles of 5 rows from two heads and keeps its grid. The sum joins on that grid."""
    use = lambda y, cos, _: _heads(y) * cos + torch.sigmoid(_heads(y))  # noqa: E731
    with pytest.warns(UserWarning, match="keep their tiles"):
        _, lanes = _capture_heads(tmp_path, use)
    assert all(str(call.args[0].target).startswith("aten.") for call in lanes("mul"))
    assert not any(str(arg.target).startswith("aten.") for call in lanes("add") for arg in call.args[:2])


def test_a_cast_that_changes_the_type_is_no_layout(tmp_path):
    """The whole numbers of a head are not on its panels, so the negation keeps its grid."""
    _, lanes = _capture_heads(tmp_path, lambda y, cos, sin: -_heads(y).to(torch.int32).to(torch.bfloat16))
    assert all(str(call.args[0].target).startswith("aten.") for call in lanes("neg"))


@pytest.mark.parametrize("use, rows, table, width", [
    (lambda y, z, _: y[..., :32] * z, 24, (1, 24, 32), 128),
    (lambda y, z, _: y[:, 32:] * z, 64, (1, 32, 64), 64),
    (lambda y, z, _: (y * z)[..., 32:64] + 1.0, 24, (1, 24, 128), 128),
    (lambda y, z, _: torch.cat((z, y), 1)[:, 32:] * 2.0 + y, 24, (1, 32, 64), 64),
    (lambda y, z, _: torch.nn.functional.pad(y.view(1, 24, 2, 32), (0, 0, 0, 0, 0, 8))[:, :24].transpose(1, 2) * z,
     24, (1, 2, 24, 32), 64)])
def test_a_panel_that_a_model_drops_keeps_its_reader(tmp_path, use, rows, table, width):
    """Columns, rows, a part of a product, rows of the host, and rows that a model pads and takes away again."""
    _capture_heads(tmp_path, use, rows, table, width=width)  # EXACT or raises


def _squash(y, cos, sin):
    return torch.sigmoid(y.view(1, -1, 2, 64).transpose(1, 2))


@pytest.mark.parametrize("rows, whole", [(64, True), (5, False)])
def test_a_reader_takes_a_tile_that_is_one_whole_panel(tmp_path, rows, whole):
    """A sigmoid keeps its grid. Its tile of 64 rows is one panel of the linear, and its tile of 5 rows is padded."""
    origins, calls = _capture_heads(tmp_path, _squash, rows)
    assert all(str(call.args[0].target).startswith("aten.") != whole for call in calls("sigmoid"))
    assert [bool(origins[site]) for site in ("view", "transpose")] == [not whole] * 2


def _repeat(y, cos, sin):
    heads = y.view(1, -1, 2, 64).transpose(1, 2)
    return torch.sigmoid(heads.unsqueeze(2).expand(1, 2, 2, 64, 64).reshape(1, 4, 64, 64))


def test_a_reader_takes_each_panel_of_a_repeated_head(tmp_path):
    """Two heads of 64 rows are each read twice, as the keys and values that several query heads share."""
    origins, calls = _capture_heads(tmp_path, _repeat, 64)
    operands = [call.args[0] for call in calls("sigmoid")]
    assert len(operands) == 16 and len(set(operands)) == 8
    assert all(not str(node.target).startswith("aten.") for node in operands)
    assert [origins[site] for site in ("view", "transpose", "unsqueeze", "expand", "reshape")] == [[]] * 5


def _widen(y, cos, sin):
    return -y.float().view(1, -1, 2, 64).transpose(1, 2).to(torch.bfloat16)


def _widen_for_two(y, cos, sin):
    wide = y.float().view(1, -1, 2, 64).transpose(1, 2)
    return -wide.to(torch.bfloat16) + torch.cos(wide).to(torch.bfloat16)


@pytest.mark.parametrize("use, kept", [(_widen, []), (_widen_for_two, ["to"])])
def test_a_reader_takes_a_panel_through_a_cast_to_fp32_and_back(tmp_path, use, kept):
    """A BF16 word that is widened and rounded again is the same word, so each tile of the negation is still a panel."""
    origins, calls = _capture_heads(tmp_path, use, 64)
    assert calls("neg") and all(not str(call.args[0].target).startswith("aten.") for call in calls("neg"))
    # The rounding is folded, and the widened value stays when the host reads it too.
    assert origins["to"] == kept and origins["to_1"] == []


@pytest.mark.parametrize("use", [
    # The host changes the FP32 value between the two casts.
    lambda y, cos, sin: -torch.cos(y.float().view(1, -1, 2, 64).transpose(1, 2)).to(torch.bfloat16),
    # A ReLU passes a NaN word on, and the cast may write another one.
    lambda y, cos, sin: torch.relu(y.float().view(1, -1, 2, 64).transpose(1, 2).to(torch.bfloat16)),
    # The model may view a widened value whose operand has no such view.
    lambda y, cos, sin: torch.relu(y[:, None].expand(1, 2, 64, 128).float().view(1, 128, 128).to(torch.bfloat16)),
    # The cast goes to another type.
    lambda y, cos, sin: -(y.double().view(1, -1, 2, 64).transpose(1, 2).to(torch.bfloat16))])
def test_a_reader_keeps_its_grid_after_any_other_cast(tmp_path, use):
    origins, calls = _capture_heads(tmp_path, use, 64)
    readers = [call for site in ("neg", "relu") if site in origins for call in calls(site)]
    assert readers and all(str(call.args[0].target).startswith("aten.") for call in readers)
    assert origins["to"] and origins["to_1"]


def test_a_view_behind_a_cast_that_goes_takes_a_slice(tmp_path):
    """A cast makes a copy without gaps, which the model may view. The slice before it has gaps."""
    origins, _ = _capture_heads(tmp_path, lambda y, cos, sin: y[..., :64].float().view(1, 320).view(1, 5, 64).to(
        torch.bfloat16), last=64)
    assert origins["to"] == origins["to_1"] == []


def test_a_rounded_fp32_tile_is_no_panel(tmp_path):
    """The host's cosine has the shape of a tile, and its rounding makes other words, which the lane after it reads."""
    origins, calls = _capture_heads(tmp_path, lambda y, cos, sin: -torch.cos(y.float()[0, :, :32]).to(torch.bfloat16), 32)
    call, = calls("neg")
    assert call.args[0].target == torch.ops.aten.to.dtype and origins["to_1"] == ["to_1"]


def test_a_cast_keeps_the_number_of_a_lane_that_a_bf16_panel_holds_and_of_no_other():
    aten, graph = torch.ops.aten, torch.fx.Graph()

    def call(target, *args, dtype=None, shape=(32, 32)):
        node = graph.call_function(target, args, {"dtype": dtype} if dtype else {})
        node.meta["val"] = torch.empty(shape, dtype=dtype or args[0].meta["val"].dtype)
        return node

    def cast(node, *types):
        for dtype in types:
            node = call(aten._to_copy.default, node, dtype=dtype)
        return node

    bf16, fp32 = torch.bfloat16, torch.float32
    x, y = graph.placeholder("x"), graph.placeholder("y")
    x.meta["val"], y.meta["val"] = torch.empty(32, 32, dtype=bf16), torch.empty(32, 32)
    panel = call(torch.ops.atlas_contract.relu_bf16.default, x)
    padded = call(aten.pad.default, call(aten.slice.Tensor, panel, 0, 0, 5, shape=(5, 32)), [0, 0, 0, 27])
    wide = call(aten.mul.Tensor, y, y)
    _, number = window_panels._numbers({})
    same = lambda a, b: torch.equal(number(a), number(b))  # noqa: E731
    # A BF16 panel that is widened and rounded is the panel, with its padding, however often.
    assert number(panel).min() > 0 and same(cast(panel, fp32, bf16), panel) and same(cast(panel, fp32, bf16, fp32, bf16), panel)
    assert same(cast(padded, fp32, bf16), padded) and int((number(padded) == 0).sum()) == 27 * 32
    # An FP32 tile that is rounded is a value of its own, and so is that value widened again.
    rounded = cast(wide, bf16)
    assert number(wide).min() > 0 and number(rounded).max() < 0 and not same(cast(rounded, fp32), wide)
    assert same(cast(rounded, fp32), rounded)
    # Lanes that hold one FP32 word round to one word, and no other lane shares its number.
    row = call(aten.slice.Tensor, wide, 0, 0, 1, shape=(1, 32))
    copies = number(cast(call(aten.expand.default, row, [32, 32]), bf16))
    assert torch.equal(copies, copies[:1].expand(32, 32)) and len(copies.unique()) == 32
    # Two roundings of one FP32 tile are two calls, and each has numbers of its own.
    assert not same(cast(wide, bf16), rounded)
    # A cast to any other type is no layout.
    for other in (torch.float64, torch.float16, torch.int32):
        assert not window_panels._moves(cast(panel, other)) and not same(cast(panel, other, bf16), panel)


_WORDS = torch.tensor([0x7fc0, 0xff81, 0x7f80, 0xff80, 0x7f7f, 0xff7f, 0x8000, 0x0001], dtype=torch.int32)


class _Tail(torch.nn.Module):
    """A product by one makes a tile, and a site reads its first 24 rows over padding."""
    def __init__(self, use, design):
        super().__init__()

        self.use, self.pin = use, row_capture.register_rows(design)
        self.identity = mxu1_capture.register_tile(design)

    def forward(self, x, y, scale):
        held = torch.nn.functional.pad(torch.ops.atlas_contract.mul_bf16(x, None, 0x3f80)[:24], (0, 0, 0, 8))
        return self.use(self, held, y, scale)


def _product(m, left, right, *partial):
    codes = [torch.ops.atlas_contract.pack_fp8(x, 127) for x in (left, right)]
    return torch.ops.merlin_contract.tile(*codes, *m.identity, *partial)


_call = torch.ops.atlas_contract
_peak = partial(_call.peak_exponent, offset=0)


@pytest.mark.parametrize("use, tile", [
    (lambda m, x, y, s: _call.mul_bf16(x, y)[:24], "panel"),
    (lambda m, x, y, s: _call.sub_bf16(y, x)[:24], "panel"),
    (lambda m, x, y, s: _call.pack_scaled(x, s)[:24], "panel"),
    (lambda m, x, y, s: _call.bias_bf16(y, x)[:24], "panel"),
    (lambda m, x, y, s: _call.unary(x, "gelu_tanh", m.pin)[:24], "panel"),
    (lambda m, x, y, s: _call.unary(x, "silu", m.pin)[:24], "panel"),
    (lambda m, x, y, s: _call.unary(x, "sigmoid", m.pin)[:24], "panel"),
    (lambda m, x, y, s: _call.softmax(x, m.pin)[:24], "panel"),
    (lambda m, x, y, s: _call.rms_norm(x, 1e-6, m.pin)[:24], "panel"),
    (lambda m, x, y, s: _call.layer_norm(x, 1e-6, m.pin)[:24], "panel"),
    (lambda m, x, y, s: _call.bias_bf16(_product(m, x, y) * 2.0 ** 120, y)[:24], "panel"),
    (lambda m, x, y, s: (_product(m, y, x) * 0.5)[:24], "cleared"),
    (lambda m, x, y, s: _peak(x), "cleared"),
    (lambda m, x, y, s: (_call.pack_scaled(z := _call.unary(x, "silu", m.pin), s)[:24], _peak(z)), "host"),
    (lambda m, x, y, s: _call.transpose_fp8(_call.pack_scaled(x, s))[:, :24], "cleared"),
    (lambda m, x, y, s: torch.exp(_call.unary(x, "silu", m.pin).reshape(16, 64))[:12], "host"),
    (lambda m, x, y, s: (x * 0.5)[:24], "host"),
    (lambda m, x, y, s: _call.unary(torch.cat(((z := _call.unary(x, "sigmoid", m.pin))[16:], z[:16])), "silu", m.pin)[:16], "host"),
    (lambda m, x, y, s: _call.unary(torch.cat((x[:24], y[:8])), "silu", m.pin), "host"),
    (lambda m, x, y, s: _call.softmax(torch.nn.functional.pad(x[:24, :20], (0, 12, 0, 8)), m.pin)[:24, :20], "host"),
    (lambda m, x, y, s: (_product(m, x, y) * 0.5)[24:25], "cleared"),
    (lambda m, x, y, s: _product(m, y, y, x)[:24], "host"),
    (lambda m, x, y, s: _call.transpose_fp8(_call.pack_scaled(x, s))[:24], "cleared"),
    (lambda m, x, y, s: _call.pack_scaled(_first(x, 24, 24), s)[:24], "cleared"),
    (lambda m, x, y, s: _call.mul_bf16(_first(x, 24, 24), y)[:24, :24], "panel"),
], ids="mul sub pack add gelu silu sigmoid softmax rms layer product right peak both turn host scale moved "
       "joined columns returned partial turned narrow lanes".split())
def test_a_reader_of_each_row_alone_takes_a_tile_with_rows_of_padding(use, tile):
    """No word in the rows below reaches a real row. For a PACK or an exponent that needs padding, Atlas clears them."""
    activate()
    model = _Tail(use, design)
    draw = torch.Generator().manual_seed(3)
    x, y = (torch.randn(32, 32, generator=draw).bfloat16() for _ in range(2))
    inputs = x, y, torch.ones(1, 1, dtype=torch.int32)
    program = torch.export.export(model, inputs)
    expected = torch.utils._pytree.tree_leaves(program.module()(*inputs))
    first, *site = [n.name for n in program.graph.nodes if n.op == "call_function"]
    window_panels.panelize(program, {"first": [first], "site": site})
    held = next(n for n in program.graph.nodes if n.name == first)
    taken = any(user.target not in window_panels._LAYOUT for user in held.users)
    cleared = any(node.target == torch.ops.aten.full.default for node in program.graph.nodes)
    assert (taken, cleared) == {"host": (False, False), "panel": (True, False), "cleared": (True, True)}[tile]
    x[24:] = _WORDS.to(torch.uint16).view(torch.bfloat16)[:, None]
    for kept, value in zip(expected, torch.utils._pytree.tree_leaves(_Reference(program.module(), garbage_collect_values=False).run(*inputs)), strict=True):
        assert torch.equal(kept.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))
    if any(n.target == _call.pack_fp8.default for n in program.graph.nodes) and tile == "panel":
        x[23, 0] = torch.nan  # The last real row keeps the whole check.
        with pytest.raises(ValueError, match="pack requires finite"):
            _Reference(program.module(), garbage_collect_values=False).run(*inputs)


def _row_product(m, x, y):
    left = _call.pack_fp8(_call.unary(x, "silu", m.pin), 127)
    right = _call.pack_fp8(y, 127)
    first = torch.ops.merlin_contract.tile(left, right, *m.identity)
    return _call.bias_bf16(torch.ops.merlin_contract.tile(left, right, *m.identity, first) * 0.5, m.bias)


class _Row(_Tail):
    """A site reads one row over padding, and a layout repeats its first row for a product with 24 rows."""
    def __init__(self, use, design):
        super().__init__(use, design)
        self.register_buffer("bias", torch.arange(32).bfloat16())
        self.register_buffer("exponent", torch.ones(1, 1, dtype=torch.int32))

    def forward(self, row, y):
        made = self.use(self, torch.nn.functional.pad(row, (0, 0, 0, 31)), y)
        tile, *others = made if isinstance(made, tuple) else (made,)
        repeated = tile[:1].expand(24, 32)
        return _call.mul_bf16(y, torch.nn.functional.pad(repeated, (0, 0, 0, 8)))[:24], *others


@pytest.mark.parametrize("use, repeats, taken", [
    (_row_product, True, True),
    (lambda m, x, y: _call.bias_bf16(x, None, 0x3f80), True, True),
    (lambda m, x, y: _call.mul_bf16(x, _call.unary(x, "sigmoid", m.pin)), True, True),
    (lambda m, x, y: _call.softmax(x, m.pin), True, True),
    # Each reader works on a row alone, but the rows of the other operand differ.
    (lambda m, x, y: _call.mul_bf16(_call.unary(x, "silu", m.pin), y), True, False),
    (lambda m, x, y: _product(m, x, y, _product(m, y, y)) * 0.5, True, False),
    # These read or write other rows, so the zeros stay.
    (lambda m, x, y: _product(m, y, x) * 0.5, False, False),
    (lambda m, x, y: _call.transpose_fp8(_call.pack_scaled(x, m.exponent)).to(torch.bfloat16), False, False),
    (lambda m, x, y: (_call.unary(x, "silu", m.pin), _peak(x)), False, False),
    (lambda m, x, y: (z := _call.unary(x, "sigmoid", m.pin), z), False, False),
], ids="product one lanes softmax other partial right turned exponent returned".split())
def test_one_row_is_repeated_when_each_reader_works_on_each_row_alone(use, repeats, taken):
    """The panels after the row hold it 32 times then, so the product reads one of them and no layout of the host."""
    activate()
    model = _Row(use, design)
    row, y = (torch.randn(rows, 32, generator=torch.Generator().manual_seed(3)).bfloat16() for rows in (1, 32))
    program = torch.export.export(model, (row, y))
    expected = program.module()(row, y)
    calls = [n for n in program.graph.nodes if n.op == "call_function"]
    at = next(i for i, node in enumerate(calls) if node.target == torch.ops.aten.expand.default)
    names = [node.name for node in calls]
    window_panels.panelize(program, {"site": names[:at], "repeat": [names[at]], "scale": names[at + 1:]})
    pads = [node for node in program.graph.nodes if node.target == torch.ops.aten.pad.default and node.args[1] == [0, 0, 0, 31]]
    assert bool(pads) != repeats
    # The product with the 24 rows is the one after which the program crops.
    scale = next(node for node in reversed(program.graph.nodes) if node.target == _call.mul_bf16.default)
    assert (scale.args[1].target not in window_panels._LAYOUT) == taken
    for kept, value in zip(expected, program.module()(row, y), strict=True):
        assert torch.equal(kept.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))


@pytest.mark.parametrize("parts, cut, held", [
    (lambda made, more, last, y: [made[:1], more[:, :64]], "slice", ["unary", "slice"]),
    (lambda made, more, last, y: [made[:1], more], "more", ["unary", "more"]),
    # The numbers of the last part start after those of the input before it.
    (lambda made, more, last, y: [made[:1], more, last], "more", ["unary", "more", "last"]),
    # Nothing else reads this slice, so it cannot stay without the join.
    (lambda made, more, last, y: [made[:1], more, y[:1]], "more", None),
    # A border between two parts lies in a tile.
    (lambda made, more, last, y: [made[:1, :16], more], "cat", None),
    (lambda made, more, last, y: [made[:1], more[:, :48], last], "cat", None),
], ids="slice input between left start end".split())
@pytest.mark.parametrize("read", [False, True])
def test_the_tiles_of_one_part_of_a_row_do_not_wait_for_the_other(parts, cut, held, read):
    """Atlas has the first tile already. The join stays when a tile needs two parts, or when something else reads it."""
    class Joined(_Tail):
        def forward(self, row, more, last, y):
            made = _call.unary(torch.nn.functional.pad(row, (0, 0, 0, 31)), "silu", self.pin)
            whole = torch.cat(parts(made, more, last, y), -1)
            wide = torch.nn.functional.pad(whole, (0, 0, 0, 31))
            tiles = tuple(_call.mul_bf16(_call.unary(wide[:, i:i + 32], "silu", self.pin), y)[:1] for i in (0, 32, 64))
            return (*tiles, whole) if read else tiles

    activate()
    model = Joined(None, design)
    inputs = tuple(torch.randn(rows, width, generator=torch.Generator().manual_seed(3)).bfloat16()
                   for rows, width in ((1, 32), (1, 80), (1, 32), (32, 32)))
    program = torch.export.export(model, inputs)
    names, calls = [n.name for n in program.graph.nodes if n.op == "call_function"], program.graph.nodes
    unary, cat = names.index("unary"), names.index("cat")
    origins = {"unary": names[:unary + 1], "parts": names[unary + 1:cat], "cat": ["cat"], "rest": names[cat + 1:]}
    replay = torch.fx.Interpreter(program.module(), garbage_collect_values=False)
    joined = window_panels.panelize(program, origins)
    rows = [node.args[0] for node in calls if node.target == torch.ops.aten.expand.default]
    assert rows[0].name == "row" and len(rows) == 2 and rows[1].name.rsplit("_", 1)[0] == (cut if held or read else "cat")
    # Lowering drops a call that nothing reads, so none is left. The value of the join is known from its parts.
    assert all(node.users for node in calls if node.op == "call_function")
    gone = held and not read
    assert origins["cat"] == ([] if gone else ["cat"])
    assert ("cat" in joined) == bool(gone) and (not gone or [n.rsplit("_", 1)[0] for n in joined["cat"][0]] == held)
    captured = torch.fx.Interpreter(program.module(), garbage_collect_values=False)
    for kept, value in zip(replay.run(*inputs), captured.run(*inputs), strict=True):
        assert torch.equal(kept.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))
    lineage = {"cat": origins["cat"]}  # An export has no padded rows, so only the join is the same value here.
    joined = {site: value for site, value in joined.items() if site == "cat"}
    assert not window_panels.check_sites(replay, captured, lineage, joined)
    if gone:
        last = next(n for n in captured.env if n.name == joined["cat"][0][-1])
        captured.env[last] = captured.env[last] + 1
        assert window_panels.check_sites(replay, captured, lineage, joined) == ["cat"]


@pytest.mark.parametrize("flat, unread, site", [
    (False, False, None), (True, False, None), (False, True, None), (False, False, "expand"), (False, False, "slices"),
], ids="cut flat unread expand slices".split())
def test_a_joined_row_is_cut_only_where_the_capture_repeats_and_cuts_it(flat, unread, site):
    """Its parts have two dimensions, no call of Atlas is left unread, and no call of the model changes its value."""
    class Joined(_Tail):
        def forward(self, row, more, y):
            made = _call.unary(row.expand(32, 32), "silu", self.pin)
            whole = torch.cat([made[0], more[0]] if flat else [made[:1], more], -1)
            wide = whole.expand(32, 96)
            tiles = wide[:, 64:96] if unread else wide[:, :32], wide[:, 32:64]
            return tuple(_call.mul_bf16(_call.unary(tile, "silu", self.pin), y) for tile in tiles)

    activate()
    model = Joined(None, design)
    inputs = tuple(torch.randn(rows, width, generator=torch.Generator().manual_seed(3)).bfloat16()
                   for rows, width in ((1, 32), (1, 64), (32, 32)))
    program = torch.export.export(model, inputs)
    expected = program.module()(*inputs)
    names = [n.name for n in program.graph.nodes if n.op == "call_function"]
    wide, = next(n for n in program.graph.nodes if n.name == "cat").users
    own = {None: [], "expand": [wide.name], "slices": [n.name for n in wide.users]}[site]
    first = names.index("cat")
    origins = {"made": names[:first], "cat": ["cat"], **{name: [name] for name in own}}
    origins["rest"] = [name for name in names[first + 1:] if name not in own]
    window_panels.panelize(program, origins)
    assert bool(origins["cat"]) == bool(flat or unread or site)
    assert all(node.users for node in program.graph.nodes if node.op == "call_function")
    for kept, value in zip(expected, program.module()(*inputs), strict=True):
        assert torch.equal(kept.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))


class _Repeated(torch.nn.Module):
    """The model repeats a joined row and slices it itself, so each of these calls is a site."""
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32, bias=False)

    def forward(self, x, row, more):
        silu, wide = torch.nn.functional.silu, self.join(torch.nn.functional.silu(row), more).expand(32, 96)
        return self.linear(x) * silu(wide[:, :32]) * silu(self.cut(wide))

    def join(self, *parts):
        return torch.cat(parts, -1)

    def cut(self, wide):
        return wide[:, 32:64]


class _RepeatedFlat(torch.nn.Module):
    """Capture repeats this row itself, for the lanes of the product, and its parts have one dimension."""
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 96, bias=False)

    def forward(self, x, row, more):
        return self.linear(x) * torch.cat([torch.nn.functional.silu(row)[0], more[0]], -1)


class _RepeatedStep(_Repeated):
    def cut(self, wide):
        return wide[:, 32:96:2]


@pytest.mark.parametrize("module", [_Repeated, _RepeatedFlat, _RepeatedStep])
def test_a_joined_row_that_the_model_cuts_or_joins_flat_keeps_its_calls(module, tmp_path):
    _captured(tmp_path, module=module, shapes=[(32, 32), (1, 32), (1, 64)], panels=True)


def _tail_graph(use, shape=None, tiles=3, later=0):
    """Export use over tiles, with a site for the products by one that make its operands, and panelize it.

    The last calls of use, as many as later says, are a site of their own.
    """
    activate()

    class Made(_Tail):
        def forward(self, *tiles):
            return self.use(self, *(_call.mul_bf16(x, None, 0x3f80) for x in tiles))

    model = Made(use, design)
    program = torch.export.export(model, tuple(torch.zeros(32, 32, dtype=torch.bfloat16) for _ in range(tiles)))
    names = [n.name for n in program.graph.nodes if n.op == "call_function"]
    last = len(names) - later
    sites = {"first": names[:tiles], "site": names[tiles:last]} | ({"later": names[last:]} if later else {})
    window_panels.panelize(program, sites, *[shape] * bool(shape))
    return program


def _first(x, rows, columns=32):
    return torch.nn.functional.pad(x[:rows, :columns], (0, 32 - columns, 0, 32 - rows))


def _zeroed(x):
    """Atlas multiplies the last rows by zero, which leaves a zero of either sign or a NaN there."""
    return _call.mul_bf16(x, _first(torch.ones(24, 32, dtype=torch.bfloat16), 24))


@pytest.mark.parametrize("use", [
    # Values stand beside the padding of the other operand, so the exponent needs a tile with padding of its own.
    lambda m, x, y, s: _peak(_first(_call.bias_bf16(_zeroed(x), y), 24)),
    # A partial sum holds values where the codes of its product are padding.
    lambda m, x, y, s: _peak(_first(
        _product(m, s, _first(y, 24), _product(m, s, y)) * 2.0 ** -14, 32, 24)),
    # A unary call tells a NaN from a zero.
    lambda m, x, y, s: _call.unary(_first(_zeroed(x), 24), "silu", m.pin),
    # The PACK may read the panel in place, and then it writes no padding for the transpose.
    lambda m, x, y, s: _call.transpose_fp8(_first(_call.pack_scaled(_first(x, 24), _peak(s)), 24)),
    # Every row of the sum is returned.
    lambda m, x, y, s: _call.bias_bf16(_first(_zeroed(x), 24), s),
], ids="sum seed nan turn kept".split())
def test_padding_ends_where_a_call_may_write_another_word(use):
    program, results = _tail_graph(use), []
    for words in (torch.zeros(8, dtype=torch.bfloat16), _WORDS.to(torch.uint16).view(torch.bfloat16)):
        x, y, scale = torch.ones(3, 32, 32, dtype=torch.bfloat16)
        x[24:] = y[24:] = words[:, None]
        results.append(program.module()(x, y, scale).contiguous().view(torch.uint8))
    assert torch.equal(*results)


@pytest.mark.parametrize("use", [
    lambda m, x, y, s: _call.bias_bf16(_first(x, 24), s), lambda m, x, y, s: _call.relu_bf16(_first(x, 24)),
    lambda m, x, y, s: _call.sub_bf16(_call.mul_bf16(_first(x, 24), None, 0xbf80), y),
    lambda m, x, y, s: _call.pack_scaled(
        _call.sub_bf16(_call.mul_bf16(_first(x, 24), None, 0xbf80), y), _peak(s)),
    lambda m, x, y, s: _product(m, _call.relu_bf16(_first(x, 32, 24)), s),
    lambda m, x, y, s: _product(m, _call.relu_bf16(_first(x, 24)), s),
    lambda m, x, y, s: torch.ops.aten._to_copy(torch.ops.aten._to_copy(
        _call.bias_bf16(_first(x, 24), None, 0x4000).expand(2, 32, 32) * 2.0, dtype=torch.float32), dtype=torch.bfloat16),
    lambda m, x, y, s: _call.bias_bf16(_call.bias_bf16(_first(x, 24), None, 0x4000), s[0]),
    lambda m, x, y, s: _call.unary(_call.bias_bf16(_first(x, 24), None, 0x4000), "silu", m.pin),
    lambda m, x, y, s: _call.bias_bf16(torch.nn.functional.pad(x[8:24], (0, 0, 0, 16)), None, 0x4000),
    lambda m, x, y, s: _call.sub_bf16(y, _call.bias_bf16(_first(x, 24), None, 0x4000)),
    lambda m, x, y, s: _product(m, s, y, _call.bias_bf16(_first(x, 24), None, 0x4000)),
], ids=["sum", "relu", "lane-after-lane", "pack-after-lanes", "product-of-columns", "product-of-rows", "rounded-planes",
        "sum-with-one-row", "unary", "joined-over-zeros", "second-operand", "partial-sum"])
def test_a_lane_keeps_the_padding_of_a_result_that_is_read_whole(use):
    x, y, s = torch.ones(3, 32, 32, dtype=torch.bfloat16)
    model = _Tail(use, design)
    found, value = _tail_graph(use).module()(x, y, s), use(model, x, y, s)
    assert torch.equal(found.view(torch.uint8), value.view(torch.uint8))


@pytest.mark.parametrize("later", [0, 4], ids=["site", "sites"])
def test_one_side_of_a_product_keeps_the_padding_that_meets_the_padding_of_the_other_side(later):
    """Each of the two lane calls alone may leave values there, since the codes of the other one are zero."""
    def use(m, x, y, s):
        left, right = _first(x, 32, 24), _first(y, 32, 24)
        return _product(m, _call.mul_bf16(left, None, 0x4000), _call.mul_bf16(right, None, 0x4000))

    x, y, s = torch.ones(3, 32, 32, dtype=torch.bfloat16)
    model = _Tail(use, design)
    found, value = _tail_graph(use, later=later).module()(x, y, s), use(model, x, y, s)
    assert torch.equal(found.view(torch.uint8), value.view(torch.uint8))


def test_a_lane_keeps_the_padding_of_a_result_that_is_returned_twice_with_other_crops():
    """The first place keeps 32 rows of 24 columns, and the second one 24 rows of 32 columns."""
    def use(m, x, y, s):
        z = _call.bias_bf16(_first(x, 32, 24), None, 0x4000)
        return x, z, z, x

    x = torch.ones(32, 32, dtype=torch.bfloat16)
    program = _tail_graph(use, (56, 56))
    found, value = (_crop([*tiles], (56, 56)) for tiles in (program.module()(x, x, x), use(None, x, x, x)))
    assert torch.equal(found.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))


def test_a_lane_moves_when_its_padding_keeps_its_words():
    """The host puts the result together over zeros, which are what the product by one makes of the padding."""
    def use(m, x, y, s):
        return _call.mul_bf16(torch.nn.functional.pad(x[8:24], (0, 0, 0, 16)), None, 0x3f80)

    x = torch.ones(32, 32, dtype=torch.bfloat16)
    program = _tail_graph(use)
    assert any(node.target == node.args[0].target == _call.mul_bf16.default for node in program.graph.nodes
               if node.op == "call_function")
    assert torch.equal(program.module()(x, x, x).view(torch.uint8), use(None, x, x, x).view(torch.uint8))


@pytest.mark.parametrize("lane, later", [
    (lambda tile, y: _call.mul_bf16(tile, None, 0x4000), 3),
    (lambda tile, y: _call.bias_bf16(tile, _first(y, 24)), 4),
], ids=["product", "sum-with-words-of-another-panel"])
def test_a_lane_moves_onto_a_panel_that_holds_zeros_in_the_padding(lane, later):
    """The ReLU stays on its padded tile, since its result is returned whole. So the next lane finds zeros there.

    The other operand of the sum keeps its padding, since its panel holds words there."""
    def use(m, x, y, s):
        inner = _call.relu_bf16(_first(x, 24))
        return lane(_first(inner, 24), y), inner

    inputs = torch.randn(3, 32, 32, generator=torch.Generator().manual_seed(3)).bfloat16()
    program = _tail_graph(use, later=later)
    relu, = (node for node in program.graph.nodes if node.target == _call.relu_bf16.default)
    assert any(node.target in (_call.mul_bf16.default, _call.bias_bf16.default) for node in relu.users)
    for found, value in zip(program.module()(*inputs), use(None, *inputs), strict=True):
        assert torch.equal(found.view(torch.uint8), value.view(torch.uint8))


@pytest.mark.parametrize("use", [
    lambda m, x, y, s: _call.bias_bf16(x, s[0]), lambda m, x, y, s: _call.bias_bf16(_first(x, 24), s[0])[:24],
    lambda m, x, y, s: _call.relu_bf16(torch.cat([x, y])),
], ids=["row-of-a-panel", "row-beside-padding", "whole-value"])
def test_a_lane_call_on_a_value_that_is_no_tile_stays(use):
    x, y, s = torch.randn(3, 32, 32, generator=torch.Generator().manual_seed(3)).bfloat16()
    found, value = _tail_graph(use).module()(x, y, s), use(None, x, y, s)
    assert torch.equal(found.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))


@pytest.mark.parametrize("use", [
    lambda m, x, y, s: _call.bias_bf16(_call.mul_bf16(_first(x, 24), None, 0x4000), None, 0x4000)[:24],
    lambda m, x, y, s: _call.bias_bf16(_call.bias_bf16(_first(x, 24), None, 0x4000), None, 0x3f00)[:24],
], ids=["operation", "literal"])
def test_the_lane_calls_of_a_site_move_together_only_when_they_are_alike(use):
    x, y, s = torch.randn(3, 32, 32, generator=torch.Generator().manual_seed(3)).bfloat16()
    found, value = _tail_graph(use).module()(x, y, s), use(None, x, y, s)
    assert torch.equal(found.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))


@pytest.mark.parametrize("factor", [0x3f80, 0xbf80], ids=["positive", "negative"])
def test_a_lane_beside_a_tile_is_no_padding_when_another_panel_holds_a_zero_there(factor):
    """A product that moved to the first panel would multiply the words of that panel there."""
    class Beside(torch.nn.Module):
        def forward(self, x, y, s):
            first, other = _call.mul_bf16(x, None, 0x3f80), _call.mul_bf16(_first(y, 32, 16), None, factor)
            return _call.mul_bf16(torch.cat([first[:, :16], other[:, 16:]], 1), s), other

    activate()
    program = torch.export.export(Beside(), tuple(torch.ones(3, 32, 32, dtype=torch.bfloat16)))
    inputs = [torch.randn(32, 32, generator=torch.Generator().manual_seed(i)).bfloat16() for i in range(3)]
    expected = program.module()(*inputs)
    origins, site = {}, []
    for node in program.graph.nodes:  # Each site is one product with the layout before it.
        if node.op == "call_function":
            site.append(node.name)
            if node.target == _call.mul_bf16.default:
                origins[node.name], site = site, []
    window_panels.panelize(program, origins)
    for kept, value in zip(expected, program.module()(*inputs), strict=True):
        assert torch.equal(kept.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))


class _Channels(_Tail):
    """A linear of 16 channels, whose weight and bias hold zeros beside them, and a reader of its tile."""
    def __init__(self, use, design, empty=(), full=False):
        super().__init__(use, design)
        codes = _call.pack_fp8(torch.randn(32, 32, generator=torch.Generator().manual_seed(5)).bfloat16(), 127)
        weight = codes.view(torch.uint8) * (torch.arange(32) < (32 if full else 16))[:, None]
        weight[list(empty)] = 0
        self.register_buffer("weight", weight.view(torch.float8_e4m3fn))
        self.register_buffer("bias", _first(torch.ones(32, 32, dtype=torch.bfloat16), 32, 16).contiguous())
        self.register_buffer("lanes", torch.arange(32).bfloat16().repeat(32, 1))
        self.register_buffer("signed", torch.where(torch.arange(32) < 16, self.bias, -0.0))

    def forward(self, x, y):
        product = torch.ops.merlin_contract.tile(_call.pack_fp8(x, 127), self.weight, *self.identity)
        return self.use(self, _call.bias_bf16(product * 2.0 ** -10, self.bias), y)


def _silu(m, x):
    return _call.unary(_first(x, 32, 16), "silu", m.pin)


def _row(m, x, y):
    return _call.row_span([y, _first(x, 32, 16), m.lanes], "rms_norm", 48, 1e-5, 1, m.pin)


def _with_padding(m, x, other):
    """The padding of another panel stands beside the channels."""
    return [_call.unary(torch.cat([x[:, :16], other[:, 16:]], 1), "silu", m.pin), other]


def _update(m, x, y):
    m.bias.add_(1)
    return _silu(m, x)


@pytest.mark.parametrize("use, module, taken", [
    (lambda m, x, y: _silu(m, x), {}, True),
    (lambda m, x, y: [_silu(m, x), _first(x, 32, 16)], {}, True),
    (_row, {}, True),
    (lambda m, x, y: _silu(m, _call.sub_bf16(x, _first(y, 32, 16))), {}, True),
    (lambda m, x, y: [_silu(m, x), _peak(_first(x, 32, 16))], {}, True),
    (lambda m, x, y: _silu(m, x), {"empty": (5, 15)}, True),
    (lambda m, x, y: _silu(m, x), {"full": True}, False),
    (lambda m, x, y: [_silu(m, z := _call.mul_bf16(x, y)), _peak(_first(z, 32, 16))], {}, False),
    (lambda m, x, y: _silu(m, _call.mul_bf16(x, m.signed)), {}, False),
    (lambda m, x, y: _row(m, _call.mul_bf16(x, None, 0xbf80), y), {}, False),
    (lambda m, x, y: _silu(m, _call.mul_bf16(x, None, 0x7f80)), {}, False),
    (lambda m, x, y: _silu(m, _call.bias_bf16(x, y)), {}, False),
    (lambda m, x, y: _silu(m, x.reshape(64, 16)[:32]), {}, False),
    (lambda m, x, y: _with_padding(m, x, _call.mul_bf16(_first(y, 32, 16), None, 0xbf80)), {}, False),
    (lambda m, x, y: _with_padding(m, x, _call.mul_bf16(_first(y, 32, 16), y)), {}, False),
    (_update, {}, False),
], ids="reader returned row sum two empty full other signed negative infinite values moved beside input changed".split())
def test_a_reader_takes_a_tile_beside_whose_channels_the_panel_holds_the_word_zero(use, module, taken):
    """Every reader may see the padding then, and a zero with a sign, a NaN, or a weight that changes ends it."""
    activate()
    model = _Channels(use, design, **module)
    x, y = (torch.randn(32, 32, generator=torch.Generator().manual_seed(seed)).bfloat16() for seed in (3, 4))
    source = torch.export.export(model, (x, y)).run_decompositions({})
    program = copy.deepcopy(source)
    names = [n.name for n in program.graph.nodes if n.op == "call_function"]
    window_panels.panelize(program, {"linear": names[:4], "site": names[4:]})
    readers = [n for n in program.graph.nodes if n.op == "output" or n.target in (
        _call.unary.default, _call.row_span.default)]
    assert any(window_panels._moves(tile) for n in readers for tile in n.all_input_nodes) != taken
    for word in (None, torch.nan, torch.inf, -0.0, -1.0):
        if word is not None:
            y[:, 16:] = word
        results = [torch.utils._pytree.tree_leaves(_Reference(p.module(), garbage_collect_values=False).run(x, y))
                   for p in (source, program)]
        for kept, value in zip(*results, strict=True):
            assert torch.equal(kept.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))


def test_rows_of_tiles_are_taken_once_only_with_the_same_padding():
    """The first tile holds the zeros of a pad beside its rows, and the second what Atlas left there."""
    def use(m, x, y, s):
        made = _zeroed(x)
        rows = torch.cat([_first(made, 24), made])
        return [_call.unary(rows[i:i + 32], "silu", m.pin) for i in (0, 32)]

    x = torch.ones(32, 32, dtype=torch.bfloat16)
    x[24:] = torch.nan
    clean, kept = _tail_graph(use).module()(x, x, x)
    assert not clean[24:].isnan().any() and kept[24:].isnan().all()


@pytest.mark.parametrize("heads, rows, alone, copies", [
    (4, 32, False, 1), (128, 1, False, 32), (8, 24, False, 4), (3, 32, True, 3)], ids="one rows heads alone".split())
def test_the_host_repeats_a_value_only_as_often_as_its_tiles_reach(heads, rows, alone, copies):
    """Tiles of 24 rows start at three places, so they reach four heads. A site of layout alone keeps its value."""
    class Repeat(torch.nn.Module):
        def forward(self, x, s):
            whole = s.expand(1, heads, rows, 32).reshape(-1, 32)
            return torch.cat([_call.mul_bf16(x[i:i + 32], whole[i:i + 32]) for i in range(0, heads * rows, 32)])

    activate()
    g = torch.Generator().manual_seed(3)
    inputs = [torch.randn(heads * rows, 32, generator=g).bfloat16(), torch.randn(1, 1, rows, 32, generator=g).bfloat16()]
    program = torch.export.export(Repeat(), tuple(inputs))
    expected = program.module()(*inputs)
    calls = [node.name for node in program.graph.nodes if node.op == "call_function"]
    window_panels.panelize(program, {"repeat": calls[:2], "mul": calls[2:]} if alone else {"mul": calls})
    made, = (node for node in program.graph.nodes if node.target == torch.ops.aten.expand.default)
    assert made.meta["val"].shape == (1, copies, rows, 32)
    assert torch.equal(program.module()(*inputs), expected)
    run = torch.fx.Interpreter(program.module(), garbage_collect_values=False)
    run.run(*inputs)
    layouts = [node for node in run.env if node.target in window_panels._LAYOUT]
    assert layouts and all(node.meta["val"].stride() == run.env[node].stride() for node in layouts)


@pytest.mark.parametrize("shape, use", [
    ((32, 24), lambda v: v[:24].as_strided((2, 2), (2, 1))), ((32, 24), lambda v: v[:24].exp()),
    ((32, 0), lambda v: _call.mul_bf16(torch.nn.functional.pad(v[:24], (0, 0, 0, 32)), None, 0x4000)),
    ((0, 24), lambda v: _call.mul_bf16(torch.nn.functional.pad(v[:24], (0, 32, 0, 8)), None, 0x4000))],
    ids="strided host rows columns".split())
def test_a_repeated_value_stays_whole_beside_a_reader_of_its_storage_or_when_empty(shape, use):
    """A transposed value that is repeated is a copy in rows. Repeated once it would have the strides of the value."""
    class Repeat(torch.nn.Module):
        def forward(self, x):
            rows = x.permute(1, 0).expand(4, x.shape[1], x.shape[0])
            return use(rows.reshape(4 * x.shape[1], x.shape[0]))

    activate()
    x = torch.randn(shape, generator=torch.Generator().manual_seed(3)).bfloat16()
    program = torch.export.export(Repeat(), (x,))
    expected = program.module()(x)
    window_panels.panelize(program, {"repeat": [n.name for n in program.graph.nodes if n.op == "call_function"]})
    made, = (node for node in program.graph.nodes if node.target == torch.ops.aten.expand.default)
    assert made.meta["val"].shape == (4, shape[1], shape[0])
    assert torch.equal(program.module()(x), expected)


@pytest.mark.parametrize("words", [(0xbf80, 0x0080), (0xbf80, 0x4000)])
def test_calls_with_another_constant_do_not_share_their_new_calls(words):
    """Each of the two calls reads one half of both panels."""
    def use(m, x, y, s=None):
        tiles = torch.cat([x[:16], y[:16]]), torch.cat([x[16:], y[16:]])
        return [_call.mul_bf16(tile, None, word) for tile, word in zip(tiles, words)]

    x, y = torch.randn(2, 32, 32, generator=torch.Generator().manual_seed(5)).bfloat16()
    for found, value in zip(_tail_graph(use).module()(x, y, x), use(None, x, y), strict=True):
        assert torch.equal(found, value)


def _power(x):
    exponent = _peak(x)
    return _call.power_of_two(exponent, exponent)


@pytest.mark.parametrize("cell, taken", [
    (lambda peak: peak * (peak != -1 << 31), True), (lambda peak: peak * (peak != 0), False),
    (lambda peak: peak * peak, False), (lambda peak: peak * 2, False), (lambda peak: peak + 1, False)],
    ids=["quantizer", "other marker", "square", "double", "sum"])
def test_a_power_reads_the_peak_itself_only_behind_the_marker_of_the_quantizer(cell, taken):
    """The power counts the absent exponent as 0, so it needs that product alone not."""
    def use(m, x):
        return _call.power_of_two(cell(_peak(x)), torch.ones((1, 1), dtype=torch.int32))

    program = _tail_graph(use, tiles=1)
    power, = (n for n in program.graph.nodes if n.target == _call.power_of_two.default)
    assert (power.args[0].target == _call.peak_exponent.default) == taken
    for x in (torch.full((32, 32), 24.0, dtype=torch.bfloat16), torch.zeros((32, 32), dtype=torch.bfloat16)):
        assert torch.equal(program.module()(x), use(None, x))


def _beside_minus_zero(scale, rows, columns):
    """The minimum with a mask that holds -0.0 beside the product, so the scale is no word 0 there."""
    limit = _first(torch.full((rows, columns), -math.inf, dtype=torch.bfloat16), rows, columns)
    return _call.min_bf16(scale, _call.mul_bf16(limit, None, 0xbf80))


@pytest.mark.parametrize("factor, keys, taken", [
    (lambda s: [_first(s, 24, 24)], 24, True), (lambda s: [s], 24, False), (lambda s: [None, 0x7f80], 24, False),
    (lambda s: [_first(s, 24, 24)], 32, False),
    (lambda s: [export_capture._beside(_power(s), 24, 24)], 24, True),
    (lambda s: [_beside_minus_zero(_power(s), 24, 24)], 24, False),
    (lambda s: [export_capture._beside(s, 24, 24)], 24, False), (lambda s: [_power(s)], 24, False)],
    ids=["zeros", "factor", "literal", "values", "power", "minus zero", "any scale", "whole power"])
def test_a_softmax_reads_padding_that_its_product_made(factor, keys, taken):
    """An infinite factor makes NaN of the zeros beside the product, unless it is zero there itself."""
    def use(m, x, y, s):
        scores = _call.mul_bf16(_product(m, _first(x, 24), _first(y, keys)) * 2.0 ** -14, *factor(s[:1, :1].expand(32, 32)))
        lanes = torch.arange(32).bfloat16().expand(32, 32).contiguous()
        return _call.row_span([_first(scores, 24, 24), lanes], "softmax", 24, None, 0, m.pin)[:24, :24]

    span, = (n for n in _tail_graph(use).graph.nodes if n.target == _call.row_span.default)
    assert (span.args[0][0].target == _call.mul_bf16.default) == taken


@pytest.mark.parametrize("use", [
    lambda m, x: (torch.arange(32)[:, None] * torch.arange(32)[None]).reshape(16, 64) + x.reshape(16, 64),
    lambda m, x: _call.unary(torch.nn.functional.pad(x[:, :24], (0, 8), "reflect"), "silu", m.pin),
    lambda m, x: _call.unary(torch.nn.functional.pad(x[:, :24], (0, 8), "replicate"), "silu", m.pin),
    lambda m, x: _call.pack_scaled(torch.nn.functional.pad(x[:, :24], (0, 8), value=0.5), _peak(x)),
    lambda m, x: _call.unary(torch.cat([x, x]).split(32)[1], "silu", m.pin),
], ids="outer reflect replicate half split".split())
def test_host_calls_beside_the_panels_stay(use):
    x = torch.randn(32, 32, generator=torch.Generator().manual_seed(3)).bfloat16()
    program = _tail_graph(use, tiles=1)
    expected = use(_Tail(use, design), x)
    assert torch.equal(program.module()(x).float(), expected.float())


@pytest.mark.parametrize("rows, shape, alone", [(24, (1, 24, 32), True), (24, (28, 32), False), (24, (56, 32), False),
                                                (24, None, False)])
def test_a_returned_panel_may_hold_padding_that_its_crop_drops(rows, shape, alone):
    program = _tail_graph(lambda m, x, *_: (_call.unary(_first(x, rows), "silu", m.pin),), shape, 1)
    reader, = (n for n in program.graph.nodes if n.target == _call.unary.default)
    assert (reader.args[0].target == _call.mul_bf16.default) == alone


@pytest.mark.parametrize("use, taken", [
    # A unary call may tell the NaN word that the cast writes in a real row from the word of the panel.
    (lambda m, x, s: _call.unary(x, "silu", m.pin)[:24], False),
    # A softmax of a row that is all NaN gives 0 for some of these words.
    (lambda m, x, s: _call.row_span([x], "softmax", 32, None, 0, m.pin)[:24], False),
    # A PACK gives every NaN word one result, but the rows of padding are returned.
    (lambda m, x, s: _call.pack_scaled(x, s), False),
    (lambda m, x, s: _call.pack_scaled(x, s)[:24], True)], ids=["nan", "row", "padding", "neither"])
def test_a_padded_tile_that_a_cast_rounds_meets_both_rules(use, taken):
    program = _tail_graph(lambda m, x, y: use(m, _first(x.float(), 24).to(torch.bfloat16), _peak(y)), tiles=2)
    panel = next(n for n in program.graph.nodes if n.target == _call.mul_bf16.default)
    reader, = (n for n in program.graph.nodes if n.target in (
        _call.unary.default, _call.row_span.default, _call.pack_scaled.default))
    assert (panel in reader.all_input_nodes) == taken


def _live(x):
    return _call.pack_scaled(x, _peak(x))


@pytest.mark.parametrize("read, gone", [
    (lambda m, x, y: _live(x), True),
    (lambda m, x, y: (_live(x), _live(torch.cat([x.view(1, 32, 32)[0, 4:], y[:4]]))), True),
    # A unary call gives a NaN of its own for each, and the program may return the word itself.
    (lambda m, x, y: _call.unary(x, "silu", m.pin), False),
    (lambda m, x, y: (_live(x), _call.unary(torch.cat([x.view(1, 32, 32)[0, 4:], y[:4]]), "silu", m.pin)), False),
    (lambda m, x, y: (_live(x), x), False), (lambda m, x, y: (_live(x), x.view(1, 32, 32)[:, 4:]), False),
    (lambda m, x, y: (_live(x), x * 1), False)], ids="live joined unary beyond output view host".split())
@pytest.mark.parametrize("join, moves", [
    (lambda x, y: torch.cat([x, y]), True), (lambda x, y: torch.cat([x, y + 1]), False), (lambda x, y: torch.cat([x, y]), None),
    (lambda x, y: torch.nn.functional.pad(torch.cat([x, y])[:28], (0, 0, 0, 4), value=0.1), False)], ids="moves sum read value".split())
def test_a_join_moves_bf16_words_when_no_reader_tells_the_casts_around_it(read, gone, join, moves):
    def use(m, x, y):
        cast = torch.ops.aten._to_copy.default
        wide = join(cast(x[8:], dtype=torch.float32), cast(y[:8], dtype=torch.float32))
        made = read(m, cast(wide, dtype=torch.bfloat16), y)
        return made if moves is not None else (made, wide)  # The program also returns the FP32 value.

    program = _tail_graph(use, tiles=2)
    x, y = torch.randn(2, 32, 32, generator=torch.Generator().manual_seed(4)).bfloat16()
    words = torch.tensor([0x7fc0, 0xffc0, 0x7f81, 0xff81, 0x7f80, 0xff80, 0x8000], dtype=torch.uint16).view(torch.bfloat16)
    x[9, 3:10], y[2, 20:27] = words, words  # NaNs of both signs, infinities, and a negative zero
    model = _Tail(use, design)
    # The products by one that make the tiles give every NaN as 0x7fc0, so the reference reads what they give.
    expected = use(model, *(_call.mul_bf16(tile, None, 0x3f80) for tile in (x, y)))
    for value, own in zip(*(torch.utils._pytree.tree_leaves(v) for v in (program.module()(x, y), expected)), strict=True):
        assert torch.equal(value.contiguous().view(torch.uint8), own.contiguous().view(torch.uint8))
    casts = [n for n in program.graph.nodes if getattr(n.meta.get("val"), "dtype", None) == torch.float32]
    assert (not casts) == bool(gone and moves)


def test_each_reader_that_masks_nans_gives_every_nan_word_the_result_of_zero():
    """This proves the list that lets a layout move BF16 words. It does not catch a reader that treats a lane by its place."""
    words = torch.arange(1 << 16, dtype=torch.int32).to(torch.uint16)
    rounded = words.view(torch.bfloat16).float().bfloat16()
    changed = words != rounded.view(torch.uint16)
    assert changed.sum() == 253 and words.view(torch.bfloat16)[changed].isnan().all() and rounded[changed].isnan().all()
    values, zeros = words.view(torch.bfloat16), torch.zeros(32, 32, dtype=torch.bfloat16)
    nans = torch.cat([values[values.isnan()], zeros.reshape(-1)[254:]]).reshape(32, 32)  # Any number could hide a small result.

    def masks(read, *args):
        return torch.equal(*(read(tile, *args).view(torch.uint8) for tile in (nans, zeros)))

    def low(tile):  # The exponent of a tile in which a signaling NaN counts as a small number
        return _peak(torch.where(tile.isnan() & (tile.view(torch.int16) & 0x40 == 0), 2.0**-20, tile))

    cells = [(torch.full((1, 1), e, dtype=torch.int32),) for e in range(-128, 129)]
    cases = {_call.pack_fp8.default: [(scale,) for scale in range(255)], _call.pack_scaled.default: cells,
             _PEAK: [(), *cells]}
    assert cases.keys() == set(_MASKED)
    for target, options in cases.items():
        assert all(masks(partial(target, offset=-8) if target is _PEAK else target, *args) for args in options)
    assert not masks(low)


def test_a_product_in_place_reads_codes_of_a_pack():
    """The codes of another call would need their own proof that a product admits each of them."""
    def use(m, x, y, s):
        turned = _call.transpose_fp8(_call.pack_scaled(x, s))
        return (torch.ops.merlin_contract.tile(_first(turned, 24), _call.pack_fp8(y, 127), *m.identity) * 0.5)[:24]

    product, = (n for n in _tail_graph(use).graph.nodes if n.target == torch.ops.merlin_contract.tile.default)
    assert product.args[0].target == torch.ops.aten.pad.default


def test_a_restore_is_checked_on_the_fewest_rows_that_are_real():
    """The first product has 16 real rows and the second, which goes on from it, has 24."""
    def use(m, x, y, s):
        partial = _product(m, _first(x, 16), s)
        return (_product(m, _first(y, 24), s, partial) * 2.0 ** 120)[:16]

    program = _tail_graph(use)
    x, y, s = torch.zeros(3, 32, 32, dtype=torch.bfloat16)
    x[16:], s[:] = 448, 448
    result = _Reference(program.module(), garbage_collect_values=False).run(x, y, s)
    assert not result.any()
    packs = [n for n in program.graph.nodes if n.target == _call.pack_fp8.default]
    assert all(n.args[0].target == _call.mul_bf16.default for n in packs)


def test_rows_of_two_tiles_are_followed_once(monkeypatch):
    """Both tiles of each softmax read both tiles of the one before it."""
    seen, alone = [], window_panels._alone
    monkeypatch.setattr(window_panels, "_alone", lambda *args: seen.append(args) or alone(*args))

    def use(m, *tiles):
        tiles = [_first(x, 24) for x in tiles]
        for _ in range(10):
            tiles = [_call.row_span(tiles, "softmax", 64, None, i, m.pin) for i in range(2)]
        return tiles[0][:24], tiles[1][:24]

    program = _tail_graph(use, tiles=2)
    assert not any(n.target == torch.ops.aten.pad.default for n in program.graph.nodes)
    assert len(seen) < 200


class _Step(torch.nn.Module):
    def forward(self, run, *args):
        return run(*args)


class _Steps(torch.nn.Module):
    """Run use(step, *inputs), where each step(run, *values) is a site of its own."""
    def __init__(self, use):
        super().__init__()
        self.use, self.steps = use, torch.nn.ModuleList(_Step() for _ in range(24))

    def forward(self, *inputs):
        steps = iter(self.steps)
        return self.use(lambda run, *values: next(steps)(run, *values), *inputs)


def _panelized(use, *shapes, fault=None):
    """Panelize small sites of lanes and layout, compare every word and site, and return the lane calls of each site.

    A fault is a site and an operand. The first two calls of that site trade it, and the check must name the site.
    """
    activate()
    model, draw = _Steps(use), torch.Generator().manual_seed(3)
    inputs = tuple(torch.randn(shape, generator=draw).bfloat16() for shape in shapes)
    program, before = (torch.export.export(model, inputs) for _ in range(2))
    origins = {}
    for node in program.graph.nodes:
        if node.op == "call_function":
            origins.setdefault(list(node.meta["nn_module_stack"])[-1], []).append(node.name)
    origins = {calls[-1]: calls for calls in origins.values()}  # a site has the name of its result
    joined = window_panels.panelize(program, origins)
    nodes = {node.name: node for node in program.graph.nodes}
    lanes = [[nodes[name] for name in calls if nodes[name].target in window_panels._LANES]
             for calls in origins.values()]
    if fault:
        site, slot = fault
        first, second = lanes[site][:2]
        tiles = first.args[slot], second.args[slot]
        first.update_arg(slot, tiles[1])
        second.update_arg(slot, tiles[0])
        program.graph_module.recompile()
    words = torch.tensor([0x7fc1, *_WORDS], dtype=torch.uint16).view(torch.bfloat16)
    for x in inputs:  # NaNs, infinities, and a negative zero too
        x.reshape(-1)[:len(words)] = words[:x.numel()]
    old, new = (torch.fx.Interpreter(p.module(), garbage_collect_values=False) for p in (before, program))
    results = [torch.utils._pytree.tree_leaves(run.run(*inputs)) for run in (old, new)]
    if fault:
        assert list(origins)[site] in window_panels.check_sites(old, new, origins, joined)
        return
    for kept, value in zip(*results, strict=True):
        assert kept.dtype == value.dtype
        assert torch.equal(*(v.reshape(-1).contiguous().view(torch.uint8) for v in (kept, value)))
    assert not window_panels.check_sites(old, new, origins, joined)
    return lanes


def _on_panels(calls, slot=0):
    """Whether every call reads a tile that Atlas made. The multiply of aten restores a product there."""
    made = [call.args[slot].target for call in calls]
    return all(target == torch.ops.aten.mul.Tensor or not str(target).startswith("aten.") for target in made)


_double = lambda x: export_capture._product(x, 2.0)  # noqa: E731
_turned = lambda x: x.permute(1, 0)  # noqa: E731


def _under(step, x, y):
    """A sum under a permute of a product that something else reads too."""
    made = step(_double, x)
    return made, step(export_capture._sum, step(_turned, made), y)


def _beside_math(step, x, y):
    """The host's own arithmetic beside the sum is no device step, however long it is."""
    return *_under(step, x, y), step(lambda v: v.exp().permute(1, 0).exp().permute(1, 0).exp(), y)


def _between(step, x, y):
    """The host's arithmetic between two calls of Atlas is a host step, and the sum before it still moves."""
    made, total = _under(step, x, y)
    return made, step(_double, step(lambda v: v.permute(1, 0).exp().permute(1, 0), total))


def _turned_heads(step, x, y):
    """A permute of three dimensions that is not its own inverse, one of them counted from the end."""
    made = step(_double, x)
    turned = step(lambda v: v.reshape(4, 8, 32).permute(-1, 0, 1).reshape(128, 8), made)
    return made, step(export_capture._sum, turned, y)


def _both(step, x, y):
    """Both operands are under a permute, and the first one comes from the host."""
    made, other = step(_double, x), step(_turned, y)
    return made, step(export_capture._sum, other, step(_turned, made))


def _squared(step, x, y):
    """Both operands are one value under the permute."""
    made = step(_double, x)
    turned = step(_turned, made)
    return made, y, step(export_capture._product, turned, turned)


def _chained(step, x, y, z):
    """The product after the sum moves with it."""
    made = step(_double, x)
    return made, step(export_capture._product, step(export_capture._sum, step(_turned, made), y), z)


def _reshaped_between(step, x, y):
    """The product comes under both layouts, the one before the sum and the one after it."""
    made = step(_double, x)
    total = step(export_capture._sum, step(_turned, made), y)
    return made, step(export_capture._product, step(lambda v: v.reshape(100, 20), total), y.reshape(100, 20))


def _viewed(step, x, y):
    """The model's view of the product asks for its elements in their order in memory."""
    made = step(_double, x)
    return made, step(lambda v: v.view(32, 128), step(export_capture._product, y, step(_turned, made)))


def _over(step, x, y):
    """A sum of host values whose copies a product reads beside a tile of its own."""
    made, factor = step(_double, x), step(lambda y: export_capture._sum(y, 1.0), y)
    return step(export_capture._product, made, step(lambda y: y.expand(24, 50), factor))


def _joined_after(step, x, y):
    """The model joins two copies of the one tile of the sum."""
    made, total = _under(step, x, y)
    return made, step(lambda v: torch.cat([v, v]), total)


def _led(step, x, y):
    """The copies of a sum of host values stand along a new first dimension."""
    made, factor = step(_double, x), step(lambda y: export_capture._sum(y, 1.0), y)
    return step(export_capture._product, made, step(lambda y: y.expand(3, 8, 50).reshape(24, 50), factor))


def _copied(step, x, y):
    """One tile of the sum would be eight."""
    made, factor = step(_double, x), step(lambda y: export_capture._sum(y, 1.0), y)
    return step(export_capture._product, made, step(lambda y: y.expand(8, 32, 32).reshape(256, 32), factor))


def _beside_copies(step, x, y):
    """The copies of another sum would be eight tiles for one, so that sum stays. The two sums here move."""
    copied, other = _copied(step, x, y), step(lambda x: x.reshape(32, 256), x)
    made, total = _under(step, x, other)
    return copied, made, step(export_capture._sum, step(_turned, total), x)


def _restored(step, x, y):
    """A sum under a permute of a matrix product, whose scale Atlas restores with a multiply of aten."""
    held = SimpleNamespace(identity=mxu1_capture.register_tile(design))
    return step(export_capture._sum, step(_turned, step(lambda x, y: _product(held, x, y) * 2.0, x, y)), y)


def _waited(step, x, y, steps):
    """A sum under a permute after more steps of Atlas, so the trade makes the longest chain one step shorter."""
    made = step(_double, x)
    for _ in range(steps):
        made = step(_double, step(torch.exp, made))
    return made, step(export_capture._sum, step(_turned, made), y)


def _beside_rotary(step, x, y, z, cos, sin):
    """The tiles of the rotary heads are boxes of panels as they are. A trade there would cost a step, and with it the
    trade beside them."""
    waited = _waited(step, x, y, 2)
    heads = step(lambda v: v.reshape(20, 2, 32).permute(1, 0, 2), step(_double, z))
    turned = step(lambda v: torch.cat([export_capture._product(v[..., 16:]), v[..., :16]], -1), heads)
    return waited, step(export_capture._sum, step(export_capture._product, heads, cos),
                        step(export_capture._product, turned, sin))


def _beside_joined(step, x, y):
    """The host joins a tile from halves of two panels. Under the permute the product would still wait for the host,
    and the softmax would wait for the product."""
    pin = row_capture.register_rows(design)
    halves = step(lambda b, c: torch.cat([b[:16], c[:16]]), step(_double, x), step(_double, y))
    total = step(export_capture._product, step(_turned, halves), y)
    return step(lambda v: _call.softmax(v, pin), total), *_waited(step, x, y, 1)


@pytest.mark.parametrize("use, shapes, slot, sites", [
    (_restored, [(32, 32), (32, 32)], 0, [0]),
    (_beside_rotary, [(40, 50), (50, 40), (20, 64), (20, 32), (20, 32)], 0, [3]),
    (_beside_joined, [(32, 32), (32, 32)], 0, [-1]),
    (_under, [(40, 50), (50, 40)], 0, [1]), (_under, [(32, 32), (32, 32)], 0, [1]),
    (_beside_math, [(40, 50), (50, 40)], 0, [1]), (_between, [(40, 50), (50, 40)], 0, [1]),
    (_turned_heads, [(32, 32), (128, 8)], 0, [1]), (_both, [(40, 50), (40, 50)], 1, [1]),
    (_squared, [(40, 50), (50, 40)], 0, [1]), (_squared, [(40, 50), (50, 40)], 1, [1]),
    (_viewed, [(64, 64), (64, 64)], 1, [1]),
    (_chained, [(40, 50), (50, 40), (50, 40)], 0, [1, 2]), (_reshaped_between, [(40, 50), (50, 40)], 0, [1, 2]),
    (_joined_after, [(32, 32), (32, 32)], 0, [1]), (_over, [(24, 50), (1, 50)], 1, [2]),
    (_led, [(24, 50), (8, 50)], 1, [2]), (_beside_copies, [(256, 32), (8, 1, 32)], 0, [4, 5])],
    ids="restored rotary joined_tile under one_tile math between heads both square square_right view chain reshape joined over led copies".split())
def test_a_lane_trades_places_with_a_layout_beside_it(use, shapes, slot, sites):
    """The lanes of these sites run on the tiles of a product, so no host step lies between them."""
    lanes = [c for c in _panelized(use, *shapes) if c]
    assert all(_on_panels(lanes[site], slot) and len(lanes[site]) == len(lanes[0]) for site in sites)


def test_a_relu_moves_before_a_flatten_beside_a_trade():
    """A trade in the program makes the flatten a reshape, so the ReLU moves onto the panels of both products."""
    def use(step, x, y):
        parts = step(_double, x), step(export_capture._product, x)
        whole = step(lambda *v: torch.cat(v).reshape(1, 80, 50), *parts)
        return *_under(step, x, y), step(export_capture._relu, step(lambda v: v.flatten(0, 1), whole))

    assert _on_panels(_panelized(use, (40, 50), (50, 40))[-1])


def _in_turn(step, x, y, steps=0):
    """A rotary reads the rows of three heads in turn, and each head reads the same rows, which the host rounds. Each
    panel holds rows of one head, so a tile takes many boxes of it."""
    total, product = export_capture._sum, export_capture._product
    made = step(_double, x)
    left, right = (step(lambda v: v.reshape(10, 3, 64)[..., half], made) for half in (slice(32), slice(32, 64)))
    cos, sin = (step(lambda v: call(v.float()).expand(10, 3, 32).bfloat16(), y) for call in (torch.cos, torch.sin))
    first = step(total, step(product, left, cos), step(product, right, sin))
    second = step(total, step(product, right, cos), step(product, left, sin))
    result = step(_double, step(lambda a, b: torch.cat([a, b], -1).reshape(10, 192), first, second))
    return (result, *_waited(step, x, x.reshape(192, 10), steps)) if steps else result


def test_heads_in_turn_run_on_their_panels_when_a_step_goes():
    with pytest.warns(UserWarning, match="heads in turn, where the host makes 53 calls for 47"):
        lanes = [c for c in _panelized(_in_turn, (10, 192), (10, 1, 32)) if c]
    assert [len(calls) for calls in lanes] == [6, 3, 3, 3, 3, 3, 3, 6] and all(map(_on_panels, lanes[1:]))
    # Each product reads one tile of its table for all heads.
    assert all(len({call.args[1] for call in lanes[site]}) == 1 for site in (1, 2, 4, 5))


def test_heads_in_turn_keep_their_tiles_when_no_step_goes():
    """Another chain of the program is longer, so nothing waits less."""
    lanes = [c for c in _panelized(partial(_in_turn, steps=3), (10, 192), (10, 1, 32)) if c]
    assert len(lanes[1]) == 1 and not _on_panels(lanes[1])


def test_a_site_with_heads_in_turn_still_counts_the_tiles_that_it_cuts():
    """One product of the site reads heads in turn and one reads halves across the panels. The tiles of the site need
    39 host calls and the cut halves 63, so the heads in turn are compared with the 39."""
    def both(v, w):
        return (export_capture._product(v.reshape(10, 3, 64)[..., :32].reshape(30, 32)),
                export_capture._product(torch.cat([w[:, 100:], w[:, :100]], -1), 3.0))

    def use(step, x, y):
        made, other = step(_double, x), step(_double, y)
        return *step(both, made, other), made, other

    with pytest.warns(UserWarning, match="the host makes 91 calls for 39"):
        lanes = [c for c in _panelized(use, (10, 192), (20, 200)) if c]
    assert len(lanes) == 3 and _on_panels(lanes[2])


def _windows(step, value, y, *sites, lanes=None):
    """A product reads one row of codes as tiles of 32 lanes, as a linear layer does after a flatten."""
    identity = mxu1_capture.register_tile(design)
    for site in (*sites, lambda v: (_call.pack_fp8(v, 127), torch.full((), -8, dtype=torch.int32))[0]):
        value = step(site, value)

    def product(codes, y):
        codes = codes[:, :lanes] if lanes else codes
        row = torch.nn.functional.pad(codes, (0, -codes.shape[1] % 32, 0, 31))
        tiles = [row] if row.shape[1] == 32 else [row[:, i:i + 32] for i in range(0, row.shape[1], 32)]
        return [torch.ops.merlin_contract.tile(v, _call.pack_fp8(y, 127), *identity) * 1.0 for v in tiles]

    return step(product, value, y)


_flat = lambda v: v.permute(1, 0).reshape(1, 50, 40).flatten(1)  # noqa: E731


def _flattened(step, x, y):
    made = step(_double, x)
    return made, _windows(step, step(_flat, made), y, _call.relu_bf16)


def _flattened_codes(step, x, y):
    made = step(_double, x)
    return made, _windows(step, step(_flat, made), y)


def _flattened_host(step, x, y):
    """The host has every word, so Atlas would need a step of its own for the codes."""
    return step(_double, x), _windows(step, step(_flat, x), y, _call.relu_bf16)


def _flattened_few(step, x, y):
    """The product reads one tile of codes, which lie on four panels."""
    made = step(_double, x)
    return made, _windows(step, step(_flat, made), y, _call.relu_bf16, lanes=32)


def _flattened_part(step, x, y):
    """A slice in the site of a whole ReLU is no cut into tiles."""
    made = step(_double, x)
    return made, _windows(step, step(_flat, made), y, lambda v: _call.relu_bf16(v[:, 5:1500]))


def _flattened_then_part(step, x, y):
    made = step(_double, x)
    return made, _windows(step, step(_flat, made), y, lambda v: _call.relu_bf16(v)[:, 5:1500])


def _flattened_whole(step, x, y):
    """No layout that a trade follows lies before this ReLU, so it stays one call on the whole value."""
    made = step(_double, x)
    flat = step(lambda v: v.permute(1, 0)[None].flatten(1), made)
    return made, _windows(step, flat, y, lambda v: _call.relu_bf16(v)[:, 5:1500])


def _flattened_beside_few(step, x, y):
    """The product of one tile keeps its codes there, and the other one still gets its codes from the panels."""
    return _flattened(step, x, y), _flattened_few(step, step(torch.exp, x), y)


def _flattened_beside_steps(step, x, y):
    """On the panels of its other operand the sum would wait for the host, and the softmax after it for the sum."""
    pin = row_capture.register_rows(design)
    first, second = step(_double, step(torch.exp, y)), step(_double, y)
    total = step(export_capture._sum, step(_turned, first), second)
    return _flattened(step, x, y), first, second, step(lambda v: _call.softmax(v, pin), total)


def _cut_codes(step, x, y):
    """The site of the PACK cuts its operand, and the product reads the tiles of codes themselves."""
    identity = mxu1_capture.register_tile(design)
    made = step(_double, x)
    codes = step(lambda v: [_call.pack_fp8(tile, 127) for tile in export_capture._split(v)], step(_turned, made))
    return made, step(lambda codes, y: [torch.ops.merlin_contract.tile(v, _call.pack_fp8(y, 127), *identity) * 1.0
                                        for v in codes], codes, y)


def _in_order(step, x, y):
    """The tiles of codes are the panels already."""
    made = step(_double, x)
    return made, _windows(step, step(lambda v: v.reshape(1, 32), made), y, _call.relu_bf16)


@pytest.mark.parametrize("use, shape, codes", [
    (_flattened, (40, 50), 4), (_flattened_codes, (40, 50), 4), (_flattened_host, (40, 50), 63),
    (_flattened_few, (40, 50), 1), (_flattened_part, (40, 50), 47), (_flattened_then_part, (40, 50), 47),
    (_flattened_whole, (40, 50), 47), (_flattened_beside_few, (40, 50), 5), (_flattened_beside_steps, (40, 50), 63),
    (_cut_codes, (40, 50), 4), (_in_order, (1, 32), 1)],
    ids="relu alone host few part then whole beside steps cut order".split())
def test_codes_are_made_on_the_panels_that_hold_their_words(use, shape, codes):
    """The host lays out codes and no BF16 words when Atlas made the words on fewer panels than a product reads."""
    lanes = _panelized(use, shape, (32, 32))
    graph = next(calls[0].graph for calls in lanes if calls)
    packs = [node for node in graph.nodes if node.target == _call.pack_fp8.default]
    assert len({pack.args[0] for pack in packs}) == codes + 1  # and the weight


@pytest.mark.parametrize("use, shapes, fault", [
    (_under, [(40, 50), (50, 40)], (2, 1)), (_over, [(24, 50), (1, 50)], (1, 0))], ids=["under", "over"])
def test_a_wrong_tile_of_a_traded_lane_names_its_site(use, shapes, fault):
    _panelized(use, *shapes, fault=fault)


def _wide_rows(cut, tall=37, wide=50, whole=False, program="softmax", lanes=50):
    """A softmax or norm of the rows of lanes that cut takes, tall ones of each of four heads, between two products.

    Both products have 64 padded rows for each head. The site packs the rows of all heads. If whole, the program
    also returns the packed tiles with the rows of padding at their end.
    """
    def use(step, x):
        pin, identity = row_capture.register_rows(design), mxu1_capture.register_tile(design)
        spell, size = row_capture.Spell(program, pin, lanes), 4 * tall
        # Nobody may read the last rows of a head, so they hold NaN.
        made = step(_double, step(lambda v: torch.where(torch.arange(64)[:, None] < 48, v, torch.nan)[..., :wide], x))
        packed = step(lambda v: cut(v).reshape(-1, lanes), made)
        eps, kept = None if program == "softmax" else 1e-6, -(-size // 32) * 32 if whole else size
        result = step(lambda v: export_capture._crop(spell(export_capture._split(v), eps), (kept, lanes)), packed)
        heads = step(lambda v: v[:size].reshape(4, tall, lanes), result)
        codes = step(lambda v: [_call.pack_fp8(tile, 127) for tile in export_capture._split(
            torch.nn.functional.pad(v, (0, 64 - lanes, 0, 64 - tall)).reshape(256, 64))], heads)
        made = step(lambda codes, y: export_capture._crop([torch.ops.merlin_contract.tile(
            v, _call.pack_fp8(y[0, :32, :32], 127), *identity) * 1.0 for v in codes], (4, 64, 64))[:, :tall], codes, x)
        return (made, result) if whole else made

    return use


def _spans(use):
    """The row calls, and whether they read tiles that Atlas made, or would if that saved host calls."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lanes = _panelized(use, (4, 64, 64))
    graph = next(calls[0].graph for calls in lanes if calls)
    spans = [node for node in graph.nodes if node.target == _call.row_span.default]
    return spans, any("keep their tiles" in str(warning.message) for warning in caught) or all(
        tile.target == _call.mul_bf16.default for span in spans for tile in span.args[0][:2])


@pytest.mark.parametrize("cut, options", [
    (lambda v: v[:, :37], {}), (lambda v: v[:, :37], {"program": "rms_norm"}),
    (lambda v: v[:, :37], {"program": "layer_norm"}),
    (lambda v: torch.cat([v[2:, :37], v[:2, :37]]), {}),
    # Two heads of 48 rows start on the same row of a tile, so only their tiles tell which panels belong together.
    (lambda v: torch.cat([v[:, :48, :32], torch.cat([v[2:, :48, 32:], v[:2, :48, 32:]])], -1), {"tall": 48})],
    ids="heads rms layer turned mixed".split())
def test_a_softmax_wider_than_a_tile_runs_on_the_panels_of_its_scores(cut, options):
    """Four heads of 64 padded rows are eight rows of two panels, and packed they were five or six."""
    spans, taken = _spans(_wide_rows(cut, **options))
    assert taken and len(spans) == 16 and [span.args[4] for span in spans].count(1) == 8
    # Equal words could hide two exchanged panels, so name them. Panel 2 g + c holds the lanes from 32 c of tile row g.
    made = [n for n in spans[0].graph.nodes if n.target == _call.mul_bf16.default and n.args[0] not in spans]
    reads = [tuple(map(made.index, span.args[0][:2])) for span in spans]
    apart = 4 if "tall" in options else 0  # The mixed rows go on two heads later.
    assert set(reads) == {(2 * g, 2 * ((g + apart) % 8) + 1) for g in range(8)}
    assert sorted(read[span.args[4]] for read, span in zip(reads, spans)) == list(range(16))


@pytest.mark.parametrize("cut, options", [
    # The two panels of a row hold other rows, or the same rows of a tile in another order.
    (lambda v: torch.cat([v[:, :37, :32], torch.cat([v[:, :32, 32:], v[:, 33:38, 32:]], 1)], -1), {}),
    (lambda v: torch.cat([torch.cat([v[:, :27, :32], v[:, 32:37, :32]], 1),
                          torch.cat([v[:, 32:37, 32:], v[:, :27, 32:]], 1)], -1), {"tall": 32}),
    # The last rows hold their two tiles in the other order. No word shows it, since a sum over whole tiles is the same.
    (lambda v: torch.cat([v[:, :16], torch.cat([v[:, 16:48, 32:], v[:, 16:48, :32]], -1)], 1),
     {"tall": 48, "wide": 64, "lanes": 64}),
    # The rest of a row lies in another head, comes from the host, or has words beside it in its panel.
    (lambda v: torch.cat([v[:, :37, :16], torch.cat([v[2:, :37, 16:], v[:2, :37, 16:]])], -1), {}),
    (lambda v: torch.cat([v[:, :37, :32], v[:, :37, 32:].exp()], -1), {}),
    (lambda v: v[:, :37, :50], {"wide": 64}),
    (lambda v: v[:, :37], {"whole": True})],  # The program returns rows of padding.
    ids="rows order places heads host beside read".split())
def test_a_softmax_keeps_its_rows_unless_panels_hold_each_of_them_whole(cut, options):
    assert not _spans(_wide_rows(cut, **options))[1]


def test_a_softmax_of_whole_panels_keeps_its_calls_in_order():
    spans, taken = _spans(_wide_rows(lambda v: v, tall=64, wide=64, lanes=64))
    made = [n for n in spans[0].graph.nodes if n.target == _call.mul_bf16.default and n.args[0] not in spans]
    assert taken and [made.index(span.args[0][span.args[4]]) for span in spans] == list(range(16))


def _two_constants(step, x, *lanes):
    """The two rows of tiles of one site read the same program with another constant."""
    pin = row_capture.register_rows(design)

    def spans(v, *lanes):
        tiles = export_capture._split(v)
        return export_capture._crop([_call.row_span([*tiles[k:k + 2], lanes[k // 2]], "softmax", 50, None, i, pin)
                                     for k in (0, 2) for i in range(2)], (64, 50))

    return step(spans, step(_double, x), *lanes)


def test_new_rows_keep_their_constant():
    _panelized(_two_constants, (64, 50), (32, 32), (32, 32))


def _twice(step, x, y):
    """Both halves of the columns are the same panel."""
    made = step(_double, x)
    rows = step(lambda v: torch.cat([v, v], 0).permute(1, 0)[:, :32], made)
    return made, step(export_capture._product, rows, step(lambda y: y[:, :32], y))


def _rounded(step, x, y):
    """The ReLU after the casts reads 0x7fc0 where the product reads any NaN."""
    made = step(_turned, step(export_capture._panel_relu, x))
    cast = step(lambda v: v.float().bfloat16(), made)
    return step(export_capture._product, made, y), step(export_capture._panel_relu, cast)


def _widened(step, x, y):
    """The program returns the FP32 result of a product itself, beside a value of the device."""
    return step(_double, x), step(lambda x: export_capture._product(x.float(), 2.0), x), step(_double, y)


def _filled(step, x, y):
    """The model pads with words of its own, which a sum before the pad would not see."""
    made, factor = step(_double, x), step(lambda y: export_capture._sum(y, 1.0), y)
    return step(export_capture._product, made, step(
        lambda y: torch.nn.functional.pad(y, (0, 0, 0, 23), "constant", 3.0), factor))


def _chained_over(step, x, y):
    """Two sites on host values. The second one moves, and the first one feeds it from the host."""
    made = step(_double, x)
    factor = step(_double, step(lambda y: export_capture._sum(y, 1.0), y))
    return step(export_capture._product, made, step(lambda y: y.expand(24, 50), factor))


def _viewed_over(step, x, y):
    """A view between two permutes, of a product of host values."""
    made = step(export_capture._product, y, step(_turned, x))
    return step(export_capture._panel_relu, step(_turned, step(lambda v: v.view(32, 128), made)))


def _joined_halves(step, x, y):
    """The other operand has a tile of its own, and from under the permute it would be read as two."""
    a, b, c = (step(_double, v) for v in (x, y, x))
    halves = step(lambda b, c: torch.cat([b[:16], c[:16]]), b, c)
    return a, b, c, step(export_capture._product, step(_turned, a), step(_turned, halves))


def _shared(step, x, y):
    """Three products read one permute, and each would need a layout of its own."""
    made, other = step(_double, x), step(_double, y)
    turned = step(_turned, made)
    return made, other, [step(export_capture._product, turned, v) for v in (x, y, y)]


def _read_by_host(step, x, y):
    made, factor = step(_double, x), step(lambda y: export_capture._sum(y, 1.0), y)
    return step(torch.exp, factor), step(export_capture._product, made, step(lambda y: y.expand(24, 50), factor))


def _mixed(step, x, y):
    """One site of a sum beside a difference."""
    made = step(_double, x)
    return made, step(lambda a, b: torch.cat([export_capture._sum(a[:, :32], b), export_capture._difference(
        a[:, 32:], b)], 1), step(_turned, made), y)


def _scaled(step, x, y):
    """One site whose two products have factors of their own."""
    made = step(_double, x)
    return made, step(lambda v: torch.cat([export_capture._product(v[:, :32], 2.0),
                                           export_capture._product(v[:, 32:], 3.0)], 1), step(_turned, made))


def _softened(step, x, y):
    """A softmax reads a whole row, so it is no lane."""
    made, pin = step(_double, x), row_capture.register_rows(design)
    return made, step(lambda v: _call.softmax(v, pin), step(_turned, made))


def _sliced(step, x, y):
    """The model takes some rows of the other operand."""
    return _under(step, x, step(lambda v: v[:50], y))


def _scalar(step, x, y):
    """The model takes the one element of a sum as a scalar, which has no tile."""
    return step(lambda v: v.reshape(()), step(export_capture._sum, x, y))


def _beside_steps(step, x, y):
    """Two other products wait for each other, so the program takes two device steps in any case."""
    return step(_double, step(torch.exp, step(_double, y))), *_under(step, x, y)


@pytest.mark.parametrize("use, shapes, slot", [
    (_scalar, [(1, 1), (1, 1)], None), (_mixed, [(64, 32), (32, 32)], 0), (_scaled, [(64, 32), (32, 32)], 0),
    (_softened, [(32, 32), (32, 32)], None),
    (_sliced, [(40, 50), (70, 40)], None),
    (_beside_steps, [(40, 50), (50, 40)], 0),
    (_twice, [(32, 32), (32, 64)], 0), (_rounded, [(32, 32), (32, 32)], None), (_widened, [(32, 32), (32, 32)], None),
    (_chained_over, [(24, 50), (1, 50)], None), (_filled, [(24, 50), (1, 50)], 1),
    (_copied, [(256, 32), (8, 1, 32)], 1), (_read_by_host, [(24, 50), (1, 50)], 1),
    (_viewed_over, [(64, 64), (64, 64)], None), (_joined_halves, [(32, 32), (32, 32)], 0),
    (_shared, [(32, 32), (32, 32)], 0)],
    ids="scalar mixed scaled softmax sliced steps twice rounded widened chain filled copied host view halves shared".split())
def test_a_trade_changes_no_word_and_adds_no_tile(use, shapes, slot):
    """With a slot, the last lanes still read that operand from the host."""
    calls = [c for c in _panelized(use, *shapes) if c]
    assert slot is None or not _on_panels(calls[-1], slot)


def test_a_site_that_cuts_a_part_of_an_operand_keeps_its_place():
    """The slice of the model lies in the site itself, so a trade would read the first rows of y instead."""
    class Part(torch.nn.Module):
        def forward(self, x, y):
            return _call.mul_bf16(_call.mul_bf16(x, y[32:64]).permute(1, 0), x)

    activate()
    x, y = (torch.randn(32 * n, 32, generator=torch.Generator().manual_seed(n)).bfloat16() for n in (1, 2))
    program = torch.export.export(Part(), (x, y))
    want, names = program.module()(x, y), [node.name for node in program.graph.nodes if node.op == "call_function"]
    at = names.index("permute")
    with pytest.warns(UserWarning, match="the site of mul_bf16 keeps its place, since it cuts a part of y"):
        window_panels.panelize(program, {"site": names[:at], "layout": names[at:at + 1], "last": names[at + 1:]})
    assert torch.equal(program.module()(x, y), want)


def _swap(program, origins, joined, site, slot):
    first, second = [n for n in program.graph.nodes
                     if n.name in origins[site] and not str(n.target).startswith("aten.")][:2]
    assert first.args[slot] is not second.args[slot]
    second.args = (*second.args[:slot], first.args[slot], *second.args[slot + 1:])


def _turn(program, origins, joined, site, slot):
    names, number = joined[site]
    joined[site] = names, number.flip(-1)


@pytest.mark.parametrize("fault, site, slot, use, rows", [
    (_swap, "mul", 1, _rotary, 5), (_swap, "neg", 0, _rotary, 5), (_turn, "transpose", None, _rotary, 5),
    (_swap, "sigmoid", 0, _squash, 64)])
def test_a_wrong_tile_on_another_grid_names_its_site(tmp_path, monkeypatch, fault, site, slot, use, rows):
    """A table tile of the other head, the panel of the other head, a folded layout read backwards, and the
    panel of the other head under a reader that keeps its grid."""
    panelize = window_panels.panelize

    def faulty(program, *args):
        origins, joined = args[0], panelize(program, *args)
        fault(program, origins, joined, site, slot)
        program.graph_module.recompile()
        return joined

    monkeypatch.setattr(window_panels, "panelize", faulty)
    with pytest.raises(ValueError, match=rf"source sites \['{site}'"):
        _capture_heads(tmp_path, use, rows)


def test_site_permissions_reach_placed_tiles(tmp_path):
    both = ["mxu0", "mxu1"]
    mixed = {"0": "mxu0", "2": "mxu1"}
    source = _export(tmp_path / "mixed", allowed=both, sites={k: [v] for k, v in mixed.items()})
    _place(source, tmp_path / "placed", mixed)
    with pytest.raises(ValueError, match="2: mxu0 is not authorized"):
        _place(source, tmp_path / "reassigned", mixed, selected={"2": "mxu0"})
    choice = _export(tmp_path / "choice", allowed=both)
    with pytest.raises(ValueError, match="select one"):
        _place(choice, tmp_path / "ambiguous", mixed)
    outputs = []
    for unit in both:
        units = dict.fromkeys(mixed, unit)
        golden, _ = _place(choice, tmp_path / unit, units, selected=units)
        outputs.append(golden)
    assert outputs[0] != outputs[1]
    default = _export(tmp_path / "default")
    narrower = _export(tmp_path / "narrower", allowed=both, sites=dict.fromkeys(mixed, ["mxu0"]))
    assert _place(default, tmp_path / "implicit", dict.fromkeys(mixed, "mxu1"))[0] == outputs[1]
    assert _place(narrower, tmp_path / "site", dict.fromkeys(mixed, "mxu0"))[0] == outputs[0]


def test_seed_and_restore_match_the_selected_hardware_golden(tmp_path):
    source = _export(tmp_path / "seed", width=64, allowed=["mxu0"])
    for case in source.fixtures:
        _, counts = _place(source, tmp_path / str(case.index), {"0": "mxu0"}, fixture=case.index)
        assert counts["VMATMUL_MXU0"] == counts["VMATMUL_ACC_MXU0"] == counts["VMUL_BF16"] == 1
        assert counts["VMATPOP_BF16_MXU0"] == counts["VFP8PACK"] == 2
    with pytest.raises(ValueError, match="0: mxu1 is not authorized"):
        _place(source, tmp_path / "illegal", {"0": "mxu0"}, selected={"0": "mxu1"})
    (source.export_dir / "policy.json").unlink()
    with pytest.raises(ValueError, match="missing inventory member"):
        load_export(source.root)


@pytest.mark.parametrize("row", [None, torch.nn.SiLU()])
def test_linear_golden_is_compared_with_the_hardware_file(tmp_path, row):
    from scripts.tile_flow import hw_fixtures

    def replay(out):
        capture(ROOT, design, source.root, tmp_path / out)
        return json.loads((tmp_path / out / "source.json").read_text())["mxu1_replay"]

    source = _export(tmp_path / "source", row=row)
    assert replay("before") == "no file"
    with pytest.MonkeyPatch.context() as env:
        env.setenv("CUDA_VISIBLE_DEVICES", "")
        hw_fixtures.main(["--bundle", str(source.root), "--out", str(source.root / "hw"), "--units", "mxu1",
                          "--threads", "1", "--no-compile"])
    assert replay("same") == "equal"
    path = source.root / "hw/fixtures_hw_mxu1.safetensors"
    tensors = load_file(path)
    tensors[source.fixtures[0].outputs[0].name].view(torch.int16).flatten()[0] ^= 1
    save_file(tensors, path)
    seal = json.loads((path.parent / "fixtures_hw.json").read_text())
    seal["files"][path.name]["sha256"] = sha256(path.read_bytes()).hexdigest()
    (path.parent / "fixtures_hw.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="inconsistent MXU1 fixture replay"):
        replay("changed")


@pytest.mark.parametrize("row,program", [
    (torch.nn.GELU(), "gelu_tanh"),
    (torch.nn.GELU(approximate="tanh"), "gelu_tanh"),
    (torch.nn.Sigmoid(), "sigmoid"),
    (torch.nn.SiLU(), "silu"),
    (torch.nn.Softmax(dim=-1), "softmax"),
    (torch.nn.RMSNorm(32, elementwise_affine=False), "rms_norm"),
    (torch.nn.LayerNorm(32, elementwise_affine=False), "layer_norm"),
])
def test_export_places_declared_rows(tmp_path, row, program):
    source = _export(tmp_path / "source", row=row)
    out = tmp_path / "placed"
    _, counts = _place(source, out, {"0": "mxu1"})
    assert not json.loads((out / "source.json").read_text())["host_operations"]
    for case in json.loads((out / "goldens/seal.json").read_text())["cases"]:
        entry, = case["bf16_vpu_rows"].values()
        assert entry["program"] == program
        assert entry["approved_departure"]
        named = {"softmax": goldens.SOFTMAX, "layer_norm": goldens.DECIDED[torch.ops.aten.layer_norm.default],
                 "rms_norm": goldens.DECIDED[torch.ops.aten.rms_norm.default]}
        assert entry["departure"] == named.get(program, goldens.TABLES)
        assert case["outputs_with_exported_rounding"] != case["outputs"]
        if isinstance(row, torch.nn.GELU):
            assert entry["approximate"] == row.approximate
    stages = design.software["row_programs"][program]["stages"]
    expected = Counter(["VFP8PACK", "VMATMUL_MXU1", "VMUL_BF16", *(s[1] for s in stages)])
    assert {op: counts[op] for op in expected} == expected


def test_policy_may_cover_more_than_the_exported_part(tmp_path, monkeypatch):
    source = _export(tmp_path / "source")
    bundle = export_capture.load_export(source.root)
    data = dict(bundle.metadata)
    other = {"kind": "linear", "status": "quantized", "weight": {"codes": "other.weight_codes"}}
    table = {**other, "kind": "embedding", "weight": {"codes": "table.weight_codes"}}
    data["quantized_sites"] = [*data["quantized_sites"], "other", "table"]
    data["policy"] = {**data["policy"], "sites": {**data["policy"]["sites"], "other": other, "table": table}}
    data["buffer_inventory"] = {**data["buffer_inventory"], "table.weight_codes": {}}
    monkeypatch.setattr(export_capture, "load_export", lambda root: replace(bundle, metadata=data))
    _place(source, tmp_path / "placed", {"0": "mxu1", "2": "mxu1"})
    data["buffer_inventory"] = {**data["buffer_inventory"], "other.weight_codes": {}}
    with pytest.raises(ValueError, match="missing or duplicated contraction policy site"):
        _place(source, tmp_path / "unbound", {"0": "mxu1", "2": "mxu1"})


def test_decomposition_builds_the_signature_tables_once(monkeypatch):
    class Buffers(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(64):
                self.register_buffer(f"b{i}", torch.full((2,), float(i)))

        def forward(self, x):
            return x + sum(getattr(self, f"b{i}") for i in range(64))

    builds = []
    table = ExportGraphSignature.inputs_to_buffers.fget
    monkeypatch.setattr(ExportGraphSignature, "inputs_to_buffers", property(lambda s: builds.append(s) or table(s)))
    program = torch.export.export(Buffers(), (torch.zeros(2),))
    plain = program.run_decompositions({})
    each = len(builds)
    with _signature_tables_once():
        once = program.run_decompositions({})
    assert len(builds) - each < 64 <= each
    assert str(once.graph) == str(plain.graph) and once.graph_signature == plain.graph_signature
    assert [(n.name, sorted(n.meta)) for n in once.graph.nodes] == [(n.name, sorted(n.meta)) for n in plain.graph.nodes]


def test_reshape_sites_are_indexed_once(monkeypatch):
    class Fake:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    class Values(dict):
        scans = 0

        def values(self):
            self.scans += 1
            return super().values()

    graph, names = torch.fx.Graph(), [f"r{i}" for i in range(8)]
    node = graph.placeholder("x")
    node.meta["val"] = torch.zeros(0)
    values = Values(x=Fake(owner=Fake(attributes={}, operands=())))
    for name, before in zip(names, ["x", *names]):
        node = graph.create_node("call_function", torch.ops.aten.reshape.default, (node, [-1]), name=name)
        node.meta["val"] = torch.zeros(len(values))  # each reshape changes the shape
        values[name] = Fake(owner=Fake(attributes={"prov.original_sites": [Fake(data=name)]}, operands=(values[before],)))
    converted = Fake(module=None, arguments=[], original_aten_sites=[], fx_values=values,
                     fx_operations={value.owner: name for name, value in values.items()})
    monkeypatch.setattr(export_capture, "source_tiles", lambda *args: [])

    found = export_capture._occurrences(Fake(graph=graph), {"site": names}, converted, None, None)
    assert values.scans == 1
    assert found == {name: dict(site="site", target=str(torch.ops.aten.reshape.default), operands=[before])
                     for name, before in zip(names, ["x", *names])}
    values["copy"] = Fake(owner=Fake(attributes={"prov.original_sites": [Fake(data="r3")]}, operands=()))
    with pytest.raises(ValueError, match="r3: missing or ambiguous MLIR value"):
        export_capture._occurrences(Fake(graph=graph), {"site": names}, converted, None, None)
    del values["copy"], values["r5"]
    with pytest.raises(ValueError, match="r5: missing or ambiguous MLIR value"):
        export_capture._occurrences(Fake(graph=graph), {"site": names}, converted, None, None)
