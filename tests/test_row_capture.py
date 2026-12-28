"""Authored row recognition on exported FX, before decomposition."""

import hashlib
import os
from pathlib import Path

import pytest
import torch
from m2m.quantize.authored import AuthoredRule, rewrite

from atlas_mlir_native import export_capture, row_capture, vector_capture
from atlas_mlir_native.row_capture import decompositions, quantizer, register_rows, Spell
from merlin.contracts import load_design
from atlas_mlir.exactness.goldens import _rms_chains as sealed, _row
from atlas_mlir.torchao import activate
from atlas_mlir_native.export_capture import _HostPanels, _rms_chains, CaptureRefusal, discharge_metadata_checks
from atlas_mlir_native.source_ops import RowOp
from atlas_mlir_native.vector_capture import bf16_word
from xdsl.utils.exceptions import VerifyException

design = load_design(os.environ["MERLIN_OOT_DESIGN"])


def _bf16(words):
    return torch.tensor(words, dtype=torch.uint16).view(torch.bfloat16)


def _capture(model, x):
    graph, sites = rewrite(torch.export.export(model, (x,)), quantizer(design))
    assert any(site["status"] == "replaced" for site in sites)
    return torch.export.export(graph, (x,))


def _checked(tmp_path, model, inputs, expected):
    path = tmp_path / "deployed.pt2"
    torch.export.save(_capture(model, *inputs), path)
    program = torch.export.load(path)
    assert export_capture._bytes(program.module()(*inputs)) == export_capture._bytes(expected)
    return program


def test_a_row_refuses_another_design_and_a_missing_or_changed_table(tmp_path, monkeypatch):
    model, x = torch.nn.Softmax(dim=-1), torch.randn((4, 32), generator=torch.Generator().manual_seed(3))
    other = load_design(os.environ["MERLIN_OOT_DESIGN"])
    pin = register_rows(other)
    other.software["row_programs"]["softmax"]["stages"].pop()
    result = row_capture.softmax(x.bfloat16(), pin)  # of the design as it was registered
    register_rows(design)
    assert torch.equal(result, row_capture.softmax(x.bfloat16(), pin))
    with pytest.raises(ValueError, match="softmax design mismatch"):
        row_capture.softmax(x, other.sha256)
    monkeypatch.setenv("MERLIN_NUMERICS_DIR", str(tmp_path))
    absent = load_design(os.environ["MERLIN_OOT_DESIGN"])
    absent.numerics["elementwise"]["exp"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="missing unary reference " + "0" * 64):
        row_capture.softmax(x.bfloat16(), register_rows(absent))
    for row in design.numerics["elementwise"].values():
        if row["rounding"] == "table":
            (tmp_path / row["sha256"]).write_bytes(bytes(1 << 17))
    with pytest.raises(ValueError, match="unary table length or digest mismatch"):
        _capture(model, x).module()(x)


def test_penguin_holds_every_table_of_the_design():
    tables = Path(os.environ["ATLAS_PENGUIN_ROOT"], "rtl-math/src/tables")
    held = {hashlib.sha256(path.read_bytes()).hexdigest() for path in tables.iterdir()}
    named = {row["sha256"] for row in design.numerics["elementwise"].values() if row["rounding"] == "table"}
    assert named and named <= held


def test_softmax_is_one_authored_call_before_decomposition(tmp_path):
    x = (torch.arange(65).float() / 16 - 2)[None, :]
    ep = _capture(torch.nn.Softmax(dim=-1), x)
    path = tmp_path / "softmax.pt2"
    torch.export.save(ep, path)
    restored = torch.export.load(path)
    call, = (n for n in restored.graph.nodes if n.op == "call_function")
    assert call.target == torch.ops.atlas_contract.softmax.default
    actual = restored.module()(x)
    assert actual.dtype == torch.float32
    assert actual.bfloat16().view(torch.uint16)[0].tolist()[::32] == [14996, 15369, 15740]
    assert not torch.equal(actual.bfloat16(), torch.softmax(x, -1).bfloat16())
    with pytest.raises(ValueError, match="design mismatch"):
        call.target(x, "0" * 64)
    with pytest.raises(ValueError, match="last axis"):
        _capture(torch.nn.Softmax(dim=0), x)


def test_clamp_precedes_exp_and_preserves_ordered_special_values(tmp_path):
    class Softmax(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten._softmax.default(x, -1, False)

    # Penguin rtl-math 6184baa. -1000 wraps through VEXP without the floor.
    x = torch.tensor([[0, 0x8000, 0xc47a, 0xff80], [0xff80] * 4, [0xff7f] * 4,
                      [0x7fc1, 0, 0, 0], [0xffc1, 0, 0, 0], [0x3f80, 0x4000, 0x4040, 0xff80]],
                     dtype=torch.uint16).view(torch.bfloat16)
    expected = _bf16([[0x3f00, 0x3f00, 0, 0], [0x7fc0] * 4, [0x3e80] * 4,
                      [0x7fc0] * 4, [0x7fc0, 0, 0, 0], [0x3db9, 0x3e7a, 0x3f2a, 0]])
    _checked(tmp_path, Softmax(), (x,), expected)


def _small_variance():
    words = [0x3a80, 0xba80, 0, 0x3b00, 0x3a00, 0xb980, 0x3a80, 0xba80]
    return torch.tensor([words * 64], dtype=torch.uint16).view(torch.bfloat16)


def test_layer_norm_keeps_the_exported_epsilon(tmp_path):
    class Normalize(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.layer_norm.default(x, [512], None, None, 1e-6, False)

    x = _small_variance()
    # Independent Penguin 6184baa reference, using VMUL on centered values.
    expected = [0x3f02, 0xbf68, 0xbe4c, 0x3f9c, 0x3e1e, 0xbec0, 0x3f02, 0xbf68]
    restored = _checked(tmp_path, Normalize(), (x,), _bf16([expected * 64]))
    call, = (n for n in restored.graph.nodes if n.op == "call_function")
    assert call.target == torch.ops.atlas_contract.layer_norm.default
    assert call.args[1] == 1e-6
    actual = restored.module()(x)
    assert not torch.equal(actual, call.target(x, 1e-5, call.args[2]))
    assert not torch.equal(actual, Normalize()(x))


class _Decomposed(torch.nn.Module):
    def __init__(self, axis=-1, power=2, shared=False):
        super().__init__()
        self.axis, self.power, self.shared = axis, power, shared

    def forward(self, x):
        mean = x.pow(self.power).mean([self.axis], keepdim=True)
        result = x * torch.rsqrt(mean + 1e-5)
        return (result, mean) if self.shared else result


def test_rms_norm_recognizes_the_whole_chain_and_the_direct_call(tmp_path):
    x = _small_variance().float()
    direct = torch.nn.RMSNorm(512, eps=1e-5, elementwise_affine=False)
    for model, count in [(_Decomposed(), 5), (direct, 1)]:
        # Penguin 6184baa uses VSQUARE before reduction here.
        expected = [0x3e97, 0xbe97, 0, 0x3f17, 0x3e17, 0xbd97, 0x3e97, 0xbe97]
        exported = _checked(tmp_path, model, (x,), _bf16([expected * 64]).float())
        call, = (n for n in exported.graph.nodes if n.op == "call_function")
        assert call.target == torch.ops.atlas_contract.rms_norm.default and call.args[1] == 1e-5
        assert len(call.meta["custom"]["m2m_lineage"]) == count
        actual = exported.module()(x)
        assert actual.dtype == x.dtype
        assert not torch.equal(actual, model(x))


class _EntryCast(torch.nn.Module):
    def __init__(self, entry=True, leave=True, shared=False, eps=1e-5, **options):
        super().__init__()
        self.options = options
        self.entry, self.leave, self.shared, self.eps = entry, leave, shared, eps

    def forward(self, x):
        h = x.to(torch.float32) if self.entry else x
        mean = h.pow(2).mean(-1, keepdim=True)
        y = h * torch.rsqrt(torch.add(mean, self.eps, **self.options))
        y = y.to(torch.bfloat16) if self.leave else y
        return (y, mean) if self.shared else y


@pytest.mark.parametrize("model,dtype,count", [
    (_EntryCast(), torch.bfloat16, 1), (_EntryCast(shared=True), torch.bfloat16, 0),
    (_EntryCast(leave=False), torch.bfloat16, 1), (_EntryCast(entry=False), torch.float32, 1),
    (_EntryCast(), torch.float16, 1), (_EntryCast(eps=-1e-5), torch.bfloat16, 0),
    (_EntryCast(alpha=2), torch.bfloat16, 0)])
def test_entry_cast_rms_chain_is_matched_by_structure(model, dtype, count):
    program = torch.export.export(model, (torch.ones((32, 40), dtype=dtype),))
    chains = sealed(program.graph)  # the golden replay reads the export with its metadata checks
    discharge_metadata_checks(program)
    found = {exit.name: sorted({exit.name, *(n.name for n in calls)})
             for exit, (_, _, calls) in _rms_chains(program.graph).items()}
    assert found == {name: calls for name, (_, _, calls) in chains.items()} and len(found) == count
    # The casts belong to the chain only when both are there and nothing else reads between them.
    assert all((len(calls) == 7) == (model.entry and model.leave and dtype == torch.bfloat16)
               for calls in found.values())


@pytest.mark.parametrize("model", [_Decomposed(axis=0), _Decomposed(power=3), _Decomposed(shared=True),
                                  torch.nn.LayerNorm(512), torch.nn.RMSNorm(512)])
def test_other_reductions_and_affine_parameters_are_not_absorbed(model):
    with pytest.raises(ValueError, match="no candidate matched|expected unweighted normalization"):
        _capture(model, _small_variance().float())


def test_implicit_rms_epsilon_uses_the_accumulation_type():
    x = _small_variance()
    default = torch.nn.RMSNorm(512, elementwise_affine=False)
    expected = torch.finfo(torch.float32).eps
    assert torch.equal(default(x), torch.nn.functional.rms_norm(x, [512], eps=expected))
    assert not torch.equal(default(x), torch.nn.functional.rms_norm(x, [512], eps=torch.finfo(x.dtype).eps))
    call, = (n for n in _capture(default, x).graph.nodes if n.op == "call_function")
    assert call.args[1] == expected


@pytest.mark.parametrize("model,program,words", [
    (torch.nn.Sigmoid(), "sigmoid", [0x7f80, 0x3f78]),
    (torch.nn.SiLU(), "silu", [0xff80, 0x404a]),
    (torch.nn.GELU(), "gelu_tanh", [0x8000, 0x4050]),
    (torch.nn.GELU(approximate="tanh"), "gelu_tanh", [0x8000, 0x4050]),
])
def test_activations_pin_the_program_and_design(model, program, words, tmp_path):
    x = torch.tensor([[-88.5, 3.25]], dtype=torch.bfloat16)
    ep = _checked(tmp_path, model, (x,), _bf16([words]))
    call, = (n for n in ep.graph.nodes if n.op == "call_function")
    assert call.target == torch.ops.atlas_contract.unary.default and call.args[1] == program
    assert ep.module()(x).view(torch.uint16).tolist() == [words]
    with pytest.raises(ValueError, match="design mismatch"):
        call.target(x, program, "0" * 64)


def test_fp32_silu_preserves_the_exported_dtype():
    x = torch.tensor([[5.0159077644348145] * 2])
    y = _capture(torch.nn.SiLU(), x).module()(x)
    assert y.dtype == x.dtype and y.tolist() == [[5.03125] * 2]
    assert not torch.equal(y, torch.nn.functional.silu(x))


@pytest.mark.parametrize("op,shape,dtype", [
    (torch.nn.SiLU(), (32, 32), torch.float32),
    (torch.nn.GELU(), (1, 24, 64), torch.bfloat16),
    (torch.nn.Softmax(-1), (32, 32), torch.float32),
    (torch.nn.Softmax(-1), (32, 1), torch.bfloat16),
])
def test_deployment_panels_rows_or_refuses_them(op, shape, dtype):
    x = (4 * torch.randn(shape, generator=torch.Generator().manual_seed(3))).to(dtype)
    x[..., 0, 0], x[..., 1, -1], x[..., 2, :] = float("nan"), float("inf"), float("-inf")
    program = torch.export.export(op, (x,))
    q = quantizer(design)
    if shape != (32, 1):  # a row takes padded panels and one entry cast, and a softmax needs two lanes
        graph, _ = rewrite(program, q)
        if dtype == torch.float32 and isinstance(op, torch.nn.Softmax):  # equal to the Penguin rows on every word
            from atlas_mlir.exactness.goldens import _row

            want = _row(torch.ops.aten.softmax.int, (x, -1), {})
            assert want.dtype == dtype and graph(x).view(torch.int32).equal(want.view(torch.int32))
        return
    with pytest.raises(CaptureRefusal, match="requires BF16 of rank two or more"):
        rewrite(program, q)


@pytest.mark.parametrize("target", [torch.ops.aten.silu.default, torch.ops.aten.sigmoid.default,
                                    torch.ops.aten.gelu.default])
def test_row_replay_refuses_a_raw_fp32_activation(target):
    with pytest.raises(ValueError, match="requires BF16"):
        _row(target, (torch.ones(1, 35, 48),), {})


def test_lanes_share_their_overloads_with_host_arithmetic(tmp_path):
    activate()
    import exporter.atlas_fx_ops  # noqa: F401

    class Scales(torch.nn.Module):
        def forward(self, x, y, z, scale):
            return (-(x * y) * x, y[0, 0] * x, x * 1.702, x + 3, z * y, y + z, (z > 0) * y, scale * x,
                    x - y, y - z, x - 3)

    generator = torch.Generator().manual_seed(7)
    z, y = (torch.randn(n, 35, 33, generator=generator) for n in (2, 1))
    inputs = z.bfloat16(), y.bfloat16(), z, torch.tensor(1.702)
    inputs[0][0, 0, 0] = -0.
    source = torch.export.export(Scales(), inputs)
    rules = [AuthoredRule(target, body, export_capture._check_lanes, "atlas.lanes") for target, body in (
        (torch.ops.aten.mul.Tensor, export_capture._product), (torch.ops.aten.neg.default, export_capture._product),
        (torch.ops.aten.add.Tensor, export_capture._sum), (torch.ops.aten.sub.Tensor, export_capture._difference))]
    model, reports = rewrite(source, export_capture._ExportQuantizer(None, None, extra_rules=rules))
    assert [r["site"] for r in reports] == ["mul", "neg", "mul_1", "mul_2", "mul_3", "add", "mul_4", "add_1", "mul_6",
                                           "sub", "sub_1", "sub_2"]
    path = tmp_path / "products.pt2"
    torch.export.save(torch.export.export(model, inputs), path)
    deployed = torch.export.load(path)
    # A constant or an FP32 operand is rounded to BF16 first, and the sum truncates.
    expected = list(Scales()(*inputs))
    expected[2] = inputs[0] * torch.tensor(1.702).bfloat16()
    expected[3] = vector_capture.bias_bf16(inputs[0], torch.tensor(3.).bfloat16())
    rounded = z.bfloat16()
    expected[4] = (rounded * inputs[1]).float()
    expected[5] = vector_capture.bias_bf16(rounded, inputs[1].expand_as(z)).float()
    expected[7] = inputs[3].bfloat16() * inputs[0]  # a 0-d FP32 operand leaves a BF16 result
    # A difference is the truncating sum with the negated operand.
    for index, x, y in ((8, inputs[0], inputs[1].expand_as(z)), (9, inputs[1].expand_as(z), rounded),
                        (10, inputs[0], torch.tensor(3.).bfloat16())):
        expected[index] = vector_capture.bias_bf16(x, -y).to(expected[index].dtype)
    for actual, expected in zip(deployed.module()(*inputs), expected, strict=True):
        assert export_capture._bytes(actual) == export_capture._bytes(expected)
    reasons = {h["site"]: h["reason"] for h in export_capture._host_operations(source, reports) if "reason" in h}
    assert list(reasons) == ["mul_5"] and "requires nonempty CPU BF16 or FP32" in reasons["mul_5"]
    origins = export_capture.lineage(source, deployed, reports, {}, design)
    export_capture.convert_checked(deployed, inputs, {r["site"]: origins[r["site"]] for r in reports}, design,
                                   vector_capture.decompositions(design))
    with pytest.raises(ValueError, match="changed operand edge"):
        export_capture.lineage(source, deployed, reports[:-1], {}, design)
    tile = next(n for n in deployed.graph.nodes if n.target == torch.ops.atlas_contract.mul_bf16.default
                and n.args[1] is None)
    assert tile.args[2] == 0xbf80
    tile.update_arg(2, 0x3f80)
    with pytest.raises(ValueError, match="changed lane constant"):
        export_capture.lineage(source, deployed, reports, {}, design)


def test_constant_words_match_torch():
    generator = torch.Generator().manual_seed(5)
    bits = torch.randint(-2 ** 31, 2 ** 31, (4096,), generator=generator).int()
    ties = bits & ~0xffff | 0x8000
    values = torch.cat([bits, ties, ties + 1, ties - 1]).view(torch.float32)
    values = values[~values.isnan()]
    assert [bf16_word(v) for v in values.tolist()] == values.bfloat16().view(torch.uint16).tolist()


def test_fx_multiplies_a_literal_in_fp32():
    words = torch.arange(0x7f80).short().view(torch.bfloat16)
    product = torch.ops.aten.mul.Tensor(words, 1.702)
    assert torch.equal(product, (words.float() * 1.702).bfloat16())
    # Atlas takes the literal in BF16, so these products are a recorded departure.
    assert not torch.equal(product, words * torch.tensor(1.702, dtype=torch.bfloat16))


class _Pair(torch.nn.Module):
    def forward(self, x, y):
        return x.sigmoid(), y.sigmoid()


def _pair(tmp_path):
    # The two answers are identical, so a byte comparison alone cannot detect a swap.
    inputs = tuple(torch.ones((32, 32), dtype=torch.bfloat16) for _ in range(2))
    source = torch.export.export(_Pair(), inputs)
    model, sites = rewrite(source, quantizer(design))
    path = tmp_path / "pair.pt2"
    torch.export.save(torch.export.export(model, inputs), path)
    return design, inputs, source, torch.export.load(path), sites


@pytest.mark.parametrize("fault", ["labels", "inputs", "outputs", "program", "digest", "duplicate", "refused"])
def test_same_contract_sites_are_identified_by_edges(tmp_path, fault):
    design, _, source, deployed, sites = _pair(tmp_path)
    assert len(export_capture.lineage(source, deployed, sites, {}, design)) == 2
    a, b = (n for n in deployed.graph.nodes if n.op == "call_function")
    if fault == "labels":
        a.meta["custom"], b.meta["custom"] = b.meta["custom"], a.meta["custom"]
    elif fault == "inputs":
        x, y = a.args[0], b.args[0]
        a.update_arg(0, y)
        b.update_arg(0, x)
    elif fault == "outputs":
        next(n for n in deployed.graph.nodes if n.op == "output").args = ((b, a),)
    elif fault == "program":
        a.update_arg(1, "silu")
    elif fault == "digest":
        a.update_arg(2, "0" * 64)
    elif fault == "duplicate":
        sites.append(sites[0])
    else:
        sites[0]["status"] = "refused"
    with pytest.raises(ValueError, match="lineage|changed|authored site"):
        export_capture.lineage(source, deployed, sites, {}, design)


def test_refused_softmax_cannot_hide_behind_an_admitted_activation():
    class Mixed(torch.nn.Module):
        def forward(self, x):
            return torch.softmax(x.sigmoid(), 0)

    source = torch.export.export(Mixed(), (torch.zeros((2, 2)),))
    with pytest.raises(export_capture.CaptureRefusal, match="softmax.*last axis"):
        rewrite(source, quantizer(design))


@pytest.mark.parametrize("fault", ["opaque", "invalid", "provenance", "operands"])
def test_conversion_checks_each_row(tmp_path, monkeypatch, fault):
    design, inputs, source, deployed, sites = _pair(tmp_path)
    origins = export_capture.lineage(source, deployed, sites, {}, design)
    export_capture.convert_checked(deployed, inputs, origins, design, decompositions(design))
    convert = export_capture.convert

    def corrupt(program, args, *, decompositions):
        if fault == "opaque":
            del decompositions["atlas_contract.unary.default"]
            return convert(program, args, decompositions=decompositions)
        result = convert(program, args, decompositions=decompositions)
        first, second = (op for op in result.module.walk() if isinstance(op, RowOp))
        assert first.program.data == "sigmoid" and first.design_sha256.data == design.sha256
        if fault == "invalid":
            del first.attributes["design_sha256"]
        elif fault == "provenance":
            del first.attributes["prov.original_sites"]
        else:
            first.operands = second.operands
        return result

    monkeypatch.setattr(export_capture, "convert", corrupt)
    errors = {"opaque": "opaque call", "invalid": "design_sha256", "provenance": "lost MLIR provenance",
              "operands": "changed MLIR operands"}
    with pytest.raises(VerifyException if fault == "invalid" else ValueError, match=errors[fault]):
        export_capture.convert_checked(deployed, inputs, origins, design, decompositions(design))


def _spelled(design, x):
    """Run a spelled softmax over the padded panels of BF16 rows."""
    digest = register_rows(design)
    return _HostPanels(Spell("softmax", digest, x.shape[-1]), x, True, True)(x)


@pytest.mark.parametrize("width", [2, 24, 32, 50, 96, 1056])
def test_spelled_softmax_reduces_only_its_logical_row(width):
    x = torch.randn((1, 2, 24, width), generator=torch.Generator().manual_seed(7))
    x[:, 0, :, 0] += 4
    x[:, 1, :, -1] += 6
    x[0, 0, 1] = -100  # below the zero padding
    x = x.bfloat16()
    actual = _spelled(design, x)
    expected = _row(torch.ops.aten.softmax.int, (x, -1), {})
    assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))
    x[0, 0, 0, -1] = 100
    changed = _spelled(design, x)
    assert changed[0, 0, 0, 0] != actual[0, 0, 0, 0]
    assert torch.equal(changed[0, 1], actual[0, 1])


@pytest.mark.parametrize("width", [1, 2, 24, 31, 32])
def test_spelled_cumsum_matches_the_golden_on_special_words(width):
    digest = register_rows(design)
    rng = torch.Generator().manual_seed(7)
    words = torch.tensor([0, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x3f80, 0xbf80, 0x7fc0, 0xffc0],
                         dtype=torch.uint16)
    special = [words[torch.randint(n, (3, 40, width), generator=rng)].view(torch.bfloat16) for n in (2, 6, 10, 12)]
    late = torch.randn((3, 40, width), generator=rng).bfloat16()
    late[..., -1] = torch.inf
    for x in (torch.randn((3, 40, width), generator=rng).bfloat16(), late, *special):
        actual = _HostPanels(Spell("cumsum", digest, width), x, True, True)(x)
        expected = _row(torch.ops.aten.cumsum.default, (x, -1), {})
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))
    # An infinity in the last lane reaches no sum before it.
    assert _HostPanels(Spell("cumsum", digest, width), late, True, True)(late)[..., :-1].isfinite().all()
