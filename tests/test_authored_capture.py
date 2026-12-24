"""Check real saved exports at the typed capture and placement boundaries."""

import json
import operator

import pytest
import torch
from atlas_m2m_adapter.adapter import _authored_operand_source
from atlas_mlir_native.authored_capture import _host_orders
from atlas_mlir_native.reference_eval.source_io import (
    AVX512_BF16_MATVEC, CAPTURED_F32_MATMUL, CAPTURED_F32_MEAN, DEFAULT_X86_F32_MEAN,
    digest, export_capture_rules,
)
from m2m import convert
from m2m.ir import cpu_reduction
from m2m.ir.text import parse_module
from xdsl.dialects.arith import AddfOp, ConstantOp, MulfOp, SubfOp
from xdsl.dialects.builtin import FloatAttr, StringAttr, f32
from xdsl.dialects.tensor import ExtractOp


def test_bind_host_orders_from_captured_lowerings(monkeypatch, tmp_path):
    class Probes(torch.nn.Module):
        def forward(self, x, lhs, weight):
            return x.mean(), x[:7].mean(), torch.mm(lhs, weight.T)

    args = (torch.zeros(16), torch.zeros((1, 1024), dtype=torch.bfloat16),
            torch.ones((4096, 1024), dtype=torch.bfloat16))
    monkeypatch.setattr(cpu_reduction, "_default_x86_source", lambda: False)
    fallback = convert(Probes(), args).module
    assert _host_orders(fallback) == {"mean": CAPTURED_F32_MEAN, "mean_1": CAPTURED_F32_MEAN,
                                     "mm": CAPTURED_F32_MATMUL}
    for name, target, arithmetic in (
        ("linalg.reduce", "aten.mean.default", AddfOp),
        ("linalg.matmul", "aten.mm.default", MulfOp),
    ):
        module = fallback.clone()
        producer = next(op for op in module.walk()
                        if op.name == name and op.attributes.get("prov.aten") == StringAttr(target))
        original = next(op for op in producer.walk() if isinstance(op, arithmetic))
        changed = SubfOp(*original.operands)
        original.parent.insert_op_before(changed, original)
        original.results[0].replace_all_uses_with(changed.result)
        original.parent.erase_op(original)
        with pytest.raises(ValueError, match=f"unrecognized captured order for {target}"):
            _host_orders(module)
    monkeypatch.setattr(cpu_reduction, "_default_x86_source", lambda: True)
    monkeypatch.setattr(cpu_reduction, "_ONEDNN_REVISION", "MKL-DNN")
    monkeypatch.setattr(torch.cpu, "_is_avx512_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: False)
    result = convert(Probes(), args)
    module = parse_module(result.mlir_text)
    orders = _host_orders(module)
    assert orders == {"mean": DEFAULT_X86_F32_MEAN, "mean_1": CAPTURED_F32_MEAN,
                      "mm": AVX512_BF16_MATVEC}

    matvec = next(op for op in module.walk() if op.name == "linalg.generic"
                 and op.attributes.get("prov.aten") == StringAttr("aten.mm.default"))
    lhs_high, rhs_high, lhs_low, rhs_low = (op for op in matvec.walk() if isinstance(op, ExtractOp))
    high, low = lhs_high.indices[-1], lhs_low.indices[-1]
    for lhs, rhs, index in ((lhs_high, rhs_high, low), (lhs_low, rhs_low, high)):
        lhs.operands[2] = index
        rhs.operands[1] = index
    module.verify()
    with pytest.raises(ValueError, match="unrecognized captured order for aten.mm.default"):
        _host_orders(module)

    nodes = [dict(id=row["site"], target=row["overload"], op="call_function")
             for row in result.original_aten_sites]
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest = bundle / "bundle.json"
    manifest.write_text(json.dumps({"environment": {"cpu_capability": "default"}}))
    binding = tmp_path / "source.json"
    record = dict(schema="atlas.authored_capture.v1", bundle_sha256=digest(manifest),
                  source_files={}, host_orders=orders)
    binding.write_text(json.dumps(record))
    trusted = digest(binding)
    assert export_capture_rules(binding, trusted, {}, nodes) == ("default", orders)
    orders["mm"] = "unimplemented"
    binding.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="binding differs from trusted digest"):
        export_capture_rules(binding, trusted, {}, nodes)
    with pytest.raises(ValueError, match="cannot reproduce captured host order"):
        export_capture_rules(binding, digest(binding), {}, nodes)


def test_capture_refuses_negative_zero_matmul_accumulator():
    class Matmul(torch.nn.Module):
        def forward(self, a, b):
            return torch.mm(a, b)

    module = convert(Matmul(), (torch.ones(1, 1), torch.ones(1, 1))).module
    assert _host_orders(module) == {"mm": CAPTURED_F32_MATMUL}
    zero = next(op for op in module.walk() if isinstance(op, ConstantOp)
                and op.attributes.get("prov.aten") == StringAttr("aten.mm.default"))
    assert zero.value == FloatAttr(0.0, f32)
    zero.properties["value"] = FloatAttr(-0.0, f32)
    with pytest.raises(ValueError, match="unrecognized captured order for aten.mm.default"):
        _host_orders(module)


def test_capture_refuses_bf16_mean_with_bf16_accumulation():
    class Mean(torch.nn.Module):
        def forward(self, value):
            return value.mean()

    value = torch.tensor([256, 1, -256], dtype=torch.bfloat16)
    module = convert(Mean(), (value,)).module
    with pytest.raises(ValueError, match="unsupported captured precision for aten.mean.default"):
        _host_orders(module)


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
