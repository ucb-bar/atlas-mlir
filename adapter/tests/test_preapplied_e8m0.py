"""Preapplied TorchAO bytes must bind to strict Atlas source normalization."""

import hashlib
import json

import pytest
import torch
from torch import nn

pytest.importorskip("torchao")

from m2m.api import convert
from m2m.capture.atlas_native_e8m0 import native_attention_view, native_view
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization
from m2m.capture.trace import snapshot_exported_program
from atlas_m2m_adapter.preapplied_e8m0 import build_manifest
from atlas_mlir_native.source_normalize import normalize


class _Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(32, 32, bias=False)

    def forward(self, x):
        return self.linear(x)


class _TwoLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(32, 32, bias=False)
        self.second = nn.Linear(32, 32, bias=False)

    def forward(self, x):
        return self.second(nn.functional.silu(self.first(x)))


class _Attention(nn.Module):
    def forward(self, q, k, v):
        scores = q @ k.transpose(-1, -2)
        return torch.softmax(scores, -1) @ v


def test_preapplied_e8m0_native_view_has_exact_weight_and_graph_binding(tmp_path):
    torch.manual_seed(0)
    model = _Linear().eval()
    selection = {"linear": [121, 117]}
    apply_quantization(model, QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear", extra_args={"scale_codes_by_module": selection},
    ))
    receipt = native_view(model, selection)
    x = torch.randn(1, 32).to(torch.bfloat16).float()
    program = torch.export.export(model, (x,))
    graph_sha = snapshot_exported_program(program, stage="original")["sha256"]
    selected = {"source_export_sha256": graph_sha, "quantization_id": "a" * 64,
                "quantization_plan_sha256": "b" * 64}
    weights = {"linear": receipt["linear"]["weight_fp8_sha256"]}

    def build(**changes):
        return build_manifest(program, selected_scale_codes=selection,
                              source_weight_sha256=changes.get("weights", weights),
                              source_export_sha256=changes.get("graph_sha", graph_sha),
                              quantization_id=selected["quantization_id"],
                              quantization_plan_sha256=selected["quantization_plan_sha256"])

    with pytest.raises(ValueError, match="selected graph"):
        build(graph_sha="0" * 64)
    with pytest.raises(ValueError, match="raw weight"):
        build(weights={"linear": "0" * 64})
    manifest = build()
    result = convert(program, (x,), backend="fx_importer", capture_trace=True,
                     normalize=lambda module, _: normalize(module, manifest),
                     weights_path=str(tmp_path / "weights.safetensors"))
    assert result.ok, result.diagnostics
    assert result.mlir_text.count('"atlas.quantize_act"') == 1
    assert result.mlir_text.count('"atlas.qlinear"') == 1
    assert '"func.call"' not in result.mlir_text


def test_preapplied_attention_has_source_bound_native_qk_pv_calls(tmp_path):
    torch.manual_seed(3)
    inputs = (torch.randn(2, 4, 8), torch.randn(2, 7, 8), torch.randn(2, 7, 8))
    program = torch.export.export(_Attention().eval(), inputs)
    source_sha = snapshot_exported_program(program, stage="original")["sha256"]
    nodes = [node for node in program.graph.nodes
             if node.op == "call_function" and node.target == torch.ops.aten.matmul.default]
    policy = [{"node_id": node.meta["_m2m_node_id"], "site": "attention0",
               "kind": kind, "lhs_code": 121, "rhs_code": 121,
               "lhs_shape": list(node.args[0].meta["val"].shape),
               "rhs_shape": list(node.args[1].meta["val"].shape),
               "output_shape": list(node.meta["val"].shape)}
              for node, kind in zip(nodes, ("qk", "pv"), strict=True)]
    target = native_attention_view(program, source_export_sha256=source_sha, policy=policy)
    policy_sha = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = build_manifest(
        program, selected_scale_codes={}, source_weight_sha256={},
        source_export_sha256=target["target_export_sha256"],
        quantization_id="a" * 64, quantization_plan_sha256="b" * 64,
        attention_sites={"attention0": {"q": 121, "k": 121, "p": 121, "v": 121}},
        attention_policy_sha256=policy_sha, attention_source_export_sha256=source_sha,
    )
    result = convert(program, inputs, backend="fx_importer", capture_trace=True,
                     normalize=normalize, normalization_manifest=manifest,
                     weights_path=str(tmp_path / "weights.safetensors"))
    assert result.ok, result.diagnostics
    assert result.capture_trace["status"] == "complete"
    assert result.mlir_text.count('"atlas.quantize_act"') == 4
    assert result.mlir_text.count('"atlas.qk_matmul"') == 1
    assert result.mlir_text.count('"atlas.pv_matmul"') == 1
    assert '"func.call"' not in result.mlir_text
    assert result.capture_trace["status"] == "complete"


def test_native_mlp_preserves_identity_alias_after_silu_decomposition(tmp_path):
    torch.manual_seed(1)
    model = _TwoLinear().eval()
    selection = {"first": [121, 117], "second": [121, 117]}
    apply_quantization(model, QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear", extra_args={"scale_codes_by_module": selection},
    ))
    receipts = native_view(model, selection)
    x = torch.randn(1, 32).to(torch.bfloat16).float()
    program = torch.export.export(model, (x,))
    manifest = build_manifest(
        program, selected_scale_codes=selection,
        source_weight_sha256={site: row["weight_fp8_sha256"] for site, row in receipts.items()},
        source_export_sha256=snapshot_exported_program(program, stage="original")["sha256"],
        quantization_id="a" * 64, quantization_plan_sha256="b" * 64,
    )
    result = convert(program, (x,), backend="fx_importer", capture_trace=True,
                     normalize=lambda module, _: normalize(module, manifest),
                     weights_path=str(tmp_path / "weights.safetensors"))
    assert result.ok, result.diagnostics
    assert result.capture_trace["status"] == "complete"
    assert result.mlir_text.count('"atlas.qlinear"') == 2
    assert '"func.call"' not in result.mlir_text
