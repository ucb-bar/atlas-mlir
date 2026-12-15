from copy import deepcopy

import pytest
import torch
from m2m.ir.decompositions import build_layer_norm_body
from xdsl.dialects.builtin import ArrayAttr, StringAttr, TensorType, bf16
from xdsl.ir import Block

from atlas_mlir_native.authored_capture import _norm_literals
from atlas_mlir_native.authored_rmsnorm import rms_norm_body
from atlas_mlir_native.families import source_family
from atlas_mlir_native.mixed_authored import staged_match
from atlas_mlir_native.model_import import decompositions
from atlas_mlir_native.softmax_source import softmax_templates


@pytest.mark.parametrize("family", ["softmax", "layer_norm", "rms_norm"])
def test_staged_admission_checks_precision_literals_and_operand_order(family):
    width = 100
    block = Block(arg_types=[TensorType(bf16, (2, width)), TensorType(bf16, (width,))])
    x, weight = block.args
    site = "norm"
    if family == "softmax":
        target = "aten._softmax.default"
        body, value = softmax_templates(x, 1)[0]
        value.owner.attributes["prov.atlas_precision"] = StringAttr("chip_bf16")
        value.owner.attributes["prov.atlas_axis"] = StringAttr("1")
        literals = {}
    else:
        target = f"aten.{family}.default"
        if family == "layer_norm":
            body, value = build_layer_norm_body(x, weight, None, eps=1e-5, k=1)
        else:
            body, value = rms_norm_body(x, weight, (width,), 1e-5)
        literals = {site: dict(target=target, shape=[width], epsilon=1e-5, affine=["weight"], primary_only=True)}
    for op in body:
        op.attributes["prov.aten"] = StringAttr(target)
        op.attributes["prov.original_sites"] = ArrayAttr([StringAttr(site)])
    block.add_ops(body)
    terminal = value.owner
    source_sites = {site: family}
    selected = staged_match(terminal, "chip_bf16", literals, source_sites)
    assert selected and selected[0].name == family
    assert staged_match(terminal, None, literals, source_sites) is None
    if family == "softmax":
        terminal.attributes["prov.atlas_axis"] = StringAttr("0")
        assert staged_match(terminal, "chip_bf16", literals, source_sites) is None
        terminal.attributes["prov.atlas_axis"] = StringAttr("1")
    else:
        for change in ({"epsilon": 0.125}, {"primary_only": False}):
            wrong = deepcopy(literals)
            wrong[site].update(change)
            assert staged_match(terminal, "chip_bf16", wrong, source_sites) is None
    binary = next(child for member in selected[1] for child in member.walk()
                  if child.name in ("arith.subf", "arith.divf") and child.operands[0] != child.operands[1])
    original = tuple(binary.operands)
    binary.operands = (original[1], original[0])
    assert staged_match(terminal, "chip_bf16", literals, source_sites) is None


def test_safe_softmax_has_no_device_admission():
    assert source_family("aten._safe_softmax.default") is None
    assert "aten._safe_softmax.default" not in decompositions("chip_bf16")


def test_only_fp32_rmsnorm_admits_an_omitted_epsilon():
    class Omitted(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten.rms_norm.default(x, [100])

    for dtype in (torch.bfloat16, torch.float32):
        saved = torch.export.export(Omitted(), (torch.ones(2, 100, dtype=dtype),))
        literals = _norm_literals(saved)
        if dtype == torch.bfloat16:
            assert not literals
        else:
            (site,) = literals.values()
            assert site["epsilon"] == 2.0 ** -23
