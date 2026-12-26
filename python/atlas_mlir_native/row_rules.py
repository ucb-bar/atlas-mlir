"""Authored rules for row operations on the exported graph, before loop lowering."""

from math import isfinite

import torch
from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule


def _call(node, target, arity):
    return (isinstance(node, torch.fx.Node) and node.op == "call_function" and node.target == target
            and len(node.args) == arity and not node.kwargs)


def _row_input(node):
    x = node.args[0].meta.get("val") if node.args and isinstance(node.args[0], torch.fx.Node) else None
    if (isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype in (torch.float32, torch.bfloat16)
            and x.ndim and all(type(d) is int and d > 0 for d in x.shape)):
        return x


def _softmax(node):
    x = _row_input(node)
    if (x is None or node.kwargs or len(node.args) not in (2, 3)
            or node.args[1] not in (-1, x.ndim - 1)):
        return "softmax requires the last axis of static CPU FP32 or BF16 rows"
    if node.target == torch.ops.aten._softmax.default:
        if len(node.args) != 3 or node.args[2] is not False:
            return "softmax cannot change precision implicitly"
    elif len(node.args) == 3 and node.args[2] not in (None, x.dtype):
        return "softmax cannot change the output dtype"


class LastAxis(torch.nn.Module):
    """Run an operation along the last axis, which its check has made sure of."""

    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, x, dim, dtype=None):
        return self.operation(x)


def softmax_rules(operation):
    """Keep an authored last-axis softmax intact across re-export."""
    return [AuthoredRule(target, LastAxis(operation), _softmax, "softmax")
            for target in (torch.ops.aten.softmax.int, torch.ops.aten._softmax.default)]


def _epsilon(value):
    return type(value) is float and isfinite(value) and value >= 0


def _norm(node):
    x = _row_input(node)
    rms = node.target == torch.ops.aten.rms_norm.default
    index = 3 if rms else 4
    if (x is None or node.kwargs or len(node.args) < 2 or node.args[1] != [x.shape[-1]]
            or any(v is not None for v in node.args[2:index])):
        return "expected unweighted normalization of the final dimension"
    if len(node.args) > index and node.args[index] is not None and not _epsilon(node.args[index]):
        return "expected a finite nonnegative epsilon"


class _Norm(torch.nn.Module):
    def __init__(self, operation, rms):
        super().__init__()
        self.operation = operation
        self.rms = rms

    def forward(self, x, shape, *args):
        index = 1 if self.rms else 2
        eps = args[index] if len(args) > index else None
        if eps is None:
            # Both admitted input types accumulate RMS statistics in FP32.
            eps = torch.finfo(torch.float32).eps if self.rms else 1e-5
        return self.operation(x, eps)


def rms_chain(node):
    """Match x * rsqrt(mean(x**2, last, keepdim=True) + eps) with private intermediates."""
    aten = torch.ops.aten
    if not _call(node, aten.mul.Tensor, 2) or "quantization_annotation" in node.meta:
        return
    x = _row_input(node)
    if x is None or x.dtype != torch.float32:
        return
    source, inv = node.args
    if not _call(inv, aten.rsqrt.default, 1):
        return
    add = inv.args[0]
    if not _call(add, aten.add.Tensor, 2) or not _epsilon(add.args[1]):
        return
    mean, eps = add.args
    if (not _call(mean, aten.mean.dim, 3) or mean.args[1] not in ([-1], [x.ndim - 1])
            or mean.args[2] is not True):
        return
    square = mean.args[0]
    if not _call(square, aten.pow.Tensor_Scalar, 2) or square.args != (source, 2):
        return
    chain = (inv, add, mean, square)
    if any(len(op.users) != 1 or "quantization_annotation" in op.meta for op in chain):
        return
    return (source, [x.shape[-1]], None, eps), chain


class RowQuantizer(AuthoredQuantizer):
    """The authored rules of the row operations."""

    def __init__(self, rms_norm, layer_norm, *, extra_rules=()):
        aten = torch.ops.aten
        super().__init__([
            AuthoredRule(aten.rms_norm.default, _Norm(rms_norm, True), _norm, "rms_norm"),
            AuthoredRule(aten.layer_norm.default, _Norm(layer_norm, False), _norm, "layer_norm"),
            *extra_rules,
        ])
