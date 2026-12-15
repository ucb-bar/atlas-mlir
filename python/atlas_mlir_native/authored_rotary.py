"""Prove the functionalized two-half FP32 rotary tensor update."""

from xdsl.dialects.builtin import TensorType, f32

from .families import FP32_ADD, FP32_MUL, FP32_SUB
from .mixed_linalg import _at


def _uses(value, *ops):
    uses = tuple(value.uses)
    return len(uses) == len(ops) and {use.operation for use in uses} == set(ops)


def _geometry(op, offset, shape):
    return (tuple(op.static_offsets.iter_values()) == (0, 0, 0, offset)
            and tuple(op.static_sizes.iter_values()) == shape
            and tuple(op.static_strides.iter_values()) == (1, 1, 1, 1))


def _slice(op, offset, shape, source):
    return (getattr(op, "name", None) == "tensor.extract_slice"
            and len(op.operands) == 1 and op.operands[0] is source
            and op.result.type == TensorType(f32, shape)
            and _geometry(op, offset, shape))


def _half(insert, offset, shape, stage):
    if (getattr(insert, "name", None) != "tensor.insert_slice"
            or _at(insert, "prov.aten") != "aten.slice_scatter.default"
            or len(insert.operands) != 2 or not _geometry(insert, offset, shape)):
        return None
    source, dest = insert.operands
    site = insert.attributes.get("prov.original_sites", ())
    copy = source.owner
    if (len(site) != 1 or source.type != TensorType(f32, shape) or not _uses(source, insert)
            or getattr(copy, "name", None) != "linalg.generic" or copy.library_call is not None
            or _at(copy, "prov.aten") != "aten.copy.default"
            or not stage(copy, ("linalg.yield",), site, shape, ((0, 1, 2, 3),))):
        return None
    block = copy.body.block
    if tuple(block.last_op.operands) != (block.args[0],):
        return None
    # The functionalized destination view supplies shape to ATen copy.
    # The lowered copy has no SSA read of it. Reject any additional use.
    views = [use.operation for use in dest.uses if use.operation is not insert]
    if (len(views) != 1 or not _slice(views[0], offset, shape, dest)
            or _at(views[0], "prov.aten") != "aten.slice.Tensor" or views[0].result.uses):
        return None
    return copy.inputs[0].owner, (views[0], copy.outputs[0].owner, copy)


def match_rotary(op, binary, stage):
    """Return the arithmetic and its covered SSA operations after an exact full-write proof."""
    if op.name != "tensor.insert_slice" or len(op.operands) != 2 or not op.results[0].uses:
        return None
    result = op.results[0]
    if not isinstance(result.type, TensorType):
        return None
    shape = result.type.get_shape()
    if (len(shape) != 4 or shape[-1] != 64 or min(shape) <= 0
            or result.type != TensorType(f32, shape)):
        return None
    half_shape = (*shape[:-1], 32)
    first = op.operands[1].owner
    if getattr(first, "name", None) != "tensor.insert_slice" or len(first.operands) != 2:
        return None
    fresh = first.operands[1].owner
    if (getattr(fresh, "name", None) != "tensor.empty" or fresh.operands
            or _at(fresh, "prov.aten") != "aten.empty.memory_format"
            or fresh.results[0].type != result.type or first.results[0].type != result.type):
        return None
    left = _half(first, 0, half_shape, stage)
    right = _half(op, 32, half_shape, stage)
    if left is None or right is None:
        return None
    subtract, left_ops = left
    plus, right_ops = right
    identity = ((0, 1, 2, 3),) * 2
    for arithmetic, row, copy in ((subtract, FP32_SUB, left_ops[-1]), (plus, FP32_ADD, right_ops[-1])):
        if (getattr(arithmetic, "name", None) != "linalg.generic"
                or binary(arithmetic) != (row, identity) or not _uses(arithmetic.results[0], copy)
                or any(value.type != TensorType(f32, half_shape) for value in arithmetic.inputs)):
            return None
    if len({value for arithmetic in (subtract, plus) for value in arithmetic.inputs}) != 4:
        return None
    # The only uses of the empty tensor and the first update are the two
    # proven inserts and dead destination views. Every row is written once
    # over [0, 32) and [32, 64) before the final SSA result becomes visible.
    covered = (fresh, subtract.outputs[0].owner, subtract, *left_ops, first,
               plus.outputs[0].owner, plus, *right_ops)
    return (subtract, plus), covered


def match_split(arithmetic, binary):
    """Forward the paired half views when every reader has a matching Atlas input map."""
    products = tuple(value.owner for op in arithmetic for value in op.inputs)
    if any(getattr(op, "name", None) != "linalg.generic"
           or (match := binary(op)) is None or match[0] is not FP32_MUL for op in products):
        return None
    views = {value.owner for op in products for value in op.inputs
             if getattr(value.owner, "name", None) == "tensor.extract_slice"
             and _at(value.owner, "prov.aten") == "aten.split_with_sizes.default"}
    if len(views) != 2 or any(len(view.operands) != 1 for view in views):
        return None
    low, high = sorted(views, key=lambda view: tuple(view.static_offsets.iter_values()))
    source = low.operands[0]
    full_shape = source.type.get_shape()
    if len(full_shape) != 4 or full_shape[-1] != 64 or source.type != TensorType(f32, full_shape):
        return None
    half_shape = (*full_shape[:-1], 32)
    if (low.attributes.get("prov.original_sites") != high.attributes.get("prov.original_sites")
            or not _slice(low, 0, half_shape, source) or not _slice(high, 32, half_shape, source)):
        return None
    bindings = {}
    for product in products:
        positions = [value.owner for value in product.inputs if value.owner in views]
        if (len(positions) != 1 or product.results[0].type.get_shape() != half_shape
                or binary(product)[1][list(product.inputs).index(positions[0].result)] != (0, 1, 2, 3)):
            return None
        bindings[product] = tuple(0 if value.owner is low else 32 if value.owner is high else None
                                  for value in product.inputs)
    if not all(_uses(view.result, *(op for op in products if view.result in op.inputs)) for view in views):
        return None
    return (low, high), bindings
