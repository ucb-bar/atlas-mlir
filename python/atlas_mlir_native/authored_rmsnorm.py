from math import prod

from m2m.ir.decompositions import (
    _bin_build, _broadcast_map, _cast_tensor, _elementwise, _keepdim_reshape,
    _reduce, _splat_scalar, _un_build,
)
from m2m.ir.cpu_reduction import default_x86_inner_sum
from xdsl.dialects.arith import AddfOp, DivfOp, MulfOp
from xdsl.dialects.builtin import TensorType, bf16, f32
from xdsl.dialects.math import RsqrtOp


def rms_norm_body(x, weight, suffix, epsilon, *, inner_sum=False):
    typ = x.type
    shape = typ.get_shape()
    axes = tuple(range(len(shape) - len(suffix), len(shape)))
    if not suffix or shape[-len(suffix):] != tuple(suffix) or any(size <= 0 for size in shape):
        raise ValueError("RMSNorm requires a static, nonempty normalized suffix")
    if typ.element_type not in (f32, bf16) or (
            weight is not None and (weight.type.get_shape() != tuple(suffix)
                                    or weight.type.element_type not in (f32, bf16))):
        raise ValueError("RMSNorm requires BF16 or F32 input and matching weight")
    ops, wide = _cast_tensor(x, shape, f32) if typ.element_type == bf16 else ([], x)
    work = TensorType(f32, shape)

    def append(built):
        inner, value = built
        ops.extend(inner)
        return value

    def square_term(args, _):
        multiply = MulfOp(args[0], args[0])
        return [multiply], multiply.result

    square = append(_elementwise([wide], work, square_term))
    if inner_sum:
        reduced_shape = shape[:-1]
        total = append(_elementwise([], TensorType(f32, reduced_shape), default_x86_inner_sum(square, shape)))
    else:
        inner, total, reduced_shape = _reduce(square, shape, axes, 0.0, AddfOp, f32)
        ops.extend(inner)
    reduced = TensorType(f32, reduced_shape)
    count = append(_splat_scalar(float(prod(suffix)), reduced))
    mean = append(_elementwise([total, count], reduced, _bin_build(DivfOp)))
    keep = (*shape[:len(shape) - len(suffix)], *([1] * len(suffix)))
    mean = _keepdim_reshape(ops, mean, reduced_shape, keep, f32)
    kept = TensorType(f32, keep)
    epsilon = append(_splat_scalar(epsilon, kept))
    shifted = append(_elementwise([mean, epsilon], kept, _bin_build(AddfOp)))
    inverse = append(_elementwise([shifted], kept, _un_build(RsqrtOp)))
    identity = _broadcast_map(shape, shape)
    normalized = append(_elementwise([wide, inverse], work, _bin_build(MulfOp),
                                     input_maps=[identity, _broadcast_map(keep, shape)]))
    if weight is not None:
        normalized = append(_elementwise([normalized, weight], work, _bin_build(MulfOp),
                                         input_maps=[identity, _broadcast_map(suffix, shape)], promote=True))
    if typ.element_type == bf16:
        normalized = append(_cast_tensor(normalized, shape, bf16))
    return ops, normalized
