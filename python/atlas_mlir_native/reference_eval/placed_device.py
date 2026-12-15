"""Aten arithmetic selected for the device by an authenticated placement plan.

These adapters implement selected pointwise, exponential, and reduction
instruction sequences by source operation kind. Plain VPU F32 operands narrow
with RNE and results carry widened BF16 words. Exact-float routes instead
preserve the source operation's single RNE rounding boundary. Reduction tiles use the model's adjacent FP32
tree, BF16 RNE readout and left-to-right, seeded RTL add continuation. The RTL
arithmetic is the pinned penguin-perfmodel rtl-math (penguin_numerics), on raw BF16 bits.
"""
from __future__ import annotations

from functools import lru_cache
import operator
from math import prod
from pathlib import Path
import subprocess

import numpy as np

from ..families import (
    BINARY_KINDS, FAMILIES, REDUCE_KINDS, UNARY_KINDS, bind_norm, bind_vpu_literal, reduction_params, source_family,
    standalone_operand_maps,
)
from . import device
from .evaluator import Tensor, _dtype

REDUCTION_POLICY = "bf16-adjacent-fp32-tree-rne-seeded-tile-sum-ltr-chop-v1"
NONNEGATIVE_REDUCTION_POLICY = "bf16-nonnegative-normal-adjacent-fp32-tree-rne-seeded-tile-sum-ltr-chop-v1"
_BINARY = {"aten.add.Scalar": "add", "aten.sub.Scalar": "sub", "aten.mul.Scalar": "mul",
           "aten.div.Tensor": "div", "aten.div.Scalar": "div"}
_UNARY = {"aten.square.default": "square", "aten.abs.default": "abs"}
_EXACT_FLOAT = {f"aten.{op}.{overload}": op for op in ("add", "sub") for overload in ("Tensor", "Scalar")}
_SOFTMAX = {"aten.softmax.int", "aten._softmax.default"}
# Row-softmax policies, score domains, and the mask encoding implemented here, named as
# the compiler declares them per selected region (atlas-mlir row_softmax.py and softmax_c_source.py).
_SOFTMAX_POLICIES = {"source_softmax": "bf16-tiled-row-softmax-ltr-fp32-rne-chop-rcp-lut-v1",
                     "source_masked_softmax": "bf16-tiled-masked-row-softmax-zero-neginf-v1"}
ABSOLUTE32_DOMAIN = "bf16-signed-zero-or-normal-exp8-to132-abs-at-most32-v1"
ROWSPAN80_DOMAIN = "bf16-row-relative-span80-pad32-v1"
_ROW_SPANS = {ROWSPAN80_DOMAIN: 80, "bf16-row-relative-span96-pad32-v1": 96}
_SENTINEL = {"f32": 0xff7f0000, "bf16": 0xff7f}
_REDUCTIONS = {"aten.sum.dim_IntList", "aten.sum.default", "aten.mean.dim", "aten.mean.default"}


def handles(target):
    """Static adapter coverage; placement, rules and domains are checked later."""
    row = source_family(target)
    return (row is not None and not row.transport or target in _SOFTMAX or target in _BINARY or target in _UNARY
            or target in _REDUCTIONS or target == "aten.pow.Tensor_Scalar")


@lru_cache(maxsize=8)
def _pinned_table(root, name):
    return subprocess.check_output(["git", "-C", root, "show",
                                   f"{device.MODEL_REVISION}:rtl-math/src/tables/{name}.bin"])


class _PenguinRtl:
    """penguin_numerics on raw BF16 words: row sums and row extrema keep
    their reduced axis, and an extremum is the ordered-bit binary min/max folded left to right (the order is
    total, so the fold order cannot change the result)."""

    def __init__(self, numerics):
        self._numerics = numerics

    def binary(self, name, a, b):
        return self._numerics.binary(name, a, b)

    def unary(self, name, x):
        return self._numerics.unary(name, x)

    def row_sum(self, x):
        x = np.asarray(x, np.uint16)
        return self._numerics.row_sum(x.reshape(-1, x.shape[-1])).reshape((*x.shape[:-1], 1))

    def column_sum(self, x):
        width = x.shape[-1]
        return self._numerics.column_sum(x.reshape(-1, width).T).reshape((*x.shape[:-1], 1))

    def extremum(self, name, x, dim):
        x = np.moveaxis(np.asarray(x, np.uint16), dim, -1)
        result = x[..., :1]
        for index in range(1, x.shape[-1]):
            result = self._numerics.binary(name, result, x[..., index:index + 1])
        return np.moveaxis(result, -1, dim)


def _rtl(rules, unaries=()):
    device._rules(rules, contraction=False)
    _, numerics = device.penguin()
    root = device._authenticate(device._root(rules))[0]
    for name in unaries:
        if name not in _ADMITTED_TABLES:
            raise ValueError("unsupported placed-device unary table")
        table = "log" if name == "log2" else name
        path = device._safe_path(Path(root) / f"rtl-math/src/tables/{table}.bin")
        if path.read_bytes() != _pinned_table(root, table):
            raise ValueError("device unary table differs from pinned model: " + name)
    return _PenguinRtl(numerics)


def _narrow(raw):
    raw = np.asarray(raw, dtype=np.uint32)
    if np.any((raw & 0x7fffffff) > 0x7f800000):
        raise ValueError("unqualified source NaN payload in placed-device f32 cast")
    return ((raw + np.uint32(0x7fff) + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


def _operand(value):
    if isinstance(value, Tensor):
        if value.dtype not in {"bf16", "f32"}:
            raise ValueError("placed-device arithmetic requires BF16 or F32 source operands")
        return value.raw if value.dtype == "bf16" else _narrow(value.raw)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("placed-device operand must be a floating tensor or source scalar")
    with np.errstate(over="ignore", invalid="ignore"):
        return _narrow(np.asarray(value, np.float32).view(np.uint32))


def _dtype_of(values):
    types = {value.dtype for value in values if isinstance(value, Tensor)}
    if not types or not types <= {"bf16", "f32"}:
        raise ValueError("placed-device arithmetic requires BF16 or F32 source tensors")
    return "f32" if "f32" in types else "bf16"


EXP_UNFLOORED_LIMIT = 0x4200


def _domain(bits, *, positive=False, exponential=False):
    """Which BF16 operand words the placed-device guard admits."""
    magnitude = bits & 0x7fff
    valid = ((magnitude == 0) | ((magnitude >= (0x80 if exponential else 0x2000)) &
                               (magnitude <= (EXP_UNFLOORED_LIMIT if exponential else 0x5f00))))
    if positive:
        valid &= (bits < 0x8000) & (magnitude != 0)
    return valid


def _bounded(bits, *, positive=False, exponential=False):
    if not np.all(_domain(bits, positive=positive, exponential=exponential)):
        raise ValueError("placed-device operand leaves the selected BF16 code domain")
    return bits


def _normal_words(bits):
    magnitude = bits & 0x7fff
    return (magnitude == 0) | ((magnitude >= 0x80) & (magnitude < 0x7f80))


def _normal_result(bits):
    if not _normal_words(bits).all():
        raise ValueError("placed-device result leaves the finite normal/signed-zero domain")
    return bits


def _words(bits):
    """Owned contiguous raw BF16 words."""
    return np.array(bits, np.uint16, copy=True, order="C")


def _bits(value):
    return np.array(value, np.uint16, copy=True)


def _pack(bits, dtype):
    bits = np.asarray(bits, np.uint16)
    return Tensor(bits if dtype == "bf16" else bits.astype(np.uint32) << np.uint32(16), dtype)


def _pointwise(rtl, operation, operands):
    operands = [_bounded(value, positive=(operation == "div" and index == 1))
                for index, value in enumerate(operands)]
    operands = np.broadcast_arrays(*operands)
    values = [_words(value) for value in operands]
    if operation in {"add", "sub", "mul"}:
        result = rtl.binary(operation, *values)
    elif operation == "div":
        result = rtl.binary("mul", values[0], rtl.unary("rcp", values[1]))
    elif operation == "rsqrt":
        _bounded(operands[0], positive=True)
        result = rtl.unary("rcp", rtl.unary("sqrt", values[0]))
    elif operation in {"sqrt", "reciprocal"}:
        _bounded(operands[0], positive=True)
        result = rtl.unary("sqrt" if operation == "sqrt" else "rcp", values[0])
    else:
        raise ValueError("unsupported placed-device pointwise sequence")
    return _normal_result(_bits(result))


_TABLES = {"recip": "rcp"}


def _guard(kind, bits):
    if kind == "exp":
        return _bounded(bits, exponential=True)
    if kind == "recip":
        return _bounded(bits, positive=True)
    return _bounded(bits)


def _row_tables(sequence):
    return tuple(dict.fromkeys(_TABLES.get(kind, kind) for _, kind, _ in sequence if kind in UNARY_KINDS))


_ADMITTED_TABLES = frozenset({"rcp", "sqrt", "exp", *(name for row in FAMILIES for name in _row_tables(row.sequence))})


def _logical_reduction(rtl, kind, words, pad, plan):
    width = words.shape[-1]
    if plan == "tile" and not kind.endswith("_sum"):
        return rtl.extremum(kind[4:], words, -1)
    lanes = 64 if kind == "col_sum" else 32

    def stage(values):
        count = values.shape[-1]
        chunks = (count + lanes - 1) // lanes
        padded = np.full((*values.shape[:-1], chunks * lanes), pad, np.uint16)
        padded[..., :count] = values
        operands = padded.reshape((*values.shape[:-1], chunks, lanes))
        if kind == "row_sum":
            return rtl.row_sum(operands)[..., 0]
        if kind == "col_sum":
            return rtl.column_sum(operands)[..., 0]
        return rtl.extremum(kind[4:], operands, -1)[..., 0]

    if plan == "tile":
        if width > lanes:
            raise ValueError(f"{kind} group does not fit one reduction")
        return stage(words)
    while words.shape[-1] > 1:
        words = stage(words)
    return words


def evaluate_sequence(rtl, row, inputs, *, guarded=True):
    """Evaluate a family on BF16 words, reducing along the last axis of logical groups.

    Operands broadcast as NumPy does. When guarded, check the operand domain and require
    a finite normal or signed-zero result.
    """
    sequence = row.sequence
    if len(inputs) != len(row.inputs) or any(value is None for value in inputs):
        raise ValueError(f"VPU row {row.name} requires operands {row.inputs}")
    values = dict(zip(row.inputs, inputs, strict=True))
    if row.params:
        values.update(reduction_params(row, values["x"].shape[-1]))
    for result, kind, operands in sequence:
        if kind == "pack":
            data, scale = operands
            data = data if isinstance(data, int) else values[data]
            scale = scale if isinstance(scale, int) else values[scale]
            return device.pack_bf16(data, np.clip(scale, -127, 127) + 127), np.asarray(scale, np.int32)
        if kind in REDUCE_KINDS:
            source, pad = operands
            data = np.asarray(source if isinstance(source, int) else values[source], np.uint16)
            if not data.ndim:
                data = np.broadcast_to(data, (*values["x"].shape[:-1], 1))
            if not data.shape[-1]:
                raise ValueError("VPU reduction requires a nonempty logical group")
            values[result] = _logical_reduction(rtl, kind, data, pad, row.plan)
            continue
        if kind == "quantize_exponent":
            minimum, maximum = (values[operand] if isinstance(operand, str) else operand for operand in operands)
            magnitude = np.maximum(minimum & 0x7FFF, maximum & 0x7FFF)
            scale = device._scale_exp(device.bf16_values(magnitude), (), "ref")
            if np.any(magnitude >= 0x7F80):
                finite_scale = device._scale_exp(device.bf16_values(values["x"]), (-1,), "ref")
                scale = np.where(magnitude >= 0x7F80, finite_scale, scale)
            values[result] = scale
            continue
        words = [np.asarray(operand, np.uint16) if isinstance(operand, int) else values[operand]
                 for operand in operands]
        if guarded:
            words = [_guard(kind, value) for value in words]
        words = [_words(value) for value in np.broadcast_arrays(*words)]
        if kind in BINARY_KINDS:
            values[result] = _bits(rtl.binary(kind, *words))
        else:
            values[result] = _bits(rtl.unary(_TABLES.get(kind, kind), words[0]))
    output = values[sequence[-1][0]]
    return _normal_result(output) if guarded and sequence[-1][1] != "quantize_exponent" else output


def _reduction_operand(bits, policy):
    if policy == REDUCTION_POLICY:
        bits = _bounded(bits).copy()
        bits[bits == 0x8000] = 0
        return bits
    if policy != NONNEGATIVE_REDUCTION_POLICY:
        raise ValueError("unknown selected device reduction policy")
    if np.any((bits != 0) & ((bits < 0x0080) | (bits > 0x7f7f))):
        raise ValueError("selected nonnegative reduction requires positive normal BF16 or positive zero")
    return bits


def _sum(rtl, bits, policy):
    bits = _reduction_operand(bits, policy)
    # The incoming instruction accumulator is an explicit positive-zero seed.
    total = _words(np.zeros((*bits.shape[:-1], 1), np.uint16))
    for start in range(0, bits.shape[-1], 32):
        width = min(32, bits.shape[-1] - start)
        tile = np.zeros((*bits.shape[:-1], 32), np.uint16)
        tile[..., :width] = bits[..., start:start + width]
        partial = rtl.row_sum(_words(tile))
        if policy == NONNEGATIVE_REDUCTION_POLICY:
            _reduction_operand(_bits(partial), policy)
        total = rtl.binary("add", total, partial)
        if policy == NONNEGATIVE_REDUCTION_POLICY:
            _reduction_operand(_bits(total), policy)
    return _bits(total)[..., 0]


def _signature(args, kwargs, minimum, maximum=None, allowed=()):
    if not minimum <= len(args) <= (minimum if maximum is None else maximum) or set(kwargs) - set(allowed):
        raise ValueError("unsupported placed-device source argument signature")


def _reduce(target, args, kwargs, rules):
    default = target.endswith(".default")
    _signature(args, kwargs, 1, 1 if default else 3, ("dtype",) if default else ("dim", "keepdim", "dtype"))
    value = args[0]
    dtype = _dtype_of([value])
    if kwargs.get("dtype") is not None:
        dtype = _dtype(kwargs["dtype"])
        if dtype not in {"bf16", "f32"}:
            raise ValueError("placed-device reduction dtype must be floating")
    rank = value.raw.ndim
    axes = None if default else (args[1] if len(args) > 1 else kwargs.get("dim"))
    keepdim = False if default else (args[2] if len(args) > 2 else kwargs.get("keepdim", False))
    if not isinstance(keepdim, bool):
        raise ValueError("placed-device reduction keepdim must be boolean")
    if axes is None or isinstance(axes, (tuple, list)) and not axes:
        axes = tuple(range(rank))
    elif isinstance(axes, int):
        axes = (axes,)
    try:
        axes = tuple(operator.index(axis) for axis in axes)
    except TypeError as exc:
        raise ValueError("placed-device reduction axes must be integral") from exc
    if any(axis < -rank or axis >= rank for axis in axes):
        raise ValueError("placed-device reduction axis is out of bounds")
    axes = tuple(axis % rank for axis in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("placed-device reduction axes must be unique")
    if axes != tuple(range(rank - len(axes), rank)):
        raise ValueError("selected device reduction requires final contiguous axes")
    shape = value.raw.shape[:rank - len(axes)]
    count = 1
    for extent in value.raw.shape[rank - len(axes):]:
        count *= extent
    bits = _operand(value).reshape((*shape, count))
    rtl = _rtl(rules)
    policy = rules.get("reduction_policy", rules.get("reduction", REDUCTION_POLICY))
    result = _sum(rtl, bits, policy)
    if keepdim:
        result = result.reshape((*shape, *((1,) * len(axes))))
    if "mean" in target:
        if count == 0:
            raise ValueError("empty selected device mean is unqualified")
        from .host import _pack as pack_host

        total = _pack(result, "f32").raw.view(np.float32)
        return pack_host(np.divide(total, np.float32(count)), dtype)
    return _pack(result, dtype)


def _exact_float(target, args, kwargs, rules):
    """Evaluate the route contract, independently of its checked instruction sequence.

    exact_float_device.OPS declares IEEE BF16 add/sub RNE, exact sign flips,
    and RNE casts. Provenance-shared F32 source additions retain F32 semantics.
    No emitted arithmetic is read. The integer BF16 primitive
    implements a single exact sum and boundary rounding, including cancellation.
    """
    from .host import _bf16_add
    _rtl(rules)  # retain pinned target admission even for an exact route
    operation = _EXACT_FLOAT.get(target)
    if operation is not None:
        _signature(args, kwargs, 2, allowed=("alpha",))
        if kwargs.get("alpha", 1) != 1:
            raise ValueError("exact-float scalar modifier is unqualified")
        dtype = _dtype_of(args)
        if dtype == "bf16" and all(isinstance(value, Tensor) for value in args):
            return _bf16_add(args[0].raw, args[1].raw, subtract=operation == "sub")
        # Source F32 operations can share provenance with the route's exact
        # casts. Preserve the source dtype and its single RNE boundary.
        from .host import _operand as source_operand, _pack as source_pack
        operands = [source_operand(value, dtype) for value in args]
        if any(np.any(~np.isfinite(value)) for value in operands):
            raise ValueError("exact-float nonfinite F32 arithmetic is unqualified")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            result = (np.add if operation == "add" else np.subtract)(*operands, dtype=np.float32)
        return source_pack(result, dtype)
    if target == "aten.neg.default":
        _signature(args, kwargs, 1)
        value = args[0]
        dtype = _dtype_of([value])
        mask = 0x8000 if dtype == "bf16" else 0x80000000
        return Tensor(value.raw ^ np.array(mask, value.raw.dtype), dtype)
    raise ValueError("unsupported source_exact_float_device route operation: " + target)


def _declared_domain(rules, route):
    """The selected region's declared score domain, after checking its policy and mask encoding."""
    if "softmax_policy" in rules:
        raise ValueError("target rules may not declare softmax_policy; the selected application declares it")
    declared = rules.get("softmax") or {}
    if declared.get("policy") != _SOFTMAX_POLICIES[route]:
        raise ValueError(f"{route} requires its declared row-softmax policy, not {declared.get('policy')}")
    domain = declared.get("score_domain")
    if not isinstance(domain, str) or (domain != ABSOLUTE32_DOMAIN and domain not in _ROW_SPANS):
        raise ValueError(f"unsupported declared softmax score domain {domain}")
    if route == "source_masked_softmax" and declared.get("exclusion_bits") != _SENTINEL["f32"]:
        raise ValueError(f"masked softmax requires the declared finite exclusion bits 0xff7f0000, not {declared.get('exclusion_bits')}")
    span = _ROW_SPANS.get(domain)
    if span is None or (domain == ROWSPAN80_DOMAIN and "input_preflight" not in declared):
        return domain, span
    if declared.get("input_preflight") != {
        "all_scores": "signed-zero-or-normal-exp-at-least8-abs-at-most128",
        "maximum_columns": 1024,
        "kept_row_maximum": [-32, 48],
        "exact_kept_row_span_at_most": span,
        "before_device_io": True,
    } or declared["input_preflight"]["before_device_io"] is not True:
        raise ValueError(f"{domain} requires its declared row-relative input preflight")
    return domain, span


def _softmax(target, args, kwargs, rules, *, masked):
    """Selected tiled row softmax with explicit arithmetic boundaries.

    Both routes follow their policy's declared tile decomposition: left-to-right
    tile maxima and sums, one reciprocal, and a final multiply. The masked route
    multiplies every exponential tile by its keep tile; the plain route keeps
    every key and multiplies only a partial last tile by its column mask. A
    masked input already includes its additive mask. Only retained scores are
    observable here, so no claim about erased pre-mask scores is made.
    """
    _signature(args, kwargs, 2, 3, ("dtype",) if target == "aten.softmax.int" else ("half_to_float",))
    value, axis = args[:2]
    dtype = _dtype_of([value])
    if axis not in (-1, value.raw.ndim - 1) or value.raw.ndim < 2:
        raise ValueError("selected softmax requires the final axis and rank at least two")
    if kwargs.get("dtype") is not None or len(args) == 3 and args[2] not in (None, False) or kwargs.get("half_to_float", False):
        raise ValueError("selected softmax dtype modifier is unqualified")
    bits = _operand(value)
    count = bits.shape[-1]
    if not 0 < count <= 65536:
        raise ValueError("selected softmax requires 1..65536 keys")
    domain, span = _declared_domain(rules, "source_masked_softmax" if masked else "source_softmax")
    keep = value.raw != _SENTINEL[dtype] if masked else np.ones(bits.shape, bool)
    if not np.all(np.any(keep, axis=-1)):
        raise ValueError("selected softmax requires a retained key in every row")
    magnitude, exponent = bits & 0x7fff, (bits >> 7) & 255
    if span is None:
        invalid = keep & ((magnitude > 0x4200) | ((magnitude != 0) & ((exponent < 8) | (exponent > 132))))
        if np.any(invalid):
            index = tuple(map(int, np.argwhere(invalid)[0]))
            raise ValueError(f"selected softmax retained score leaves the declared {domain} domain: index={index}, bits=0x{int(bits[index]):04x}")
    else:
        if count > 1024 or np.any(keep & (((magnitude != 0) & (exponent < 8)) | (magnitude > 0x4300))):
            raise ValueError(f"{domain} requires 1..1024 keys and signed-zero or normal scores of magnitude at most 128")
        numbers = (bits.astype(np.uint32) << 16).view(np.float32)
        maximum = np.max(np.where(keep, numbers, -np.inf), axis=-1)
        high = np.take_along_axis(bits, np.argmax(np.where(keep, numbers, -np.inf), axis=-1)[..., None], axis=-1)
        low = np.take_along_axis(bits, np.argmin(np.where(keep, numbers, np.inf), axis=-1)[..., None], axis=-1)
        def units(code):
            code = int(code)
            exp, frac = (code >> 7) & 255, code & 127
            number = frac if exp == 0 else (128 + frac) << (exp - 1)
            return -number if code & 0x8000 else number
        if np.any((maximum < -32) | (maximum > 48)) or any(
                units(a) - units(b) > (span << 133) for a, b in zip(high.flat, low.flat, strict=True)):
            raise ValueError(f"{domain} softmax row maximum/span leaves declared domain")
    rtl = _rtl(rules, ("exp", "rcp"))
    tiles, masks, maxima, widths = [], [], [], []
    for start in range(0, count, 32):
        width = min(32, count - start)
        tile = np.full((*bits.shape[:-1], 32), 0xc200, np.uint16)
        valid = np.zeros(tile.shape, bool)
        valid[..., :width] = keep[..., start:start + width]
        tile[..., :width] = np.where(valid[..., :width], bits[..., start:start + width], 0xc200)
        tensor = _words(tile)
        tiles.append(tensor)
        widths.append(width)
        masks.append(_words(np.where(valid, 0x3f80, 0).astype(np.uint16)))
        maxima.append(rtl.extremum("max", tensor, -1))
    maximum = maxima[0]
    for partial in maxima[1:]:
        maximum = rtl.binary("max", maximum, partial)
    exponentials, sums = [], []
    for tile, mask, width in zip(tiles, masks, widths, strict=True):
        shifted = rtl.binary("sub", tile, maximum)
        if span is not None:
            offsets = (_bits(shifted).astype(np.uint32) << 16).view(np.float32)
            if np.any(~np.isfinite(offsets)) or np.any((offsets < -span) | (offsets > 0)):
                raise ValueError(f"{domain} softmax instruction subtraction leaves [-{span},0]")
        exponential = rtl.unary("exp", shifted)
        if masked or width < 32:
            exponential = rtl.binary("mul", exponential, mask)
        exponentials.append(exponential)
        sums.append(rtl.row_sum(exponential))
    denominator = sums[0]
    for partial in sums[1:]:
        denominator = rtl.binary("add", denominator, partial)
    reciprocal = rtl.unary("rcp", denominator)
    result = np.concatenate([_bits(rtl.binary("mul", value, reciprocal)) for value in exponentials], axis=-1)[..., :count]
    return _pack(result, dtype)


def _masked_scores(args, kwargs, rules):
    """Source score plus additive mask, computed inside a selected masked row softmax.

    Roles come from the source structure the route recognizes, never from
    operand values: the add's first operand is the scores, with the sum's
    shape, and its second is the mask, which may broadcast (Merlin's
    recognize_masked_row_softmax). The add keeps its source semantics. The
    mask's every code must be positive zero or the BF16 minimum, and the sum
    must equal that finite sentinel exactly where the mask excludes, so the
    softmax reads exclusion from the sum. Any other form refuses.
    """
    from .host import call as source_call
    _declared_domain(rules, "source_masked_softmax")
    _signature(args, kwargs, 2, allowed=("alpha",))
    if kwargs.get("alpha", 1) != 1 or not all(isinstance(value, Tensor) for value in args):
        raise ValueError("masked softmax add requires two source tensors without a scalar modifier")
    dtype = _dtype_of(args)
    scores, mask = args
    if mask.dtype not in _SENTINEL or not np.all((mask.raw == 0) | (mask.raw == _SENTINEL[mask.dtype])):
        raise ValueError("masked softmax mask operand codes must be zero or the BF16 minimum")
    result = source_call("aten.add.Tensor", args, kwargs)
    if scores.raw.shape != result.raw.shape:
        raise ValueError("masked softmax scores operand must have the sum's shape")
    masked = np.broadcast_to(mask.raw == _SENTINEL[mask.dtype], result.raw.shape)
    if np.any((result.raw == _SENTINEL[dtype]) != masked):
        raise ValueError("masked softmax sum differs from the finite sentinel exactly where the mask excludes")
    return result


def _quantizer(row, args, kwargs, rules):
    x, mode, reduction, rule, static, code_dtype, tag, rows = device._arguments(
        args, kwargs, ("x", "mode", "reduce", "rule", "static_exp", "code_dtype", "tag", "rows"), ("", 32))
    if not isinstance(x, Tensor) or x.dtype not in {"bf16", "f32"}:
        raise ValueError("selected activation quantizer requires BF16 or FP32 source bytes")
    words = x.raw
    if (not words.size or (rule, code_dtype) != ("ref", "uint8") or not isinstance(tag, str)
            or type(rows) is not int or rows < 1):
        raise ValueError("selected activation quantizer differs from its source contract")
    device._rules(rules, contraction=False)
    if mode == "static" and reduction == "tensor" and type(static) is int and -127 <= static <= 127:
        if x.dtype == "f32":
            words = device.bf16_bits(words.view(np.float32))
        codes = device.pack_bf16(words, static + 127)
        exponents = np.asarray(static, np.int32)
    elif x.dtype == "bf16" and mode == "dynamic" and static is None and reduction == "head":
        outer, width = row.group_shape(words.shape)
        shape = outer + (1,) * (words.ndim - len(outer))
        codes, exponents = evaluate_sequence(_rtl(rules), row, (words.reshape(-1, width),), guarded=False)
        codes, exponents = codes.reshape(words.shape), exponents.reshape(shape)
    else:
        raise ValueError("unsupported selected activation quantizer")
    return Tensor(codes, "u8"), Tensor(exponents, "i32")


def call(target, args, kwargs, rules):
    """Run a selected instruction sequence; never infer a node's placement."""
    if not handles(target):
        raise ValueError("no placed-device source adapter for " + str(target))
    routes = rules.get("selected_routes", [])
    selected_family = rules.get("source_family")
    row = source_family(target, selected_family)
    if row is not None and row.cast and selected_family is not None:
        from .evaluator import _convert
        device._rules(rules, contraction=False)
        return _convert(args[0], row.cast[1], cast_policy=row.cast[2])
    if row is not None and row.fp32_binary == "mul_one":
        _rtl(rules)
        with np.errstate(invalid="ignore"):
            result = np.multiply(args[0].raw.view(np.float32), np.float32(args[1]), dtype=np.float32)
        return Tensor(result.view(np.uint32), "f32")
    if row is not None and row.fp32_binary == "integral_exp2":
        _rtl(rules)
        exponents = args[0].raw.view(np.float32)
        if not np.all((exponents >= -126) & (exponents <= 127) & (exponents == np.trunc(exponents))):
            raise ValueError("integral exp2 requires exponents of normal FP32 powers of two")
        result = np.ldexp(np.ones_like(exponents), exponents.astype(np.int32))
        return Tensor(result.view(np.uint32), "f32")
    if row is not None and row.fp32_binary:
        _rtl(rules)
        def fp32(value):
            if not isinstance(value, Tensor):
                return np.float32(value)
            if value.dtype == "i64":
                return value.raw.astype(np.float32)
            bits = value.raw if value.dtype == "f32" else value.raw.astype(np.uint32) << 16
            return bits.view(np.float32)

        with np.errstate(invalid="ignore", over="ignore", under="ignore"):
            operation = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[row.fp32_binary]
            result = operation(*(fp32(value) for value in args), dtype=np.float32)
        if np.any(np.isnan(result)):
            raise ValueError("FP32 binary row refuses NaNs and undefined arithmetic")
        value = Tensor(result.view(np.uint32), "f32")
        if rules.get("fp32_result_dtype") == "bf16":
            from .evaluator import _convert
            from ..families import PYTORCH_RNE
            return _convert(value, "bf16", cast_policy=PYTORCH_RNE)
        return value
    if row is not None and row.name == "qk_scale":
        _rtl(rules)
        source, scale = args
        magnitude = source.raw & 0x7fffffff
        if np.any((source.raw & 0xffff) | (magnitude >= 0x7f800000)
                  | ((magnitude != 0) & (magnitude < 0x02000000))):
            raise ValueError("QK scale readout requires widened finite BF16 with a normal or zero FP32 product")
        return Tensor(np.multiply(source.raw.view(np.float32), np.float32(scale)), "f32")
    if row is not None and row.name == "softmax" and selected_family is not None:
        modifier = "half_to_float" if target == "aten._softmax.default" else "dtype"
        _signature(args, kwargs, 2, 3, (modifier,))
        value, axis = args[:2]
        option = args[2] if len(args) > 2 else kwargs.get(modifier)
        dtype = "f32" if (modifier == "half_to_float" and option is True) else value.dtype
        if modifier == "dtype" and option is not None:
            dtype = _dtype(option)
        bits = np.moveaxis(_operand(value), axis, -1)
        result = evaluate_sequence(_rtl(rules, _row_tables(row.sequence)), row, [bits], guarded=False)
        return _pack(np.moveaxis(result, -1, axis), dtype)
    if row is not None and row.plan == "staged_row" and selected_family is not None:
        rms = row.name == "rms_norm"
        names = ("weight", "eps") if rms else ("weight", "bias", "eps", "cudnn_enable")
        _signature(args, kwargs, 2, 2 + len(names), names)
        options = dict(zip(names, args[2:]))
        if options.keys() & kwargs.keys():
            raise ValueError("duplicate normalization source option")
        options.update(kwargs)
        source, suffix = args[:2]
        suffix = tuple(suffix)
        if not suffix or source.raw.shape[-len(suffix):] != suffix:
            raise ValueError("normalized shape differs from its source")
        width = prod(suffix)
        shape = (*source.raw.shape[:-len(suffix)], width)
        operands = {"x": _operand(source).reshape(shape)}
        affine = []
        for option, name in (("weight", "w"), ("bias", "b")):
            value = options.get(option)
            if value is not None and value.raw.shape != suffix:
                raise ValueError("affine shape differs from the normalized shape")
            if value is not None:
                affine.append(option)
                operands[name] = _operand(value).reshape(width)
        epsilon = options.get("eps", None if rms else 1e-5)
        if rms and epsilon is None:
            if source.dtype != "f32":
                raise ValueError("authored BF16 RMSNorm requires an explicit epsilon")
            epsilon = 2.0 ** -23
        row = bind_norm(row, epsilon, affine)
        result = evaluate_sequence(_rtl(rules, _row_tables(row.sequence)), row,
                                   [operands[name] for name in row.inputs], guarded=False)
        output = _pack(result.reshape(source.raw.shape), source.dtype)
        if target == "aten.native_layer_norm.default":
            keep = (*shape[:-1], *([1] * len(suffix)))
            zeros = Tensor(np.zeros(keep, np.float32), "f32")
            return output, zeros, zeros
        return output
    from .stages import composite_silu_route
    composite_silu = composite_silu_route(target, routes)
    if "source_exact_float_device" in routes and not composite_silu:
        if routes != ["source_exact_float_device"]:
            raise ValueError("conflicting exact-float numerical routes")
        return _exact_float(target, args, kwargs, rules)
    softmax_routes = {"source_softmax": False, "source_masked_softmax": True}
    if target in _SOFTMAX or set(routes) & softmax_routes.keys():
        if len(routes) != 1 or routes[0] not in softmax_routes:
            raise ValueError("softmax requires one selected device row-softmax route")
        if target in _SOFTMAX:
            return _softmax(target, args, kwargs, rules, masked=softmax_routes[routes[0]])
        if softmax_routes[routes[0]] and target == "aten.add.Tensor":
            return _masked_scores(args, kwargs, rules)
        raise ValueError(f"{routes[0]} route declares no semantics for {target}")
    if target in _REDUCTIONS:
        return _reduce(target, args, kwargs, rules)
    if target in {"aten.neg.default", "aten.abs.default"} and "source_family" not in rules:
        _signature(args, kwargs, 1)
        value = args[0]
        dtype = _dtype_of([value])
        mask = 0x8000 if dtype == "bf16" else 0x80000000
        if target == "aten.neg.default":
            return Tensor(value.raw ^ np.array(mask, value.raw.dtype), dtype)
        return Tensor(value.raw & np.array(mask - 1, value.raw.dtype), dtype)
    if row is not None and row.name == "quantize_act":
        return _quantizer(row, args, kwargs, rules)
    if row is not None and row.plan == "staged_row":
        raise ValueError("staged reduction requires an authored device placement")
    if row is not None and (not row.literals or "source_family" in rules):
        count = len(row.inputs)
        _signature(args, kwargs, count + len(row.literals), allowed=tuple(name for name, _, _ in row.kwargs))
        if any(type(actual) not in (int, float) or actual != expected
               for actual, (_, expected) in zip(args[count:], row.literals, strict=True)):
            raise ValueError("placed-device scalar literal differs from its selected family")
        if any(kwargs.get(name, default) != value for name, value, default in row.kwargs):
            raise ValueError("placed-device scalar modifier is unqualified")
        literal = rules.get("source_literal")
        values = args[:count] if literal is None else (args[1 - literal["operand"]],)
        if row.lowered and selected_family is not None:
            if any(not isinstance(value, Tensor) or value.dtype != "bf16" for value in values):
                raise ValueError("authored elementwise VPU row requires BF16 tensors")
            shapes = tuple(value.raw.shape for value in values)
            shape = np.broadcast_shapes(*shapes)
            maps = standalone_operand_maps(row, shape, shapes + ((shape,) if literal is not None else ()))
            if maps is None or rules["source_operand_maps"] != maps:
                raise ValueError("authored elementwise VPU operand maps differ from source tensors")
        if literal is not None:
            row = bind_vpu_literal(row, literal)
        operands = [_operand(value) for value in values]
        rtl = _rtl(rules, _row_tables(row.sequence))
        result = evaluate_sequence(rtl, row, operands, guarded=not row.arithmetic_sha256)
        return _pack(result, _dtype_of(values))
    if target in _BINARY:
        operation = _BINARY[target]
        _signature(args, kwargs, 2, allowed=("alpha",) if operation in {"add", "sub"} else ("rounding_mode",) if operation == "div" else ())
        if kwargs.get("alpha", 1) != 1 or kwargs.get("rounding_mode") is not None:
            raise ValueError("placed-device scalar modifier is unqualified")
        operands = [_operand(value) for value in args]
        rtl = _rtl(rules, ("rcp",) if operation == "div" else ())
        return _pack(_pointwise(rtl, operation, operands), _dtype_of(args))
    operation = "square" if target == "aten.pow.Tensor_Scalar" else _UNARY[target]
    _signature(args, kwargs, 2 if target == "aten.pow.Tensor_Scalar" else 1)
    if target == "aten.pow.Tensor_Scalar" and (isinstance(args[1], bool) or args[1] != 2):
        raise ValueError("placed-device power requires source square exponent 2")
    value, dtype = args[0], _dtype_of([args[0]])
    tables = {"rsqrt": ("sqrt", "rcp"), "sqrt": ("sqrt",), "reciprocal": ("rcp",)}.get(operation, ())
    rtl = _rtl(rules, tables)
    bits = _operand(value)
    if operation == "square":
        result = _pointwise(rtl, "mul", [bits, bits])
    else:
        result = _pointwise(rtl, operation, [bits])
    return _pack(result, dtype)
