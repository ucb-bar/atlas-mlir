"""Bind a frozen atlas-torchao export to authored tiles and vector operations."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import cache, reduce, wraps
import itertools
import json
import math
import operator
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import typing

import torch
from safetensors.torch import load_file

from m2m.api import convert
from m2m.bundle import write_manifest, write_program
from m2m.contract_tile import tile
from m2m.ir.text import module_to_text
from m2m.ir.decompositions import DecompResult, _bin_build, _elementwise, _splat_scalar, decompose_mul_tensor
from m2m.quantize.authored import AuthoredRule, rewrite
from atlas_mlir_native.row_rules import LastAxis, RowQuantizer, rms_chain
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.interface.tiles import RECIPE_SET, reference_recipe, source_tiles
from merlin.oot.repository import hooks
from merlin.oot.repository.quantization import schemes_for
from xdsl.dialects.arith import MulfOp

from atlas_mlir.exactness.goldens import (
    SOURCES, cumulative, hardware, last_steps, product_site, replay, resolve_unit, select_units, timestep)
from atlas_mlir.export_intake import load_saved_program
from atlas_mlir.torchao import source_root
from . import mxu1_capture, vector_capture, virtual_gather
from .export_loader import _fixtures, _json, _member, _tensors, load_export
from .window_moves import pack_before_windows

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
_WINDOWS = (torch.ops.aten.im2col.default, torch.ops.aten.permute.default, torch.ops.aten.reshape.default)
_LANES = {torch.ops.aten.mul.Tensor: torch.ops.atlas_contract.mul_bf16.default,
          torch.ops.aten.neg.default: torch.ops.atlas_contract.mul_bf16.default,
          torch.ops.aten.add.Tensor: torch.ops.atlas_contract.bias_bf16.default,
          torch.ops.aten.sub.Tensor: torch.ops.atlas_contract.sub_bf16.default}
_ANGLES = (torch.ops.aten.sin.default, torch.ops.aten.cos.default)
WINDOWS = "host-windows.mlir"  # the program of a capture before its PACKs trade places with the windows
_READOUT = "Atlas matrix readout requires finite normal BF16 or zero"
_RESTORE = "Atlas matrix restoration requires finite normal BF16 or zero"


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _bytes(value):
    return value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _tile_identity(design, unit):
    if unit == "mxu1":
        return mxu1_capture.register_tile(design)
    _require(unit == "mxu0", "unknown matrix unit")
    from m2m.contract_tile import register_implementation
    from merlin.testgen.workload.tile_references import tile_result
    from .tile_reference import ordered_fp8_tile

    recipe = reference_recipe(design, "mxu0_matmul")
    pins = (design.name, recipe["mapping"], design.sha256, recipe["contract_sha256"])
    register_implementation(*pins, ordered_fp8_tile, fake=tile_result((32, 32), BF16))
    return pins


def _cast(x, dtype):
    """Convert a value whose type differs. This overload exports without the metadata guard that Tensor.to adds."""
    return x if x.dtype == dtype else torch.ops.aten._to_copy.default(x, dtype=dtype)


def _check_bf16(node, dtypes=(BF16,)):
    value = node.args[0].meta["val"]
    if value.dtype not in dtypes or value.device.type != "cpu" or value.ndim < 2 or any(n <= 0 for n in value.shape):
        return "requires a nonempty CPU BF16 tensor of rank two or more"


def panels(value):
    """Split (..., K) into row-major 32 by 32 panels, zero-padding the row and column tails."""
    matrix = value.reshape(-1, value.shape[-1])
    rows, depth = matrix.shape
    matrix = torch.nn.functional.pad(matrix, (0, -depth % 32, 0, -rows % 32))
    return tuple(part.contiguous() for row in matrix.split(32, 0) for part in row.split(32, 1))


def _matrix(parts, width):
    count = -(-width // 32)
    return torch.cat([torch.cat(parts[i:i + count], 1) for i in range(0, len(parts), count)], 0)


def assemble(parts, shape):
    """Invert panels for a logical (..., N) tensor."""
    *leading, width = shape
    return _matrix(parts, width)[:math.prod(leading), :width].reshape(shape)


def _pack(x, mode, reduce, rule, static_exp, code_dtype, tag="", rows=32, *, offset):
    if mode == "dynamic":
        *leading, m, k = x.shape
        heads = math.prod(leading)
        # Each head takes whole tiles. A padded zero has no exponent, and its code is cropped.
        whole = x if m % 32 == k % 32 == 0 else torch.nn.functional.pad(x, (0, -k % 32, 0, -m % 32))
        tiles = _split(whole)
        # Each head reduces its tiles in one chain: a tile after the first starts from the exponent before it,
        # so the last one holds the head's maximum with the offset of the design.
        peaks, chain = [], len(tiles) // heads
        for n, tile in enumerate(tiles):
            peaks.append(vector_capture.peak_exponent(tile, *peaks[-1:] if n % chain else (), offset=offset))
        peaks = peaks[chain - 1::chain]
        # A head with no finite value has the same codes at every scale, and it scales by one.
        codes = [vector_capture.pack_scaled(tile, peaks[n * heads // len(tiles)]) for n, tile in enumerate(tiles)]
        exponent = _join([peak * (peak != vector_capture.ABSENT) for peak in peaks], 0)
        codes = _crop(codes, whole.shape)
        for dim, size in ((len(leading), m), (len(leading) + 1, k)):
            if size != whole.shape[dim]:
                codes = torch.ops.aten.slice.Tensor(codes, dim, 0, size)
        return codes, exponent.reshape(*leading, 1, 1)

    if isinstance(x, tuple):
        codes = tuple(vector_capture.pack_fp8(panel, static_exp + 127) for panel in x)
    elif x.ndim == 2:
        codes = vector_capture.pack_fp8(_cast(x, BF16), static_exp + 127)
    else:  # the pack lanes see a matrix, and the codes keep the exported shape
        codes = vector_capture.pack_fp8(_cast(x, BF16).reshape(-1, x.shape[-1]), static_exp + 127).reshape(x.shape)
    return codes, torch.full((), static_exp, dtype=torch.int32)


def _relu(x):
    # Like the pack, the sign clear sees a matrix and keeps the exported shape.
    return vector_capture.relu_bf16(x) if x.ndim == 2 else vector_capture.relu_bf16(
        x.reshape(-1, x.shape[-1])).reshape(x.shape)


def _panel_relu(x):
    return _crop([vector_capture.relu_bf16(panel) for panel in _split(x)], x.shape)


def pack_rule(scale, offset, slots):
    """Keep live per-head reductions intact, and panelize only fixed scales.

    A head reduces its tiles in one chain, and a chain stays in one image, which reads at most `slots` tiles.
    A head of more tiles is refused by name.
    """
    def check(node):
        if node.args[1] == "dynamic":
            if (node.args[2:5] != ("head", "ref", None) or node.args[5] not in ("uint8", "float8_e4m3fn")
                    or node.kwargs):
                return "requires reference per-head dynamic E4M3 quantization"
            if reason := _check_bf16(node):
                return reason
            shape = node.args[0].meta["val"].shape
            if any(n <= 0 for n in shape) or len(shape) < 2:
                return "requires nonempty heads"
            tiles = -(-shape[-2] // 32) * -(-shape[-1] // 32)
            if tiles > slots:
                return f"requires heads of at most {slots} tiles, and a head here has {tiles}"
            return None
        if (node.args[1] != "static" or type(node.args[4]) is not int
                or not scale["exponent"][0] <= node.args[4] <= scale["exponent"][1]
                or node.args[5] not in ("uint8", "float8_e4m3fn")):
            return "requires a static E8M0 exponent and E4M3 codes"
        return _check_bf16(node, (BF16, torch.float32))

    @wraps(_pack)
    def pack(*args, **kwargs):
        return _pack(*args, offset=offset, **kwargs)

    return AuthoredRule(torch.ops.atlas.quantize_act.default, pack, check, "atlas.pack_fp8", (FP8, torch.int32))


def _is_pack(node):
    return node.target is _pack or getattr(node.target, "__wrapped__", None) is _pack


def _join(parts, dim):
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim)


def _round(x):
    """Round an FP32 or integer value to BF16, since a device panel holds neither."""
    if x.dtype == torch.int64:
        x = _cast(x, torch.float32)
    return _cast(x, BF16) if x.dtype == torch.float32 else x


def _split(x):
    """The traced form of panels, for a value computed inside the program."""
    x = _round(x)
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    height, depth = x.shape
    if height % 32 or depth % 32:
        x = torch.nn.functional.pad(x, (0, -depth % 32, 0, -height % 32))
    height, depth = x.shape
    return tuple(row if depth == 32 else torch.ops.aten.slice.Tensor(row, 1, k, k + 32)
                 for row in (x if height == 32 else x[m:m + 32] for m in range(0, height, 32))
                 for k in range(0, depth, 32))


def _crop(parts, shape):
    """The traced form of assemble."""
    *leading, width = shape
    height, count = math.prod(leading), -(-width // 32)
    result = _join([_join(parts[i:i + count], 1) for i in range(0, len(parts), count)], 0)
    if result.shape[0] != height:
        result = torch.ops.aten.slice.Tensor(result, 0, 0, height)
    if result.shape[1] != width:
        result = torch.ops.aten.slice.Tensor(result, 1, 0, width)
    return result if len(leading) == 1 else result.reshape(*leading, width)


def _check_lanes(node, fixed=()):
    result = node.meta["val"]
    types = (BF16, torch.float32, torch.int64) if timestep(node, fixed) else (BF16, torch.float32)
    if (node.kwargs or result.ndim < 2 or not result.numel() or result.device.type != "cpu"
            or any(arg.meta["val"].dtype not in types if isinstance(arg, torch.fx.Node)
                   else type(arg) not in (int, float) for arg in node.args)):
        return "requires nonempty CPU BF16 or FP32 tensors or constants and a result of rank two or more"


def _check_transpose(node, fixed=()):
    codes, *dims = node.args
    value = codes.meta["val"]
    if (node.kwargs or value.ndim < 2 or sorted(d % value.ndim for d in dims) != [value.ndim - 2, value.ndim - 1]
            or value.dtype not in (torch.uint8, FP8) or value.device.type != "cpu" or not value.numel()):
        return "requires nonempty CPU E4M3 codes and their last two dimensions"
    if not (codes.target is operator.getitem and codes.args[1] == 0 and (
            codes.args[0].target is torch.ops.atlas.quantize_act.default or _is_pack(codes.args[0]))):
        return "requires the codes of a quantizer"


def _transpose(x, *dims):
    """Transpose each tile of the last two dimensions. A whole tile only changes its place."""
    *leading, m, k = x.shape
    whole = x if m % 32 == k % 32 == 0 else torch.nn.functional.pad(x, (0, -k % 32, 0, -m % 32))
    rows, columns, tiles = whole.shape[-2] // 32, whole.shape[-1] // 32, _split(whole)
    turned = _crop([vector_capture.transpose_fp8(tiles[(head * rows + j) * columns + i])
                    for head in range(math.prod(leading)) for i in range(columns) for j in range(rows)],
                   (*leading, columns * 32, rows * 32))
    for dim, size in ((len(leading), k), (len(leading) + 1, m)):
        if size != turned.shape[dim]:
            turned = torch.ops.aten.slice.Tensor(turned, dim, 0, size)
    return turned


def _check_angle(node, fixed=()):
    product = node.args[0]
    # The rewrite checks again after it placed the product. No other placed product takes an integer.
    if not timestep(product, fixed) and not (product.target is _product and any(
            arg.meta["val"].dtype == torch.int64 for arg in product.all_input_nodes)):
        return "requires the product of a live timestep and its frequencies"


# A refused site of these stays on the host as exported, and its receipt gives the reason.
_HOSTED = {**dict.fromkeys(_LANES, _check_lanes), **dict.fromkeys(_ANGLES, _check_angle),
           torch.ops.aten.transpose.int: _check_transpose,
           torch.ops.aten.cumsum.default: cumulative,
           torch.ops.aten.max_pool2d.default: lambda node, fixed=(): _check_pool(node)}


def _lanes(operation, x, y):
    """Run a lane operation on the padded panels of logical host values.

    Each FP32 or integer operand is rounded once to BF16, before it is repeated, and the result returns in the
    exported type, which a scalar tensor does not widen.
    """
    if not isinstance(y, torch.Tensor):
        parts = [operation(tile, None, vector_capture.bf16_word(y)) for tile in _split(x)]
        return _cast(_crop(parts, x.shape), x.dtype)
    shape = torch.broadcast_shapes(x.shape, y.shape)
    lhs, rhs = (_split(v if v.shape == shape else _round(v).expand(shape)) for v in (x, y))
    parts = [operation(*tiles) for tiles in zip(lhs, rhs, strict=True)]
    wide = any(v.ndim and v.dtype != BF16 for v in (x, y))
    return _cast(_crop(parts, shape), torch.float32 if wide else BF16)


def _product(x, y=-1):  # A negation multiplies by -1, which keeps signed zeros.
    return _lanes(vector_capture.mul_bf16, x, y)


def _sum(x, y):
    return _lanes(vector_capture.bias_bf16, x, y)


def _difference(x, y):
    return _lanes(vector_capture.sub_bf16, x, y)


class _HostPanels(torch.nn.Module):
    """Run a pointwise row program on the padded panels of a logical host value.

    Padded lanes are layout, and sigmoid makes them nonzero. They never reach a
    logical lane. A crop drops them, and a contraction meets padded columns with
    zero weight columns and crops its padded rows. The tables read an FP32 value
    rounded to BF16, and a host consumer reads the result in the exported type.
    """

    def __init__(self, rows, value, split, join):
        super().__init__()
        self.rows, self.shape, self.dtype, self.split, self.join = rows, tuple(value.shape), value.dtype, split, join

    def forward(self, x, *args, **kwargs):
        y = self.rows(_split(x) if self.split else x, *args, **kwargs)
        return _cast(_crop(y, self.shape), self.dtype) if self.join else y


def _beside(scale, rows, columns):
    """Zero a scale beside the rows and columns of a product, where an infinite one would leave a NaN.

    One NaN beside a short softmax row makes the whole row NaN.
    """
    limit = torch.nn.functional.pad(torch.ops.aten.full.default([rows, columns], math.inf, dtype=BF16),
                                    (0, 32 - columns, 0, 32 - rows))
    return vector_capture.min_bf16(scale, limit)


class HeadProduct(torch.nn.Module):
    """Batched NT products with one live scale restore after the last K tile."""

    def __init__(self, identity):
        super().__init__()
        self.identity = identity

    def forward(self, left, sl, right, sr, pop_shift=0):
        *batch, rows, depth = left.shape
        columns = right.shape[-2]
        # Each head takes whole tiles. A zero code adds nothing to a product.
        left, right = (x if x.shape[-1] % 32 == x.shape[-2] % 32 == 0 else torch.nn.functional.pad(
            x, (0, -x.shape[-1] % 32, 0, -x.shape[-2] % 32)) for x in (left, right))
        m, k = left.shape[-2:]
        n = right.shape[-2]
        a, b = _split(left), _split(right)
        out = []
        depth = k // 32
        # Each head restores its tiles with one tile of 2**(sl + sr), rounded to BF16 as in atlas-torchao's hardware readout.
        cells = [s.reshape(-1, 1) for s in (sl, sr)]

        @cache
        def scale(head, height, width):
            if height < 32 or width < 32:
                return _beside(scale(head, 32, 32), height, width)
            return vector_capture.power_of_two(*(cell[head % len(cell):head % len(cell) + 1] for cell in cells))

        for head in range(math.prod(batch)):
            for i in range(m // 32):
                for j in range(n // 32):
                    partial = None
                    for p in range(depth):
                        x = a[(head * (m // 32) + i) * depth + p]
                        y = b[(head * (n // 32) + j) * depth + p]
                        partial = tile(x, y, *self.identity, partial)
                    # The lane writes every NaN as 0x7fc0, as the reference does for zero times an infinite scale.
                    out.append(vector_capture.mul_bf16(
                        partial, scale(head, min(32, rows - 32 * i), min(32, columns - 32 * j))))
        restored = _crop(out, (*batch, m, n))
        for dim, size, whole in ((len(batch), rows, m), (len(batch) + 1, columns, n)):
            if size != whole:
                restored = torch.ops.aten.slice.Tensor(restored, dim, 0, size)
        return torch.ops.aten._to_copy.default(restored, dtype=torch.float32)


def _head_check(node):
    left, sl, right, sr, *shift = node.args
    a, b = (v.meta["val"] for v in (left, right))
    if (a.ndim < 2 or b.ndim != a.ndim or a.shape[:-2] != b.shape[:-2] or a.shape[-1] != b.shape[-1]
            or any(n <= 0 for n in (*a.shape[-2:], b.shape[-2]))
            or any(v.dtype not in (torch.uint8, FP8) or v.device.type != "cpu" for v in (a, b))
            or node.kwargs or shift not in ([], [0])):
        return "requires batched E4M3 operands with no pop shift"
    if any(v.meta["val"].dtype != torch.int32 or tuple(v.meta["val"].shape) not in ((), (*a.shape[:-2], 1, 1))
           for v in (sl, sr)):
        return "requires scalar or per-head int32 exponents"


class FrozenLinear(torch.nn.Module):
    def __init__(self, identity, weight, shifts, panel_bias=None, shape=None):
        super().__init__()
        self.identity, self.shifts = identity, shifts
        # The activation's logical shape. Row and column tails are zero panels, cropped after readout.
        self.shape, self.channels = shape, weight.shape[0]
        weight = torch.nn.functional.pad(weight, (0, -weight.shape[1] % 32, 0, -weight.shape[0] % 32))
        self.depth = weight.shape[1]
        self.output_panels = False
        for n in range(0, weight.shape[0], 32):
            if panel_bias is not None:
                self.register_buffer(f"bias_{n}", _bias_panel(panel_bias, n))
            for k in range(0, self.depth, 32):
                self.register_buffer(f"w_{n}_{k}", weight[n:n + 32, k:k + 32].contiguous().view(FP8))

    def forward(self, codes, exp, weight, weight_exp, bias, dtype, fmt):
        count = self.depth // 32
        if not isinstance(codes, tuple):
            codes = _split(codes)
        panels = [dict(zip(range(0, self.depth, 32), codes[i:i + count], strict=True))
                  for i in range(0, len(codes), count)]
        rows = [[None] * len(self.shifts) for _ in panels]
        # Walk the shorter side inside the longer one, so neighbouring chains share its panels or weights.
        chains = itertools.product(range(len(panels)), range(len(self.shifts)))
        for i, j in sorted(chains, key=lambda c: c[::-1] if len(self.shifts) > len(panels) else c):
            partial = None
            for k, panel in panels[i].items():
                partial = tile(panel, getattr(self, f"w_{32 * j}_{k}"), *self.identity, partial)
            raw_normal = torch.isfinite(partial) & (partial.abs() >= torch.finfo(BF16).smallest_normal)
            torch._assert_async(torch.where(partial == 0, True, raw_normal).all(), _READOUT)
            restored = partial * (2.0 ** self.shifts[j])
            normal = torch.isfinite(restored) & (restored.abs() >= torch.finfo(BF16).smallest_normal)
            torch._assert_async(torch.where(partial == 0, restored == 0, normal).all(), _RESTORE)
            if (panel := getattr(self, f"bias_{32 * j}", None)) is not None:
                restored = vector_capture.bias_bf16(restored, panel)
            rows[i][j] = restored
        if self.output_panels:
            return tuple(panel for columns in rows for panel in columns)
        if self.shape is None:
            result = _join([_join(columns, 1) for columns in rows], 0)
        else:
            result = _crop([panel for columns in rows for panel in columns], (*self.shape[:-1], self.channels))
        result = result if bias is None else vector_capture.bias_bf16(result, bias)
        return _cast(result, getattr(torch, dtype))


class _Pool(typing.NamedTuple):
    """How a maximum over windows reads whole tiles of the convolution before it.

    A tile holds down by across results that lie a period apart. So each step of the window reads the same lanes of
    another tile, and the convolution computes a position again where two results of one tile would share it.
    """
    batch: int
    size: tuple  # of the convolution's result
    kernel: tuple
    stride: tuple
    result: tuple
    count: tuple  # the results of one tile, down and across
    period: tuple

    def reads(self, axis):
        """The first position of each convolution tile along one axis."""
        return sorted({self.stride[axis] * i + k for i in range(self.period[axis]) for k in range(self.kernel[axis])})


def _pool(node):
    """Plan a pool that alone reads a convolution, or say why it stays on the host.

    Every word of a convolution is a finite number but -0, an infinity, or the NaN 0x7fc0. On those the VPU maximum is the pool's.
    """
    source = node.args[0]
    if (source.target is not torch.ops.atlas.qconv2d.default and _rule(source) != "atlas.qconv2d"
            or len(source.users) != 1 or node.kwargs):
        return "requires a convolution that nothing else reads"
    kernel, stride, padding, dilation, ceil = (
        *node.args[1:], *(None, [0], [1], False)[len(node.args) - 2:])
    if any(v != 0 for v in padding) or any(v != 1 for v in dilation) or ceil:
        return "requires a pool without padding, dilation, or partial windows"
    kernel, stride = (tuple(v) * (2 // len(v)) for v in (kernel, stride or kernel))
    if kernel == (1, 1):
        return "requires a window of more than one result"
    batch, _, *size = source.meta["val"].shape
    result = node.meta["val"].shape[2:]
    plans = []
    for down in range(1, min(32, result[0]) + 1):
        count = (down, min(32 // down, result[1]))
        period = tuple(-(-n // c) for n, c in zip(result, count))
        plans.append(_Pool(batch, tuple(size), kernel, stride, tuple(result), count, period))
    plan = min(plans, key=lambda p: (len(p.reads(0)) * len(p.reads(1)), math.prod(p.period)))
    # Large windows on a small field compute most positions again.
    tiles, alone = batch * len(plan.reads(0)) * len(plan.reads(1)), -(-batch * math.prod(size) // 32)
    if tiles > 2 * alone:
        return f"requires at most twice the {alone} tiles of the convolution alone, not {tiles}"
    return plan


def _check_pool(node):
    plan = _pool(node)
    return plan if isinstance(plan, str) else None


def _gather(windows, pool):
    """Cut a matrix with one row for each position of a convolution into the tiles that a pool reads."""
    (height, width), depth, tiles = pool.size, windows.shape[-1], []
    cut = torch.ops.aten.slice.Tensor
    field = windows.reshape(-1, width, depth)
    steps = [s * p for s, p in zip(pool.stride, pool.period)]
    for top in range(0, pool.batch * height, height):
        for y in pool.reads(0):
            lines = cut(field, 0, top + y, min(top + y + steps[0] * pool.count[0], top + height), steps[0])
            for x in pool.reads(1):
                part = cut(lines, 1, x, min(x + steps[1] * pool.count[1], width), steps[1])
                missing = [n - have for n, have in zip(pool.count, part.shape)]
                if any(missing) or depth % 32:
                    part = torch.nn.functional.pad(part, (0, -depth % 32, 0, missing[1], 0, missing[0]))
                part = part.reshape(math.prod(pool.count), -1)
                if len(part) != 32:
                    part = torch.nn.functional.pad(part, (0, 0, 0, 32 - len(part)))
                tiles += [part if part.shape[1] == 32 else cut(part, 1, k, k + 32) for k in range(0, part.shape[1], 32)]
    return tuple(tiles)


def _scatter(tiles, channels, pool):
    """Put the result tiles of a pool, ordered by batch, place in the period, and channel, back into NCHW."""
    count, cut = -(-channels // 32), torch.ops.aten.slice.Tensor
    parts = []
    for i in range(0, len(tiles), count):
        part = _join(tiles[i:i + count], 1)
        for dim, size in ((0, math.prod(pool.count)), (1, channels)):
            part = part if part.shape[dim] == size else cut(part, dim, 0, size)
        parts.append(part)
    value = _join(parts, 0).reshape(pool.batch, *pool.period, *pool.count, channels).permute(0, 5, 3, 1, 4, 2)
    value = value.reshape(pool.batch, channels, *(p * c for p, c in zip(pool.period, pool.count)))
    for dim, size in enumerate(pool.result, 2):
        value = value if value.shape[dim] == size else cut(value, dim, 0, size)
    return value


class _MaxPool(torch.nn.Module):
    def __init__(self, pool, channels):
        super().__init__()
        self.pool, self.channels = pool, channels

    def forward(self, tiles, *args):
        pool, count, columns, results = self.pool, -(-self.channels // 32), {}, []
        if isinstance(tiles, torch.Tensor):  # until _host_panels lets the convolution compute these tiles
            tiles = _gather(tiles.permute(0, 2, 3, 1).reshape(-1, self.channels), pool)
        keys = itertools.product(range(pool.batch), pool.reads(0), pool.reads(1), range(count))
        held = dict(zip(keys, tiles, strict=True))
        for b, i, j, c in itertools.product(range(pool.batch), *map(range, pool.period), range(count)):
            for x in range(pool.stride[1] * j, pool.stride[1] * j + pool.kernel[1]):
                if (b, i, x, c) not in columns:
                    top = pool.stride[0] * i
                    columns[b, i, x, c] = reduce(
                        vector_capture.max_bf16, (held[b, y, x, c] for y in range(top, top + pool.kernel[0])))
            left = pool.stride[1] * j
            results.append(reduce(
                vector_capture.max_bf16, (columns[b, i, x, c] for x in range(left, left + pool.kernel[1]))))
        return _scatter(results, self.channels, pool)


class FrozenConv2d(FrozenLinear):
    """The exporter already unfolded NCHW to a matrix of windows before PACK."""

    pool = None

    def forward(self, codes, exp, weight, weight_exp, bias, dtype, fmt, batch, height, width):
        if self.pool:
            return super().forward(_gather(codes, self.pool), exp, weight, weight_exp, None, dtype, fmt)
        rows, depth = codes.shape
        if rows % 32 or depth % 32:
            codes = torch.nn.functional.pad(codes, (0, -depth % 32, 0, -rows % 32))
        result = super().forward(codes, exp, weight, weight_exp, None, dtype, fmt)
        if rows % 32:
            result = result[:rows]
        if self.channels % 32:
            result = torch.ops.aten.slice.Tensor(result, 1, 0, self.channels)
        return result.reshape(batch, height, width, self.channels).permute(0, 3, 1, 2)


def _single(shape, channels):
    return tuple(shape[:-1]) == (32,) and channels == 32


def _bias_panel(bias, n):
    panel = bias[n:n + 32]
    return torch.nn.functional.pad(panel, (0, 32 - len(panel)))


def _producer(codes, exponent):
    _require(codes.target is exponent.target is operator.getitem and codes.args[1] == 0
             and exponent.args == (codes.args[0], 1), "codes and exponent must share one quantizer")
    return codes.args[0]


def _check_window(node, matrix, name, site):
    shape, window = site["weight_shape"], site["conv"]
    n, k = site["weight"]["codes_shape"]
    _require(matrix.target is torch.ops.aten.reshape.default, f"{name}: expected flattened windows")
    permute = matrix.args[0]
    _require(permute.target is torch.ops.aten.permute.default and permute.args[1] == [0, 2, 1],
             f"{name}: expected windows in batch and spatial order")
    unfold = permute.args[0]
    geometry = tuple(window[key] for key in ("kernel_size", "dilation", "padding", "stride"))
    _require(unfold.target is torch.ops.aten.im2col.default and unfold.args[1:] == geometry,
             f"{name}: inconsistent im2col policy")
    batch, channels, h, width = unfold.args[0].meta["val"].shape
    spatial = [(size + 2 * p - d * (length - 1) - 1) // step + 1
               for size, length, d, p, step in zip((h, width), *geometry, strict=True)]
    _require(shape == [n, channels, *geometry[0]] and k == math.prod(shape[1:])
             and node.args[7:] == (batch, *spatial) and matrix.meta["val"].shape == (batch * math.prod(spatial), k),
             f"{name}: inconsistent convolution geometry")


class CaptureRefusal(ValueError):
    """An authored rule declined the export before binding any parameters."""


def _rule(node):
    return node.meta.get("m2m_authored_annotation", {}).get("rule")


def _panel_rows():
    """Rules that run on any padded BF16 panels. A row reduction spells its logical rows over them."""
    from .row_capture import ACTIVATIONS

    return (*ACTIVATIONS.values(), *_REDUCTIONS, "cumsum")


def _panel_paths(model):
    """Find whole input and output grids carried through private chains of panel rows."""
    def path(node):
        chain = []
        while _rule(node) in _panel_rows() and node.args[0].meta["val"].dtype == BF16 and len(node.users) == 1:
            chain.append(node)
            node, = node.users
        return node, chain

    tiled = set()
    inputs = [n for n in model.graph.nodes if n.op == "placeholder"]
    if len(inputs) == 1:
        arg, = inputs
        paths = [path(n) for n in arg.users if n.target != "_guards_fn"]
        if (paths and all(_rule(end) == "atlas.pack_fp8" and end.args[1] == "static" for end, _ in paths)
                and arg.meta["val"].dtype == BF16):
            tiled.add(arg)
            for _, chain in paths:
                tiled.update(chain)
    for node in model.graph.nodes:
        if _rule(node) == "atlas.qlinear" and node.meta["val"].dtype == BF16 and len(node.users) == 1:
            end, chain = path(next(iter(node.users)))
            if end.op == "output" and len(end.args[0]) == 1:
                tiled.add(node)
                tiled.update(chain)
    return tiled


def discharge_metadata_checks(program):
    """Remove the metadata check that export adds beside each cast, once its input is known to satisfy it.

    The check returns nothing, so no site owns it and no host region reads a value for it.
    """
    for node in list(program.graph.nodes):
        if node.target is not torch.ops.aten._assert_tensor_metadata.default:
            continue
        declared = dict(zip(("a", "size", "stride", "dtype"), node.args)) | node.kwargs
        checked = declared.pop("a")
        value = checked.meta["val"]
        actual = dict(size=value.shape, stride=value.stride(), dtype=value.dtype, device=value.device,
                      layout=value.layout)
        for key, want in declared.items():
            _require(want is None or (tuple(want) if isinstance(want, (list, tuple)) else want) == actual[key],
                     f"{node.name}: {checked} does not have the declared {key}")
        program.graph.erase_node(node)
    program.graph_module.recompile()


def _written_parts(node):
    """Return the parts of a value that a chain of slice writes makes, in order, or None unless each is written once."""
    parts, shape = [], node.meta["val"].shape
    dim = [*node.args, 0][2] % len(shape)
    while node.target is torch.ops.aten.slice_scatter.default:
        if node.kwargs:
            return None
        node, part, at, start, end, step = *node.args, *(0, None, None, 1)[len(node.args) - 2:]
        if at % len(shape) != dim or step != 1 or part.meta["val"].dtype != node.meta["val"].dtype:
            return None
        parts.append((*slice(start, end).indices(shape[dim])[:2], part))
    parts.sort(key=lambda part: part[:2])
    starts, ends, parts = zip(*parts)
    return [*parts] if (*starts, shape[dim]) == (0, *ends) else None


def pure_program(program):
    """Return the export with one call for each value, so that a host region can name what it reads and returns.

    torch.export makes in-place operations pure and follows their aliases and order. It cannot keep a cast or a
    reshape, because each may return its operand, so they come back under other names and get their own here. No
    call writes a value then, so a clone, an alias, or a cast to the same type is its operand, and each result
    of a split or chunk is a slice. A value whose slices are all written, each one once, is their concatenation.
    """
    aten = torch.ops.aten

    def writes(program):
        return [node.name for node in program.graph.nodes if isinstance(node.target, torch._ops.OpOverload)
                and node.target._schema.is_mutable]

    if names := writes(program):
        # These return their operand, and torch.export would take the result for a new value.
        for node in list(program.graph.nodes):
            if node.target is aten.data.default or node.target is aten.dropout.default and (
                    node.args[1] == 0 or node.args[2] is False):
                node.replace_all_uses_with(node.args[0])
                program.graph.erase_node(node)
        source, program = program, program.run_decompositions({})
        _require(not writes(program) and all(spec.kind is torch.export.graph_signature.OutputKind.USER_OUTPUT
                                             for spec in program.graph_signature.output_specs),
                 f"in-place operations {names} write an input or a buffer")
        vars(program).update({key: value for key, value in vars(source).items() if key.startswith("_atlas_")})
        for node in program.graph.nodes:
            if node.target is aten.empty_like.default:
                # Any content stands for an unwritten buffer. Lowering drops an operand that gives only its shape.
                # This covers empty_like alone, no other call that leaves memory unset or reads only a shape.
                value = node.meta["val"]
                node.target, node.args, node.kwargs = aten.zeros.default, ([*value.shape],), {"dtype": value.dtype}
            elif node.target is aten._to_copy.default:
                node.target, node.args, node.kwargs = aten.to.dtype, (*node.args, node.kwargs["dtype"]), {}
            elif node.target is aten._unsafe_view.default:
                node.target = aten.reshape.default
            elif node.target is aten.copy.default and node.args[1].meta["val"].shape == node.meta["val"].shape:
                node.target, node.args = aten.to.dtype, (node.args[1], node.meta["val"].dtype)
            elif node.target is aten.slice_scatter.default and (parts := _written_parts(node)):
                node.target, node.args, node.kwargs = aten.cat.default, (parts, [*node.args, 0][2]), {}
        program.graph.eliminate_dead_code()
    graph = program.graph
    for node in list(graph.nodes):
        if (node.target in (aten.clone.default, aten.alias.default) or node.target is aten.to.dtype
                and node.args[1:] == (node.args[0].meta["val"].dtype,)) and all(u.op != "output" for u in node.users):
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)
        elif node.target is aten.stack.default:
            dim = node.kwargs.get("dim", [*node.args, 0][1])
            with graph.inserting_before(node):
                parts = []
                for value in node.args[0]:
                    part = graph.call_function(aten.unsqueeze.default, (value, dim))
                    part.meta["val"] = value.meta["val"].unsqueeze(dim)
                    parts.append(part)
            node.target, node.args, node.kwargs = aten.cat.default, (parts, dim) if dim else (parts,), {}
        elif node.target in (aten.split.Tensor, aten.chunk.default):
            operand, dim = node.args[0], [*node.args, 0][2]
            ends = [0, *itertools.accumulate(value.shape[dim] for value in node.meta["val"])]
            for user in list(node.users):
                index = user.args[1]
                user.target, user.args = aten.slice.Tensor, (operand, dim, ends[index], ends[index + 1])
            graph.erase_node(node)
    return program


def _rms_chains(graph):
    """Find each FP32 RMS chain.

    The BF16 rms_norm program replaces it. Return the call that keeps the result, with its source, epsilon,
    and the calls it absorbs. Between a cast from BF16 and a cast back to BF16 the chain takes both casts along.
    """
    aten, chains = torch.ops.aten, {}

    def cast(node, dtype):
        return node.target is aten.to.dtype and node.args[1:] == (dtype,)

    for exit in graph.nodes:
        if (match := rms_chain(exit)) is None:
            continue
        (source, _, _, eps), chain = match
        calls = [*reversed(chain)]
        after = next(iter(exit.users), None)
        if (cast(source, torch.float32) and source.args[0].meta["val"].dtype == BF16
                and set(source.users) <= {*calls, exit} and len(exit.users) == 1 and cast(after, BF16)):
            source, calls, exit = source.args[0], [source, *calls, exit], after
        chains[exit] = (source, eps, calls)
    return chains


class _ExportQuantizer(RowQuantizer):
    def annotate(self, model):
        from m2m.coverage import carry_lineage

        for exit, (source, eps, calls) in _rms_chains(model.graph).items():
            width = source.meta["val"].shape[-1]
            exit.target, exit.args = torch.ops.aten.rms_norm.default, (source, [width], None, eps)
            carry_lineage(exit, *calls)
            for node in reversed(calls):
                model.graph.erase_node(node)
        return super().annotate(model)

    def validate(self, model):
        from .row_capture import ACTIVATIONS

        super().validate(model)
        for node in model.graph.nodes:
            report = node.meta.get("m2m_authored_annotation")
            if report and report["status"] == "refused":
                if node.target in _HOSTED:
                    del node.meta["m2m_authored_annotation"]
                    continue
                raise CaptureRefusal(f"{node.name} ({report['rule']}): {report['reason']}")
            if report and (node.target in ACTIVATIONS or report["rule"] in _REDUCTIONS):
                # Pointwise activations take any panels, and row reductions spell their rows over panels.
                # An FP32 activation, RMSNorm, or softmax casts once at its boundary.
                x = node.args[0].meta["val"]
                wide = x.dtype == torch.float32 and (node.target in ACTIVATIONS
                                                     or report["rule"] in ("rms_norm", "softmax"))
                if x.dtype != BF16 and not wide or x.ndim < 2 or x.shape[-1] < 2:
                    raise CaptureRefusal(f"{node.name} ({report['rule']}): requires BF16 of rank two or more "
                                         f"and two or more lanes, not {x.dtype} {tuple(x.shape)}")

_REDUCTIONS = ("rms_norm", "layer_norm", "softmax")


def _host_panels(model, tiled, digest):
    """Place each other panel row on the padded panels of its logical host value.

    A chain keeps its panels into the next panel row or a PACK, and otherwise
    crops them back. A row reduction that is not on one complete BF16 tile is spelled
    over its panels. A PACK read only by linears packs each panel of any other
    logical value. Return the source sites that split a logical input, the
    source sites that keep their panels, and the spelled sites.
    """
    from .row_capture import Spell

    kept, split, spelled = {}, set(), set()
    for node in model.graph.nodes:
        if node.target is _relu:
            # After reload, panelize moves a clamp onto the panels of its private producer or its only PACK.
            x, user = node.args[0], next(iter(node.users))
            if not (len(x.users) == 1 and _rule(x) in (
                    "atlas.qconv2d", "atlas.qlinear", "atlas.add_bf16", "atlas.mul_bf16", "atlas.sub_bf16")
                    or len(node.users) == 1 and _rule(user) == "atlas.pack_fp8"):
                node.target = _panel_relu
                split.add(node.meta["m2m_authored_annotation"]["site"])
            continue
        if _rule(node) == "atlas.max_bf16":
            conv = model.get_submodule(node.args[0].target)
            conv.pool, conv.output_panels = model.get_submodule(node.target).pool, True
        if node.op != "call_module" or _rule(node) not in _panel_rows():
            continue
        value = node.args[0].meta["val"]
        single = tuple(value.shape) == (32, 32) and value.dtype == BF16
        if single and _rule(node) != "cumsum":  # The design has a program of one tile for each other row.
            continue
        site = node.meta["m2m_authored_annotation"]["site"]
        rows = model.get_submodule(node.target)
        if _rule(node) in (*_REDUCTIONS, "cumsum"):
            spell = Spell(_rule(node), digest, value.shape[-1])
            rows = type(rows)(spell, rows.rms) if hasattr(rows, "rms") else type(rows)(spell)
            setattr(model, node.target, rows)
            spelled.add(site)
        if node in tiled and not single:
            continue
        user = next(iter(node.users)) if len(node.users) == 1 else None
        keep = not single and user is not None and (_rule(user) in _panel_rows()
                                     or _rule(user) == "atlas.pack_fp8" and user.args[1] == "static")
        if node.args[0] not in kept:
            split.add(site)
        if keep:
            kept[node] = site
        setattr(model, node.target, _HostPanels(rows, value, site in split, not keep))
    for node in list(model.graph.nodes):
        x = node.args[0] if _is_pack(node) else None
        if (x is None or x in tiled or x in kept or tuple(x.meta["val"].shape) == (32, 32)
                or any(_rule(u) != "atlas.qlinear" for item in node.users for u in item.users)):
            continue
        # After reload, panelize distributes a ReLU and its PACK together.
        if x.target is _relu:
            continue
        with model.graph.inserting_before(node):
            parts = model.graph.call_function(_split, (x,))
        parts.meta["custom"] = node.meta["custom"]
        node.update_arg(0, parts)
        site = kept[node] = node.meta["m2m_authored_annotation"]["site"]
        split.add(site)
    return split, set(kept.values()), spelled


def quantizer(design, source, bundle, bindings, selected=None):
    scale = design.reduction_policy(mxu1_capture.MAPPING)["scale"]
    policy, fx = (bundle.metadata[k] for k in ("policy", "fx_policy"))
    prefix = source._atlas_export_prefix
    frozen = load_file(bundle.export_dir / "model.safetensors")
    operand_policy = policy["operand"]
    _require(all(policy.get(k) and policy[k] == fx.get(k) for k in ("operand", "scale", "accumulate"))
             and operand_policy["dtype"] == "f8E4M3" and operand_policy["finite_max"] == 448
             and operand_policy["rounding"] == "rne" and operand_policy["subnormal_flush"]
             and operand_policy["saturate"] and not operand_policy["signed_zero"]
             and policy["scale"]["encoding"] == "e8m0_exponent_int32"
             and policy["accumulate"]["readout"] == "bf16", "inconsistent numerical policy")

    def check(node):
        if node.args[0].meta["val"].ndim < 2:
            return "requires an activation matrix"
        # An FP32 linear widens the BF16 readout. Its FP32 bias is a separate add, on the BF16 lane or the host.
        if (node.args[5:] != ("bfloat16", "atlas_e4m3") and node.args[4:] != (None, "float32", "atlas_e4m3")
                or node.kwargs):
            return "requires an E4M3 linear with BF16 readout"

    def check_conv(node):
        if node.args[5:7] != ("bfloat16", "atlas_e4m3") or node.kwargs or len(node.args) != 10:
            return "requires an E4M3 convolution with BF16 readout"
        if any(type(d) is not int or d <= 0 for d in node.args[7:]):
            return "requires static positive convolution dimensions"

    def bind(node):
        conv = node.target is torch.ops.atlas.qconv2d.default
        codes, exp, w, e, bias = node.args[:5]
        pack = _producer(codes, exp)
        _require(_is_pack(pack) and pack.args[1] == "static", "missing admitted static quantizer")
        name = w.target.removeprefix(prefix).rsplit(".", 1)[0]
        unit = resolve_unit(policy, name, (selected or {}).get(name))
        site, other = policy["sites"][name], fx["sites"].get(name, {})
        # The exporter enriches the advisory pack plan after inspecting the FX producers.
        _require({k: v for k, v in site.items() if k != "pack_plan"} ==
                 {k: v for k, v in other.items() if k != "pack_plan"}, f"{name}: inconsistent site policy")
        activation, weight_policy = site["activation"], site["weight"]
        n, k = weight_policy["codes_shape"]
        granularity = "per_panel(32,partial_tail)" if n % 32 else "per_panel(32)"
        shift = pack.args[4]
        calibrated = frozen[activation["tensor"]]
        _require(site["kind"] == ("conv2d" if conv else "linear") and site["status"] == "quantized"
                 and weight_policy["granularity"] == granularity and weight_policy["panel_rows"] == 32
                 and activation["mode"] == "static" and activation["source"] == "static_calib"
                 and activation["tensor"] == f"{name}.input_scale_exp"
                 and activation["exp"] == shift and activation["e8m0_code"] == shift + 127
                 and calibrated.dtype == torch.int32 and calibrated.shape == () and calibrated.item() == shift,
                 f"{name}: inconsistent frozen recipe")

        def operand(arg, key, dtype, shape):
            _require(arg.op == "get_attr" and arg.target == prefix + key, f"{name}: wrong operand {key}")
            value = source.state_dict[arg.target]
            _require(value.dtype == frozen[key].dtype == dtype and value.shape == frozen[key].shape == shape
                     and _bytes(value) == _bytes(frozen[key]), f"{name}: changed frozen operand {key}")
            return value

        shape = tuple(codes.meta["val"].shape)
        _require(n > 0 and shape[-1] == k, "expected the policy contraction depth")
        if conv:
            _require(sum((s.get("weight") or {}).get("codes") == weight_policy["codes"]
                         for s in policy["sites"].values()) == 1, f"{name}: ambiguous weight policy")
            _check_window(node, pack.args[0], name, site)
        weight = operand(w, weight_policy["codes"], torch.uint8, (n, k))
        scales = operand(e, weight_policy["scale_exp"], torch.int32, (n, 1)).flatten()
        if conv:
            magnitude = weight & 127
            _require(torch.all((weight == 0) | ((magnitude >= 8) & (magnitude < 127))), "invalid E4M3 weight")
        evidence, readers = site.get("bias"), list(node.users)
        if bias is None and evidence and [(r.target, r.kwargs) for r in readers] == [(torch.ops.aten.add.Tensor, {})]:
            # An FP32 linear adds its own bias in the next operation.
            row = [arg for arg in readers[0].args if isinstance(arg, torch.fx.Node) and arg.op == "get_attr"]
            if row:
                operand(row[0], evidence["tensor"], torch.float32, (n,))
                evidence = None
        _require((bias is None) == (evidence is None), f"{name}: missing bias evidence")
        bias_value = None if bias is None else operand(bias, site["bias"]["tensor"], BF16, (n,))
        # A negative NaN bias word leaves the lane as 0xff80 where the VPU adder gives 0x7fc0.
        _require(bias_value is None or not bias_value.isnan().any(), f"{name}: bias row holds a NaN word")
        shifts = [shift + x for x in scales[::32].tolist()]
        code_range = {"min": min(shifts) - shift + 127, "max": max(shifts) - shift + 127}
        low, high = scale["exponent"]
        _require(torch.all(scales == scales[::32].repeat_interleave(32)[:n])
                 and torch.all((scales >= low) & (scales <= high))
                 and weight_policy["e8m0_code_range"] == code_range
                 and all(scale["sum"][0] <= s <= scale["sum"][1] for s in shifts), f"{name}: invalid panel exponent")
        bindings[node.name] = dict(site=name, unit=unit, codes=w.target, exponent=e.target,
                                   bias=bias.target if bias is not None else None, activation=shift, shifts=shifts)
        identity = _tile_identity(design, unit)
        if conv:
            return FrozenConv2d(identity, weight, shifts, bias_value)
        # One complete tile adds its bias whole. Otherwise each output panel adds its slice.
        module = FrozenLinear(identity, weight, shifts, None if _single(shape, n) else bias_value, shape)
        module.site = node.name
        return module

    def bind_product(node):
        pv = node.target == torch.ops.atlas.pv_matmul.default
        left, sl, right, sr = node.args[:4]
        if pv:
            _require(right.target in (torch.ops.aten.transpose.int, _transpose) and right.args[1:] == (-1, -2),
                     "PV requires transposed V codes")
            right = right.args[0]
        packs = (_producer(left, sl), _producer(right, sr))
        name, stack = product_site(node, (torch.ops.aten.transpose.int, _transpose)), node.meta.get("nn_module_stack")
        if name is None:
            _require(stack, "missing attention site")
            name = list(stack.values())[-1][0].removeprefix(prefix)
        site, other = policy["sites"].get(name, {}), fx["sites"].get(name, {})
        _require(site.get("kind") == "attention" and site["status"] == "quantized"
                 and {k: v for k, v in site.items() if k != "pack_plans"} ==
                 {k: v for k, v in other.items() if k != "pack_plans"}, "inconsistent attention site")
        for pack, role in zip(packs, "pv" if pv else "qk", strict=True):
            spec = site["operands"][role]
            _require(_is_pack(pack) and pack.args[1] == spec["mode"] and pack.args[4] == spec.get("exp")
                     and pack.args[3] == spec.get("rule", "ref")
                     and (len(pack.args) < 7 or pack.args[6] in ("", f"{name}:{role}")),
                     "inconsistent attention operand")
        unit = resolve_unit(policy, name, (selected or {}).get(name))
        bindings[node.name] = dict(site=name, unit=unit, product="pv" if pv else "qk")
        return HeadProduct(_tile_identity(design, unit))

    from atlas_mlir.image_graph import image_capacity
    from . import row_capture

    return row_capture.quantizer(design, extra_rules=[
        # The tiles that one image reads are the row window of the native compiler.
        pack_rule(scale, -design.software["programming"]["scaled_pack_headroom"],
                  image_capacity(design)["row_input_slots"]),
        AuthoredRule(torch.ops.atlas.qk_matmul.default, None, _head_check, "atlas.qk_matmul", bind=bind_product),
        AuthoredRule(torch.ops.atlas.pv_matmul.default, None, _head_check, "atlas.pv_matmul", bind=bind_product),
        AuthoredRule(torch.ops.atlas.qconv2d.default, None, check_conv, "atlas.qconv2d", bind=bind),
        AuthoredRule(torch.ops.atlas.qlinear.default, None, check, "atlas.qlinear", bind=bind),
        AuthoredRule(torch.ops.aten.relu.default, _relu, _check_bf16, "atlas.relu_bf16"),
        AuthoredRule(torch.ops.aten.mul.Tensor, _product, _check_lanes, "atlas.mul_bf16"),
        AuthoredRule(torch.ops.aten.neg.default, _product, _check_lanes, "atlas.mul_bf16"),
        AuthoredRule(torch.ops.aten.add.Tensor, _sum, _check_lanes, "atlas.add_bf16"),
        AuthoredRule(torch.ops.aten.sub.Tensor, _difference, _check_lanes, "atlas.sub_bf16"),
        AuthoredRule(torch.ops.aten.transpose.int, _transpose, _check_transpose, "atlas.transpose_fp8", FP8),
        # _host_panels spells each of these over its panels in place of the copy.
        AuthoredRule(torch.ops.aten.cumsum.default, LastAxis(torch.clone), cumulative, "cumsum"),
        AuthoredRule(torch.ops.aten.max_pool2d.default, None, _check_pool, "atlas.max_bf16",
                     bind=lambda node: _MaxPool(_pool(node), node.meta["val"].shape[1])),
    ])


def _multiply(operands, meta, name):
    # Stock scalar mul widens to f32. Only a verified tile restore has an exact BF16 literal.
    args = meta["_fx_args"]
    if len(operands) != 1 or getattr(args[0], "target", None) != torch.ops.merlin_contract.tile.default:
        return decompose_mul_tensor(operands, meta, name)
    x, = operands
    setup, scale = _splat_scalar(args[1], x.type)
    ops, result = _elementwise([x, scale], x.type, _bin_build(MulfOp))
    return DecompResult(ops=setup + ops, result=result, pattern_hint="mul")


class _Reference(torch.fx.Interpreter):
    def run_node(self, n):
        result = super().run_node(n)
        # No value holds the lanes outside these, and Atlas defines both calls for every word there.
        real = tuple(map(slice, n.meta.get("real", ())))
        if n.target == torch.ops.atlas_contract.pack_fp8.default:
            _require(torch.isfinite(self.env[n.args[0]][real]).all(), "pack requires finite BF16 source operands")
        # Only a tile readout's restore is authored. Host multiplies stay as exported.
        if n.target is torch.ops.aten.mul.Tensor and n.args[0].target is torch.ops.merlin_contract.tile.default:
            expected = mxu1_capture._restore(self.env[n.args[0]][real], int(math.log2(n.args[1])))
            _require(_bytes(result[real]) == expected.tobytes(), "restore differs from the checked BF16 readout")
        return result


def _host_operations(source, reports):
    """Name each exported operation that no authored rule annotated. Capture keeps it on the host unchanged."""
    chains = _rms_chains(source.graph)
    absorbed = {*chains, *(n for _, _, calls in chains.values() for n in calls)}
    sites, overloads = ({r[key] for r in reports} for key in ("site", "overload"))
    overloads -= {str(target) for target in _HOSTED}  # only these run on both sides
    fixed = {s.arg.name for s in source.graph_signature.input_specs} - set(source.graph_signature.user_inputs)
    return [{"site": n.name, "target": str(n.target)}
            | ({"reason": _HOSTED[n.target](n, fixed)} if n.target in _HOSTED else {})
            for n in source.graph.nodes if n.op == "call_function" and n.target is not operator.getitem
            and n not in absorbed and n.name not in sites and str(n.target) not in overloads]


class _ChainSite:
    """An FP32 RMS chain seen as the rms_norm call that replaces it."""
    op, target, meta = "call_function", torch.ops.aten.rms_norm.default, {}

    def __init__(self, name, args):
        self.name, self.args = name, args


def lineage(source, deployed, reports, bindings, design, *, ports=False, panelled=(), split=(), kept=(),
            spelled=()):
    """Walk both graphs from the actual return operands to the user inputs, then check labels."""
    from .row_capture import ACTIVATIONS, _epsilon, _reference, claim_row
    from .window_panels import _LAYOUT

    native = [n for n in source.graph.nodes if n.op == "call_function" and n.target is not operator.getitem]
    hosts = {row["site"] for row in _host_operations(source, reports)}
    # An FP32 RMS chain is one rms_norm site named by its exit cast, which absorbs the chain's calls.
    chains = _rms_chains(source.graph)
    absorbed = {n for _, _, calls in chains.values() for n in calls}
    labels = {exit.name: sorted({exit.name, *(n.name for n in calls)}) for exit, (_, _, calls) in chains.items()}
    expected = Counter((n.name, "aten.rms_norm.default" if n in chains else str(n.target), "replaced")
                       for n in native if n.name not in hosts and n not in absorbed)
    _require(Counter((r["site"], r["overload"], r["status"]) for r in reports) == expected,
             "missing, refused or duplicate authored site")
    live = deployed.graph_signature.user_inputs
    inputs = dict(zip(source.graph_signature.user_inputs, (tuple(live),) if ports else live, strict=True))
    frozen = {i.arg.name: i.target for i in source.graph_signature.input_specs}
    bound = {i.arg.name: i.target for i in deployed.graph_signature.input_specs}
    owners, seen = {}, {}

    # The current native site owns every step consumed along its reloaded operand path.
    def claim(node, target, kwargs=None):
        _require(node.target == target and node.kwargs == (kwargs or {}) and owners.get(node, site) is site,
                 f"{site.name}: changed operand edge for {target}")
        owners[node] = site
        return node.args

    def uncast(node, dtype):
        return claim(node, torch.ops.aten._to_copy.default, {"dtype": dtype})[0]

    def parts(node, count, dim):
        if count == 1:
            return [node]
        tensors, *axis = claim(node, torch.ops.aten.cat.default)
        _require(len(tensors) == count and (axis or [0]) == [dim], "changed panel assembly")
        return tensors

    def unslice(node, size, dim, start):
        if size <= 32:
            return node
        parent, *window = claim(node, torch.ops.aten.slice.Tensor)
        _require(window == [dim, start, start + 32], "changed activation slice")
        return parent

    def uncrop(node, shape):
        *leading, width = shape
        rows = math.prod(leading)
        if len(leading) != 1:
            node, layout = claim(node, torch.ops.aten.reshape.default)
            _require(layout == list(shape), "changed activation layout")
        for dim, size in ((1, width), (0, rows)):
            if size % 32:
                node, *window = claim(node, torch.ops.aten.slice.Tensor)
                _require(window == [dim, 0, size], "changed activation crop")
        return tuple(tile for row in parts(node, -(-rows // 32), 0) for tile in parts(row, -(-width // 32), 1))

    def unround(node, dtype):
        node = uncast(node, BF16) if dtype in (torch.float32, torch.int64) else node
        return uncast(node, torch.float32) if dtype == torch.int64 else node

    def unsplit(tiles, shape, dtype=None):
        *leading, width = shape
        rows, count = math.prod(leading), -(-width // 32)
        _require(len(tiles) == -(-rows // 32) * count, "changed activation panels")
        sources = {unslice(unslice(tile, width, 1, 32 * (n % count)), rows, 0, 32 * (n // count))
                   for n, tile in enumerate(tiles)}
        _require(len(sources) == 1, "changed activation panel producer")
        node, = sources
        if rows % 32 or width % 32:
            node, padding = claim(node, torch.ops.aten.pad.default)
            _require(padding == [0, -width % 32, 0, -rows % 32], "changed activation padding")
        if len(leading) != 1:
            node, layout = claim(node, torch.ops.aten.reshape.default)
            _require(layout == [-1, width], "changed activation layout")
        return unround(node, dtype or site.args[0].meta["val"].dtype)

    def laid_out(value, target, expected):
        """Claim the layout calls from value back to the calls of target, and compare the source of each element.

        Each element of those calls has a number, in the order in which value reads them, and padding is 0.
        """
        sources, numbers = [], {}

        def number(node):
            if node not in numbers:
                shape = node.meta["val"].shape
                if node.target == target:
                    numbers[node] = torch.arange(1, shape.numel() + 1).reshape(shape) + len(sources) * shape.numel()
                    sources.append(node)
                else:
                    _require(node.target in _LAYOUT, f"{site.name}: changed layout")
                    numbers[node] = node.target(*torch.fx.node.map_arg(claim(node, node.target), number))
            return numbers[node]

        actual = [number(node) for node in value]
        want = expected([numbers[node] for node in sources])
        _require(len(actual) == len(want) and all(map(torch.equal, actual, want)), f"{site.name}: changed layout")
        return sources

    def pooled(node):
        """Claim a pool's result and the maxima of each tile. Return the convolution's tiles that it reads."""
        pool, channels = _pool(site), site.meta["val"].shape[1]
        largest = torch.ops.atlas_contract.max_bf16.default
        results = laid_out([node], largest, lambda numbers: [_scatter(numbers, channels, pool)])
        held = {}

        def operands(node):
            return [v for arg in claim(node, largest) for v in operands(arg)] if node.target == largest else [node]

        places = itertools.product(range(pool.batch), *map(range, pool.period), range(-(-channels // 32)))
        for result, (b, i, j, c) in zip(results, places, strict=True):
            window = [(b, pool.stride[0] * i + y, pool.stride[1] * j + x, c)
                      for x in range(pool.kernel[1]) for y in range(pool.kernel[0])]
            reads = operands(result)
            _require(len(reads) == len(window) and all(held.setdefault(k, v) is v for k, v in zip(window, reads)),
                     f"{site.name}: changed pool window")
        return tuple(held[key] for key in sorted(held))

    def product(node, binding):
        left, sl, right, sr = site.args[:4]
        *batch, rows, depth = left.meta["val"].shape
        columns = right.meta["val"].shape[-2]
        m, n, k = (-(-size // 32) * 32 for size in (rows, columns, depth))
        identity = _tile_identity(design, binding["unit"])
        aten = torch.ops.aten
        value, = claim(node, aten._to_copy.default, {"dtype": torch.float32})
        shape = (*batch, m, n)
        for dim, size, whole in ((len(batch) + 1, columns, n), (len(batch), rows, m)):
            if size != whole:
                value, *window = claim(value, aten.slice.Tensor)
                _require(window == [dim, 0, size], "changed product crop")
        outputs, scales = zip(*(claim(part, torch.ops.atlas_contract.mul_bf16.default)
                                for part in uncrop(value, shape)), strict=True)
        heads, sums = math.prod(batch), {}
        for index, scale in enumerate(scales):
            head, place = divmod(index, len(scales) // heads)
            size = min(32, rows - place // -(-columns // 32) * 32), min(32, columns - place % -(-columns // 32) * 32)
            if size != (32, 32):
                scale, limit = claim(scale, torch.ops.atlas_contract.min_bf16.default)
                limit, *padding = claim(limit, aten.pad.default)
                _require(padding == [[0, 32 - size[1], 0, 32 - size[0]]]
                         and claim(limit, aten.full.default, {"dtype": BF16}) == ([*size], math.inf),
                         "changed live scale beside the product")
            _require(sums.setdefault(head, scale) is scale, "changed live scale of a head")
        exponents = set()
        for head, scale in sums.items():
            cells = []
            for cell, given in zip(claim(scale, torch.ops.atlas_contract.power_of_two.default), (sl, sr), strict=True):
                place = head % given.meta["val"].numel()  # a fixed exponent is one for all heads
                cell, *window = claim(cell, aten.slice.Tensor)
                cell, layout = claim(cell, aten.reshape.default)
                _require((window, layout) == ([0, place, place + 1], [-1, 1]), "changed live scale of a head")
                cells.append(cell)
            exponents.add(tuple(cells))
        _require(len(exponents) == 1, "changed live scale of a head")
        (lhs_exp, rhs_exp), = exponents
        a, b = {}, {}
        for index, output in enumerate(outputs):
            h, pos = divmod(index, (m // 32) * (n // 32))
            row, col = divmod(pos, n // 32)
            for p in reversed(range(k // 32)):
                x, y, *pins = claim(output, torch.ops.merlin_contract.tile.default)
                _require(tuple(pins[:4]) == identity and len(pins) == 4 + (p != 0), "changed product seed or tile")
                _require(a.setdefault((h, row, p), x) is x and b.setdefault((h, col, p), y) is y,
                         "changed shared product panel")
                if p:
                    output = pins[-1]
        lhs = unsplit([a[key] for key in sorted(a)], (*batch, m, k))
        rhs = unsplit([b[key] for key in sorted(b)], (*batch, n, k))
        if depth != k or rows != m:
            lhs, padding = claim(lhs, aten.pad.default)
            _require(padding == [0, k - depth, 0, m - rows], "changed product padding")
        if depth != k or columns != n:
            rhs, padding = claim(rhs, aten.pad.default)
            _require(padding == [0, k - depth, 0, n - columns], "changed product padding")
        return [(left, lhs), (sl, lhs_exp), (right, rhs), (sr, rhs_exp)]

    def spell(tiles, shape):
        """Claim each output tile of a spelled row and return its input tiles."""
        aten = torch.ops.aten
        program = {aten.rms_norm.default: "rms_norm", aten.layer_norm.default: "layer_norm",
                   aten.cumsum.default: "cumsum"}.get(site.target, "softmax")
        eps = None if program in ("softmax", "cumsum") else _epsilon(site, program == "rms_norm")
        width, count = shape[-1], -(-shape[-1] // 32)
        # The norm module sits at its site, or inside the host panels that wrap it.
        lanes = [f"_m2m_authored_{site.name}.{inner}operation.lanes" for inner in ("", "rows.")]
        inputs = []
        for n, tile in enumerate(tiles):
            operands, *attributes = claim(tile, torch.ops.atlas_contract.row_span.default)
            _require(attributes == [program, width, eps, n % count, design.sha256]
                     and operands[:count] == (inputs[-count:] if n % count else operands[:count]),
                     f"{site.name}: changed spelled row")
            if n % count == 0:
                inputs.extend(operands[:count])
                extra = operands[count:]
                words = _reference(program, design.sha256).lanes().tobytes()
                _require(len(extra) <= 1 and all(bound.get(v.name) in lanes for v in extra)
                         and all(_bytes(deployed.state_dict[bound[v.name]]) == words for v in extra),
                         f"{site.name}: changed lane tile")
            _require(operands[count:] == extra, f"{site.name}: changed lane tile")
        return tuple(inputs)

    def contraction(node, binding):
        identity = _tile_identity(design, binding["unit"])
        codes, exponent, bias = (frozen[n.name] if n is not None else None for n in site.args[2:5])
        _require([codes, exponent, bias] == [binding[k] for k in ("codes", "exponent", "bias")],
                 "changed native operand")
        weight = source.state_dict[codes]
        *leading, depth = site.args[0].meta["val"].shape
        rows = math.prod(leading)
        channels = weight.shape[0]
        conv = site.target is torch.ops.atlas.qconv2d.default
        single = not conv and _single(site.args[0].meta["val"].shape, channels)
        pool = _pool(next(iter(site.users))) if conv and isinstance(node, tuple) else None
        terminal = site.name in panelled or pool is not None
        if conv and not pool:
            node, order = claim(node, torch.ops.aten.permute.default)
            node, shape = claim(node, torch.ops.aten.reshape.default)
            _require(order == [0, 3, 1, 2] and shape == [*site.args[7:], channels], "changed output layout")
        if bias and single:
            node, arg = claim(node, torch.ops.atlas_contract.bias_bf16.default)
            _require(bound[arg.name] == bias and _bytes(deployed.state_dict[bias]) == _bytes(source.state_dict[bias]),
                     "changed bias operand")
        if site.args[5] == "float32":
            node = uncast(node, torch.float32)
        producer = _producer(*site.args[:2])
        activation = producer.args[4]
        shifts = binding["shifts"]
        scales = torch.tensor(shifts, dtype=torch.int32) - activation
        _require(binding["activation"] == activation
                 and _bytes(scales.repeat_interleave(32)[:channels]) == _bytes(source.state_dict[exponent]),
                 "changed panel exponent")
        if not conv and not terminal and len(leading) != 1:
            node, shape = claim(node, torch.ops.aten.reshape.default)
            _require(shape == [*leading, channels], "changed output layout")
        for dim, size in ((1, channels), (0, rows)):
            if size % 32 and not terminal:
                node, *window = claim(node, torch.ops.aten.slice.Tensor)
                _require(window == [dim, 0, size], "changed output crop")
        weight = torch.nn.functional.pad(weight, (0, -depth % 32, 0, -channels % 32))
        origin = producer.args[0]
        while origin.target in ACTIVATIONS or origin.name in spelled:
            origin = origin.args[0]
        panel_input = ports and origin.name in inputs or producer.args[0].name in kept or producer.name in kept
        packs = {}
        height, width = len(node) // len(shifts) if pool else -(-rows // 32), len(shifts)
        if terminal:
            flat = node if isinstance(node, tuple) else (node,)
            _require(len(flat) == height * width, "changed output panels")
            grid = [flat[i:i + width] for i in range(0, len(flat), width)]
        else:
            grid = [parts(row, width, 1) for row in parts(node, height, 0)]
        for i, row in enumerate(grid):
            for j, output in enumerate(row):
                if bias and not single:
                    output, arg = claim(output, torch.ops.atlas_contract.bias_bf16.default)
                    key = f"_m2m_authored_{site.name}.bias_{32 * j}"
                    _require(bound[arg.name] == key and _bytes(deployed.state_dict[key]) ==
                             _bytes(_bias_panel(source.state_dict[bias], 32 * j)), "changed bias panel")
                partial, literal = claim(output, torch.ops.aten.mul.Tensor)
                _require(literal == 2.0 ** shifts[j], "changed restore literal")
                for k in reversed(range(0, depth, 32)):
                    x, w, *pins = claim(partial, torch.ops.merlin_contract.tile.default)
                    _require(tuple(pins[:4]) == identity and len(pins) == 4 + (k != 0), "changed tile or seed")
                    if k:
                        partial = pins[4]
                    panel = weight[32 * j:32 * j + 32, k:k + 32]
                    key = bound[w.name]
                    _require(key == f"_m2m_authored_{site.name}.w_{32 * j}_{k}"
                             and _bytes(deployed.state_dict[key]) == _bytes(panel), "changed tile codes")
                    whole = panel_input or pool
                    panel = x if whole else unslice(unslice(x, depth, 1, k), rows, 0, 32 * i)
                    _require(packs.setdefault((i, k) if whole else 0, panel) is panel,
                             "changed activation panel producer")
        if panel_input:
            return producer, tuple(packs[i, k] for i in range(height) for k in range(0, depth, 32))
        if pool:
            tiles = [packs[i, k] for i in range(height) for k in range(0, depth, 32)]
            pack, = laid_out(tiles, torch.ops.atlas_contract.pack_fp8.default,
                             lambda numbers: _gather(*numbers, pool))
            return producer, pack
        pack = packs[0]
        if rows % 32 or depth % 32:
            pack, padding = claim(pack, torch.ops.aten.pad.default)
            _require(padding == [0, -depth % 32, 0, -rows % 32], "changed activation padding")
        if len(leading) != 1:
            pack, shape = claim(pack, torch.ops.aten.reshape.default)
            _require(shape == [-1, depth], "changed activation layout")
        return producer, pack

    def outputs(program):
        return next(n for n in program.graph.nodes if n.op == "output").args[0]

    original, results = outputs(source), outputs(deployed)
    if panelled:
        results = (results,)
    elif len(original) == 1:
        _require(len(results) == 1, "unexpected split output")
    pending = list(zip(original, results, strict=True))
    while pending:
        site, node = pending.pop()
        if site in seen:
            _require(node == seen[site], "changed shared operand")
            continue
        seen[site] = node
        if site in chains:
            source_node, eps, _ = chains[site]
            site = _ChainSite(site.name, (source_node, [source_node.meta["val"].shape[-1]], None, eps))
        if site.name in inputs:
            names = tuple(v.name for v in node) if isinstance(node, tuple) else node.name
            _require(names == inputs[site.name], "changed input edge")
        elif site.op == "placeholder":
            # A frozen operand of a host operation keeps its tensor and bytes.
            key = frozen[site.name]
            _require(bound.get(node.name) == key and _bytes(deployed.state_dict.get(key, deployed.constants.get(key)))
                     == _bytes(source.state_dict.get(key, source.constants.get(key))), "changed frozen operand")
        elif site.target is operator.getitem and site.args[0].target is torch.ops.atlas.quantize_act.default:
            producer, index = site.args
            if producer.args[1] == "static":
                if index == 0:
                    pending.append((producer, node))
                else:
                    _require(node.target == torch.ops.aten.full.default and
                             node.meta["custom"]["m2m_lineage"] == [producer.name], "changed fixed scale edge")
                continue
            _require(index in (0, 1), "unexpected quantizer projection")
            site = producer
            aten, contract = torch.ops.aten, torch.ops.atlas_contract
            shape = tuple(producer.args[0].meta["val"].shape)
            heads = math.prod(shape[:-2])
            whole = (*shape[:-2], *(-(-n // 32) * 32 for n in shape[-2:]))
            if index == 0:
                for dim in (len(shape) - 1, len(shape) - 2):
                    if shape[dim] != whole[dim]:
                        node, *window = claim(node, aten.slice.Tensor)
                        _require(window == [dim, 0, shape[dim]], "changed live pack crop")
                tiles, scales = zip(*(claim(part, contract.pack_scaled.default) for part in uncrop(node, whole)),
                                    strict=True)
                each = len(tiles) // heads
                exponents = scales[::each]
                _require(all(scale is exponents[n // each] for n, scale in enumerate(scales)),
                         "changed live pack scale")
            else:
                exponent, layout = claim(node, aten.reshape.default)
                _require(layout == [*shape[:-2], 1, 1], "changed live exponent layout")
                pairs = [claim(part, aten.mul.Tensor) for part in parts(exponent, heads, 0)]
                exponents = tuple(peak for peak, _ in pairs)
                _require(all(claim(present, aten.ne.Scalar) == (peak, vector_capture.ABSENT)
                             for peak, present in pairs), "changed live exponent")
            # Both results share the last exponent of each head.
            _require(seen.setdefault(producer, exponents) == exponents, "changed shared operand")
            offset = {"offset": -design.software["programming"]["scaled_pack_headroom"]}
            # Each head's exponent ends a chain over its own tiles: the first tile has no seed, and each
            # later one is seeded with the tile before it.
            peaks, chain = [], math.prod(whole[-2:]) // 1024
            for last in exponents:
                tiles_of_head = []
                while last is not None:
                    tile, *seed = claim(last, contract.peak_exponent.default, offset)
                    tiles_of_head.append(tile)
                    last, = seed or [None]
                _require(len(tiles_of_head) == chain, "changed live exponent chain")
                peaks += tiles_of_head[::-1]
            _require(index == 1 or peaks == list(tiles), "changed live pack operand")
            value = unsplit(peaks, whole)
            if whole != shape:
                value, padding = claim(value, aten.pad.default)
                _require(padding == [0, whole[-1] - shape[-1], 0, whole[-2] - shape[-2]], "changed live pack padding")
            pending.append((producer.args[0], value))
        elif site.target is torch.ops.atlas.quantize_act.default:
            if not isinstance(node, tuple) and site.args[0].meta["val"].ndim != 2:
                node, shape = claim(node, torch.ops.aten.reshape.default)
                _require(shape == list(site.args[0].meta["val"].shape), "changed code layout")
            panels = node if isinstance(node, tuple) else (node,)
            args = [claim(panel, torch.ops.atlas_contract.pack_fp8.default) for panel in panels]
            _require(all(code == site.args[4] + 127 for _, code in args), "changed pack exponent")
            node = tuple(v for v, _ in args) if isinstance(node, tuple) else args[0][0]
            *leading, depth = site.args[0].meta["val"].shape
            if not isinstance(node, tuple) and len(leading) != 1:
                node, shape = claim(node, torch.ops.aten.reshape.default)
                _require(shape == [-1, depth], "changed activation layout")
            if site.name in split:
                node = unsplit(node, tuple(site.args[0].meta["val"].shape))
            elif not isinstance(node, tuple) and site.args[0].meta["val"].dtype != BF16:
                node = uncast(node, BF16)
            pending.append((site.args[0], node))
        elif site.target is torch.ops.aten.relu.default:
            shape = list(site.args[0].meta["val"].shape)
            if site.name in split:
                tiles = uncrop(node, shape)
                values = [claim(t, torch.ops.atlas_contract.relu_bf16.default)[0] for t in tiles]
                pending.append((site.args[0], unsplit(values, shape)))
                continue
            if len(shape) != 2:
                node, layout = claim(node, torch.ops.aten.reshape.default)
                _require(layout == shape, "changed ReLU layout")
            node, = claim(node, torch.ops.atlas_contract.relu_bf16.default)
            if len(shape) != 2:
                node, layout = claim(node, torch.ops.aten.reshape.default)
                _require(layout == [-1, shape[-1]], "changed ReLU layout")
            pending.append((site.args[0], node))
        elif site.target is torch.ops.aten.max_pool2d.default and site.name not in hosts:
            pending.append((site.args[0], pooled(node)))
        elif site.target is operator.getitem:
            producer, index = site.args
            site = producer  # a projection belongs to the operation with several results
            value, result = claim(node, operator.getitem)
            _require(result == index, "changed result projection")
            pending.append((producer, value))
        elif site.target in _WINDOWS:
            node, *args = claim(node, site.target)
            _require(tuple(args) == site.args[1:], "changed window arguments")
            pending.append((site.args[0], node))
        elif site.target in (torch.ops.atlas.qk_matmul.default, torch.ops.atlas.pv_matmul.default):
            pending.extend(product(node, bindings[site.name]))
        elif site.target in (torch.ops.atlas.qlinear.default, torch.ops.atlas.qconv2d.default):
            pending.append(contraction(node, bindings[site.name]))
        elif site.target in _LANES and site.name not in hosts:
            shape = tuple(site.meta["val"].shape)
            node = uncast(node, torch.float32) if site.meta["val"].dtype == torch.float32 else node
            tiles = [claim(tile, _LANES[site.target]) for tile in uncrop(node, shape)]
            operands = [arg for arg in site.args if isinstance(arg, torch.fx.Node)]
            constant = () if len(operands) == 2 else (None, vector_capture.bf16_word((*site.args, -1)[1]))
            _require(all(tuple(tile[len(operands):]) == constant for tile in tiles), "changed lane constant")
            for operand, column in zip(operands, zip(*tiles)):
                dtype = operand.meta["val"].dtype
                if tuple(operand.meta["val"].shape) == shape:
                    value = unsplit(column, shape, dtype)
                else:
                    value, size = claim(unsplit(column, shape, BF16), torch.ops.aten.expand.default)
                    _require(size == list(shape), "changed lane broadcast")
                    value = unround(value, dtype)
                pending.append((operand, value))
        elif site.target is torch.ops.aten.transpose.int and site.name not in hosts:
            try:
                *leading, m, k = site.args[0].meta["val"].shape
                rows, columns = -(-m // 32), -(-k // 32)
                for dim, size, whole in ((len(leading) + 1, m, rows * 32), (len(leading), k, columns * 32)):
                    if size != whole:
                        node, *window = claim(node, torch.ops.aten.slice.Tensor)
                        _require(window == [dim, 0, size], "changed transpose crop")
                turned = [claim(tile, torch.ops.atlas_contract.transpose_fp8.default)[0]
                          for tile in uncrop(node, (*leading, columns * 32, rows * 32))]
                # Result tile (head, i, j) is operand tile (head, j, i).
                value = unsplit([turned[(head * columns + i) * rows + j] for head in range(math.prod(leading))
                                 for j in range(rows) for i in range(columns)], (*leading, rows * 32, columns * 32))
                if m % 32 or k % 32:
                    value, padding = claim(value, torch.ops.aten.pad.default)
                    _require(padding == [0, -k % 32, 0, -m % 32], "changed transpose padding")
                pending.append((site.args[0], value))
            except ValueError as error:  # the layout steps carry no site name of their own
                raise ValueError(str(error) if str(error).startswith(site.name) else f"{site.name}: {error}") from None
        elif site.name in spelled:
            shape = tuple(site.args[0].meta["val"].shape)
            if not isinstance(node, tuple):
                wide = site.args[0].meta["val"].dtype != BF16
                node = uncrop(uncast(node, torch.float32) if wide else node, shape)
            value = spell(node, shape)
            pending.append((site.args[0], unsplit(value, shape) if site.name in split else value))
        elif site.name not in hosts:
            shape, wide = tuple(site.args[0].meta["val"].shape), site.args[0].meta["val"].dtype != BF16
            if site.target in ACTIVATIONS and (shape != (32, 32) or wide) and not isinstance(node, tuple):
                node = uncast(node, torch.float32) if wide else node
                node = uncrop(node, shape)  # a host consumer reads the logical value
            x, value = claim_row(site, node, design.sha256, claim)
            pending.append((x, unsplit(value, shape) if site.name in split else value))
        else:
            # A host operation stays as exported, with the same literals. Each tensor operand is followed.
            args = claim(node, site.target, site.kwargs)
            sources, spec = torch.utils._pytree.tree_flatten(site.args)
            values, other = torch.utils._pytree.tree_flatten(args)
            pairs = list(zip(sources, values))
            _require(spec == other and not any(isinstance(v, torch.fx.Node) for v in site.kwargs.values()) and all(
                isinstance(b, torch.fx.Node) if isinstance(a, torch.fx.Node) else a == b for a, b in pairs),
                f"{site.name}: changed host operation")
            pending.extend((a, b) for a, b in pairs if isinstance(a, torch.fx.Node))
    _require(set(seen) | absorbed >= set(native), "missing site on output edge")

    # Only fixed scales leave an unused int32 constant, with no live edges outside a head product.
    constants = {n.name: n for n in native if n.target is torch.ops.atlas.quantize_act.default and n.args[1] == "static"}
    receipt = {n.name: [] for n in native if n not in absorbed}
    for node in deployed.graph.nodes:
        if node.op != "call_function":
            continue
        label = (node.meta.get("custom") or {}).get("m2m_lineage", [])
        owner = owners.get(node)
        if owner is None and node.target is torch.ops.aten.full.default and len(label) == 1:
            owner = constants.pop(label[0], None)
            _require(owner and all(owners.get(u) in seen and owners[u].target in (
                                 torch.ops.atlas.qk_matmul.default, torch.ops.atlas.pv_matmul.default)
                                   for u in node.users) and node.args == ([], owner.args[4])
                     and node.kwargs.get("dtype") == torch.int32, "changed exponent constant")
        _require(owner and label == labels.get(owner.name, [owner.name]),
                 f"{node.name}: missing or inconsistent lineage")
        receipt[owner.name].append(node.name)
    _require(not constants, "missing exponent constant")
    return receipt


def _recipe(design, units):
    members = [reference_recipe(design, unit + "_matmul") for unit in sorted(set(units))]
    return members[0] if len(members) == 1 else {"schema": RECIPE_SET, "contracts": members}


def check_recipe(oot, design, recipe, units=("mxu1",)):
    _require(recipe is not None, "missing tile recipe")
    if problems := hooks.admit_recipe(schemes_for(oot, design), recipe):
        raise ValueError("; ".join(problems))
    _require(recipe == _recipe(design, units), "stale tile recipe")


@contextmanager
def _signature_tables_once():
    """Decomposition copies buffer metadata to each placeholder and rebuilds both signature tables for each one.

    A capture lifts one buffer per weight tile, so that is quadratic. The tables do not change meanwhile, and the
    copy reads nothing else of the signature.
    """
    from torch.export import exported_program as owner

    copy = owner._populate_param_buffer_metadata_to_new_gm

    def once(metadata, module, signature):
        return copy(metadata, module, SimpleNamespace(inputs_to_parameters=signature.inputs_to_parameters,
                                                      inputs_to_buffers=signature.inputs_to_buffers))

    owner._populate_param_buffer_metadata_to_new_gm = once
    try:
        yield
    finally:
        owner._populate_param_buffer_metadata_to_new_gm = copy


def convert_checked(deployed, inputs, origins, design, rules, *, recipe=None):
    """Import the reloaded program and verify its authored operand edges."""
    with _signature_tables_once():
        converted = convert(deployed, inputs, decompositions=rules)
    converted.module.verify()
    _require(not converted.opaque_calls, f"opaque call in authored export: {converted.opaque_calls}")
    return converted, _occurrences(deployed, origins, converted, design, recipe)


def _occurrences(deployed, origins, converted, design, recipe):
    """Name each operand by its FX value after checking the actual SSA edge."""
    verified = {op for op, _, _ in source_tiles(converted.module, [design], recipe)}
    nodes = {n.name: n for n in deployed.graph.nodes}
    # Torch preparation can rename a cast or append aliases to a view.
    arguments = {arg.name for arg in converted.arguments}
    prepared = {s["site"]: set(s["decomposed_nodes"]) - arguments for s in converted.original_aten_sites}
    # A reshape, flatten, or pad may prepare multiple nodes. Only its result carries the original site.
    carriers = {}
    for value in set(converted.fx_values.values()):
        sites = [s.data for s in getattr(value.owner, "attributes", {}).get("prov.original_sites", ())]
        if len(sites) == 1:
            carriers.setdefault(sites[0], []).append(value)

    def resolve(name):
        node = nodes[name]
        if (node.target is torch.ops.aten.to.dtype and prepared.get(name) == set()
                and len(node.args) == 2 and not node.kwargs and node.args[0].meta["val"].dtype == node.args[1]):
            return resolve(node.args[0].name)
        if nodes[name].target in (torch.ops.aten.reshape.default, torch.ops.aten.flatten.using_ints,
                                  torch.ops.aten.pad.default):
            values = carriers.get(name, [])
            if (not values and node.target is torch.ops.aten.reshape.default
                    and node.meta["val"].shape == node.args[0].meta["val"].shape):
                return resolve(node.args[0].name)  # a reshape to the same shape leaves no operation
        else:
            values = list({converted.fx_values[n] for n in prepared.get(name, [name]) if n in converted.fx_values})
        _require(len(values) == 1, f"{name}: missing or ambiguous MLIR value")
        return values[0]

    occurrences = {}
    for site, calls in origins.items():
        for name in calls:
            node = nodes[name]
            if node.target is torch.ops.aten.full.default:  # exponent constant checked by lineage
                continue
            if node.target is operator.getitem:
                producer, index = node.args
                result = resolve(name)
                _require(producer.target is torch.ops.atlas.quantize_act.default
                         and result is resolve(producer.name).owner.results[index], "changed MLIR pack result")
                occurrences[name] = dict(site=site, target=str(node.target), operands=[producer.name], index=index)
                continue
            value = resolve(name)
            operands = [n.name for n in torch.utils._pytree.tree_leaves((node.args, node.kwargs))
                        if isinstance(n, torch.fx.Node)]
            if node.target is torch.ops.aten.reshape.default and value is resolve(operands[0]):
                occurrences[name] = dict(site=site, target=str(node.target), operands=operands)
                continue
            if node.target is torch.ops.merlin_contract.tile.default:
                _require(value.owner in verified, "unverified tile")
                verified.remove(value.owner)
            else:
                _require([s.data for s in value.owner.attributes.get("prov.original_sites", ())] == [name],
                         f"{name}: lost MLIR provenance")
            # Walk the data edge through the reshape and the padded im2col gather.
            edge = value.owner
            if node.target in (torch.ops.aten.im2col.default, torch.ops.aten.reshape.default):
                operation = converted.fx_operations[edge]
                while edge.operands and converted.fx_operations.get(edge.operands[0].owner) == operation:
                    edge = edge.operands[0].owner
            _require(tuple(edge.operands[:len(operands)]) == tuple(resolve(n) for n in operands),
                     f"{name}: changed MLIR operands")
            occurrences[name] = dict(site=site, target=str(node.target), operands=operands)
    _require(not verified, "unclaimed tile")
    return occurrences


def _hardware_outputs(bundle, case, target, units, sealed=None):
    # Replay the unchanged FX first. Its saved outputs precede the approved
    # truncating bias and sign clamp, so compare the authored graph to the
    # independent hardware replay of the same sealed inputs.
    producer = Path(__file__).parents[1] / "atlas_mlir/exactness/goldens.py"
    if sealed:
        shutil.copytree(sealed, target)
    else:
        choices = [arg for site, unit in units.items() for arg in ("--unit", f"{site}={unit}")]
        subprocess.run([sys.executable, producer, bundle.fx_dir, target, *choices], check=True,
                       env={**os.environ, "ATLAS_TORCHAO_ROOT": str(source_root())})
    seal = json.loads((target / "seal.json").read_text())
    path = target / "goldens.safetensors"
    _require(seal["producer_sha256"] == sha256_file(producer) and seal["goldens_sha256"] == sha256_file(path),
             "hardware golden seal differs")
    # The capture checked the atlas-torchao files against SOURCES when it loaded them.
    _require(seal["hardware_sources"] == SOURCES and seal["torch"] == torch.__version__,
             "hardware golden seal has another reference")
    _require(seal["source_sha256"] == {name: bundle.inventory[f"fx/{name}"]["sha256"] for name in (
        "model.pt2", "fixtures.safetensors", "parity.json", "policy.json")}, "hardware golden seal has another export")
    _require(seal["units"] == units, "hardware fixture units differ")
    record = seal["cases"][case.index]
    _require(record["inputs"] == {t.name: t.sha256() for t in case.inputs}, "hardware fixture inputs differ")
    tensors = load_file(path)
    return [_bytes(tensors[t.name]) for t in case.outputs]


def _input_panels(model, inputs, tiled):
    """Expose zero-padded live panels in row-major order up to PACK."""
    if len(inputs) != 1 or inputs[0].ndim < 2 or tuple(inputs[0].shape) == (32, 32):
        return inputs, None
    arg, = (n for n in model.graph.nodes if n.op == "placeholder")
    if arg not in tiled:
        return inputs, None
    shape = tuple(inputs[0].shape)
    parts = panels(inputs[0])
    with model.graph.inserting_before(arg):
        ports = tuple(model.graph.placeholder(f"{arg.name}_k{i}") for i in range(len(parts)))
    for user in list(arg.users):
        if user.target != "_guards_fn":
            user.update_arg(0, ports)
        else:
            with model.graph.inserting_before(user):
                user.replace_input_with(arg, model.graph.call_function(assemble, (ports, shape)))
    model.graph.erase_node(arg)
    model.graph.set_codegen(torch.fx.graph.CodeGen())
    return parts, shape


def _save(model, inputs, saved, tiled=()):
    # The bound panels and restore literals replace both frozen weight operands.
    # Leaving the old get_attrs live exports duplicate, unused inputs to the ABI.
    panelled = set()
    for node in model.graph.nodes:
        if node.op == "call_module" and isinstance(model.get_submodule(node.target), FrozenLinear):
            node.update_arg(2, None)
            node.update_arg(3, None)
            layer = model.get_submodule(node.target)
            # Expose the terminal output panels to Merlin before it verifies the ABI.
            if node in tiled and tuple(node.meta["val"].shape) != (32, 32):
                layer.output_panels = True
                panelled.add(layer.site)
            if hasattr(layer, "bias_0"):
                node.update_arg(4, None)
    model.graph.eliminate_dead_code()
    program = torch.export.export(torch.fx.GraphModule(model, model.graph), inputs)
    # Discharge the fixture's readout guards before placement. Keep the unused pack exponents for lineage.
    with torch.no_grad():
        program.module()(*inputs)

    def keep(node):
        if node.target is torch.ops.aten._assert_async.msg and node.args[1] in (_READOUT, _RESTORE):
            return False
        return node.is_impure() or node.target is torch.ops.aten.full.default

    program.graph.eliminate_dead_code(keep)
    discharge_metadata_checks(program)
    torch.export.save(program, saved)
    return panelled


def _mxu1_outputs(bundle, case):
    # FX fixtures use framework accumulation. Authenticate the hardware replay against the same export.
    root = _member(bundle.root, "hw")
    manifest = _member(root, "fixtures_hw.json")
    seal = _json(manifest)
    path = _member(root, "fixtures_hw_mxu1.safetensors")
    _require(seal["results"]["mxu1"]["ipt_variant"] == "numba"
             and sha256_file(path) == seal["files"][path.name]["sha256"]
             and all(seal["source_files"][key]["sha256"] == bundle.inventory[f"fx/{key}"]["sha256"]
                     for key in ("model.pt2", "fixtures.safetensors")), "inconsistent MXU1 fixture seal")
    golden = _fixtures(_tensors(path))[case.index]
    _require(all((a.shape, a.dtype, a.sha256()) == (b.shape, b.dtype, b.sha256())
                 for a, b in zip(case.inputs, golden.inputs, strict=True)), "MXU1 fixture inputs differ")
    _require([(t.shape, t.dtype) for t in case.outputs] == [(t.shape, t.dtype) for t in golden.outputs],
             "MXU1 fixture output signature differs")
    return golden.outputs, {
        f"hw/{manifest.name}": dict(bytes=manifest.stat().st_size, sha256=sha256_file(manifest)),
        f"hw/{path.name}": seal["files"][path.name],
    }


def restore_windows(output, reasons):
    """Give a finished capture the program in which the host gathers every window, for a placement that refused one."""
    output = Path(output)
    model, manifest, record = output / "bundle/forward/model.mlir", output / "bundle/bundle.json", output / "source.json"
    model.write_bytes((output / WINDOWS).read_bytes())
    bundle = json.loads(manifest.read_text())
    bundle["programs"][0]["files"][model.name] = {"sha256": sha256_file(model), "bytes": model.stat().st_size}
    write_manifest(manifest.parent, bundle)
    write_pretty_json(record, json.loads(record.read_text()) | {
        "refused_gathers": reasons, "bundle_sha256": sha256_file(manifest)})


def capture(oot, design, source, output, *, fixture=0, selected=None, panels=False, sealed=None, onchip=False):
    """Capture one authenticated fixture and record operand identities before placement.

    sealed is the goldens folder of another fixture of this export, whose seal covers every fixture."""
    bundle = load_export(source)
    case = bundle.fixtures[fixture]
    original, inputs = load_saved_program(replace(bundle, fixtures=(case,)))
    discharge_metadata_checks(original)
    original = pure_program(original)
    _require(set(selected or {}) <= set(bundle.metadata["quantized_sites"]), "unknown unit selection site")
    bindings = {}
    model, reports = rewrite(original, quantizer(design, original, bundle, bindings, selected))
    # An export of part of a model keeps the whole model's policy. Bind each weight and product its graph carries.
    # A quantized embedding is a host lookup, so it binds no contraction.
    carried = {name.removeprefix(original._atlas_export_prefix) for name in bundle.metadata["buffer_inventory"]}
    expected = Counter()
    for name in bundle.metadata["quantized_sites"]:
        site = bundle.metadata["policy"]["sites"][name]
        if site["kind"] == "attention":
            products = Counter(b.get("product") for b in bindings.values() if b["site"] == name)
            # A site that is called several times has one pair for each call.
            _require(products == Counter(("qk", "pv") * products["qk"]), "incomplete attention product pair")
            expected[name] = products.total()
        elif site["kind"] != "embedding":
            expected[name] = int(site["weight"]["codes"] in carried)
    calls = sum(n.target in (torch.ops.atlas.qlinear.default, torch.ops.atlas.qconv2d.default,
                             torch.ops.atlas.qk_matmul.default, torch.ops.atlas.pv_matmul.default)
                for n in original.graph.nodes)
    _require(len(bindings) == calls > 0 and Counter(b["site"] for b in bindings.values()) == expected,
             "missing or duplicated contraction policy site")
    units = {b["site"]: b["unit"] for b in bindings.values()}
    recipe = _recipe(design, units.values())
    check_recipe(oot, design, recipe, units.values())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # The hardware replay reads nothing that the capture writes, so it runs beside the rest of the capture.
    golden = ThreadPoolExecutor(1).submit(_hardware_outputs, bundle, case, output / "goldens", units, sealed)
    saved = output / "deployed.pt2"
    tiled = _panel_paths(model)
    split, kept, spelled = _host_panels(model, tiled, design.sha256)
    exported, (inputs, layout) = inputs, _input_panels(model, inputs, tiled)
    panelled = _save(model, inputs, saved, tiled)
    deployed = torch.export.load(saved)
    origins = lineage(original, deployed, reports, bindings, design, ports=layout is not None, panelled=panelled,
                      split=split, kept=kept, spelled=spelled)
    from .window_panels import check_sites, panelize
    joined = {}
    if panels:
        joined = panelize(deployed, origins, case.outputs[0].shape if panelled else None)
        torch.export.save(deployed, saved)
    hw, graph = hardware(), original.module()
    export = replay(hw, graph, select_units(hw, graph, bundle.metadata["fx_policy"], units))
    placed = _Reference(deployed.module(), garbage_collect_values=False)
    export.garbage_collect_values = False
    with torch.no_grad():
        export.run(*exported)
        outputs = torch.utils._pytree.tree_leaves(placed.run(*inputs))
    last = last_steps(export.env)
    expected = golden.result()
    shapes = [tuple(t.shape) for t in case.outputs]
    logical = [assemble(outputs, shapes[0])] if panelled else outputs
    wrong = check_sites(export, placed, origins, joined)
    _require(not wrong and [_bytes(value) for value in logical] == expected,
             f"fixture {fixture}: authored output differs from sealed reference (source sites {wrong})")
    # A convolution requires atlas-torchao's separate MXU1 replay. Any other export is compared when it has one.
    # That replay rounds the vector rows as the export does, and so does the seal's second digest of each output.
    conv = any(n.target is torch.ops.atlas.qconv2d.default for n in original.graph.nodes)
    if set(units.values()) != {"mxu1"}:
        compared = "other unit"
    elif not conv and "hw/fixtures_hw.json" not in bundle.inventory:
        compared = "no file"
    else:
        compared = "equal"
    evidence = {}
    if compared == "equal":
        reference, evidence = _mxu1_outputs(bundle, case)
        record = json.loads((output / "goldens/seal.json").read_text())["cases"][case.index]
        _require(record["outputs_with_exported_rounding"] == {t.name: t.sha256() for t in reference},
                 "inconsistent MXU1 fixture replay")
    from . import row_capture

    rules = {**row_capture.decompositions(design), **vector_capture.decompositions(design), "aten.mul.Tensor": _multiply}
    # Unchanged host spans are verified separately from authored and window operations.
    checked = {r["site"] for r in reports} | {n.name for n in original.graph.nodes if n.target in _WINDOWS}
    device = {site: calls for site, calls in origins.items() if site in checked}
    converted, occurrences = convert_checked(deployed, inputs, device, design, rules, recipe=recipe)
    row_programs = row_capture.expand_rows(converted, design)
    # On chip all images and the host share one small memory, and gathered tiles would take room there.
    if gathers := 0 if onchip else pack_before_windows(converted.module, virtual_gather.limits(design)):
        (output / WINDOWS).write_text(converted.mlir_text)
        converted.mlir_text = module_to_text(converted.module)
    root = output / "bundle"
    entry = write_program(root / "forward", mlir_text=converted.mlir_text, arguments=converted.arguments,
                          outputs=outputs)
    path = root / "recipe.json"
    write_pretty_json(path, recipe)
    manifest = write_manifest(root, {
        "format": "as_authored", "workload": {"name": "frozen"},
        "programs": [{"name": "forward", "dir": "forward", "census": {"integer_contractions": 0}, **entry}],
        "quantization": {"recipe": {"path": path.name, "schema": recipe["schema"], "sha256": sha256_file(path)}},
    })
    check_recipe(oot, design, (hooks.recipe_of(root) or {}).get("recipe"), units.values())
    write_pretty_json(output / "source.json", {
        "fixture": fixture, "source_files": bundle.inventory | evidence, "deployed_sha256": sha256_file(saved),
        "golden_seal_sha256": sha256_file(output / "goldens/seal.json"), "mxu1_replay": compared,
        "bundle_sha256": sha256_file(manifest), "outputs": deployed.graph_signature.user_outputs,
        "reports": reports, "bindings": bindings, "lineage": origins, "occurrences": occurrences,
        # The run refuses a step outside 0 to this one, by the index of its input. Atlas has no measured sine for it.
        "last_steps": [last.get(node.name) for node in graph.graph.nodes if node.op == "placeholder"],
        "host_operations": _host_operations(original, reports), "row_programs": row_programs, "gathers": gathers,
        # Live ports carry row-major 32 by 32 panels of these logical tensors (see panels and assemble).
        "panels": {"input": layout and list(layout), "output": list(shapes[0]) if panelled else None},
    })
    return root
