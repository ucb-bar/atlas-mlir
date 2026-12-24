"""Torch capture rules for the exact Atlas vector tile operations."""

from functools import partial

import numpy as np
import torch

from .pack_lane import pack_bf16_lane


@torch.library.custom_op("atlas_contract::relu_bf16", mutates_args=())
def relu_bf16(value: torch.Tensor) -> torch.Tensor:
    if value.dtype != torch.bfloat16:
        raise ValueError("Atlas sign-clearing ReLU requires BF16 lanes")
    bits = value.view(torch.int16)
    return torch.where(bits < 0, 0, bits).view(torch.bfloat16)


@relu_bf16.register_fake
def _relu_fake(value):
    return torch.empty_like(value)


def _codes(value, scale_code):
    if value.device.type != "cpu" or value.dtype != torch.bfloat16:
        raise ValueError("Atlas reference pack expects a CPU BF16 tile")
    bits = value.detach().contiguous().view(torch.uint16).numpy()
    codes = np.fromiter((pack_bf16_lane(int(word), scale_code) for word in bits.flat),
                        dtype=np.uint8, count=bits.size)
    return torch.from_numpy(codes.reshape(bits.shape)).view(torch.float8_e4m3fn)


@torch.library.custom_op("atlas_contract::pack_fp8", mutates_args=())
def pack_fp8(value: torch.Tensor, scale_code: int) -> torch.Tensor:
    return _codes(value, scale_code)


@pack_fp8.register_fake
def _pack_fake(value, scale_code):
    return torch.empty_like(value, dtype=torch.float8_e4m3fn)


@torch.library.custom_op("atlas_contract::transpose_fp8", mutates_args=())
def transpose_fp8(codes: torch.Tensor) -> torch.Tensor:
    """Element (j, i) of one E4M3 tile is source (i, j). Every code keeps its byte."""
    if codes.dtype != torch.float8_e4m3fn or codes.shape != (32, 32):
        raise ValueError("expected one E4M3 tile")
    return codes.view(torch.uint8).t().contiguous().view(torch.float8_e4m3fn)


@transpose_fp8.register_fake
def _transpose_fake(codes):
    return torch.empty_like(codes)


def bf16_word(number):
    """Round an FP32 constant to the nearest BF16, as Atlas takes every vector input."""
    bits = int(np.float32(number).view(np.uint32))
    return bits + 0x7fff + (bits >> 16 & 1) >> 16


def _operand(tile, literal):
    if (tile is None) == (literal is None):
        raise ValueError("an Atlas lane takes one second operand")
    return tile if literal is None else torch.tensor(literal, dtype=torch.uint16).view(torch.bfloat16)


ABSENT = -1 << 31


@torch.library.custom_op("atlas_contract::peak_exponent", mutates_args=())
def peak_exponent(value: torch.Tensor, seed: torch.Tensor | None = None, *, offset: int) -> torch.Tensor:
    """Floor of log2 of the largest finite nonzero magnitude of one tile plus an offset, or ABSENT when it has none.

    A seed is the exponent of the tiles before this one, and the result is the larger of the two.
    """
    if value.dtype != torch.bfloat16 or value.shape != (32, 32):
        raise ValueError("expected one BF16 tile")
    if seed is not None and (seed.dtype != torch.int32 or seed.shape != (1, 1)):
        raise ValueError("expected one signed tile exponent as the seed")
    magnitude = value.float().abs()
    peak = torch.where(magnitude.isfinite(), magnitude, 0).max()
    exponent = int(torch.frexp(peak).exponent) - 1 + offset if peak else ABSENT
    return torch.full((1, 1), exponent if seed is None else max(exponent, int(seed)), dtype=torch.int32)


@peak_exponent.register_fake
def _peak_fake(value, seed=None, *, offset):
    return torch.empty((1, 1), dtype=torch.int32)


@torch.library.custom_op("atlas_contract::power_of_two", mutates_args=())
def power_of_two(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Fill one tile with 2 to the sum of two tile exponents, rounded once to BF16. ABSENT counts as 0."""
    if any(cell.dtype != torch.int32 or cell.shape != (1, 1) for cell in (left, right)):
        raise ValueError("expected two signed tile exponents")
    total = int(left * (left != ABSENT) + right * (right != ABSENT))  # an i32 sum, which wraps
    # A sum beyond these limits gives zero or infinity, and a double holds every power between them.
    return torch.full((32, 32), 2.0 ** min(max(total, -252), 254), dtype=torch.float64).to(torch.bfloat16)


@power_of_two.register_fake
def _power_fake(left, right):
    return torch.empty((32, 32), dtype=torch.bfloat16)


@torch.library.custom_op("atlas_contract::pack_scaled", mutates_args=())
def pack_scaled(value: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    if exponent.dtype != torch.int32 or exponent.shape != (1, 1):
        raise ValueError("expected one signed tile exponent")
    return _codes(value, min(max(int(exponent), -127), 127) + 127)


@pack_scaled.register_fake
def _scaled_fake(value, exponent):
    return torch.empty_like(value, dtype=torch.float8_e4m3fn)


@torch.library.custom_op("atlas_contract::bias_bf16", mutates_args=())
def bias_bf16(value: torch.Tensor, bias: torch.Tensor | None, literal: int | None = None) -> torch.Tensor:
    """Add a BF16 tile, a row, or a constant given as its BF16 word."""
    from scripts.tile_flow.hw_fixtures import vadd_trunc

    bias = _operand(bias, literal)
    if value.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
        raise ValueError("Atlas truncating bias requires BF16 lanes")
    bits = vadd_trunc(value.view(torch.uint16).int(), bias.view(torch.uint16).int())
    return bits.short().view(torch.bfloat16)


@bias_bf16.register_fake
def _bias_fake(value, bias, literal=None):
    return torch.empty_like(value)


@torch.library.custom_op("atlas_contract::sub_bf16", mutates_args=())
def sub_bf16(x: torch.Tensor, y: torch.Tensor | None, literal: int | None = None) -> torch.Tensor:
    """Subtract a BF16 tile, or a constant given as its BF16 word, with the truncation of the sum."""
    return bias_bf16(x, -_operand(y, literal))


@sub_bf16.register_fake
def _sub_fake(x, y, literal=None):
    return torch.empty_like(x)


@torch.library.custom_op("atlas_contract::mul_bf16", mutates_args=())
def mul_bf16(x: torch.Tensor, y: torch.Tensor | None, literal: int | None = None) -> torch.Tensor:
    """Multiply by a matching BF16 tile, or by a constant given as its BF16 word."""
    factor = _operand(y, literal)
    if x.dtype != torch.bfloat16 or factor.dtype != x.dtype or y is not None and y.shape != x.shape:
        raise ValueError("Atlas products require matching BF16 lanes")
    product = x * factor
    return product.masked_fill(product.isnan(), torch.nan)  # Atlas gives every NaN as 0x7fc0


@mul_bf16.register_fake
def _mul_fake(x, y, literal=None):
    return torch.empty_like(x)


@torch.library.custom_op("atlas_contract::max_bf16", mutates_args=())
def max_bf16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Keep the larger word of each lane. As the VPU orders them, -0 is below +0 and a NaN lies beyond its infinity."""
    if x.dtype != torch.bfloat16 or y.dtype != x.dtype or x.shape != y.shape:
        raise ValueError("Atlas maximum requires matching BF16 lanes")
    keys = [torch.where(bits < 0, bits ^ 0x7fff, bits) for bits in (x.view(torch.int16), y.view(torch.int16))]
    return torch.where(keys[0] > keys[1], x, y)


@torch.library.custom_op("atlas_contract::min_bf16", mutates_args=())
def min_bf16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Keep the smaller word of each lane, in the order of the maximum."""
    return torch.where(max_bf16(x, y).view(torch.int16) == x.view(torch.int16), y, x)


@max_bf16.register_fake
@min_bf16.register_fake
def _extreme_fake(x, y):
    return torch.empty_like(x)


def decompositions(design):
    from m2m.ir.decompositions import DecompResult

    from merlin.compiler.interface.elementwise import emit_binary
    from merlin.compiler.interface.functions import emit_function
    from merlin.compiler.interface.unary import emit

    def transpose(operands, metadata, _):
        ops = emit(*operands, "transpose_e4m3")
        return DecompResult(ops=[*ops], result=ops[-1].results[0], pattern_hint="unary_lane")

    def function(name, operands, metadata, _, shape=None):
        # The scale of a literal pack is no operand. A peak exponent may read a seed.
        if name == "pack_fp8":
            args = metadata["_fx_args"]
            operands = *operands, args[1] if len(args) > 1 else metadata["_fx_kwargs"]["scale_code"]
        ops = emit_function(design, name, *operands, shape=shape)
        return DecompResult(ops=[*ops], result=ops[-1].results[0], pattern_hint="unary_lane")

    def binary(semantics, hint, operands, metadata, _):
        init, body = emit_binary(design.numerics["elementwise"][semantics], *operands, *metadata["_fx_args"][2:])
        return DecompResult(ops=[init, body], result=body.results[0], pattern_hint=hint)

    return {
        "atlas_contract.mul_bf16.default": partial(binary, "scale", "mul"),
        "atlas_contract.sub_bf16.default": partial(binary, "subtract", "sub"),
        "atlas_contract.bias_bf16.default": partial(binary, "bias", "bias"),
        "atlas_contract.max_bf16.default": partial(binary, "maximum", "max"),
        "atlas_contract.min_bf16.default": partial(binary, "minimum", "min"),
        "atlas_contract.relu_bf16.default": partial(function, "relu"),
        "atlas_contract.pack_fp8.default": partial(function, "pack_fp8"),
        "atlas_contract.peak_exponent.default": partial(function, "peak_exponent"),
        "atlas_contract.pack_scaled.default": partial(function, "pack_scaled"),
        "atlas_contract.power_of_two.default": partial(function, "power_of_two", shape=(32, 32)),
        "atlas_contract.transpose_fp8.default": transpose,
    }
