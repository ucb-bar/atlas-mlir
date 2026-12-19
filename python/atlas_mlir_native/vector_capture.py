"""Torch capture rules for the exact Atlas unary tile operations."""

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


@torch.library.custom_op("atlas_contract::pack_fp8", mutates_args=())
def pack_fp8(value: torch.Tensor, scale_code: int) -> torch.Tensor:
    if value.device.type != "cpu" or value.dtype != torch.bfloat16:
        raise ValueError("Atlas reference pack expects a CPU BF16 tile")
    bits = value.detach().contiguous().view(torch.uint16).numpy()
    codes = np.fromiter((pack_bf16_lane(int(word), scale_code) for word in bits.flat),
                        dtype=np.uint8, count=bits.size)
    return torch.from_numpy(codes.reshape(bits.shape)).view(torch.float8_e4m3fn)


@pack_fp8.register_fake
def _pack_fake(value, scale_code):
    return torch.empty_like(value, dtype=torch.float8_e4m3fn)


def decompositions():
    from m2m.ir.decompositions import DecompResult

    from merlin.compiler.interface.unary import emit

    def lower(operation, operands, metadata, _):
        source, = operands
        scale = None
        if operation == "scaled_e4m3_rne":
            args = metadata["_fx_args"]
            scale = args[1] if len(args) > 1 else metadata["_fx_kwargs"]["scale_code"]
        init, body = emit(source, operation, scale_code=scale)
        return DecompResult(ops=[init, body], result=body.results[0], pattern_hint="unary_lane")

    return {
        "atlas_contract.relu_bf16.default": partial(lower, "clear_negative_bf16"),
        "atlas_contract.pack_fp8.default": partial(lower, "scaled_e4m3_rne"),
    }
