"""Execute the pinned source-profile product on real tile images and restore its scale."""

import hashlib

import torch


def tensor_sha(value):
    data = value.detach().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


class DeviceContractions:
    """Atlas exporter backend accepting raw FP8 codes and per-operand scale exponents."""
    native_fp8 = True

    def __init__(self, executor):
        self.executor = executor
        self.calls = []

    def linear(self, x_q, s_x, w_q, s_w, dtype, site, role="linear"):
        from atlas_mlir_native.mxu1_capture import _restore

        x = x_q.reshape(-1, x_q.shape[-1]).contiguous()
        w = w_q.contiguous()
        sx, sw = int(s_x.item()), int(s_w.item())
        if x.dtype != torch.uint8 or w.dtype != torch.uint8 or not (-127 <= sx <= 127 and -127 <= sw <= 127
                and -133 <= sx + sw <= 127):
            raise ValueError("operand or exponent outside the model47 contract")
        raw = self.executor.contract(x, w)
        if raw.dtype != torch.bfloat16 or raw.shape != (len(x), len(w)):
            raise ValueError("device returned a different dtype or output extent")
        restored = torch.from_numpy(_restore(raw, sx + sw)).view(torch.bfloat16).to(dtype)
        self.calls.append({"site": site, "role": role, "m": len(x), "k": x.shape[1], "n": len(w),
                           "scale_exponents": [sx, sw], "lhs_fp8_sha256": tensor_sha(x),
                           "rhs_fp8_sha256": tensor_sha(w), "raw_bf16_sha256": tensor_sha(raw)})
        return restored.reshape(*x_q.shape[:-1], len(w))
