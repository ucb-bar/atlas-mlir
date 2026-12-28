"""Independent PyTorch reference for Atlas MXU0."""

import torch


def ordered_fp8_tile(lhs, rhs, seed=None):
    """Use exact FP32 FP8 products and round each ordered sum to BF16.

    The accumulator starts from the BF16 seed or positive zero. A zero product keeps the partial, including
    negative zero, and exact cancellation gives positive zero.
    """
    left, right = lhs.float(), rhs.float()
    shape = (lhs.shape[0], rhs.shape[0])
    if seed is not None and (seed.dtype != torch.bfloat16 or seed.shape != shape):
        raise ValueError("an MXU0 seed is the previous tile's BF16 result")
    acc = lhs.new_zeros(shape, dtype=torch.bfloat16) if seed is None else seed
    for k in range(lhs.shape[1]):
        term = left[:, k:k + 1] * right[:, k:k + 1].T
        acc = torch.where(term == 0, acc, (acc.float() + term).bfloat16())
    return acc
