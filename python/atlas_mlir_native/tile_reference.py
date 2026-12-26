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


def register_tile(recipe, reference):
    from merlin.testgen.workload.tile_references import bind_reference, tile_result

    if reference["kind"] == "atlas_anchored_fp8_bf16":
        from atlas_mlir_native.mxu1_capture import abstract_tile, reference_tile

        return bind_reference(recipe, reference, reference_tile, abstract_tile)
    shape = tuple(reference.get("output_shape", (32, 32)))
    return bind_reference(recipe, reference, ordered_fp8_tile, tile_result(shape, torch.bfloat16))
