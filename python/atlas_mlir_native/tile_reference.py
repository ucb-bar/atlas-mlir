"""Independent PyTorch reference for Atlas MXU0."""

import torch


def ordered_fp8_tile(lhs, rhs, seed=None):
    """Use exact FP32 FP8 products and round each ordered sum to BF16."""
    if any(x.dtype != torch.float8_e4m3fn or x.shape != (32, 32) for x in (lhs, rhs)):
        raise ValueError("MXU0 expects two physical 32x32 E4M3FN panels")
    left, right = lhs.float(), rhs.float()
    for panel in (left, right):
        if not panel.isfinite().all():
            raise ValueError("MXU0 requires finite E4M3FN operands")
        panel.masked_fill_(panel.abs() < torch.finfo(lhs.dtype).smallest_normal, 0)
    if seed is None:
        acc = lhs.new_zeros((32, 32), dtype=torch.bfloat16)
    else:
        if seed.dtype != torch.bfloat16 or seed.shape != (32, 32):
            raise ValueError("MXU0 continuation expects a 32x32 BF16 seed")
        if not (seed.isfinite() & ((seed == 0) | (seed.abs() >= torch.finfo(seed.dtype).smallest_normal))).all():
            raise ValueError("MXU0 requires finite normal BF16 seeds or signed zero")
        acc = seed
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
