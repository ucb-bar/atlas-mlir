"""Independent selected-model prototype for exact BF16 power-of-two scaling.

This is a diagnostic prototype, not an emitter or a broader intake policy. The arithmetic is penguin-perfmodel's
rtl-math (penguin_numerics: mul, add, row_sum, column_sum).
"""
import json
from pathlib import Path
import sys

import numpy as np


def normal_codes(low, high):
    return np.array([0, *(sign | ((exponent + 127) << 7) | mantissa
        for sign in (0, 0x8000) for exponent in range(low, high + 1)
        for mantissa in range(128))], dtype=np.int32)


def check_multiplication(pn, codes):
    values = codes.astype(np.uint16)
    comparisons = 0
    for scale in range(-50, 48):
        factor = np.uint16((scale + 127) << 7)  # BF16 2**scale
        actual = pn.binary("mul", values, factor).astype(np.int32)
        expected = np.where(codes == 0, 0, codes + scale * 128)
        assert np.array_equal(actual, expected), scale
        comparisons += codes.size
    return comparisons


def main():
    receipt_path, atlas_root = map(Path, sys.argv[1:])
    sys.path.insert(0, str(atlas_root / 'python/atlas_mlir/exactness'))
    import penguin_model
    import penguin_numerics as pn
    before = penguin_model.penguin_identity()
    assert before['numerics'] == 'rtl'

    # Stage one exhausts every raw significand/sign and both scale extrema.
    # Stage two exhausts the complete larger intermediate exponent range, a
    # superset of every stage-one result, independently for every rhs scale.
    raw = normal_codes(-26, 32)
    intermediate = normal_codes(-76, 79)
    first = check_multiplication(pn, raw)
    second = check_multiplication(pn, intermediate)
    for exponent in range(-26, 33):
        for sx in range(-50, 48):
            for sw in range(-50, 48):
                assert -126 <= exponent + sx + sw <= 126
                assert -133 <= sx + sw <= 127

    scales = np.array([-50 + (row * 7) % 98 for row in range(32)], dtype=np.int32)
    factors = (scales + 127) << 7
    row_source = np.zeros((32, 32), dtype=np.int32)
    row_source[:, 0] = factors
    row_broadcast = np.broadcast_to(pn.row_sum(row_source)[:, None], (32, 32))
    assert np.array_equal(row_broadcast.astype(np.int32), np.broadcast_to(factors[:, None], (32, 32)))

    # A non-row exponent needs only one sparse factor word. Physical
    # col_sum duplicates it into both halves; row_sum adds those two copies.
    for scalar_scale in range(-50, 48):
        sparse = np.zeros((64, 16), dtype=np.int32)
        sparse[0, 0] = (scalar_scale + 126) << 7
        columns = np.broadcast_to(pn.column_sum(sparse)[None, :], (64, 16))
        logical = np.concatenate((columns[:32], columns[32:]), axis=1)
        broadcast = np.broadcast_to(pn.row_sum(logical)[:, None], (32, 32))
        assert np.all(broadcast.astype(np.int32) == ((scalar_scale + 127) << 7))

    # col_sum is a 64x16 physical reduction: register-pair halves are stacked.
    # Two independent sparse broadcasts plus fixed half masks preserve all 32
    # logical column factors. A single broadcast instead merges c and c+16.
    left_source = np.zeros((64, 16), dtype=np.int32)
    right_source = np.zeros((64, 16), dtype=np.int32)
    left_source[0] = factors[:16]
    right_source[32] = factors[16:]
    left = np.broadcast_to(pn.column_sum(left_source)[None, :], (64, 16))
    right = np.broadcast_to(pn.column_sum(right_source)[None, :], (64, 16))
    one = 0x3F80  # BF16 1.0
    left_mask = np.zeros((64, 16), dtype=np.uint16)
    left_mask[:32] = one
    right_mask = np.where(left_mask == one, 0, one).astype(np.uint16)  # 1 - left_mask
    assembled = pn.binary("add", pn.binary("mul", left, left_mask), pn.binary("mul", right, right_mask))
    expected = np.concatenate((np.broadcast_to(factors[:16], (32, 16)), np.broadcast_to(factors[16:], (32, 16))))
    assert np.array_equal(assembled.astype(np.int32), expected)
    naive = np.broadcast_to(pn.column_sum(left_source | right_source)[None, :], (64, 16))
    mismatches = int((naive.astype(np.int32) != expected).sum())
    assert mismatches > 0
    assert before == penguin_model.penguin_identity()
    receipt = dict(
        schema='atlas.power2_restoration_prototype.v1', model_sources=before,
        raw_unbiased_exponents=[-26, 32], individual_scales=[-50, 47],
        intermediate_unbiased_exponents=[-76, 79], final_unbiased_exponents=[-126, 126],
        raw_codes=raw.size, intermediate_codes=intermediate.size,
        first_multiply_exact_cases=first, second_multiply_exact_cases=second,
        proof='All signs/significands and each scale checked against exact integer exponent adjustment. '
              'Stage-two domain contains every stage-one result; all products remain finite normal or +0.',
        row_broadcast_exact_codes=1024, scalar_broadcast_exact_codes=98*1024, two_column_broadcasts_half_mask_exact_codes=1024,
        naive_single_column_broadcast_mismatches=mismatches,
        functional_instruction_cost_measured=False)
    receipt_path.write_text(json.dumps(receipt, indent=2, default=str) + '\n')


if __name__ == '__main__':
    main()
