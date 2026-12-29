"""Finite VTANH arithmetic and lookup table checks."""

import os
import unittest
from decimal import ROUND_HALF_UP, Decimal, localcontext

from atlas_test_fixtures.tanh_lane import TANH_LUT_Q1_16, vtanh_bf16_bits


class TanhReferenceTest(unittest.TestCase):
    def test_lut_is_high_precision_positive_tanh_rounded_to_q16(self):
        with localcontext() as context:
            context.prec = 80
            expected = []
            for index in range(32):
                exponential = (Decimal(index) / 4).exp()
                value = (exponential - 1) / (exponential + 1)
                expected.append(int((value * 65536).quantize(Decimal(1), rounding=ROUND_HALF_UP)))
        self.assertEqual(tuple(expected), TANH_LUT_Q1_16)

    def test_zero_fixed_point_threshold_saturation_and_rejections(self):
        self.assertEqual(vtanh_bf16_bits(0), 0)
        self.assertEqual(vtanh_bf16_bits(0x8000), 0x8000)
        self.assertEqual(vtanh_bf16_bits(0x377F), 0)
        self.assertEqual(vtanh_bf16_bits(0x3780), 0)  # First Q16 bin still interpolates to zero.
        for code in (1, 127, 128, 0x3C3F, 0x3F80, 0x4080, 0x7F7F):
            self.assertEqual(vtanh_bf16_bits(code | 0x8000), vtanh_bf16_bits(code) | 0x8000)
        self.assertEqual(vtanh_bf16_bits(0x4080), 0x3F80)
        for code in (-1, 65536, 0x7F80, 0x7FC1, 0xFFFF, True):
            with self.subTest(code=code), self.assertRaises(ValueError):
                vtanh_bf16_bits(code)

    def test_all_finite_codes_match_the_selected_model_rtl_table(self):
        """penguin-perfmodel's rtl-math C ABI (penguin_numerics.unary) over every finite BF16 code."""
        if not os.environ.get("ATLAS_PENGUIN_ROOT"):
            self.skipTest("set ATLAS_PENGUIN_ROOT for penguin-perfmodel rtl-math")
        import numpy as np
        import penguin_numerics

        codes = np.array([code for code in range(65536) if (code >> 7) & 255 != 255], dtype=np.uint16)
        self.assertEqual(len(codes), 65280)
        got = penguin_numerics.unary("tanh", codes)
        self.assertEqual(tuple(int(x) for x in got), tuple(vtanh_bf16_bits(int(code)) for code in codes))


if __name__ == "__main__":
    unittest.main()
