"""VCUBE arithmetic and table provenance."""

import os
import unittest
from fractions import Fraction

from atlas_test_fixtures.cube_lane import vcube_bf16_bits


class CubeReferenceTest(unittest.TestCase):
    def test_entire_finite_domain_against_rational_chopping(self):
        for exponent in range(255):
            for fraction in range(128):
                value = Fraction(128 + fraction) * Fraction(2) ** (exponent - 134)
                cube = value ** 3
                power = cube.numerator.bit_length() - cube.denominator.bit_length()
                if cube < Fraction(2) ** power:
                    power -= 1
                expected = (
                    0 if not exponent or power < -126 else 0x7F80 if power > 127
                    else ((power + 127) << 7) | (int(cube / Fraction(2) ** (power - 7)) - 128)
                )
                for sign in (0, 0x8000):
                    self.assertEqual(vcube_bf16_bits(sign | exponent << 7 | fraction), sign | expected)
        # Chopping the cube differs from a sequence of rounded products.
        self.assertEqual(vcube_bf16_bits(0x3F81), 0x3F83)
        for code in (-1, 65536, 0x7F80, 0xFF80, 0x7FC1, True):
            with self.subTest(code=code), self.assertRaises(ValueError):
                vcube_bf16_bits(code)

    def test_all_finite_codes_match_the_pinned_model_table(self):
        """penguin-perfmodel's rtl-math C ABI (penguin_numerics.unary) over every finite BF16 code."""
        if not os.environ.get("ATLAS_PENGUIN_ROOT"):
            self.skipTest("set ATLAS_PENGUIN_ROOT for penguin-perfmodel rtl-math")
        import numpy as np
        import penguin_numerics

        codes = np.array([code for code in range(65536) if (code >> 7) & 255 != 255], dtype=np.uint16)
        self.assertEqual(len(codes), 65280)
        got = penguin_numerics.unary("cube", codes)
        self.assertEqual(tuple(int(x) for x in got), tuple(vcube_bf16_bits(int(code)) for code in codes))
