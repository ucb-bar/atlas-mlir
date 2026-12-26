"""VCUBE arithmetic, table provenance and native instruction selection."""

import gzip
import hashlib
import importlib.metadata
import json
import os
import struct
import unittest
from fractions import Fraction
from pathlib import Path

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

    @unittest.skipUnless(os.environ.get("ATLAS_RUN_NPU_MODEL") == "1", "enable the pinned model table")
    def test_all_finite_codes_match_the_pinned_model_table(self):
        from npu_model.configs import rtl_math

        origin = json.loads(importlib.metadata.distribution("npu-model").read_text("direct_url.json"))
        self.assertIn("337e9f249f938a1dff007ddf8a763e5cd4b3aa2b", origin["url"])
        data = gzip.decompress((Path(rtl_math.__file__).with_name("data") / "cube.bin.gz").read_bytes())
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "8c1b2ee7b0ff3607f0f8beeea65a102f8dc7c58982fab8090ff291016833625d")
        table = struct.unpack("<65536H", data)
        for code in range(65536):
            if code >> 7 & 255 != 255:
                self.assertEqual(vcube_bf16_bits(code), table[code])
