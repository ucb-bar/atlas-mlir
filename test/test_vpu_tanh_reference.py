"""Finite VTANH arithmetic and generated native-rule checks."""

import gzip
import hashlib
import importlib.metadata
import json
import os
import struct
import unittest
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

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

    @unittest.skipUnless(os.environ.get("ATLAS_RUN_NPU_MODEL") == "1", "enable the pinned model table")
    def test_all_finite_codes_match_the_selected_model_rtl_table(self):
        from npu_model.configs import rtl_math

        origin = json.loads(importlib.metadata.distribution("npu-model").read_text("direct_url.json"))
        self.assertIn("337e9f249f938a1dff007ddf8a763e5cd4b3aa2b", origin["url"])
        data = gzip.decompress((Path(rtl_math.__file__).with_name("data") / "tanh.bin.gz").read_bytes())
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "b3aa936ac8b5591f3cf38ded8b7d383b9c6729a3ab304d0b53f029af55accbc6")
        expected = struct.unpack("<65536H", data)
        codes = tuple(code for code in range(65536) if (code >> 7) & 255 != 255)
        self.assertEqual(len(codes), 65280)
        self.assertEqual(tuple(vtanh_bf16_bits(code) for code in codes), tuple(expected[code] for code in codes))
