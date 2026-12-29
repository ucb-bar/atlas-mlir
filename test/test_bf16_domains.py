"""Nonpositive EXP and finite gradual MUL domains."""
import gzip
import hashlib
import os
from pathlib import Path
import struct
import unittest

class BF16DomainsReferenceTest(unittest.TestCase):
    def test_exp_gradual_underflow_boundaries_and_legacy_refusal(self):
        from atlas_test_fixtures.bf16_domains import vexp_bf16_nonpositive_bits as exp
        from atlas_mlir_native.exp_lane import vexp_bf16_bits as legacy
        for code, expected in ((0xc2ae,0x00b4),(0xc2af,0x006d),(0xc2b0,0x0042),(0xc2b8,1),
                               (0xc2c0,0),(0xc300,0),(0xff80,0),(0,0x3f80),(0x8000,0x3f80),(0x8001,0x3f80)):
            self.assertEqual(exp(code), expected)
        for code in (0x3f80,0x0001,0xc301,0x7f80,0x7fc0,0xffc0,True):
            with self.assertRaises(ValueError):
                exp(code)
        for code in (0xc2af,0xc300,0xff80):
            with self.assertRaises(ValueError):
                legacy(code)

    def test_exp_entire_admitted_domain_matches_pinned_rom_if_available(self):
        from atlas_test_fixtures.bf16_domains import vexp_bf16_nonpositive_bits as exp
        rom = os.environ.get("ATLAS_BF16_EXP_ROM")
        if not rom:
            self.skipTest("set ATLAS_BF16_EXP_ROM for pinned original47 RTL table comparison")
        data = Path(rom).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), "c868283c0118ac478b2acd44af4e10d5c02bcd236d73e188e1c7ce33f112e566")
        expected = struct.unpack("<65536H", gzip.decompress(data))
        codes = (0,0xff80,*range(0x8000,0xc301))
        for code in codes:
            self.assertEqual(exp(code), expected[code], hex(code))

    def test_finite_mul_signed_zero_ties_subnormals_overflow(self):
        from atlas_test_fixtures.bf16_domains import mul_bf16_finite_bits as mul
        self.assertEqual(mul(0x0042,0x4380),0x0404)  # EXP(-88)*256 is normal.
        for a,b,expected in ((1,0x3f00,0),(3,0x3f00,2),(0x8001,0x3f00,0x8000),
                             (0x8000,0x3f80,0x8000),(0x8000,0xbf80,0),
                             (0x0080,0x3f00,0x0040),(0x7f7f,0x4000,0x7f80)):
            self.assertEqual(mul(a,b),expected)
        for code in (0x7f80,0xff80,0x7fc0,0xffc0,True,-1,65536):
            with self.assertRaises(ValueError):
                mul(code,0x3f80)

if __name__ == "__main__":
    unittest.main()
