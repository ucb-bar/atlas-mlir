"""span96 EXP, mask, reciprocal, and normalization arithmetic against penguin-perfmodel's rtl-math.

The row-sum and partial-sum comparisons are in test_span96_model_qualification.py.
"""
import hashlib
import json
import unittest


class Span96PenguinArithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import penguin_numerics
        from atlas_mlir_native.bf16_domains import mul_bf16_finite_bits, vexp_bf16_nonpositive_bits
        from atlas_mlir_native.recip_lane import vrecip_bf16_bits

        cls.np, cls.rtl = np, penguin_numerics
        cls.exp_port = staticmethod(vexp_bf16_nonpositive_bits)
        cls.mul_port = staticmethod(mul_bf16_finite_bits)
        cls.rcp_port = staticmethod(vrecip_bf16_bits)
        cls.shifted = np.array([0, *range(0x8000, 0xc2c1)], dtype=np.uint16)
        cls.exp_expected = penguin_numerics.unary("exp", cls.shifted)
        cls.exps = np.unique(np.concatenate((cls.exp_expected, np.arange(128, dtype=np.uint16))))
        cls.denominators = np.arange(0x3f80, 0x4481, dtype=np.uint16)
        cls.reciprocals = penguin_numerics.unary("rcp", cls.denominators)

    def compare(self, name, expected, actual):
        np = self.np
        expected, actual = (np.asarray(x, dtype=np.uint16).reshape(-1) for x in (expected, actual))
        self.assertEqual(expected.shape, actual.shape, name)
        bad = np.flatnonzero(expected != actual)
        print(name, json.dumps({"cases": int(expected.size), "mismatches": int(bad.size),
                                "expected_sha256": hashlib.sha256(expected.tobytes()).hexdigest()}), flush=True)
        self.assertEqual(int(bad.size), 0, f"{name}: first mismatches {bad[:16].tolist()}")

    def test_exhaustive_exp_and_masks(self):
        self.compare("exp_all_shifted_codes", self.exp_expected, [self.exp_port(int(x)) for x in self.shifted])
        for mask in (0, 0x3f80):
            masks = self.np.full(len(self.exps), mask, dtype=self.np.uint16)
            self.compare("mask_" + hex(mask), self.rtl.binary("mul", self.exps, masks),
                         [self.mul_port(int(x), mask) for x in self.exps])

    def test_all_denominators_and_normalization_cartesian(self):
        self.compare("reciprocal_denominators", self.reciprocals,
                     [self.rcp_port(int(x), wide=True) for x in self.denominators])
        expected, actual = [], []
        for reciprocal in self.np.unique(self.reciprocals):
            rhs = self.np.full(len(self.exps), reciprocal, dtype=self.np.uint16)
            expected.append(self.rtl.binary("mul", self.exps, rhs))
            actual.extend(self.mul_port(int(x), int(reciprocal)) for x in self.exps)
        self.compare("normalization_cartesian", self.np.concatenate(expected), actual)


if __name__ == "__main__":
    unittest.main()
