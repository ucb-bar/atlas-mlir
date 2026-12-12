"""The vector preflight's sufficient domains, checked over every BF16 encoding with penguin-perfmodel's rtl-math.

These are arithmetic oracles only, with no instruction simulation. They need no Merlin, so they run by default.
"""
import unittest


class VectorPreflightDomainTest(unittest.TestCase):
    def test_every_input_encoding_has_exact_stronger_domain(self):
        import numpy as np
        import penguin_numerics as rtl
        # Arithmetic oracle only (penguin-perfmodel rtl-math): no instruction simulation. Ordered-bit
        # extrema preserve these bounds for every arrangement of lanes/operands.
        raw = np.arange(65536, dtype=np.int64)
        values = raw.astype(np.uint16)
        absolute = rtl.binary('max', values, rtl.binary('mul', values, np.full_like(values, 0xBF80)))  # -1.0
        bits = absolute.astype(np.int64)
        actual = (bits >= 0x2f80) & (bits <= 0x4f80)
        expected = ((raw & 32767) >= 0x2f80) & ((raw & 32767) <= 0x4f80)
        self.assertTrue(np.array_equal(actual, expected))
        self.assertEqual(int(actual.sum()), 16386)
        # The same ordered absolute value admits every non-NaN encoding for
        # exact widening, including signed zeros, subnormals and infinities.
        self.assertTrue(np.array_equal(bits <= 0x7f80, (raw & 32767) <= 0x7f80))

    def test_zero_probe_distinguishes_every_bf16_encoding(self):
        import numpy as np
        import penguin_numerics as rtl

        raw = np.arange(65536, dtype=np.int64)
        values = raw.astype(np.uint16)
        full = lambda code: np.full_like(values, code)
        magnitude = rtl.binary('max', values, rtl.binary('mul', values, full(0xBF80)))  # -1.0
        scaled = rtl.binary('mul', rtl.binary('min', magnitude, full(0x2F80)), full(0x4F80))  # 2**-32, 2**32
        probe = rtl.binary('mul', scaled, rtl.binary('sub', full(0x3F80), scaled))  # 1.0
        probe_bits = probe.astype(np.int64)
        magnitude_bits = magnitude.astype(np.int64)
        admitted = (probe_bits == 0) & (magnitude_bits <= 0x4f80)
        original = raw & 32767
        expected = (original == 0) | ((original >= 0x2f80) & (original <= 0x4f80))
        self.assertTrue(np.array_equal(admitted, expected))
        self.assertEqual(int(admitted.sum()), 16388)
        # Includes the smallest subnormal: scaling makes every small nonzero
        # input's probe normal, preventing silent acceptance after underflow.
        small = (original > 0) & (original < 0x2f80)
        self.assertGreaterEqual(int(probe_bits[small].min()), 128)


if __name__ == "__main__":
    unittest.main()
