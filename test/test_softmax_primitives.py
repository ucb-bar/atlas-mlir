"""Independent reciprocal lane domain checks."""
from decimal import Decimal, ROUND_HALF_UP, localcontext
import unittest


def _reciprocal(code):
    # Independent Decimal transcription of the selected RcpLUT declaration,
    # including Math.round before BF16 truncation. Not real-reciprocal RNE.
    with localcontext() as context:
        context.prec = 80
        value = Decimal(128 * 65536) / Decimal(128 + (code & 127))
        fixed = int(value.to_integral_value(rounding=ROUND_HALF_UP))
    high = fixed.bit_length() - 1
    return ((254 + high - 16 - (code >> 7)) << 7) | ((fixed >> (high - 7)) & 127)


class SoftmaxPrimitivesTest(unittest.TestCase):
    def test_old_reciprocal_range_is_preserved(self):
        from atlas_mlir_native.recip_lane import vrecip_bf16_bits

        with self.assertRaises(ValueError):
            vrecip_bf16_bits(0x4280)
        self.assertEqual(vrecip_bf16_bits(0x4280, wide=True), 0x3C80)
