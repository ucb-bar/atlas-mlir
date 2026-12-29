"""Authored BF16 packing at the exact rounding boundaries."""
import numpy as np

from atlas_mlir_native.static_quantize import pack_bf16


def test_authored_bf16_pack_witnesses():
    # Two halfway cases choose the even significand; a carry can lift an
    # underflowing value into minimum normal before the flush decision.
    raw = np.array([0x3f88, 0x3f98, 0x3c78, 0x3c77, 0x43e0, 0x43f0,
                    0xc3f0, 0x7f80, 0xff80, 0x7fc0, 0x8000, 0x0001], np.uint16)
    np.testing.assert_array_equal(pack_bf16(raw, 0),
                                 [0x38, 0x3a, 8, 0, 0x7e, 0x7e,
                                  0xfe, 0x7e, 0xfe, 0, 0, 0])
    # Only the encoding shift clamps. This API returns codes; it does not
    # rewrite the authored exponent attached to them by the source op.
    np.testing.assert_array_equal(pack_bf16(np.array([0x7f00], np.uint16), 128), [0x38])
    np.testing.assert_array_equal(pack_bf16(np.array([0x0080], np.uint16), -128), [0x40])
