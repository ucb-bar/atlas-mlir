"""All finite BF16 words × all E8M0 bytes against penguin-perfmodel's rtl-math (ATLAS_PENGUIN_ROOT).

ATLAS_PACK_EXACTNESS_RECEIPT optionally records converter hashes and evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import unittest


def pack_oracle(bits: int, scale: int) -> int:
    """Independent native PACK: nearest-even; flush BF16/E4M3 subnormals.

    Scale 255 aliases the saturated shift at 254; NaNs flush and infinities saturate.
    """
    exponent, fraction = (bits >> 7) & 255, bits & 127
    if exponent == 0 or (exponent == 255 and fraction):
        return 0
    sign = (bits >> 8) & 128
    if exponent == 255:
        return sign | 126
    retained, remainder = divmod(128 + fraction, 16)
    retained += remainder > 8 or (remainder == 8 and retained % 2)
    power = exponent - min(scale, 254)
    if retained == 16:
        power += 1
        retained = 8
    if power < -6:
        return 0
    return sign | min(126, (power + 7) * 8 + retained - 8)


class ScalarOracleTest(unittest.TestCase):
    def test_selected_native_reference_all_encodings_and_admitted_scales(self):
        from atlas_mlir_native.pack_lane import pack_bf16_lane
        for bits in range(65536):
            self.assertEqual(pack_oracle(bits, 254), pack_oracle(bits, 255))
            for scale in range(122, 129):
                actual, expected = pack_bf16_lane(bits, scale), pack_oracle(bits, scale)
                if actual != expected:
                    self.fail(f"native scalar disagreement: bits=0x{bits:04x}, scale={scale}, "
                              f"selected=0x{actual:02x}, independent=0x{expected:02x}")

        for bits, expected in ((0, 0), (0x8000, 0), (1, 0), (0x807f, 0),
                               (0x7fc0, 0), (0xffc0, 0), (0x3f88, 0x38),
                               (0x3f89, 0x39), (0x3f98, 0x3a),
                               (0x3c77, 0), (0x3c78, 8),
                               (0x43f0, 0x7e), (0xc3f0, 0xfe),
                               (0x7f80, 0x7e), (0xff80, 0xfe)):
            self.assertEqual(pack_oracle(bits, 127), expected, hex(bits))


@unittest.skipUnless(os.environ.get("ATLAS_PENGUIN_ROOT"), "ATLAS_PENGUIN_ROOT is unset")
class ActualModelConverterTest(unittest.TestCase):
    """penguin-perfmodel's rtl-math converters and min/max datapath (penguin_numerics)."""

    def test_every_finite_bf16_word_at_every_scale(self):
        import numpy as np
        import penguin_model
        import penguin_numerics as pn

        words = [bits for bits in range(65536) if bits & 0x7f80 != 0x7f80]
        self.assertEqual(len(words), 65280)
        tensor = np.array(words, dtype=np.uint16)

        def check(actual, expected, scale, name):
            if actual != expected:
                index = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
                self.fail(f"{name}: bits=0x{words[index]:04x}, scale={scale}, "
                          f"actual=0x{actual[index]:02x}, native=0x{expected[index]:02x}")
        began = time.monotonic()
        rows = []
        for scale in range(256):
            expected = bytes(pack_oracle(bits, scale) for bits in words)
            # Both public converters and the actual model min/max datapath.
            check(pn.to_fp8(tensor, scale).tobytes(), expected, scale, "native")
            guarded = tensor
            if scale <= 246:
                cap = (scale + 8) << 7 | 96
                guarded = pn.binary("max", guarded, np.full_like(tensor, cap | 0x8000))
                guarded = pn.binary("min", guarded, np.full_like(tensor, cap))
            inverse = 254 - min(scale, 254)
            actual = pn.to_fp8(guarded, inverse, accumulator=True).tobytes()
            check(actual, expected, scale, "actual clamp/MXU converter")
            rows.append(dict(scale=scale, words=len(words),
                             output_sha256=hashlib.sha256(actual).hexdigest()))
        receipt = dict(status="PASS", finite_bf16_encodings=len(words), scales=256,
                       finite_word_scale_pairs=len(words) * 256,
                       model_comparisons=2 * len(words) * 256,
                       elapsed_seconds=time.monotonic() - began,
                       model="penguin-perfmodel", model_revision=penguin_model.PENGUIN_PIN, converters={}, per_scale=rows)
        receipt["converters"] = {
            Path(path).name: dict(path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
            for path in (pn.__file__, Path(pn.__file__).with_name("penguin_rtl_math") / "lib.rs")}
        if os.environ.get("ATLAS_PACK_EXACTNESS_RECEIPT"):
            Path(os.environ["ATLAS_PACK_EXACTNESS_RECEIPT"]).write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == '__main__':
    unittest.main()
