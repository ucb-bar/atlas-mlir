import numpy as np

EXPONENT_MIN, EXPONENT_MAX = -133, 127


def check_exponents(exponent):
    if np.any((exponent < EXPONENT_MIN) | (exponent > EXPONENT_MAX)):
        raise ValueError(f"authored contraction requires exponent sums in [{EXPONENT_MIN}, {EXPONENT_MAX}]")


def check_bias(bias):
    if np.any((bias & 0x7fff) >= 0x7f80):
        raise ValueError("authored contraction requires finite BF16 bias")


def check_result(result, bias=0):
    magnitude = result & 0x7fff
    # Host RNE can carry the chopped maximum finite word into infinity.
    ambiguous = ((magnitude == 0x7f7f) & ((bias & 0x7fff) >= 0x7b00)
                 & (((result ^ bias) & 0x8000) == 0))
    if np.any((magnitude >= 0x7f80) | ambiguous):
        raise ValueError("authored contraction readout is outside the finite, host-compatible BF16 domain")
