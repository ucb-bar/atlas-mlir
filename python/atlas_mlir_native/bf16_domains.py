"""Separate BF16 primitive domains for masked nonpositive exponential chains.

These contracts preserve the original normal-only arithmetic profiles. They
name the selected datapaths, rather than mathematical real SUB or EXP.
"""

from fractions import Fraction

from .exp_lane import EXP2_LUT_Q1_16


def _pow2(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def _positive_bf16_rne_gradual(value, fraction=7):
    """Exact positive rounding, including gradual underflow and +zero; fraction=23 rounds to FP32."""
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < _pow2(exponent):
        exponent -= 1
    step = _pow2(max(-126, exponent) - fraction)
    scaled = value / step
    integer, remainder = divmod(scaled.numerator, scaled.denominator)
    integer += int(2 * remainder > scaled.denominator or
                   (2 * remainder == scaled.denominator and integer & 1))
    if exponent < -126:
        return integer  # 1 << fraction is the minimum normal encoding.
    if integer == 2 << fraction:
        integer, exponent = 1 << fraction, exponent + 1
    if exponent > 127:
        return 0xff << fraction
    return ((exponent + 127) << fraction) | (integer - (1 << fraction))


def _nonnegative_f32(bits):
    exponent, fraction = bits >> 23, bits & 0x7fffff
    return (0x800000 + fraction) * _pow2(exponent - 150) if exponent else fraction * _pow2(-149)


def _f32_add_nonnegative(left, right):
    total = _nonnegative_f32(left) + _nonnegative_f32(right)
    return _positive_bf16_rne_gradual(total, 23) if total else 0


def add_bf16_nonnegative_bits(left, right):
    """Nonnegative finite FP32 RNE addition followed by BF16 chop, including subnormals."""
    if any(type(code) is not int or not 0 <= code <= 0x7f7f for code in (left, right)):
        raise ValueError("nonnegative BF16 addition requires finite nonnegative inputs")
    result = _f32_add_nonnegative(left << 16, right << 16) >> 16
    if result >= 0x7f80:
        raise ValueError("nonnegative BF16 addition overflows FP32")
    return result


def row_sum_bf16_nonnegative_bits(row):
    """Adjacent FP32 RNE tree on 32 nonnegative BF16 codes through one, with gradual underflow."""
    if len(row) != 32 or any(type(code) is not int or not 0 <= code <= 0x3f80 for code in row):
        raise ValueError("nonnegative BF16 row sum requires 32 codes from zero through one")
    values = [code << 16 for code in row]
    while len(values) > 1:
        values = [_f32_add_nonnegative(values[i], values[i + 1]) for i in range(0, len(values), 2)]
    return _positive_bf16_rne_gradual(_nonnegative_f32(values[0])) if values[0] else 0


def vexp_bf16_nonpositive_bits(code):
    """Selected Q9.12/LUT EXP on [-128,0] or -Inf, with gradual underflow.

    This separate function does not widen exp_lane.vexp_bf16_bits. No ROM or
    model function is consulted; the Q9.12 path shares its attributed LUT.
    """
    if type(code) is not int or not 0 <= code <= 0xffff:
        raise ValueError("nonpositive VEXP requires a raw BF16 code")
    if code in (0, 0x8000):
        return 0x3f80
    if code == 0xff80:
        return 0
    exponent = (code >> 7) & 255
    if not code & 0x8000 or exponent == 255:
        raise ValueError("nonpositive VEXP requires finite [-128,0] or -Inf")
    magnitude = ((128 + (code & 127)) * _pow2(exponent - 134) if exponent
                 else (code & 127) * _pow2(-133))
    if magnitude > 128:
        raise ValueError("nonpositive VEXP input is below -128")
    q9_12 = -int(magnitude * 4096)
    scaled = (q9_12 * 5909) >> 12
    k, residual = scaled >> 12, scaled & 4095
    address, low = residual >> 7, residual & 127
    lower = EXP2_LUT_Q1_16[address]
    upper = EXP2_LUT_Q1_16[address + 1] if address < 31 else 0x1ffff
    interpolated = lower + (((upper - lower) * low) >> 7)
    return _positive_bf16_rne_gradual(Fraction(interpolated) * _pow2(k - 16))


def mul_bf16_finite_bits(left, right):
    """Exact IEEE BF16 finite-input product, with one nearest-even rounding."""
    values = []
    for code in (left, right):
        if type(code) is not int or not 0 <= code <= 0xffff or (code >> 7) & 255 == 255:
            raise ValueError("finite BF16 multiply rejects infinity and NaN inputs")
        exponent, fraction = (code >> 7) & 255, code & 127
        values.append((128 + fraction) * _pow2(exponent - 134) if exponent else fraction * _pow2(-133))
    sign = (left ^ right) & 0x8000
    exact = values[0] * values[1]
    return sign | (_positive_bf16_rne_gradual(exact) if exact else 0)
