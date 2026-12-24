"""Verification arithmetic for the Atlas model47 MXU1 integer product tree."""

import numpy as np


def mxu1_cap448_lane(lhs: tuple[int, ...], rhs: tuple[int, ...], seed: int = 0) -> int:
    """E4M3 anchor arithmetic of the functional model, including its BF16 partial.

    Attributed to penguin-perfmodel rtl-math/src/mxu.rs inner_product_dot,
    including its RTL normalization of short sums. This is a verification
    oracle, never an executable compiler or runtime fallback. Each 32-K
    contraction rounds to BF16; the seed participates in anchor selection.
    """
    if len(lhs) != 32 or len(rhs) != 32:
        raise ValueError("MXU1 cap448 lane needs 32 FP8 pairs")
    if type(seed) is not int or not 0 <= seed <= 65535 or (seed != 0 and not 1 <= (seed >> 7 & 255) <= 254):
        raise ValueError("MXU1 seed requires finite normal BF16 or positive zero")
    products = []
    for left, right in zip(lhs, rhs, strict=True):
        for code in (left, right):
            if (type(code) is not int or not 0 <= code <= 255
                    or code != 0 and not (1 <= (code >> 3 & 15) <= 14
                                         or (code >> 3 & 15) == 15 and (code & 7) <= 6)):
                raise ValueError("MXU1 cap448 input is outside positive-zero/finite-normal domain")
        if not left or not right:
            continue
        significand = (8 | (left & 7)) * (8 | (right & 7))
        carry = significand >> 7
        exponent = (left >> 3 & 15) + (right >> 3 & 15) - 14 + carry
        fraction = (significand if carry else significand << 1) & 127
        products.append(((left ^ right) >> 7, exponent, 128 | fraction))
    pe, pm = (seed >> 7) & 255, seed & 127
    anchor = max([exponent for _, exponent, _ in products]
                 + [pe - 127 if seed & 32767 else -1024]) + 7
    total = sum((-1 if sign else 1) * ((sig << 24) >> (anchor - exponent))
                for sign, exponent, sig in products)
    shift = anchor - (pe - 127) - 24
    sig = (128 if pe else 0) | pm
    magnitude = (0 if shift >= 32 or shift < -31 else
                 sig >> shift if shift >= 0 else (sig << -shift) & 0xffffffff)
    total += -magnitude if seed & 32768 else magnitude
    total = ((total + (1 << 31)) & 0xffffffff) - (1 << 31)
    if not total:
        return 0
    sign, magnitude = int(total < 0), abs(total)
    lead = magnitude.bit_length() - 1
    shift = max(0, lead - 7)
    sig, remainder = magnitude >> shift, magnitude & ((1 << shift) - 1)
    sig <<= max(0, 7 - lead)  # the RTL normalizes sums shorter than eight bits
    if shift and (remainder > 1 << (shift - 1)
                  or remainder == 1 << (shift - 1) and sig & 1):
        sig += 1
    if sig >= 256:
        sig >>= 1
        lead += 1
    exponent = lead + anchor - 31 + 127
    return (0 if exponent <= 0 else (sign << 15) | 0x7f7f if exponent >= 255
            else (sign << 15) | (exponent << 7) | (sig & 127))


def mxu1_cap448_tile(lhs, rhs, seeds):
    """Every lane of one tile, equal bit for bit to ``mxu1_cap448_lane(lhs[m], rhs[n], seeds[m][n])``.

    Captures compute their golden words with this form. The tests hold it to the scalar lane, which nothing else calls.
    """
    lhs, rhs, seeds = (np.asarray(value).astype(np.int64) for value in (lhs, rhs, seeds))
    if lhs.ndim != 2 or rhs.ndim != 2 or lhs.shape[1] != 32 or rhs.shape[1] != 32:
        raise ValueError("MXU1 cap448 lane needs 32 FP8 pairs")
    pe, pm = seeds >> 7 & 255, seeds & 127
    if seeds.shape != (len(lhs), len(rhs)) or np.any((seeds != 0) & ((pe < 1) | (pe > 254) | (seeds >> 16 != 0))):
        raise ValueError("MXU1 seed requires finite normal BF16 or positive zero")
    for codes in (lhs, rhs):
        field = codes >> 3 & 15
        if np.any((codes != 0) & ((field == 0) | (field == 15) & (codes & 7 == 7) | (codes >> 8 != 0))):
            raise ValueError("MXU1 cap448 input is outside positive-zero/finite-normal domain")
    a, b = lhs[:, None, :], rhs[None, :, :]
    live = (a != 0) & (b != 0)
    significand = (8 | a & 7) * (8 | b & 7)
    carry = significand >> 7
    exponent = np.where(live, (a >> 3 & 15) + (b >> 3 & 15) - 14 + carry, -1024)
    anchor = np.maximum(exponent.max(axis=2), np.where(seeds & 32767, pe - 127, -1024)) + 7
    # A shift past 63 bits leaves zero, as the unbounded shift of the scalar lane does.
    aligned = (significand << 1 - carry << 24) >> np.minimum(anchor[:, :, None] - exponent, 63)
    total = np.where(live, np.where((a ^ b) >> 7, -aligned, aligned), 0).sum(axis=2)
    shift, sig = anchor - (pe - 127) - 24, np.where(pe, 128, 0) | pm
    magnitude = np.where(shift >= 0, sig >> np.clip(shift, 0, 63), sig << np.clip(-shift, 0, 31) & 0xffffffff)
    magnitude = np.where((shift >= 32) | (shift < -31), 0, magnitude)
    total = total + np.where(seeds & 32768, -magnitude, magnitude)
    total = (total + (1 << 31) & 0xffffffff) - (1 << 31)
    magnitude = np.abs(total)
    lead = np.frexp(magnitude.astype(np.float64))[1].astype(np.int64) - 1
    shift = np.maximum(0, lead - 7)
    sig, remainder, half = magnitude >> shift, magnitude & (1 << shift) - 1, 1 << np.maximum(shift, 1) - 1
    sig = sig << np.clip(7 - lead, 0, 7)
    sig = sig + ((shift > 0) & ((remainder > half) | (remainder == half) & (sig & 1 == 1)))
    lead, sig = lead + (sig >= 256), np.where(sig >= 256, sig >> 1, sig)
    exponent = lead + anchor - 31 + 127
    word = (total < 0) << 15 | np.where(exponent >= 255, 0x7f7f, exponent << 7 | sig & 127)
    return np.where((total == 0) | (exponent <= 0), 0, word).astype(np.uint16)
