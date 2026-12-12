"""Placed VPU sequence rows against the host route or the pinned chip profile.

Unary rows run every admitted BF16 word. Binary rows run the admitted pairs of 1,048,576 seeded word pairs, of every word
with +0.0 and -0.0 on either side, and of every word with its negation. Every word whose device and host bits differ is
counted. A finite one must be within the row's (ulp, absolute) bound, and one that differs only at zero (a signed zero,
0 ulp) must be a word the row declares.

Chip-exact digests come from atlas-torchao eea3fae with pi0-quant 8bc0f6a, smolVLA-quant 3373632, and torch 2.10.0+cpu.
Run tools/vpu_chip_digests.py with that checkout to regenerate them. The chip profile runs the tanh form for GELU with
approximate none or tanh, so gelu_none and gelu_tanh share one sequence and digest.
"""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from atlas_mlir_native.families import FAMILIES
from atlas_mlir_native.reference_eval import host
from atlas_mlir_native.reference_eval import placed_device as placed
from atlas_mlir_native.reference_eval.evaluator import Tensor

# Typed casts execute and check their emitted images in test_authored_casts.
PLACED = [row for row in FAMILIES if row.lowered and not row.cast]
BOUNDED = [row for row in PLACED if row.bound]
CHIP_ADMITTED = {
    "tanh": 65280,
    "sqrt": 65280,
    "reciprocal": 64518,
    "rsqrt": 65024,
    "exp": 49515,
    "exp2": 49385,
    "log2": 65024,
    "log": 65024,
    "sin": 65280,
    "cos": 65280,
    "neg": 65026,
    "pow2": 48896,
    "pow3": 43416,
    "pow_half": 65280,
    "pow_neg1": 64518,
    "pow_neg_half": 65024,
    "gelu_none": 64774,
    "gelu_tanh": 64774,
    "sigmoid": 65277,
    "silu": 64773,
}
MUTATIONS = {
    "relu": (("y", "add", ("x", 0)),),
    "add": (("y", "sub", ("x", "w")),),
    "sub": (("y", "add", ("x", "w")),),
    "min": (("y", "max", ("x", "w")),),
    "max": (("y", "min", ("x", "w")),),
    "mul": (("y", "add", ("x", "w")),),
}
# Guarded domain: each operand is zero or has magnitude in [2**-63, 2**63], and the result is finite normal or zero.
ADMITTED = {"relu": 32260, "add": 414884, "sub": 414884, "min": 414884, "max": 414884, "mul": 414884}
DIFFER = {"relu": 1, "add": 41322, "sub": 41350, "min": 3, "max": 3, "mul": 0}


def ordered(bits):
    bits = bits.astype(np.int32)
    return np.where(bits & 0x8000, -(bits & 0x7fff), bits)


def compare(words, device_bits, host_bits):
    """Bit differences of two BF16 word arrays: counts, max ulp and absolute error, and the signed zeros as a set."""
    as_float = lambda bits: (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    a, b = as_float(device_bits), as_float(host_bits)
    finite = np.isfinite(a) & np.isfinite(b)
    differ = device_bits != host_bits
    zero = differ & ((device_bits & 0x7fff) == 0) & ((host_bits & 0x7fff) == 0)
    return dict(differ=int(np.count_nonzero(differ)), ulp=int(np.abs(ordered(device_bits) - ordered(host_bits))[finite].max(initial=0)),
                error=float(np.abs(a - b)[finite].max(initial=0.0)), flips=int(np.count_nonzero(finite & (a * b < 0))),
                nonfinite=int(np.count_nonzero(~finite & differ)),
                zeros={(tuple(int(v) for v in words[i]), int(host_bits[i]), int(device_bits[i])) for i in np.flatnonzero(zero)})


def sweep(rtl, admitted, row, sequence):
    every = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    if len(row.inputs) == 1:
        words = every[:, None]
    else:
        zeros = np.repeat(np.array([0, 0x8000], np.uint16), 65536)
        words = np.concatenate([np.random.default_rng(20261209).integers(0, 65536, (1 << 20, 2), dtype=np.uint32).astype(np.uint16),
                                np.stack([zeros, np.tile(every, 2)], 1), np.stack([np.tile(every, 2), zeros], 1),
                                np.stack([every, every ^ 0x8000], 1)])
        words = words[placed._domain(words).all(axis=1)]  # the operand guard first, so the bisection stays shallow
    implementation = replace(row, sequence=sequence)
    words = admitted(lambda w: placed.evaluate_sequence(rtl, implementation, list(w.T)), words)
    got = placed.evaluate_sequence(rtl, implementation, list(words.T))
    kwargs = {name: value for name, value, _ in row.kwargs}
    expected = host.call(row.source, [Tensor(column, "bf16") for column in words.T], kwargs, {}).raw
    return len(words), compare(words, got, expected)


def within(row, found):
    return (found["flips"], found["nonfinite"]) == (0, 0) and found["ulp"] <= row.bound[0] and found["error"] <= row.bound[1] \
        and found["zeros"] == set(row.declared)


@pytest.mark.parametrize("row", BOUNDED, ids=lambda row: row.name)
def test_row_differs_from_the_host_route_only_within_its_bound_and_declared_words(rtl, admitted, row):
    count, found = sweep(rtl, admitted, row, row.sequence)
    assert count == ADMITTED[row.name] > 0
    assert found["differ"] == DIFFER[row.name], found["differ"]
    assert within(row, found), found


@pytest.mark.parametrize("row", BOUNDED, ids=lambda row: row.name)
def test_seeded_mutation_fails_the_sweep(rtl, admitted, row):
    assert not within(row, sweep(rtl, admitted, row, MUTATIONS[row.name])[1])


@pytest.mark.parametrize("row", PLACED, ids=lambda row: row.name)
def test_every_placed_row_has_a_host_bound_or_arithmetic_digest(rtl, penguin_rules, row):
    if row.bound:
        assert len(row.bound) == 2 and row.name in MUTATIONS and row.name in DIFFER
        assert not row.arithmetic_sha256
        return

    assert row.inputs == ("x",)
    words = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    result = placed.evaluate_sequence(rtl, row, [words], guarded=False)
    assert sha256(result.astype("<u2").tobytes()).hexdigest() == row.arithmetic_sha256

    kwargs = {name: value for name, value, _ in row.kwargs}
    finite = (words & 0x7fff) < 0x7f80
    magnitude = result & 0x7fff
    admitted = finite & ((magnitude == 0) | ((magnitude >= 0x80) & (magnitude < 0x7f80)))
    assert np.count_nonzero(admitted) == CHIP_ADMITTED[row.name]
    rules = {**penguin_rules, "source_family": row.name, "source_operand_maps": ((0,),)}
    literals = [value for _, value in row.literals]
    actual = placed.call(row.source, [Tensor(words, "bf16"), *literals], kwargs, rules)
    np.testing.assert_array_equal(actual.raw, result)


def test_erf_and_tanh_gelu_share_the_chip_profile():
    rows = {row.name: row for row in PLACED}
    assert rows["gelu_none"].sequence == rows["gelu_tanh"].sequence
    assert rows["gelu_none"].arithmetic_sha256 == rows["gelu_tanh"].arithmetic_sha256
