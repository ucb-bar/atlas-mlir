"""Exhaustive BF16 pass-through proofs over every 16-bit code."""

from dataclasses import replace

import pytest
from atlas_mlir_native import bf16_passthrough
from atlas_mlir_native.bf16_passthrough import passthrough_proof
from merlin.semantic_compiler.precision_values import FloatBoundarySpec

POINTWISE = FloatBoundarySpec(
    "f32-to-bf16-bounded-pointwise-rne-chop-v1", "bf16", "encode",
    admitted_code_ranges=((0, 0), (8192, 24320), (32768, 32768), (40960, 57088)))


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(bf16_passthrough, "_PROOFS", {})


def test_bounded_pointwise_encode_is_identity_on_admitted_codes():
    proof = passthrough_proof(POINTWISE)
    assert proof.verdict == "exact_with_admission" and proof.passes_raw_codes
    # 0, +-normals with exponent field 16..190 (16129 codes each sign) and -0.
    assert proof.accepted == 1 + 2 * 16129 + 1 and proof.mismatches == 0
    assert proof.accepted + proof.rejected == 65536


def test_unbounded_encode_admits_every_finite_code():
    proof = passthrough_proof(FloatBoundarySpec("finite-rne", "bf16", "encode"))
    assert proof.verdict == "exact_with_admission"
    assert proof.rejected_finite == 0 and proof.rejected == 2 * 128  # +-inf and NaN codes


@pytest.mark.parametrize("change", [{"canonicalize_negative_zero": True}, {"flush_below_normal": True}])
def test_value_changing_encode_requires_an_explicit_transition(change):
    proof = passthrough_proof(replace(POINTWISE, **change))
    assert proof.verdict == "transition_required" and not proof.passes_raw_codes


def test_disagreeing_raw_admission_is_detected(monkeypatch):
    from merlin.compile import c_conversions

    original = c_conversions.render_bf16_codes_c

    def permissive(spec, count, prefix):
        return original(replace(spec, admitted_code_ranges=()), count, prefix)

    monkeypatch.setattr(c_conversions, "render_bf16_codes_c", permissive)
    proof = passthrough_proof(POINTWISE)
    assert proof.verdict == "mismatch" and proof.mismatches == 65536 - 256 - proof.accepted
    assert proof.first_mismatches and not proof.passes_raw_codes
