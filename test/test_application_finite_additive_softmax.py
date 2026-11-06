"""The finite π₀.₅ mask needs an explicit conditional diagnostic route."""

from dataclasses import replace

import pytest
import test_application_float_arithmetic as fixtures
from atlas_mlir_native.application import AtlasApplicationAdapter
from atlas_mlir_native.softmax_precision import (
    FINITE_GUARDED_ADDITIVE_MASK_POLICY,
    lower_semantic_softmax,
)
from merlin.semantic_compiler.target_binding import NativeCompilationError
from merlin.tests.ir.test_guarded_additive_softmax_source import additive_graph
from merlin.tests.runtime.test_unary_math_c import policy as math_policy


def policy():
    return {
        **fixtures.policy(),
        "schema": "atlas.diagnostic_application_precision.v20",
        "host_unary_math": math_policy(),
        "finite_guarded_additive_softmax": FINITE_GUARDED_ADDITIVE_MASK_POLICY,
    }


def test_finite_additive_guard_is_one_region_with_checked_mask_admission():
    selected = policy()
    source = replace(
        additive_graph(),
        target_identity=selected["target_identity"],
        lowering_policy="diagnostic",
    )
    adapter = AtlasApplicationAdapter(
        selected, original_source_sha256=selected["source_sha256"]
    )
    (alternative,) = adapter.plan(source).selected
    assert dict(alternative.metadata)["kind"] == "finite_guarded_additive_softmax"
    assert alternative.placement == "accelerator"
    precision = lower_semantic_softmax(source, allow_additive_guarded=True)
    assert precision.source_region.mask == "excluded"
    assert precision.request.nodes[-1].op == "masked_softmax"
    assert any(
        row.get("policy") == FINITE_GUARDED_ADDITIVE_MASK_POLICY
        and row.get("admitted_f32_codes") == ["0x00000000", "0xff333332"]
        and row.get("all_masked_rows") == "rejected_before_region_device_io"
        for row in precision.boundary_conversions
    )
    without = {
        key: value
        for key, value in selected.items()
        if key != "finite_guarded_additive_softmax"
    }
    with pytest.raises(NativeCompilationError, match="no compiled application route"):
        AtlasApplicationAdapter(
            without, original_source_sha256=without["source_sha256"]
        ).plan(source)


def test_unknown_finite_mask_policy_is_rejected():
    selected = {**policy(), "finite_guarded_additive_softmax": "unknown"}
    with pytest.raises(
        NativeCompilationError, match="finite additive mask policy differs"
    ):
        AtlasApplicationAdapter(
            selected, original_source_sha256=selected["source_sha256"]
        )
