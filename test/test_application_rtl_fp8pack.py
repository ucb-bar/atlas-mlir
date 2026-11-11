"""Per-contraction Atlas E8M0 selection is source-bound and complete."""

from dataclasses import replace

import pytest
import test_application_float_arithmetic as fixtures
from atlas_mlir_native.application import AtlasApplicationAdapter
from atlas_mlir_native.application_precision import (
    RTL_PACK_CONTRACTION_POLICY,
    prepare_contraction,
)
from merlin.semantic_compiler.target_binding import NativeCompilationError
from merlin.tests.ir.test_contraction_precision import selected
from merlin.tests.runtime.test_unary_math_c import policy as math_policy


def _source_and_policy():
    source, _ = selected()
    old = fixtures.policy()
    source = replace(source, target_identity=old["target_identity"])
    policy = {
        **old,
        "schema": "atlas.diagnostic_application_precision.v22",
        "host_unary_math": math_policy(),
        "contraction": {
            "policy": RTL_PACK_CONTRACTION_POLICY,
            "scale_codes_by_node": {source.outputs[0]: [121, 117]},
        },
    }
    return source, policy


def test_rtl_pack_policy_selects_bf16_e8m0_boundary():
    source, policy = _source_and_policy()
    adapter = AtlasApplicationAdapter(policy, original_source_sha256=policy["source_sha256"])
    (region,) = adapter.plan(source).selected
    assert region.placement == "accelerator"
    precision = prepare_contraction(source, operand_scale_codes=(121, 117))
    assert [item.spec.rtl_fp8pack_scale_code for item in precision.inputs] == [121, 117]
    assert [item.spec.pre_encode_scale_exponent for item in precision.inputs] == [6, 10]
    assert precision.output.spec.post_decode_scale_exponent == -16
    assert precision.request.node("rhs").type.dtype == "fp8_e4m3"
    assert precision.request.node("result").type.dtype == "bf16"


@pytest.mark.parametrize("method", ["compile_region", "export_region"])
def test_selected_codes_reach_both_contraction_paths(monkeypatch, tmp_path, method):
    source, policy = _source_and_policy()
    adapter = AtlasApplicationAdapter(policy, original_source_sha256=policy["source_sha256"])
    (alternative,) = adapter.plan(source).selected

    class ReachedPrecision(Exception):
        pass

    def checked_prepare(region, **selected):
        assert region is source
        assert selected["operand_scale_codes"] == (121, 117)
        assert "operand_scale_exponents" not in selected
        raise ReachedPrecision

    monkeypatch.setattr("atlas_mlir_native.application.prepare_contraction", checked_prepare)
    with pytest.raises(ReachedPrecision):
        if method == "compile_region":
            adapter.compile_region(None, source, alternative, "region_000", tmp_path, tmp_path, None)
        else:
            adapter.export_region(source, alternative, "region_000", tmp_path, tmp_path)


@pytest.mark.parametrize("codes", [{}, {"extra": [121, 117]}, {"wrong": [121, 117]}, {"op": [True, 117]}])
def test_missing_or_extra_e8m0_site_fails_closed(codes):
    source, policy = _source_and_policy()
    policy["contraction"] = {**policy["contraction"], "scale_codes_by_node": codes}
    with pytest.raises((ValueError, NativeCompilationError)):
        AtlasApplicationAdapter(policy, original_source_sha256=policy["source_sha256"]).plan(source)
