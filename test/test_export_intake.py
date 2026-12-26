"""Deployment intake binds the export wrapper prefix and admits inputs by declared dtype."""

import pytest

from atlas_mlir.export_intake import admit_input_dtype, wrapper_prefix


def test_unprefixed_and_prefixed_sites_select_one_prefix():
    assert wrapper_prefix(["linear"], {"linear": {}}) == ""
    assert wrapper_prefix(["model.lm_head", "model.model.layers.0.q"], {"lm_head": {}, "model.layers.0.q": {}}) == "model."


@pytest.mark.parametrize("fx_sites,export_sites", [
    ([], {"a": {}}),
    (["x.a", "y.b"], {"a": {}, "b": {}}),
    (["xa"], {"a": {}}),
    (["a.b.c"], {"b.c": {}, "c": {}}),
])
def test_missing_or_ambiguous_prefix_refuses(fx_sites, export_sites):
    with pytest.raises(ValueError, match="one export wrapper prefix"):
        wrapper_prefix(fx_sites, export_sites)


@pytest.mark.parametrize("dtype", ["BF16", "F32", "I64", "BOOL"])
def test_fixture_dtype_is_admitted(dtype):
    admit_input_dtype(dtype)


@pytest.mark.parametrize("dtype", ["F8_E4M3", "F8_E5M2"])
def test_float8_input_refuses_before_capture(dtype):
    with pytest.raises(ValueError, match="float8 fixture input conversion is unqualified"):
        admit_input_dtype(dtype)
