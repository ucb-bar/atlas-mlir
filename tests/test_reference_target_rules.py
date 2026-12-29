"""Target selection boundaries."""
import pytest
from atlas_mlir_native.reference_eval.target_rules import select_mxu
from atlas_mlir_native.reference_eval import device


def test_already_quantized_route_uses_mxu1_for_every_extent():
    assert [select_mxu(k) for k in (0, 1, 31, 32, 33, 64, 2048)] == [
        "mxu1", "mxu1", "mxu1", "mxu1", "mxu1", "mxu1", "mxu1"]
    for k in (-1, True, 1.5, "32"):
        with pytest.raises(ValueError):
            select_mxu(k)


@pytest.mark.parametrize("k", [1, 32, 33, 64, 2048])
@pytest.mark.parametrize("policy_unit,expected", [(0, "mxu0"), (1, "mxu1"),
                                                   ("mxu0", "mxu0"), ("mxu1", "mxu1")])
def test_tile_route_uses_explicit_policy_independent_of_k(k, policy_unit, expected):
    assert select_mxu(k, route="tile", policy_unit=policy_unit) == expected


def test_route_and_policy_validation():
    with pytest.raises(ValueError, match="explicit policy"):
        select_mxu(64, route="tile")
    with pytest.raises(ValueError, match="unknown compiler route"):
        select_mxu(64, route="unknown")
    for unit in (True, False, -1, 2, 1.0, "MXU1"):
        with pytest.raises(ValueError, match="policy unit"):
            select_mxu(64, route="tile", policy_unit=unit)
    with pytest.raises(ValueError, match="requires MXU1"):
        select_mxu(64, policy_unit=0)
    assert select_mxu(64, route="already-quantized", policy_unit=1) == "mxu1"


def test_device_uses_route_and_explicit_override(monkeypatch):
    monkeypatch.setattr(device, "_authenticate", lambda root: (root, ()))
    monkeypatch.setattr(device, "_qualify", lambda *args: None)
    rules = dict(reference_model_revision=device.MODEL_REVISION[:7], numerics="rtl", k_order="ascending-k32", reference_model_root="unused")
    assert device._rules(rules, contraction=True, k_extent=32) == "mxu1"
    assert device._rules(rules, contraction=True, k_extent=33) == "mxu1"
    assert device._rules(dict(rules, selected_unit="mxu1"), contraction=True, k_extent=33) == "mxu1"
    assert device._rules(dict(rules, contraction_route="tile", policy_unit=0), contraction=True, k_extent=64) == "mxu0"
    with pytest.raises(ValueError, match="explicit policy"):
        device._rules(dict(rules, contraction_route="tile"), contraction=True, k_extent=64)
