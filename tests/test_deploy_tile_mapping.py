import json
from types import SimpleNamespace

import pytest

from atlas_mlir.deploy import Refusal
from atlas_mlir.deploy_authored import AuthoredStages, _check_contraction_units, tile_mapping


def export(policy):
    return SimpleNamespace(metadata={"policy": policy, "fx_policy": policy})


@pytest.mark.parametrize("mxu, mapping", [("sa", "mxu0_matmul"), ("ipt", "mxu1_matmul")])
def test_the_exported_arithmetic_selects_its_mxu(mxu, mapping):
    source = export({"accumulate": {"mxu": mxu}})
    source.metadata["fx_policy"] = {"accumulate": {"mxu": mxu}, "extra": True}
    assert tile_mapping(source) == mapping


@pytest.mark.parametrize("policy", [None, {}, {"accumulate": None}, {"accumulate": []}, {"accumulate": {}},
                                    {"accumulate": {"mxu": []}}, {"accumulate": {"mxu": "fp32"}}])
def test_an_arithmetic_no_mxu_implements_is_refused(policy):
    with pytest.raises(Refusal, match="accumulate.mxu"):
        tile_mapping(export(policy))


@pytest.mark.parametrize("mxu, other", [("sa", "ipt"), ("ipt", "sa")])
@pytest.mark.parametrize("bad", [None, {}, {"accumulate": None}, {"accumulate": {}}, "opposite"])
@pytest.mark.parametrize("key", ["policy", "fx_policy"])
def test_inconsistent_policies_refused_before_capture(tmp_path, monkeypatch, mxu, other, bad, key):
    from atlas_mlir_native import authored_capture, export_loader

    source = export({"accumulate": {"mxu": mxu}})
    source.metadata[key] = {"accumulate": {"mxu": other}} if bad == "opposite" else bad
    monkeypatch.setattr(export_loader, "load_export", lambda _: source)
    monkeypatch.setattr(authored_capture, "capture_authored", lambda *_: pytest.fail("captured inconsistent policies"))
    with pytest.raises(Refusal, match="accumulate.mxu"):
        AuthoredStages.admit(None, tmp_path, tmp_path)


def placed(*ops):
    return {"regions": [{"target": "device", "operations": [i], "inputs": ["arg9"]} for i in range(len(ops))],
            "instructions": [{"key": i, "op": op} for i, op in enumerate(ops)]}


@pytest.mark.parametrize("mxu, wrong", [("sa", "mxu1"), ("ipt", "mxu0")])
@pytest.mark.parametrize("family", [None, "qk_scale", "qlinear"])
@pytest.mark.parametrize("missing", [False, True])
def test_deploy_refuses_missing_or_mismatched_contraction_unit(tmp_path, mxu, wrong, missing, family):
    from atlas_mlir_native.families import QK_SCALE, vpu_implementation

    path = tmp_path / "compiled/application/deployment.json"
    path.parent.mkdir(parents=True)
    call = {"placement": "accelerator", "context_index": 0}
    mixed = tmp_path / "compiled/mixed/program.json"
    mixed.parent.mkdir()
    stages = SimpleNamespace(qk_scales={}, chains={})
    if family == "qk_scale":
        call.update(fused_producer_site="qk_matmul", source_sites=["mul_6"])
        stages.qk_scales[0] = ("mul_6", "qk_matmul")
    mixed.write_text(json.dumps(placed(vpu_implementation(QK_SCALE) if family == "qk_scale" else "atlas.qlinear")))
    if family:
        call["family"] = family
    if not missing:
        call["unit"] = wrong
    path.write_text(json.dumps({"calls": [call]}))
    context = {"out": tmp_path, "authored_export": export({"accumulate": {"mxu": mxu}})}
    with pytest.raises(Refusal, match="published contraction"):
        AuthoredStages.reference(stages, context)


@pytest.mark.parametrize("change", [
    {"fused_producer_site": "pv_matmul"},
    {"source_sites": ["unrelated_mul"]},
    {"source_sites": ["mul_6", "unrelated_mul"]},
    {"source_sites": ["mul_7"], "fused_producer_site": "qk_matmul_1"},
])
def test_deploy_refuses_substituted_fused_sites(change):
    from atlas_mlir_native.families import QK_SCALE, vpu_implementation

    mixed = placed(vpu_implementation(QK_SCALE), vpu_implementation(QK_SCALE))
    scales = {0: ("mul_6", "qk_matmul"), 1: ("mul_7", "qk_matmul_1")}
    fused = dict(placement="accelerator", context_index=0, family="qk_scale", unit="mxu1",
                 fused_producer_site="qk_matmul", source_sites=["mul_6"])
    other = dict(fused, context_index=1, source_sites=["mul_7"], fused_producer_site="qk_matmul_1")
    _check_contraction_units([fused, other], "mxu1", mixed, scales)
    with pytest.raises(Refusal, match="placed fused sites"):
        _check_contraction_units([fused | change, other], "mxu1", mixed, scales)


def test_deploy_distinguishes_zero_launch_views_from_contractions():
    from atlas_mlir_native.dense_alias import IMPLEMENTATION
    from atlas_mlir_native.families import QK_SCALE, vpu_implementation

    view = dict(placement="accelerator", context_index=0, launches_per_invocation=0,
                source_buffer="arg9", elided_sites=["unsqueeze"])
    fused = dict(placement="accelerator", context_index=1, family="qk_scale", unit="mxu1",
                 fused_producer_site="qk_matmul", source_sites=["mul_6"], launches_per_invocation=2)
    mixed = placed(IMPLEMENTATION, vpu_implementation(QK_SCALE))
    scales = {1: ("mul_6", "qk_matmul")}
    _check_contraction_units([view, fused], "mxu1", mixed, scales)
    for name in ("qk_scale", "qk_typo", "fp32_mul"):
        call = dict(fused, family=name)
        del call["unit"]
        with pytest.raises(Refusal):
            _check_contraction_units([view, call], "mxu1", mixed, scales)
    with pytest.raises(Refusal, match="unknown published"):
        _check_contraction_units([view, dict(fused, family="qk_typo")], "mxu1", mixed, scales)
    with pytest.raises(Refusal):
        _check_contraction_units([view, dict(fused, unit=None)], "mxu1", mixed, scales)
    with pytest.raises(Refusal):
        _check_contraction_units([dict(view, launches_per_invocation=1), fused], "mxu1", mixed, scales)
    with pytest.raises(Refusal):
        _check_contraction_units([view], "mxu1", placed("atlas.qlinear"), {})


def test_deploy_checks_every_member_of_a_selected_dispatch():
    mixed = placed("atlas.quantize_act", "atlas.qlinear", "aten.relu.default")
    keys = (0, 1, 2)
    mixed["regions"] = [dict(target="device", operations=list(keys))]
    members = [dict(family="quantize_act", source_sites=["pack"], reference_sites=["quant"]),
               dict(family="qlinear", source_sites=["product"]), dict(family="relu", source_sites=["activation"])]
    call = dict(context_index=0, placement="accelerator", members=members, unit="mxu1", launches_per_invocation=1)

    def check(row):
        _check_contraction_units([row], "mxu1", mixed, {}, {keys: members})

    check(call)
    for change in (dict(unit="mxu0"), dict(launches_per_invocation=2), dict(members=members[1:]),
                   dict(members=members[::-1]), dict(members=[dict(members[0], reference_sites=["other"]), *members[1:]])):
        with pytest.raises(Refusal, match="published chain"):
            check(call | change)
    with pytest.raises(Refusal, match="unexpected chain"):
        _check_contraction_units([call], "mxu1", placed("atlas.qlinear"), {})
