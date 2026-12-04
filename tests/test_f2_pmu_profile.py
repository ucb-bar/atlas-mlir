import hashlib
import json

import pytest

from atlas_mlir.deploy import Refusal
from atlas_mlir.deployment_pmu import HEADERS, export_profile, stage_headers


def test_selected_image_pins_headers(tmp_path, monkeypatch):
    headers = tmp_path / "sw" / "pmu_check-src"
    headers.mkdir(parents=True)
    for name in HEADERS:
        (headers / name).write_text(name)
    profile = tmp_path / "platform.json"
    profile.write_text(json.dumps({
        "name": "tl100",
        "remote": {"agfi": "agfi-123"},
        "build": {"pmu": {"base": 0x41000, "count": 228, "bits": 64},
                  "bundle_sha256": {f"sw/pmu_check-src/{name}": hashlib.sha256(name.encode()).hexdigest()
                                    for name in HEADERS}},
    }))
    generated = tmp_path / "generated"
    generated.mkdir()
    monkeypatch.setenv("ATLAS_F2_PMU_PLATFORM", str(profile))
    pmu = stage_headers(tmp_path, generated)
    assert pmu["agfi"] == "agfi-123" and pmu["count"] == 228
    assert all((generated / name).read_text() == name for name in HEADERS)
    (headers / HEADERS[0]).write_text("different")
    with pytest.raises(Refusal, match="pinned digest"):
        stage_headers(tmp_path, generated)


def test_f2_memory_is_intersected_with_atlas_dma_aperture(tmp_path, monkeypatch):

    from atlas_mlir.deployment_pmu import deploy_memory
    from atlas_mlir_native.soc import DECLARATION_SHA256, deployment_ddr

    profile = tmp_path / "platform.json"
    profile.write_text(json.dumps({
        "name": "qualified-firesim",
        "remote": {"agfi": "agfi-123"},
        "build": {"guest_dram": {"base": 0x80000000, "capacity_bytes": 16 << 30, "evidence": "guest memory map"}},
    }))
    monkeypatch.setenv("ATLAS_F2_PMU_PLATFORM", str(profile))
    memory = deploy_memory()
    ddr, identity, description = deployment_ddr({"target_memory": memory})
    assert ddr.end == 0x100000000
    assert ddr.capacity_bytes == 2 << 30
    assert identity == "qualified-firesim"
    assert json.loads(description)["deployment_platform"]["agfi"] == "agfi-123"
    default, _, default_description = deployment_ddr({})
    assert default.capacity_bytes == 1 << 30
    assert hashlib.sha256(default_description).hexdigest() == DECLARATION_SHA256
    with pytest.raises(ValueError, match="32-bit Atlas DMA aperture"):
        deployment_ddr({"target_memory": {**memory, "capacity_bytes": 16 << 30}})


def test_f2_requires_a_stage_for_an_explicit_profile(tmp_path, monkeypatch):
    monkeypatch.delenv("ATLAS_F2_PMU_PLATFORM", raising=False)
    assert export_profile(tmp_path) is None
    monkeypatch.setenv("ATLAS_F2_PMU_PLATFORM", str(tmp_path / "external.json"))
    with pytest.raises(Refusal, match="requires a staged platform"):
        export_profile(tmp_path)


def test_cycles_only_keeps_staged_f2_memory_and_clock(tmp_path):
    from unittest.mock import Mock
    from atlas_mlir.deploy import board_settings, deploy
    from merlin.oot import designs

    catalog = json.loads((designs.root() / "atlas/sims/fpga-sim.json").read_bytes())
    selected, = [row for row in catalog["options"] if row["name"] == "firesim-atlas-tl100"]
    source = tmp_path / "input"
    (source / "platform").mkdir(parents=True)
    profile = source / "platform/platform.json"
    profile.write_text(json.dumps(selected))
    stages = Mock()
    def check(context, arguments):
        assert context["profile"] == profile
        assert context["f2_cycles_only"] and not context["f2_pmu"]
        assert context["settings"] == board_settings("ddr", f2_pmu=True)
        raise RuntimeError("checked staged context")
    stages.measure.side_effect = check
    with pytest.raises(RuntimeError, match="checked staged context"):
        deploy(source, out=tmp_path / "out", cycles_only=True, stages=stages)
    stages.build.assert_called_once()
