import hashlib
import json

import pytest

from atlas_mlir.deploy import Refusal
from atlas_mlir.deployment_pmu import HEADERS, stage_headers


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
