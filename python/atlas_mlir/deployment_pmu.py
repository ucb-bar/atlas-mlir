"""Stage the generated counter ABI from the selected FireSim image."""

import json
import os
import shutil

from .deploy import Refusal, digest, safe_path

HEADERS = ("tile_pmu_platform.h", "tile_pmu.h", "pmu_mmio.h")


def stage_headers(platform, generated):
    selected = os.environ.get("ATLAS_F2_PMU_PLATFORM")
    if selected:
        profile = safe_path(selected)
        document = json.loads(profile.read_text())
        build = document["build"]
        remote = document["remote"]
        metadata = build["pmu"]
        source_dir = profile.parent / "sw" / "pmu_check-src"
        pins = {name: build["bundle_sha256"][f"sw/pmu_check-src/{name}"] for name in HEADERS}
        identity = {"profile": document["name"], "agfi": remote["agfi"], "profile_sha256": digest(profile)}
    else:
        metadata = {"base": 0x41000, "count": 180, "bits": 64}
        source_dir = platform / "platform" / "penguin26" / "include"
        pins = {}
        identity = {"profile": "penguin26-tl200", "agfi": "agfi-00698ddb0f8dd80db"}
    if any(type(metadata.get(key)) is not int or metadata[key] <= 0 for key in ("base", "count", "bits")):
        raise Refusal("F2 PMU profile must declare its base, counter count and counter width")
    headers = {}
    for name in HEADERS:
        source = safe_path(source_dir / name)
        if not source.is_file():
            raise Refusal(f"the {identity['profile']} F2 package requires {source}")
        actual = digest(source)
        if name in pins and actual != pins[name]:
            raise Refusal(f"F2 PMU header differs from its pinned digest: {name}")
        shutil.copyfile(source, generated / name)
        headers[name] = actual
    return {**identity, **metadata, "headers_sha256": headers}
