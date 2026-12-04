"""Stage the generated counter ABI from the selected FireSim image."""

from hashlib import sha256
import json
import os
import shutil

from .deploy import Refusal, board_settings, digest, safe_path

HEADERS = ("tile_pmu_platform.h", "tile_pmu.h", "pmu_mmio.h")


def export_profile(export):
    from merlin.oot import designs
    from atlas_mlir_native.export_loader import _json

    root = export.parent if export.name in ("export", "fx") else export
    directory = safe_path(root / "platform")
    selected = os.environ.get("ATLAS_F2_PMU_PLATFORM")
    if not directory.exists():
        if selected:
            raise Refusal("an export selecting FireSim requires a staged platform")
        return None
    profile = safe_path(directory / "platform.json")
    if selected and safe_path(selected) != profile:
        raise Refusal("the configured F2 profile conflicts with the staged platform")
    catalog = safe_path(designs.root() / "atlas/sims/fpga-sim.json")
    name = "firesim-atlas-tl100"
    expected = [row for row in _json(catalog).get("options", ()) if row.get("name") == name]
    raw = profile.read_bytes()
    document = _json(profile, raw=raw)
    if len(expected) != 1 or document != expected[0]:
        raise Refusal(f"staged platform must match Merlin's {name} profile")
    if board_settings("ddr", f2_pmu=True)["clock_hz"] != document["build"]["guest_chip_mhz"] * 1_000_000:
        raise Refusal(f"{name} guest clock differs from the Atlas tethered FireSim carrier")
    return profile, sha256(raw).hexdigest()


def stage_headers(platform, generated, profile=None):
    selected = profile or os.environ.get("ATLAS_F2_PMU_PLATFORM")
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


def deploy_memory(profile=None):
    """Intersect the image's backed guest DRAM with the current Atlas device-address ABI."""
    from atlas_mlir_native.soc import SOC, deployment_ddr

    selected = profile or os.environ.get("ATLAS_F2_PMU_PLATFORM")
    if not selected:
        return None
    profile = safe_path(selected)
    document = json.loads(profile.read_text())
    backing = document["build"].get("guest_dram")
    if backing is None:
        return None
    dma = SOC.memory_region("dma")
    base = backing["base"]
    size = backing["capacity_bytes"]
    if type(base) is not int or type(size) is not int or size <= 0:
        raise Refusal("invalid backed guest DRAM range")
    memory = {"profile": document["name"], "agfi": document["remote"]["agfi"],
              "profile_sha256": digest(profile), "base": base,
              "capacity_bytes": min(base + size, dma.end) - base,
              "evidence": backing["evidence"]}
    deployment_ddr({"target_memory": memory})
    return memory
