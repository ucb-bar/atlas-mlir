"""Per-call-site device boundary images for device-resident application buffers.

A device-resident BF16 tile buffer lives in the application device arena, not
in any region's private I/O window. Two compiled ``device_boundary`` images
connect it to the unchanged region programs:

``publish``  copies the producer's window output pages into the arena buffer
             (all codes admitted, tails become zero);
``admit``    copies the arena buffer into the consumer's window input pages,
             applying the consumer's exact BF16 admission ranges and padding
             tails with the consumer's pad code. Rejected words become padding
             and the boundary's own arena status page records the failure; the
             application reads every admission page after the last launch and
             refuses to publish results when any is nonzero.

Addresses are immediates, so each image is specialized to its call site. The
virtual program is a pure function of the recorded configuration; export
replays atlas-opt and atlas-emit and requires byte-identical images.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .device_boundary import page_count, virtual_transition

SCHEMA = "atlas.resident_boundary.v1"
EXECUTION_SCHEMA = "atlas.resident_boundary_execution.v1"


def finite_ranges(spec):
    """Admitted BF16 codes of an encode spec, never admitting a non-finite code."""
    maximum = 254 if spec.max_normal_exponent_code is None else spec.max_normal_exponent_code
    limit = (maximum << 7) | 0x7F
    finite = ((0, limit), (0x8000, 0x8000 | limit))
    ranges = spec.admitted_code_ranges or finite
    clipped = []
    for low, high in ranges:
        for first, last in finite:
            if max(low, first) <= min(high, last):
                clipped.append((max(low, first), min(high, last)))
    return tuple(sorted(clipped))


def configuration(*, role, source, destination, status, rows, cols, target_identity, ranges=(), pad=0):
    if role not in ("publish", "admit") or (role == "publish" and (ranges or pad)):
        raise ValueError("resident boundary role or admission differs")
    return {"schema": SCHEMA, "role": role, "source": source, "destination": destination, "status": status,
            "rows": rows, "cols": cols, "ranges": [list(pair) for pair in ranges], "pad": pad,
            "target_identity": target_identity}


def _virtual(config):
    return virtual_transition(source_address=config["source"], destination_address=config["destination"],
                              status_address=config["status"], rows=config["rows"], columns=config["cols"],
                              admitted_code_ranges=tuple(map(tuple, config["ranges"])), pad=config["pad"],
                              initialize_status=True)


def _execution(config):
    size = page_count(config["rows"], config["cols"]) * 2048
    return {"schema": EXECUTION_SCHEMA, "input_addresses": [config["source"]], "input_buffer_bytes": [size],
            "output_ranges": [[config["destination"], size], [config["status"], 2048]]}


def _lower(virtual, target_source, destination=None):
    from .binding import NATIVE_CHECKS, NATIVE_PIPELINES, RTL_REVISION, _native_pipeline, _run

    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", target_source / "build/bin"))
    pipeline = _native_pipeline()
    machine = _run([str(tools / "atlas-opt"), *NATIVE_PIPELINES[pipeline], "-"], input_text=virtual)
    _run([str(tools / "atlas-opt"), *NATIVE_CHECKS, "--verify-atlas-timing", "-"], input_text=machine)
    program = json.loads(_run([str(tools / "atlas-emit"), "--program-json", "-"], input_text=machine))
    if program.get("selected_rtl_revision") != RTL_REVISION:
        raise ValueError("resident boundary emitter uses a different RTL")
    return pipeline, b"".join(row["word_u32"].to_bytes(4, "little") for row in program["instructions"])


def compile_boundary(directory: Path, config, *, target_source):
    virtual = _virtual(config)
    pipeline, binary = _lower(virtual, target_source)
    directory.mkdir(parents=True, exist_ok=False)
    execution = _execution(config)
    (directory / "configuration.json").write_text(json.dumps(config, sort_keys=True, indent=2) + "\n")
    (directory / "execution_plan.json").write_text(json.dumps(execution, sort_keys=True, indent=2) + "\n")
    (directory / "atlas-virtual.mlir").write_text(virtual)
    (directory / "program.bin").write_bytes(binary)
    manifest = {
        "schema": "atlas.native_resident_boundary_compilation.v1", "artifact_kind": "program",
        "engine": "merlin_native", "compile_mode": "diagnostic", "qualification_scope": "diagnostic_only",
        "request_digest": hashlib.sha256(virtual.encode()).hexdigest(),
        "binary_sha256": hashlib.sha256(binary).hexdigest(), "lowering_pipeline": pipeline,
        "target_identity": config["target_identity"],
        "execution_plan_sha256": hashlib.sha256((directory / "execution_plan.json").read_bytes()).hexdigest(),
        "stage_artifacts": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                            for name in ("configuration.json", "execution_plan.json", "atlas-virtual.mlir")},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


def load_boundary(directory: Path, config, *, target_source):
    """Replay a published boundary for its expected configuration; return its binary."""
    virtual = _virtual(config)
    manifest = json.loads((directory / "manifest.json").read_text())
    binary = (directory / "program.bin").read_bytes()
    if (json.loads((directory / "configuration.json").read_text()) != config
            or json.loads((directory / "execution_plan.json").read_text()) != _execution(config)
            or (directory / "atlas-virtual.mlir").read_text() != virtual
            or manifest.get("request_digest") != hashlib.sha256(virtual.encode()).hexdigest()
            or manifest.get("binary_sha256") != hashlib.sha256(binary).hexdigest()):
        raise ValueError("resident boundary publication differs from its call-site configuration")
    if _lower(virtual, target_source)[1] != binary:
        raise ValueError("resident boundary binary differs from source replay")
    return binary, _execution(config)
