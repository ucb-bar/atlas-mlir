"""Compile a source phase into an ordered, executable host/device SSA program."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from merlin.runtime import assemble_regions, link_regions


SCHEMA = "atlas.mixed.program.v1"
OOT_ROOT = Path(__file__).resolve().parents[2]
SCHEMES = OOT_ROOT / "global-opt/quantization/schemes.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def instruction(key, target, operation, reads, writes, *, intrinsic=False):
    return {"key": key, "target": target, "op": operation, "reads": list(reads),
            "writes": list(writes), "intrinsic": intrinsic}


def partition(commands, returns):
    """Compatibility entry point for the region partition used by Atlas mixed programs."""
    return assemble_regions(commands, returns)


def _source(source, output, *, build, manifest):
    if manifest["format"] == "linalg":
        from .mixed_linalg import LinalgSource, lower
        path = output / "program.mlir"
        text = lower(source.read_text(), quantized=manifest["recipe"] is not None)
        if build:
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError("stored placement does not follow from the input MLIR and precision policy")
        return LinalgSource(path)
    from .mixed_torch import TorchSource
    return TorchSource(source, manifest)


def _describe(adapter):
    commands = adapter.commands
    regions = assemble_regions(commands, adapter.returns, inputs=(*adapter.inputs, *adapter.bindings))
    return {"inputs": adapter.inputs, "bindings": adapter.bindings, "instructions": commands,
            "regions": regions, "returns": adapter.returns}


def compile_mixed(source, output, *, design, recipe=None, bundle_sha=None, policy_sha=None):
    """Write a reusable mixed program. Floating source matmuls require explicit precision authorization."""
    from .tile_abi import MAPPING
    from merlin.oot.repository.quantization import QuantizationProvider

    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"mixed compiler output must be empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    linalg = source.is_file()
    native = not linalg and (source / "fx_manifest.json").is_file()
    if recipe is not None or native:
        expected = QuantizationProvider(OOT_ROOT, design).recipe(MAPPING)
        if recipe is not None and recipe != expected:
            raise ValueError("precision authorization does not match the target's live contract")
        recipe = expected
    kind = "linalg" if linalg else "native" if native else "torch"
    manifest = {"schema": SCHEMA, "format": kind, "design_sha256": design.sha256, "recipe": recipe,
                "scheme_sha256": digest(SCHEMES) if recipe is not None else None,
                "bundle_sha256": bundle_sha, "policy_sha256": policy_sha}
    # Publish a complete linked program only after successful validation and lowering.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mixed-compile-") as work:
        stage = Path(work) / "published"
        stage.mkdir()
        adapter = _source(source, stage, build=True, manifest=manifest)
        manifest["source_sha256"] = digest(source) if linalg else digest(source / "model.pt2")
        manifest["mlir_sha256"] = adapter.mlir_sha256
        manifest.update(_describe(adapter))
        (stage / "program.json").write_text(json.dumps(manifest, indent=1) + "\n")
        os.rename(stage, output)


class MixedProgram:
    def __init__(self, adapter, manifest, program_sha):
        self.adapter = adapter
        self.fixture = adapter.fixture
        self.source_mlir_sha256 = adapter.mlir_sha256
        self.manifest = manifest
        self.program_sha256 = program_sha
        self.graph = link_regions(manifest["regions"], manifest["returns"], adapter.bind,
                                  inputs=(*manifest["inputs"], *manifest["bindings"]))

    def run(self, inputs, executor):
        if self.manifest["design_sha256"] != executor.design.sha256:
            raise ValueError("device and compiled model have different design identities")
        adapter = self.adapter
        if self.graph.region_counts.get("device"):
            from .mxu1_capture import recipe
            if self.manifest["recipe"] != recipe(executor.design):
                raise ValueError("compiled device calls lack the selected precision authorization")
        frame = adapter.frame(inputs)
        runtime = adapter.runtime(executor)
        self.graph.run(frame, runtime)
        evidence = runtime.evidence()
        evidence.update({"program_sha256": self.program_sha256, "regions_executed": len(self.manifest["regions"]),
                         "region_counts": dict(self.graph.region_counts)})
        return adapter.finish(frame), evidence


def load_mixed(source, output):
    source, output = Path(source), Path(output)
    path = output / "program.json"
    manifest = json.loads(path.read_text())
    if manifest["schema"] != SCHEMA or manifest["format"] not in {"linalg", "native", "torch"}:
        raise ValueError("unsupported mixed program")
    if manifest["recipe"] is not None and manifest.get("scheme_sha256") != digest(SCHEMES):
        raise ValueError("mixed program quantization scheme changed")
    source_file = source if manifest["format"] == "linalg" else source / "model.pt2"
    if digest(source_file) != manifest["source_sha256"]:
        raise ValueError("mixed program source digest changed")
    adapter = _source(source, output, build=False, manifest=manifest)
    if adapter.mlir_sha256 != manifest["mlir_sha256"] or any(
            manifest[key] != value for key, value in _describe(adapter).items()):
        raise ValueError("mixed program differs from the linked source or SSA placement")
    return MixedProgram(adapter, manifest, digest(path))
