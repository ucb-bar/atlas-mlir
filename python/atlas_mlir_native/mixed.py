"""Compile a source phase into an ordered, executable host/device SSA program."""

from collections import Counter
import hashlib
from itertools import groupby
import json
import os
import tempfile
from pathlib import Path


SCHEMA = "atlas.mixed.program.v1"
SCHEMES = Path(__file__).resolve().parents[2] / "global-opt/quantization/schemes.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def instruction(key, target, operation, reads, writes, *, intrinsic=False):
    return {"key": key, "target": target, "op": operation, "reads": list(reads),
            "writes": list(writes), "intrinsic": intrinsic}


def partition(commands, returns):
    """Keep maximal consecutive host operations together and expose all region-crossing SSA edges."""
    last = {}
    for i, command in enumerate(commands):
        last.update((s, i) for s in command["reads"])
    last.update((s, len(commands)) for s in returns)
    regions = []
    for _, group in groupby(enumerate(commands), key=lambda pair: (
        pair[1]["target"], pair[0] if pair[1]["intrinsic"] or pair[1]["target"] == "device" else None
    )):
        items = list(group)
        rows = [row for _, row in items]
        defined, reads = set(), {}
        for row in rows:
            reads.update((slot, None) for slot in row["reads"] if slot not in defined)
            defined.update(row["writes"])
        end = items[-1][0]
        written = [slot for row in rows for slot in row["writes"] if last.get(slot, -1) > end]
        regions.append({"target": rows[0]["target"], "operations": [row["key"] for row in rows],
                        "inputs": list(reads), "outputs": written})
    return regions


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
    return {"inputs": adapter.inputs, "bindings": adapter.bindings, "instructions": commands,
            "regions": partition(commands, adapter.returns), "returns": adapter.returns}


def compile_mixed(source, output, *, design, recipe=None, bundle_sha=None, policy_sha=None):
    """Write a reusable mixed program. Floating source matmuls require explicit precision authorization."""
    from atlas_mlir_native.mxu1_capture import recipe as engine_recipe
    from merlin.oot.repository.hooks import admit_recipe

    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"mixed compiler output must be empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    linalg = source.is_file()
    native = not linalg and (source / "fx_manifest.json").is_file()
    if recipe is not None or native:
        expected = engine_recipe(design)
        if recipe is not None and recipe != expected:
            raise ValueError("precision authorization does not match the target's live contract")
        recipe = expected
        reasons = admit_recipe(json.loads(SCHEMES.read_text()), recipe)
        if reasons:
            raise ValueError(f"target rejected quantization recipe: {reasons}")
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
        self.steps = [adapter.bind(region) for region in manifest["regions"]]

    def run(self, inputs, executor):
        if self.manifest["design_sha256"] != executor.design.sha256:
            raise ValueError("device and compiled model have different design identities")
        adapter = self.adapter
        if any(region["target"] == "device" for region in self.manifest["regions"]):
            from .mxu1_capture import recipe
            if self.manifest["recipe"] != recipe(executor.design):
                raise ValueError("compiled device calls lack the selected precision authorization")
        frame = adapter.frame(inputs)
        regions = self.manifest["regions"]
        returns = set(self.manifest["returns"])
        last = {slot: i for i, region in enumerate(regions) for slot in (*region["inputs"], *region["outputs"])}
        runtime = adapter.runtime(executor)
        for index, (region, invoke) in enumerate(zip(regions, self.steps, strict=True)):
            args = [frame[slot] for slot in region["inputs"]]
            outputs = invoke(args, runtime)
            frame.update(zip(region["outputs"], outputs, strict=True))
            for slot in (*region["inputs"], *region["outputs"]):
                if last[slot] == index and slot not in returns:
                    frame.pop(slot, None)
        evidence = runtime.evidence()
        evidence.update({"program_sha256": self.program_sha256, "regions_executed": len(regions),
                         "region_counts": dict(Counter(r["target"] for r in regions))})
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
