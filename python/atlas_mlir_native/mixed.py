"""Compile a source phase into an ordered, executable host/device SSA program."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from merlin.runtime import assemble_regions, link_regions

from atlas_mlir.toolchain import data_root

from .tile_abi import MAPPING


SCHEMA = "atlas.mixed.program.v1"

OOT_ROOT = data_root()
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


def _source(source, output, *, build, manifest, design=None, views=False):
    if manifest["format"] in {"linalg", "bundle", "authored_bundle"}:
        from .mixed_linalg import LinalgSource, lower
        authored = manifest["format"] == "authored_bundle"
        arguments, values = (), ()
        if manifest["format"] in {"bundle", "authored_bundle"}:
            from merlin.compiler.frontend import open_bundle
            from merlin.compiler.frontend.prepare import prepare_program
            from merlin.verification.numerical import load_arguments

            dialects = ()
            if authored:
                from .mixed_authored import AuthoredSource

                dialects = AuthoredSource.dialects
            bundle = open_bundle(source, dialects=dialects)
            if bundle.format not in {"fp32", "as_authored"} or bundle.manifest.get("quantization"):
                raise ValueError("mixed bundle intake requires a floating or as-authored source without a capture recipe")
            program = bundle.program(manifest["bundle_program"])
            elements = frozenset({"bf16"}) if bundle.format == "as_authored" else frozenset()
            storage_types = None
            if authored:
                def storage_types(binding):
                    dtype = binding.tensor.dtype
                    return "i8" if dtype == "ui8" else dtype
                binding_path = source.parent / "source.json"
                binding = json.loads(binding_path.read_text())
                if (binding["schema"] != "atlas.authored_capture.v1"
                        or digest(binding_path) != manifest["source_binding_sha256"]
                        or binding["bundle_sha256"] != digest(source / "bundle.json")
                        or binding["adapter"]["policy_sha256"] != manifest["policy_sha256"]):
                    raise ValueError("authored Atlas source binding differs from capture or policy")
            prepared = prepare_program(program, bundle.format, elements=elements, dialects=dialects,
                                       storage_type=storage_types)
            source_text = prepared.prepared_text
            arguments = program.arguments
            values = load_arguments(program)
        else:
            source_text = source.read_text()
        path = output / "program.mlir"
        text = source_text if authored else lower(source_text, quantized=manifest["recipe"] is not None)
        if build:
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError("stored placement does not follow from the input MLIR and precision policy")
        if authored:
            from atlas_mlir.toolchain import bin_dir
            from .authored_images import ImageSelection

            if design is None:
                from atlas_mlir.deploy_authored import deployment_design
                design = deployment_design(None)
            if design.sha256 != manifest["design_sha256"]:
                raise ValueError("selected design differs from linked authored placement")
            selection = ImageSelection(design, bin_dir(), onchip=manifest.get("onchip", False),
                                       target_memory=manifest.get("target_memory"), mapping=manifest["recipe"]["mapping"])
            return AuthoredSource(path, arguments=arguments, values=values, receipt=binding["adapter"],
                                  image_selection=selection, views=build or views, prepared=prepared)
        return LinalgSource(path, arguments=arguments, values=values)
    from .mixed_torch import TorchSource
    return TorchSource(source, manifest)


def _describe(adapter, *, views=False, authored=False):
    commands, aliases = adapter.forward_affine_views() if views else (adapter.commands, {})
    schedule = {}
    if authored:
        from .connected import schedule as select_schedule

        commands, schedule = select_schedule(adapter, commands, aliases)
    edges = {"aliases": aliases} if aliases else {}
    regions = assemble_regions(commands, adapter.returns, inputs=(*adapter.inputs, *adapter.bindings), **edges)
    description = {"inputs": adapter.inputs, "bindings": adapter.bindings, "instructions": commands,
                   "regions": regions, "returns": adapter.returns, **schedule}
    if views:
        # An empty map still tells load_mixed to repeat the forwarding proof.
        description["affine_views"] = aliases
    return description


def compile_mixed(source, output, *, design, recipe=None, bundle_sha=None, policy_sha=None, program=None,
                  authored=False, onchip=False, target_memory=None, mapping=MAPPING):
    """Write a reusable mixed program. Floating source matmuls require explicit precision authorization."""
    from merlin.oot.repository.quantization import QuantizationProvider

    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"mixed compiler output must be empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    linalg = source.is_file()
    native = not linalg and (source / "fx_manifest.json").is_file()
    bundle_path = source / "bundle.json"
    bundle = not linalg and not native and bundle_path.is_file()
    if bundle and program is None:
        raise ValueError("select a program for mixed bundle compilation")
    if program is not None and not bundle:
        raise ValueError("a program selector requires an m2m.bundle source")
    if authored and (not bundle or not policy_sha):
        raise ValueError("authored Atlas compilation requires an authenticated bundle and policy")
    if not authored and mapping != MAPPING:
        raise ValueError("only authored deployment selects a contraction mapping")
    if recipe is not None or native or authored:
        expected = QuantizationProvider(OOT_ROOT, design).recipe(mapping)
        if recipe is not None and recipe != expected:
            raise ValueError("precision authorization does not match the target's live contract")
        recipe = expected
    kind = "authored_bundle" if authored else "linalg" if linalg else "bundle" if bundle else "native" if native else "torch"
    manifest = {"schema": SCHEMA, "format": kind, "design_sha256": design.sha256, "recipe": recipe,
                "scheme_sha256": digest(SCHEMES) if recipe is not None else None,
                "bundle_sha256": bundle_sha, "policy_sha256": policy_sha}
    if bundle:
        manifest["bundle_program"] = program
    if authored:
        manifest["source_binding_sha256"] = digest(source.parent / "source.json")
        if onchip:
            manifest["onchip"] = True
        if target_memory is not None:
            manifest["target_memory"] = target_memory
    # Publish a complete linked program only after successful validation and lowering.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mixed-compile-") as work:
        stage = Path(work) / "published"
        stage.mkdir()
        adapter = _source(source, stage, build=True, manifest=manifest, design=design)
        source_file = source if linalg else bundle_path if bundle else source / "model.pt2"
        manifest["source_sha256"] = digest(source_file)
        manifest["mlir_sha256"] = adapter.mlir_sha256
        manifest.update(_describe(adapter, views=getattr(adapter, "views", False), authored=authored))
        if "interface" in manifest:
            (stage / "interface.mlir").write_text(manifest["interface"])
        path = stage / "program.json"
        path.write_text(json.dumps(manifest, indent=1) + "\n")
        mixed = MixedProgram(adapter, manifest, digest(path)) if authored else None
        os.rename(stage, output)
        return mixed


class MixedProgram:
    def __init__(self, adapter, manifest, program_sha):
        self.adapter = adapter
        self.fixture = adapter.fixture
        self.source_mlir_sha256 = adapter.mlir_sha256
        self.manifest = manifest
        self.program_sha256 = program_sha
        aliases = manifest.get("affine_views")
        edges = {"aliases": aliases} if aliases else {}
        self.graph = link_regions(manifest["regions"], manifest["returns"], adapter.bind,
                                  inputs=(*manifest["inputs"], *manifest["bindings"]), **edges)

    def run(self, inputs, executor):
        if self.manifest["design_sha256"] != executor.design.sha256:
            raise ValueError("device and compiled model have different design identities")
        adapter = self.adapter
        if self.graph.region_counts.get("device"):
            from .mxu1_capture import recipe
            selected = getattr(adapter, "image_selection", None)
            if self.manifest["recipe"] != recipe(executor.design, selected.mapping if selected else MAPPING):
                raise ValueError("compiled device calls lack the selected precision authorization")
        frame = adapter.frame(inputs)
        runtime = adapter.runtime(executor)
        self.graph.run(frame, runtime)
        evidence = runtime.evidence()
        evidence.update({"program_sha256": self.program_sha256, "regions_executed": len(self.manifest["regions"]),
                         "region_counts": dict(self.graph.region_counts)})
        return adapter.finish(frame), evidence


def load_mixed(source, output, *, design=None):
    source, output = Path(source), Path(output)
    path = output / "program.json"
    manifest = json.loads(path.read_text())
    if manifest["schema"] != SCHEMA or manifest["format"] not in {"linalg", "bundle", "native", "torch", "authored_bundle"}:
        raise ValueError("unsupported mixed program")
    if manifest["recipe"] is not None and manifest.get("scheme_sha256") != digest(SCHEMES):
        raise ValueError("mixed program quantization scheme changed")
    source_file = (source if manifest["format"] == "linalg"
                   else source / ("bundle.json" if manifest["format"] in {"bundle", "authored_bundle"} else "model.pt2"))
    if digest(source_file) != manifest["source_sha256"]:
        raise ValueError("mixed program source digest changed")
    views = "affine_views" in manifest
    adapter = _source(source, output, build=False, manifest=manifest, design=design, views=views)
    description = _describe(adapter, views=views, authored=manifest["format"] == "authored_bundle")
    interface = output / "interface.mlir"
    if (manifest.get("dispatch_search") != description.get("dispatch_search")
            or manifest.get("interface") != description.get("interface")
            or (interface.read_text() if interface.exists() else None) != description.get("interface")):
        raise ValueError("mixed program differs from its selected dispatches")
    if adapter.mlir_sha256 != manifest["mlir_sha256"] or any(
            manifest[key] != value for key, value in description.items()):
        raise ValueError("mixed program differs from the linked source or SSA placement")
    return MixedProgram(adapter, manifest, digest(path))
