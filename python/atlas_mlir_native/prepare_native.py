"""Bind a verified TinyLlama PT2 source to its original typed Atlas/MLIR plan."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from atlas_mlir_native.mixed import MixedProgram, _describe, digest
from atlas_mlir_native.mixed_authored import TypedSource
from atlas_mlir_native.families import family
from atlas_mlir_native.native_fx import load_phase, load_plan
from atlas_mlir_native.model_import import decompositions
from m2m import convert
from m2m.ir.text import module_to_text, parse_module
from xdsl.dialects.func import FuncOp
from merlin.verification.reference import storage_dtype


class ApplicationSource(TypedSource):
    """Native-only preparation has no Python simulation implementation."""

    def target(self, op, implementation):
        target = super().target(op, implementation)
        row = family(implementation)
        if self.image_selection is not None and target == "device" and row is not None and row.name == "quantize_act":
            # Checkpoint preparation has no authenticated quantizer reference binding.
            return "host"
        return target

    def bind(self, region):
        def native_only(args, runtime):
            raise ValueError("execute this typed application using its linked native image")
        return native_only


def storage(tensor):
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.uint16).numpy().view(storage_dtype("bf16"))
    return tensor.numpy()


def prepare(phase, *, bundle_sha, policy_sha, out):
    ep, fixtures = load_phase(phase, bundle_sha, policy_sha)
    plan, source_sha = load_plan(phase, source_nodes=True)
    old_path = phase / "model2mlir/model.mlir"
    old = parse_module(old_path.read_text(), dialects=TypedSource.dialects)
    result = convert(ep, fixtures, decompositions=decompositions())
    if result.opaque_calls:
        raise ValueError(f"unlowered calls: {result.opaque_calls}")
    entry, = [f for f in result.module.ops if isinstance(f, FuncOp) and f.body.blocks]
    old_entry, = [f for f in old.ops if isinstance(f, FuncOp) and f.body.blocks]
    arg_metadata = entry.properties.pop("arg_attrs")
    old_metadata = old_entry.properties.pop("arg_attrs", None)
    if old_metadata is not None and old_metadata != arg_metadata:
        raise ValueError("import argument metadata differs from the fresh export")
    arg_attrs = arg_metadata.data
    compiled_native = [op for op in result.module.walk() if op.name.startswith("atlas.")]
    for call, op in zip(plan, compiled_native, strict=True):
        original = op.attributes["prov.original_sites"]
        if (len(original) != 1 or original.data[0].data != call["source_node"] or
                call["operator"] != op.name + ".default"):
            raise ValueError(f"unbound original source call: {call['source_node']}")
        del op.attributes["prov.original_sites"]
    for op in old.walk():
        if op.name.startswith("atlas."):
            original = op.attributes.pop("prov.original_sites", None)
            source_node = op.attributes.pop("m2m.source_fx_node")
            if original is not None and tuple(original.data) != (source_node,):
                raise ValueError(f"import lineage differs for {source_node.data}")
    if module_to_text(old) != module_to_text(result.module):
        (out / "actual.mlir").write_text(module_to_text(result.module))
        (out / "expected.mlir").write_text(module_to_text(old))
        raise ValueError("fresh whole-program IR differs from authenticated MLIR")
    for i, (arg, attrs, block_arg) in enumerate(zip(result.arguments, arg_attrs, entry.body.block.args, strict=True)):
        identity = {k: v.data for k, v in attrs.data.items()}
        expected = {"prov.arg_name": arg.name, "prov.arg_kind": arg.kind}
        if arg.target is not None:
            expected["prov.arg_target"] = arg.target
        if identity != expected or arg.index != i:
            raise ValueError(f"argument identity mismatch at slot {i}")
        element = {torch.bfloat16: "bf16", torch.float32: "f32", torch.uint8: "i8",
                   torch.int32: "i32", torch.int64: "i64", torch.bool: "i1"}.get(arg.value.dtype)
        if tuple(arg.value.shape) != block_arg.type.get_shape() or element != str(block_arg.type.element_type):
            raise ValueError(f"argument dtype or shape mismatch at slot {i}")
    adapter = ApplicationSource(old_path, arguments=result.arguments, values=[storage(arg.value) for arg in result.arguments])
    placed = _describe(adapter)
    inventory = {**placed, "source_sha256": digest(phase / "model.pt2"),
                 "mlir_sha256": source_sha, "bundle_sha256": bundle_sha, "policy_sha256": policy_sha}
    manifest = out / "program.json"
    manifest.write_text(json.dumps(inventory, indent=1) + "\n")
    return MixedProgram(adapter, inventory, digest(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("prefill", "decode"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    phase = args.root / args.phase
    manifest = json.loads((phase / "fx_manifest.json").read_text())
    if manifest["provenance"]["phase"] != args.phase:
        raise ValueError(f"{phase} does not contain the requested {args.phase} capture")
    args.out.mkdir(parents=True)
    mixed = prepare(phase, bundle_sha=digest(args.root / "model2mlir/bundle.json"),
                    policy_sha=digest(args.root / "export/manifest.json"), out=args.out)
    summary = {"inputs": len(mixed.adapter.inputs), "constants": len(mixed.adapter.constants),
               "storage_bytes": sum(value.nbytes for value in mixed.adapter.constants.values()),
               "outputs": len(mixed.adapter.returns), "operations": len(mixed.adapter.commands),
               "regions":dict(Counter(step.target for step in mixed.graph.steps)),
               "source_sha256": mixed.source_mlir_sha256, "program_sha256": mixed.program_sha256}
    (args.out / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.out / "preparation.json")

if __name__ == "__main__":
    main()
