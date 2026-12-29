"""Bind a complete K reduction of a captured application output tile to Atlas MXU1."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.testgen.workload.contraction_tiles import captured_contraction
from merlin.testgen.workload.pytorch_corpus import lower_cases
from merlin.testgen.workload.saved_pytorch_workload import load_programs


def build(design, backend, section_bundle, out, *, program, fqn=None, region=None, batch_index=None):
    from atlas_mlir_native.mxu1_capture import MAPPING as mapping, capture, instruction_inputs, recipe
    from m2m import convert
    from m2m.bundle import write_manifest, write_program
    from m2m.inspect import census

    signature = virtual_tile_signatures(design)[mapping]
    contraction = captured_contraction(section_bundle, program, fqn=fqn, region=region, batch_index=batch_index)
    tile, = contraction.panels(signature, full_depth=True)
    # MXU1 observes complete source operands before choosing the output tile.
    report = capture(backend, design, contraction.lhs, contraction.rhs, out / "quantization", full_reduction=True)
    if report["logical_k"] != tile.lhs.shape[1]:
        raise ValueError("Atlas quantization dropped source reduction lanes")

    with np.load(out / "quantization/tensors.npz", allow_pickle=False) as arrays:
        encoded = [torch.from_numpy(arrays[key]).view(torch.float8_e4m3fn) for key in ("lhs_fp8", "rhs_fp8")]
        args = instruction_inputs(*encoded)
        golden = arrays["result_bf16"]
        restored = torch.from_numpy(arrays["restored_bf16"]).view(torch.bfloat16).float()
    check = tile.compare_float(restored.numpy())
    # Merlin packages only its own references, so the bundle is written here with the golden of the Atlas reference.
    product = convert(torch.export.load(out / "quantization/program.pt2"), args)
    if product.mlir_text != (out / "quantization/program.mlir").read_text():
        raise ValueError("model2MLIR replay differs from the saved MLIR")
    bundle, body, expected = out / "bound/bundle", recipe(design), torch.from_numpy(golden).view(torch.bfloat16)
    bundle.mkdir(parents=True)
    entry = write_program(bundle / "programs/full_k", mlir_text=product.mlir_text, arguments=product.arguments,
                          outputs=[expected])
    saved = Path(shutil.copy(out / "quantization/program.pt2", bundle / "programs/full_k"))
    entry["files"][saved.name] = {"sha256": sha256_file(saved), "bytes": saved.stat().st_size}
    write_pretty_json(bundle / "recipe.json", body)
    write_manifest(bundle, {
        "format": "as_authored", "workload": {"name": "bound"}, "bindings": [],
        "quantization": {"recipe": {"path": "recipe.json", "schema": body["schema"],
                                    "sha256": sha256_file(bundle / "recipe.json")}},
        "programs": [{"name": "full_k", "dir": "programs/full_k", **entry, "census": census(product.module)}],
    })
    replay, = load_programs(bundle)
    pairs = [*zip(replay.inputs, args, strict=True), (replay.module.module()(*replay.inputs), expected)]
    if replay.name != "full_k" or any(
            a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in pairs):
        raise ValueError("the saved program does not restore its name, inputs, and golden")
    capsule = lower_cases(design, out / "bound", bundle, tile_recipe=body)
    receipt = {"source": contraction.source, "mapping": mapping,
               "logical_output": {"m": list(tile.rows), "n": list(tile.columns)},
               "quantizer": report, "quantized_vs_fp32": {key: check[key] for key in ("max_abs", "rel_l2", "cosine")},
               "raw_golden_sha256": sha256_bytes(golden.tobytes()),
               "bundle": capsule}
    write_pretty_json(out / "application-witness.json", receipt)
    return receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("section_bundle", type=Path)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--backend", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--program", required=True)
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument("--fqn")
    selectors.add_argument("--region")
    parser.add_argument("--batch-index", type=int)
    args = parser.parse_args()
    if os.environ.get("ATEN_CPU_CAPABILITY") != "default":
        parser.error("set ATEN_CPU_CAPABILITY=default before starting the CPU frontend")
    torch.set_num_threads(1)
    build(load_design(args.design), args.backend, args.section_bundle, args.out, program=args.program,
          fqn=args.fqn, region=args.region, batch_index=args.batch_index)


if __name__ == "__main__":
    main()
