#!/usr/bin/env python3
"""Capture, compile and check one bounded contraction from a declared model phase."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from m2m import convert
from m2m.bundle import sha256, validate_bundle, write_manifest, write_program
from m2m.inspect import census
from merlin.contracts import load_design
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.repository.hooks import lower
from merlin.testgen.workload.panel import workload_panel


def package(capsule, directory, source_path, parent, *, full_reduction=False):
    """Carry quantizer outputs directly into the typed exported product and its bundle."""
    with np.load(capsule / "tensors.npz", allow_pickle=False) as tensors:
        inputs = tuple(torch.from_numpy(tensors[k]) for k in ("lhs", "rhs"))
        quantizer = torch.export.load(capsule / "quantizer.pt2")
        args = tuple(quantizer.module()(*inputs))
        quantized_ir = convert(quantizer, inputs)
        if quantized_ir.opaque_calls or quantized_ir.mlir_text != (capsule / "quantizer.mlir").read_text():
            raise ValueError("quantizer MLIR differs from the stored PyTorch export")
        for actual, key in zip(args, ("lhs_fp8", "rhs_fp8"), strict=True):
            np.testing.assert_array_equal(actual.contiguous().view(torch.uint8).numpy(), tensors[key], strict=True)
        if full_reduction:
            from atlas_mlir_native.mxu1_capture import instruction_inputs
            args = instruction_inputs(*args)
        product = torch.export.load(capsule / "program.pt2")
        captured = convert(product, args)
        if captured.opaque_calls or captured.mlir_text != (capsule / "program.mlir").read_text():
            raise ValueError("product MLIR differs from the stored PyTorch export")
        raw = product.module()(*args)
        np.testing.assert_array_equal(raw.contiguous().view(torch.uint16).numpy(), tensors["result_bf16"], strict=True)

    entry = write_program(directory / "programs/panel", mlir_text=captured.mlir_text,
                          arguments=captured.arguments, outputs=[raw])
    shutil.copyfile(capsule / "recipe.json", directory / "recipe.json")
    shutil.copyfile(parent / "workload.toml", directory / "workload.toml")
    receipt = json.loads(source_path.read_text())
    recipe = json.loads((directory / "recipe.json").read_text())
    ancestry = {name: sha256(capsule / name) for name in ("quantizer.pt2", "quantizer.mlir", "program.pt2",
                                                           "program.mlir", "tensors.npz", "report.json")}
    manifest = {
        "m2m": {"version": metadata.version("m2m")}, "format": "as_authored",
        "workload": {"name": receipt["workload"], "params": {"phase": receipt["phase"], "scope": "panel"},
                     "config_sha256": sha256(directory / "workload.toml")},
        "environment": {"packages": {name: metadata.version(name) for name in ("torch", "torchao", "xdsl", "numpy")}},
        "ir": {"level": "linalg-on-tensors", "form": "generic", "quant_dialect": None},
        "source_section": {"parent_source_sha256": sha256(source_path), "capture_files_sha256": ancestry},
        "quantization": {"recipe": {"path": "recipe.json", "schema": recipe["schema"],
                                    "sha256": sha256(directory / "recipe.json")}},
        "programs": [{"name": "panel", "dir": "programs/panel", **entry, "census": census(captured.module),
                      "aten_ops": captured.aten_ops, "original_aten_sites": captured.original_aten_sites,
                      "deployed_aten_sites": captured.original_aten_sites, "quantization": None}], "bindings": [],
    }
    write_manifest(directory, manifest)
    validate_bundle(directory)


def section(oot, spec, bundle, phase, mapping, model_python, model_root, out, full_reduction=False):
    from atlas_mlir_native.mxu1_capture import MAPPING, capture

    if mapping != MAPPING:
        raise ValueError(f"a section is captured for {MAPPING}, not for {mapping}")
    design = load_design(spec)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"section output must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    lhs, rhs, source = workload_panel(design, bundle, phase, mapping, full_reduction=full_reduction)
    source_path = out / "source.json"
    source_path.write_text(json.dumps(source, indent=2) + "\n")
    capsule, captured, lowered, compiled = (out / name for name in ("capture", "bundle", "lowered", "compiled"))
    capture(oot, design, lhs, rhs, capsule, full_reduction=full_reduction)
    package(capsule, captured, source_path, bundle, full_reduction=full_reduction)
    record = lower(oot, captured, [design], lowered, check_level="none")
    tm, tn, tk = source["mapping_tile_mnk"]
    tile_count = (lhs.shape[1] + tk - 1) // tk
    if not record["ok"] or record["programs"]["panel"]["forms"] != {"dispatch_tile": tile_count}:
        raise ValueError(f"expected {tile_count} placed contraction tiles: {record}")
    program = lowered / "panel"
    compile_oot(oot, program / "interface.mlir", compiled, context=program / "context.json")
    subprocess.run([str(model_python), str(oot / "tools/check_model_section.py"),
                    "--oot", str(oot), "--model-root", str(model_root), "--capsule", str(capsule),
                    "--compiled", str(compiled), "--out", str(out / "model")], check=True)

    readback = np.fromfile(out / "model/readback.bf16le", dtype="<u2").reshape(32, 32)
    with np.load(capsule / "tensors.npz", allow_pickle=False) as tensors:
        exponent = int(tensors["lhs_exponent"]) + int(tensors["rhs_exponent"])
        raw_fp32 = (readback.astype(np.uint32) << 16).view(np.float32)
        restored = np.ldexp(raw_fp32, exponent)
        bits = (tensors["restored_bf16"].astype(np.uint32) << 16)
        np.testing.assert_array_equal(restored.view(np.uint32), bits, strict=True)
    parent = lhs[:tm].astype(np.float64) @ rhs[:, :tn].astype(np.float64)
    error = restored.astype(np.float64) - parent
    report = {
        "scope": "one complete output tile" if full_reduction else "one matrix product panel",
        "tiles_compiled": tile_count, "phase": phase, "mapping": mapping,
        "source": source["provenance"], "parent_window_mkn": source["parent_window_mkn"],
        "parent_mkn": source["parent_mkn"], "parent_result_transposed": source["parent_result_transposed"],
        "complete_reduction": source["complete_reduction"], "source_operand_data": "model2MLIR phase",
        "files_sha256": {path: sha256(out / path) for path in (
            "source.json", "bundle/bundle.json", "lowered/panel/interface.mlir",
            "lowered/panel/context.json", "compiled/compile.json", "compiled/program.bin", "model/check.json")},
        "quantization": json.loads((capsule / "report.json").read_text()),
        "instruction_model": json.loads((out / "model/check.json").read_text()),
        "restored_words_checked": int(restored.size),
        "max_abs_error_vs_unquantized_panel": float(np.max(np.abs(error))),
        "rms_error_vs_unquantized_panel": float(np.sqrt(np.mean(error ** 2))),
        "whole_model_quality": "unmeasured",
    }
    (out / "section.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oot", type=Path, default=Path(__file__).resolve().parents[1])
    for name in ("spec", "bundle", "model-python", "model-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--full-reduction", action="store_true",
                        help="observe complete parent operands and compile every K panel of one output tile")
    parser.add_argument("--mapping", choices=["mxu1_matmul"], default="mxu1_matmul")
    arguments = vars(parser.parse_args())
    # Resolving a venv's python symlink would discard its environment.
    for name in ("oot", "spec", "bundle", "model_root", "out"):
        arguments[name] = arguments[name].resolve()
    sys.path.insert(0, str(arguments["oot"] / "python"))
    print(json.dumps(section(**arguments), indent=2))
