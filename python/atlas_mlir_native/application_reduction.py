"""Bind a complete K reduction of a captured application output tile to Atlas MXU1."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
import torch

from merlin.common.digest import sha256_bytes, write_pretty_json
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.oot.repository.quantization import QuantizationProvider
from merlin.testgen.workload.contraction_tiles import captured_contraction
from merlin.testgen.workload.pytorch_corpus import package_cases
from merlin.testgen.workload.tile_references import reference_source


def build(design, backend, section_bundle, out, *, program, fqn=None, region=None, batch_index=None):
    provider = QuantizationProvider(backend, design)
    mapping = "mxu1_matmul"
    signature = virtual_tile_signatures(design)[mapping]
    contraction = captured_contraction(section_bundle, program, fqn=fqn, region=region, batch_index=batch_index)
    tile, = contraction.panels(signature, full_depth=True)
    # MXU1 observes complete source operands before choosing the output tile.
    report = provider.capture(mapping, contraction.lhs, contraction.rhs, out / "quantization", full_reduction=True)
    if report["logical_k"] != tile.lhs.shape[1]:
        raise ValueError("Atlas quantization dropped source reduction lanes")

    from atlas_mlir_native.mxu1_capture import instruction_inputs

    with np.load(out / "quantization/tensors.npz", allow_pickle=False) as arrays:
        encoded = [torch.from_numpy(arrays[key]).view(torch.float8_e4m3fn) for key in ("lhs_fp8", "rhs_fp8")]
        args = instruction_inputs(*encoded)
        golden = arrays["result_bf16"]
        restored = torch.from_numpy(arrays["restored_bf16"]).view(torch.bfloat16).float()
    check = tile.compare_float(restored.numpy())
    capsule = package_cases(
        design, out / "bound", [("full_k", out / "quantization", args, [golden])],
        tile_recipe=provider.recipe(mapping),
        cpu_reference={"kind": "atlas_anchored_fp8_bf16", "unit": design.name},
        reference_source=reference_source("atlas_anchored_fp8_bf16"),
    )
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
