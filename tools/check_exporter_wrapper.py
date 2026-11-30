"""Verify a full-K section against the pinned reference_hw source module's host-visible output."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch
from torch import nn

SOURCE_REVISION = "6400f1258dadc7c14ce623320062adda42cd826f"
SOURCE_FILES = (
    "algos/__init__.py", "algos/base.py", "mxu/__init__.py", "mxu/accum_backends.py", "mxu/accum_torch.py",
    "reference/__init__.py", "reference/native_fp8.py", "reference/ref_attention.py", "reference/ref_loader.py",
    "reference/ref_numerics.py", "reference/ref_profile.py",
)
SOURCE_DIGEST = "91b18cda38c22f1218dffbc06baf82a9e3b7a18e2439c6cd737ba85e2fa4072b"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(section, bundle, exporter_root, dtype, stride, padding):
    src = (exporter_root / "src").resolve()
    files = {f: sha(src / f) for f in SOURCE_FILES}
    if hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != SOURCE_DIGEST:
        raise ValueError(f"expected the reference_hw sources from atlas-torchao {SOURCE_REVISION}")
    sys.path.insert(0, str(src))
    from mxu.accum_backends import get_accumulator
    from reference.ref_attention import quantize_conv2d
    from reference.ref_numerics import e4m3_unpack, po2_scale_exp
    from reference.ref_profile import quantize_reference

    section_files = json.loads((section / "section.json").read_text())["files_sha256"]
    session = json.loads((section / "model/check.json").read_text())
    inputs = {"source.json": section_files["source.json"], "model/check.json": section_files["model/check.json"],
              "model/readback.bf16le": session["output_sha256"], "capture/tensors.npz": session["tensors_sha256"]}
    if any(sha(section / name) != digest for name, digest in inputs.items()):
        raise ValueError("section source, numerical payload or simulator readback differs from its receipt")
    source = json.loads((section / "source.json").read_text())
    if not source["complete_reduction"] or source["bundle_sha256"] != sha(bundle / "bundle.json"):
        raise ValueError("expected the complete-K section and its originating model2MLIR bundle")
    program = next(p for p in json.loads((bundle / "bundle.json").read_text())["programs"]
                   if p["name"] == source["program"])
    data = bundle / "programs" / program["name"]
    if any(sha(data / name) != program["files"][name]["sha256"] for name in ("weights.safetensors", "inputs.npz")):
        raise ValueError("source activation or parameter file differs from the bound parent bundle")
    fqn = source["provenance"]["prov.fqn"]
    op = source["provenance"]["prov.aten"]
    conv = op == "aten.convolution.default"
    if not conv and op not in ("aten.mm.default", "aten.addmm.default", "aten.linear.default"):
        raise ValueError(f"cannot reconstruct a Linear or Conv2d site from {op}")
    if conv != (stride is not None):
        raise ValueError("supply the source convolution stride only for a convolution")
    weights = {arg["target"]: arg["key"] for arg in program["arguments"] if arg["kind"] == "parameter"}
    with safe_open(data / "weights.safetensors", framework="pt") as state:
        weight = state.get_tensor(weights[fqn + ".weight"]).to(dtype)
        bias = state.get_tensor(weights[fqn + ".bias"]).to(dtype) if fqn + ".bias" in weights else None
    with np.load(section / "capture/tensors.npz", allow_pickle=False) as tensors:
        logical_lhs = torch.from_numpy(tensors["lhs"])
        k = logical_lhs.shape[1]
        codes = [torch.from_numpy(tensors[key][:, :k]) for key in ("lhs_fp8", "rhs_fp8")]
        lhs_exponent, rhs_exponent = (int(tensors[n]) for n in ("lhs_exponent", "rhs_exponent"))
        exponent = lhs_exponent + rhs_exponent
    dependencies = [group for group in source["parent_operand_arguments"] if any(a["kind"] == "input" for a in group)]
    if len(dependencies) != 1:
        raise ValueError("cannot identify the source activation")
    if len(dependencies[0]) == 1:
        with np.load(data / "inputs.npz", allow_pickle=False) as inputs:
            x = torch.from_numpy(inputs[dependencies[0][0]["key"]]).to(dtype)
    else:
        # A computed activation in the capsule suffices only when it retains every observed row.
        if list(logical_lhs.shape) != source["observer_operand_shapes"][0]:
            raise ValueError("the full computed activation is required for source selection of the scale")
        x = logical_lhs.to(dtype)
    if conv:
        layer = nn.Conv2d(weight.shape[1], weight.shape[0], weight.shape[-2:], stride=stride,
                          padding=padding, bias=bias is not None, dtype=dtype)
        patches = torch.nn.functional.unfold(x, weight.shape[-2:], padding=padding, stride=stride)
        observed = patches.transpose(1, 2).reshape(-1, k)
    else:
        layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, dtype=dtype)
        observed = x.reshape(-1, k)
    torch.testing.assert_close(observed[:32].bfloat16(), logical_lhs.bfloat16(), rtol=0, atol=0)
    if list(observed.shape) != source["observer_operand_shapes"][0]:
        raise ValueError("reconstructed original-module activation has a different shape")
    layer.weight = nn.Parameter(weight, requires_grad=False)
    if bias is not None:
        layer.bias = nn.Parameter(bias, requires_grad=False)
    module = nn.Module()
    module.add_module("site", layer)
    readback_path = section / "model/readback.bf16le"
    words = np.fromfile(readback_path, dtype="<u2").reshape(32, 32)
    observed_product = torch.from_numpy(words).view(torch.bfloat16).float().mul(2. ** exponent).to(dtype)
    if bias is not None:
        observed_product = observed_product + bias[:32]
    visits = []

    def selected_product(a, w, b=None, static=False):
        # The original wrapper has already chosen both exponents and encoded every operand.
        # Only calculate requested output lanes; their ordered K reduction stays complete.
        if b is not None:
            raise ValueError("a source bias cannot seed the MXU1 contraction")
        act = a.reshape(-1, k)
        for encoded, real in zip(codes, (act, w), strict=True):
            torch.testing.assert_close(e4m3_unpack(encoded), real[:32], rtol=0, atol=0)
        accumulator = get_accumulator("ipt", "torch", compile=False)
        selected = accumulator(act[:32].contiguous(), w[:32].contiguous(), None, static=False)
        np.testing.assert_array_equal(selected.bfloat16().view(torch.uint16).numpy(), words, strict=True)
        result = selected.new_zeros((act.shape[0], w.shape[0]))
        result[:32, :32] = selected
        visits.append(True)
        return result.reshape(*a.shape[:-1], w.shape[0])

    select = quantize_conv2d if conv else quantize_reference
    if select(module, skip=(), fm_factory=lambda: selected_product)["quantized"] != 1:
        raise ValueError("the pinned source implementation declined this module")
    if int(po2_scale_exp(observed)) != lhs_exponent or int(module.site.weight_scale_exp) != rhs_exponent:
        raise ValueError("the upstream source module selected different full-operand scales")
    with torch.no_grad():
        y = module.site(x)
    if conv:
        y = y.permute(0, 2, 3, 1)
    y = y.reshape(-1, weight.shape[0])[:32, :32].contiguous()
    if len(visits) != 1 or not torch.equal(observed_product.view(torch.uint8), y.view(torch.uint8)):
        raise ValueError("host post-cast and source bias differ from the upstream wrapper")
    return {"site": fqn, "profile": "reference_hw, torch IPT, no algorithm and no skip",
            "source_revision": SOURCE_REVISION, "source_files": files, "source_bundle_sha256": source["bundle_sha256"],
            "section_sha256": sha(section / "section.json"), "readback_sha256": sha(readback_path),
            "wrapper": type(module.site).__name__, "dtype": str(y.dtype), "source_bias": bias is not None,
            "conv_stride": stride, "conv_padding": padding if conv else None,
            "logical_k": k, "checked_raw_words": 1024, "checked_final_values": y.numel(),
            "upstream_final_sha256": hashlib.sha256(y.view(torch.uint8).numpy().tobytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("section", "bundle", "exporter-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), required=True)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--padding", default=0, type=int)
    args = parser.parse_args()
    result = check(args.section, args.bundle, args.exporter_root, getattr(torch, args.dtype), args.stride, args.padding)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
