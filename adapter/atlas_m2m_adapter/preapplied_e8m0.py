"""Bind a preapplied TorchAO E8M0 ExportedProgram to Atlas native calls.

This is an opt-in intake boundary. It reinterprets immutable FP8 weight bytes as
uint8 codes; it does not requantize weights or infer missing scale policy.
"""

from __future__ import annotations

import hashlib
import json

import torch

from .adapter import _calls, tensor_record


def _sha(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def build_manifest(
    program: torch.export.ExportedProgram,
    *,
    selected_scale_codes: dict[str, tuple[int, int] | list[int]],
    source_weight_sha256: dict[str, str],
    source_export_sha256: str,
    quantization_id: str,
    quantization_plan_sha256: str,
) -> dict:
    """Make a source-identity and byte-bound manifest for captured native calls.

    The caller must independently pin the three source digests and record raw
    FP8 weight SHA values before replacing TorchAO modules with their native
    source view. Every captured site must match that immutable record.
    """
    from m2m.capture.trace import snapshot_exported_program

    if any(not _sha(value) for value in
           (source_export_sha256, quantization_id, quantization_plan_sha256)):
        raise ValueError("preapplied E8M0 source identity needs three SHA-256 values")
    observed = snapshot_exported_program(program, stage="original")["sha256"]
    if observed != source_export_sha256:
        raise ValueError("preapplied E8M0 native ExportedProgram differs from selected graph")
    if not selected_scale_codes or set(source_weight_sha256) != set(selected_scale_codes):
        raise ValueError("preapplied E8M0 site and source-weight census differs")
    selected = {}
    for site, codes in selected_scale_codes.items():
        if (not isinstance(site, str) or not site or not isinstance(codes, (tuple, list))
                or len(codes) != 2 or any(type(code) is not int or not 95 <= code <= 159 for code in codes)
                or not _sha(source_weight_sha256[site])):
            raise ValueError(f"invalid preapplied E8M0 site, scale, or source-weight digest: {site}")
        selected[site] = tuple(codes)

    state = dict(program.state_dict)
    state.update(dict(program.named_buffers()))
    tensors = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise ValueError(f"preapplied E8M0 lifted state must be a CPU tensor: {name}")
        tensors[name] = tensor_record(value)
    inputs = {str(spec.target) for spec in program.graph_signature.input_specs
              if hasattr(spec.arg, "name") and spec.target is not None}
    buffers = {name: {"source_name": name, **record} for name, record in tensors.items() if name in inputs}
    policy = {"sites": {
        site: {"status": "quantized", "kind": "linear",
               "weight": {"codes": f"{site}.weight_codes", "scale_exp": f"{site}.weight_scale_exp"}}
        for site in selected
    }}
    for site, (act_code, weight_code) in selected.items():
        weight = state.get(f"{site}.weight_codes")
        exponent = state.get(f"{site}.weight_scale_exp")
        if weight is None or exponent is None:
            continue  # Site is outside this captured stage; _calls must not reference it.
        if (weight.dtype != torch.uint8 or tensor_record(weight)["sha256"] != source_weight_sha256[site]
                or exponent.dtype != torch.int32 or exponent.numel() != 1
                or int(exponent.item()) != weight_code - 127):
            raise ValueError(f"preapplied E8M0 raw weight or exponent differs: {site}")
    calls = _calls(program, policy, buffers)
    native_sites = {row["site_id"] for row in calls}
    for row in calls:
        act_code = selected[row["site_id"]][0]
        if row["target"] == "atlas.quantize_act.default":
            literals = row["literals"]
            if (literals.get("mode"), literals.get("reduce"), literals.get("rule"),
                    literals.get("code_dtype"), literals.get("static_exp"), literals.get("rows")) != (
                        "static", "tensor", "ref", "uint8", act_code - 127, 1):
                raise ValueError(f"preapplied E8M0 activation policy differs: {row['site_id']}")
    manifest = {
        "schema": "m2m.quantization_manifest.v2", "adapter_id": "atlas_fp8",
        "source_kind": "torchao_e8m0_preapplied", "source_export_sha256": source_export_sha256,
        "quantization_id": quantization_id, "quantization_plan_sha256": quantization_plan_sha256,
        "sites": [
            {"site_id": site, "status": "quantized" if site in native_sites else "skipped",
             "kind": "linear", **({"execution_route": "atlas.native_fp8"} if site in native_sites
                                   else {"reason": "outside captured stage"})}
            for site in selected
        ],
        "atlas": {"schema": "atlas.m2m_adapter.v1", "storage": "uint8",
                  "calls": calls, "buffers": buffers, "source_tensors": tensors,
                  "weight_conversion_performed": False, "pack_fold_performed": False,
                  "source_weight_fp8_sha256": source_weight_sha256},
    }
    json.dumps(manifest, sort_keys=True, allow_nan=False)
    return manifest


def manifest_digest(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()
