"""Bind a preapplied TorchAO E8M0 ExportedProgram to Atlas native calls.

This is an opt-in intake boundary. It reinterprets immutable FP8 weight bytes as
uint8 codes; it does not requantize weights or infer missing scale policy.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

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
    attention_sites: dict[str, dict] | None = None,
    attention_policy_sha256: str | None = None,
    attention_source_export_sha256: str | None = None,
    patch_sites: dict[str, dict] | None = None,
    patch_policy_sha256: str | None = None,
) -> dict:
    """Make a source-identity and byte-bound manifest for captured native calls.

    The caller must independently pin the three source digests and record raw
    FP8 weight SHA values before replacing TorchAO modules with their native
    source view. Every captured site must match that immutable record.

    ``patch_sites`` names patch Conv2d sites lowered to one qlinear by the
    model2MLIR patch view. Their FP8 packing is a separately identified policy
    outside the TorchAO Linear plan: each needs ``codes`` (activation, weight)
    and ``weight_fp8_sha256``, and the policy file digest must be pinned.
    """
    from m2m.capture.trace import snapshot_exported_program

    if any(not _sha(value) for value in
           (source_export_sha256, quantization_id, quantization_plan_sha256)):
        raise ValueError("preapplied E8M0 source identity needs three SHA-256 values")
    observed = snapshot_exported_program(program, stage="original")["sha256"]
    if observed != source_export_sha256:
        raise ValueError("preapplied E8M0 native ExportedProgram differs from selected graph")
    if (not selected_scale_codes and not attention_sites
            or set(source_weight_sha256) != set(selected_scale_codes)):
        raise ValueError("preapplied E8M0 site and source-weight census differs")
    selected = {}
    for site, codes in selected_scale_codes.items():
        if (not isinstance(site, str) or not site or not isinstance(codes, (tuple, list))
                or len(codes) != 2 or any(type(code) is not int or not 95 <= code <= 159 for code in codes)
                or not _sha(source_weight_sha256[site])):
            raise ValueError(f"invalid preapplied E8M0 site, scale, or source-weight digest: {site}")
        selected[site] = tuple(codes)
    attention_sites = attention_sites or {}
    if attention_sites:
        if (not _sha(attention_policy_sha256) or not _sha(attention_source_export_sha256)
                or set(attention_sites) & set(selected)):
            raise ValueError("native attention requires a disjoint source-bound policy")
        for site, rules in attention_sites.items():
            if (not isinstance(site, str) or not site or not isinstance(rules, dict)
                    or set(rules) != {"q", "k", "p", "v"}
                    or any(type(code) is not int or not 95 <= code <= 159
                           for code in rules.values())):
                raise ValueError(f"invalid preapplied attention site or scale policy: {site}")

    patch_sites = patch_sites or {}
    patches = {}
    if patch_sites:
        if (not _sha(patch_policy_sha256) or set(patch_sites) & set(selected)
                or set(patch_sites) & set(attention_sites)):
            raise ValueError("native patch convolution requires a disjoint source-bound policy")
        for site, rule in patch_sites.items():
            codes = rule.get("codes") if isinstance(rule, dict) else None
            if (not isinstance(site, str) or not site or set(rule) != {"codes", "weight_fp8_sha256"}
                    or not isinstance(codes, (tuple, list)) or len(codes) != 2
                    or any(type(code) is not int or not 95 <= code <= 159 for code in codes)
                    or not _sha(rule["weight_fp8_sha256"])):
                raise ValueError(f"invalid preapplied patch convolution site or scale policy: {site}")
            patches[site] = tuple(codes)
    elif patch_policy_sha256 is not None:
        raise ValueError("patch convolution policy digest has no selected site")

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
    policy["sites"].update({site: {"status": "quantized", "kind": "attention"}
                            for site in attention_sites})
    # A patch view is one qlinear over exact receptive fields: same call
    # binding as Linear, distinct policy identity in the manifest.
    policy["sites"].update({
        site: {"status": "quantized", "kind": "linear",
               "weight": {"codes": f"{site}.weight_codes", "scale_exp": f"{site}.weight_scale_exp"}}
        for site in patches
    })
    expected_weights = {**source_weight_sha256,
                        **{site: rule["weight_fp8_sha256"] for site, rule in patch_sites.items()}}
    for site, (act_code, weight_code) in {**selected, **patches}.items():
        weight = state.get(f"{site}.weight_codes")
        exponent = state.get(f"{site}.weight_scale_exp")
        if weight is None or exponent is None:
            if site in patches:
                raise ValueError(f"selected patch convolution is outside the captured stage: {site}")
            continue  # Site is outside this captured stage; _calls must not reference it.
        if (weight.dtype != torch.uint8 or tensor_record(weight)["sha256"] != expected_weights[site]
                or exponent.dtype != torch.int32 or exponent.numel() != 1
                or int(exponent.item()) != weight_code - 127):
            raise ValueError(f"preapplied E8M0 raw weight or exponent differs: {site}")
    calls = _calls(program, policy, buffers)
    native_sites = {row["site_id"] for row in calls}
    attention_counts = {site: {"qk": 0, "pv": 0, "q": 0, "k": 0, "p": 0, "v": 0}
                        for site in attention_sites}
    for row in calls:
        if row["target"] == "atlas.quantize_act.default":
            literals = row["literals"]
            site = row["site_id"]
            tag = literals.get("tag", "")
            if site in attention_sites:
                role = tag.rpartition(":")[2]
                if tag != f"{site}:{role}" or role not in attention_sites[site]:
                    raise ValueError(f"preapplied E8M0 attention quantizer tag differs: {site}")
                attention_counts[site][role] += 1
                act_code = attention_sites[site][role]
            else:
                if tag:
                    raise ValueError(f"preapplied E8M0 linear quantizer tag differs: {site}")
                act_code = (patches.get(site) or selected[site])[0]
            if (literals.get("mode"), literals.get("reduce"), literals.get("rule"),
                    literals.get("code_dtype"), literals.get("static_exp"), literals.get("rows")) != (
                        "static", "tensor", "ref", "uint8", act_code - 127, 1):
                raise ValueError(f"preapplied E8M0 activation policy differs: {row['site_id']}")
        elif row["target"] in {"atlas.qk_matmul.default", "atlas.pv_matmul.default"}:
            site = row["site_id"]
            kind = "qk" if row["target"] == "atlas.qk_matmul.default" else "pv"
            if site not in attention_counts:
                raise ValueError(f"native attention contraction has no selected policy: {site}")
            attention_counts[site][kind] += 1
    if any(any(count != 1 for count in row.values()) for row in attention_counts.values()):
        raise ValueError("native attention call census differs from one QK/PV pair per site")
    patch_counts = Counter((row["site_id"], row["target"]) for row in calls if row["site_id"] in patches)
    if (any(patch_counts[(site, target)] != 1 for site in patches
            for target in ("atlas.quantize_act.default", "atlas.qlinear.default"))
            or len(patch_counts) != 2 * len(patches)):
        raise ValueError("native patch convolution census differs from one quantizer/qlinear pair per site")
    manifest = {
        "schema": "m2m.quantization_manifest.v2", "adapter_id": "atlas_fp8",
        "source_kind": "torchao_e8m0_preapplied", "source_export_sha256": source_export_sha256,
        "quantization_id": quantization_id, "quantization_plan_sha256": quantization_plan_sha256,
        "sites": [
            {"site_id": site, "status": "quantized" if site in native_sites else "skipped",
             "kind": "attention" if site in attention_sites else "linear",
             **({"execution_route": "atlas.native_fp8"} if site in native_sites
                                   else {"reason": "outside captured stage"})}
            for site in [*selected, *attention_sites]
        ] + [
            {"site_id": site, "status": "quantized", "kind": "patch_conv2d_as_linear",
             "execution_route": "atlas.native_fp8"}
            for site in patches
        ],
        "atlas": {"schema": "atlas.m2m_adapter.v1", "storage": "uint8",
                  "calls": calls, "buffers": buffers, "source_tensors": tensors,
                  "weight_conversion_performed": False, "pack_fold_performed": False,
                  "source_weight_fp8_sha256": source_weight_sha256},
    }
    if attention_sites:
        manifest["attention"] = {
            "source_export_sha256": attention_source_export_sha256,
            "policy_sha256": attention_policy_sha256,
            "static_scale_codes": attention_sites,
        }
    if patches:
        manifest["patch_conv"] = {
            "policy_sha256": patch_policy_sha256,
            "static_scale_codes": {site: list(codes) for site, codes in patches.items()},
            "source_weight_fp8_sha256": {site: rule["weight_fp8_sha256"] for site, rule in patch_sites.items()},
        }
    json.dumps(manifest, sort_keys=True, allow_nan=False)
    return manifest


def manifest_digest(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()
