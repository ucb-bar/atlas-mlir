"""Frozen Linear weights for Merlin's anchored dot, exported through the native FP8 frontend."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torchao.core.config import AOBaseConfig
from torchao.quantization import quantize_
from torchao.quantization.quant_api import FqnToConfig
from torchao.quantization.transform_module import register_quantize_module_handler

from .mxu1_capture import QuantizePair
from .tile_abi import MAPPING


@dataclass
class LinearConfig(AOBaseConfig):
    name: str
    algorithm: object
    exponents: torch.Tensor


@register_quantize_module_handler(LinearConfig)
def _freeze(linear, config):
    import algos
    from reference.ref_profile import RefQuantLinear

    with algos.active(config.algorithm):
        layer = RefQuantLinear(linear, config.name)
    codes = QuantizePair.encode(linear.weight.detach(), torch.exp2(-config.exponents.float()))
    if (layer.weight_scale_exp.dtype != torch.int32 or not torch.equal(layer.weight_scale_exp, config.exponents)
            or not torch.equal(layer.weight_codes, codes.view(torch.uint8))):
        raise ValueError(f"{config.name}: exported weights disagree with the selected TorchAO encoding")
    return layer


def _check_scale(value, limits):
    if value.dtype != torch.int32 or value.min() < limits[0] or value.max() > limits[1]:
        raise ValueError("operand or paired exponent outside the selected scale domain")


@torch.no_grad()
def linear_config(design, mapping, model, samples):
    from atlas_mlir.torchao import activate
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    if mapping != MAPPING or signature is None or not signature.seeded:
        raise ValueError("incompatible anchored Linear mapping")
    _, rows, _ = signature.mnk
    policy = design.reduction_policy(mapping)
    scale, encoding = policy["scale"], policy["encoding"]
    if (rows != design.software["configuration"]["tile"]
            or encoding["finite_max"] != torch.finfo(torch.float8_e4m3fn).max or encoding["rounding"] != "rne"
            or encoding["underflow"] != "flush_after_rounding" or encoding["zero"] != "positive"
            or scale["kind"] != "power_of_two" or scale["constant_over"] != "reduction"
            or scale["restore"] != "after_last_readout" or scale["bias"] != "after_output_cast"
            or scale.get("restored_domain") != "finite_normal_or_zero"):
        raise ValueError("incompatible anchored Linear mapping or encoding")

    layers = {name: layer for name, layer in model.named_modules() if type(layer) is torch.nn.Linear}
    if not layers or "" in layers or model.training:
        raise ValueError("expected an evaluation model with named Linear layers")
    activate()
    import algos

    algorithm = algos.make(f"granularity:w=panel,a=defer,attn=defer,rows={rows},rule=ref+static_calib")
    _, static = algorithm.members
    samples = tuple(samples)
    if any(not torch.isfinite(arg).all() for sample in samples for arg in sample):
        raise ValueError("expected finite calibration samples")
    static.calibrate(model, samples, lambda module, args: module(*args))
    top = math.floor(math.log2(encoding["finite_max"]))
    configs = {}
    for name, layer in layers.items():
        if name not in static.exps or any(
                t.dtype != torch.bfloat16 or t.device.type != "cpu" or not torch.isfinite(t).all()
                for t in layer.parameters()):
            raise ValueError(f"{name}: expected calibrated, finite CPU BF16 Linear")
        peaks = torch.stack([panel.abs().amax() for panel in layer.weight.split(rows)]).float()
        exp = torch.where(peaks == 0, 0, torch.frexp(peaks).exponent - 1 - top)
        ws = exp.repeat_interleave(rows)[:layer.out_features, None]
        if type(static.exps[name]) is not int:
            raise ValueError(f"{name}: expected an integer activation exponent")
        xs = torch.tensor(static.exps[name], dtype=torch.int32)
        _check_scale(xs, scale["exponent"])
        _check_scale(ws, scale["exponent"])
        paired = xs + ws
        _check_scale(paired, scale["sum"])
        # Model 47 bounds nonzero K32 readout magnitudes by [2^-26, 2^32].
        if paired.min() < -100 or paired.max() > 95:
            raise ValueError(f"{name}: exponent sum outside [-100, 95] for normal or zero BF16 restoration")
        configs[name] = LinearConfig(name, algorithm, ws)
    return FqnToConfig(configs)


def export_linear(model, samples, spec, out):
    """Quantize a fresh evaluation model in place and save a verified native bundle."""
    from merlin.contracts import load_design
    from merlin.oot.repository.torchao_adapter import build_quantizer

    samples = tuple(samples)
    design = load_design(Path(spec))
    config = build_quantizer(spec, MAPPING, design_sha256=design.sha256, model=model, calibration_inputs=samples)
    from exporter import fx_export, quant_export
    from scripts.tile_flow import verify_bundle

    quantize_(model, config, filter_fn=None)
    algorithm = next(iter(config.fqn_to_config.values())).algorithm
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    weights = root / "export"
    manifest = quant_export.export(
        model, weights, mode="ref_conv", report={"algo": algorithm.record()}, algo=algorithm,
        algo_spec=algorithm.spec, calib_batches=samples, calib_record={"n_samples": len(samples)},
        extra_provenance={"design_sha256": design.sha256, "mapping": MAPPING})
    provenance = {"export_dir": str(weights.resolve()),
                  "export_manifest_sha256": quant_export.sha256_file(weights / "manifest.json"),
                  "export_provenance": manifest["provenance"], "export_recipe": manifest["recipe"],
                  "capture_source": fx_export._capture_source()}
    policy = json.loads((weights / "policy.json").read_text())
    fx_export.capture_fx(model.eval(), samples, root / "fx", policy=policy, provenance=provenance,
                         native_fp8="uint8", fresh_process=True)
    result = verify_bundle.run(weights, root / "fx", root / "verify_bundle.json")
    if not result["ok"]:
        raise ValueError(f"Linear bundle failed verification: {result['failed']}")
