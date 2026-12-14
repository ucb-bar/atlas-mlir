"""Exercise the Merlin module quantizer and the native FP8 deployment boundary."""

import os
from pathlib import Path

import pytest
import torch

from atlas_mlir_native.torchao_linear import linear_config
from merlin.contracts import load_design
from merlin.oot.repository.torchao_adapter import build_quantizer, quantization_profile


SPEC = Path(os.environ.get("MERLIN_OOT_DESIGN", Path(__file__).resolve().parents[2] / "merlin/examples/designs/atlas/spec"))
MAPPING = "mxu1_matmul"


def inputs():
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64)).bfloat16().eval()
    with torch.no_grad():
        model[0].weight[32:].mul_(4)
    return model, [(torch.randn(32, 32, dtype=torch.bfloat16),) for _ in range(2)]


def test_policy_and_scale_guards():
    model, samples = inputs()
    design = load_design(SPEC)
    profile = quantization_profile(SPEC, MAPPING, design_sha256=design.sha256)
    assert profile["policy"] == design.reduction_policy(MAPPING)
    with pytest.raises(ValueError, match="calibration"):
        build_quantizer(SPEC, MAPPING, design_sha256=design.sha256, model=model,
                        calibration_inputs=samples, exponents=(-2.5, [1] * 64))
    with torch.no_grad():
        model[0].weight.fill_(2. ** -65)
    with pytest.raises(ValueError, match="exponent"):
        linear_config(design, MAPPING, model, [(torch.full_like(samples[0][0], 2. ** -65),)])
    with pytest.raises(ValueError, match="finite"):
        linear_config(design, MAPPING, model, [(torch.full_like(samples[0][0], float("nan")),)])
    design.software["mappings"][MAPPING]["transpose_weights"] = False
    with pytest.raises(ValueError, match="incompatible"):
        linear_config(design, MAPPING, model, samples)


def test_subnormal_restoration_refused():
    model = torch.nn.Sequential(torch.nn.Linear(32, 32, bias=False)).bfloat16().eval()
    x = torch.zeros(32, 32, dtype=torch.bfloat16)
    x[:, :3] = torch.tensor([2. ** -66, 2. ** -58, 0])
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].weight[:, :3] = torch.tensor([2. ** -67, 0, 2. ** -59])
    with pytest.raises(ValueError, match="restoration"):
        linear_config(load_design(SPEC), MAPPING, model, [(x,)])


def test_changed_restored_domain_refused_before_calibration():
    model, samples = inputs()
    design = load_design(SPEC)
    design.reduction_policy(MAPPING)["scale"]["restored_domain"] = "finite"
    with pytest.raises(ValueError, match="incompatible anchored Linear mapping"):
        linear_config(design, MAPPING, model, samples)


def test_changed_code_domain_refused_before_calibration():
    model, samples = inputs()
    design = load_design(SPEC)
    encoding = design.reduction_policy(MAPPING)["encoding"]
    encoding["admitted_codes"] = [[0, 0], [8, 125], [136, 254]]
    with pytest.raises(ValueError, match="incompatible anchored Linear mapping"):
        linear_config(design, MAPPING, model, samples)
