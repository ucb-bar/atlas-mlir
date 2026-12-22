"""Checks for the ResNet full-forward verification and host restoration."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.merlin_models.resnet50.run import DeviceContractions, compare
from atlas_mlir_native.mixed_linalg import normalization


def test_exporter_hook_uses_physical_nt_operands_and_separate_scale():
    class OneCall:
        def contract(self, a, w):
            assert a.shape == (6, 32) and w.shape == (17, 32)
            assert a[0, 0] == 0x42 and w[1, 0] == 0x38
            return torch.full((6, 17), 3., dtype=torch.bfloat16)

    a = torch.zeros(2, 3, 32, dtype=torch.uint8)
    w = torch.zeros(17, 32, dtype=torch.uint8)
    a[0, 0, 0], w[1, 0] = 0x42, 0x38
    hook = DeviceContractions(OneCall())
    y = hook.linear(a, torch.tensor(-4), w, torch.tensor(1), torch.float32, "projection")
    torch.testing.assert_close(y, torch.full((2, 3, 17), 3. / 8), atol=0, rtol=0)
    assert hook.calls[0]["scale_exponents"] == [-4, 1]


def test_comparison_rejects_unchanged_logits_from_different_intermediate(tmp_path):
    output = np.full((1, 1000), 1.5, dtype=np.float32)
    receipt = {"bundle_sha256": "bundle", "input_sha256": "input", "source_revision": "exporter",
               "source_files": {}, "fp32_logits_sha256": "clean", "captured_contractions": [],
               "logits_sha256": hashlib.sha256(output.tobytes()).hexdigest()}
    for engine in ("reference", "device"):
        directory = tmp_path / engine
        directory.mkdir()
        if engine == "device":
            (directory / "execution.json").write_bytes(b"{}")
            receipt["execution_sha256"] = hashlib.sha256(b"{}").hexdigest()
        (directory / "forward.json").write_text(json.dumps({
            **receipt, "engine": engine, "layers": [{"site": "conv1", "output_sha256": engine}]}))
        np.save(directory / "logits.npy", output, allow_pickle=False)
    with pytest.raises(ValueError, match="layers differ"):
        compare(tmp_path / "reference", tmp_path / "device", tmp_path / "comparison.json")


def test_normalization_checks_math_before_calling_native_host():
    from types import SimpleNamespace
    from m2m.ir.decompositions import decompose_batch_norm_inference
    from xdsl.dialects.builtin import TensorType, f32
    from xdsl.ir import Block

    image, channels = TensorType(f32, [1, 3, 4, 4]), TensorType(f32, [3])
    block = Block(arg_types=[image] + [channels] * 4)
    result = decompose_batch_norm_inference(list(block.args), {"val": SimpleNamespace(shape=(1,3,4,4)), "_fx_ssa_args": dict(enumerate(block.args))}, "norm")
    x, gain, bias, mean, var = block.args
    assert normalization(result.ops)[:5] == [x, mean, var, gain, bias]
    # Keep every provenance tag and operator name; corrupt the edge var + eps.
    add_var = result.ops[5]
    add_var.operands = [add_var.inputs[0], add_var.inputs[0], add_var.outputs[0]]
    with pytest.raises(ValueError, match="math, axes or edges"):
        normalization(result.ops)
