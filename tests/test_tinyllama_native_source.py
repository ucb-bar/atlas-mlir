"""Compare the entire imported source before binding same-typed lifted state."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest
import torch
from xdsl.dialects.func import FuncOp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.merlin_models.tiny_llama import prepare_native as native


class Affine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("positive", torch.tensor([0., 2.], dtype=torch.bfloat16))
        self.register_buffer("negative", torch.tensor([-0., -3.], dtype=torch.bfloat16))

    def forward(self, x):
        return (x + self.positive) - self.negative


@pytest.mark.parametrize("change", ["none", "host_op", "operand_edge", "argument_order", "argument_dtype"])
def test_bind_verified_saved_ir(tmp_path, monkeypatch, change):
    args = (torch.tensor([4., 5.], dtype=torch.bfloat16),)
    ep = torch.export.export(Affine(), args)
    model = tmp_path / "model.pt2"
    torch.export.save(ep, model)
    # Only phase authorization is replaced. Import verification and conversion use
    # the real serialized program and model2MLIR entry point.
    monkeypatch.setattr(native, "load_phase", lambda phase, bundle, policy: (torch.export.load(model), args))
    source = native.convert(ep, args)
    func, = [f for f in source.module.ops if isinstance(f, FuncOp)]
    del func.properties["arg_attrs"]
    mlir = native.module_to_text(source.module)
    if change == "host_op":
        assert '"arith.addf"' in mlir
        mlir = mlir.replace('"arith.addf"', '"arith.subf"', 1)
    elif change == "operand_edge":
        binary = next(op for op in source.module.walk() if op.name == "arith.subf")
        binary.operands = tuple(reversed(binary.operands))
        mlir = native.module_to_text(source.module)
    elif change.startswith("argument_"):
        original = native.convert

        def corrupt(*args, **kwargs):
            result = original(*args, **kwargs)
            if change == "argument_order":
                result.arguments[0], result.arguments[1] = result.arguments[1], result.arguments[0]
            else:
                arg = result.arguments[0]
                result.arguments[0] = replace(arg, value=arg.value.view(torch.int16))
            return result

        monkeypatch.setattr(native, "convert", corrupt)
    folder = tmp_path / "model2mlir"
    folder.mkdir()
    path = folder / "model.mlir"
    path.write_text(mlir)
    (folder / "import.json").write_text(json.dumps({
        "mlir_sha256": native.digest(path), "pt2_sha256": native.digest(model), "native_calls": [],
    }))
    out = tmp_path / "placement"
    out.mkdir()
    if change == "none":
        mixed = native.prepare(tmp_path, bundle_sha="bundle", policy_sha="policy", out=out)
        assert len(mixed.adapter.inputs) == 1 and len(mixed.adapter.returns) == 1
        assert len(mixed.adapter.constants) == 2
        values = [v.tobytes() for v in mixed.adapter.constants.values()]
        assert values == [v.detach().view(torch.uint16).numpy().tobytes() for v in Affine().buffers()]
    else:
        pattern = {"argument_order": "identity mismatch", "argument_dtype": "dtype or shape mismatch"}
        with pytest.raises(ValueError, match=pattern.get(change, "whole-program IR differs")):
            native.prepare(tmp_path, bundle_sha="bundle", policy_sha="policy", out=out)
        assert not (out / "program.json").exists()
