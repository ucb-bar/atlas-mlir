"""Exercise cache wiring, immutable bindings, and teacher-forced token selection."""
from pathlib import Path
import sys

import numpy as np
import pytest
from atlas_mlir_native.mixed import MixedProgram, _describe
from m2m.ir.text import module_to_text, parse_module
from merlin.verification.reference import evaluate, storage_dtype
from xdsl.dialects.builtin import ModuleOp, TensorType, bf16, i64
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.dialects.tensor import ExtractSliceOp
from xdsl.ir import Block, Region

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/merlin_models/tiny_llama"))
import compose_native as native


def phase_fixture(path, *, decode=False, changed_weight=False):
    length = 1 if decode else 2
    bf = storage_dtype("bf16")
    weight_type = TensorType(bf16, (1, 1, 2, 1))
    public_types = [TensorType(i64, (1, length)), *([TensorType(bf16, (1,))] * 3)]
    cache_type = TensorType(bf16, (1, 1, 4, 1))
    if decode:
        public_types.append(cache_type)
    public_types.extend([cache_type, cache_type])
    types = [weight_type, weight_type, *public_types]
    block = Block(arg_types=types)
    if decode:
        updates = [ExtractSliceOp.from_static_parameters(arg, [0, 0, 1, 0], [1, 1, 1, 1])
                   for arg in block.args[-2:]]
        block.add_ops(updates)
        returns = [block.args[2], *(op.result for op in updates)]
    else:
        returns = [block.args[2], *block.args[:2]]
    block.add_op(ReturnOp(*returns))
    func = FuncOp.from_region("forward", types, [value.type for value in returns], Region(block))
    path.write_text(module_to_text(ModuleOp([func])))
    names = [native.Binding("K", "constant"), native.Binding("V", "constant")]
    names += [native.Binding(f"x{i}", "input") for i in range(len(public_types))]
    weights = ([2, 99 if changed_weight else 3], [7, 11])
    values = [np.array(weight, dtype=bf).reshape(1, 1, 2, 1) for weight in weights]
    values.extend(np.zeros(t.get_shape(), dtype=np.int64 if t.element_type == i64 else bf) for t in public_types)
    if decode:
        values[6][0, 0, 2, 0] = 1
        # Prefill must override the captured decode cache completely.
        for cache in values[-2:]:
            cache.fill(42)
    adapter = native.ApplicationSource(path, arguments=names, values=values)
    manifest = {**_describe(adapter), "bundle_sha256": "b", "policy_sha256": "p"}
    return MixedProgram(adapter, manifest, path.name)


@pytest.mark.parametrize("change", ["none", "weight", "slot"])
def test_two_phase_session(tmp_path, change):
    prefill = phase_fixture(tmp_path / "p.mlir")
    decode = phase_fixture(tmp_path / "d.mlir", decode=True, changed_weight=change == "weight")
    teacher = np.array([[9]], np.int64)
    if change == "slot":
        decode.adapter.fixture[4].fill(0)
    kwargs = dict(prefill_token=prefill.fixture[0], decode_token=teacher, out=tmp_path)
    if change != "none":
        with pytest.raises(ValueError, match="immutable phase arguments differ|decode slot differs"):
            native.compose(prefill, decode, **kwargs)
        return
    adapter = native.compose(prefill, decode, **kwargs).adapter
    assert len(adapter.constants) == 2 and len(adapter.inputs) == 11
    args = dict(zip(adapter.inputs, adapter.fixture, strict=True)) | adapter.constants
    program = parse_module((tmp_path / "program.mlir").read_text())
    results = evaluate(program, [args[f"arg{i}"] for i in range(len(args))])
    assert [value.reshape(-1).tolist() for value in results] == [
        [0, 0], [2, 3, 0, 0], [7, 11, 0, 0], [9], [2, 3, 3, 0], [7, 11, 11, 0]]
