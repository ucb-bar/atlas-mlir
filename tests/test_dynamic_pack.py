"""Run the emitted host pack against the independent TorchAO reference."""

import ctypes
import shutil
import subprocess

import pytest

from atlas_mlir_native.static_quantize import emit_pack


@pytest.mark.parametrize("repeat,transpose", [(1, False), (8, True)])
def test_live_head_exponents_and_e4m3_bits(tmp_path, repeat, transpose):
    torch = pytest.importorskip("torch")
    reference = pytest.importorskip("reference.ref_numerics")
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("host C compiler is unavailable")
    # Include separate all-zero, subnormal, Inf/NaN, and high-amplitude heads.
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).reshape(512, 8, 16)
    values = values.view(torch.bfloat16)
    logical = values.repeat_interleave(repeat, dim=0)
    expected, exponents = reference.quantize(logical, (-2, -1))
    if transpose:
        expected = expected.transpose(-2, -1).contiguous()
    codes = torch.empty_like(expected)
    scales = torch.empty_like(exponents)
    source = tmp_path / "pack.c"
    library = tmp_path / "pack.so"
    source.write_text(emit_pack("pack", count=logical.numel(), groups=logical.shape[0], fixed=None, dtype="bf16",
                                group_repeat=repeat, transpose=(8, 16) if transpose else None))
    subprocess.run([cc, "-O2", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    callback = ctypes.CDLL(str(library)).pack
    pointers = ctypes.c_void_p
    callback.argtypes = [pointers, ctypes.POINTER(pointers), ctypes.POINTER(pointers)]
    callback.restype = ctypes.c_int
    assert callback(None, (pointers * 1)(values.data_ptr()), (pointers * 2)(codes.data_ptr(), scales.data_ptr())) == 0
    assert torch.equal(scales, exponents)
    assert torch.equal(codes, expected)


def test_projection_aliases_and_public_returns(tmp_path):
    import json
    from types import SimpleNamespace

    from m2m.ir.text import module_to_text
    from xdsl.dialects.builtin import ModuleOp, StringAttr, TensorType, bf16, i8, i32
    from xdsl.dialects.func import FuncOp, ReturnOp
    from xdsl.ir import Block, Region

    from atlas_mlir_native.authored_quantizers import deployment_quantizers
    from atlas_mlir_native.mixed_authored import TypedSource
    from atlas_mlir_native.source_ops import QuantizeActOp

    tensor = TensorType(bf16, (1, 4))
    codes, exponent = TensorType(i8, (1, 4)), TensorType(i32, ())
    block = Block(arg_types=[tensor])
    ops = []
    for site, shift in (("query", -2), ("key", -2), ("value", -1)):
        attrs = {key: StringAttr(value) for key, value in
                 dict(code_dtype="uint8", exponent_dtype="int32", weight_format="atlas_e4m3").items()}
        attrs.update({f"m2m.literal.{key}": StringAttr(json.dumps(value)) for key, value in
                      dict(mode="static", reduce="tensor", rule="ref", code_dtype="uint8", static_exp=shift).items()})
        attrs["m2m.fx_node"] = StringAttr(site)
        ops.append(QuantizeActOp.create(operands=[block.args[0]], result_types=[codes, exponent], attributes=attrs))
    outputs = [ops[0].codes, ops[1].codes, ops[1].exponent, ops[2].exponent]
    block.add_ops([*ops, ReturnOp(*outputs)])
    module = ModuleOp([FuncOp.from_region("forward", [tensor], [v.type for v in outputs], Region(block))])
    module.verify()
    path = tmp_path / "source.mlir"
    path.write_text(module_to_text(module))
    adapter = TypedSource(path)
    regions, graph, returns, folds, stats = deployment_quantizers(SimpleNamespace(adapter=adapter), adapter.inputs)
    assert stats == dict(source_quantizers=3, reused_calls=1, reused_elements=4)
    assert len(regions) == len(graph.steps) == 2 and not folds
    assert returns == ["op0_0", "op0_0", "op0_1", "op2_1"]
    assert graph.steps[0].outputs == ("op0_0", "op0_1")
    assert set(returns).isdisjoint(slot for step in graph.steps for slot in step.release)
