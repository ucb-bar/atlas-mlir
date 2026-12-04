"""Grouped-query attention with a typed KV broadcast and distinct query rows."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from m2m.ir.decompositions import _emit_reshape
from m2m.ir.text import module_to_text
from merlin.contracts import load_design
from merlin.verification.reference import storage_dtype
from xdsl.dialects.builtin import AffineMapAttr, ArrayAttr, DenseArrayBase, ModuleOp, StringAttr, TensorType, bf16, f32, i8, i32, i64
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp, YieldOp
from xdsl.dialects.tensor import EmptyOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap

from atlas_mlir_native.authored_application import _shared_kv_repeat, publish_application
from atlas_mlir_native.authored_quantizers import deployment_quantizers
from atlas_mlir_native.mixed import MixedProgram, _describe, digest
from atlas_mlir_native.mixed_authored import TypedSource
from atlas_mlir_native.source_ops import QKMatmulOp, QuantizeActOp
from test_grouped_publication import ROOT, expected_for
from test_wide_publication import build_record, pytestmark, replay


@pytest.mark.parametrize("m,n,k,repeat,unit_axis", [
    (1, 64, 65, 8, True), (3, 100, 33, 4, True), (8, 64, 35, 4, True),
    (32, 64, 65, 4, True), (1, 64, 65, 8, False), (32, 64, 65, 4, False),
])
def test_shared_heads_use_live_rows(tmp_path, monkeypatch, m, n, k, repeat, unit_axis):
    heads = 2 * repeat
    transpose = not unit_axis and m == 1
    source_matrix = (k, n) if transpose else (n, k)
    dims = (1, 2, repeat, *source_matrix)
    types = [TensorType(i8, (1, heads, m, k)), TensorType(i32, (1, heads, 1, 1)),
             TensorType(bf16, (1, 2, 1, *source_matrix) if unit_axis else (1, 2, *source_matrix))]
    block = Block(arg_types=types)
    empty = EmptyOp([], TensorType(bf16, dims))
    body = Block(arg_types=(bf16, bf16))
    body.add_op(YieldOp(body.args[0]))
    dim = AffineExpr.dimension
    tail = (AffineExpr.constant(0), dim(3), dim(4)) if unit_axis else (dim(3), dim(4))
    source_map = AffineMap(5, 0, (dim(0), dim(1), *tail))
    broadcast = GenericOp([block.args[2]], [empty.tensor], Region(body),
                          [AffineMapAttr(source_map), AffineMapAttr(AffineMap.identity(5))],
                          [IteratorTypeAttr.parallel()] * 5, [empty.tensor.type])
    views, flat = _emit_reshape(broadcast.results[0], [1, heads, *source_matrix], bf16)
    metadata = {key: StringAttr(v) for key, v in
                dict(code_dtype="uint8", exponent_dtype="int32", weight_format="atlas_e4m3").items()}
    attrs = {f"m2m.literal.{key}": StringAttr(json.dumps(v)) for key, v in
             dict(mode="dynamic", reduce="head", rule="ref", code_dtype="uint8").items()}
    quant = QuantizeActOp.create(operands=[flat], result_types=[TensorType(i8, (1, heads, *source_matrix)), types[1]],
                                 attributes={**metadata, **attrs})
    out_type = TensorType(f32, (1, heads, m, n))
    layout_ops = []
    rhs = quant.codes
    if transpose:
        init = EmptyOp([], TensorType(i8, (1, heads, n, k)))
        layout = TransposeOp(rhs, init.tensor, DenseArrayBase.from_list(i64, [0, 1, 3, 2]), init.tensor.type)
        rhs = layout.results[0]
        layout_ops = [init, layout]
    contract = QKMatmulOp.create(operands=[*block.args[:2], rhs, quant.exponent], result_types=[out_type],
                                 attributes=metadata)
    block.add_ops([empty, broadcast, *views, quant, *layout_ops, contract, ReturnOp(contract.result)])
    module = ModuleOp([FuncOp.from_region("forward", types, [out_type], Region(block))])
    module.verify()
    assert _shared_kv_repeat(contract) == repeat
    # Swapping the repeated axis with a head axis invalidates the proof.
    original_maps = broadcast.indexing_maps
    other_map = AffineMap(5, 0, (dim(0), dim(2), *tail))
    broadcast.properties["indexing_maps"] = ArrayAttr([AffineMapAttr(other_map), original_maps.data[1]])
    assert _shared_kv_repeat(contract) == 1
    broadcast.properties["indexing_maps"] = original_maps
    path = tmp_path / "source.mlir"
    if transpose:
        # Returning the dense expansion makes its allocation observable.
        escaped = module.clone()
        function, = escaped.body.block.ops
        source = next(op for op in function.body.block.ops if isinstance(op, QuantizeActOp))
        ret = function.body.block.last_op
        function.body.block.add_op(ReturnOp(*ret.operands, source.input))
        function.body.block.erase_op(ret)
        function.update_function_type()
        escaped.verify()
        escaping = tmp_path / "escaping.mlir"
        escaping.write_text(module_to_text(escaped))
        public = TypedSource(escaping)
        assert not deployment_quantizers(SimpleNamespace(adapter=public), public.inputs)[3]
    path.write_text(module_to_text(module))

    rng = np.random.default_rng(153)
    query = rng.choice(np.array([0x38, 0x40, 0xb8], np.uint8), (heads, m, k))
    q_exp = (np.arange(heads, dtype=np.int32) % 4 - 2).reshape(heads, 1, 1)
    signs = rng.choice([-1, 1], (2, n, k))
    weights = (signs * np.array([1, 2])[:, None, None]).astype(storage_dtype("bf16"))
    codes = np.repeat(np.where(signs > 0, 0x78, 0xf8).astype(np.uint8), repeat, axis=0)
    exps = np.repeat(np.array([-8, -7], np.int32), repeat).reshape(heads, 1, 1)
    if transpose:
        weights = np.ascontiguousarray(weights.swapaxes(-1, -2))
    values = [query[None], q_exp[None], weights[None, :, None] if unit_axis else weights[None]]
    expected = expected_for([query, q_exp, codes, exps], False)[None]
    bindings = [SimpleNamespace(name=f"x{i}", kind="input") for i in range(3)]
    adapter = TypedSource(path, arguments=bindings, values=values)
    mixed = MixedProgram(adapter, _describe(adapter), digest(path))
    inputs, wanted = tmp_path / "inputs.npz", tmp_path / "expected.npz"
    np.savez(inputs, input_0=values[0], input_1=values[1], input_2=values[2].view(np.uint16))
    np.savez(wanted, output_0=expected)
    for key, v in dict(QUANTIZER_REUSE="proven", ATTENTION_BATCHES="shared-kv", GROUPING="bounded", INPUT_SLOTS="packed-fp8",
                       OUTPUT_GROUP_LIMIT="8", ACTIVATION_DMA="live-rows-and-results").items():
        monkeypatch.setenv("ATLAS_NATIVE_" + key, v)
    model = build_record(Path(os.environ["ATLAS_RUST_NPU_MODEL"]))
    memory = dict(backend="penguin-perfmodel", model_commit=model["simulator_commit"],
                  model_binary_sha256=model["binary_sha256"], capacity_bytes=2 << 30)
    publication = tmp_path / "application"
    publish_application(mixed, load_design(os.environ["MERLIN_OOT_DESIGN"]), publication,
                        clock=500_000_000, binaries=Path(os.environ["ATLAS_OOT_BIN_DIR"]),
                        runtime=ROOT / "runtime", development_memory=memory)
    dep = json.loads((publication / "deployment.json").read_bytes())
    fold, = [c["folded_head_broadcast"] for c in dep["calls"] if "folded_head_broadcast" in c]
    assert fold == dict(repeat=repeat, logical_elements=heads * n * k, source_elements=2 * n * k,
                        transposed_codes=transpose, private_rhs=True)
    call, = [c for c in dep["calls"] if c["placement"] == "accelerator"]
    if m == 32:
        assert call["tile_grouping"]["shared_rhs"] and call["tile_grouping"]["matrices_per_launch"] == repeat
    else:
        assert call["tile_grouping"]["heads_per_m_tile"] == repeat
    assert call["launches_per_invocation"] == 2
    candidate = replay(publication, inputs, wanted, tmp_path / "replay", mutation_mask=0x40)
    assert candidate["status"] == "PASS"
    if not unit_axis:
        # Without a proved broadcast these heads took the independent grouped path.
        monkeypatch.setenv("ATLAS_NATIVE_ATTENTION_BATCHES", "grouped")
        monkeypatch.setenv("ATLAS_NATIVE_QUANTIZER_REUSE", "off")
        independent = tmp_path / "independent" / "application"
        publish_application(mixed, load_design(os.environ["MERLIN_OOT_DESIGN"]), independent,
                            clock=500_000_000, binaries=Path(os.environ["ATLAS_OOT_BIN_DIR"]),
                            runtime=ROOT / "runtime", development_memory=memory)
        control = replay(independent, inputs, wanted, independent.parent / "replay", mutation_mask=0x40)
        assert control["status"] == "PASS"
        for name in ("original", "mutated"):
            old, new = control["cases"][name], candidate["cases"][name]
            assert old["outputs"] == new["outputs"]
            assert new["execution"]["totals"]["dram_read_bytes"] < old["execution"]["totals"]["dram_read_bytes"]
            assert new["execution"]["launches"] <= old["execution"]["launches"]
