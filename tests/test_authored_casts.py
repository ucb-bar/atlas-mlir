"""Bit-level qualification of the default authored floating-point conversions."""

import os

import numpy as np
import pytest

from atlas_mlir_native.families import source_family
from atlas_mlir_native.reference_eval.evaluator import Tensor, _convert, _device_site_rules


NARROW_WORDS = np.array([
    0x3F800000, 0x00000000, 0x80000000, 0x00000001, 0x00008000, 0x00008001,
    0x007FFFFF, 0x00800000, 0x3F807FFF, 0x3F808000, 0x3F808001, 0x3F818000,
    0xBF808000, 0xBF818000, 0x7F7F7FFF, 0x7F7F8000, 0xFF7FFFFF,
    0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00001, 0xFF810000, 0xFFFFFFFF,
], dtype=np.uint32)

NARROW_EXPECTED = np.array([
    0x3F80, 0x0000, 0x8000, 0x0000, 0x0000, 0x0001, 0x0080, 0x0080, 0x3F80,
    0x3F80, 0x3F81, 0x3F82, 0xBF80, 0xBF82, 0x7F7F, 0x7F80, 0xFF80, 0x7F80,
    0xFF80, 0x7FC0, 0x7FC0, 0x7FC0, 0x7FC0,
], dtype=np.uint16)


def test_narrowing_reference_includes_c10_special_values():
    row = source_family("aten.to.dtype", "f32_to_bf16")
    result = _convert(Tensor(NARROW_WORDS, "f32"), "bf16", cast_policy=row.cast[2])
    np.testing.assert_array_equal(result.raw, NARROW_EXPECTED)


@pytest.mark.parametrize("name", ("f32_to_bf16", "bf16_to_f32"))
@pytest.mark.parametrize("target", ("aten.to.dtype", "aten._to_copy.default"))
def test_authored_cast_uses_the_shared_source_claim_check(name, target):
    row = source_family(target, name)
    src, dst, _ = row.cast
    ref = "value:x"
    operand = Tensor(np.zeros(3, np.uint32 if src == "f32" else np.uint16), src)
    def cast_to(dtype):
        args, kwargs = ([{"value_id": ref}, dtype], {}) if target == "aten.to.dtype" else (
            [{"value_id": ref}], {"dtype": dtype})
        actual = [operand, dtype] if target == "aten.to.dtype" else [operand]
        return dict(target=target, args=args, kwargs=kwargs,
                    results=[{"id": "value:cast", "dtype": dst, "shape": [3]}]), actual

    node, args = cast_to(dst)
    producers = {ref: {"results": [{"id": ref}]}}
    rules = {"device_source_sites": {"cast": name}}
    selected = _device_site_rules(node, rules, args, node["kwargs"], producers, {})
    assert selected["source_family"] == name
    with pytest.raises(ValueError, match="dtype differs from the selected row"):
        wrong, wrong_args = cast_to(src)
        _device_site_rules(wrong, rules, wrong_args, wrong["kwargs"], producers, {})
    with pytest.raises(ValueError, match="operand maps differ"):
        forged = {**rules, "device_source_operand_maps": {"cast": [[False]]}}
        _device_site_rules(node, forged, args, node["kwargs"], producers, {})



@pytest.fixture
def penguin_and_tools():
    for name in ("ATLAS_PENGUIN_ROOT", "ATLAS_OOT_BIN_DIR"):
        assert os.getenv(name), f"set {name} to the pinned Penguin checkout and the Atlas tools"


@pytest.mark.usefixtures("penguin_and_tools")
@pytest.mark.parametrize(("name", "cap"), (("f32_to_bf16", 26_112), ("bf16_to_f32", 43_520)))
def test_authored_cast_images_run_full_slices_and_tail(tmp_path, name, cap):
    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_at
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.authored_application import _cast_phase
    from atlas_mlir_native.authored_images import ImageSelection

    binaries = bin_dir()
    design = deployment_design(None)
    row = source_family("aten.to.dtype", name)
    if name == "f32_to_bf16":
        inputs = np.resize(NARROW_WORDS, cap + 35)
        outputs = np.resize(NARROW_EXPECTED, inputs.size)
        byte_in_slice = 2
        byte_in_result = 0
    else:
        inputs = np.arange(65536, dtype=np.uint16)
        outputs = inputs.astype(np.uint32) << 16
        byte_in_slice = 0
        byte_in_result = 2
    tiles = ImageSelection(design, binaries).candidates
    binary = penguin_identity()["binary"]
    _, launches, traffic = _cast_phase(tiles, row, (inputs.size,), "test_cast")
    discard, discarded_launches, discarded_traffic = _cast_phase(
        tiles, row, (inputs.size,), "discard_cast", discard=True)
    assert discarded_launches == launches and discarded_traffic == traffic
    assert "outputs[0]" not in discard and "NULL, " in discard
    assert len(launches) == -(-inputs.size // cap) and len(tiles) == 2
    assert tuple(key[-1] for key in tiles) == (cap, inputs.size - cap)
    by_index = {tile[0]: tile for tile in tiles.values()}
    observed = [0, 0]
    for start, index in zip(range(0, inputs.size, cap), launches, strict=True):
        _, image, ([source], (result, status)), _, _ = by_index[index]
        raw = inputs[start:start + cap].tobytes()
        expected = outputs[start:start + cap].tobytes()
        guard = bytes([0xA5]) * 32
        frame = guard + raw.ljust(source["bytes"], b"\0") + guard * ((result["bytes"] + 64) // 32)
        base = source["address"] - len(guard)
        out = result["address"] - base
        flag = status["address"] - base
        run, positive = run_at(image, base, frame, binary=binary, interlocked=True)
        assert run.halted and run.halt in ("ecall", "ebreak")
        assert positive[out:out + len(expected)] == expected
        assert positive[flag:flag + 32] == bytes(32)
        assert positive[:32] == positive[-32:] == guard
        for axis, kind in enumerate(("load", "store")):
            observed[axis] += sum(event["bytes"] for event in run.dma if event["op"] == kind)
        if start == 0:
            changed = bytearray(frame)
            changed[32 + byte_in_slice] ^= 1
            retry, negative = run_at(image, base, changed, binary=binary, interlocked=True)
            changed_output = bytearray(expected)
            changed_output[byte_in_result] ^= 1
            assert retry.halted and retry.halt in ("ecall", "ebreak")
            assert negative[out:out + len(expected)] == changed_output
            assert negative[flag:flag + 32] == bytes(32)
            assert negative[:32] == negative[-32:] == guard
    assert tuple(observed) == traffic


@pytest.mark.parametrize("refusal", (None, "extra_reader", "source_binding", "image"))
def test_fp32_cast_fold_requires_exact_edges_and_image_proof(tmp_path, refusal):
    from m2m.ir.decompositions import _elementwise
    from xdsl.dialects import arith, builtin, func
    from xdsl.ir import Block, Region
    from xdsl.printer import Printer

    from atlas_mlir_native.mixed_authored import AuthoredSource

    shape = (4, 8)
    bf16 = builtin.TensorType(builtin.bf16, shape)
    f32 = builtin.TensorType(builtin.f32, shape)
    block = Block(arg_types=(bf16, f32))
    left, right = block.args
    str_attr = builtin.StringAttr
    array = builtin.ArrayAttr

    def result_binding(name, position=0):
        return builtin.DictionaryAttr({
            "site": str_attr(name),
            "index": builtin.IntegerAttr(0, 64),
            "position": builtin.IntegerAttr(position, 64),
        })

    def row(name, target, inputs, kind, compute):
        def body(values, _):
            insn = compute(*values)
            return [insn], insn.results[0]
        ops, value = _elementwise(inputs, kind, body)
        ops[-1].attributes.update({
            "prov.aten": str_attr(target),
            "prov.original_sites": array([str_attr(name)]),
            "prov.source_results": array([result_binding(name)]),
        })
        block.add_ops(ops)
        return value

    widened = row("widen", "aten.to.dtype", [left], f32, lambda value: arith.ExtFOp(value, builtin.f32))
    summed = row("sum", "aten.add.Tensor", [widened, right], f32, arith.AddfOp)
    narrowed = row("narrow", "aten.to.dtype", [summed], bf16, lambda value: arith.TruncFOp(value, builtin.bf16))
    returns = [narrowed, summed, widened] if refusal == "extra_reader" else [narrowed]
    block.add_op(func.ReturnOp(*returns))
    source = func.FuncOp("forward", ([bf16, f32], [value.type for value in returns]), Region(block))
    source.attributes["prov.source_results"] = array([result_binding("left"), result_binding("right", 1)])
    path = tmp_path / "source.mlir"
    with path.open("w") as stream:
        Printer(stream=stream, print_generic_format=True).print_op(builtin.ModuleOp([source]))

    binding = {"atlas": {"calls": [], "fp32_binary_sites": {
        "sum": dict(family="fp32_add", maps=[[0, 1], [0, 1]], operands=["widen", "right"], types=["f32", "f32"]),
    }, "fp32_cast_sites": {
        "widen": dict(family="bf16_to_f32", shape=shape, operand="left",
                      sole_reader="elsewhere" if refusal == "source_binding" else "sum"),
        "narrow": dict(family="f32_to_bf16", shape=shape, operand="sum",
                       operand_single_use=refusal != "source_binding"),
    }}}

    class Selection:
        onchip = False

        def __init__(self):
            self.excluded = set()
            self.optional = {}

        def allows(self, builder, *args, **_kwargs):
            return refusal != "image" or builder.__name__ != "_fp32_phase" or args[1].results[0].type == f32

    adapter = AuthoredSource(path, arguments=(), values=(), receipt=binding, image_selection=Selection())
    selected = [command for command in adapter.commands if command["target"] == "device"]
    if refusal is None:
        command, = selected
        assert command["op"] == "vpu.fp32_add" and command["reads"] == ["arg0", "arg1"]
        assert adapter.slots[command["writes"][0]].type == bf16
        assert len(adapter.fp32_casts[adapter.nodes[command["key"]]]) == 2
    else:
        assert [command["op"] for command in selected] == ["vpu.bf16_to_f32", "vpu.fp32_add", "aten.to.dtype"]
        assert not adapter.fp32_casts


@pytest.mark.usefixtures("penguin_and_tools")
def test_fp32_image_widens_load_and_narrows_store_with_rne(tmp_path):
    from pathlib import Path

    from atlas_mlir.deploy_authored import deployment_design
    from atlas_mlir.exactness.penguin_model import penguin_identity, run_program
    from atlas_mlir.toolchain import bin_dir
    from atlas_mlir_native.families import FP32_ADD
    from atlas_mlir_native.fp32_image import compile_image
    from atlas_mlir_native.tile_abi import TileABI

    design, binaries = deployment_design(None), bin_dir()
    geometry = TileABI.selected(design, binaries)
    image, (inputs, (result, status)) = compile_image(
        FP32_ADD, geometry, 1, (2, 4), design, binaries, tmp_path / "folded", narrow=True)
    count = result["bytes"] // 2
    left = np.zeros(count, dtype="<u2")
    left[19:22] = [0x8000, 0x3f80, 0xbf80]
    right = np.resize(NARROW_WORDS[:19], count).astype("<u4")
    right[19:22] = [0x80000000, 0x3b800000, 0xbb800000]
    expected = np.resize(NARROW_EXPECTED[:19], count).astype("<u2")
    expected[2:count:19] = 0
    expected[19:22] = [0x8000, 0x3f80, 0xbf80]
    binary = Path(penguin_identity()["binary"])
    for changed in (False, True):
        if changed:
            left.view("u1")[20 * 2] ^= 1
            expected[20] = 0x3f82
        run = run_program(image, binary=binary, scratch=tmp_path, interlocked=True,
                          dram=[(port["address"], words.tobytes())
                                for port, words in zip(inputs, (left, right), strict=True)],
                          dump_dram=[(port["address"], port["bytes"]) for port in (result, status)])
        assert run.halted and run.dram == [expected.tobytes(), bytes(32)]
        assert sum(event["bytes"] for event in run.dma if event["op"] == "store") == result["bytes"] + 32
