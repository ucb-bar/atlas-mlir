"""Compile an authored PyTorch program with two independent matrix contracts."""

from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

import pytest

from atlas_mlir.exactness.goldens import hardware
from atlas_mlir.exactness.penguin_model import IMAGE_MAX_CYCLES, verify_runner
from atlas_mlir_native.mxu1_capture import abstract_tile, reference_tile
from atlas_mlir_native.pack_lane import pack_bf16_lane
from atlas_mlir_native.row_capture import design_rows, expand_rows, register_rows
from atlas_mlir_native.source_ops import RowOp, SpanOp
from atlas_mlir_native.tile_reference import ordered_fp8_tile
from atlas_mlir_native.vector_capture import bf16_word, decompositions, pack_fp8
from dataclasses import replace
import importlib.util
from m2m.api import convert
from m2m.bundle import write_manifest, write_program
from m2m.contract_tile import register_implementation, tile
import math
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.interface.elementwise import witness
from merlin.compiler.interface.functions import emit_function
from merlin.compiler.interface.tiles import RECIPE_SET, reference_recipe, select_reuse, tile_program
from merlin.compiler.interface.unary import emit
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import isa, load_design
from merlin.contracts.numerics.elementwise import reference_table
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.repository import hooks, manifest
from merlin.oot.repository.hooks import lower
from merlin.runtime.device_image import emit_image_call, image_binder, link_image_calls, load_image
from merlin.testgen.workload.tile_references import tile_result
import numpy as np
import struct
from test_hardware_goldens import goldens
from tools.check_delay_floors import check_floors
from tools.check_penguin_image import check
from tools.compile import check_image, checked_input
import torch
from types import SimpleNamespace
from xdsl.dialects import builtin, func
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import bf16, f64, FloatAttr, i16, i64, IntegerAttr, StringAttr
from xdsl.ir import Block, Region
from xdsl.utils.exceptions import VerifyException

ROOT = Path(__file__).resolve().parents[1]


# FP8 exponent field 15 holds 256 to 448 in magnitude: 0x78, 0x7E, 0xF8 and 0xFE.
FIELD_15 = (0x78, 0x7e, 0xf8, 0xfe)


def selected():
    return tuple(Path(os.environ[name]).resolve() for name in ("MERLIN_OOT_DESIGN", "MERLIN_PENGUIN_PERFMODEL"))


def serialize(values):
    return tuple(value.contiguous().view(torch.uint8).numpy().tobytes() for value in values)


def capture(tmp_path, design_path, model, inputs, recipes):
    """Lower an authored tile program through Model2MLIR and Merlin, then compile its image."""
    exported = torch.export.export(model, inputs)
    result = convert(exported, inputs, decompositions=decompositions(load(design_path)))
    assert not result.opaque_calls
    expected = model(*inputs)
    expected = expected if isinstance(expected, tuple) else (expected,)
    bundle = tmp_path / "bundle"
    entry = write_program(bundle / "forward", mlir_text=result.mlir_text, arguments=result.arguments, outputs=expected)
    recipe = recipes[0] if len(recipes) == 1 else {"schema": RECIPE_SET, "contracts": recipes}
    recipe_path = bundle / "recipe.json"
    write_pretty_json(recipe_path, recipe)
    write_manifest(bundle, {"format": "as_authored", "workload": {"name": "mixed_matrix"},
                            "programs": [{"name": "forward", "dir": "forward",
                                          "census": {"integer_contractions": 0}, **entry}],
                            "quantization": {"recipe": {"path": recipe_path.name, "schema": recipe["schema"],
                                                        "sha256": sha256_file(recipe_path)}}})
    output = tmp_path / "lowered"
    design = load(design_path)
    assert lower(ROOT, bundle, [design], output, check_level="final")["ok"]
    source = output / "forward/interface.mlir"
    compiled = tmp_path / "compiled"
    record = compile_oot(ROOT, source, compiled, context=source.with_name("context.json"), design=design_path)
    return source, compiled, record, expected


def load(design_path):
    return load_design(design_path)


def test_mixed_matrix_capture_runs_with_two_exact_results(tmp_path):
    design_path, runner = selected()

    design = load(design_path)
    mappings = ("mxu0_matmul", "mxu1_matmul")
    recipes = [reference_recipe(design, mapping) for mapping in mappings]
    first, second = [(design.name, recipe["mapping"], recipe["design_sha256"], recipe["contract_sha256"])
                     for recipe in recipes]
    register_implementation(*first, ordered_fp8_tile, fake=tile_result((32, 32), torch.bfloat16))
    register_implementation(*second, reference_tile, fake=abstract_tile)

    class Products(torch.nn.Module):
        def forward(self, activation, left, right):
            return tile(activation, left, *first), tile(activation, right, *second)

    rng = torch.Generator().manual_seed(202)
    codes = torch.tensor([0, 8, 30, 44, 53, 55, 56, 68, 162, 181, 184, 193, *FIELD_15], dtype=torch.uint8)
    inputs = tuple(codes[torch.randint(len(codes), (32, 32), generator=rng)].view(torch.float8_e4m3fn)
                   for _ in range(3))
    model = Products().eval()
    source, compiled, record, expected = capture(tmp_path, design_path, model, inputs, recipes)
    assert record["mappings"] == list(mappings)
    counts = record["device_image"]["instruction_counts"]
    assert counts["VMATMUL_MXU0"] == counts["VMATMUL_MXU1"] == 1
    # The MXU0 guard covers the shared activation and MXU0's weight. MXU1's weight keeps field 15.
    abi = json.loads((compiled / "abi.json").read_text())
    assert abi["mxu0_operands"] == {"exponent_range": [1, 15], "signed_zero": True, "subnormal_flush": True,
                                    "inputs": [0, 1], "packs": []}
    assert all(set(FIELD_15) & set(code) for code in serialize(inputs))

    def replay(changed):
        activation = torch.frombuffer(bytearray(changed), dtype=torch.float8_e4m3fn).reshape(32, 32)
        return serialize(model(activation, *inputs[1:]))

    arguments, goldens = serialize(inputs), serialize(expected)
    image, signature, _, _ = check_pair(tmp_path, source, compiled, design, runner, arguments, goldens, replay, 0)
    assert "mxu0_matmul" in image.record["mappings"]
    check_early_pop(tmp_path, image, design, signature, runner, arguments, goldens)


def test_mxu0_field_15_image_follows_the_declared_domain(tmp_path):
    design_path, runner = selected()

    design = load(design_path)
    recipe, pins = mxu0_program(design)

    class Product(torch.nn.Module):
        def forward(self, activation, weight):
            return tile(activation, weight, *pins)

    rng = torch.Generator().manual_seed(15)
    codes = torch.tensor([0x00, 0x80, 0x08, 0x38, 0x3e, 0x52, 0xb8, 0xc4, *FIELD_15], dtype=torch.uint8)
    activation, weight = (codes[torch.randint(len(codes), (32, 32), generator=rng)] for _ in range(2))
    # Both operands reach +448 and -448, and +0 and -0 sit beside them.
    activation[0, :4] = torch.tensor([0x7e, 0xfe, 0x00, 0x80], dtype=torch.uint8)
    weight[0, :4] = torch.tensor([0xfe, 0x7e, 0x80, 0x00], dtype=torch.uint8)
    inputs = tuple(value.view(torch.float8_e4m3fn) for value in (activation, weight))
    model = Product().eval()
    source, compiled, record, expected = capture(tmp_path, design_path, model, inputs, [recipe])
    assert record["mapping"] == "mxu0_matmul" and record["device_image"]["instruction_counts"]["VMATMUL_MXU0"] == 1
    abi = json.loads((compiled / "abi.json").read_text())
    assert abi["mxu0_operands"]["inputs"] == [0, 1] and abi["mxu0_operands"]["exponent_range"] == [1, 15]

    def replay(changed):
        changed = torch.frombuffer(bytearray(changed), dtype=torch.float8_e4m3fn).reshape(32, 32)
        return serialize((model(changed, inputs[1]),))

    # The executed one-byte change turns +448 into -448.
    _, _, execute, grade = check_pair(tmp_path, source, compiled, design, runner, serialize(inputs),
                                      serialize(expected), replay, 0)

    # MXU0 flushes subnormal operands, so a signed zero is the witness for each subnormal code.
    subnormal = activation.clone()
    subnormal.view(-1)[4:260] = torch.tensor([*range(1, 8), *range(0x81, 0x88)], dtype=torch.uint8).repeat(19)[:256]
    zero = torch.where((subnormal & 0x78) == 0, subnormal & 0x80, subnormal)
    flushed = serialize((model(zero.view(torch.float8_e4m3fn), inputs[1]),))
    assert serialize((model(subnormal.view(torch.float8_e4m3fn), inputs[1]),)) != flushed
    for operands in ((subnormal, weight), (zero, weight)):
        arguments = serialize(value.view(torch.float8_e4m3fn) for value in operands)
        assert execute(arguments) == flushed
    assert grade("subnormal", serialize(value.view(torch.float8_e4m3fn) for value in (subnormal, weight)),
                 flushed)["passed"]

    for index in range(2):
        for code in (0x7f, 0xff):
            arguments = [bytearray(value) for value in serialize(inputs)]
            arguments[index][37] = code
            arguments = tuple(map(bytes, arguments))
            with pytest.raises(ValueError, match="NaN is outside the declared MXU0 operand domain"):
                execute(arguments)
            with pytest.raises(ValueError, match="NaN is outside the declared MXU0 operand domain"):
                grade(f"nan-{index}-{code:02x}", arguments, serialize(expected))


@pytest.mark.parametrize("turned", [False, True])
def test_in_image_pack_feeds_mxu0_with_field_15_codes(tmp_path, monkeypatch, turned):
    design_path, runner = selected()

    design = load(design_path)
    bf16, fp8 = (builtin.TensorType(element, (32, 32)) for element in (builtin.bf16, builtin.f8E4M3FN))
    block = Block(arg_types=[bf16])
    *setup, pack = emit_function(design, "pack_fp8", block.args[0], 127)
    block.add_ops([*setup, pack, func.ReturnOp(pack.results[0])])
    module = builtin.ModuleOp([])
    outlined.stamp(module, {design.name: design.sha256})
    entry = func.FuncOp("forward", ([bf16, fp8], [bf16]))
    module.body.block.add_op(entry)
    attrs = {"unit": builtin.StringAttr(design.name), "mapping": builtin.StringAttr("pack_fp8"),
             "kind": builtin.StringAttr("elementwise"), "sites": builtin.ArrayAttr([]),
             "resident": builtin.DenseArrayBase.from_list(builtin.i64, []),
             "resident_results": builtin.DenseArrayBase.from_list(builtin.i64, [])}
    packed = outlined.insert(module, [entry.args[0]], [fp8], Region(block), attrs)
    steps = [packed]
    if turned:  # The product reads the pack through a tile transpose in its own image.
        body = Block(arg_types=[fp8])
        empty, turn = emit(body.args[0], "transpose_e4m3")
        body.add_ops([empty, turn, func.ReturnOp(turn.results[0])])
        steps.append(outlined.insert(module, [packed.results[0]], [fp8], Region(body),
                                     attrs | {"mapping": builtin.StringAttr("transpose")}))
    recipe = reference_recipe(design, "mxu0_matmul")
    pins = {key: builtin.StringAttr(recipe[key] if key != "unit" else design.name)
            for key in ("unit", "mapping", "design_sha256", "contract_sha256")}
    product = outlined.insert_tile(module, design, "mxu0_matmul", [steps[-1].results[0], entry.args[1]], bf16, pins)
    entry.body.block.add_ops((*steps, product, func.ReturnOp(*product.results)))
    outlined.verify(module, [design])
    source = tmp_path / "input.mlir"
    source.write_text(ir.print_generic(module))
    context = tmp_path / "context.json"
    config = hooks.context(hooks.load(ROOT, manifest.load(ROOT)))
    config["designs"] = {design.name: str(design_path)}
    config["quantization"] = {"recipe": recipe}
    context.write_text(json.dumps(config))
    # outlined.verify covers the whole placed program, and xDSL's own verify would scan it again for every call.
    monkeypatch.syspath_prepend(ROOT / "tools")
    checked_input = runpy.run_path(str(ROOT / "tools/compile.py"))["checked_input"]
    with monkeypatch.context() as patch:
        patch.setattr(outlined, "verify", lambda *_: None)
        patch.setattr(builtin.ModuleOp, "verify", lambda *_: pytest.fail("a second verify of the whole program"))
        checked_input(source, config)
    entry.body.block.last_op.operands = [packed.results[0]]
    broken = tmp_path / "broken.mlir"
    broken.write_text(ir.print_generic(module))
    with pytest.raises(ValueError, match="invalid standard MLIR in placed program"):
        checked_input(broken, config)
    compiled = tmp_path / "compiled"
    record = compile_oot(ROOT, source, compiled, context=context, design=design_path)
    counts = record["device_image"]["instruction_counts"]
    assert counts["VFP8PACK"] == counts["VMATMUL_MXU0"] == 1 and counts.get("VTRPOSE_XLU", 0) == turned
    abi = json.loads((compiled / "abi.json").read_text())
    assert abi["mxu0_operands"] == {"exponent_range": [1, 15], "signed_zero": True, "subnormal_flush": True,
                                    "inputs": [1], "packs": list(record["physical_pack_scales"])}

    # The pack clamps 1,000 and -10,000 to 448 and -448, and 256, -256 and 300 pack into field 15.
    rng = torch.Generator().manual_seed(7)
    values = torch.tensor([0.0, 1.0, -2.5, 3.0, 0.5, -0.75, 256.0, -256.0, 300.0, 448.0, -464.0, 1000.0, -1e4],
                          dtype=torch.bfloat16)
    x = values[torch.randint(len(values), (32, 32), generator=rng)]
    codes = torch.tensor([0x00, 0x38, 0x40, 0xb8, 0xc4, *FIELD_15], dtype=torch.uint8)
    weight = codes[torch.randint(len(codes), (32, 32), generator=rng)].view(torch.float8_e4m3fn)
    assert set(FIELD_15) <= set(serialize((pack_fp8(x, 127),))[0])

    def replay(changed):
        changed = torch.frombuffer(bytearray(changed), dtype=torch.bfloat16).reshape(32, 32)
        packed = pack_fp8(changed, 127)
        if turned:
            packed = packed.view(torch.uint8).t().contiguous().view(torch.float8_e4m3fn)
        return serialize((ordered_fp8_tile(packed, weight),))

    arguments = serialize((x, weight))
    expected = replay(arguments[0])
    _, _, execute, _ = check_pair(tmp_path, source, compiled, design, runner, arguments, expected, replay, 1)
    changed = bytearray(arguments[1])
    changed[3] = 0x7f
    with pytest.raises(ValueError, match="input 1: FP8 NaN"):
        execute((arguments[0], bytes(changed)))


def seeded_mxu0(hw, activation, weight, seed):
    """Run atlas-torchao's MXU0 product-add steps from a BF16 seed, K in ascending order."""
    lut = hw.accum.e4m3_mul_to_prod_lut()
    a, w = (value.view(torch.uint8).to(torch.int32) for value in (activation, weight))
    acc = seed.view(torch.int16).to(torch.int32) & 0xffff
    for k in range(a.shape[1]):
        acc = hw.accum.sa_prod_add_bf16(lut[(a[:, k, None] << 8) | w[None, :, k]], acc)
    return acc.to(torch.int16).view(torch.bfloat16)


def mxu0_program(design):
    recipe = reference_recipe(design, "mxu0_matmul")
    pins = (design.name, recipe["mapping"], recipe["design_sha256"], recipe["contract_sha256"])
    register_implementation(*pins, ordered_fp8_tile, fake=tile_result((32, 32), torch.bfloat16))
    return recipe, pins


def test_seeded_mxu0_continues_k64_from_in_image_packs(tmp_path):
    design_path, runner = selected()

    design = load(design_path)
    recipe, pins = mxu0_program(design)

    class K64(torch.nn.Module):
        def forward(self, x0, x1, w0, w1):
            return tile(pack_fp8(x1, 120), w1, *pins, seed=tile(pack_fp8(x0, 120), w0, *pins))

    rng = torch.Generator().manual_seed(64)
    xs = tuple((torch.randn(32, 32, generator=rng) / 64).bfloat16() for _ in range(2))
    codes = torch.tensor([0x00, 0x22, 0x30, 0x38, 0x41, 0x7e, 0xa2, 0xb0, 0xb8, 0xc1, 0xfe], dtype=torch.uint8)
    ws = tuple(codes[torch.randint(len(codes), (32, 32), generator=rng)] for _ in range(2))
    inputs = (*xs, *(w.view(torch.float8_e4m3fn) for w in ws))
    model = K64().eval()
    source, compiled, record, expected = capture(tmp_path, design_path, model, inputs, [recipe])
    counts = record["device_image"]["instruction_counts"]
    # Only the seed uses a BF16 push. Board PACK relayout must avoid FP8 pop.
    assert counts["VMATMUL_MXU0"] == counts["VMATMUL_ACC_MXU0"] == 1 and counts["VMATPOP_BF16_MXU0"] == 2
    assert counts["VMATPUSH_ABF16_MXU0"] == 1 and counts["VFP8PACK"] == 2
    assert not {"VMATPOP_FP8_MXU0", "VMATPOP_FP8_MXU1"} & counts.keys()
    hw = hardware()

    def golden(x0, unit="mxu0"):
        activation = torch.cat([pack_fp8(x, 120) for x in (x0, xs[1])], 1).view(torch.uint8)
        words = hw.accumulate(activation, torch.cat(ws, 1), unit, compile=False)
        return serialize((words.to(torch.int16).view(torch.bfloat16),))

    goldens = golden(xs[0])
    assert goldens == serialize(expected)

    def replay(changed):
        return golden(torch.frombuffer(bytearray(changed), dtype=torch.bfloat16).reshape(32, 32))

    image, signature, _, grade = check_pair(tmp_path, source, compiled, design, runner, serialize(inputs), goldens,
                                            replay, 1)
    wrong = golden(xs[0], "mxu1")
    assert wrong != goldens
    assert not grade("wrong-unit", serialize(inputs), wrong)["passed"]
    check_early_pop(tmp_path, image, design, signature, runner, serialize(inputs), goldens,
                    producer="VMATMUL_ACC_MXU0")

    # The compile counts the seed load and both readouts, so an image without its seed load is refused.

    products = checked_input(source, json.loads(source.with_name("context.json").read_text()))[5]
    assert products["VMATPUSH_ABF16_MXU0"] == products["VMATMUL_ACC_MXU0"] == 1 and products["VMATPOP_BF16_MXU0"] == 2
    modes = design.isa["instructions"]
    words = [isa.decode(modes, word)[0] for word, in struct.iter_unpack("<I", image.code)]
    seed = max(pc for pc, name in enumerate(words) if name == "VMATPUSH_ABF16_MXU0")
    assert words.index("VMATPOP_BF16_MXU0") < seed < words.index("VMATMUL_ACC_MXU0")
    code = bytearray(image.code)
    struct.pack_into("<I", code, 4 * seed, isa.encode(modes, "DELAY", {"cycles": 1}))
    with pytest.raises(ValueError, match="requires 1 occurrences of VMATPUSH_ABF16_MXU0, emitted 0"):
        check_image(design, bytes(code), products, mappings=("mxu0_matmul",), residency=[])


def test_mxu0_seed_keeps_nonzero_and_negative_zero_partials(tmp_path):
    design_path, runner = selected()

    design = load(design_path)
    recipe, pins = mxu0_program(design)

    class Seeded(torch.nn.Module):
        def forward(self, activation, weight, seed):
            return tile(activation, weight, *pins, seed=seed)

    rng = torch.Generator().manual_seed(65)
    codes = torch.tensor([0x00, 0x80, 0x22, 0x38, 0x41, 0x7e, 0xa2, 0xb8, 0xc1, 0xfe], dtype=torch.uint8)
    activation, weight = (codes[torch.randint(len(codes), (32, 32), generator=rng)] for _ in range(2))
    # The first four rows have only signed zero codes, so every product is zero and the seed passes through.
    activation[:4] = codes[torch.randint(2, (4, 32), generator=rng)]
    activation, weight = (value.view(torch.float8_e4m3fn) for value in (activation, weight))
    nonzero = (torch.randn(32, 32, generator=rng) * 64).bfloat16()
    negative = torch.full((32, 32), -0.0, dtype=torch.bfloat16)
    positive = torch.zeros((32, 32), dtype=torch.bfloat16)
    model = Seeded().eval()
    source, compiled, record, expected = capture(tmp_path, design_path, model, (activation, weight, nonzero), [recipe])
    counts = record["device_image"]["instruction_counts"]
    assert counts["VMATMUL_ACC_MXU0"] == counts["VMATPUSH_ABF16_MXU0"] == 1 and "VMATMUL_MXU0" not in counts
    hw = hardware()
    words = {name: seeded_mxu0(hw, activation, weight, seed)
             for name, seed in (("nonzero", nonzero), ("negative", negative), ("positive", positive))}
    reset = hw.accumulate(activation.view(torch.uint8), weight.view(torch.uint8), "mxu0", compile=False)
    assert torch.equal(words["positive"].view(torch.int16), reset.to(torch.int16))
    assert serialize(expected) == serialize((words["nonzero"],)) != serialize((words["positive"],))
    assert torch.equal(words["nonzero"][:4].view(torch.int16), nonzero[:4].view(torch.int16))
    assert (words["negative"][:4].view(torch.int16) == -0x8000).all()
    assert not words["positive"][:4].view(torch.int16).any()
    assert torch.equal(words["negative"][4:].view(torch.int16), words["positive"][4:].view(torch.int16))

    def replay(changed):
        changed = torch.frombuffer(bytearray(changed), dtype=torch.float8_e4m3fn).reshape(32, 32)
        return serialize((seeded_mxu0(hw, changed, weight, nonzero),))

    arguments = serialize((activation, weight, nonzero))
    offset = 32 * 4 + next(i for i, code in enumerate(serialize((activation,))[0][128:]) if code & 0x7f)
    _, _, execute, grade = check_pair(tmp_path, source, compiled, design, runner, arguments,
                                      serialize((words["nonzero"],)), replay, offset)
    signed = serialize((activation, weight, negative))
    assert model(activation, weight, negative).view(torch.int16).equal(words["negative"].view(torch.int16))
    assert execute(signed) == serialize((words["negative"],))
    assert grade("negative-zero", signed, serialize((words["negative"],)))["passed"]
    assert not grade("positive-zero", signed, serialize((words["positive"],)))["passed"]


def test_mxu0_weight_residency_covers_seeded_continuations(tmp_path):
    design_path, runner = selected()

    design = load(design_path)
    recipe, pins = mxu0_program(design)

    class Chain(torch.nn.Module):
        def forward(self, a0, a1, weight):
            return tile(a1, weight, *pins, seed=tile(a0, weight, *pins))

    class Appended(torch.nn.Module):
        def forward(self, a0, a1, a2, weight):
            return tile(a1, weight, *pins, seed=tile(a0, weight, *pins)), tile(a2, weight, *pins)

    rng = torch.Generator().manual_seed(66)
    codes = torch.tensor([0x00, 0x22, 0x38, 0x41, 0x7e, 0xa2, 0xb8, 0xc1, 0xfe], dtype=torch.uint8)
    a0, a1, a2, weight = (codes[torch.randint(len(codes), (32, 32), generator=rng)].view(torch.float8_e4m3fn)
                          for _ in range(4))
    hw = hardware()
    zero = torch.zeros((32, 32), dtype=torch.bfloat16)
    chain = seeded_mxu0(hw, a1, weight, seeded_mxu0(hw, a0, weight, zero))
    for name, model, inputs, goldens, edges in (
            ("chain", Chain(), (a0, a1, weight), (chain,), [(0, 1)]),
            ("appended", Appended(), (a0, a1, a2, weight), (chain, seeded_mxu0(hw, a2, weight, zero)),
             [(0, 1), (1, 2)])):
        source, _, _, _ = capture(tmp_path / name, design_path, model.eval(), inputs, [recipe])
        # Select every weight residency Merlin offers, as its residency search may.
        options = json.loads(source.with_name("placement.json").read_text())["tile_reuse_candidates"]
        module = ir.parse(source.read_text())
        select_reuse(module, options, [row["id"] for row in options if row["kind"] == "retain_weight"],
                     attribute=outlined.REUSE)
        outlined.verify(module, [design])
        source = source.with_name("reused.mlir")
        source.write_text(ir.print_generic(module))
        compiled = tmp_path / name / "reused"
        record = compile_oot(ROOT, source, compiled, context=source.with_name("context.json"), design=design_path)
        # One weight push serves every product, and each selected edge is acknowledged on the physical slot.
        assert record["device_image"]["instruction_counts"]["VMATPUSH_W_MXU0"] == 1
        physical = record["physical_weight_residency"]
        assert [(row["producer"], row["consumer"]) for row in physical] == edges
        assert [row["id"] for row in physical] == record["selected_weight_residency"]
        assert len({(row["weight_slot"], row["push_word"]) for row in physical}) == 1
        linked = tmp_path / name / "linked.mlir"
        emit_image_call(source, compiled / "compile.json", linked, design=design)
        invoke = link_image_calls(linked, design=design, bind=image_binder(ROOT, design=design, penguin=runner))
        assert tuple(invoke(list(serialize(inputs)), lambda timing: None)) == serialize(goldens)


def check_pair(tmp_path, source, compiled, design, runner, inputs, expected, replay, offset, *, live=0):
    linked = tmp_path / "linked.mlir"
    image = load_image(compiled / "compile.json", design)
    signature = emit_image_call(source, compiled / "compile.json", linked, design=design)
    binder = image_binder(ROOT, design=design, penguin=runner)
    invoke = link_image_calls(linked, design=design, bind=binder)
    digest = sha256(image.code).hexdigest()
    runner_digest = verify_runner(runner)

    def execute(name, arguments, goldens):
        timings = []
        actual = invoke(list(arguments), timings.append)
        timing, = timings
        assert timing["halt"] == "ecall" and timing["image_sha256"] == digest
        assert timing["numerics"] == "rtl" and timing["executable_sha256"] == runner_digest
        timing["golden_sha256"] = [sha256(g).hexdigest() for g in goldens]
        timing["output_sha256"] = [sha256(g).hexdigest() for g in actual]
        (tmp_path / f"{name}.json").write_text(json.dumps(timing, indent=2))
        return actual

    def grade(name, arguments, goldens, *, interlocked=True):
        result = check(image, arguments, goldens, tmp_path / name, runner=runner,
                       runner_sha256=runner_digest, interlocked=interlocked, design=design, signature=signature)
        assert result["completed"] and result["image_sha256"] == digest
        assert result["model"]["numerics"] == "rtl" and result["model"]["cycles"] > 0
        assert result["golden_sha256"] == [sha256(g).hexdigest() for g in goldens]
        assert result["passed"] == result["memory_exact"]
        return result

    actual = execute("invoke", inputs, expected)
    assert actual == expected
    exact = grade("exact", inputs, expected)
    assert exact["passed"]
    assert grade("strict", inputs, expected, interlocked=False)["passed"]

    activation = bytearray(inputs[live])
    activation[offset] ^= 0x80
    changed = (*inputs[:live], bytes(activation), *inputs[live + 1:])
    independent = replay(changed[live])
    assert independent != expected
    negative = execute("invoke-flip", changed, expected)
    assert negative == independent and negative != expected
    replayed = grade("replay", changed, independent)
    mismatch = grade("mismatch", changed, expected)
    assert replayed["passed"] and not mismatch["passed"]
    assert mismatch["actual_memory_sha256"] == replayed["expected_memory_sha256"]

    wrong = (bytes([expected[0][0] ^ 1]) + expected[0][1:], *expected[1:])
    assert actual != wrong
    corrupt = grade("corrupt", inputs, wrong)
    assert not corrupt["passed"]
    assert corrupt["actual_memory_sha256"] == exact["expected_memory_sha256"]
    return image, signature, invoke, grade


def check_early_pop(tmp_path, image, design, signature, runner, inputs, expected, *, producer="VMATMUL_MXU0"):
    modes = design.isa["instructions"]
    words = [isa.decode(modes, w) for w, in struct.iter_unpack("<I", image.code)]
    # The first K64 readout shares its delay with the next weight load. Isolate the final readout.
    pop = max(i for i, (name, _) in enumerate(words) if name == "VMATPOP_BF16_MXU0")
    delay = max(i for i, (name, _) in enumerate(words[:pop]) if name == "DELAY")
    code = bytearray(image.code)
    cycles = words[delay][1]["cycles"]
    struct.pack_into("<I", code, 4 * delay, isa.encode(modes, "DELAY", {"cycles": cycles - 1}))
    violation, = check_floors(design, code)
    assert violation["producer"] == producer and violation["reader_word"] == pop
    assert violation["distance"] == violation["floor"] - 1
    result = check(replace(image, code=bytes(code)), inputs, expected, tmp_path / "early", runner=runner,
                   runner_sha256=verify_runner(runner), interlocked=False, design=design, signature=signature)
    assert not result["passed"] and not result["completed"]
    assert result["model"]["pc"] == pop
    assert "vmatpop.bf16.acc.mxu0" in result["model"]["error"] and "RAW" in result["model"]["error"]


@pytest.mark.parametrize("mapping", ["mxu1_matmul", "relu"])
def test_standalone_witness(tmp_path, mapping):
    """One tile of MXU1, and one lane in an image without a matrix unit."""
    spec = Path(os.environ["MERLIN_OOT_DESIGN"])
    design = load_design(spec)
    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    hw = goldens.hardware()
    if mapping == "mxu1_matmul":
        text = tile_program(design, mapping, outlined=True)
        inputs = tuple((bytes(prefix) + bytes(28)) * 32 for prefix in
                       ([0x50, 0xd0, 0x09, 0x88], [0x50, 0x50, 0x09, 0x0a]))
    else:
        text = ir.print_generic(ir.parse(witness(design, mapping, "clear_negative_bf16", 32)))
        lanes = [0x3f80, 0x7f80, 0x8000, 0, 0x0080, 0xffc1, 0x000c, 0x0014]
        inputs = (torch.tensor(lanes * 128, dtype=torch.uint16).numpy().tobytes(),)

    def replay(data, alternate=False):
        if mapping == "mxu1_matmul":
            a, b = (torch.frombuffer(bytearray(x), dtype=torch.uint8).reshape(32, 32) for x in (data, inputs[1]))
            result = hw.accumulate(a, b, "mxu1", compile=False, ipt_variant="model47" if alternate else "numba")
        else:
            x = torch.frombuffer(bytearray(data), dtype=torch.int16)
            result = torch.relu(x.view(torch.bfloat16)).view(torch.int16) if alternate else x.clamp_min(0)
        return (result.short().numpy().tobytes(),)

    source = tmp_path / "interface.mlir"
    source.write_text(text)
    context = tmp_path / "context.json"
    cfg = hooks.context(hooks.load(ROOT, manifest.load(ROOT)))
    cfg["designs"] = {design.name: str(spec)}
    context.write_text(json.dumps(cfg))
    compiled = tmp_path / "compiled"
    compile_oot(ROOT, source, compiled, context=context, design=spec)
    expected = replay(inputs[0])
    image, signature, _, _ = check_pair(tmp_path, source, compiled, design, runner, inputs, expected, replay,
                                  0 if mapping == "mxu1_matmul" else 1)
    wrong = replay(inputs[0], alternate=True)
    assert wrong != expected
    refused = check(image, inputs, wrong, tmp_path / "alternate", runner=runner,
                    runner_sha256=verify_runner(runner), interlocked=True, design=design, signature=signature)
    assert refused["completed"] and not refused["memory_exact"] and not refused["passed"]


# Capture runs a timestep's product as the scale lane.
# The row sum and row maximum run below as stages of rms_norm, layer_norm, and softmax.
UNPLACED = {"phase": "operand"}
# These lanes carry an i32 exponent, which the 16-bit feeds of this test cannot hold. test_activation_pack.py runs the
# exponent and the pack on every BF16 word, and the power on every sum of two exponents.
# The transpose reads E4M3 codes and no BF16 word. test_activation_pack.py runs its image on every code.
SEPARATE = {"peak_exponent", "pack_scaled", "power_of_two", "transpose"}
EPSILON, SCALE = 1e-5, 1.125
# One softmax row of 50 lanes, a whole tile and 18 lanes of a second, goes through capture's spelled branch.
SPELLED, WIDTH = ("softmax over 50 lanes, tile 0", "softmax over 50 lanes, tile 1"), 50


def compile_lanes(root, design, spec, names, *, fault=None):
    """Compile one image that runs each named row program, as capture expands it, and each mapping's witness.

    Capture's own lowering of bias, PACK, ReLU, and the restoring scale does not run here. test_frozen_units.py
    captures, compiles, and runs exports that hold those four.
    """
    tile = builtin.TensorType(bf16, (32, 32))
    entry = func.FuncOp("forward", ([], []))
    block, results, ports, row = entry.body.block, [], [], None
    for name in names:
        first = len(block.args)
        program = design.software["row_programs"].get(name)
        if name in SPELLED:  # both tiles of the row read the same operands
            row = row or [block.insert_arg(tile, len(block.args)) for _ in ("head", "tail", "lanes")]
            attrs = {"program": StringAttr("softmax"), "design_sha256": StringAttr(design.sha256),
                     "width": IntegerAttr(WIDTH, i64), "index": IntegerAttr(SPELLED.index(name), i64)}
            ops = [SpanOp.create(operands=row, result_types=[tile], attributes=attrs)]
            result = ops[0].results[0]
            ports.extend(zip(("head", "tail", "lanes")[:len(block.args) - first], [(32, 32)] * 3))
        elif name == "residual_add":  # capture runs a sum as the lane of vector_capture
            from atlas_mlir_native.vector_capture import decompositions

            operands = [block.insert_arg(tile, len(block.args)) for _ in program["inputs"]]
            lowered = decompositions(design)["atlas_contract.bias_bf16.default"](operands, {"_fx_args": operands}, name)
            ops, result = lowered.ops, lowered.result
        elif program:
            attrs = {"program": StringAttr(name), "design_sha256": StringAttr(design.sha256)}
            if "epsilon" in program["inputs"]:
                attrs["epsilon"] = FloatAttr(EPSILON, f64)
            operands = [block.insert_arg(tile, len(block.args)) for key in program["inputs"]
                        if key not in ("inv_n", "epsilon")]
            ops = [RowOp.create(operands=operands, result_types=[tile], attributes=attrs)]
            result = ops[0].results[0]
        else:
            mapping = design.software["elementwise_mappings"][name]
            operation, = design.numerics["elementwise"][mapping["semantics"]]["operations"]
            body = outlined.dispatches(ir.parse(witness(design, name, operation, mapping["max_rows"])))[0].block
            values = {arg: block.insert_arg(arg.type, len(block.args)) for arg in body.args}
            ops = [op.clone(values) for op in tuple(body.ops)[:-1]]
            if name == "scale":
                literal = next(op for op in ops[-1].walk() if isinstance(op, ConstantOp))
                literal.properties["value"] = IntegerAttr(bf16_word(SCALE), i16)
            result = values[body.last_op.operands[0]]
        block.add_ops(ops)
        results.append(result)
        if name not in SPELLED:
            ports.extend((index, arg.type.get_shape()) for index, arg in enumerate(block.args[first:]))
    block.add_op(func.ReturnOp(*results))
    entry.update_function_type()
    converted = SimpleNamespace(module=builtin.ModuleOp([entry]), mlir_text=None)
    converted.module.verify()
    register_rows(design, design_rows())  # as capture does before it spells a row
    expand_rows(converted, design)
    if fault:
        fault(converted.module)
    source = FrontendProgram.from_prepared_ir("lanes", ir.print_generic(converted.module))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    lowered = lower_prepared(source, [design], plan, outlined=True).text
    assert outlined.verify(ir.parse(lowered), [design])["host_ops"] == 0
    root.mkdir()
    interface = root / "interface.mlir"
    interface.write_text(lowered)
    context = root / "context.json"
    cfg = hooks.context(hooks.load(ROOT, manifest.load(ROOT)))
    cfg["designs"] = {design.name: str(spec)}
    context.write_text(json.dumps(cfg))
    compile_oot(ROOT, interface, root / "compiled", context=context, design=spec)
    return interface, ports


def lane_references(design):
    """Each placed lane's words, from sequences written here over atlas-torchao's Torch port of the VPU.

    The port's add, subtract, multiply, maximum, minimum, and row reductions share no code with Penguin or the design.
    The unary tables are the design's sealed Penguin words, and the pack is this repository's port of the RTL lane.
    """
    hardware()  # imports atlas-torchao's packages from the pinned checkout
    path = Path(os.environ["ATLAS_TORCHAO_ROOT"]).resolve() / "src/chip/chip_ops.py"
    # The golden producer does not import this file, so its pin is here and not in SOURCES of goldens.py.
    assert sha256(path.read_bytes()).hexdigest() == "5daa48f9ea67350161acba310ddb4a3718b812bc2ac9b65bbf75ea6174ab0ad1"
    spec = importlib.util.spec_from_file_location("chip_ops", path)
    chip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chip)
    vpu = chip.ChipVPU()

    def words(value):
        return (value.contiguous().view(torch.int32) >> 16) & 0xffff

    def binary(name):
        def call(a, b):
            a, b = torch.broadcast_tensors(*(torch.as_tensor(v, dtype=torch.float32) for v in (a, b)))
            return getattr(vpu, name)(a.contiguous(), b.contiguous())
        return call

    def table(name):
        data = np.frombuffer(reference_table(design.numerics["elementwise"][name]), dtype="<u2")
        data = torch.from_numpy(data.astype(np.int32))
        return lambda x, y=None: chip.bf16_bits_to_f32(data[words(x)])

    def rounded(number):
        return float(torch.tensor(number, dtype=torch.bfloat16))

    add, sub, mul, maximum, minimum = (binary(name) for name in ("add", "sub", "mul", "pairwise_max", "pairwise_min"))
    tables = {name: table(name) for name in ("exp", "reciprocal", "square", "sqrt", "tanh", "sin", "cos")}
    exp, reciprocal, square, sqrt, tanh = (tables[name] for name in ("exp", "reciprocal", "square", "sqrt", "tanh"))
    packed = torch.tensor([pack_bf16_lane(word, 127) for word in range(65536)], dtype=torch.uint8)

    def peak(x, y=None):
        return vpu.rmax(x).expand_as(x)

    def total(x, y=None):
        return vpu.rsum(x).expand_as(x)

    def sigmoid(x, y=None):
        # The floor is EXP_FLOOR in atlas-torchao's chip_coverage.py.
        return reciprocal(add(1.0, exp(maximum(sub(0.0, x), -128.0))))

    def gelu(x, y):
        inner = add(x, mul(mul(mul(x, x), x), rounded(0.044715)))
        return mul(x, mul(add(tanh(mul(inner, rounded(math.sqrt(2 / math.pi)))), 1.0), 0.5))

    def softmax(x, y):
        e = exp(maximum(sub(x, peak(x)), -128.0))
        return mul(e, reciprocal(total(e)))

    def spelled(x, y):
        """A row of WIDTH lanes, reduced a tile at a time as the design's evaluate reduces a wide row."""
        kept = torch.arange(32) < WIDTH - 32
        # The spelling negates the tail twice by VMUL to find its maximum, which makes each of its NaNs 0x7fc0.
        tail = torch.where(kept, torch.where(y.isnan(), torch.nan, y), -torch.inf)
        top = maximum(peak(x), peak(tail))
        head, tail = (exp(maximum(sub(v, top), -128.0)) for v in (x, y))
        partials = torch.zeros_like(x)
        partials[..., :2] = torch.cat((vpu.rsum(head), vpu.rsum(torch.where(kept, tail, 0.0))), -1)
        scale = reciprocal(total(partials))
        return mul(head, scale), mul(tail, scale)

    def normalize(x, centered):
        inverse = rounded(1 / x.shape[-1])
        if centered:
            x = sub(x, mul(total(x), inverse))
        variance = mul(total(mul(x, x) if centered else square(x)), inverse)
        return mul(x, reciprocal(sqrt(add(variance, rounded(EPSILON)))))

    def bias(x, y):
        # The image broadcasts a bias row by a column maximum over rows of -inf, so a negative NaN reads as -inf.
        row = y[:, :1]
        return add(x, torch.where(words(row) > 0xff80, -torch.inf, row))

    lanes = {
        "sigmoid": sigmoid, "silu": lambda x, y: mul(x, sigmoid(x)), "gelu_tanh": gelu, "residual_add": add,
        "rms_norm": lambda x, y: normalize(x, False), "layer_norm": lambda x, y: normalize(x, True),
        "softmax": softmax, "relu": lambda x, y: chip.bf16_bits_to_f32(torch.where(words(x) < 0x8000, words(x), 0)),
        "peak": peak, "sum": total, "maximum": maximum, "minimum": minimum, "subtract": sub,
        "scale": lambda x, y: mul(x, SCALE), "bias": bias, **tables,
        **{name: lambda x, y, i=i: spelled(x, y)[i] for i, name in enumerate(SPELLED)},
    }
    references = {name: lambda x, y, lane=lane: words(lane(chip.bf16_bits_to_f32(x), chip.bf16_bits_to_f32(y)))
                  for name, lane in lanes.items()}
    return references | {"pack_fp8": lambda x, y: packed[x]}


def test_placed_lanes_on_every_bf16_word(tmp_path):
    """Every lane reads all 65,536 words as its first operand, and a row reduction reads 32 adjacent words a row.

    A second operand is the word times 0x9e37 modulo 65,536, and a bias row is the first row of that operand's tile.
    The spelled row holds each first operand's tile and 18 lanes of its second operand's tile.
    The seven table lanes, sine and cosine included, are compared with the design's sealed Penguin tables. Merlin
    refuses a word that is wrong in the design alone, so only a word wrong in both is not seen here. atlas-torchao's
    own sine and cosine differ from Penguin on 1,024 inputs each. Every other lane is compared with atlas-torchao's
    VPU, and the pack with this repository's port of the RTL lane.
    """
    design_path, runner = selected()

    design = load(design_path)
    references = lane_references(design)
    declared = design.software["row_programs"].keys() | design.software["elementwise_mappings"].keys()
    assert references.keys() - set(SPELLED) | UNPLACED.keys() | SEPARATE == declared
    assert not references.keys() & UNPLACED.keys()
    for name, reason in UNPLACED.items():
        with pytest.raises((VerifyException, RuntimeError), match=reason):
            compile_lanes(tmp_path / name, design, design_path, [name])

    def tail(words):
        """The second tile of the spelled row: 18 lanes of the second operand, and +0 in the padded lanes."""
        return torch.where(torch.arange(32) < WIDTH - 32, words, 0)

    def differing(root, names, tiles, fault=None):
        """The first operands for which a lane's image and its reference disagree."""
        interface, ports = compile_lanes(root, design, design_path, names, fault=fault)
        linked = root / "linked.mlir"
        emit_image_call(interface, root / "compiled/compile.json", linked, design=design)
        binder = image_binder(ROOT, design=design, penguin=runner, max_cycles=IMAGE_MAX_CYCLES)
        invoke = link_image_calls(linked, design=design, bind=binder)
        x = torch.arange(65536, dtype=torch.int32).reshape(64, 32, 32)[tiles]
        y = x * 0x9e37 & 0xffff
        lanes = torch.arange(32, dtype=torch.bfloat16).view(torch.int16).int().expand(32, 32)
        actual = []
        for a, b in zip(x, y, strict=True):
            feeds = {0: a, "head": a, "tail": tail(b), "lanes": lanes}
            operands = [feeds.get(index, b)[:1 if len(shape) == 1 else 32].to(torch.int16).numpy().tobytes()
                        for index, shape in ports]
            actual.append([np.frombuffer(data, dtype="<u2" if len(data) == 2048 else "u1")
                           for data in invoke(operands, [].append)])
        found = {}
        for name, images in zip(names, zip(*actual), strict=True):
            expected = references[name](x, tail(y) if name in SPELLED else y)
            changed = np.stack(images) != expected.numpy().reshape(len(x), -1)
            if changed.any():
                found[name] = x.numpy().reshape(len(x), -1)[changed].tolist()
        return found

    assert not differing(tmp_path / "lanes", list(references), slice(None))

    def floor(module):
        """The audit's wrong lowering: the emitted row clamps the exponent at -inf where the design says -128."""
        literals = [op for op in module.walk() if isinstance(op, ConstantOp)
                    and isinstance(op.value, IntegerAttr) and op.value.value.data & 0xffff == 0xc300]
        assert literals
        for literal in literals:
            literal.properties["value"] = ConstantOp.from_int_and_width(0xff80, i16).value

    # In the tile from 2 to 510 it changes every x from 336 up.
    assert differing(tmp_path / "floor", ["silu"], slice(16, 17), floor) == {"silu": list(range(0x43a8, 0x4400))}
    # The same change in the spelled row reaches both of its tiles.
    spelled = differing(tmp_path / "spelled", list(SPELLED), slice(16, 17), floor)
    assert {name: len(words) for name, words in spelled.items()} == dict.fromkeys(SPELLED, 928)
