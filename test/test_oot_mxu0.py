"""Compile paired K32 interface tiles through the native Atlas OOT driver."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface.materialize import stamp
from merlin.compiler.interface.tiles import reference_recipe, reuse_options, select_reuse, tile_op, tile_program
from merlin.contracts import load_design
from merlin.oot.grading.probe import compile
from merlin.oot.repository import hooks, manifest
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region


ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin")).resolve()
MAPPING = "mxu0_matmul"


@pytest.fixture(params=[False, True], ids=["reset", "seed"])
def pair(tmp_path, monkeypatch, request):
    spec = Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec")).resolve()
    if not spec.is_dir() or not (BIN / "atlas-opt").is_file() or not (BIN / "atlas-emit").is_file():
        pytest.skip("set ATLAS_MERLIN_SPEC and ATLAS_OOT_BIN_DIR to the Merlin spec and built native tools")
    monkeypatch.setenv("ATLAS_OOT_BIN_DIR", str(BIN))
    design = load_design(spec)
    sample = ir.parse(tile_program(design, MAPPING))
    lhs, rhs = [arg.type for arg in ir.entry_function(sample).body.block.args]
    inputs = [lhs, lhs, rhs]
    if request.param:
        inputs.append(ir.entry_function(sample).function_type.outputs.data[0])
    block = Block(arg_types=inputs)
    tiles = [tile_op(design, MAPPING, (arg, *block.args[2:])) for arg in block.args[:2]]
    results = [tile.results[0] for tile in tiles]
    block.add_ops([*tiles, func.ReturnOp(*results)])
    entry = func.FuncOp("forward", (inputs, [value.type for value in results]), Region(block))
    module = builtin.ModuleOp([entry])
    stamp(module, "test", {design.name: design.sha256})
    separate = tmp_path / "separate.mlir"
    separate.write_text(ir.print_generic(module))
    options = reuse_options(entry, [design], "test")
    assert len(options) == 1
    selected_id = options[0]["id"]
    select_reuse(module, options, [selected_id])
    selected = tmp_path / "selected.mlir"
    selected.write_text(ir.print_generic(module))
    policy = hooks.load(ROOT, manifest.load(ROOT))
    context = tmp_path / "context.json"
    context.write_text(json.dumps(hooks.context(policy, designs={design.name: str(spec)},
                                                 recipe=reference_recipe(design, MAPPING))))
    return separate, selected, context, selected_id, request.param


@pytest.mark.parametrize("retain", [False, True])
def test_native_oot_preserves_exact_residency_choice(tmp_path, pair, retain):
    separate, selected, context, selected_id, seeded = pair
    out = tmp_path / "native"
    receipt = compile(ROOT, selected if retain else separate, out, context=context)
    assert receipt["mapping"] == MAPPING
    assert receipt["selected_weight_residency"] == ([selected_id] if retain else [])
    physical = receipt["physical_weight_residency"]
    if retain:
        edge, = physical
        assert (edge["id"], edge["producer"], edge["consumer"], edge["unit"]) == (selected_id, 0, 1, 0)
        assert edge["push_word"] < edge["producer_word"] < edge["consumer_word"]
    else:
        assert physical == []
    counts = receipt["device_image"]["instruction_counts"]
    assert counts.get("VMATMUL_MXU0", 0) == (0 if seeded else 2)
    assert counts.get("VMATMUL_ACC_MXU0", 0) == (2 if seeded else 0)
    assert counts.get("VMATPUSH_ABF16_MXU0", 0) == (2 if seeded else 0)
    abi = json.loads((out / "abi.json").read_text())
    assert [p["bytes"] for p in abi["inputs"]] == [1024] * 3 + ([2048] if seeded else [])
    assert counts["VMATPOP_BF16_MXU0"] == 2
    assert counts["VMATPUSH_W_MXU0"] == (1 if retain else 2)
    assert counts["DMA_LOAD_ANY"] == (3 if retain else 4) + (4 if seeded else 0)
    assert "VMATMUL_MXU1" not in counts

    # Exercise the emitted image on the selected core when available.
    if all(os.environ.get(key) for key in ("ATLAS_MODELIR_ROOT", "ATLAS_ARC_MODEL", "ATLAS_ARC_STATE")):
        command = [sys.executable, ROOT / "tools/check_compiled_tile.py", out, "--out", tmp_path / "verified"]
        expected = [0x4000, 0xbf80] if seeded else [0x3f80, 0xc000]
        for option, words, byte_count in (("--argument", [0x38, 0xc0, 0x38], 1024),
                                          ("--argument", [0x3f80] if seeded else [], 2048),
                                          ("--golden", expected, 2048)):
            width = byte_count // 1024
            for index, word in enumerate(words):
                data = tmp_path / f"{option[2:]}-{width}-{index}.bin"
                data.write_bytes(word.to_bytes(width, "little") + bytes(byte_count - width))
                command.extend((option, data))
        subprocess.run(command, check=True, capture_output=True, text=True)


def test_native_oot_rejects_a_bad_residency_edge(tmp_path, pair):
    _, selected, context, _, _ = pair
    selected.write_text(selected.read_text().replace("producer = 0 : i64", "producer = 1 : i64"))
    with pytest.raises(RuntimeError, match="invalid tile reuse kind or tile indices"):
        compile(ROOT, selected, tmp_path / "native", context=context)


def test_native_oot_requires_a_matching_recipe(tmp_path, pair):
    separate, _, context, _, _ = pair
    data = json.loads(context.read_text())
    data["quantization"] = None
    context.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="requires the admitted raw finite FP8 recipe"):
        compile(ROOT, separate, tmp_path / "native", context=context)


def test_seeded_abi_checks_fp8_and_bf16_separately(tmp_path, pair, monkeypatch):
    from atlas_mlir_native.tile_abi import TileABI
    from tools import check_compiled_tile as checker

    separate, _, context, _, seeded = pair
    out = tmp_path / "native"
    compile(ROOT, separate, out, context=context)
    abi = json.loads((out / "abi.json").read_text())
    design = load_design(Path(json.loads(context.read_text())["designs"]["atlas"]))
    signature = ir.entry_function(ir.parse(separate.read_text())).function_type
    checker.check_signature(abi, signature, TileABI.selected(design, BIN, mapping=MAPPING), MAPPING)
    operands = [bytes([code]) * 1024 for code in (0x80, 0xfe, 0x7e)]
    if seeded:
        operands.append(bytes.fromhex("7f3f") * 1024)

    def execute():
        checker._execute(MAPPING, (out / "program.bin").read_bytes(), abi, operands, [bytes(2048)] * 2,
                         modelir=None, model=None, state=None, max_cycles=20000)

    def reached_core(*args):
        raise RuntimeError("passed ABI checks")

    monkeypatch.setattr(checker, "_run_arc", reached_core)
    with pytest.raises(RuntimeError, match="passed ABI checks"):
        execute()
    if seeded:
        operands[-1] = bytes.fromhex("0080") * 1024
        with pytest.raises(RuntimeError, match="passed ABI checks"):
            execute()
        for word in (1, 0x8001, 0x7f80, 0xff80, 0x7fc0, 0xffc0):
            operands[-1] = word.to_bytes(2, "little") * 1024
            with pytest.raises(ValueError, match="BF16"):
                execute()
    for nan in (0x7f, 0xff):
        operands[0] = bytes([nan]) * 1024
        with pytest.raises(ValueError, match="FP8 NaN"):
            execute()


def test_image_checks_physical_unit_and_seed_accumulator(tmp_path, pair):
    import struct
    from atlas_mlir_native.device_image import checked_image
    from merlin.contracts import isa

    separate, _, context, _, seeded = pair
    out = tmp_path / "native"
    receipt = compile(ROOT, separate, out, context=context)
    design = load_design(Path(json.loads(context.read_text())["designs"]["atlas"]))
    modes = design.isa["instructions"]
    words = [f"{word:08x}" for word, in struct.iter_unpack("<I", (out / "program.bin").read_bytes())]
    counts = receipt["device_image"]["instruction_counts"]
    checked_image(design, words, counts, mapping=MAPPING)
    extra = isa.encode(modes, "VMATPUSH_W_MXU1", {"source": 0, "weight_slot": 0})
    delay = isa.encode(modes, "DELAY", {"cycles": 64})
    with pytest.raises(ValueError, match="outside the selected"):
        checked_image(design, [f"{extra:08x}", f"{delay:08x}", *words], counts, mapping=MAPPING)
    if seeded:
        index = next(i for i, word in enumerate(words) if isa.decode(modes, int(word, 16))[0] == "VMATPUSH_ABF16_MXU0")
        words[index] = f"{int(words[index], 16) ^ 0x80:08x}"
        with pytest.raises(ValueError, match="accumulator"):
            checked_image(design, words, counts, mapping=MAPPING)


@pytest.mark.parametrize(("mapping", "kind", "ack"), [
    ("mxu0_matmul", "retain_weight", "physical_weight_residency"),
    ("mxu1_matmul", "retain_rounded_partial", "physical_partial_residency"),
])
def test_selected_chain_honors_residency(tmp_path, mapping, kind, ack):
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.interface.tiles import SOURCE, TILE
    from merlin.compiler.pipeline import lower_prepared
    from merlin.oot.repository.forms import supports_region

    spec = Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec")).resolve()
    design = load_design(spec)
    policy = hooks.load(ROOT, manifest.load(ROOT))
    module = ir.parse(tile_program(design, mapping))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    second = tile_op(design, mapping, [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))
    recipe = reference_recipe(design, mapping)

    def lower():
        return lower_prepared(prepared, [design], policy.plan, tile_recipe=recipe,
                              supports_region=lambda r: supports_region(policy.manifest, r))

    search = lower().dispatch_search
    edge, = [r for r in search["tile_reuse_candidates"] if r["kind"] == kind]
    policy.plan["placement"]["automatic"]["tile_reuse"] = {search["program_key"]: [edge["id"]]}
    source = tmp_path / "chain.mlir"
    source.write_text(lower().text)
    assert source.read_text().count('"merlin_iface.dispatch"') == 1
    context = tmp_path / "context.json"
    context.write_text(json.dumps(hooks.context(policy, designs={design.name: str(spec)},
                                                 recipe=recipe if mapping == MAPPING else None)))
    receipt = compile(ROOT, source, tmp_path / "image", context=context)
    assert [r["id"] for r in receipt[ack]] == [edge["id"]]


def test_partial_chain_keeps_the_raw_route():
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.interface.tiles import SOURCE, TILE
    from merlin.compiler.pipeline import lower_prepared
    from merlin.oot.repository.forms import supports_region

    spec = Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec"))
    design = load_design(spec)
    policy = hooks.load(ROOT, manifest.load(ROOT))
    module = ir.parse(tile_program(design, MAPPING))
    fn = ir.entry_function(module)
    block = fn.body.block
    first, ret = block.ops
    second = tile_op(design, MAPPING, [*block.args, first.results[0]])
    separate = tile_op(design, MAPPING, list(reversed(block.args)))
    block.erase_op(ret)
    block.add_ops([second, separate, func.ReturnOp(second.results[0], separate.results[0])])
    fn.update_function_type()
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))
    lowered = lower_prepared(prepared, [design], policy.plan, tile_recipe=reference_recipe(design, MAPPING),
                             supports_region=lambda r: supports_region(policy.manifest, r))
    assert '"merlin_iface.dispatch"' not in lowered.text
    assert lowered.text.count('"merlin_iface.tile"') == 3


def test_raw_compiler_does_not_offer_the_authored_schedule():
    from merlin.oot.repository.forms import supports_region

    region = {"parameters": {"chain": ["vpu_quantize_static", "mxu1_scaled_bias", "vpu_relu"]}}
    assert not supports_region(manifest.load(ROOT), region)


@pytest.fixture
def authored_chain(request):
    from types import SimpleNamespace
    from merlin.compiler.frontend.prepare import FrontendProgram
    from merlin.compiler.pipeline import lower_prepared
    from atlas_mlir_native import connected

    spec = Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec"))
    design = load_design(spec)
    bf = builtin.TensorType(builtin.bf16, (32, 32))
    types = [bf, builtin.TensorType(builtin.i8, (32, 32)), builtin.TensorType(builtin.i32, (32, 1)),
             builtin.TensorType(builtin.bf16, (32,))]
    block = Block(arg_types=types)
    pack = tile_op(design, connected.PACK, block.args[:1], exponent=-1, source=True)
    linear = tile_op(design, connected.LINEAR, [*pack.results, *block.args[1:]], source=True)
    relu = tile_op(design, connected.RELU, linear.results, source=True)
    nodes = {"pack": pack, "linear": linear, "relu": relu}
    if getattr(request, "param", None) == "pack_exit":
        nodes["exit"] = tile_op(design, connected.PACK, relu.results, exponent=-3, source=True)
    for key, op in nodes.items():
        op.attributes["prov.region_id"] = builtin.StringAttr(key)
        op.attributes["prov.original_sites"] = builtin.ArrayAttr([builtin.StringAttr(key)])
    outputs = nodes.get("exit", relu).results
    block.add_ops([*nodes.values(), func.ReturnOp(*outputs)])
    module = builtin.ModuleOp([func.FuncOp("forward", (types, [v.type for v in outputs]), Region(block))])
    contracts = {"pack": (connected.PACK, -1), "linear": (connected.LINEAR, None), "relu": (connected.RELU, None)}
    recipes = [reference_recipe(design, name) for name, _ in contracts.values()]
    if "exit" in nodes:
        contracts["exit"] = (connected.PACK, -3)
    policy = hooks.load(ROOT, manifest.load(ROOT))
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    lowered = lower_prepared(prepared, [design], policy.plan, tile_recipe=recipes,
                             supports_region=connected.authored_support(policy.manifest, design))
    dispatch, _ = ir.entry_function(ir.parse(lowered.text)).body.block.ops
    adapter = SimpleNamespace(nodes=nodes, chains={}, image_selection=SimpleNamespace(candidates=None))
    return adapter, contracts, dispatch


def test_connected_rejects_codes_in_the_weight_port(authored_chain):
    from atlas_mlir_native import connected

    _, _, dispatch = authored_chain
    pack, product, _, _ = dispatch.regions[0].block.ops
    x, exponent, weight, sw, bias = product.operands
    product.operands = [weight, exponent, x, sw, bias]
    assert product.operands[2] is pack.results[0]
    with pytest.raises(ValueError, match="both results"):
        connected.virtual_program(dispatch, 0)


def test_connected_refuses_failed_image_without_publishing(authored_chain, monkeypatch):
    from atlas_mlir_native import connected

    adapter, contracts, dispatch = authored_chain

    from atlas_mlir_native.authored_images import ImageSelection

    spec = Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec"))
    adapter.image_selection = ImageSelection(load_design(spec), BIN)
    adapter.quantizer_reference_sites = {"pack": "activation"}
    original = connected.virtual_program

    def wrong_unary(op, base):
        text, ports = original(op, base)
        return text.replace('kind = "relu"', 'kind = "exp2"'), ports

    monkeypatch.setattr(connected, "virtual_program", wrong_unary)
    with pytest.raises(ValueError, match="requires 1 occurrences of VRELU, emitted 0"):
        connected.prove_dispatches(adapter, contracts, [dispatch])
    assert adapter.chains == {}


@pytest.mark.parametrize("authored_chain", ["pack_exit"], indirect=True)
def test_connected_pack_exit_returns_codes_and_exponent(authored_chain):
    import numpy as np
    from atlas_mlir.exactness.penguin_model import run_program
    from atlas_mlir_native import connected
    from atlas_mlir_native.authored_images import ImageSelection
    from merlin.verification import reference
    from merlin.verification.tile import evaluator

    adapter, contracts, dispatch = authored_chain
    spec = Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec"))
    design = load_design(spec)
    adapter.image_selection = ImageSelection(design, BIN)
    adapter.quantizer_reference_sites = {"pack": "activation", "exit": "output"}
    connected.prove_dispatches(adapter, contracts, [dispatch])
    (_, image, (inputs, outputs), _, _), = adapter.image_selection.candidates.values()
    bf = reference.storage_dtype("bf16")
    args = [(np.arange(1024).reshape(32, 32) % 4).astype(bf), np.eye(32, dtype=np.int8) * 0x38,
            np.zeros((32, 1), np.int32), np.arange(32).astype(bf)]
    expected = evaluator([design])(dispatch, {id(v): a for v, a in zip(dispatch.operands, args, strict=True)})
    dram = [(p["address"], x.tobytes()) for p, x in zip(inputs, args, strict=True)]
    run = run_program(image, interlocked=True, dram=dram,
                      dump_dram=[(p["address"], p["bytes"]) for p in outputs])
    assert run.halted
    codes, exponent = run.dram
    assert codes == expected[0].tobytes()
    assert exponent[:4] == expected[1].tobytes() == (-3).to_bytes(4, "little", signed=True)
    assert exponent[4:] == bytes(28)
