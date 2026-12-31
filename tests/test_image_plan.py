"""Plan the images of a placed program, without a capture."""

from functools import partial
from itertools import accumulate
import os
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.verification import native
from xdsl.dialects import arith
from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, i64, StringAttr
from xdsl.dialects.func import CallOp, ReturnOp
from atlas_mlir import image_graph, image_graph as graph
from atlas_mlir.image_graph import (WORD_BYTES, _chains, _cuts, _ends, _image_cost, _loop_words, _looped,
                                    _recut, _reloads, _split, image_capacity, localize_scalars, order_by_kind,
                                    order_by_plan, plan_images)
from atlas_mlir_native.virtual_quantizer import packs, powers
import copy
from merlin.compiler.interface.elementwise import emit_binary
from merlin.compiler.interface.functions import emit_function
from merlin.compiler.interface.tiles import PINS, tile_program
from merlin.compiler.interface.unary import emit
from merlin.compiler.placement import outlined
from merlin.contracts.numerics.elementwise import reference_table
from placed_text import rewrite
from test_loop_image import image, lower
from xdsl.ir import Block, Region

SPEC = Path(os.environ["MERLIN_OOT_DESIGN"])
design = load_design(SPEC)


@pytest.fixture
def straight(monkeypatch):
    """A planner that holds no line, so that it plans no loop."""
    monkeypatch.setattr(image_graph, "HELD_LINES", 0)


def _framed(capacity, slots):
    return dict(capacity, **dict.fromkeys(("frame_bytes", "loop_frame_bytes"),
                                          slots * capacity["slot_bytes"] + capacity["frame_guard_bytes"]))


def test_balance_independent_chains_with_a_shared_weight():
    module = ir.parse(tile_program(design, "mxu1_matmul", outlined=True))
    entry = ir.entry_function(module)
    block = entry.body.block
    first, ret = block.ops
    row, = outlined.dispatches(module)
    pins = {key: row.attributes[key] for key in PINS}
    outputs = [first.results[0]]
    for _ in range(3):
        activation = block.insert_arg(block.args[0].type, len(block.args))
        call = outlined.insert_tile(module, design, row.mapping, [activation, block.args[1]], outputs[0].type, pins)
        block.insert_op_before(call, ret)
        outputs.extend(call.results)
    ret.operands = outputs
    entry.update_function_type()
    program = PlacedProgram(ir.print_generic(module), design)
    capacity = image_capacity(design)
    assert list(plan_images(program, _framed(capacity, 9))) == [(0, 1, 2, 3)]
    # Three chains fit, but two equal images avoid a smaller tail.
    assert list(plan_images(program, _framed(capacity, 7))) == [(0, 1), (2, 3)]


def _rectangle_in_a_run(design, small=False):
    """Two rows meet three columns, the rows inside the columns. A product on a partial of its own stands before and
    behind them in the same run. A small product may stand in front, which shares its row with the next call."""
    module = ir.parse(tile_program(design, "mxu1_matmul", outlined=True))
    entry = ir.entry_function(module)
    block = entry.body.block
    first, ret = block.ops
    matmul, = outlined.dispatches(module)
    pins = {key: matmul.attributes[key] for key in PINS}
    tile, partial = block.args[0].type, first.results[0].type

    def port(kind):
        return block.insert_arg(kind, len(block.args))

    def call(operands, before=ret):
        op = outlined.insert_tile(module, design, matmul.mapping, operands, partial, pins)
        block.insert_op_before(op, before)
        return op.results[0]

    rows, columns = [block.args[0], port(tile)], [block.args[1], port(tile), port(tile)]
    row = port(tile)
    outputs = [call([row, port(tile)], before=first)] if small else []
    outputs += [call([row, port(tile), port(partial)], before=first), first.results[0]]
    outputs += [call([rows[r], columns[c]]) for c in range(3) for r in range(2) if r or c]
    outputs.append(call([port(tile), port(tile), port(partial)]))
    ret.operands = outputs
    entry.update_function_type()
    return ir.print_generic(module)


def test_a_product_inside_a_run_is_cut_out_and_looped_in_wide_rectangles(monkeypatch):
    text = _rectangle_in_a_run(design)
    program = PlacedProgram(text, design)
    # The frame of a loop holds two columns and not three, so one loop takes two columns and the next one the third.
    capacity = dict(image_capacity(design), frame_bytes=18000, loop_frame_bytes=28000)
    assert list(plan_images(program, capacity)) == [(0,), (1, 2, 3, 4), (5, 6), (7,)]
    # With no line to hold there is no loop, so the run is cut by size alone, into equal images.
    monkeypatch.setattr("atlas_mlir.image_graph.HELD_LINES", 0)
    assert list(plan_images(PlacedProgram(text, design), capacity)) == [(0, 1), (2, 3), (4, 5), (6, 7)]


@pytest.mark.parametrize("operands", ["%0, %1", "%1, %0"])  # the sum may read the earlier chain first
def test_a_sum_ends_the_chain_that_stands_right_before_it(operands):
    tile, both = "tensor<32x32xbf16>", "(tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16>"
    module = ir.parse(f"""
func.func private @tile{both}
func.func @main(%a: {tile}, %b: {tile}) -> {tile} {{
  %0 = func.call @tile(%a, %b) : {both}
  %1 = func.call @tile(%b, %a) : {both}
  %2 = func.call @tile({operands}) : {both}
  func.return %2 : {tile}
}}""")
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    rows = [SimpleNamespace(mapping=mapping, call=call, is_elementwise=False)
            for mapping, call in zip(("mxu1_matmul", "mxu1_matmul", "bias"), calls, strict=True)]
    # The sum reads the value of its chain, which is place 0, and the result of the earlier one.
    places = [0 if value is calls[1].results[0] else value for value in calls[2].operands]
    assert {*places} == {0, calls[0].results[0]}
    assert [(chain["end"], chain["finish"]) for chain in _chains(rows)] == [(1, ()), (3, (("bias", None, *places),))]


def test_the_calls_between_two_loops_are_planned_together():
    program = PlacedProgram(_rectangle_in_a_run(design, small=True), design)
    # One loop takes the whole rectangle, and straight-line images hold less. The small product and the call behind it
    # read one row, so an image of both loads it once.
    capacity = dict(image_capacity(design), frame_bytes=18000)
    assert list(plan_images(program, capacity)) == [(0, 1), (2, 3, 4, 5, 6, 7), (8,)]


def _grid(design, rows, columns, depth, *, pack=None, plain=0, turned=False):
    """Chains of MXU1 steps, one for each pair of a row of activations and a column of weights.

    With the dispatch of a pack each activation is packed in the program, but for the last `plain` ones of each row.
    When turned, every second column walks K backwards."""
    module = ir.parse(tile_program(design, "mxu1_matmul", outlined=True))
    entry = ir.entry_function(module)
    block = entry.body.block
    row, = outlined.dispatches(module)
    pins, output, ret = {key: row.attributes[key] for key in PINS}, row.call.results[0].type, block.last_op
    activations, weights = ([[block.insert_arg(block.args[side].type, len(block.args)) for _ in range(depth)]
                             for _ in range(count)] for side, count in enumerate((rows, columns)))
    outputs, shared = [], {}
    if pack:
        for panel in activations:
            for k in range(depth - plain):
                value = block.insert_arg(pack.call.operands[0].type, len(block.args))
                call = outlined.insert(module, [value], [panel[k].type], pack.function.body.clone(), pack.attributes)
                block.insert_op_before(call, ret)
                block.erase_arg(panel[k])
                panel[k] = call.results[0]
    for n, column in enumerate(weights):
        for panel in activations:
            partial = []
            for operands in list(zip(panel, column))[::-1 if turned and n % 2 else 1]:

                call = outlined.insert_tile(module, design, row.mapping, [*operands, *partial], output, pins, shared=shared)
                block.insert_op_before(call, ret)
                partial = call.results
            outputs.extend(partial)
    ret.operands = outputs
    block.erase_op(row.call)
    module.body.block.erase_op(row.function)
    entry.update_function_type()
    return ir.print_generic(module)


# SiLU as a placed program has it, x * reciprocal(exp(max(0 - x, -88)) + 1). An operand is the place of an earlier value,
# with 0 for the product, or "port" for a tile from outside, or the bits of a literal.
SILU = (("subtract", 0x8000, 0), ("maximum", 1, 0xC2B0), ("exp", 2), ("bias", 3, 0x3F80), ("reciprocal", 4),
        ("scale", 0, 5))


def _with_lanes(design, text, lanes, returned=()):
    """A grid with lanes behind its chains, lane by lane over all chains as Merlin places them. The values at the places in
    `returned` leave the program beside the last ones. The lanes before one that reads "gate" stand behind the first half
    of the chains. That one and the later ones stand behind the second half, and only the values of these leave. A tuple
    gives its literals to the chains in turn."""
    module = ir.parse(text)
    entry, none = ir.entry_function(module), DenseArrayBase.from_list(i64, [])
    block = entry.body.block
    values = [[value] for value in block.last_op.operands]
    gates = values[:len(values) // 2] if any("gate" in lane for lane in lanes) else []
    lines = gates or values
    for name, *operands in lanes:
        semantics = design.numerics["elementwise"][name]
        attributes = {"unit": StringAttr(design.name), "mapping": StringAttr(name), "kind": StringAttr("elementwise"),
                      "sites": ArrayAttr([]), "resident": none, "resident_results": none}
        if "gate" in operands:
            lines = values = values[len(gates):]
        for n, line in enumerate(lines):
            kind = line[0].type
            read = [block.insert_arg(kind, len(block.args)) if v == "port" else gates[n][-1] if v == "gate" else
                    v[n % len(v)] if isinstance(v, tuple) else line[v] if v <= len(lanes) else v for v in operands]
            tiles = [v for v in read if not isinstance(v, int)]
            body = Block(arg_types=[kind] * len(tiles))
            args = iter(body.args)
            inner = [v if isinstance(v, int) else next(args) for v in read]
            extra = {"table": reference_table(semantics)} if semantics["rounding"] == "table" else {"nan": semantics.get("nan")}
            ops = (emit_binary(semantics, *inner) if len(inner) == 2 else
                   emit_function(design, name, *inner) if semantics["rounding"] == "function" else
                   emit(*inner, semantics["operations"][0], **extra))
            body.add_ops([*ops, ReturnOp(ops[-1].results[0])])
            call = outlined.insert(module, tiles, [kind], Region(body), attributes)
            block.insert_op_before(call, block.last_op)
            line.append(call.results[0])
    block.last_op.operands = [line[place] for place in (*returned, -1) for line in values]
    entry.update_function_type()
    return ir.print_generic(module)


@pytest.fixture
def small(monkeypatch):
    """A capacity whose straight-line images hold less than the products of these tests, for the link too."""
    capacity = dict(image_graph.image_capacity(design), frame_bytes=1 << 17)
    monkeypatch.setattr(image_graph, "image_capacity", lambda *_: capacity)
    return capacity


def test_lanes_of_two_chains_do_not_follow_a_loop(small):
    text = _with_lanes(design, _grid(design, 2, 9, 13), (("scale", 0, "port"),))
    module = ir.parse(text)
    calls = [op for op in ir.entry_function(module).body.block.ops if isinstance(op, CallOp)]
    for call, other in zip(calls[-18:], calls[12:-18:13]):  # every lane reads its chain and the first one
        call.operands[1] = calls[12].results[0] if other is not calls[12] else calls[25].results[0]
    program = PlacedProgram(ir.print_generic(module), design)
    assert next(iter(plan_images(program, small))) == tuple(range(2 * 9 * 13))
    assert _looped(program, program.dispatches, small) is None


@pytest.mark.parametrize("change", ("cross", "partial", "returned"))
def test_a_gate_pairs_whole_rounds_on_the_same_lines_and_has_one_reader(change):
    program = PlacedProgram(_with_lanes(design, _grid(design, 2, 4, 1), (("scale", 0, "gate"),)), design)
    rows = program.dispatches
    first, second = (row.call for row in rows[-4:-2])
    if change == "cross":
        first.operands[1], second.operands[1] = second.operands[1], first.operands[1]
    elif change == "partial":
        rows = rows[:-1]  # Both factors of the last pair leave the image.
    else:
        first.parent.last_op.operands[0] = first.operands[1]
    assert _looped(program, rows, image_capacity(design)) is None


def test_a_loop_is_taken_where_its_words_save_more_than_its_bytes_cost():
    """Either plan takes two images and one launch, since every last lane reads two chains. The host loads each word."""
    chains = 8
    module = ir.parse(_with_lanes(design, _grid(design, 1, chains, 16), (("scale", 0, 0x3A80), ("bias", 1, "port"),
                                                                         ("bias", 2, "port"))))
    calls = [op for op in ir.entry_function(module).body.block.ops if isinstance(op, CallOp)]
    ends = [call.results[0] for call in calls[-2 * chains:-chains]]
    for call, other in zip(calls[-chains:], [*ends[1:], ends[0]]):
        call.operands[1] = other
    program = PlacedProgram(ir.print_generic(module), design)
    capacity = dict(image_capacity(design), frame_bytes=3 << 16)
    plan = list(plan_images(program, capacity))
    cuts = _cuts(program, program.dispatches, capacity)
    straight = _split(program, [range(a, b) for a, b in zip(cuts, cuts[1:])], capacity)
    (words, moved), (more, fewer) = (map(sum, zip(*(_image_cost(program, image, capacity) for image in images)))
                                     for images in (plan, straight))
    assert _looped(program, [program.dispatches[i] for i in plan[0]], capacity) and len(plan) == len(straight)
    assert moved > fewer and moved + WORD_BYTES * words < fewer + WORD_BYTES * more


def test_a_bias_counts_alike_inside_its_chain_and_behind_all_chains():
    """All chains end with one bias and two gates. The bias of the last chain stands right behind it, all others behind all
    chains."""
    ends = ("bias", 0, "port"), ("scale", 1, "port"), ("scale", 2, "port")
    module = ir.parse(_with_lanes(design, _grid(design, 2, 9, 13), ends))
    block = ir.entry_function(module).body.block
    lanes = [row.call for row in outlined.dispatches(module)[2 * 9 * 13:]]
    for n, lane in enumerate(lanes):
        lane.operands[1] = lanes[n - n % 18].operands[1]
    lanes[17].detach()
    block.insert_op_before(lanes[17], lanes[0])
    for arg in [arg for arg in block.args if not arg.uses]:
        block.erase_arg(arg)
    ir.entry_function(module).update_function_type()
    program, capacity = PlacedProgram(ir.print_generic(module), design), image_capacity(design)
    chains = _looped(program, program.dispatches, capacity)
    assert sorted(len(chain["tail"]) for chain in chains) == [2, *[3] * 17]
    assert len(_ends(chains, capacity)[0]) == 1 and _reloads(chains, capacity) == 0


@pytest.mark.parametrize("host, separate, order", [
    ("", ["i32"], [0, 4, 1, 5, 2, 6, 3, 7]), ("%c = arith.constant 0 : i32", ["i32"], list(range(8))),
    ("", [], list(range(8)))], ids=["one run", "a host operation between", "no lane of its own"])
def test_the_calls_of_a_lane_with_its_own_images_run_together(host, separate, order):
    """Two products that each restore with a power of their own exponent. The powers stand between no other calls."""
    tile, cell = "tensor<32x32xbf16>", "tensor<1x1xi32>"
    types = {"tile": f"({tile}, {tile}) -> {tile}", "peak": f"({tile}) -> {cell}", "power": f"({cell}, {cell}) -> {tile}"}
    calls = [("tile", "%a, %b"), ("peak", "%0"), ("power", "%1, %1"), ("tile", "%0, %2"),
             ("tile", "%b, %a"), ("peak", "%4"), ("power", "%5, %5"), ("tile", "%4, %6")]
    lines = [f"%{n} = func.call @{name}({args}) : {types[name]}" for n, (name, args) in enumerate(calls)]
    module = ir.parse("\n".join([*(f"func.func private @{name}{typ}" for name, typ in types.items()),
                                 f"func.func @main(%a: {tile}, %b: {tile}) -> ({tile}, {tile}) {{", *lines[:4], host,
                                 *lines[4:], f"func.return %3, %7 : {tile}, {tile}", "}"]))
    functions = {op.sym_name.data: op for op in module.ops}
    rows = [SimpleNamespace(call=op, is_move=False, mapping=op.callee.string_value(), function=functions[op.callee.string_value()])
            for op in ir.entry_function(module).body.block.ops if op.name == "func.call"]
    assert order_by_kind(rows, {"separate_port_types": separate}) == order


def _named_rows(module):
    """The calls of a program as the planner reads them, each with the name of its function as its mapping."""
    functions = {op.sym_name.data: op for op in module.ops}
    return [SimpleNamespace(call=op, unit=0, is_move=name == "gather", is_elementwise=False, mapping=name,
                            function=functions[name], block=functions[name].body)
            for op in ir.entry_function(module).body.block.ops if op.name == "func.call"
            for name in [op.callee.string_value()]]


def _program(types, calls, arguments, results):
    """The text of a program that makes CALLS, (name, operands), of functions with these TYPES."""
    return "\n".join([*(f"func.func private @{name}{typ}" for name, typ in types.items()),
                      f"func.func @main({', '.join(f'%{name}: {typ}' for name, typ in arguments.items())}) "
                      f"-> ({', '.join(results.values())}) {{",
                      *(f"%{n} = func.call @{name}({args}) : {types[name]}" for n, (name, args) in enumerate(calls)),
                      f"func.return {', '.join(results)} : {', '.join(results.values())}", "}"])


def test_a_gather_is_judged_in_the_order_of_the_images(tmp_path, monkeypatch):
    """One PACK stands before the power of two that the other needs. It waits for the gather when images are planned."""
    tile, code, cell = "tensor<32x32xbf16>", "tensor<32x32xi8>", "tensor<1x1xi32>"
    types = {"peak": f"({tile}) -> {cell}", "power": f"({cell}) -> {tile}", "pack_fp8": f"({tile}) -> {code}",
             "gather": f"({code}, {code}) -> {code}"}
    calls = [("pack_fp8", "%b"), ("peak", "%a"), ("power", "%1"), ("pack_fp8", "%2"), ("gather", "%0, %3")]
    source = tmp_path / "interface.mlir"
    source.write_text(_program(types, calls, dict(a=tile, b=tile), {"%4": code}))
    capacity = {"separate_port_types": ["i32"]}
    monkeypatch.setattr(image_graph, "window_copy", lambda block: True)
    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    monkeypatch.setattr(image_graph, "image_capacity", lambda design: capacity)
    assert list(image_graph._runs(_named_rows(image_graph._to_plan(source)), capacity)) == [(0, 1), (1, 2), (2, 3), (3, 5)]
    assert list(image_graph._runs(_named_rows(image_graph._to_plan(source, capacity)), capacity)) == [(0, 1), (1, 2), (2, 5)]
    assert not image_graph.split_gathers(source, None)


def test_a_flatten_reads_a_public_fp8_tile(tmp_path, monkeypatch):
    code = "tensor<32x32xf8E4M3FN>"
    source = tmp_path / "interface.mlir"
    source.write_text(_program({"gather": f"({code}) -> {code}"}, [("gather", "%x")], {"x": code}, {"%0": code}))
    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    monkeypatch.setattr(image_graph, "window_copy", lambda block: None)
    assert not image_graph.split_gathers(source, design)


def test_the_calls_take_the_order_by_kind_before_the_order_by_product(tmp_path, monkeypatch):
    """The exponent stands between two chains of one product. They come together only once it has left their run."""
    tile, code, cell = "tensor<32x32xbf16>", "tensor<32x32xi8>", "tensor<1x1xi32>"
    types = {"mxu1_matmul": f"({code}, {code}) -> {tile}", "silu": f"({tile}) -> {tile}", "peak": f"({tile}) -> {cell}"}
    calls = [("mxu1_matmul", "%a, %b"), ("silu", "%0"), ("peak", "%x"), ("mxu1_matmul", "%a, %c")]
    source = tmp_path / "interface.mlir"
    source.write_text(_program(types, calls, dict(a=code, b=code, c=code, x=tile), {"%1": tile, "%2": cell, "%3": tile}))
    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    planned = image_graph._to_plan(source, {"separate_port_types": ["i32"]})
    assert [row.mapping for row in _named_rows(planned)] == ["mxu1_matmul", "mxu1_matmul", "silu", "peak"]


def test_a_product_waits_for_the_step_that_loads_its_columns_anyway(tmp_path, monkeypatch):
    """Two rows meet two columns, and a tile of the second row waits for the host. The first row could run a device
    step early, but then each step loads both columns, and no loop holds the product."""
    module = ir.parse(_grid(design, 2, 2, 2))
    block = ir.entry_function(module).body.block
    chains = outlined.dispatches(module)
    early, tile = chains[0].call, chains[2].call.operands[0]
    first = early.clone()
    block.insert_op_before(first, early)
    host = arith.TruncFOp(first.results[0], tile.type)
    block.insert_op_before(host, early)
    tile.replace_all_uses_with(host.results[0])
    block.erase_arg(tile)
    ret = block.last_op
    ret.operands = [*ret.operands, *first.results]
    ir.entry_function(module).update_function_type()
    source, context = tmp_path / "interface.mlir", tmp_path / "context.json"
    source.write_text(ir.print_generic(module))
    context.write_text("{}")

    def stop(_, slices):
        raise LookupError(sorted(sliced.count('"func.call"') for sliced in slices))

    monkeypatch.setattr(image_graph, "_parallel", stop)
    with pytest.raises(LookupError) as found:
        image_graph.link(source, tmp_path / "out", design=design, design_path=SPEC, context=context)
    assert found.value.args[0] == [1, 8]


def test_neighbouring_chains_split_k_to_load_each_tile_once(straight):
    depth = 16
    text = _grid(design, 2, 2, depth)
    program = PlacedProgram(text, design)

    def traffic(calls, plan):
        ports = [program.image_ports([calls[i] for i in image]) for image in plan]
        return [[sum(v.type.element_type.bitwidth * 128 for v in side) for side in image] for image in ports]

    # One chain fills an image, so the plan in the order of capture loads each of the 64 operand tiles twice.
    capacity = _framed(image_capacity(design), 2 * depth + 4)
    cuts = _cuts(program, program.dispatches, capacity)
    assert traffic(program.dispatches, [range(a, b) for a, b in zip(cuts, cuts[1:])]) == [[32 * 1024, 2048]] * 4
    chains = {call: n // depth for n, call in enumerate(row.call for row in program.dispatches)}
    plan = plan_images(program, capacity)
    calls = program.dispatches
    # Planning leaves the program as it is. Its text in the order of the plan is a program of its own.
    assert ir.print_generic(program.module) == text and [row.call for row in calls] == list(chains)
    order = [i for image in plan for i in image]
    assert order != sorted(order) == list(range(len(chains)))
    placed = PlacedProgram(rewrite(text, lambda module: order_by_plan(module, plan)), design)
    reads = [[[v.index for v in row.call.operands[:2]] for row in rows] for rows in (placed.dispatches, calls)]
    assert reads[0] == [reads[1][i] for i in order]
    # Eight steps of all four chains, then seven, then one. Each tile is loaded once, and two cuts carry four partials.
    assert [len(image) for image in plan] == [32, 28, 4]
    assert traffic(calls, plan) == [[32 * 1024, 4 * 2048], [28 * 1024 + 4 * 2048, 4 * 2048], [4 * 1024 + 4 * 2048, 4 * 2048]]
    # Inside an image a chain stays in one piece, so its partial stays in the accumulator.
    for image in plan:
        order = [chains[calls[i].call] for i in image]
        assert order == sorted(order)
    ends = list(accumulate(map(len, plan), initial=0))
    placed.image_graph({tuple(range(a, b)): symbol for a, b, symbol in zip(ends, ends[1:], plan.values())})
    # Chains that share an image already stay in the order of capture.
    whole = PlacedProgram(text, design)
    assert list(plan_images(whole, image_capacity(design))) == [tuple(range(len(chains)))]
    assert ir.print_generic(whole.module) == text


def test_a_refused_image_is_halved_between_chains():
    program, capacity = PlacedProgram(_grid(design, 1, 4, 4), design), image_capacity(design)
    selection = {tuple(range(12)): "refused", tuple(range(12, 16)): "accepted"}

    def pieces(capacity):
        halves = _recut(program, selection, {"refused"}, capacity)
        assert [i for image in halves for i in image] == list(range(16)) and len(set(halves.values())) == len(halves)
        return list(map(len, halves))

    # The middle row of three chains of four lies inside the second one. A half that does not fit is cut again.
    assert pieces(capacity) == [4, 8, 4]
    assert pieces(_framed(capacity, 9)) == [4, 4, 4, 4]


@pytest.mark.parametrize("key", ["frame_bytes", "frame_guard_bytes"])
def test_a_design_with_another_frame_than_the_native_compiler_is_refused(key):
    other = copy.deepcopy(design)
    other.software["programming"]["image_capacity"][key] *= 2
    with pytest.raises(ValueError, match="disagree on the frame"):
        image_capacity(other)


def test_a_loop_in_ddr_takes_more_tiles_and_ports_than_straight_code():
    ddr = image_capacity(design)

    def looped(rows, columns, steps, **bounds):
        program = PlacedProgram(_grid(design, rows, columns, steps), design)
        return _looped(program, program.dispatches, ddr | bounds) is not None

    # Two held lines of 150 tiles need more than the spill window of straight code.
    assert looped(2, 2, 150) and not looped(2, 2, 150, loop_spill_bytes=ddr["spill_bytes"])
    # Ten lines of 110 tiles are more than one frame, of which two lines are held.
    assert looped(2, 8, 110) and not looped(2, 8, 110, loop_frame_bytes=ddr["frame_bytes"])
    # Two FP8 tiles share a slot, the two ranges of tiles may start one, and the planner counts two slots for each result.
    frame = (550 + 2 + 2 * 16) * ddr["slot_bytes"] + ddr["frame_guard_bytes"]
    assert looped(2, 8, 110, loop_frame_bytes=frame) and not looped(2, 8, 110, loop_frame_bytes=frame - 1)
    # The words of the loop fit one launch, and its blocks the work limit of the timing check.
    assert not looped(2, 2, 150, imem_bytes=16384) and looped(2, 2, 150, imem_bytes=0)
    most = ddr["block_words"] // 28
    assert looped(2, 2, most) and not looped(2, 2, most + 1)


THREE = (0x3A80, 0x3A80, 0x3B00, 0x3B00, 0x3C00, 0x3C00)  # a scale for each pair of chains in turn, the same in both rows


@pytest.mark.parametrize("grid, lanes, moves", [
    ((8, 24, 5), (*SILU, ("scale", 6, "port")), 0),
    ((8, 24, 5), (*SILU, ("scale", 0, "gate")), 24),  # each held line clears, writes, and reads its slot
    # Three kinds of end write the slot, and three read it.
    ((2, 12, 40), (*SILU, ("scale", 6, THREE), ("scale", 0, "gate"), ("scale", 1, THREE)), 14),
])
def test_the_planner_counts_the_tiles_and_the_moves_of_the_ends_of_a_loop(tmp_path, grid, lanes, moves):
    """Lanes end the chains with a tile of their own, or with the result of another chain."""
    from test_loop_image import native

    program = PlacedProgram(_with_lanes(design, _grid(design, *grid), lanes), design)
    rows, capacity = program.dispatches, image_capacity(design)
    _, slices, _ = program.image_graph({tuple(range(len(rows))): "atlas_image_0"})
    virtual, abi = lower(tmp_path, native.lower_placed_tiles(slices["atlas_image_0"], [])[0])
    words = len(image(tmp_path, virtual)) // 4
    chains = _looped(program, rows, capacity)
    estimate = _loop_words(rows, chains, capacity)
    assert "loop" in abi and words < estimate < words * 1.4
    # Each move of a value that one round hands to the next takes two words.
    slots = re.findall(r'(%\w+) = "atlas.virtual_slot"\(\) <\{[^\n]*kind = "bf16"', virtual)
    assert moves == sum(len(re.findall(rf'virtual_(?:save|restore)"\([^)]*{slot}\b', virtual)) for slot in slots)
    assert estimate - _loop_words(rows, [{**c, "hands": False} for c in chains], capacity) == 2 * moves


def test_padding_constant_stays_in_each_host_region():
    text = """builtin.module {
      func.func private @device(tensor<32xbf16>) -> tensor<32xbf16>
      func.func @forward() -> tensor<32xbf16> {
        %c = arith.constant 0.0 : bf16
        %a = "tensor.splat"(%c) : (bf16) -> tensor<32xbf16>
        %b = func.call @device(%a) : (tensor<32xbf16>) -> tensor<32xbf16>
        %d = "tensor.splat"(%c) : (bf16) -> tensor<32xbf16>
        func.return %d : tensor<32xbf16>
      }
    }"""
    result = rewrite(text, localize_scalars)
    first, lhs, _, second, rhs, _ = ir.entry_function(ir.parse(result)).body.block.ops
    assert lhs.operands[0].owner is first and rhs.operands[0].owner is second
    assert first.properties == second.properties
    assert rewrite(result, localize_scalars) == result


@pytest.mark.parametrize("kind", ["func.call", "tensor.splat"])
def test_a_plan_with_exchanged_operands_is_refused(tmp_path, monkeypatch, kind):
    source = tmp_path / "interface.mlir"
    source.write_text("""
      func.func private @device(tensor<32xbf16>) -> tensor<32xbf16>
      func.func @forward(%a: tensor<32xbf16>, %b: tensor<32xbf16>)
          -> (tensor<32xbf16>, tensor<32xbf16>, tensor<32xbf16>, tensor<32xbf16>) {
        %low = arith.constant -1.0 : bf16
        %high = arith.constant 1.0 : bf16
        %0 = func.call @device(%a) : (tensor<32xbf16>) -> tensor<32xbf16>
        %1 = func.call @device(%b) : (tensor<32xbf16>) -> tensor<32xbf16>
        %2 = "tensor.splat"(%low) : (bf16) -> tensor<32xbf16>
        %3 = "tensor.splat"(%high) : (bf16) -> tensor<32xbf16>
        func.return %0, %1, %2, %3 : tensor<32xbf16>, tensor<32xbf16>, tensor<32xbf16>, tensor<32xbf16>
      }""")
    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    image_graph._to_plan(source)
    right = image_graph.localize_scalars

    def wrong(module):
        changed = right(module)
        a, b = [op for op in ir.entry_function(module).body.block.ops if op.name == kind]
        a.operands[0], b.operands[0] = b.operands[0], a.operands[0]
        return changed

    monkeypatch.setattr(image_graph, "localize_scalars", wrong)
    with pytest.raises(ValueError, match="reads other values than in the lowered program"):
        image_graph._to_plan(source)


def test_images_in_another_order_keep_the_operands_of_their_calls(monkeypatch):
    right, tile = image_graph.order_by_plan, "tensor<32xbf16>"

    def program():
        module = ir.parse(f"""
          func.func private @device({tile}) -> {tile}
          func.func @forward(%a: {tile}, %b: {tile}) -> ({tile}, {tile}) {{
            %0 = func.call @device(%a) : ({tile}) -> {tile}
            %1 = func.call @device(%b) : ({tile}) -> {tile}
            func.return %0, %1 : {tile}, {tile}
          }}""")
        return SimpleNamespace(module=module, dispatches=_named_rows(module))

    def wrong(module, plan):
        right(module, plan)
        a, b = [row.call for row in _named_rows(module)]
        a.operands[0], b.operands[0] = b.operands[0], a.operands[0]

    monkeypatch.setattr(image_graph, "dispatches", _named_rows)
    monkeypatch.setattr(image_graph, "PlacedProgram", lambda module, design: module)
    assert image_graph._ordered(program(), {(1, 0): "image"}, None)[1] == {(0, 1): "image"}
    monkeypatch.setattr(image_graph, "order_by_plan", wrong)
    with pytest.raises(ValueError, match="reads other values than in the lowered program"):
        image_graph._ordered(program(), {(1, 0): "image"}, None)


@pytest.mark.parametrize("mapping, tiles, reads", [
    ("power_of_two", 0, [(0, 1), (2, 3), (4, 5), (4, 6)]), ("power_of_two", 0, [(0, n + 1) for n in range(16)]),
    ("pack_scaled", 24, [(n, 24 + n // 4) for n in range(24)]), ("pack_scaled", 1, [(0, 1), (0, 2), (0, 3)]),
    ("pack_scaled", 210, [(n, 210 + n // 14) for n in range(210)]), ("pack_scaled", 4, [(n % 4, 4 + n // 4) for n in range(240)])])
def test_the_planner_estimates_the_words_of_powers_and_live_packs(tmp_path, mapping, tiles, reads):
    base, ports = 0x90000000, 1 + max(max(row) for row in reads)
    made = (packs("forward", base, ["bf16"] * tiles + ["i32"] * (ports - tiles), reads) if tiles
            else powers("forward", base, ports, reads))
    rows = [SimpleNamespace(mapping=mapping, call=SimpleNamespace(operands=row)) for row in reads]
    assert graph._exponent_words(rows) == pytest.approx(len(image(tmp_path, made[0])) // 4, rel=0.08)
