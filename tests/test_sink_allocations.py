"""Check the order of host and device calls, and that an allocation stays inside each consumer's host region."""
from merlin.compiler.frontend import ir

import pytest

from atlas_mlir import image_graph
from atlas_mlir.image_graph import captured_sites, localize_scalars, order_by_dependency, sink_allocations
from placed_text import rewrite

TEXT = '''"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
  ^bb0(%0: tensor<2xf32>):
    %1 = "tensor.empty"() {prov.original_sites = ["mul"]} : () -> tensor<2xf32>
    %2 = "func.call"(%0) <{callee = @device}> : (tensor<2xf32>) -> tensor<2xf32>
    %3 = "func.call"(%2, %1) <{callee = @host}> : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%3) : (tensor<2xf32>) -> ()
  }) : () -> ()
  "func.func"() <{sym_name = "device", function_type = (tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) {merlin.placement = {}} : () -> ()
  "func.func"() <{sym_name = "host", function_type = (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) : () -> ()
}) : () -> ()
'''


def _entry(text):
    return [(ir.op_name(op), getattr(op, "callee", None) and op.callee.string_value())
            for op in ir.entry_function(ir.parse(text)).body.block.ops]


def test_empty_moves_next_to_its_first_user():
    moved = rewrite(TEXT, sink_allocations)
    assert _entry(moved) == [("func.call", "device"), ("tensor.empty", None), ("func.call", "host"), ("func.return", None)]
    assert rewrite(moved, sink_allocations) is moved


SHARED = '''"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
  ^bb0(%0: tensor<2xf32>):
    %1 = "tensor.empty"() {prov.original_sites = ["mul"]} : () -> tensor<2xf32>
    %2 = "func.call"(%0, %1) <{callee = @host}> : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %3 = "func.call"(%2) <{callee = @NEXT}> : (tensor<2xf32>) -> tensor<2xf32>
    %4 = "func.call"(%3, %1) <{callee = @host}> : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    "func.return"(%4) : (tensor<2xf32>) -> ()
  }) : () -> ()
  "func.func"() <{sym_name = "device", function_type = (tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) {merlin.placement = {}} : () -> ()
  "func.func"() <{sym_name = "host", function_type = (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) : () -> ()
  "func.func"() <{sym_name = "other", function_type = (tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}> ({
  }) : () -> ()
}) : () -> ()
'''


def test_each_separated_host_consumer_gets_its_own_allocation():
    split = SHARED.replace("@NEXT", "@device")
    assert _entry(rewrite(split, sink_allocations)) == [
        ("tensor.empty", None), ("func.call", "host"), ("func.call", "device"), ("tensor.empty", None),
        ("func.call", "host"), ("func.return", None)]
    contiguous = SHARED.replace("@NEXT", "@other")  # one host span keeps its single allocation
    assert rewrite(contiguous, sink_allocations) is contiguous


def test_placed_use_keeps_original_and_separates_host_uses():
    text = SHARED.replace("@NEXT", "@device").replace(
        '%3 = "func.call"(%2)', '%3 = "func.call"(%1)').replace(
        '    %3 =', '    %cut = "func.call"(%2) <{callee = @device}> : (tensor<2xf32>) -> tensor<2xf32>\n    %3 =')
    block = ir.entry_function(ir.parse(rewrite(text, sink_allocations))).body.block
    original, first, cut, device, copy, last, _ = block.ops
    assert device.operands[0] is first.operands[1] is original.results[0]
    assert last.operands[1] is copy.results[0]


def test_each_separated_host_consumer_gets_its_own_fill():
    fill = """    %c = "arith.constant"() <{value = 0.0 : f32}> : () -> f32
    %1 = "tensor.splat"(%c) {prov.original_sites = ["pad", "pad_1"]} : (f32) -> tensor<2xf32>"""
    text = SHARED.replace("@NEXT", "@device").replace(
        '    %1 = "tensor.empty"() {prov.original_sites = ["mul"]} : () -> tensor<2xf32>', fill)
    assert _entry(rewrite(text, sink_allocations, localize_scalars)) == [
        ("arith.constant", None), ("tensor.splat", None), ("func.call", "host"), ("func.call", "device"),
        ("arith.constant", None), ("tensor.splat", None), ("func.call", "host"), ("func.return", None)]


def test_a_scalar_constant_is_made_in_each_host_region_that_reads_it():
    inner = """"linalg.generic"(%s) <{indexing_maps = [affine_map<(d0) -> (d0)>],
      iterator_types = [#linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 0, 1>}> ({
    ^bb0(%%out: f32):
      %%v = "tensor.extract"(%s, %%c) : (tensor<2xf32>, index) -> f32
      "linalg.yield"(%%v) : (f32) -> ()
    }) : (tensor<2xf32>) -> tensor<2xf32>"""
    text = f'''"builtin.module"() ({{
      "func.func"() <{{sym_name = "forward", function_type = (tensor<2xf32>) -> tensor<2xf32>}}> ({{
      ^bb0(%0: tensor<2xf32>):
        %c = "arith.constant"() <{{value = 0 : index}}> : () -> index
        %1 = {inner % ("%0", "%0")}
        %2 = "func.call"(%1) <{{callee = @device}}> : (tensor<2xf32>) -> tensor<2xf32>
        %3 = {inner % ("%2", "%2")}
        %4 = {inner % ("%3", "%3")}
        "func.return"(%4) : (tensor<2xf32>) -> ()
      }}) : () -> ()
      "func.func"() <{{sym_name = "device", function_type = (tensor<2xf32>) -> tensor<2xf32>, sym_visibility = "private"}}> ({{
      }}) {{merlin.placement = {{}}}} : () -> ()
    }}) : () -> ()'''
    result = rewrite(text, localize_scalars)
    *ops, _ = ir.entry_function(ir.parse(result)).body.block.ops
    assert [ir.op_name(op) for op in ops] == [
        "arith.constant", "linalg.generic", "func.call", "arith.constant", "linalg.generic", "linalg.generic"]
    first, before, _, second, *after = ops
    assert [next(op for op in g.walk() if ir.op_name(op) == "tensor.extract").operands[1].owner
            for g in (before, *after)] == [first, second, second]
    assert rewrite(result, localize_scalars) == result


def test_a_shared_constant_names_no_site_of_another_region():
    region = '''"builtin.module"() ({
  "func.func"() <{sym_name = "forward", function_type = (tensor<1xf32>) -> (tensor<2xf32>, tensor<2xf32>)}> ({
  ^bb0(%0: tensor<1xf32>):
    %c = "arith.constant"() <{value = 0.0 : f32}> {prov.original_sites = ["pad", "pad_1"]} : () -> f32
    %1 = "tensor.splat"(%c) {prov.original_sites = ["pad", "pad_1"]} : (f32) -> tensor<2xf32>
    %2 = "tensor.insert_slice"(%0, %1) <{static_offsets = array<i64: 0>, static_sizes = array<i64: 1>, static_strides = array<i64: 1>, operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>}> {prov.original_sites = ["pad"]} : (tensor<1xf32>, tensor<2xf32>) -> tensor<2xf32>
    %3 = "tensor.empty"() {prov.original_sites = ["mul"]} : () -> tensor<2xf32>
    %d = "arith.constant"() <{value = 1.0 : f32}> {prov.original_sites = ["full"]} : () -> f32
    %4 = "tensor.splat"(%d) {prov.original_sites = ["full"]} : (f32) -> tensor<2xf32>
    "func.return"(%2, %4) : (tensor<2xf32>, tensor<2xf32>) -> ()
  }) : () -> ()
}) : () -> ()
'''
    # The pad names itself, a constant of one site is that site's work, and pad_1 belongs elsewhere.
    assert captured_sites(ir.parse(region)) == ["full", "pad"]


def test_both_rewrites_on_one_parse_equal_two_separate_passes():
    text = SHARED.replace("@NEXT", "@device").replace(
        '    %1 = "tensor.empty"', '    %pad = "arith.constant"() <{value = 0.0 : f32}> : () -> f32\n    %1 = "tensor.empty"').replace(
        '    %4 = "func.call"(%3, %1)', '    %fill = "tensor.splat"(%pad) : (f32) -> tensor<2xf32>\n'
        '    %5 = "func.call"(%3, %fill) <{callee = @host}> : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>\n'
        '    %4 = "func.call"(%5, %1)')
    first = rewrite(text, sink_allocations)
    second = rewrite(first, localize_scalars)
    assert len({text, first, second, rewrite(text, localize_scalars)}) == 4  # each pass changes this program
    assert rewrite(text, sink_allocations, localize_scalars) == second


GENERIC = '''"linalg.generic"(%s) <{indexing_maps = [%s], iterator_types = [#linalg.iterator_type<parallel>],
  operandSegmentSizes = array<i32: %d, 1>}> ({
^bb0(%s):
  %%i = "linalg.index"() <{dim = 0 : i64}> : () -> index
  %%v = "tensor.extract"(%s, %%i) : (tensor<2xf32>, index) -> f32
  "linalg.yield"(%%v) : (f32) -> ()
})'''
MAP = "affine_map<(d0) -> (d0)>"
MATMUL = 'mapping = "mxu1_matmul"'
STEPS = {  # Each step takes its operands as %0, %1, and %2. The host runs what is no func.call.
    "dev": '"func.call"(%0) <{callee = @dev}>', "pair": '"func.call"(%0, %1) <{callee = @pair}>',
    "first": '"func.call"(%0, %1) <{callee = @first}>', "next": '"func.call"(%0, %1, %2) <{callee = @next}>',
    "lane": '"func.call"(%0, %1, %2) <{callee = @lane}>',
    "neg": '"arith.negf"(%0) <{fastmath = #arith.fastmath<none>}>',
    "join": '"tensor.concat"(%0, %1) <{dim = 0 : i64}>',
    "half": '"tensor.extract_slice"(%0) <{static_offsets = array<i64: 0>, static_sizes = array<i64: 2>, '
            'static_strides = array<i64: 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}>',
    "inner": GENERIC % ("%0", MAP, 0, "%out: f32", "%1"),
    "write": GENERIC % ("%m", MAP, 0, "%out: f32", "%0"),
    "print": '"test.print"(%0)'}
STEPS["nested"] = STEPS["inner"].replace('"linalg.yield"', '"test.print"(%v) : (f32) -> ()\n  "linalg.yield"')


def _program(program, returned):
    """Parse a program over the tensor arguments x, y, and i0 to i11, given as "result kind operands" steps."""
    small, large = "tensor<2xf32>", "tensor<4xf32>"
    inputs = {"x": small, "y": small, "m": "memref<2xf32>", **{f"i{n}": small for n in range(12)}}
    types, lines = dict(inputs), []
    for name, kind, *operands in map(str.split, program.split(";")):
        text = STEPS[kind]
        for index, value in enumerate(operands):
            text = text.replace(f"%{index}", f"%{value}")
        reads = {"inner": operands[:1], "nested": operands[:1], "write": ["m"]}.get(kind, operands)
        types[name] = large if kind == "join" else small if kind == "half" else types[operands[0]]
        result, typed = ("", "()") if kind == "write" else (f"%{name} = ", types[name])
        lines.append(f'{result}{text} {{tag = "{name}"}} : ({", ".join(types[v] for v in reads)}) -> {typed}')
    results = ", ".join(types[v] for v in returned.split())
    placed = "\n".join(f'''"func.func"() <{{sym_name = "{name}", function_type = ({reads}) -> {small},
      sym_visibility = "private"}}> ({{}}) {{merlin.placement = {{{mapping}}}}} : () -> ()'''
                       for name, reads, mapping in (
                           ("dev", small, ""), ("pair", f"{small}, {small}", ""), ("first", f"{small}, {small}", MATMUL),
                           ("next", f"{small}, {small}, {small}", MATMUL), ("lane", f"{small}, {small}, {small}", "")))
    body = "\n".join(lines)
    return ir.parse(f'''"builtin.module"() ({{
      "func.func"() <{{sym_name = "forward", function_type = ({", ".join(inputs.values())}) -> ({results})}}> ({{
      ^bb0({", ".join(f"%{name}: {typed}" for name, typed in inputs.items())}):
        {body}
        "func.return"({", ".join(f"%{v}" for v in returned.split())}) : ({results}) -> ()
      }}) : () -> ()
      {placed}
    }}) : () -> ()''')


def _steps(module):
    return " ".join(op.attributes["tag"].data for op in list(ir.entry_function(module).body.block.ops)[:-1])


def _order(program, returned):
    """Order a program and name its steps."""
    module = _program(program, returned)
    changed = order_by_dependency(module)
    module.verify()
    order = _steps(module)
    assert changed == (order != " ".join(step.split()[0] for step in program.split(";")))
    return order


def test_independent_chains_share_their_device_steps():
    # Two device steps instead of four, and the calls of one step keep their order.
    assert _order("a dev x; b neg a; c dev b; d dev y; e neg d; f dev e", "c f") == "a d b e c f"
    assert _order("a dev x; b neg a; c dev b", "c") == "a b c"


def test_a_value_read_inside_a_region_is_computed_first():
    assert _order("a dev x; b neg a; c dev b; d inner x c; e dev d", "e") == "a b c d e"


def test_an_operation_waits_for_its_reader_when_that_holds_no_more():
    # The host makes w from an argument alone. A placed call of one tile goes to the step of the call that reads it.
    assert _order("w neg x; a dev x; b neg a; c dev b; d join c w", "d") == "a b c w d"
    assert _order("t dev x; a dev x; b neg a; c pair b t", "c") == "a b t c"
    # The slice s costs nothing to put off when its tensor comes from the arguments, or is read later anyway.
    assert _order("g join x y; s half g; a dev x; b neg a; c dev b; d join c s", "d") == "a b c g s d"
    assert _order("a dev x; g join a a; s half g; k neg g; b neg a; c dev b; d join c s", "d k") == "a b c g s k d"
    # Otherwise the slice would keep the whole tensor in host memory, and a call of two tiles would load both later to return one.
    assert _order("a dev x; g join a a; s half g; b neg a; c dev b; d join c s", "d") == "a g s b c d"
    assert _order("t pair x y; a dev x; b neg a; c pair b t", "c") == "t a b c"


def _columns(count):
    """A product of COUNT columns whose first two row tiles are ready a device step before the third one."""
    chains = [f"p{n} first r x; q{n} next s x p{n}" for n in range(count)]
    return "; ".join(["r dev x", "s dev y", *chains, "a dev x", "h neg a", "t dev h",
                      *(f"o{n} next t t q{n}" for n in range(count))])


def test_the_steps_of_a_product_wait_together_for_the_step_that_completes_it():
    # Two row tiles wait for the partials of two columns, so that each chain stays whole.
    assert _order(_columns(2), "o0 o1") == "a h r s p0 q0 p1 q1 t o0 o1"
    # One column would hold two row tiles to save one partial. Its last step does not wait alone either.
    assert _order(_columns(1), "o0") == "r s p0 q0 a h t o0"
    # It waits when the later step reads one of them too, which keeps that tile anyway.
    assert _order(_columns(1).replace("t t q0", "r t q0"), "o0") == "a h r s p0 q0 t o0"
    # The host makes these two row tiles, and a call before the host step reads both. They would stay for one partial.
    # One of them is no weight that costs nothing to keep, although the product reads it as a weight too.
    for weight in "xs":
        assert _order(f"r neg x; s neg y; p first r {weight}; q next s y p; a pair r s; h neg a; t dev h; o next t t q",
                      "o") == "r s p q a h t o"
    # Row tiles from the arguments are held as well. Eleven of them would be loaded in both steps for one partial.
    chains = [f"{c}0 first i0 {w}; " + "; ".join(f"{c}{n} next i{n} {w} {c}{n - 1}" for n in range(1, 11))
              for c, w in ("px", "qy")]
    kept = "; ".join([*chains, "a dev q10; h neg a; t dev h; o next t t p10"])
    assert _order(kept, "o") == " ".join(step.split()[0] for step in kept.split("; "))
    # A chain that shares only the last row tile is another product. It stays, and does not keep the first one early.
    other = _columns(2).replace(
        "a dev x", "u dev x; v dev x; w dev x; k first u y; l next v y k; n next w y l; e next s y n; a dev x")
    assert _order(other + "; z next t t e", "o0 o1 z") == "s u v w k l n e a h r p0 q0 p1 q1 t o0 o1 z"
    # A product that goes on in two later steps waits for the last one as a whole.
    later = "; ".join(["g neg t; w dev g", *(f"z{n} next w w o{n}" for n in range(3))])
    assert _order(f"{_columns(3)}; {later}", "z0 z1 z2") == "a h t g r s p0 q0 p1 q1 p2 q2 o0 o1 o2 w z0 z1 z2"
    # A partial that another call reads stays, and so does the operand of another lane.
    assert _order(_columns(2).replace("a dev x", "b pair q0 q1; a dev b"), "o0 o1") == "r s p0 q0 p1 q1 b a h t o0 o1"
    assert _order(_columns(2).replace("next", "lane"), "o0 o1") == "r s p0 q0 p1 q1 a h t o0 o1"
    # A column that the host step reads stays early, and the others still wait.
    ended = _columns(2).replace("a dev x", "p2 first r x; q2 next s x p2; a dev q2")
    assert _order(ended, "o0 o1") == "r s p2 q2 a h p0 q0 p1 q1 t o0 o1"


def test_an_operation_that_is_not_pure_keeps_the_order():
    chains = "a dev x; b neg a; c dev b; d %s c; e dev y; f neg e"
    assert _order(chains % "neg", "c f") == "a b c e d f"
    assert _order(chains % "print", "c f") == "a b c d e f"
    assert _order(chains % "write", "c f") == "a b c d e f"
    assert _order(chains % "inner x", "c f") == "a b c e d f"
    assert _order(chains % "nested x", "c f") == "a b c d e f"


def test_the_linked_graph_uses_the_order(tmp_path, monkeypatch):
    def read(module, design):
        raise LookupError(_steps(module))

    monkeypatch.setattr(image_graph, "PlacedProgram", read)
    monkeypatch.setattr(image_graph, "pack_dense_rows", lambda module: False)  # It reads dispatches, and these are stubs.
    monkeypatch.setattr(image_graph, "image_capacity", lambda design, onchip: None)  # No order for the images either.
    source, context = tmp_path / "interface.mlir", tmp_path / "context.json"
    source.write_text(ir.print_generic(_program("a dev x; b neg a; c dev b; d dev y; e neg d; f dev e", "c f")))
    context.write_text("{}")
    with pytest.raises(LookupError, match="^a d b e c f$"):
        image_graph.link(source, tmp_path / "out", design=None, design_path=None, context=context)
