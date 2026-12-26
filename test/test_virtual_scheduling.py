"""schedule-atlas-virtual: pre-allocation list scheduling of virtual Atlas SSA.

The scheduled order verifies, keeps every block's structure and every SSA and
implicit-state dependence, and lowers after spilling whenever the source order
lowers. Values beyond the registers cost estimated spill cycles; they are not
forbidden.
"""

from __future__ import annotations

import re
import unittest

from test_virtual_lowering import virtual_pressure
from test_virtual_ssa import BIN, ROOT, run
from verification_support import insert_after


EXAMPLES = ROOT / "test/examples"
OVERLAP = EXAMPLES / "virtual_sched_overlap.mlir"
S = "!atlas.virtual_state"
T = "!atlas.virtual_bf16"
F = "!atlas.virtual_fp8"
# Room for 32 input tiles before the output window.
ABI = ("atlas.input_dram_base = 2415919104 : i64, "
       "atlas.output_dram_base = 2415984640 : i64")
SEEDS = range(8)


def function(name: str, lines: list[str], args: str = "", attrs: str = ABI) -> str:
    return "\n".join([
        "module {",
        f"  func.func @{name}({args}) -> {S} attributes {{{attrs}}} {{",
        *("    " + line if not line.startswith("^") else "  " + line
          for line in lines),
        "  }",
        "}",
    ])


def start(out: str = "io0") -> str:
    return f'%{out} = "atlas.virtual_start"() : () -> {S}'


def inp(state: str, out: str, value: str, index: int, fmt: str = "bf16") -> str:
    kind = T if fmt == "bf16" else F
    return (f'%{out}, %{value} = "atlas.virtual_input_{fmt}"(%{state}) '
            f'{{index = {index} : i32}} : ({S}) -> ({S}, {kind})')


def outp(state: str, out: str, value: str, index: int) -> str:
    return (f'%{out} = "atlas.virtual_output_bf16"(%{state}, %{value}) '
            f'{{index = {index} : i32}} : ({S}, {T}) -> {S}')


def unary(dst: str, src: str, kind: str = "relu") -> str:
    return (f'%{dst} = "atlas.virtual_vpu_unary"(%{src}) {{kind = "{kind}"}} '
            f': ({T}) -> {T}')


def add(dst: str, lhs: str, rhs: str) -> str:
    return (f'%{dst} = "atlas.virtual_vpu_binary"(%{lhs}, %{rhs}) '
            f'{{kind = "add"}} : ({T}, {T}) -> {T}')


def const(name: str, value: int, width: int = 32) -> str:
    return f"%{name} = arith.constant {value} : i{width}"


def edge(dest: str, values: list[str], types: list[str]) -> str:
    return f"^{dest}({', '.join('%' + v for v in values)} : {', '.join(types)})"


def dma_load(state: str, out: str, value: str, addr: str, size: str, fmt: str) -> str:
    kind = T if fmt == "bf16" else F
    return (f'%{out}, %{value} = "atlas.virtual_dma_load_{fmt}"(%{state}, '
            f'%{addr}, %{size}) : ({S}, i32, i32) -> ({S}, {kind})')


def dma_store(state: str, out: str, value: str, addr: str, size: str = "size") -> str:
    return (f'%{out} = "atlas.virtual_dma_store_bf16"(%{state}, %{value}, %{addr}, %{size}) '
            f': ({S}, {T}, i32, i32) -> {S}')


def mxu_chain(state: str, unit: int, weight: str, activation: str, result: str,
              tag: str) -> list[str]:
    w = f"!atlas.virtual_mxu_weight<{unit}>"
    a = f"!atlas.virtual_mxu_acc<{unit}>"
    return [
        f'%{tag}s1, %{tag}w = "atlas.virtual_mxu_load_weight"(%{state}, '
        f'%{weight}) {{unit = {unit} : i32}} : ({S}, {F}) -> ({S}, {w})',
        f'%{tag}s2, %{tag}a = "atlas.virtual_mxu_reset"(%{tag}s1, '
        f'%{activation}, %{tag}w) : ({S}, {F}, {w}) -> ({S}, {a})',
        f'%{tag}s3, %{result} = "atlas.virtual_mxu_readout_bf16"(%{tag}s2, '
        f'%{tag}a) : ({S}, {a}) -> ({S}, {T})',
    ]


# Control-flow shapes around block boundaries. Each is one function with the
# lowering ABI, so lowering parity can be checked.
def cfg_cases() -> dict[str, str]:
    cases: dict[str, str] = {}
    cases["C1 single block"] = function("c1", [
        start(), inp("io0", "io1", "t", 0), unary("r", "t"),
        outp("io1", "io2", "r", 0), f"return %io2 : {S}"])
    cases["C2 entry branches to return block"] = function("c2", [
        start(), inp("io0", "io1", "t", 0), unary("r", "t"),
        "cf.br " + edge("bb1", ["io1", "r"], [S, T]),
        f"^bb1(%s: {S}, %v: {T}):", unary("w", "v"),
        outp("s", "o", "w", 0), f"return %o : {S}"])
    cases["C4 both edges to one block"] = function("c4", [
        start(), inp("io0", "io1", "a", 0), inp("io1", "io2", "b", 1),
        const("c", 1, 1),
        "cf.cond_br %c, " + edge("bb1", ["io2", "a"], [S, T]) + ", "
        + edge("bb1", ["io2", "b"], [S, T]),
        f"^bb1(%s: {S}, %v: {T}):", unary("w", "v"),
        outp("s", "o", "w", 0), f"return %o : {S}"])
    cases["C5 condition from a dominating block"] = function("c5", [
        start(), inp("io0", "io1", "t", 0), const("c0", 0), const("c1", 1),
        "%c = arith.cmpi slt, %c0, %c1 : i32",
        "cf.br " + edge("bb1", ["io1", "t"], [S, T]),
        f"^bb1(%s1: {S}, %u: {T}):", unary("r", "u"),
        "cf.cond_br %c, " + edge("bb2", ["s1", "r"], [S, T]) + ", "
        + edge("bb3", ["s1", "u"], [S, T]),
        f"^bb2(%s2: {S}, %v: {T}):", "cf.br " + edge("bb4", ["s2", "v"], [S, T]),
        f"^bb3(%s3: {S}, %w: {T}):", unary("m", "w", "mov"),
        "cf.br " + edge("bb4", ["s3", "m"], [S, T]),
        f"^bb4(%s4: {S}, %x: {T}):", outp("s4", "o", "x", 0),
        f"return %o : {S}"])
    cases["C6 value used only by the terminator"] = function("c6", [
        start(), inp("io0", "io1", "t", 0), const("c0", 0), const("c1", 1),
        const("c2", 2),
        "cf.br " + edge("bb1", ["io1", "t", "c0"], [S, T, "i32"]),
        f"^bb1(%s1: {S}, %a: {T}, %i: i32):",
        "%more = arith.cmpi slt, %i, %c2 : i32",
        "cf.cond_br %more, " + edge("bb2", ["s1", "a", "i"], [S, T, "i32"])
        + ", " + edge("bb3", ["s1", "a"], [S, T]),
        f"^bb2(%s2: {S}, %b: {T}, %j: i32):",
        "%next = arith.addi %j, %c1 : i32", unary("r1", "b"), unary("r2", "r1"),
        "cf.br " + edge("bb1", ["s2", "r2", "next"], [S, T, "i32"]),
        f"^bb3(%s3: {S}, %c: {T}):", outp("s3", "o", "c", 0),
        f"return %o : {S}"])
    cases["C7 live-through value"] = function("c7", [
        start(), inp("io0", "io1", "t", 0), inp("io1", "io2", "u", 1),
        "cf.br " + edge("bb1", ["io2", "t"], [S, T]),
        f"^bb1(%s1: {S}, %a: {T}):", unary("r", "a"),
        "cf.br " + edge("bb2", ["s1", "r"], [S, T]),
        f"^bb2(%s2: {S}, %b: {T}):", add("x", "b", "u"),
        outp("s2", "o", "x", 0), f"return %o : {S}"])
    cases["C11 nested loops"] = function("c11", [
        start(), inp("io0", "io1", "t", 0), const("c0", 0), const("c1", 1),
        const("c2", 2),
        "cf.br " + edge("bb1", ["io1", "t", "c0"], [S, T, "i32"]),
        f"^bb1(%s1: {S}, %a: {T}, %i: i32):",
        "%mi = arith.cmpi slt, %i, %c2 : i32",
        "cf.cond_br %mi, " + edge("bb2", ["s1", "a", "c0", "i"], [S, T, "i32", "i32"])
        + ", " + edge("bb5", ["s1", "a"], [S, T]),
        f"^bb2(%s2: {S}, %b: {T}, %j: i32, %i2: i32):",
        "%mj = arith.cmpi slt, %j, %c2 : i32",
        "cf.cond_br %mj, " + edge("bb3", ["s2", "b", "j", "i2"], [S, T, "i32", "i32"])
        + ", " + edge("bb4", ["s2", "b", "i2"], [S, T, "i32"]),
        f"^bb3(%s3: {S}, %x: {T}, %k: i32, %i3: i32):", unary("y", "x"),
        "%k1 = arith.addi %k, %c1 : i32",
        "cf.br " + edge("bb2", ["s3", "y", "k1", "i3"], [S, T, "i32", "i32"]),
        f"^bb4(%s4: {S}, %z: {T}, %i4: i32):", "%i5 = arith.addi %i4, %c1 : i32",
        "cf.br " + edge("bb1", ["s4", "z", "i5"], [S, T, "i32"]),
        f"^bb5(%s5: {S}, %w: {T}):", outp("s5", "o", "w", 0),
        f"return %o : {S}"])
    cases["C12 loop without an exit path"] = function("c12", [
        start(), inp("io0", "io1", "t", 0), const("c", 0, 1),
        "cf.cond_br %c, " + edge("bb1", ["io1", "t"], [S, T]) + ", "
        + edge("bb2", ["io1", "t"], [S, T]),
        f"^bb1(%s1: {S}, %a: {T}):", unary("r", "a"),
        "cf.br " + edge("bb1", ["s1", "r"], [S, T]),
        f"^bb2(%s2: {S}, %b: {T}):", outp("s2", "o", "b", 0),
        f"return %o : {S}"])
    cases["C13 terminator-only block"] = function("c13", [
        start(), inp("io0", "io1", "t", 0),
        "cf.br " + edge("bb1", ["io1", "t"], [S, T]),
        f"^bb1(%s1: {S}, %a: {T}):", "cf.br " + edge("bb2", ["s1", "a"], [S, T]),
        f"^bb2(%s2: {S}, %b: {T}):", unary("r", "b"),
        outp("s2", "o", "r", 0), f"return %o : {S}"])
    cases["C14 explicit DMA in a loop body"] = function("c14", [
        start(), inp("io0", "io1", "t", 0), const("addr", -1879044096),
        const("size", 2048), const("c0", 0), const("c1", 1), const("c2", 2),
        "cf.br " + edge("bb1", ["io1", "t", "c0"], [S, T, "i32"]),
        f"^bb1(%s1: {S}, %a: {T}, %i: i32):",
        "%more = arith.cmpi slt, %i, %c2 : i32",
        "cf.cond_br %more, " + edge("bb2", ["s1", "a", "i"], [S, T, "i32"])
        + ", " + edge("bb3", ["s1", "a"], [S, T]),
        f"^bb2(%s2: {S}, %x: {T}, %j: i32):",
        dma_load("s2", "l2", "y", "addr", "size", "bf16"),
        unary("r", "x"), unary("q", "r"), add("z", "q", "y"),
        "%j1 = arith.addi %j, %c1 : i32",
        "cf.br " + edge("bb1", ["l2", "z", "j1"], [S, T, "i32"]),
        f"^bb3(%s3: {S}, %w: {T}):", outp("s3", "o", "w", 0),
        f"return %o : {S}"])
    cases["C15 MXU chain in a loop body"] = function("c15", [
        start(), inp("io0", "io1", "x", 0, "fp8"), inp("io1", "io2", "w", 1, "fp8"),
        inp("io2", "io3", "t", 2), const("c0", 0), const("c1", 1), const("c2", 2),
        "cf.br " + edge("bb1", ["io3", "t", "c0"], [S, T, "i32"]),
        f"^bb1(%s1: {S}, %a: {T}, %i: i32):",
        "%more = arith.cmpi slt, %i, %c2 : i32",
        "cf.cond_br %more, " + edge("bb2", ["s1", "a", "i"], [S, T, "i32"])
        + ", " + edge("bb3", ["s1", "a"], [S, T]),
        f"^bb2(%s2: {S}, %b: {T}, %j: i32):",
        *mxu_chain("s2", 0, "w", "x", "h", "m"),
        add("z", "h", "b"), "%j1 = arith.addi %j, %c1 : i32",
        "cf.br " + edge("bb1", ["ms3", "z", "j1"], [S, T, "i32"]),
        f"^bb3(%s3: {S}, %c: {T}):", outp("s3", "o", "c", 0),
        f"return %o : {S}"])
    cases["C16 pack beside an explicit DMA"] = function("c16", [
        start(), inp("io0", "io1", "t", 0), const("addr", -1879044096),
        const("size", 1024),
        dma_load("io1", "l2", "x", "addr", "size", "fp8"),
        f'%p = "atlas.virtual_pack_fp8"(%t) {{scale_code = 127 : i32}} : ({T}) -> {F}',
        *mxu_chain("l2", 0, "p", "x", "h", "m"),
        outp("ms3", "o", "h", 0), f"return %o : {S}"])
    cases["C17 return block with output and explicit store"] = function("c17", [
        start(), inp("io0", "io1", "t", 0), const("addr", -1879035904),
        const("size", 2048), unary("r", "t"), outp("io1", "io2", "r", 0),
        dma_store("io2", "io3", "t", "addr"),
        f"return %io3 : {S}"])
    cases["C18 unused function arguments"] = function(
        "c18", [start(), inp("io0", "io1", "t", 0), unary("r", "t"),
                outp("io1", "io2", "r", 0), f"return %io2 : {S}"],
        args="%a: i32, %b: i1",
        attrs=ABI + ", atlas.control_dram_base = 2415927296 : i64")
    cases["C21 edges passing different tile counts"] = function("c21", [
        start(), inp("io0", "io1", "a", 0), inp("io1", "io2", "b", 1),
        const("c", 1, 1),
        "cf.cond_br %c, " + edge("bb1", ["io2", "a", "b"], [S, T, T]) + ", "
        + edge("bb2", ["io2", "a"], [S, T]),
        f"^bb1(%s1: {S}, %x: {T}, %y: {T}):", add("z", "x", "y"),
        "cf.br " + edge("bb3", ["s1", "z"], [S, T]),
        f"^bb2(%s2: {S}, %w: {T}):", "cf.br " + edge("bb3", ["s2", "w"], [S, T]),
        f"^bb3(%s3: {S}, %v: {T}):", outp("s3", "o", "v", 0),
        f"return %o : {S}"])
    return cases


def wide_return_block(tiles: int, interleaved: bool = False) -> str:
    """Entry passes `tiles` BF16 tiles to the return block, which uses each
    twice. Source order computes everything before writing anything, or,
    interleaved, finishes each tile before starting the next."""
    lines = [start()]
    for i in range(tiles):
        lines.append(inp(f"io{i}", f"io{i + 1}", f"t{i}", i))
    lines.append("cf.br " + edge("bb1", [f"io{tiles}", *(f"t{i}" for i in range(tiles))],
                                 [S, *([T] * tiles)]))
    lines.append(f"^bb1(%s0: {S}, " + ", ".join(f"%a{i}: {T}" for i in range(tiles)) + "):")
    relus = [unary(f"r{i}", f"a{i}") for i in range(tiles)]
    adds = [add(f"y{i}", f"r{i}", f"a{i}") for i in range(tiles)]
    outputs = [outp(f"s{i}", f"s{i + 1}", f"y{i}", i) for i in range(tiles)]
    if interleaved:
        lines += [line for tile in zip(relus, adds, outputs) for line in tile]
    else:
        lines += relus + adds + outputs
    lines.append(f"return %s{tiles} : {S}")
    return function("wide", lines, attrs=(
        "atlas.input_dram_base = 2415919104 : i64, "
        "atlas.output_dram_base = 2416050176 : i64"))


def boundary_tiles(count: int, fp8: bool = False) -> str:
    """`count` tiles, each read, rectified, and written before the next is
    read. An unused FP8 input selects the allocator's mixed FP8 capacity."""
    lines = [start()]
    state = "io0"
    if fp8:
        lines.append(inp(state, "f", "x", count, "fp8"))
        state = "f"
    for i in range(count):
        lines += [inp(state, f"i{i}", f"t{i}", i), unary(f"r{i}", f"t{i}"),
                  outp(f"i{i}", f"o{i}", f"r{i}", i)]
        state = f"o{i}"
    lines.append(f"return %{state} : {S}")
    return function("tiles", lines)


GENERIC_OP = re.compile(r'"([a-z_]+\.[a-z_0-9.]+)"\(')


def blocks(text: str) -> list[dict]:
    """Each function's blocks in MLIR's generic form: argument types, op
    names in order, and terminator successors."""
    generic = run("atlas-opt", text, "--mlir-print-op-generic")
    assert generic.returncode == 0, generic.stderr
    result: list[dict] = []
    current: dict | None = None
    for line in generic.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith('"func.func"'):
            current = {"header": (), "ops": [], "succ": []}
            result.append(current)
            continue
        if stripped.startswith("^bb"):
            types = tuple(re.findall(r":\s*(![\w.<>]+|i\d+)", stripped.split("//")[0]))
            if current is not None and not current["ops"]:
                current["header"] = types  # the entry block's arguments
            else:
                current = {"header": types, "ops": [], "succ": []}
                result.append(current)
            continue
        match = GENERIC_OP.search(stripped)
        if current is None or not match:
            continue
        current["ops"].append(match.group(1))
        successors = re.search(r"\)\[([^\]]*)\]", stripped)
        if successors:
            current["succ"] = re.findall(r"\^bb\d+", successors.group(1))
    return result


def structure(text: str) -> list[tuple]:
    return [(b["header"], tuple(sorted(b["ops"])), tuple(b["succ"]),
             b["ops"][-1] if b["ops"] else None) for b in blocks(text)]


def positions(ops: list[str], name: str) -> list[int]:
    return [i for i, op in enumerate(ops) if op == f"atlas.virtual_{name}"]


def line_of(source: str, text: str) -> int:
    [line] = [i + 1 for i, row in enumerate(source.splitlines()) if text in row]
    return line


def scheduled_lines(source: str, *options: str) -> list[int]:
    """The source line of each operation, in scheduled order."""
    result = schedule(source, *options, "--mlir-print-debuginfo")
    assert result.returncode == 0, result.stderr
    return [int(line) for line in re.findall(r'loc\("<stdin>":(\d+):\d+\)', result.stdout)]


def schedule(source: str, *options: str):
    """Run the pass; options starting with "--" go to atlas-opt itself."""
    joined = " ".join(o for o in options if not o.startswith("--"))
    flag = f"--schedule-atlas-virtual={joined}" if joined else "--schedule-atlas-virtual"
    printing = [o for o in options if o.startswith("--")]
    if printing:
        printing.append("--mlir-print-local-scope")
    return run("atlas-opt", source, flag, *printing)


def lowers(source: str) -> bool:
    return run("atlas-opt", source, "--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits").returncode == 0


def spilling(source: str) -> list[str]:
    """--spill-atlas-virtual, which takes a module of one function."""
    return ["--spill-atlas-virtual"] if source.count("func.func") == 1 else []


class VirtualSchedulingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue((BIN / "atlas-opt").is_file(), "build atlas-opt first")

    def scheduled(self, source: str, *options: str) -> str:
        result = schedule(source, *options)
        self.assertEqual(result.returncode, 0, result.stderr)
        checked = run("atlas-opt", result.stdout, "--verify-atlas-virtual-stream")
        self.assertEqual(checked.returncode, 0, checked.stderr)
        return result.stdout

    def assert_preserves_program(self, source: str, name: str) -> str:
        normalized = run("atlas-opt", source)
        self.assertEqual(normalized.returncode, 0, f"{name}: {normalized.stderr}")
        out = self.scheduled(source)
        self.assertEqual(structure(normalized.stdout), structure(out), name)
        found = blocks(out)
        if found and found[0]["ops"]:
            self.assertEqual(found[0]["ops"][0], "atlas.virtual_start", name)
        if lowers(source):
            # A scheduled order may need spills the source order does not.
            lowered = run("atlas-opt", out, *spilling(out), "--lower-atlas-virtual-to-machine",
                          "--insert-atlas-dma-waits", "--verify-atlas-generated-schedule")
            self.assertEqual(lowered.returncode, 0, f"{name}: {lowered.stderr}")
            self.assertIn('atlas.timing_state = "untimed"', lowered.stdout)
            self.assertNotIn('"atlas.delay"', lowered.stdout)
            timed = run("atlas-opt", lowered.stdout, "--insert-atlas-delays",
                        "--verify-atlas-timing", "--verify-atlas-generated-schedule")
            self.assertEqual(timed.returncode, 0, f"{name}: {timed.stderr}")
            emitted = run("atlas-emit", timed.stdout)
            self.assertEqual(emitted.returncode, 0, f"{name}: {emitted.stderr}")
        return out

    def test_existing_fixtures_schedule_verify_and_lower(self) -> None:
        for path in sorted(EXAMPLES.glob("virtual_*.mlir")):
            if path.name in {"virtual_fp8_mlp_16_tiles.mlir", "virtual_attention_16_tiles.mlir"}:
                continue  # weight reuse removes their repeated loads
            with self.subTest(fixture=path.name):
                self.assert_preserves_program(path.read_text(), path.name)

    def test_control_flow_shapes_keep_structure_and_lower(self) -> None:
        for name, source in cfg_cases().items():
            with self.subTest(case=name):
                self.assertEqual(run("atlas-opt", source,
                                     "--verify-atlas-virtual-stream").returncode, 0,
                                 name)
                self.assert_preserves_program(source, name)

    def test_module_level_stream_is_unchanged(self) -> None:
        source = (EXAMPLES / "virtual_bf16_ssa.mlir").read_text()
        self.assertEqual(self.scheduled(source), run("atlas-opt", source).stdout)

    def test_unverified_input_is_rejected(self) -> None:
        source = function("bad", [
            start(), const("addr", -1879048192), const("size", 1024), const("short", 33),
            dma_load("io0", "io1", "x", "addr", "size", "fp8"),
            dma_load("io1", "io2", "y", "addr", "short", "fp8"),
            f"return %io2 : {S}"])
        result = schedule(source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("byte length must be a positive 32-byte multiple", result.stderr)

    def test_random_legal_orders_always_verify(self) -> None:
        sources = {p.name: p.read_text() for p in EXAMPLES.glob("virtual_*.mlir")}
        sources.update(cfg_cases())
        for name, source in sources.items():
            for seed in SEEDS:
                with self.subTest(case=name, seed=seed):
                    self.scheduled(source, f"random-seed={seed}")

    def test_random_orders_explore_the_graph(self) -> None:
        source = OVERLAP.read_text()
        orders = {tuple(blocks(self.scheduled(source, f"random-seed={seed}"))[0]["ops"])
                  for seed in range(12)}
        self.assertGreater(len(orders), 4)

    def test_boundary_tiles_overlap_vpu_work_with_transfers(self) -> None:
        source = boundary_tiles(4)
        ops = blocks(self.scheduled(source))[0]["ops"]
        second_input = positions(ops, "input_bf16")[1]
        self.assertEqual(second_input, positions(ops, "vpu_unary")[0] + 1,
                         "the next tile is read while the first is rectified")
        self.assertGreater(positions(ops, "output_bf16")[0], second_input)

    def test_reading_ahead_past_the_registers_does_not_pay(self) -> None:
        # Each boundary tile waits for its transfer, so reading further ahead
        # than the registers hold (31 BF16 pairs, or 15 with FP8 values
        # present) would add spills and save nothing.
        for count, fp8 in ((30, False), (31, False), (32, False),
                           (14, True), (15, True), (16, True)):
            with self.subTest(count=count, fp8=fp8):
                source = boundary_tiles(count, fp8)
                scheduled = self.scheduled(source)
                self.assertNotEqual(blocks(scheduled)[0]["ops"], blocks(source)[0]["ops"])
                self.assertTrue(lowers(scheduled))

    def test_scheduling_removes_spills_the_source_order_needs(self) -> None:
        # Writing each tile before reading the next costs no time here.
        source = virtual_pressure(32)
        rejected = run("atlas-opt", source, "--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits")
        self.assertIn("exceeds 31 physical pairs", rejected.stderr)
        self.assertTrue(lowers(self.scheduled(source)), "scheduled order should allocate")

    def test_an_order_over_the_registers_is_kept_for_spilling(self) -> None:
        # Every order holds 32 tiles across the edge, beyond 31 pairs: the
        # schedule stands and spilling recovers it.
        source = wide_return_block(32)
        result = schedule(source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertFalse(lowers(result.stdout))
        spilled = run("atlas-opt", result.stdout, "--spill-atlas-virtual",
                      "--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits")
        self.assertEqual(spilled.returncode, 0, spilled.stderr)

    def test_dma_transfers_overlap_and_receive_independent_work(self) -> None:
        # Every load issues before the first operation that uses any loaded
        # tile, and the first store issues before the second MXU chain.
        ops = blocks(self.scheduled(OVERLAP.read_text()))[0]["ops"]
        loads = positions(ops, "dma_load_bf16") + positions(ops, "dma_load_fp8")
        first_use = min(positions(ops, "mxu_load_weight"))
        self.assertEqual(len(loads), 4)
        self.assertLess(max(loads), first_use, ops)
        [first_store, _] = positions(ops, "dma_store_bf16")
        self.assertLess(first_store, max(positions(ops, "mxu_reset")), ops)

    def test_row_reduce_overlaps_a_transfer_and_lowers(self) -> None:
        # The first store issues before the second unit's reduction, which
        # then runs while that store is in flight.
        source = re.sub(r'"atlas.virtual_vpu_unary"\((%h[01]_bias)\) \{kind = "relu"\}',
                        r'"atlas.virtual_vpu_reduce"(\1) {kind = "row_sum"}',
                        OVERLAP.read_text())
        ops = blocks(self.assert_preserves_program(source, "row_sum"))[0]["ops"]
        [first_store, _] = positions(ops, "dma_store_bf16")
        self.assertLess(first_store, max(positions(ops, "vpu_reduce")), ops)

    def test_transfers_stay_pending_across_a_pack_through_stream_scheduling(self) -> None:
        # A store and a load are pending, then a PACK of another tile. Its
        # relayout touches only its scratch, so both transfers stay in flight
        # through the PACK's loop, before and after stream scheduling.
        source = function("pack", [
            start(), inp("io0", "io1", "t", 0), const("a", -2147483648), const("b", -2147481600),
            const("size", 2048),
            dma_store("io1", "io2", "t", "a"),
            dma_load("io2", "io3", "tb", "b", "size", "bf16"),
            f'%p = "atlas.virtual_pack_fp8"(%t) {{scale_code = 127 : i32}} : ({T}) -> {F}',
            outp("io3", "o", "tb", 0), f"return %o : {S}"])
        lowered = run("atlas-opt", source, "--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits")
        self.assertEqual(lowered.returncode, 0, lowered.stderr)
        timed = run("atlas-opt", lowered.stdout, "--schedule-atlas-stream", "--verify-atlas-timing")
        self.assertEqual(timed.returncode, 0, timed.stderr)
        for machine in (lowered.stdout, timed.stdout):
            lines = machine.splitlines()
            back_edge = next(i for i, line in enumerate(lines) if '"atlas.branch"' in line and 'cfg_helper = "pack"' in line)
            waits = [i for i, line in enumerate(lines) if '"atlas.dma_wait"' in line and "atlas.virtual_dma_transfer" in line]
            self.assertEqual(len(waits), 2)
            self.assertTrue(all(wait > back_edge for wait in waits), machine)

    def test_stream_scheduling_keeps_every_wait_before_scalar_memory(self) -> None:
        # A store and a load are pending and complete load first, then the
        # store before the output's helper DMA. A scalar load placed after both
        # waits may not overlap either transfer, so stream scheduling keeps it
        # after each wait, not only the last.
        source = function("drain", [
            start(), inp("io0", "io1", "x", 0), const("a", -2147483648), const("b", -2147481600),
            const("size", 2048),
            dma_store("io1", "io2", "x", "a"),
            dma_load("io2", "io3", "tb", "b", "size", "bf16"),
            outp("io3", "o", "tb", 0), f"return %o : {S}"])
        lowered = run("atlas-opt", source, "--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits")
        self.assertEqual(lowered.returncode, 0, lowered.stderr)
        transfer = "atlas.virtual_dma_transfer"
        waits = [i for i, line in enumerate(lowered.stdout.splitlines()) if '"atlas.dma_wait"' in line and transfer in line]
        probe = insert_after(lowered.stdout, waits[-1], [
            ("scalar_load", 'kind = "lw", dst = 27 : i32, base = 0 : i32, offset = 0 : i32')])
        timed = run("atlas-opt", probe, "--schedule-atlas-stream", "--verify-atlas-timing")
        self.assertEqual(timed.returncode, 0, timed.stderr)
        lines = timed.stdout.splitlines()
        timed_waits = [i for i, line in enumerate(lines) if '"atlas.dma_wait"' in line and transfer in line]
        [load] = [i for i, line in enumerate(lines) if '"atlas.scalar_load"' in line and "dst = 27 : i32" in line]
        self.assertEqual(len(timed_waits), 2)
        self.assertGreater(load, max(timed_waits), timed.stdout)

    def test_loads_move_ahead_of_independent_packs(self) -> None:
        # Two PACKs in a chain, each followed by the load of the next MXU
        # weight. PACK no longer drains DMA, so each load issues ahead of the
        # PACK before its use and transfers during that relayout.
        source = function("ahead", [
            start(), inp("io0", "io1", "x", 0), const("a", -2147483648), const("b", -2147482624),
            const("size", 1024),
            f'%p1 = "atlas.virtual_pack_fp8"(%x) {{scale_code = 127 : i32}} : ({T}) -> {F}',
            dma_load("io1", "io2", "w1", "a", "size", "fp8"),
            *mxu_chain("io2", 0, "w1", "p1", "h1", "m"),
            f'%p2 = "atlas.virtual_pack_fp8"(%h1) {{scale_code = 127 : i32}} : ({T}) -> {F}',
            dma_load("ms3", "io3", "w2", "b", "size", "fp8"),
            *mxu_chain("io3", 1, "w2", "p2", "h2", "n"),
            outp("ns3", "o", "h2", 0), f"return %o : {S}"])
        scheduled = self.scheduled(source)
        ops = blocks(scheduled)[0]["ops"]
        for load, pack in zip(positions(ops, "dma_load_fp8"), positions(ops, "pack_fp8"), strict=True):
            self.assertLess(load, pack, ops)
        self.assertTrue(lowers(scheduled))

    def test_transfers_that_may_share_dram_keep_their_order(self) -> None:
        # A store to y, then a load of y and a load of z. The load of y stays
        # after the store; the load of z may move before it.
        source = function("dram", [
            start(), inp("io0", "io1", "t", 0),
            const("y", -2147481600), const("z", -2147479552), const("size", 2048),
            dma_store("io1", "io2", "t", "y"),
            dma_load("io2", "io3", "u", "y", "size", "bf16"),
            dma_load("io3", "io4", "v", "z", "size", "bf16"),
            add("w", "u", "v"), outp("io4", "o", "w", 0), f"return %o : {S}"])
        role = {name: line_of(source, text) for name, text in (
            ("store y", "%io2 ="), ("load y", "%u ="), ("load z", "%v ="))}
        z_moves = False
        for options in ([], *([f"random-seed={seed}"] for seed in range(24))):
            position = {line: i for i, line in enumerate(scheduled_lines(source, *options))}
            at = {name: position[line] for name, line in role.items()}
            self.assertLess(at["store y"], at["load y"], options)
            z_moves |= at["load z"] < at["store y"]
        self.assertTrue(z_moves, "no order moved the load of z before the store")

    def test_computed_dram_addresses_are_as_exact_as_constants(self) -> None:
        # The scheduler proves addresses built by arith.addi as the verifier
        # does: after a store to y, a load of y computed as (y - 2048) + 2048
        # stays after the store, while a load of z computed as z + 0 may move.
        def store_then_load(base: int, offset: int) -> str:
            return function("computed", [
                start(), inp("io0", "io1", "t", 0), const("y", -2147481600),
                const("base", base), const("offset", offset),
                "%address = arith.addi %base, %offset : i32", const("size", 2048),
                dma_store("io1", "io2", "t", "y"),
                dma_load("io2", "io3", "v", "address", "size", "bf16"),
                add("w", "t", "v"), outp("io3", "o", "w", 0), f"return %o : {S}"])

        def loads_before_the_store(source: str) -> list[bool]:
            store, load = line_of(source, "%io2 ="), line_of(source, "%v =")
            before = []
            for options in ([], *([f"random-seed={seed}"] for seed in range(24))):
                position = {line: i for i, line in enumerate(scheduled_lines(source, *options))}
                before.append(position[load] < position[store])
            return before

        self.assertNotIn(True, loads_before_the_store(store_then_load(-2147483648, 2048)))
        self.assertIn(True, loads_before_the_store(store_then_load(-2147479552, 0)))

    def test_loads_of_the_same_dram_may_reorder(self) -> None:
        # Only a store makes overlapping DRAM a hazard.
        source = function("reread", [
            start(), const("y", -2147481600), const("size", 2048),
            dma_load("io0", "io1", "u", "y", "size", "bf16"),
            dma_load("io1", "io2", "v", "y", "size", "bf16"),
            add("w", "u", "v"), outp("io2", "o", "w", 0), f"return %o : {S}"])
        first, second = line_of(source, "%u ="), line_of(source, "%v =")
        reordered = False
        for options in ([], *([f"random-seed={seed}"] for seed in range(16))):
            position = {line: i for i, line in enumerate(scheduled_lines(source, *options))}
            reordered |= position[second] < position[first]
        self.assertTrue(reordered, "no order moved the second load first")

    def test_legacy_matmul_keeps_its_place_among_a_units_chains(self) -> None:
        # The one-op matmul uses fixed slots of its unit, so no explicit MXU
        # operation on that unit crosses it.
        legacy = (f'%legacy = "atlas.virtual_mxu_matmul"(%x, %w2) {{unit = 0 : i32}} '
                  f': ({F}, {F}) -> {T}')
        source = function("legacy", [
            start(), inp("io0", "io1", "x", 0, "fp8"), inp("io1", "io2", "w1", 1, "fp8"),
            inp("io2", "io3", "w2", 2, "fp8"),
            *mxu_chain("io3", 0, "w1", "x", "h1", "a"), legacy,
            *mxu_chain("as3", 0, "w2", "x", "h2", "b"),
            add("y1", "h1", "h2"), add("y", "y1", "legacy"), outp("bs3", "o", "y", 0),
            f"return %o : {S}"])
        before = [line_of(source, text) for text in ("%aw =", "%aa =", "%h1 =")]
        after = [line_of(source, text) for text in ("%bw =", "%ba =", "%h2 =")]
        matmul = line_of(source, "%legacy =")
        for options in ([], *([f"random-seed={seed}"] for seed in range(16))):
            position = {line: i for i, line in enumerate(scheduled_lines(source, *options))}
            self.assertTrue(all(position[line] < position[matmul] for line in before), options)
            self.assertTrue(all(position[matmul] < position[line] for line in after), options)
        self.assertTrue(lowers(self.scheduled(source)))

    def test_independent_work_goes_between_a_load_and_its_use(self) -> None:
        # The load's tile is first used by the add; the unary work that does
        # not need it goes in between, where the DMA wait will be.
        body = blocks(self.scheduled(cfg_cases()["C14 explicit DMA in a loop body"]))[2]["ops"]
        load = body.index("atlas.virtual_dma_load_bf16")
        use = body.index("atlas.virtual_vpu_binary")
        self.assertTrue(any(op == "atlas.virtual_vpu_unary"
                            for op in body[load + 1:use]), body)

    def test_pack_may_follow_a_load_and_still_lower(self) -> None:
        source = cfg_cases()["C16 pack beside an explicit DMA"]
        for seed in [None, *SEEDS]:
            options = [] if seed is None else [f"random-seed={seed}"]
            with self.subTest(seed=seed):
                self.assertTrue(lowers(self.scheduled(source, *options)))

    def test_mxu_slot_dependences_are_exact(self) -> None:
        # Three chains on MXU0. Two weights and two accumulators fit at once,
        # so the second chain may start before the first is read out; the
        # third reuses the first chain's slots and waits for them.
        source = function("weights", [
            start(), inp("io0", "io1", "x", 0, "fp8"), inp("io1", "io2", "w1", 1, "fp8"),
            inp("io2", "io3", "w2", 2, "fp8"), inp("io3", "io4", "w3", 3, "fp8"),
            *mxu_chain("io4", 0, "w1", "x", "h1", "a"),
            *mxu_chain("as3", 0, "w2", "x", "h2", "b"),
            *mxu_chain("bs3", 0, "w3", "x", "h3", "c"),
            add("y1", "h1", "h2"), add("y", "y1", "h3"), outp("cs3", "o", "y", 0),
            f"return %o : {S}"])
        role = {f"{step} {tag}": line_of(source, f"%{tag}{suffix} =")
                for tag in "abc"
                for step, suffix in (("load", "w"), ("reset", "a"))}
        role.update({f"readout {tag}": line_of(source, f"%h{n} =")
                     for n, tag in enumerate("abc", 1)})
        weights_overlap = accumulators_overlap = False
        for seed in range(24):
            position = {line: i for i, line in
                        enumerate(scheduled_lines(source, f"random-seed={seed}"))}
            at = {name: position[line] for name, line in role.items()}
            self.assertLess(at["reset a"], at["load c"], seed)
            self.assertLess(at["readout a"], at["reset c"], seed)
            weights_overlap |= at["load b"] < at["reset a"]
            accumulators_overlap |= at["reset b"] < at["readout a"]
        self.assertTrue(weights_overlap, "no order loaded the second weight early")
        self.assertTrue(accumulators_overlap, "no order kept two accumulators live")

    def test_second_weight_loads_while_the_first_chain_computes(self) -> None:
        source = function("double", [
            start(), inp("io0", "io1", "x", 0, "fp8"), inp("io1", "io2", "w1", 1, "fp8"),
            inp("io2", "io3", "w2", 2, "fp8"),
            *mxu_chain("io3", 0, "w1", "x", "h1", "a"),
            *mxu_chain("as3", 0, "w2", "x", "h2", "b"),
            add("y", "h1", "h2"), outp("bs3", "o", "y", 0), f"return %o : {S}"])
        position = {line: i for i, line in enumerate(scheduled_lines(source))}
        self.assertLess(position[line_of(source, "%bw =")], position[line_of(source, "%aa =")])
        self.assertTrue(lowers(self.scheduled(source)))

    def test_scheduling_is_deterministic(self) -> None:
        for source in (OVERLAP.read_text(), cfg_cases()["C14 explicit DMA in a loop body"],
                       (EXAMPLES / "virtual_fp8_two_layer_mlp_bias.mlir").read_text()):
            self.assertEqual(self.scheduled(source), self.scheduled(source))

    def test_a_tie_for_the_spilled_value_schedules_alike_in_every_run(self) -> None:
        # The last add is the last use of both a0 and a1, and only a0 has uses before it.
        def store(value: str) -> None:
            index = len(addresses)
            addresses.append(const(f"d{index}", 2415984640 + 2048 * index - 2**32))
            body.append(dma_store(f"s{index}", f"s{index + 1}", value, f"d{index}"))

        tiles = range(28)
        addresses: list[str] = []
        body = [unary(f"u{i}", "a0") for i in range(8)]
        for i in tiles[2:10]:
            store(f"a{i}")
        for i in tiles[2:]:
            body.append(add(f"x{i}", f"a{i}", f"u{i % 8}"))
            store(f"x{i}")
        body.append(add("z", "a0", "a1"))
        store("z")
        source = function("tie", [
            start(), *(inp(f"io{i}", f"io{i + 1}", f"t{i}", i) for i in tiles),
            "cf.br " + edge("bb1", ["io28", *(f"t{i}" for i in tiles)], [S] + [T] * 28),
            f"^bb1(%s0: {S}, " + ", ".join(f"%a{i}: {T}" for i in tiles) + "):",
            const("size", 2048), *addresses, *body, f"return %s{len(addresses)} : {S}",
        ], attrs=ABI + ", atlas.output_dram_bytes = 131072 : i64")
        self.assertEqual(len({self.scheduled(source) for _ in range(16)}), 1)


if __name__ == "__main__":
    unittest.main()
