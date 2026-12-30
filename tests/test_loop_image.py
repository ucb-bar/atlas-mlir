"""A product rectangle beyond the indexed port windows becomes one loop, judged by a run on random operands."""

from collections import Counter
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tracemalloc
from types import SimpleNamespace

import pytest
from atlas_mlir.image_graph import HELD_LINES, TOO_LARGE
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.launch_link import _can_move, _keep, join_images, move_ports, port_addresses, port_moves
from merlin.compiler.frontend import ir
from merlin.contracts import isa, load_design

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_compiled_tile  # noqa: E402
import compile as native  # noqa: E402

F8, BF16, ROW = "tensor<32x32xf8E4M3FN>", "tensor<32x32xbf16>", "tensor<32xbf16>"
BASE = 0x90000000  # where the ports of a lowered image start
SCALES = (0x3B80, 0x3480, 0x3A80)  # 2^-8, 2^-22, and 2^-10

# SiLU as a placed program has it, x * recip(exp(max(0 - x, -88)) + 1). It reads x twice. Literals are BF16 bits.
SILU = (("sub", 0x8000, 0), ("max", 1, 0xC2B0), ("exp", 2), ("add", 3, 0x3F80), ("recip", 4), ("mul", 0, 5))


def rectangle(rows, columns, steps, *, pack=None, plain=0, bias=False, relu=False, order=None, turned=False,
              dense=False, tail=(), codes=(), gated=False):
    """Tile IR of one chain for each row and column, the rows inside the columns as the placed route orders them.

    A bias is a row for each column, or with "tile" a whole tile for each column. With "residual" each chain is the
    second operand of a sum with a tile of its own, with "rows" it adds a row of its own, and with "products" each
    second chain adds the chain before it. `order` gives the K steps of every chain in another order over the same
    ports. The scale is a product with a literal tile, as a placed scale arrives. With `turned` every
    weight tile is transposed on the device before its product. With `dense` the packs read dense rows, as a placed
    program marks them. `tail` lists further lanes, each a kind and its operands: a literal's bits, "port" for a
    tile of the chain's own, or the place of an earlier value, 0 for what the chain made before them. With `codes` each
    chain ends with a pack, with one of these exponents for each column in turn. When `gated`, only the chains of the
    first half of the columns have the tail, and the results are their products with those of the second half."""
    types, body, results = [], [], []

    def port(kind):
        types.append(kind)
        return f"%{len(types) - 1}"

    # With packs in the image, the last `plain` activations of each row still come as FP8 tiles.
    activations = [[port(BF16 if pack and k < steps - plain else F8) for k in range(steps)] for _ in range(rows)]
    weights = [[port(F8) for _ in range(steps)] for _ in range(columns)]
    biases = [port(BF16 if bias == "tile" else ROW) for _ in range(columns)] if bias in (True, "tile") else []
    residuals = ([port(BF16 if bias == "residual" else ROW) for _ in range(rows * columns)]
                 if bias in ("residual", "rows") else [])
    extra = [[port(BF16) for _, *operands in tail for v in operands if v == "port"] for _ in range(rows * columns)]
    ports = len(types)

    def op(name, operands, kinds, result, attributes=""):
        body.append(f'    %{ports + len(body)} = "atlas_tile.{name}"({", ".join(operands)}){attributes} : '
                    f'({", ".join(kinds)}) -> {result}')
        return f"%{ports + len(body) - 1}"

    if pack:
        activations = [[op("pack_fp8", [tile], [BF16], F8, f" {{scale_code = {pack} : i32{', dense_rows' * dense}}}") if k < steps - plain
                        else tile for k, tile in enumerate(row)] for row in activations]
    if turned:
        weights = [[op("transpose", [tile], [F8], F8) for tile in column] for column in weights]
    for column in range(columns):
        for row in range(rows):
            value = None
            for k in order or range(steps):
                seed = [value] if value else []
                value = op("mxu1_matmul", [activations[row][k], weights[column][k], *seed],
                           [F8, F8, *[BF16] * len(seed)], BF16)
            factor = op("splat", [], [], BF16, f" {{bits = {SCALES[column % 3]} : i32}}")
            value = op("binary", [value, factor], [BF16, BF16], BF16, ' {kind = "mul"}')
            if bias == "residual":
                value = op("bias", [residuals[len(results)], value], [BF16, BF16], BF16)
            elif bias == "rows":
                value = op("bias", [value, residuals[len(results)]], [BF16, ROW], BF16)
            elif bias == "products" and len(results) % 2:
                value = op("bias", [results.pop(), value], [BF16, BF16], BF16)
            elif bias in (True, "tile"):
                value = op("bias", [value, biases[column]], [BF16, BF16 if bias == "tile" else ROW], BF16)
            if relu:
                value = op("relu", [value], [BF16], BF16)
            values, own = [value], iter(extra[column * rows + row])
            for kind, *operands in tail if not gated or column < columns // 2 else ():
                read = [next(own) if v == "port" else values[v] if v in range(len(tail)) else
                        op("splat", [], [], BF16, f" {{bits = {v} : i32}}") for v in operands]
                name = "binary" if len(read) == 2 else "unary"
                values.append(op(name, read, [BF16] * len(read), BF16, f' {{kind = "{kind}"}}'))
            results.append(values[-1])
    if gated:
        results = [op("binary", pair, [BF16] * 2, BF16, ' {kind = "mul"}') for pair in zip(results, results[len(results) // 2:])]
    if codes:
        results = [op("pack_fp8", [value], [BF16], F8, f" {{scale_code = {codes[n // rows % len(codes)]} : i32}}")
                   for n, value in enumerate(results)]
    returned = ", ".join([F8 if codes else BF16] * len(results))
    return "\n".join([
        '"builtin.module"() ({',
        f'  "func.func"() <{{sym_name = "forward", function_type = ({", ".join(types)}) -> ({returned})}}> ({{',
        f'  ^bb0({", ".join(f"%{i}: {kind}" for i, kind in enumerate(types))}):', *body,
        f'    "func.return"({", ".join(results)}) : ({returned}) -> ()', "  }) : () -> ()", "}) : () -> ()", ""])


def lower(directory, tile_ir, options=""):
    (directory / "tile.mlir").write_text(tile_ir)
    subprocess.run([bin_dir(ROOT) / "atlas-opt", "tile.mlir", "-o", "virtual.mlir",
                    f"--lower-atlas-tile-to-virtual=abi-report=abi.json share-inputs=true slot-loads=true{options}"],
                   cwd=directory, check=True)
    return (directory / "virtual.mlir").read_text(), json.loads((directory / "abi.json").read_text())


@lru_cache
def design():
    return load_design(Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec")))


def image(directory, virtual):
    (directory / "loop.mlir").write_text(virtual)
    for source, dest, name in (("loop.mlir", "whole.mlir", "atlas-compile=mxu-pack-relayout=false"),
                               ("whole.mlir", "machine.mlir", "load-atlas-lines")):
        subprocess.run([bin_dir(ROOT) / "atlas-opt", source, f"--{name}", "-o", dest], cwd=directory, check=True)
    # Every run of loads into slots becomes a loop of half lines. None may keep its whole tiles unnoticed.
    assert "atlas.line_loads_kept" not in (directory / "machine.mlir").read_text()
    return subprocess.check_output([bin_dir(ROOT) / "atlas-emit", "--raw-le32", "machine.mlir"], cwd=directory)


@pytest.mark.parametrize("shape, options, held, fixed", [
    ((2, 3, 30), {}, 2, False),                        # the two rows are held, and the scale changes along the columns
    ((3, 2, 30), {"bias": True, "relu": True}, 2, True),  # the two columns are held with their bias rows
    ((1, 2, 70), {"pack": 121, "bias": True}, 1, False),  # the packs are in the image
    ((3, 2, 30), {"bias": "tile", "relu": True}, 2, True),  # each held column adds a whole tile, from its port
    ((2, 3, 30), {"bias": "tile"}, 2, False),  # the tile changes along the columns
    ((2, 3, 30), {"bias": "residual"}, 2, False),  # each chain is the second operand of a sum with its own tile
    ((3, 2, 30), {"tail": SILU}, 2, True),  # a tail whose lanes read earlier values again
    ((2, 3, 30), {"bias": True, "tail": SILU}, 2, False),
    ((2, 3, 30), {"bias": "tile", "tail": (*SILU, ("mul", 6, "port"))}, 2, False),  # and a tile of its own
    ((3, 2, 30), {"tail": (*SILU, ("sub", "port", 6))}, 2, False),  # on either side of a lane
])
def test_rectangle_runs_as_one_loop_equal_to_its_tiles(tmp_path, shape, options, held, fixed):
    rows, columns, steps = shape
    tile_ir = rectangle(*shape, **options)
    virtual, abi = lower(tmp_path, tile_ir)
    loop = abi["loop"]
    assert (loop["held_lines"], loop["rounds"], loop["steps"]) == (held, rows * columns // held, steps)
    assert ("cf.cond_br" in virtual.split("virtual_mxu_readout_bf16")[-1]) != fixed
    # Every range is contiguous, and no port lies in another.
    spans = sorted((port["address"], port["address"] + port["bytes"]) for port in (*abi["inputs"], *abi["outputs"]))
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    # The loop names the ranges that it walks: the streamed tiles, the bias tiles, and the results.
    tiles = [port["address"] for port in abi["inputs"] if port["layout"] != "bf16_row"]
    walked = sorted(at for at in tiles if at >= loop["streamed_base"])
    assert len(tiles) - len(walked) == held * steps
    assert loop["streamed_base"] + loop["streamed_bytes"] <= loop["bias_base"]
    assert walked[-1] < loop["bias_base"] + loop["bias_bytes"] == loop["output_base"] == min(
        port["address"] for port in abi["outputs"]) and loop["output_bytes"] == 2048 * rows * columns
    # The results of a round lie side by side in the order of the held lines.
    places = [(port["address"] - loop["output_base"]) // 2048 for port in abi["outputs"]]
    assert places == [column * rows + row if rows == held else row * columns + column
                      for column in range(columns) for row in range(rows)]
    assert len(abi["inputs"]) > 128 and len(abi["outputs"]) == rows * columns
    timing = native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    slotted = "virtual_dma_load_slot" in virtual
    # Each port is loaded once and each result stored once. A bias row loads as its two halves.
    expected = Counter()
    for kind, group in (("load", "inputs"), ("store", "outputs")):
        for port in abi[group]:
            streamed = slotted and 0 <= port["address"] - loop["streamed_base"] < loop["streamed_bytes"]
            size = 32 if port["layout"] == "bf16_row" or streamed else port["bytes"]
            expected.update((kind, port["address"] + at, size) for at in range(0, port["bytes"], size))
    assert Counter((event["op"], event["addr"], event["bytes"]) for event in timing["dma"]) == expected


@pytest.mark.parametrize("shape", [(3, 15, 13), (3, 14, 12), (3, 2, 30)])  # odd steps and rounds, the fewest steps, and few rounds
def test_a_round_loads_its_streamed_tiles_four_lines_at_a_time(tmp_path, shape):
    tile_ir = rectangle(*shape)
    virtual, abi = lower(tmp_path, tile_ir)
    loop = abi["loop"]
    timing = native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    rounds, half = loop["rounds"], loop["steps"] * 1024 // 64
    # Neighbors in time stand on neighboring lines: first the lower half of every line of a round, then the upper one.
    assert [event["addr"] - loop["streamed_base"] for event in timing["dma"] if event["bytes"] == 32 and event["op"] == "load"] == [
        r * loop["steps"] * 1024 + upper + 64 * line for r in range(rounds) for upper in (0, 32) for line in range(half)]


def test_every_round_of_a_loop_fills_the_same_slots_also_after_a_move(tmp_path):
    tile_ir = rectangle(3, 2, 30)
    virtual, abi = lower(tmp_path, tile_ir)
    code, step = image(tmp_path, virtual), 1 << 20
    abi["geometry"] = {"input_base": 0x90000000}
    words, _ = move_ports(code, abi, port_moves(abi, [
        port["address"] + step for port in (*abi["inputs"], *abi["outputs"])]), design())
    after = json.loads(json.dumps(abi))
    for place, key in [(after["loop"], key) for key in after["loop"] if key.endswith("_base")] + [
            (port, "address") for port in (*after["inputs"], *after["outputs"])]:
        place[key] += step
    before, rows = (native.check_loop(tile_ir, text, places)["dma"] for text, places in (
        (code, abi), (struct.pack(f"<{len(words)}I", *words), after)))
    native.check_rounds(abi["loop"], before)
    native.check_rounds(after["loop"], rows)
    loads = [at for at, row in enumerate(rows) if row["op"] == "load" and row["bytes"] == 32]
    for reason, wrong in (
        ("round 0 of the loop loads its streamed tiles into other places", [{**row, "vmem": row["vmem"] + 32 * (at == loads[5])} for at, row in enumerate(rows)]),
        ("round 2 of the loop loads its streamed tiles into other places", [{**row, "addr": row["addr"] + 64 * (at == loads[-1])} for at, row in enumerate(rows)]),
        ("1 loads of streamed tiles follow the last round", [*rows, rows[loads[0]]])):
        with pytest.raises(ValueError, match=reason):
            native.check_rounds(after["loop"], wrong)


def test_a_loop_loads_its_next_tile_beside_the_restore_of_a_held_one(tmp_path):
    tile_ir = rectangle(3, 14, 11)  # too few steps for loads into slots
    virtual, abi = lower(tmp_path, tile_ir)
    assert "loop" in abi and "virtual_dma_load_slot" not in virtual
    # Loads that wait for each restore keep the DMA engine busy for less than 0.9 of the cycles.
    assert native.check_loop(tile_ir, image(tmp_path, virtual), abi)["utilization"]["DMA0"] > 0.95


@pytest.mark.parametrize("shape, options", [
    ((3, 2, 70), {"relu": True}),  # loads beside the restores take more FP8 registers than there are
    ((25, 8, 4), {}),              # and here more of the other registers
])
def test_a_loop_that_needs_a_spill_beside_its_restores_keeps_the_other_order(tmp_path, shape, options):
    virtual, abi = lower(tmp_path, rectangle(*shape, pack=121, bias=True, **options))
    assert "loop" in abi and image(tmp_path, virtual)


@pytest.mark.parametrize("shape, options, loops", [
    ((1, 40, 5), {}, False),               # 245 ports, more than the indexed slots, and all of them in one frame
    ((1, 40, 5), {"pack": 121}, False),
    ((2, 40, 5), {}, True),                # two held lines use each streamed tile twice
    ((1, 60, 8), {}, True),                # 548 ports, more than the 511 slots of a frame with its guard
    ((1, 50, 2), {"bias": True}, True),    # the 50 bias rows end past the 128 indexed slots
])
def test_one_held_line_is_a_loop_only_where_straight_code_does_not_fit(tmp_path, shape, options, loops):
    virtual, abi = lower(tmp_path, rectangle(*shape, **options))
    assert ("loop" in abi) == loops and image(tmp_path, virtual)


@pytest.mark.parametrize("shape, bias, loops", [((1, 2, 3), False, False), ((1, 2, 70), True, True)])
def test_a_marked_port_that_only_packs_read_holds_dense_rows(tmp_path, shape, bias, loops):
    # PACK writes the rows of an MXU operand from dense rows, so the image has no copy loop for each pack.
    tile_ir = rectangle(*shape, pack=121, bias=bias, dense=True)
    virtual, abi = lower(tmp_path, tile_ir)
    layouts = [port["layout"] for port in abi["inputs"] if port["bytes"] == 2048]
    assert ("loop" in abi) == loops and layouts == ["row_major"] * shape[2]
    assert "virtual_pack_fp8" not in virtual and "virtual_static_raw_pack_fp8" in virtual
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)


def test_a_packed_port_with_another_reader_keeps_its_column_halves(tmp_path):
    # The result adds the tile that the pack reads, so the port keeps the layout of a BF16 operand.
    tile_ir = rectangle(1, 1, 2, pack=121, dense=True)
    result = re.search(r'"func.return"\((%\d+)\)', tile_ir)[1]
    total = f"%{int(result[1:]) + 1}"
    tile_ir = tile_ir.replace(f'    "func.return"({result})', f'    {total} = "atlas_tile.binary"({result}, %0) '
                              f'{{kind = "add"}} : ({BF16}, {BF16}) -> {BF16}\n    "func.return"({total})')
    virtual, abi = lower(tmp_path, tile_ir)
    assert [port["layout"] for port in abi["inputs"][:2]] == ["bf16_column_halves", "row_major"]
    assert virtual.count("virtual_pack_fp8") == virtual.count("virtual_static_raw_pack_fp8") == 1
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("shape, code, loops", [
    ((3, 2, 30), lambda row, k: 118 + row, False),  # the rows are streamed, and each round runs the packs of the first
    ((3, 2, 30), lambda row, k: 118 + k % 5, True),
    ((2, 3, 30), lambda row, k: 118 + row, True),  # the rows are held, and each tile has its own pack
])
def test_a_loop_keeps_the_scale_of_every_pack(tmp_path, shape, code, loops, dense):
    codes = (code(row, k) for row in range(shape[0]) for k in range(shape[2]))
    tile_ir = rectangle(*shape, pack=121, dense=dense)
    tile_ir = re.sub("scale_code = 121", lambda _: f"scale_code = {next(codes)}", tile_ir)
    virtual, abi = lower(tmp_path, tile_ir)
    assert ("loop" in abi) == loops
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)


@pytest.mark.parametrize("held, bias", [(1, True), (4, True), (8, "tile"), (12, True)])
def test_the_most_held_tiles_that_the_planner_takes_compile(tmp_path, held, bias):
    # Each held line keeps its K tiles, a partial, and its bias in the VMEM slots, and a round has a product for each
    # held tile. The planner (`_held` in atlas_mlir.image_graph) takes up to 12 held lines, and this is that edge.
    limits = json.loads(subprocess.check_output([bin_dir(ROOT) / "atlas-emit", "--tile-abi"]))
    steps = math.isqrt(limits["max_work"]) // (11 * held + 6)
    assert held <= HELD_LINES and held * (steps + 5) * limits["register_bytes"] <= limits["loop_spill_window_bytes"]
    virtual, abi = lower(tmp_path, rectangle(held + 1, held, steps, bias=bias, relu=True))
    assert (abi["loop"]["held_lines"], abi["loop"]["steps"]) == (held, steps) and image(tmp_path, virtual)


@pytest.mark.parametrize("shape, slots", [
    ((4, 3, 56), True),   # 3 * (56 + 5) + 56 of the 240 tiles
    ((4, 3, 57), False),  # 3 * 57 + 57 would still fit without the 5 for each held line
    ((4, 3, 65), False),
    ((3, 2, 90), False),
])
def test_a_loop_with_its_ports_on_chip_has_a_smaller_frame_for_slots(tmp_path, shape, slots):
    virtual, abi = lower(tmp_path, rectangle(*shape), f" window-base={0x200C0000}")
    assert "loop" in abi and ("virtual_dma_load_slot" in virtual) == slots
    assert image(tmp_path, virtual)


@pytest.mark.parametrize("steps, slots", [(72, True), (73, False)])  # 12 * (steps + 5) + steps of 1,008 tiles
def test_a_loop_keeps_five_slots_free_for_each_held_line(tmp_path, steps, slots):
    virtual, abi = lower(tmp_path, rectangle(13, 12, steps))
    assert abi["loop"]["held_lines"] == HELD_LINES and ("virtual_dma_load_slot" in virtual) == slots


def test_a_tail_can_need_more_spills_than_its_loop(tmp_path):
    # The planner takes both forms. The refusal is one that makes it cut the loop again (`_recut`), without the gate.
    for tail in (), (("mul", 0, "port"),):
        virtual, abi = lower(tmp_path, rectangle(13, 12, 2, bias="tile", relu=True, tail=tail))
        assert abi["loop"]["held_lines"] == HELD_LINES
        refused = subprocess.run([bin_dir(ROOT) / "atlas-opt", "virtual.mlir", "--atlas-compile=mxu-pack-relayout=false"],
                                 cwd=tmp_path, capture_output=True, text=True)
        assert bool(refused.returncode) == bool(tail) == bool(TOO_LARGE.search(refused.stderr))


def test_an_image_past_the_allocation_budget_is_cut_and_its_half_takes_less(tmp_path):
    def run(*flags):
        return subprocess.run([bin_dir(ROOT) / "atlas-opt", "virtual.mlir", "--atlas-report-work", *flags], cwd=tmp_path,
                              capture_output=True, text=True).stderr

    def work(columns):
        lower(tmp_path, rectangle(4, columns, 8, relu=True))
        report = next(line for line in run("--atlas-compile=mxu-pack-relayout=false").splitlines() if "used" in line)
        return json.loads(report)["algorithms"]["register-allocation"]["maximum_used"]

    assert work(3) < 0.7 * work(6)
    assert TOO_LARGE.search(run("--spill-atlas-virtual", "--atlas-max-work=1"))


@pytest.mark.parametrize("shape", [(2, 3, 30), (3, 2, 30)])
def test_the_chains_of_a_loop_can_end_with_other_lanes(tmp_path, shape):
    # The last chain ends with another lane and one more, so each round has an end of its own.
    head, _, rest = rectangle(*shape, relu=True).rpartition('"atlas_tile.relu"')
    value, _, rest = rest.partition(" : ")
    last = head.rstrip(" =").rsplit("%", 1)[1]
    kinds = "(tensor<32x32xbf16>) -> tensor<32x32xbf16>"
    tile_ir = (f'{head}"atlas_tile.unary"{value} {{kind = "exp"}} : {kinds}\n'
               f'    %{int(last) + 1} = "atlas_tile.relu"(%{last}) : {rest}')
    tile_ir = re.sub(rf'("func.return"\(.*)%{last}\)', rf"\g<1>%{int(last) + 1})", tile_ir)
    virtual, abi = lower(tmp_path, tile_ir)
    assert "loop" in abi and "cf.cond_br" in virtual.split("virtual_mxu_readout_bf16")[-1]
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)


def test_a_loop_holds_its_tiles_past_bank_2_and_its_ports_past_one_frame(tmp_path):
    # 4 held lines of 80 tiles are more than bank 2 has, and the ports are more than 1 MiB.
    tile_ir = rectangle(9, 4, 80, bias=True)
    limits = json.loads(subprocess.check_output([bin_dir(ROOT) / "atlas-emit", "--tile-abi"]))
    assert limits["spill_window_bytes"] < 4 * 80 * 1024 < limits["loop_spill_window_bytes"]
    virtual, abi = lower(tmp_path, tile_ir)
    assert max(slot["address"] for slot in abi["outputs"]) - min(slot["address"] for slot in abi["inputs"]) > 1 << 20
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    ports = [bytes(slot["bytes"]) for slot in abi["inputs"]], [bytes(slot["bytes"]) for slot in abi["outputs"]]
    # Arc wraps at 1 MiB, and straight code keeps to one frame.
    with pytest.raises(ValueError, match="aperture"):
        check_compiled_tile._frame(abi, *ports, arc=True)
    with pytest.raises(ValueError, match="aperture"):
        check_compiled_tile._frame({k: v for k, v in abi.items() if k != "loop"}, *ports)
    # Only a product loop has the wide frame. On chip the ports of a program lie in banks 3 to 5, so its loops hold no
    # tile there.
    mark, onchip = ", atlas.product_loop", lower(tmp_path, rectangle(5, 4, 70, bias=True), f" window-base={0x200C0000}")[0]
    assert virtual.count(mark) == onchip.count(mark) == 1
    for program in (virtual.replace(mark, ""), onchip):
        (tmp_path / "loop.mlir").write_text(program)
        refused = subprocess.run([bin_dir(ROOT) / "atlas-opt", "loop.mlir", "--atlas-compile"], cwd=tmp_path,
                                 capture_output=True, text=True)
        assert refused.returncode and "budget=spill-frame-words" in TOO_LARGE.search(refused.stderr)[0]


def test_the_ports_and_the_guard_of_a_loop_end_below_4_gib(tmp_path):
    tile_ir = rectangle(2, 2, 70)
    _, abi = lower(tmp_path, tile_ir)
    ports = [*abi["inputs"], *abi["outputs"]]
    size = max(slot["address"] + slot["bytes"] for slot in ports) - min(slot["address"] for slot in ports)
    _, highest = lower(tmp_path, tile_ir, f" window-base={(1 << 32) - size - 2048}")
    assert "loop" in highest and max(slot["address"] for slot in highest["outputs"]) == (1 << 32) - 2 * 2048
    # The guard behind the last output does not fit there.
    refused = subprocess.run([bin_dir(ROOT) / "atlas-opt", "tile.mlir", "-o", "virtual.mlir",
                              f"--lower-atlas-tile-to-virtual=share-inputs=true window-base={(1 << 32) - size}"],
                             cwd=tmp_path, capture_output=True, text=True)
    assert refused.returncode


def test_the_bus_range_of_an_image_is_checked_before_its_frame_is_made(tmp_path):
    _, abi = lower(tmp_path, rectangle(2, 2, 70))
    abi["outputs"][-1]["address"] = 0x10000000  # below DRAM, so the ports span more than 1 GiB
    ports = [bytes(slot["bytes"]) for slot in abi["inputs"]], [bytes(slot["bytes"]) for slot in abi["outputs"]]
    tracemalloc.start()
    with pytest.raises(ValueError, match="outside penguin-perfmodel's DRAM and VMEM windows"):
        check_compiled_tile._execute_penguin("", b"", abi, *ports, 1, 1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1 << 24


def test_720_held_tiles_are_placed_within_the_work_limit(tmp_path):
    # Every tile is live through the whole loop, and each is placed below or above all others.
    assert image(tmp_path, lower(tmp_path, rectangle(13, 12, 60, bias=True))[0])


@pytest.mark.parametrize("tile_ir", [
    lambda: rectangle(2, 1, 70, bias="products"),  # both operands of the sum are products, so neither is a port
    lambda: rectangle(1, 2, 70, pack=121, plain=1),  # a packed row with one plain tile has no single stride
    lambda: rectangle(1, 2, 70, turned=True),  # a transposed tile is made on the device, so it is no port of a chain
])
def test_an_image_that_the_loop_does_not_take_is_straight_code(tmp_path, tile_ir):
    _, abi = lower(tmp_path, tile_ir())
    assert "loop" not in abi and len(abi["inputs"]) > 128


def swap(text, pattern, first, second):
    """Exchange the first group of two matches of a pattern."""
    matches = list(re.finditer(pattern, text))
    a, b = matches[first], matches[second]
    assert a.group(1) != b.group(1)
    return (text[:a.start(1)] + b.group(1) + text[a.end(1):b.start(1)] + a.group(1) + text[b.end(1):])


def test_a_wrong_loop_differs_from_its_tiles(tmp_path):
    options = {"bias": True, "tail": (("add", 0, "port"),)}  # each round has a row, and a tile for each held line
    tile_ir = rectangle(2, 7, 30, **options)
    virtual, abi = lower(tmp_path, tile_ir)
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    restore = r'"atlas.virtual_restore"\(%\w+, (%\w+)\)'
    # With K steps 1 and 2 exchanged in every chain, the ports of those steps change their addresses. The right image
    # with these addresses then takes the two steps in the wrong order.
    _, exchanged = lower(tmp_path, rectangle(2, 7, 30, order=[0, 2, 1, *range(3, 30)], **options))
    assert exchanged != abi
    # A round passes the addresses of its bias row and of its first tile to its ending.
    address, ending = r"arith.constant (-\d+) : i32\n +", r"cf.br (\^bb\d+)\(%\w+, %\S+, %\S+ : !atlas.virtual_state, i32, i32\)"
    wrong = {
        "two slots read for each other": swap(virtual, restore, 0, 1),
        "two scale immediates exchanged": swap(virtual, r"virtual_vpu_splat\"\(\) <\{bits = (\d+) : i32\}>", 0, 1),
        "two bias rows exchanged": swap(virtual, rf"{address}%\S+ = arith.constant -\d+ : i32\n +{ending}", 0, 1),
        "two bias tiles exchanged": swap(virtual, rf"{address}{ending}", 0, 1),
        "two endings exchanged": swap(virtual, ending, 0, 1),
    }
    for fault, text in (*wrong.items(), ("two K steps exchanged", virtual)):
        with pytest.raises(ValueError, match="differs from a replay of its placed tiles"):
            native.check_loop(tile_ir, image(tmp_path, text), exchanged if text is virtual else abi)
        print("refused:", fault)


@pytest.mark.parametrize("fault, pattern, change", [
    ("the operands of a difference exchanged",
     r'binary"\((%\w+), (%\w+)\) <\{kind = "sub"', r'binary"(\2, \1) <{kind = "sub"'),
    ("another literal", r"bits = 16256 ", "bits = 16384 "),
    ("a lane that reads another value of its chain", r'unary"\(%\w+\)( <\{kind = "recip"\}>.*?binary"\()(%\w+)', None),
])
def test_a_wrong_tail_differs_from_its_tiles(tmp_path, fault, pattern, change):
    tile_ir = rectangle(2, 3, 30, tail=SILU)
    virtual, abi = lower(tmp_path, tile_ir)
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    wrong = re.sub(pattern, change or r'unary"(\2)\1\2', virtual, count=1, flags=re.DOTALL)
    assert wrong != virtual, fault
    with pytest.raises(ValueError, match="differs from a replay of its placed tiles"):
        native.check_loop(tile_ir, image(tmp_path, wrong), abi)


@pytest.mark.parametrize("steps, loops", [(30, True), (8, False)])
def test_a_tail_that_saves_a_value_between_two_reads_equals_its_tiles(tmp_path, steps, loops):
    # 18 values wait for the sum that reads them all again, more than the registers hold, in a loop and in straight code.
    waiting = tuple(("add", place, 0x3F80) for place in range(18))
    total = tuple(("add", 18 + n, 17 - n) for n in range(18))
    tile_ir = rectangle(3, 2, steps, tail=(*waiting, *total))
    virtual, abi = lower(tmp_path, tile_ir)
    assert ("loop" in abi) == loops
    words = image(tmp_path, virtual)
    spilled = subprocess.run([bin_dir(ROOT) / "atlas-opt", "loop.mlir", "--atlas-compile=mxu-pack-relayout=false",
                              "--mlir-print-ir-after=spill-atlas-virtual", "-o", "again.mlir"], cwd=tmp_path, check=True,
                             stderr=subprocess.PIPE, text=True).stderr.split("IR Dump After")[-1]
    made = set(re.findall(r'(%\w+) = "atlas\.virtual_vpu_binary"', spilled))
    saved = {slot for slot, value in re.findall(r'(%\w+) = "atlas\.virtual_spill_bf16"\(%\w+, (%\w+)\)', spilled)
             if value in made}
    reads = Counter(re.findall(r'"atlas\.virtual_reload_bf16"\(%\w+, (%\w+)\)', spilled))
    assert any(reads[slot] == 2 for slot in saved)  # one end serves all rounds, so both reads are in one tail
    native.check_loop(tile_ir, words, abi)


def without_interlocks(monkeypatch):
    """Let Penguin refuse a word that takes a register port in use, where its interlocks would wait."""
    def run(command, **options):
        assert "--interlocked" in command
        return subprocess.run([word for word in command if word != "--interlocked"], **options)

    monkeypatch.setattr(check_compiled_tile, "subprocess", SimpleNamespace(run=run))


@pytest.mark.parametrize("shape, options", [
    ((2, 7, 30), {"bias": True}),                                              # each round has a row
    ((2, 7, 30), {"bias": "tile"}),                                            # a tile
    ((2, 7, 30), {"bias": "residual", "relu": True}),                          # a tile for each held line
    ((2, 7, 30), {"bias": True, "tail": (*SILU, ("mul", 6, "port"))}),  # or a row and a tile for each held line
    ((2, 7, 30), {"tail": (("mul", 0, "port"), *SILU, ("add", "port", 1))}),  # or two tiles
    ((1, 48, 16), {"bias": True}),                                             # one held line and many short rounds
    ((2, 64, 64), {"bias": True, "pack": 121}),                                # many long rounds after packs
])
def test_rounds_that_differ_only_in_their_ports_share_an_ending(tmp_path, monkeypatch, shape, options):
    held, rounds, _ = shape
    tile_ir = rectangle(*shape, **options)
    virtual, abi = lower(tmp_path, tile_ir)
    # The rounds have 3 scales, and each ending stores the results of the held lines.
    assert abi["loop"]["rounds"] == rounds and virtual.count('"atlas.virtual_dma_store_bf16"') == held * 3
    assert "virtual_dma_load_slot" in virtual
    words = image(tmp_path, virtual)
    native.check_loop(tile_ir, words, abi)
    without_interlocks(monkeypatch)
    native.check_loop(tile_ir, words, abi)


CODES = (127, 113, 125)  # the exponents that spread the products of the three scales over FP8


@pytest.mark.parametrize("shape, options, endings", [
    ((4, 2, 24), {}, 1),                                     # two held columns, each with an exponent of its own
    ((2, 7, 24), {}, 3),                                     # each round has an exponent, and three endings serve them
    ((2, 7, 24), {"bias": "residual", "relu": True}, 3),     # behind a tile of its own for each chain
    ((4, 2, 24), {"bias": True, "tail": SILU}, 1),
    ((4, 2, 24), {"bias": True, "pack": 121}, 1),            # packs at both ends
])
def test_a_loop_packs_its_results(tmp_path, shape, options, endings):
    tile_ir = rectangle(*shape, codes=CODES, **options)
    virtual, abi = lower(tmp_path, tile_ir)
    loop = abi["loop"]
    assert virtual.count('"atlas.virtual_dma_store_fp8"') == loop["held_lines"] * endings
    assert {(port["dtype"], port["bytes"]) for port in abi["outputs"]} == {("fp8_e4m3fn", 1024)}
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    # The last pack stands in the last ending. Another exponent there changes the results.
    head, code, rest = re.split(r"(?s)(.*virtual_pack_fp8[^\n]*scale_code = )(\d+)", virtual, maxsplit=1)[1:]
    with pytest.raises(ValueError, match="differs from a replay of its placed tiles"):
        native.check_loop(tile_ir, image(tmp_path, f"{head}{int(code) + 1}{rest}"), abi)


GATED = {"tail": SILU, "gated": True, "codes": (127, 99, 123)}  # both columns of a pair have the same one of the scales


@pytest.mark.parametrize("shape, options, loads", [
    ((1, 12, 40), GATED, 40), ((2, 12, 40), {**GATED, "relu": True}, 40), ((2, 12, 40), {**GATED, "codes": (), "bias": "residual"}, 40),
    ((2, 12, 40), {"gated": True, "pack": 121}, 40),  # the bare product of two chains, whose rows are packed in the image
    # One K step, whose tile is loaded where it is used, and one pair of chains.
    ((2, 44, 1), {"gated": True, "bias": "residual"}, 0), ((2, 2, 44), {"gated": True}, 44),
])
def test_a_loop_multiplies_the_results_of_two_rounds(tmp_path, shape, options, loads):
    tile_ir = rectangle(*shape, **options)
    virtual, abi = lower(tmp_path, tile_ir)
    assert (abi["loop"]["held_lines"], abi["loop"]["rounds"]) == shape[:2] and len(abi["outputs"]) == math.prod(shape[:2]) // 2
    dma = native.check_loop(tile_ir, image(tmp_path, virtual), abi)["dma"]
    assert virtual.count('"atlas.virtual_dma_load_slot"') == loads
    if loads:
        native.check_rounds(abi["loop"], dma)


def test_a_wrong_product_of_two_rounds_differs_from_its_tiles(tmp_path):
    shape = 2, 12, 40
    tile_ir = rectangle(*shape, **GATED)
    virtual, abi = lower(tmp_path, tile_ir)
    words = image(tmp_path, virtual)
    native.check_loop(tile_ir, words, abi)

    def traded(group, pairs):
        ports = [dict(port) for port in abi[group]]
        for a, b in pairs:
            ports[a]["address"], ports[b]["address"] = ports[b]["address"], ports[a]["address"]
        return tile_ir, {**abi, group: ports}

    wrong = {
        "the gate of another pair": (swap(tile_ir, r'binary"\((%\w+), %\w+\) \{kind = "mul"', -2, -1), abi),
        "the other factor of another pair": (swap(tile_ir, r'binary"\(%\w+, (%\w+)\) \{kind = "mul"', -2, -1), abi),
        "a pack scale off by one": (rectangle(*shape, **{**GATED, "codes": (127, 99, 124)}), abi),
        "SiLU behind the other chain": traded("inputs", ((80 + k, 320 + k) for k in range(40))),  # the weights of a pair
        "two results exchanged": traded("outputs", [(0, 2)]),
    }
    for fault, (tiles, ports) in wrong.items():
        with pytest.raises(ValueError, match="differs from a replay of its placed tiles"):
            native.check_loop(tiles, words, ports)
        print("refused:", fault)


def test_a_fault_in_the_rounds_or_the_handoff_differs_from_its_tiles(tmp_path):
    tile_ir = rectangle(2, 12, 30, gated=True)
    virtual, abi = lower(tmp_path, tile_ir)
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    machine = (tmp_path / "machine.mlir").read_text()
    first, second = re.findall(r'(%\w+) = "atlas.virtual_slot"\(\) <\{[^\n]*kind = "bf16"', virtual)
    differs = "differs from a replay of its placed tiles"
    for fault, text, pattern, to, message in (
        ("a round too few", virtual, r"(constant )12( : i32\n\s+%\w+ = arith.cmpi ult)", r"\g<1>11\2", differs),
        ("a stride one tile short", virtual, r"(constant )30720( : i32\n\s+%\w+ = arith.addi)", r"\g<1>29696\2", differs),
        ("the slot of the other line", virtual, rf'(virtual_restore"\(%\w+, ){first}\)', rf"\g<1>{second})", differs),
        ("another bank", machine, r'(atlas.vload"[^\n]*base = )4( : i32[^\n]*offset = 128)', r"\g<1>0\2", differs),
        ("a pointer moved in a delay slot", machine,
         r'(kind = "bne", lhs = 13[^\n]+\n[^\n]*dst = )0 : i32, immediate = 0 : i32, kind = "addi", src = 0',
         r'\g<1>10 : i32, immediate = 1024 : i32, kind = "addi", src = 10', "changed an input or guard"),
    ):
        wrong, count = re.subn(pattern, to, text, count=1)
        assert count == 1, fault
        if text is virtual:
            words = image(tmp_path, wrong)
        else:
            words = subprocess.run([bin_dir(ROOT) / "atlas-emit", "--raw-le32", "-"], input=wrong.encode(), check=True,
                                   stdout=subprocess.PIPE).stdout
        with pytest.raises(ValueError, match=message):
            native.check_loop(tile_ir, words, abi)
        print("refused:", fault)


def test_two_factors_with_another_number_of_products_are_no_loop(tmp_path):
    tile_ir = rectangle(2, 6, 22, gated=True)
    # The first chain ends one product early.
    last, seed = re.search(r'(%\d+) = "atlas_tile.mxu1_matmul"\(%\d+, %\d+, (%\d+)\).*\n.*splat', tile_ir).groups()
    tile_ir = re.sub(rf"    {last} = .*\n", "", tile_ir).replace(f"({last},", f"({seed},")
    virtual, abi = lower(tmp_path, tile_ir)
    assert "loop" not in abi
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)


@pytest.mark.parametrize("up", [0, 23])
def test_the_check_of_a_loop_sees_its_packs_also_where_they_flush_most_results(tmp_path, up):
    tile_ir = rectangle(2, 7, 24, bias=True, codes=[code + up for code in CODES])
    virtual, abi = lower(tmp_path, tile_ir)
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    pack = r'(virtual_pack_fp8"\()(%\w+)(\)[^\n]*scale_code = )(\d+)'
    (_, line, *_), *_ = re.findall(pack, virtual)
    exponent = re.sub(pack, lambda m: m[1] + m[2] + m[3] + str(int(m[4]) + 1), virtual)
    second = re.sub(pack, lambda m, n=iter(range(99)): m[1] + (line if next(n) == 1 else m[2]) + m[3] + m[4], virtual)
    for wrong in (exponent, second):  # the second held line packs the tile of the first one
        assert wrong != virtual
        with pytest.raises(ValueError, match="differs from a replay of its placed tiles"):
            native.check_loop(tile_ir, image(tmp_path, wrong), abi)


@pytest.mark.parametrize("code, options", [
    (250, {}), (98, {"bias": True}),  # at 98 a few codes are live, and most clamp
    (250, {"gated": True, "tail": SILU}), (20, {"gated": True, "tail": SILU}),
])
def test_a_loop_whose_packs_flush_or_clamp_a_result_is_refused(tmp_path, code, options):
    tile_ir = rectangle(2, 8, 24, codes=(code,), **options)
    virtual, abi = lower(tmp_path, tile_ir)
    with pytest.raises(ValueError, match="no operands show whether the looped image packs its result 0 right"):
        native.check_loop(tile_ir, image(tmp_path, virtual), abi)


@pytest.mark.parametrize("both", [False, True])
def test_the_check_of_a_loop_sees_its_lanes_also_where_they_clamp_a_result(tmp_path, monkeypatch, both):
    # max(x - 1, -0) is one value for the usual small sums x, and only larger operands show which bias tile x has.
    monkeypatch.setattr(sys.modules[__name__], "SCALES", (0x3480, 0x3480, 0x3B80))
    tile_ir = rectangle(2, 9, 13, bias="tile", tail=(("sub", 0, 0x3F80), ("max", 1, 0x8000)))
    virtual, abi = lower(tmp_path, tile_ir)
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    # The second chain of column 0 adds the tile of column 1, which adds its own twice or, with BOTH, that of column 0.
    parts = re.split(r'("atlas_tile.bias"\(%\d+, )(%\d+)', tile_ir)
    assert parts[2] == parts[5] != parts[8] == parts[11]
    parts[5] = parts[8]
    if both:
        parts[11] = parts[2]
    wrong, same = lower(tmp_path, "".join(parts))
    assert same == abi and wrong != virtual
    with pytest.raises(ValueError, match="differs from a replay of its placed tiles"):
        native.check_loop(tile_ir, image(tmp_path, wrong), abi)


@pytest.mark.parametrize("scale, options, right, wrong", [
    # A sum below 1, so max(sum, 1) times a tile of the chain's own is that tile, whichever bias it adds.
    (0x3480, {"bias": "tile", "tail": (("max", 0, 0x3F80), ("mul", 1, "port"))}, "%143) :", "%144) :"),
    # A sum far above 1, so its clamp to [-1, 1] is its sign, also with twice the scale.
    (0x4580, {"tail": (("min", 0, 0x3F80), ("max", 1, 0xBF80))}, "bits = 17792 ", "bits = 17920 "),
    # SiLU needs its bound of -88 only where a sum passes some 300, which products that cancel each other do not reach.
    (0x3780, {"tail": SILU}, "bits = 49840 ", "bits = 65407 "),
])
def test_the_check_of_a_loop_sees_a_fault_that_the_usual_operands_hide(tmp_path, monkeypatch, scale, options, right, wrong):
    monkeypatch.setattr(sys.modules[__name__], "SCALES", (scale,) * 3)
    tile_ir = rectangle(2, 9, 13, **options)
    virtual, abi = lower(tmp_path, tile_ir)
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    other = tile_ir.replace(right, wrong, 1)
    assert other != tile_ir and native.replay_tiles(other)[1] == native.replay_tiles(tile_ir)[1]
    virtual, abi = lower(tmp_path, other)
    assert "loop" in abi
    with pytest.raises(ValueError, match="differs from a replay of its placed tiles"):
        native.check_loop(tile_ir, image(tmp_path, virtual), abi)


def test_the_largest_sums_of_a_loop_spread_over_three_octaves():
    """The exponent of an exponential without its bound wraps, so only the sums in some ranges show that the bound is missing."""
    import numpy as np

    _, tiles = native.replay_tiles(rectangle(1, 2, 64), 16)
    for tile in tiles:
        sums = abs((np.frombuffer(tile, np.uint16).astype(np.uint32) << 16).view(np.float32))
        assert set(range(-12, 0)) <= set(np.floor(4 * np.log2(sums / sums.max())).astype(int).tolist())


def test_a_loop_whose_lanes_hide_a_result_is_refused(tmp_path):
    tile_ir = rectangle(2, 9, 13, tail=(("max", 0, 0x7F00),))  # 2^127 is above every operand
    virtual, abi = lower(tmp_path, tile_ir)
    with pytest.raises(ValueError, match="no operands show whether the looped image computes its result 0 right") as error:
        native.check_loop(tile_ir, image(tmp_path, virtual), abi)
    assert TOO_LARGE.search(str(error.value))  # so the planner cuts the image again


@pytest.mark.parametrize("row, message", [
    (lambda loop: BASE + 16, "row address must be a proven 32-byte-aligned selected-memory address"),
    (lambda loop: loop["output_base"], "indexed input overlaps the declared output buffer"),
])
def test_a_row_address_outside_the_inputs_is_refused(tmp_path, row, message):
    virtual, abi = lower(tmp_path, rectangle(2, 7, 30, bias=True))
    first = f"arith.constant {BASE - (1 << 32)} : i32\n"
    assert virtual.count(first) == 1
    wrong = f"arith.constant {row(abi['loop']) - (1 << 32)} : i32\n"
    (tmp_path / "loop.mlir").write_text(virtual.replace(first, wrong))
    refused = subprocess.run([bin_dir(ROOT) / "atlas-opt", "loop.mlir", "--atlas-compile"], cwd=tmp_path,
                             capture_output=True, text=True)
    # Such an address is a fault, so the planner does not cut the image again.
    assert refused.returncode and message in refused.stderr and not TOO_LARGE.search(refused.stderr)


@pytest.mark.parametrize("bias, own, other", [
    (True, 276, 275), ("tile", 276, 275),  # the last round has a scale of others and two biases
    (True, 270, 271),  # the first round has two rows, and the others of its scale have one
])
def test_a_round_whose_ports_have_other_distances_has_its_own_ending(tmp_path, bias, own, other):
    # The second chain of a column reads the bias of the column beside its own.
    head, _, rest = rectangle(2, 7, 30, bias=bias).rpartition(f"%{own}")
    tile_ir = f"{head}%{other}{rest}"
    virtual, abi = lower(tmp_path, tile_ir)
    assert abi["loop"]["rounds"] == 7 and virtual.count('"atlas.virtual_dma_store_bf16"') == 2 * 4
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)


def test_a_loop_without_registers_for_the_addresses_is_cut_again(tmp_path):
    # A round passes 6 rows and a tile, and its packs need registers too. The planner takes the packs out first.
    options = {"bias": "rows", "tail": (("add", 0, "port"),)}
    virtual, abi = lower(tmp_path, rectangle(6, 7, 10, pack=121, **options))
    (tmp_path / "loop.mlir").write_text(virtual)
    refused = subprocess.run([bin_dir(ROOT) / "atlas-opt", "loop.mlir", "--atlas-compile=mxu-pack-relayout=false"],
                             cwd=tmp_path, capture_output=True, text=True)
    assert "loop" in abi and refused.returncode and "budget=working-registers" in TOO_LARGE.search(refused.stderr)[0]
    tile_ir = rectangle(6, 7, 10, **options)
    virtual, abi = lower(tmp_path, tile_ir)
    assert "loop" in abi
    native.check_loop(tile_ir, image(tmp_path, virtual), abi)


@pytest.mark.parametrize("steps", [30, 31, 32])
def test_a_loop_whose_rounds_state_a_bias_tile_can_move(tmp_path, steps):
    # With 30 or 31 steps the FP8 tiles end between two multiples of 4 KiB, and 7 rounds have an odd number of bias tiles.
    virtual, abi = lower(tmp_path, rectangle(2, 7, steps, bias="tile"))
    abi["geometry"] = {"input_base": min(port_addresses(abi))}
    assert _can_move("loop", SimpleNamespace(code=image(tmp_path, virtual), abi=abi), design()) is not None


def test_the_results_of_a_loop_wait_as_one_range_for_the_next_loop(tmp_path):
    # The second product adds each result of the first one, from a port of its own.
    images = {}
    for name, options in (("first", {}), ("second", {"bias": "residual"})):
        virtual, abi = lower(tmp_path, rectangle(2, 3, 30, **options))
        abi["geometry"] = {"input_base": min(port_addresses(abi))}
        images[name] = SimpleNamespace(code=image(tmp_path, virtual), abi=abi), None
    tiles, results = ", ".join([F8] * 150), ", ".join([BF16] * 6)
    ports, sums = (", ".join(f"%{name}#{i}" for i in range(count)) for name, count in (("p", 150), ("r", 6)))
    _, *calls, _ = ir.entry_function(ir.parse(f"""func.func @forward() -> ({results}) {{
  %p:150 = "builtin.unrealized_conversion_cast"() : () -> ({tiles})
  %r:6 = func.call @first({ports}) : ({tiles}) -> ({results})
  %s:6 = func.call @second({ports}, {sums}) : ({tiles}, {results}) -> ({results})
  func.return {sums.replace("r", "s")} : {results}
}}""")).body.block.ops
    kept = _keep([calls], images, {name: _can_move(name, loop, design()) for name, (loop, _) in images.items()})
    assert set(kept) == set(calls[0].results) and max(kept.values()) - min(kept.values()) == 5 * 2048


def test_no_result_stays_in_dram_beside_one_that_has_to(tmp_path):
    # The second launch packs the rows of %b, so the host carries %b there in another layout, and %a can wait in VMEM.
    images = {}
    for name, operation, result in (("relu", "relu", BF16), ("pack", "pack_fp8", F8)):
        (tmp_path / name).mkdir()
        virtual, abi = lower(tmp_path / name, f"""func.func @forward(%x: {BF16}) -> {result} {{
  %0 = "atlas_tile.{operation}"(%x) {"{scale_code = 127 : i32, dense_rows}" if name == "pack" else ""} : ({BF16}) -> {result}
  func.return %0 : {result}
}}""")
        abi["geometry"] = {"input_base": min(port_addresses(abi))}
        images[name] = SimpleNamespace(code=image(tmp_path / name, virtual), abi=abi), None
    *calls, _ = ir.entry_function(ir.parse(f"""func.func @forward(%x: {BF16}, %y: {BF16}) -> ({BF16}, {F8}) {{
  %a = func.call @relu(%x) : ({BF16}) -> {BF16}
  %b = func.call @relu(%y) : ({BF16}) -> {BF16}
  %c = func.call @relu(%a) : ({BF16}) -> {BF16}
  %d = func.call @pack(%b) : ({BF16}) -> {F8}
  func.return %c, %d : {BF16}, {F8}
}}""")).body.block.ops
    moves = {name: _can_move(name, tile, design()) for name, (tile, _) in images.items()}
    assert [*_keep([calls[:2], calls[2:]], images, moves)] == [*calls[0].results]


def test_a_launch_moves_both_halves_of_each_bias_row(tmp_path):
    tile_ir = rectangle(2, 6, 30, bias=True)
    virtual, abi = lower(tmp_path, tile_ir)
    abi["geometry"] = {"input_base": min(port_addresses(abi))}
    code = image(tmp_path, virtual)
    # Each of the 6 rows takes the place two slots on, since a LUI without an ADDI states every other place.
    rows = [port["address"] for port in abi["inputs"] if port["layout"] == "bf16_row"]
    places = dict(zip(rows, rows[2:] + rows[:2], strict=True))
    addresses = [places.get(address, address) for address in port_addresses(abi)]
    moved = join_images([("loop", code, abi)], [addresses], design())
    ports = [{**port, "address": places.get(port["address"], port["address"])} for port in abi["inputs"]]
    native.check_loop(tile_ir, moved, {**abi, "inputs": ports})
    # The words set the place of a row, and an ADDI makes that of its second half. The last one is in the last ending.
    modes = design().isa["instructions"]
    words = [word for word, in struct.iter_unpack("<I", moved)]
    at, row = [(at, row) for at, word in enumerate(words) for name, row in [isa.decode(modes, word)]
               if name == "ADDI" and row["immediate"] == 32 and row["rs1"] not in (0, row["rd"])][-1]
    words[at] = isa.encode(modes, "ADDI", {**row, "immediate": 0})
    for wrong, own in ((moved, abi), (struct.pack(f"<{len(words)}I", *words), {**abi, "inputs": ports})):
        with pytest.raises(ValueError, match="differs from a replay of its placed tiles"):
            native.check_loop(tile_ir, wrong, own)


def test_a_replay_refuses_a_tile_that_it_does_not_know():
    tile_ir = rectangle(1, 1, 2, tail=(("exp", 0),)).replace("atlas_tile.unary", "atlas_tile.reduce")
    with pytest.raises(ValueError, match="no replay of atlas_tile.reduce"):
        native.replay_tiles(tile_ir)


@pytest.mark.parametrize("shape, options", [
    ((1, 1, 65), {"bias": True}),
    ((1, 1, 65), {"bias": True, "relu": True}),
    ((2, 3, 30), {"bias": True}),
    ((2, 3, 30), {"bias": "tile"}),
    ((2, 3, 30), {"bias": "residual"}),
    ((2, 3, 30), {}),
    ((2, 3, 30), {"tail": SILU}),
])
def test_the_random_operands_tell_every_exchange_of_two_k_steps(shape, options):
    # A bias far above its scaled sum would round the sum away and hide the order of K.
    steps = list(range(shape[2]))
    _, right = native.replay_tiles(rectangle(*shape, **options))
    for k in steps[:-1]:
        order = [*steps[:k], k + 1, k, *steps[k + 2:]]
        operands, wrong = native.replay_tiles(rectangle(*shape, **options, order=order))
        assert wrong != right, f"K steps {k} and {k + 1}"


def frame(ports):
    abi = {"schema": "atlas.oot.tile-abi.v1", "outputs": [
        {"index": 0, "address": 0x90000000 + 8192, "bytes": 2048, "dtype": "bf16", "layout": "bf16_column_halves"}],
        "inputs": [{"index": i, "address": address, "bytes": size, "dtype": "bf16" if size == 2048 else "fp8_e4m3fn",
                    "layout": "bf16_column_halves" if size == 2048 else "row_major"}
                   for i, (address, size) in enumerate(ports)]}
    return check_compiled_tile._frame(abi, [bytes(size) for _, size in ports], [bytes(2048)])


def test_frame_takes_fp8_ports_at_their_own_size():
    base = 0x90000000
    # Two FP8 tiles share one BF16 slot, with no guard between them. A guard fills any other gap up to the next port.
    _, _, guards = frame([(base, 1024), (base + 1024, 1024), (base + 2048, 1024), (base + 4096, 2048)])
    assert [(at - base, len(data)) for at, data in guards] == [(3072, 1024), (6144, 2048), (10240, 32)]
    _, _, guards = frame([(base + 2048, 2048), (base + 6144, 2048)])  # the first port ends at a multiple of 4,096
    assert [(at - base, len(data)) for at, data in guards] == [(4096, 2048), (10240, 32)]
    with pytest.raises(ValueError, match="overlap"):
        frame([(base, 2048), (base + 1024, 1024)])  # an FP8 port inside a BF16 tile
    with pytest.raises(ValueError, match="byte extent or device slot"):
        frame([(base + 1024, 2048)])  # a BF16 tile starts a slot
    with pytest.raises(ValueError, match="aperture"):
        frame([(base - 1024, 1024)])
