"""Link Atlas group images with compiled host regions, as Merlin tutorial 08 does.

By default the placed dispatches are cut into images that fit the frame
declared in the Atlas spec, keep their BF16 rows in the native compiler's input
window, and hold no more tiles than it can spill. Only that compiler knows how many
words an image takes, so an image that it finds too large is cut in two and compiled again.
A caller can pass its own selection.
Calls move where neighbouring chains can share operand tiles, and placed.mlir keeps the program in the order of its
images.
Merlin checks either one. Each host span is compiled twice. The RV64
object from this repository's host profile is the deployed build. Merlin's
native loader builds the verification library.
"""

from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import cache
from itertools import accumulate, chain, count, islice, zip_longest
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from weakref import WeakKeyDictionary

import numpy as np
from merlin.common.digest import sha256_file, sha256_text, write_pretty_json
from merlin.common.placed_ir import PLACEMENT
from merlin.compiler.frontend import ir
from merlin.compiler.normalize.canonical import PURE_DIALECTS
from merlin.compiler.placement.outlined import dispatches
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import verify_image_graph
from merlin.runtime.device_image import link_runtime_calls, load_image
from merlin.runtime.host_phase import HostProfile
from merlin.verification import native
from merlin.verification.reference import storage_dtype
from xdsl.dialects import func
from xdsl.dialects.builtin import StringAttr, TensorType, UnitAttr, bf16
from xdsl.ir import Operation

from atlas_mlir_native.authored_host import (compile_static_host, constant_results, joined_rows, keep_roundings, source_rows,
                                             turned_rows, without_zero_rows)
from atlas_mlir_native.launch_link import keeps_gathers, only_launched, symbol as call_symbol
from atlas_mlir_native.soc import SOC
from atlas_mlir_native.virtual_gather import can_pack, window_copy
from .deployment_link import _parallel, step_workers, worker_pool
from .toolchain import bin_dir, data_root

ROOT = data_root()
# The code that ends the line of a refusal of the OOT compiler that smaller images can avoid (`atlasLimit` in its C++).
CAPACITY_ERROR = "Atlas capacity error: "
TOO_LARGE = re.compile(r"\(budget=[\w.-]+, limit=\d+, used=\d+(, requested=\d+)?\)$", re.MULTILINE)
# The most held lines that a loop is planned with. It is fitted to the 256 spills of the native compiler. It and the bounds
# of `_held` only save compiles: an image that the compiler refuses is cut again.
# LOOP_CALLS bounds the calls of a loop, since its compile runs it three times or more.
HELD_LINES, LOOP_CALLS = 12, 80000
# What an instruction word costs in port bytes. On the board the host loads a word in about 80 cycles, and Atlas loads a
# byte in about 9.5.
WORD_BYTES = 8
# On the function of a placed pack whose tile the host writes as dense rows. `tools/compile.py` reads it.
DENSE_ROWS = "atlas.dense_rows"


class CapacityError(ValueError):
    """The selected work exceeds the capacity of an Atlas image."""


def capacity_reason(text):
    """Merlin keeps the last two lines containing 'error'. Only the compiler's final verdict can request a cut."""
    if not text.startswith("exit 1: "):
        return None
    last = text.removeprefix("exit 1: ").rsplit(" | ", 1)[-1]
    return last if last.startswith(CAPACITY_ERROR) and TOO_LARGE.search(last) else None


def image_capacity(design, onchip=False):
    """The design's image capacity and separate port types, and what the native compiler has for rows and spilled tiles."""
    programming = design.software["programming"]
    capacity = programming["image_capacity"]
    abi = json.loads(subprocess.check_output([bin_dir() / "atlas-emit", "--tile-abi"], text=True))
    if any(capacity[key] != abi[key] for key in ("frame_bytes", "frame_guard_bytes")):
        raise ValueError("the design and the native compiler disagree on the frame of an image or on its guard")
    if onchip:  # No frame may cross a multiple of its largest size, and the data window can start inside such a span.
        span = capacity["frame_bytes"]
        capacity = {**capacity, "frame_bytes": span - SOC.memory_region("atlas_data").base % span, "imem_bytes": 0}
        loop = {"loop_spill_bytes": abi["spill_window_bytes"], "loop_frame_bytes": capacity["frame_bytes"]}
    else:  # A loop in DDR also holds tiles in VMEM banks 3 to 5, and its ports only have to end below 4 GiB.
        loop = {"loop_spill_bytes": abi["loop_spill_window_bytes"],
                "loop_frame_bytes": (1 << 32) - abi["tile_input_base"]}
    return {**capacity, "row_input_slots": abi["input_window_bytes"] // capacity["slot_bytes"],
            "pack_input_slots": abi["pack_input_window_bytes"] // capacity["slot_bytes"],
            "tile_bytes": abi["register_bytes"], "spill_bytes": abi["spill_window_bytes"],
            "held_bytes": abi["register_bytes"] * abi["fp8_register_count"],
            # An estimate of the planner and no limit of the compiler, whose timing check shares its work among all blocks.
            "block_words": math.isqrt(abi["max_work"]),
            "separate_port_types": programming["separate_port_types"], **loop}


def _slots(types, capacity):
    # Each port takes whole slots, and an FP8 port reserves the slot of a BF16 tile.
    return sum(-(-math.prod(t.get_shape()) * max(t.element_type.bitwidth, 16) // 8 // capacity["slot_bytes"])
               for t in types)


def _bytes(values):
    types = [v.type for v in values if isinstance(v.type, TensorType)]
    return sum(math.prod(t.get_shape()) * getattr(t.element_type, "bitwidth", 64) // 8 for t in types)


def _holds(rows, capacity):
    """Estimate whether the compiler can hold every tile that a later call of the image reads.

    It spills the tiles that live longest until the others fit the registers, so the longest ones that fill its spill
    window have to be enough. This counts FP8 and BF16 tiles in one pool and shares no spill slot, so the compiler can
    still refuse an image that passes, or take one that does not.
    """
    first, last = {}, {}
    for n, row in enumerate(rows):
        for value in chain(row.call.operands, row.call.results):
            first.setdefault(value, n)
            last[value] = n
    spilled, held = 0, Counter()
    for value in sorted(first, key=lambda v: first[v] - last[v]):
        size = -(-_bytes([value]) // capacity["tile_bytes"]) * capacity["tile_bytes"]
        spilled += size
        if spilled > capacity["spill_bytes"]:
            held[first[value]] += size
            held[last[value]] -= size
    return max(accumulate(held[n] for n in range(len(rows))), default=0) <= capacity["held_bytes"]


def _placeable(program, rows, capacity):
    """Whether the ports of an image fit its frame, and its BF16 rows the input window of the compiler."""
    inputs, outputs = program.image_ports(rows)
    frame = _slots((v.type for v in (*inputs, *outputs)), capacity) * capacity["slot_bytes"] + capacity["frame_guard_bytes"]
    # Tiles load through DMA staging. Only a BF16 row stays in the input window, which the PACK scratch splits.
    window = capacity["pack_input_slots" if any(row.mapping == "pack_fp8" for row in rows) else "row_input_slots"]
    return frame <= capacity["frame_bytes"] and not any(len(v.type.get_shape()) == 1 for v in inputs[window:])


def _fits(program, rows, capacity):
    # An exponent image needs no check of its words. A tile and a chain take a port each, and a frame holds 511 ports, so
    # 255 chains of one tile have the most words, 30,357 of 32,768. The compiler still refuses any image that is too long.
    return _placeable(program, rows, capacity) and _holds(rows, capacity)


def _exponent_words(rows):
    """An estimate of the words of an image that makes or reads exponents, or 0 for any other image."""
    kind, calls = rows[0].mapping, len(rows)
    if kind == "peak_exponent":
        return 13 + 21 * calls + 98 * sum(len(row.call.operands) == 1 for row in rows)
    # These are within 8 percent of the compiled words, for packs on 57 shapes of up to 460 calls.
    ports, scales = len({v for row in rows for v in row.call.operands}), len({row.call.operands[-1] for row in rows})
    return {"power_of_two": 27 * ports + 79 * calls,
            "pack_scaled": 170 + 10 * ports + 20 * scales + 39 * calls}.get(kind, 0)


def _largest(fits, size, most):
    """The largest size up to most that fits, or 0, given that whatever holds a size that does not fit does not fit.

    The search doubles its steps from a likely size and then halves.
    """
    low, high, step = 0, most + 1, 1
    while high - low > 1:
        size = min(max(size, low + 1), high - 1)
        if fits(size):
            low = size
        else:
            high = size
        if high > most:
            size = low + step
        elif not low:
            size = high - step
        else:
            size = (low + high) // 2
        step *= 2
    return low


def _sinks(rows):
    """The ends of the chains, whose results no other row reads."""
    calls = {row.call for row in rows}
    return [i + 1 for i, row in enumerate(rows)
            if not any(use.operation in calls for v in row.call.results for use in v.uses)]


def _chains(rows):
    """The MXU1 chains that open a run, one after the other behind their packs. The last one ends the product.

    A chain is what the native loop takes: products, then immediate scales, biases, and ReLU, each reading alone
    what the one before it made, a bias as either operand of its sum. Any other binary lane ends the chains.
    """
    chains, ends = [], {}
    for index, row in enumerate(rows):
        operands = row.call.operands
        if row.mapping == "pack_fp8" and not chains:
            continue
        if row.mapping == "mxu1_matmul" and len(operands) == 2:
            chain = {"first": index, "row": (), "column": (), "tail": (), "finish": (),
                     "gate": None, "hands": False}
            chains.append(chain)
        else:
            takes = row.mapping == "relu" or row.mapping == "bias" and len(operands) == 2 or (
                row.mapping == "scale" and len(operands) == 1 and _lane(row).immediate_bits is not None)
            # A bias adds to its chain as either operand of the sum, and the other one can come from an earlier chain.
            second = row.mapping == "bias" and len(operands) == 2 and ends.get(operands[0]) not in chains[-1:]
            value = operands[2 if row.mapping == "mxu1_matmul" else second]
            follows = (row.mapping == "mxu1_matmul" or takes) and value.has_one_use()
            chain = ends.pop(value, None) if follows else None
            if chain is None or chain is not chains[-1]:
                break
        if row.mapping == "mxu1_matmul":
            chain["row"], chain["column"] = (*chain["row"], operands[0]), (*chain["column"], operands[1])
        else:
            # A lane names the values of its chain by their place in it, as in `_tails`. A sum with a row is no lane.
            lane, place = _lane(row) if row.is_elementwise else None, len(chain["finish"])
            chain["finish"] = (*chain["finish"], (row.mapping, lane, *(place if v is value else v for v in operands)))
        chain["end"] = index + 1
        ends[row.call.results[0]] = chain
    return chains


def _tails(rows, chains):
    """The lanes behind the chains of an image, for each chain, or None if a loop cannot run them at its end.

    A lane reads values of one chain, immediates, and tiles from outside the image, on whole BF16 tiles. A pack joins
    only from 16 below to 22 above its chain's scale, and live layers of real exports have 0 to 20. Far from that every
    code is zero or clamped, as behind a layer that stayed dead in calibration, and the check of the loop sees no fault.

    One product may read values of two chains, as a gated layer has it. The earlier chain hands its value over, which the
    later one names -1, and nothing else of it leaves. No scale tells the size of that product, so a pack behind it joins,
    and the check of the loop refuses the one that it cannot see.
    """
    inside = {row.call for row in rows}
    calls = {row.call: line for line, chain in enumerate(chains) for row in rows[chain["first"]:chain["end"]]}
    # Values of a chain are named by their place in it, so that equal ends compare equal, also where one is all tail.
    tails, place = [()] * len(chains), {rows[c["end"] - 1].call.results[0]: len(c["finish"]) for c in chains}
    for row in rows[chains[-1]["end"]:]:
        operands = row.call.operands
        lines = {calls[v.owner] if v in place else None for v in operands if v in place or v.owner in inside}
        if not _is_lane(row) or len(lines) not in (1, 2) or None in lines:
            return None
        first, line = min(lines), max(lines)
        calls[row.call], names = line, [place.get(v, v) for v in operands]
        if first != line:
            at = [calls[v.owner] for v in operands].index(first)
            if row.mapping != "scale" or any(chains[n]["hands"] or chains[n]["gate"] for n in lines):
                return None
            chains[first]["hands"], chains[line]["gate"], names[at] = True, chains[first], -1
        if row.mapping == "pack_fp8" and not chains[line]["gate"]:
            # The first immediate scale is the chain's own. Later ones are constants of an activation.
            scale = next((lane.immediate_bits for name, lane, *_ in (*chains[line]["finish"], *tails[line])
                          if name == "scale" and lane.immediate_bits is not None), 0x3F80)
            if not -16 <= _lane(row).scale_code - (scale >> 7 & 0xFF) <= 22:
                return None
        tails[line] += (row.mapping, _lane(row), *names),
        place[row.call.results[0]] = len(chains[line]["finish"]) + len(tails[line])
    return tails


_LANES = WeakKeyDictionary()


def _lane(row):
    """What an elementwise call computes. Reading it from its function takes milliseconds, and every plan asks again."""
    if row.function not in _LANES:
        _LANES[row.function] = row.elementwise()
    return _LANES[row.function]


def _is_lane(row):
    """Whether a loop can run a call behind a chain, as a lane from BF16 tiles to one or as a pack, and not a transpose,
    an exponent, or a sum of rows."""
    return row.mapping == "pack_fp8" or (
        row.is_elementwise and all(v.type.element_type == bf16 for v in (*row.call.operands, *row.call.results))
        and not _lane(row).operation.startswith("row_"))


def _products(rows):
    """Cut a run where a product of MXU1 chains begins, behind its packs, and where it ends."""
    first, made = 0, {row.call for row in rows}
    while first < len(rows):
        start = next((i for i in range(first, len(rows))
                      if rows[i].mapping == "mxu1_matmul" and len(rows[i].call.operands) == 2), None)
        if start is None:
            break
        # A pack halves its tile, so one whose input this run makes stays with what makes it.
        while (start > first and rows[start - 1].mapping == "pack_fp8"
               and rows[start - 1].call.operands[0].owner not in made):
            start -= 1
        if start > first:
            yield first, start, None
        chains = _chains(rows[start:])
        first = start + chains[-1]["end"]
        yield start, first, chains
    if first < len(rows):
        yield first, len(rows), None


def _rectangle(chains):
    """Whether every row of these chains meets every column once, with the same K steps, and no tile stands in two
    places."""
    lines = {c["row"] for c in chains}, {c["column"] for c in chains}
    tiles = [v for side in lines for line in side for v in line]
    return (len({(c["row"], c["column"]) for c in chains}) == len(chains) == len(lines[0]) * len(lines[1])
            and len({len(c["row"]) for c in chains}) == 1 and len(set(tiles)) == len(tiles))


def _held(program, rows, chains, capacity):
    """Whether the native loop holds a rectangle as the image of these rows.

    Its tiles and biases come from outside the image, or from a pack in it that alone reads its input. Its results
    are the only values that leave. The smaller operand fits the VMEM slots with a partial and a bias for each held
    line (native code loads the other one into slots too if K more fit, and tile by tile if not), the bias rows fit
    the indexed input window, every port fits the frame of a loop at its own size, and the words fit the instruction
    memory, where a launch joins images.
    """
    inside = {row.call: row.mapping == "pack_fp8" and row.call.operands[0].has_one_use() for row in rows}
    lines = {side: len({c[side] for c in chains}) for side in ("row", "column")}
    side = min(lines, key=lines.get)
    held, steps = lines[side], len(chains[0]["row"])
    along = "column" if side == "row" else "row"
    pairs = [(c["gate"], c) for c in chains if c["gate"]]
    inputs, outputs = program.image_ports(rows)
    biases = sum(len(v.type.get_shape()) == 1 for v in inputs)
    packed = any(row.mapping == "pack_fp8" for row in rows)
    # An FP8 tile takes 1 KiB. A BF16 tile and a bias row take a slot each, and each range may start a new slot. A
    # result counts as two, though it takes one.
    tiles = sum(v.type.element_type.bitwidth == 8 for v in inputs)
    slots = len(inputs) - tiles + tiles // 2 + 2 + 2 * len(outputs)
    return (all(inside.get(v.owner, True) for c in chains for v in c["row"])
            and len({v.owner in inside for c in chains for v in c["row"]}) == 1
            and not any(v.owner in inside for c in chains for v in (*c["column"], *_read([c])))
            and len(outputs) == len(chains) - len(pairs) and all(gate[side] == c[side] for gate, c in pairs)
            and held * len({(gate[along], c[along]) for gate, c in pairs}) == len(pairs)
            and held <= HELD_LINES
            and held * (steps + 5 + 2 * bool(pairs)) * capacity["tile_bytes"] <= capacity["loop_spill_bytes"]
            and (11 * held + 6) * steps <= capacity["block_words"] and len(rows) <= LOOP_CALLS
            and (not capacity["imem_bytes"] or 4 * _loop_words(rows, chains, capacity) <= capacity["imem_bytes"])
            and biases <= capacity["pack_input_slots" if packed else "row_input_slots"]
            and slots * capacity["slot_bytes"] + capacity["frame_guard_bytes"] <= capacity["loop_frame_bytes"]
            and (not packed or side == "row" or _packed_alike(rows, chains)))


def _packed_alike(rows, chains):
    """Whether each K step has one kind of pack in every row, since a loop that streams the rows loads them all alike."""
    kinds = {row.call: (row.elementwise(), DENSE_ROWS in row.function.attributes)
             for row in rows if row.mapping == "pack_fp8"}
    return len({tuple(kinds.get(v.owner) for v in c["row"]) for c in chains}) == 1


def _pack_words(rows, copied):
    """The words of the packs in these rows, COPIED for one with a copy loop after it and 41 fewer from dense rows."""
    return sum(copied - 41 * (DENSE_ROWS in row.function.attributes) for row in rows if row.mapping == "pack_fp8")


def _read(chains, lanes="finish"):
    """The tiles and rows that the lanes of these chains read from ports, each once."""
    return {v for c in chains for lane in c[lanes] for v in lane[2:] if not isinstance(v, int)}


def _beyond(chains, capacity):
    """Whether the ports of these chains exceed the indexed windows. The compiler writes a loop only then."""
    ports = {v for c in chains for v in (*c["row"], *c["column"])} | _read(chains)
    return max(len(ports), sum(not c["hands"] for c in chains)) > capacity["row_input_slots"]


def _ends(chains, capacity):
    """The chains that each end of a round finishes, and the side whose lines the loop holds.

    All rounds have one end where every held line keeps its lanes and what they read from round to round, as `layoutLoop`
    decides. Otherwise each round loads what its own end reads, and so it is in straight code.
    """
    lines = {side: len({c[side] for c in chains}) for side in ("row", "column")}
    side = min(lines, key=lines.get)
    if _beyond(chains, capacity) and len({(c[side], c["finish"]) for c in chains}) == lines[side]:
        return [list({c[side]: c for c in chains}.values())], side
    ends = defaultdict(list)
    for c in chains:
        ends[c["column" if side == "row" else "row"]].append(c)
    return list(ends.values()), side


def _shared(ends, chains, capacity):
    """One end of each kind, with how many addresses all its rounds pass to it, as `lowerLoop` shares them.

    Two ends are of one kind if they differ only in the ports that they read: a row for each row, and tiles at the same
    distances in the range of the loop, which has them in the order of the chains. Straight code shares no end.
    """
    if not _beyond(chains, capacity):
        return [(end, 0) for end in ends]
    is_row = lambda v: len(v.type.get_shape()) == 1  # noqa: E731
    ports = [v for c in chains for lane in c["finish"] for v in lane[2:] if not isinstance(v, int)]
    slot, kinds = {v: n for n, v in enumerate(dict.fromkeys(v for v in ports if not is_row(v)))}, {}
    for end in ends:
        rows, tiles = {}, []

        def place(v):
            if isinstance(v, int):
                return v
            if is_row(v):
                return "row", rows.setdefault(v, len(rows))
            tiles.append(slot[v])
            return "tile", tiles[-1] - tiles[0]

        kind = tuple((mapping, lane, *map(place, operands)) for c in end for mapping, lane, *operands in c["finish"])
        kinds.setdefault(kind, (end, []))[1].append((*rows, *tiles[:1]))
    return [(end, len(reads) * sum(len(set(read)) > 1 for read in zip(*reads))) for end, reads in kinds.values()]


def _reloads(chains, capacity):
    """The bytes that a loop loads again, since each of its ends loads what its lanes read."""
    if not _beyond(chains, capacity):
        return 0
    return sum(_bytes(_read(end)) for end in _ends(chains, capacity)[0]) - _bytes(_read(chains))


def _loop_words(rows, chains, capacity):
    """About the words that a loop takes, fitted to compiled loops: 23 for each K step of a held line, 50 for a pack, 8 for
    each round and 2 for each address that it passes. Each kind of end takes 20 and 12 for each held line, which end its
    chains, and 2 more for each lane behind a chain. Each tile that these lanes load takes 10. A held line that hands values
    over takes 2 to clear its slot, and 2 in each kind of end, which writes or reads it.

    A loop that streams the packed rows has one pack for each K step, and one that holds them has one for each tile.
    """
    ends, side = _ends(chains, capacity)
    held, steps = len({c[side] for c in chains}), len(chains[0]["row"])
    line = {v.owner for v in chains[0]["row"]}
    packs = rows[:chains[0]["first"]] if side == "row" else [row for row in rows if row.call in line]
    shared = _shared(ends, chains, capacity)
    return (100 + 23 * held * steps + _pack_words(packs, 50) + 8 * len(ends)
            + 2 * held * (1 + len(shared)) * any(c["hands"] for c in chains)
            + sum(20 + 12 * held + 2 * sum(len(c["tail"]) for c in end) + 10 * len(_read(end, "tail")) + 2 * passed
                  + 50 * sum(lane[0] == "pack_fp8" for c in end for lane in c["tail"])
                  for end, passed in shared))


def _looped(program, rows, capacity):
    """The chains of an image that is one rectangle which the native loop holds, or None.

    One held line shares no tile with another line, so the compiler takes straight code for it where that fits.
    """
    chains = _chains(rows)
    if not chains or (tails := _tails(rows, chains)) is None:
        return None
    for ended, tail in zip(chains, tails):
        ended["tail"], ended["finish"] = tail, ended["finish"] + tail
    if _rectangle(chains) and _held(program, rows, chains, capacity):
        if min(len({c[side] for c in chains}) for side in ("row", "column")) > 1 or not _fits(program, rows, capacity):
            return chains
    return None


def _image_cost(program, image, capacity):
    """An estimate of the words of one image, fitted to compiled images: 8 for a call, 7 for an input port, 14 for an
    output port, and 60 for a pack, `_loop_words` for a loop, or `_exponent_words`. With it the bytes that it moves."""
    rows = [program.dispatches[i] for i in image]
    inputs, outputs = program.image_ports(rows)
    moved = _bytes(inputs) + _bytes(outputs)
    if chains := _looped(program, rows, capacity):
        return _loop_words(rows, chains, capacity), moved + _reloads(chains, capacity)
    return (_exponent_words(rows) or _pack_words(rows, 60) + 8 * len(rows) + 7 * len(inputs) + 14 * len(outputs)), moved


def _launches(program, images, capacity, words=None):
    """An estimate of the launches that the images of one device run take.

    A launch ends where the next image no longer fits the instruction memory. The words of each image are counted here
    where the caller has not done it. A wrong estimate here costs a launch and never a result.
    """
    launches, room = 0, 0
    for words in words or [_image_cost(program, image, capacity)[0] for image in images]:
        if 4 * words > room:
            launches, room = launches + 1, capacity["imem_bytes"]
        room -= 4 * words
    return launches


def _with_tails(program, images, capacity):
    """Move the lanes that follow a loop into its image, behind its chains, where a loop with these tails holds them.

    The ports of a loop stand side by side in ranges. A tile that another image of the plan makes or reads can have a
    place in their launch already, so the lanes stay behind where an end of the loop would read one, as a bias too.
    A lane that reads two chains goes with the later one, one step behind what it reads of both.
    """
    rows = program.dispatches
    made = {rows[i].call for i in chain.from_iterable(images)}
    for n in range(len(images)):
        chains = _looped(program, [rows[i] for i in images[n]], capacity) if n < len(images) else None
        if not chains:
            continue
        owner = {rows[images[n][ended["end"] - 1]].call.results[0]: line for line, ended in enumerate(chains)}
        steps, lanes = [0] * len(chains), []
        for i in chain.from_iterable(images[n + 1:]):
            lines = {owner.get(v) for v in rows[i].call.operands if v.owner in made}
            if lines and None not in lines and len(lines) <= 1 + (rows[i].mapping == "scale") and _is_lane(rows[i]):
                line = owner[rows[i].call.results[0]] = max(lines)
                steps[line] = 1 + max(steps[read] for read in lines)
                lanes.append((steps[line], i))
        for length in range(max(steps), 0, -1):
            taken = {i for step, i in lanes if step <= length}
            image = [*images[n], *sorted(taken)]
            chains = _looped(program, [rows[i] for i in image], capacity)
            elsewhere = made - {rows[i].call for i in image}
            if not chains or any(op in elsewhere for v in _read(chains)
                                 for op in (v.owner, *(use.operation for use in v.uses))):
                continue
            left = [[i for i in later if i not in taken] for later in images[n + 1:]]
            images = [*images[:n], image, *filter(None, left)]
            break
    return images


def _loop_cuts(program, rows, chains, capacity):
    """Cut a product into rectangles for the native loop, or return None.

    One image takes the packs with the whole rectangle. Otherwise the packs get images of their own here, which
    `_with_packs` can join to the loops, and each further image takes the largest rectangle of following chains that the
    loop holds.
    """
    if _rectangle(chains) and _held(program, rows, chains, capacity):
        return [0, len(rows)]
    start = chains[0]["first"]
    cuts, first = list(_cuts(program, rows[:start], capacity)) if start else [0], 0
    while first < len(chains):
        best = None
        for last in range(first, len(chains)):
            group = chains[first:last + 1]
            if not _rectangle(group):
                continue
            if not _held(program, rows[group[0]["first"]:group[-1]["end"]], group, capacity):
                break
            best = last + 1
        if best is None:
            return None
        cuts.append(chains[best - 1]["end"])
        first = best
    return cuts


def _with_packs(program, images, capacity):
    """Let each loop make the packs that it reads, so that no code tile leaves another image for it. A loop takes all of
    them, or none where they would not leave it a loop, as with a pack that something else reads too."""
    rows, images, packs = program.dispatches, [*map(set, images)], defaultdict(list)
    place = {rows[i].call: n for n, image in enumerate(images) for i in image}
    for i in chain.from_iterable(images):
        if rows[i].mapping == "pack_fp8":
            for n in {place[use.operation] for use in rows[i].call.results[0].uses if use.operation in place}:
                packs[n].append(i)
    for n, made in packs.items():
        image = images[n].union(made)
        if _looped(program, [rows[i] for i in sorted(image)], capacity):
            for i in made:
                images[place[rows[i].call]].discard(i)
            images[n] = image
    return [sorted(image) for image in images if image]


def _cuts(program, rows, capacity):
    """Prefer complete chains and equal slices for binary reuse."""
    sinks, cuts, count = _sinks(rows), [0], 1
    while (first := cuts[-1]) < len(rows):
        for ends in [end for end in sinks if end > first], range(first + 1, len(rows) + 1):
            size = _largest(lambda n: _fits(program, rows[first:ends[n - 1]], capacity), count, len(ends))
            if size:
                break
        else:
            raise CapacityError(f"placed dispatch {rows[first].function.sym_name.data} exceeds image capacity, "
                                "so placement must split it")
        cuts.append(ends[size - 1])
        count = size

    # Equal slices can also reuse the same binary. Keep the greedy image count.
    width, tail = divmod(len(rows), len(cuts) - 1)
    if not tail and len(cuts) > 2:
        equal = range(0, len(rows) + 1, width)
        if all(b in sinks and _fits(program, rows[a:b], capacity) for a, b in zip(equal, equal[1:])):
            return equal
    return cuts


def _separate(row, capacity):
    """Whether a dispatch has a port of a type whose lanes the design gives images of their own."""
    signature = row.function.function_type
    return any(str(t.element_type) in capacity["separate_port_types"] for t in (*signature.inputs, *signature.outputs))


def _split(program, images, capacity):
    """Walk K outermost over blocks of chains where that moves fewer bytes and needs no more images.

    Neighbouring chains read the same operand tiles step by step, and an image that holds one whole chain makes the next
    image load them again. A split image holds some steps of many chains, so only their partials cross it. A producer
    such as a PACK runs with its first reader, and what a chain feeds runs with its last step. Inside an image each
    chain stays in one piece.
    """
    rows, run = program.dispatches, range(images[0][0], images[-1][-1] + 1)
    index = {rows[i].call: i for i in run}
    needs = {i: [index[v.owner] for v in rows[i].call.operands if v.owner in index] for i in run}
    feeds = {i: [index[use.operation] for v in rows[i].call.results for use in v.uses if use.operation in index]
             for i in run}
    chains = []
    for i in run:
        if i - 1 in needs[i] and all(v.has_one_use() for v in rows[i - 1].call.results):
            chains[-1].append(i)
        else:
            chains.append([i])
    reads = [{v for i in steps for v in rows[i].call.operands} for steps in chains]
    readers = Counter(chain.from_iterable(reads))
    chains = [steps for steps, values in zip(chains, reads)
              if len(steps) > 1 and any(readers[v] > 1 for v in values)]
    stepped = set(chain.from_iterable(chains))

    def traffic(image):
        return sum(map(_bytes, program.image_ports([rows[i] for i in image])))

    def split(width, best):
        done, units = set(), []
        steps = (step for n in range(0, len(chains), width) for step in zip_longest(*chains[n:n + width]))
        # Each dispatch also follows on its own, for what no chain needs or feeds.
        for step in chain(steps, zip(run)):
            unit, pending = [], [i for i in step if i is not None]
            while pending:
                if (i := pending.pop()) not in done:
                    done.add(i)
                    unit.append(i)
                    pending += needs[i]
            for i in unit:  # The unit grows here, so what a follower feeds joins too.
                ready = [j for j in dict.fromkeys(feeds[i])
                         if j not in stepped and j not in done and done.issuperset(needs[j])]
                done.update(ready)
                unit += ready
            if unit:
                units.append(unit)

        def image(first, size):
            return sorted(chain.from_iterable(units[first:first + size]))

        def fits(first, size):
            return _fits(program, [rows[i] for i in image(first, size)], capacity)

        # Neighbouring images hold about as many steps, so the search starts from the size of the last one.
        plan, moved, first, size = [], 0, 0, len(units) // len(images)
        while first < len(units):
            size = _largest(lambda n: fits(first, n), size, len(units) - first)
            if not size or len(plan) == len(images):
                return best
            plan.append(image(first, size))
            moved += traffic(plan[-1])
            if moved > best[0]:
                return best
            first += size
        return min(best, (moved, len(plan), plan), key=lambda choice: choice[:2])

    best = sum(map(traffic, images)), len(images), images
    for width in sorted({-(-len(chains) // n) for n in range(1, len(chains) + 1)}):
        best = split(width, best)
    return best[2]


def plan_images(program, capacity):
    """Pack adjacent dispatches up to each host or unit boundary.

    The program stays as it is. A split along K, or a loop that makes its own packs, can give an image dispatches that
    are not adjacent yet, and the images then list them in the order in which order_by_plan has to place their calls.
    """
    rows = program.dispatches
    selection = {}

    def images(start, cuts):
        return [range(start + a, start + b) for a, b in zip(cuts, cuts[1:])]

    @cache
    def straight(start, end):
        return _split(program, images(start, _cuts(program, rows[start:end], capacity)), capacity) if start < end else []

    @cache
    def counted(image):
        return _image_cost(program, image, capacity)

    def cost(plan):
        counts = [counted(tuple(image)) for image in plan]
        return (_launches(program, plan, capacity, [words for words, _ in counts]),
                sum(WORD_BYTES * words + moved for words, moved in counts))

    for first, end in _runs(rows, capacity):
        if rows[end - 1].is_move:  # A gather and any attached PACKs make one image.
            selection[tuple(range(first, end))] = f"atlas_image_{len(selection)}"
            continue
        # A product takes its loops where they need fewer launches than its straight-line images, or as many and a lower
        # sum of the bytes that move and WORD_BYTES for each instruction word. Loops are cut in the given order of the
        # calls. What stands between them shares tiles, so it is cut as one stretch. A product does not show which launches
        # it shares, so the run is also compared as straight-line images and with every loop. Each of these plans is also
        # compared with the packs in the loops that read them, and with the lanes that follow a loop in its image.
        plan, every, start, after = [], [], first, first
        for a, b, chains in _products(rows[first:end]):
            a, b = first + a, first + b
            if chains and (cuts := _loop_cuts(program, rows[a:b], chains, capacity)):
                loops = images(a, cuts)
                every += straight(after, a) + loops
                after = b
                if cost(loops) < cost(straight(a, b)):
                    plan += straight(start, a) + loops
                    start = b
        plans = [straight(first, end)]
        if every:
            plans += [plan + straight(start, end), every + straight(after, end)]
            plans += [_with_packs(program, choice, capacity) for choice in plans]
            plans += [_with_tails(program, choice, capacity) for choice in plans]
        best = min(plans, key=cost)
        for image in best:
            selection[tuple(image)] = f"atlas_image_{len(selection)}"
    return selection


def _convolution(row):
    return row.is_move and window_copy(row.block) is not None


def _runs(rows, capacity):
    """Yield the bounds of each run, whose calls stand side by side and can share an image."""
    def packs(row):  # for a gather, which takes them into its own image
        return row.mapping == "pack_fp8" and all(use.operation in moves for use in row.call.results[0].uses)

    first, moves = 0, {row.call for row in rows if _convolution(row)}
    for end, row in enumerate(rows, 1):
        if (end == len(rows) or rows[end].unit != row.unit or rows[end].call.prev_op is not row.call
                or row.is_move or rows[end].is_move and rows[end].call not in moves or packs(rows[end]) and not packs(row)
                or row.mapping != rows[end].mapping and (_separate(row, capacity) or _separate(rows[end], capacity))):
            yield first, end
            first = end


def split_gathers(source, design):
    """Count the gathers of a lowered program that link cannot give an image with every PACK of their codes.

    A flatten takes codes directly. A window can lose a PACK to an earlier device step or share it with another call.
    """
    capacity = image_capacity(design)
    rows = dispatches(_to_plan(source, capacity))
    images = [rows[first:end] for first, end in _runs(rows, capacity) if rows[end - 1].is_move]
    return sum(list(gather.call.operands) != [row.call.results[0] for row in packs]
               or not all(value.has_one_use() for value in gather.call.operands) for *packs, gather in images
               if _convolution(gather))


def order_by_kind(rows, capacity):
    """The order of the calls ROWS in which those that share no image with other calls split the program least.

    Between two host operations each call runs in the earliest round that its operands allow, and a round has calls of
    one kind, the ordinary ones or one mapping with images of its own. So a power of two does not stand between the
    product that it scales and the product's readers, and every call still comes after what it reads.
    """
    place, stretch, last = {}, 0, None
    for row in rows:
        stretch += row.call.prev_op is not last
        kind = row.mapping if _separate(row, capacity) else ""
        before = [place[v.owner] for v in row.call.operands if v.owner in place and place[v.owner][0] == stretch]
        place[row.call] = stretch, max((level + (kind != other) for _, level, other in before), default=0), kind
        if _convolution(row):  # The PACKs that only this gather reads wait for it.
            place |= {v.owner: place[row.call] for v in row.call.operands
                      if v.has_one_use() and v.owner in place and place[v.owner][0] == stretch}
        last = row.call
    return sorted(range(len(rows)), key=lambda i: place[rows[i].call])


def order_by_product(rows, capacity):
    """The order of the calls ROWS in which the chains of each product stand side by side, so that a loop can take them.

    In each run a call that follows a chain and is no chain waits until a chain comes that shares no row and no column
    with the product, or that needs it or a call that waits with it. So every call still comes after what it reads.
    """
    order = []
    for first, end in _runs(rows, capacity):
        waiting, held, product = [], set(), set()
        for a, b, chains in _products(rows[first:end]):
            a, b = first + a, first + b
            others = range(a, a + chains[0]["first"] if chains else b)
            waiting += others
            held.update(rows[i].call for i in others)
            for chained in chains or ():
                calls, lines = range(a + chained["first"], a + chained["end"]), {chained["row"], chained["column"]}
                if not product & lines or any(v.owner in held for i in calls for v in rows[i].call.operands):
                    order += waiting
                    waiting, held, product = [], set(), set()
                product |= lines
                order += calls
        order += waiting
    return order


def order_by_plan(module, plan):
    """Put the placed calls in the order of a plan. Each run of adjacent calls keeps its place between host operations."""
    calls = [row.call for row in dispatches(module)]
    order = [calls[i] for i in chain.from_iterable(plan)]
    after = [call.next_op for call in calls]
    for n in reversed(range(len(calls))):
        before = order[n + 1] if after[n] in calls[n + 1:n + 2] else after[n]
        order[n].detach()
        before.parent.insert_op_before(order[n], before)
    return order != calls


def _reads(module):
    """What each operation reads. An allocation or a scalar stands for its content, since host regions get copies of it."""
    def content(value):
        op = value.owner
        if (not isinstance(op, Operation) or ir.op_name(op) not in ("arith.constant", "tensor.empty", "tensor.splat")
                or ir.op_name(op) == "arith.constant" and isinstance(value.type, TensorType)):
            return value
        return op.name, value.type, dict(op.attributes), dict(op.properties), *map(content, op.operands)

    return {op: [content(value) for value in op.operands] for op in module.walk()}


@contextmanager
def _same_reads(module):
    """Refuse a step that moves the operations of a module and leaves one with other operands."""
    before = _reads(module)
    yield
    if any(before.get(op, reads) != reads for op, reads in _reads(module).items()):
        raise ValueError("an operation reads other values than in the lowered program")


def _ordered(program, plan, design):
    """The program with its calls in the order of a plan, and the images of the plan by their new places."""
    if list(chain.from_iterable(plan)) != list(range(len(program.dispatches))):
        # The program is replaced here, so its own module takes the order. The new program checks a copy of it.
        with _same_reads(program.module):
            order_by_plan(program.module, plan)
        program = PlacedProgram(program.module, design)
    place = count()
    return program, {tuple(islice(place, len(image))): symbol for image, symbol in plan.items()}


def _recut(program, selection, refused, capacity):
    """Cut each refused image in two at the chain end nearest its middle. A loop loses its packs first, and then the lanes
    behind its chains. One without them becomes straight-line images. These can list their dispatches in another order, as
    the images of plan_images do. A planned image of several dispatches is cut again for every counted budget, in at most 2N - R
    groups for N dispatches in R images."""
    groups = []
    for indices, symbol in sorted(selection.items()):
        if symbol not in refused:
            groups.append(indices)
            continue
        rows = [program.dispatches[i] for i in indices]
        if chains := _looped(program, rows, capacity):
            # The packs leave the loop first, since a loop without them holds fewer values at once.
            first, end = chains[0]["first"], chains[-1]["end"]
            if first:
                cuts = [*_cuts(program, rows[:first], capacity), len(rows)]
                groups += [indices[a:b] for a, b in zip(cuts, cuts[1:])]
                continue
            if end < len(rows):  # Then the lanes behind its chains do.
                cuts = [0, *(end + cut for cut in _cuts(program, rows[end:], capacity))]
                groups += [indices[a:b] for a, b in zip(cuts, cuts[1:])]
                continue
            cuts = _cuts(program, rows, capacity)
            images = [*map(tuple, _split(program, [indices[a:b] for a, b in zip(cuts, cuts[1:])], capacity))]
            if images != [indices]:
                groups += images
                continue
        middle = min(_sinks(rows)[:-1] or range(1, len(rows)), key=lambda end: abs(2 * end - len(rows)))
        for first, half in (0, rows[:middle]), (middle, rows[middle:]):
            # A cut can add ports, so each half is planned again.
            cuts = _cuts(program, half, capacity)
            groups += [indices[first + a:first + b] for a, b in zip(cuts, cuts[1:])]
    return {indices: f"atlas_image_{n}" for n, indices in enumerate(groups)}


def order_by_dependency(module):
    """Run each operation of the entry block in the earliest host or device step that its operands allow.

    Calls that wait for the same step become neighbours, so they can share images. An operation that is first read in
    a later step waits for its reader when that holds no more bytes, which compares the values that only it still reads
    with its results and with what the later step loads too. So the calls of a product tend to share a step, which loads
    its weights once. What the host makes from arguments and constants alone costs it nothing to put off.

    MXU1 calls that read the same row tiles in order are first put off together, so that a loop can take their chains
    whole, where keeping their inputs costs no more than the partials that this saves. A row tile counts once for all of
    them, and a weight from the arguments costs nothing to keep. Then each operation is weighed by itself.

    Every value stays the same, because a placed call or a pure operation depends only on the SSA values it reads, and
    each still runs after what it reads. A program with any other operation in its entry block keeps its order.
    """
    block = ir.entry_function(module).body.block
    *ops, end = block.ops
    placed = {op.sym_name.data: op.attributes[PLACEMENT].data.get("mapping") for op in module.ops
              if isinstance(op, func.FuncOp) and PLACEMENT in op.attributes}
    device = {op for op in ops if ir.op_name(op) == "func.call" and op.callee.string_value() in placed}
    products = {op: None for op in ops if op in device and placed[op.callee.string_value()] == StringAttr("mxu1_matmul")}
    if not all(op in device or _pure(op) for op in ops):
        return False

    # Host steps are even, and device steps are odd.
    step, reads, readers, free = {}, {}, defaultdict(list), set(block.args)
    for op in block.ops:
        reads[op] = {v for inner in op.walk() for v in inner.operands if v.owner is block or v.owner in step}
        for value in reads[op]:
            readers[value].append(op)
        first = max((step[v.owner] for v in reads[op] if v.owner is not block), default=0)
        step[op] = first + (first % 2 != (op in device))
        if op not in device and reads[op] <= free:
            free.update(op.results)
    step[end] = max(step.values())
    latest = {value: max(step[reader] for reader in users) for value, users in readers.items()}
    loads = Counter((value, step[op]) for op in device for value in reads[op])

    def wait(op, last):
        for value in reads[op]:
            latest[value] = max(latest[value], last)
            if op in device:
                loads[value, step[op]] -= 1
                loads[value, last] += 1
        step[op] = last

    # The product call that makes the partial of each other one, if nothing else reads it.
    before = {op: op.operands[2].owner for op in products
              if len(op.operands) == 3 and op.operands[2].owner in products and op.operands[2].has_one_use()}
    for first in sorted({step[op] for op in products}):  # What waits is weighed again with the step that it joins.
        early = defaultdict(list)
        for op, call in before.items():
            if step[call] == first < step[op]:
                part = [call]
                while step.get(call := before.get(call)) == first:
                    part.append(call)
                early[step[op], *(call.operands[0] for call in part)].append(part)
        for (last, *rows), parts in early.items():
            calls = {call for part in parts for call in part}
            weights = free.intersection(call.operands[1] for call in calls).difference(rows)
            inputs = {v for call in calls for v in reads[call] if v.owner not in calls} - weights
            if _bytes(v for v in inputs if latest[v] < last) <= _bytes(part[0].results[0] for part in parts):
                for call in calls:
                    wait(call, last)
    for op in reversed(ops):
        last = min((step[reader] for v in op.results for reader in readers[v]), default=0)
        last -= last % 2 != (op in device)
        if last > step[op]:
            held = [v for v in reads[op] if (op in device or v not in free) and latest[v] < last]
            # The calls of the later step load their operands. A call that waits for them shares those loads.
            shared = [v for v in reads[op] if op in device and step.get(v.owner, 0) < step[op] and loads[v, last]]
            if _bytes(held) <= _bytes(op.results) + _bytes(shared):
                wait(op, last)

    order = sorted(ops, key=step.__getitem__)
    if order == ops:
        return False
    for op in order:
        op.detach()
        block.insert_op_before(op, end)
    return True


def _pure(op):
    """Whether an operation only computes results from the tensors and scalars that it reads.

    A linalg operation on buffers writes memory and has no result.
    """
    return bool(op.results) and all(ir.op_name(inner).startswith(PURE_DIALECTS) for inner in op.walk())


def sink_allocations(module):
    """Give each host consumer of a tensor.empty or a constant fill its own copy in its host span.

    CSE can share one empty between operations that a placed dispatch separates.
    Left in place it becomes a host region of its own, or one region hands the
    uninitialized buffer to another as an extra port. A consumer that a placed
    call separates from the allocation gets a copy just before it. Contiguous
    host spans stay as they are.
    """
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    order = {op: n for n, op in enumerate(ops)}
    constants = {op for op in ops if ir.op_name(op) == "arith.constant"}
    placed = {op.sym_name.data for op in module.ops if isinstance(op, func.FuncOp) and PLACEMENT in op.attributes}

    def top(op):
        while op.parent_block() is not block:
            op = op.parent_op()
        return op

    cuts = {op for op in ops if ir.op_name(op) == "func.call" and op.callee.string_value() in placed}

    changed = False
    for empty in ops:
        if (ir.op_name(empty) not in ("tensor.empty", "tensor.splat") or not empty.results[0].uses
                or any(value.owner not in constants for value in empty.operands)):
            continue
        current, position = empty, order[empty] + 1
        hosts = {top(use.operation) for use in empty.results[0].uses} - cuts
        for user in sorted(hosts, key=order.__getitem__):
            if not cuts.isdisjoint(ops[position:order[user]]):
                copy = empty.clone()
                block.insert_op_before(copy, user)
                current.results[0].replace_uses_with_if(
                    copy.results[0], lambda use: top(use.operation) in hosts)
                current, changed = copy, True
            hosts.remove(user)
            position = order[user] + 1
        if not empty.results[0].uses:
            block.erase_op(empty)
    return changed


def pack_dense_rows(module):
    """Let each pack read dense rows where the host writes its tile and no other dispatch reads it.

    A pack of dense rows needs no copy loop after it. A tensor has one layout in a launch, so a tile that an image
    makes, or that another lane or a product reads too, keeps its column halves. So do the other PACKs of its convolution.
    """
    rows = {row.call: row for row in dispatches(module)}
    packs = {call for call, row in rows.items() if row.mapping == "pack_fp8"}
    dense = {call for call in packs if call.operands[0].owner not in rows
             and all(use.operation in packs or use.operation not in rows for use in call.operands[0].uses)}
    groups = [{v.owner for v in row.call.operands} for row in rows.values() if _convolution(row)]
    dense -= {call for group in groups if not group <= dense for call in group}
    for call in dense:
        rows[call].function.attributes[DENSE_ROWS] = UnitAttr()
    return bool(dense)


def localize_scalars(module):
    """Make a scalar constant again in each host region that reads it, since the host call ABI carries only tensors."""
    block = ir.entry_function(module).body.block
    region, constants, local = 0, {}, {}
    for top in list(block.ops):
        if ir.op_name(top) == "func.call":
            region += 1
        elif ir.op_name(top) == "arith.constant" and not isinstance(top.results[0].type, TensorType):
            constants[top.results[0]] = region
        for op in top.walk():
            for index, value in enumerate(op.operands):
                if constants.get(value, region) != region:
                    if (value, region) not in local:
                        local[value, region] = value.owner.clone()
                        block.insert_op_before(local[value, region], top)
                    op.operands[index] = local[value, region].results[0]
    for value in {value for value, _ in local}:
        if not value.uses:
            block.erase_op(value.owner)
    return bool(local)


def captured_sites(region):
    """Name the captured operations that one host region or move computes.

    An allocation computes nothing, and after CSE it or a shared constant may name another region's site.
    """
    return sorted({site.data for op in region.walk() if ir.op_name(op) != "tensor.empty"
                   for names in [op.attributes.get("prov.original_sites", ())]
                   if len(names) == 1 or ir.op_name(op) not in ("arith.constant", "tensor.splat")
                   for site in names})


def compile_host_region(out, symbol, region, launched, constants, returned, tile, timeout):
    """Compile one host region for the board and for this host, and return its record. Launches alone read the results
    LAUNCHED, the arguments CONSTANTS never change, and with RETURNED the results are those of the program."""
    path = out / symbol / "host.mlir"
    (path.parent / "rv64").mkdir(parents=True)
    path.write_text(region)
    # The check of this graph compares whole tiles. The kit gets a region without the zero rows that a launch can write
    # and without the tiles that a launch can read from an argument of the region or that the loader can write.
    fixed = sorted(constant_results(region, launched, constants))
    sources = source_rows(region, launched, tile)
    board, rows = without_zero_rows(region, launched, {*fixed, *(i for i, source in enumerate(sources) if source)})
    (path.parent / "board.mlir").write_text(board)
    profile = HostProfile.load(ROOT)
    deployed, _, temporary = compile_static_host(path.parent / "board.mlir", path.parent / "rv64", profile, timeout)
    joined = joined_rows(region) if returned else None
    turned = turned_rows(region) if returned and joined is None else None
    verifier = native.compile_program(keep_roundings(region), path.parent / "native", name=symbol)
    return {"rv64_object": deployed.relative_to(out).as_posix(), "rv64_sha256": sha256_file(deployed),
            "target_triple": profile.target_triple, "temporary_bytes": temporary, "live_rows": rows,
            "constant_results": fixed, "source_rows": sources, "joined_rows": joined, "turned_rows": turned,
            "sites": captured_sites(ir.parse(region)),
            "native_library": verifier["library"].relative_to(out).as_posix(),
            "native_sha256": sha256_file(verifier["library"]),
            "arguments": verifier["arguments"], "results": verifier["results"]}


def _to_plan(source, capacity=None):
    """Read a lowered program and put its operations in the order in which images are planned.

    Without a capacity its calls keep their own order, which the indices of given images name."""
    module = ir.parse(Path(source).read_text())
    with _same_reads(module):
        for edit in (order_by_dependency, sink_allocations, localize_scalars, pack_dense_rows):
            edit(module)
        if capacity:
            for order in order_by_kind, order_by_product:
                order_by_plan(module, [order(dispatches(module), capacity)])
    return module


def link(source, out, *, design, design_path, context, selection=None, constants=(), timeout=3600):
    """Compile every image and host region of a placed program and check the linked graph.

    CONSTANTS are the places of the entry's arguments that are not inputs.
    """
    out = Path(out).resolve()
    capacity = image_capacity(design, json.loads(Path(context).read_text()).get("atlas_placement") == "onchip")
    planned = selection is None
    program = PlacedProgram(_to_plan(source, capacity if planned else None), design)
    if planned:
        plan = plan_images(program, capacity)
        program, selection = _ordered(program, plan, design)
    if not selection:
        raise ValueError("an Atlas deploy requires at least one placed image")
    for indices in selection:
        rows = [program.dispatches[i] for i in indices]
        if not (rows[-1].is_move or _placeable(program, rows, capacity) or _looped(program, rows, capacity)):
            raise CapacityError(f"selected image {selection[indices]} exceeds image capacity")

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as work:
        def compile_image(sliced, packed=None):
            folder = Path(work, ("packed-" if packed else "") + sha256_text(sliced))
            folder.mkdir()
            (folder / "slice.mlir").write_text(sliced)
            try:
                compile_oot(ROOT, folder / "slice.mlir", folder / "compiled", context=packed or context, design=design_path,
                            timeout_s=timeout)
            except RuntimeError as refusal:
                reason = str(refusal)
                if packed and reason == f"timed out after {timeout:.0f}s":
                    return refusal
                if (packed or planned) and capacity_reason(reason):
                    return refusal
                raise
            return folder

        # Equal slices are one compiler input, also after a cut. Each image still gets its own folder, which the link checks.
        compiled = {}
        while True:
            graph, slices, hosts = program.image_graph(selection)
            fresh = [sliced for sliced in dict.fromkeys(slices.values()) if sliced not in compiled]
            compiled.update(_parallel(compile_image, fresh))
            refused = {symbol: compiled[sliced] for symbol, sliced in slices.items()
                       if isinstance(compiled[sliced], RuntimeError)}
            if not refused:
                break
            for indices, symbol in selection.items():
                if symbol in refused and len(indices) == 1:
                    raise refused[symbol]
            for symbol, refusal in refused.items():
                reason = capacity_reason(str(refusal))
                print(f"{symbol} is cut again, the compiler refused it: {reason}", file=sys.stderr)
            program, selection = _ordered(program, _recut(program, selection, refused, capacity), design)
        unlinked = ir.parse(graph)
        entry = ir.entry_function(unlinked)
        constants = {entry.args[i] for i in constants}
        candidates = {symbol: slices[symbol] for indices, symbol in selection.items()
                      if len(indices) > 1 and (last := program.dispatches[indices[-1]]).is_move
                      and can_pack(len(last.call.results))}
        if capacity["imem_bytes"] and candidates:
            packed = Path(work, "packed.json")
            write_pretty_json(packed, dict(json.loads(Path(context).read_text()), atlas_pack_gathers=True))
            trial = _parallel(lambda text: compile_image(text, packed), dict.fromkeys(candidates.values()))

            def members(names, folders):
                return {name: (load_image(folders[text] / "compiled/compile.json", design), None)
                        for name, text in names.items()}

            if not any(isinstance(row, RuntimeError) for row in trial.values()) and keeps_gathers(
                    list(entry.body.block.ops)[:-1], members(slices, compiled), members(candidates, trial),
                    capacity["imem_bytes"], design, constants):
                compiled.update(trial)
        for symbol, sliced in slices.items():
            shutil.copytree(compiled[sliced], out / symbol)
    images = {symbol: (out / symbol / "slice.mlir", out / symbol / "compiled/compile.json") for symbol in slices}
    for symbol, (_, record) in images.items():
        if kept := json.loads(record.read_text()).get("transfer_calls_kept"):
            print(f"{symbol} moves its blocks without calls: {' '.join(kept.split())}", file=sys.stderr)
    calls = {call_symbol(op): op for op in entry.walk() if isinstance(op, func.CallOp)}
    launched = {symbol: {i for i, value in enumerate(calls[symbol].results) if only_launched(value, images)}
                for symbol in hosts}
    returned = {symbol for symbol in hosts if list(calls[symbol].results) == list(entry.body.block.last_op.operands)}
    text = ir.print_generic(program.module)
    (out / "placed.mlir").write_text(text)
    # Processes, because the Python part of a region's compile holds the GIL, as the check of the link does.
    pool = worker_pool(max(1, min(step_workers(), len(hosts))))
    try:
        tile = design.software["configuration"]["tile"]
        compiling = {symbol: pool.submit(compile_host_region, out, symbol, region, launched[symbol],
                                         {i for i, value in enumerate(calls[symbol].arguments) if value in constants},
                                         symbol in returned, tile, timeout)
                     for symbol, region in hosts.items()}
        link_runtime_calls(unlinked, images, out / "linked.mlir", design=design)
        record = verify_image_graph(text, selection, out / "linked.mlir", design=design, program=program)
        regions = {symbol: region.result() for symbol, region in compiling.items()}
    finally:
        pool.shutdown(cancel_futures=True)
    # The digest and the dispatch indices name the program in the order of the images.
    moves = {i: {"moves": captured_sites(row.function)} for i, row in enumerate(program.dispatches) if row.is_move}
    record.update(groups=[{"indices": list(indices), "symbol": symbol, **moves.get(indices[-1], {})}
                          for indices, symbol in sorted(selection.items())],
                  source="placed.mlir", host_regions=regions)
    write_pretty_json(out / "image-graph.json", record)
    return record


def native_host_binder(out, record):
    """Bind each host declaration to its natively compiled region for verification."""
    def bind(symbol, signature):
        region = record["host_regions"][symbol]
        compiled = {"library": Path(out) / region["native_library"], "arguments": region["arguments"],
                    "results": [(element, tuple(shape)) for element, shape in region["results"]]}
        if sha256_file(compiled["library"]) != region["native_sha256"]:
            raise ValueError(f"the native build of @{symbol} differs from the link record")
        shapes = [tuple(t.get_shape()) for t in signature.inputs]

        def run(arguments, _context=None):
            arrays = [np.frombuffer(value, dtype=storage_dtype(element)).reshape(shape) for value, element, shape
                      in zip(arguments, compiled["arguments"], shapes, strict=True)]
            outputs, _ = native.execute(compiled, arrays, repeats=1)
            return [output.tobytes() for output in outputs]

        return run

    return bind
