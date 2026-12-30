"""Link adjacent compiled images into one launch, so the host starts Atlas once for all of them.

Each image is compiled and checked alone at its own port addresses. A launch gives each port an address in DRAM or VMEM, so
an image reads what an earlier one stored, and moves the port addresses there. A counted loop steps through its
ports from one constant, so the ports of a range that `loop` names in the ABI move as one piece.
"""
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from functools import reduce
from hashlib import sha256
from importlib import import_module
import operator
import struct
import sys

from atlas_mlir.exactness.penguin_model import IMAGE_MAX_CYCLES, VMEM_BUS_BASE, VMEM_BYTES
from atlas_mlir.toolchain import data_root
from xdsl.dialects.func import CallOp

SLOT_BYTES = 4096  # One LUI states any multiple of this, so a move never adds a word.
PLACE = 1024  # A tile or a range waits in VMEM from a multiple of the size of an FP8 tile on.
KEPT = range(VMEM_BUS_BASE, VMEM_BUS_BASE + VMEM_BYTES)  # The VMEM, which a DMA also reaches as memory.
WALK_WORDS = 1 << 24  # The most words that an image may execute, 34 seconds of walking.
COMPLETION_CSR = 0xC10  # The design lists this register as writable and gives it no name.
_DMA = "DMA_LOAD", "DMA_STORE"
# The branches and other scalar words of a counted loop, on values that are not DRAM addresses.
_BRANCHES = {"JAL": lambda a, b: True, "BEQ": operator.eq, "BNE": operator.ne, "BLT": lambda a, b: _signed(a) < _signed(b)}
_SCALAR = {"SLTIU": lambda a, b: int(a < _signed(b, 12) % (1 << 32)), "XORI": lambda a, b: a ^ _signed(b, 12) % (1 << 32),
           "ANDI": lambda a, b: a & _signed(b, 12), "SLLI": lambda a, b: a << b & 0xFFFFFFFF}


@dataclass(frozen=True)
class Launch:
    symbols: tuple  # The images in order.
    code: bytes
    ports: tuple  # The ABI of each image at its launch addresses.
    inputs: tuple  # The (value, port) pairs that the host writes.
    outputs: tuple  # The (value, port) pairs that the host reads.
    constants: tuple = ()  # The (value, port) pairs that the loader writes.
    relayed: tuple = ()  # The (value, port) pairs that stand in an input or were stored or packed earlier.
    values: tuple = ()  # The values that the call of each image reads and then those that it makes, in port order.
    kept: frozenset = frozenset()  # The addresses of the tiles in VMEM, which the host never reads or writes.
    short: tuple = ()  # (write, address, bytes, live half-line mask) for shortened external ports.

    @property
    def stored(self):
        return [port for abi in self.ports for port in abi["outputs"] if port["address"] not in self.kept]

    @property
    def record(self):
        """What a verifier needs to join the images again and compare the bytes."""
        return dict(images=list(self.symbols), addresses=list(map(port_addresses, self.ports)), steps=[
                        [[i, port["step"]] for i, port in enumerate([*abi["inputs"], *abi["outputs"]]) if "step" in port]
                        for abi in self.ports],
                    short=list(self.short), sha256=sha256(self.code).hexdigest())


def _signed(value, bits=32):
    return value - (value >> bits - 1 << bits)


def port_addresses(abi):
    return [port["address"] for role in ("inputs", "outputs") for port in abi[role]]


def symbol(call):
    return call.callee.root_reference.data


def only_launched(value, images):
    """Whether only calls of IMAGES use VALUE, so that no host step and no output needs a tile of its own."""
    return all(isinstance(use.operation, CallOp) and symbol(use.operation) in images for use in value.uses)


def _forms(call, image):
    return [(value, (port["dtype"], port["layout"], port["bytes"])) for role, values in (
        ("inputs", call.arguments), ("outputs", call.results)) for value, port in zip(values, image.abi[role], strict=True)]


def _form(port):
    return port["dtype"], port["layout"], port["bytes"], port.get("logical_bytes", port["bytes"])


class _Places:
    """The place of each tensor in one launch. A piece is one port, or all ports of one range at their offsets."""

    def __init__(self, end=0):
        self.end, self.pieces, self.places = end, {}, {}

    def add(self, call, image, bare=(), fixed=(), ranges=False):
        """Return the addresses of the image's ports, or None if a tensor already has its place in another piece.

        A port that is no part of a range can use a place inside one. A piece in BARE has no ADDI, so it needs a multiple
        of a slot. FIXED has the place of each piece that already has one, by its address in the image. With RANGES only
        a range of several tiles gets a place, but not one that holds a tile twice, since an image stores it only once,
        and every other port has None.
        """
        values, addresses = [*call.arguments, *call.results], {}
        ports = [port for role in ("inputs", "outputs") for port in image.abi[role]]
        for start, size, members in _pieces(image.abi):
            piece = tuple((values[i], ports[i]["address"] - start) for i in members)
            if ranges and (len(piece) == 1 or len(dict(piece)) < len(piece)):
                continue
            if start in fixed:
                place = fixed[start]
            elif len(piece) == 1 and piece[0][0] in self.places:
                place = self.places[piece[0][0]] - piece[0][1]
                if start in bare and place % SLOT_BYTES:
                    return None
            elif piece in self.pieces:
                place = self.pieces[piece]
            elif any(value in self.places for value, _ in piece):
                return None
            else:
                place = self.pieces[piece] = self.end
                self.end += -(-size // SLOT_BYTES) * SLOT_BYTES
                self.places.update((value, place + offset) for value, offset in piece)
            addresses.update((i, place + offset) for i, (_, offset) in zip(members, piece, strict=True))
        return [addresses.get(i) for i in range(len(ports))]


def _placed(rows, end=0):
    """Return what `_Places.add` returns for each image of a launch. ROWS has its arguments.

    A loop needs the tiles of a range side by side, also where an earlier image makes or reads one of them alone. So the
    ranges get their places first.
    """
    places = _Places(end)
    for ranges in (True, False):
        found = [places.add(*row, ranges=ranges) for row in rows]
    return found


def _pieces(abi):
    """Return (address, bytes, port numbers) for each range of a loop and each other port, in the order of the ports."""
    loop, pieces = abi.get("loop", {}), {}
    ranges = [(loop[key], loop[key[:-4] + "bytes"]) for key in loop if key.endswith("_base")]
    for index, port in enumerate(port for role in ("inputs", "outputs") for port in abi[role]):
        address, size = port["address"], port["bytes"]
        piece = next((r for r in ranges if r[0] <= address and address + size <= sum(r)), (address, size))
        pieces.setdefault(piece, []).append(index)
    return [(*piece, members) for piece, members in pieces.items()]


def row_offset(offset, step, halves):
    row, column = divmod(offset, 64)
    if halves:
        half, row = divmod(offset // 32, 32)
        column = half * 32 + offset % 32
    return row * step + column


def in_place(image, steps, design):
    """Return IMAGE with words that transfer each port in STEPS at its row stride."""
    count = len(image.abi["inputs"])
    outputs = {i: step for i, step in steps.items() if i >= count}
    if outputs and len(outputs) != len(steps):  # Reproduce the two placement passes in the kit verifier.
        return in_place(in_place(image, {i: s for i, s in steps.items() if i < count}, design), outputs, design)
    if not steps or _can_move("with rows apart", image, design) is None:
        return image
    transfer, loads, moved, forms, routines = _tool("transfer_calls"), {}, {}, {}, {}
    before, after, adds = [], [], {}
    words, ports = [w for w, in struct.iter_unpack("<I", image.code)], [*image.abi["inputs"], *image.abi["outputs"]]
    for constant, address in _walk(image.code, image.abi, design, moves=before, adds=adds if outputs else None):
        loads.setdefault(constant, []).append(address)
    calls, inside = transfer._routines(words)
    runs = {first for pc, first in calls.items() if words[pc + 1] == transfer.NOP}
    calls, inside = ({at: first for at, first in row.items() if first not in runs} for row in (calls, inside))
    new, end = words[:min(inside, default=0)], max(p["address"] + p["bytes"] for p in ports)
    loop = image.abi.get("loop") if outputs else None
    if outputs:
        original = _ports(port_moves(image.abi, port_addresses(image.abi)))
        wanted = {ports[i]["address"] + off for i in outputs for off in range(0, transfer.TILE, 32)}
        stores = [(at, kind.startswith("DMA_STORE")) for _, at, kind, _ in before if at in wanted]
        if (sorted(stores) != [(at, True) for at in sorted(wanted)]
                or any(size != 32 or at % 32 or original(at, size) is None for _, at, _, size in before)
                or any(ports[i]["dtype"] != "bf16" or _form(ports[i])[2:] != (transfer.TILE, transfer.TILE)
                       or ports[i]["layout"] not in ("row_major", "bf16_column_halves") for i in outputs)):
            return image
    if loop:
        base = loop.get("output_base")
        if loop.get("held_lines", 0) <= 0 or base is None or len({(v, ports[i]["layout"]) for i, v in outputs.items()}) != 1:
            return image

        def loop_offset(delta, step):
            rounds, lines = divmod(delta // transfer.TILE, loop["held_lines"])
            return rounds * 64 + lines * 32 * step

    for i, step in steps.items():
        port, start = ports[i], ports[i]["address"]
        halves = port["layout"] == "bf16_column_halves"
        if step == 0 and (outputs or _form(port) != ("bf16", "bf16_column_halves", transfer.TILE, transfer.TILE)):
            continue
        tile = range(start, start + transfer.TILE, transfer.HALF)
        if loop:
            target = base + loop_offset(start - base, step)
            moved.update((at, target + row_offset(at - start, step, halves)) for at in tile)
            ports[i] = dict(port, address=target, bytes=step * 31 + 64, step=step)
            continue
        users = [constant for constant, places in loads.items() if {*tile} & {*places}]
        if len(users) != 1 or sorted(loads[users[0]]) != [*tile]:
            continue
        (lui, *low), register = users[0][0], words[users[0][0][0]] >> 7 & 31
        call = next((pc for pc in calls if pc > lui), None)
        if call is None or not low and words[call - 1] & 0x7F == 0x03:
            continue
        end = -(-end // SLOT_BYTES) * SLOT_BYTES
        new[lui] = new[lui] & 0xFFF | end
        new[low[0] if low else call + 1] = transfer.completed(register)
        if not step and words[calls[call] + 6] & transfer.STORE != transfer.LOAD:
            return image
        forms[call] = step, halves
        moved.update((at, end + row_offset(at - start, step, halves)) for at in tile)
        ports[i] = dict(port, address=end, bytes=step * 31 + 64, step=step)
        end += ports[i]["bytes"]
    increments = set()
    if loop:
        # A round stores a column of held tiles, then advances one tile across.
        forms.update((pc, (step, halves)) for pc, first in calls.items() if words[first + 6] & transfer.STORE == transfer.STORE)
        for pc, uses in adds.items():
            if not any(address == base for address, _ in uses):
                continue
            if len(uses) != 1 or not 0 < pc < len(new):
                return image
            (_, delta), = uses
            if delta % transfer.TILE:
                return image
            offset = loop_offset(delta, step)
            if offset < 2048:
                increments.add(pc)
                new[pc] = offset << 20 | words[pc] & 0xF8F80 | transfer.NOP
            elif offset < 1 << 31 and not offset % SLOT_BYTES and words[pc - 1] & 127 in (0x13, 0x37) and (
                    words[pc - 1] >> 7 & 31) == (words[pc] >> 20 & 31):
                new[pc - 1] = offset | words[pc - 1] & 0xF80 | 0x37
                increments.add(pc - 1)
            else:
                return image
    if not forms or {*inside} != {*range(len(new), len(words))}:
        return image
    for pc, first in calls.items():
        registers, *form = transfer.routine_form(words[first:], link := words[pc] >> 7 & 31)
        if (key := (first, *forms.get(pc, form))) not in routines:
            routines[key] = len(new)
            new += transfer.routine(words[first + 6] & transfer.STORE, registers, *key[1:])
        new[pc] = transfer.call(link, routines[key] - pc)
    if 4 * len(new) > design.software["programming"]["image_capacity"]["imem_bytes"]:
        return image
    try:
        result = replace(image, code=struct.pack(f"<{len(new)}I", *new),
                         abi=dict(image.abi, inputs=ports[:count], outputs=ports[count:]))
        places = [port["address"] + 32 * ("step" in port and not loop) for port in ports]
        join_images([("with rows apart", result.code, result.abi)], [places], design)
        _walk(result.code, result.abi, design, moves=after, increments=increments)
    except (ValueError, struct.error) as error:
        print(f"{error}, so its tiles keep their ports", flush=True)
        return image
    # The next call may be another one than the one that loads the tile, so each place in VMEM has to get the same half lines
    # in the same order, and has to be known.
    right, place = [(at, moved.get(address, address), kind, size) for at, address, kind, size in before], operator.itemgetter(0)
    if 0 in steps.values():
        # Account for each local copy of a repeated row as a load of that same half of the source.
        repeated = {p["address"] + half for p in ports if p.get("step") == 0 for half in (0, 32)}
        if any(at is None for at, *_ in after):
            return image
        after = [(at + off, address, kind, size) for at, address, kind, size in after
                 for off in (range(0, 1024, 32) if address in repeated else (0,))]
    return result if all(at is not None for at, *_ in right + after) and sorted(after, key=place) == sorted(right, key=place) else image


class ConstantSlots:
    """One read-only place for each piece of constants that a movable image reads, so that the host does not copy it.

    CONSTANTS holds the entry's constant arguments. A constant that two images read in other layouts, or as a tile and in
    the range of a loop, has a slot for each. The slots end at END, and a slot has its address once every launch is added.
    A tile whose rows stand in an input of the program is no part of a launch either, and WHERE has the place of each.
    ROWS identifies a tile by its public input rows or by its host result. PACKED says which reader fills its slot.
    MOVES has what `_can_move` returns for each image, and one that cannot move has no slots.
    """

    def __init__(self, constants, end, moves):
        self.constants, self.end, self.bytes, self.slots, self.moves = frozenset(constants), end, 0, {}, moves
        self.where, self.rows, self.packed = {}, {}, {}

    @property
    def base(self):
        return self.end - self.bytes

    def pieces(self, call, image):
        """Return (address in the image, bytes, port numbers) for each piece that holds only constants or stands."""
        if self.moves[symbol(call)] is None:
            return []
        values = call.arguments
        return [(start, size, members) for start, size, members in _pieces(image.abi)
                if all(i < len(values) and (values[i] in self.constants or "step" in image.abi["inputs"][i]) for i in members)]

    def _rows(self, calls, images):
        """Yield (image number, address in the image, bytes, key) for each of these pieces."""
        for number, call in enumerate(calls):
            image, values = images[symbol(call)][0], call.arguments
            for start, size, members in self.pieces(call, image):
                ports = [image.abi["inputs"][i] for i in members]
                yield number, start, size, tuple(
                    (values[i], port["address"] - start, port["dtype"], port["layout"], port["bytes"])
                    for i, port in zip(members, ports, strict=True))

    def add(self, calls, images):
        for _, _, size, key in self._rows(calls, images):
            if key not in self.slots and key[0][0] in self.constants:
                self.slots[key] = self.bytes
                self.bytes += -(-size // SLOT_BYTES) * SLOT_BYTES

    def places(self, calls, images):
        """Return {address in the image: place} of the constants and of the tiles that stand in an input, for each image."""
        found = [{} for _ in calls]
        for number, start, _, key in self._rows(calls, images):
            found[number][start] = self.base + self.slots[key] if key in self.slots else self.where.get(key[0][0], self.end)
        return found

    def pack(self, groups, images, placed, end):
        """Give equal host tiles one slot after the live ports. Only the first launch fills it."""
        self.packed.clear()
        uses, blocked = {}, set()
        for number in sorted(placed):
            for call, row in zip(groups[number], placed[number], strict=True):
                abi = images[symbol(call)][0].abi
                pieces = {members[0]: (start, size) for start, size, members in _pieces(abi) if len(members) == 1}
                for i, (value, port) in enumerate(zip(call.arguments, abi["inputs"], strict=True)):
                    if value not in self.rows or "step" in port:
                        continue
                    key = self.rows[value], _form(port)
                    if self.moves[symbol(call)] is None or pieces.get(i) != (port["address"], port["bytes"]):
                        blocked.add(key)
                    uses.setdefault(key, []).append((number, call, row, i))
        for key, ports in uses.items():
            _, form = key
            launches = {n for n, *_ in ports}
            if key in blocked or len(launches) < 2 or len({(n, row[i]) for n, _, row, i in ports}) != len(launches):
                continue
            size = form[2]
            end = -(-end // SLOT_BYTES) * SLOT_BYTES
            if end + size > self.base:
                break
            for number, call, row, i in ports:
                row[i] = end
                self.packed[call, i] = number == ports[0][0]
            end += size


def _keep(groups, images, moves):
    """Return {value: address} of the tiles that wait in VMEM for their last reader.

    Only images may read such a tile, all in the form in which it is stored. The tiles of a loop's range wait together at
    their distances, and every other port of one is its own. The places of a tile hold no other one from the image that
    stores it to the last one that reads it, and these images and those between them do not use the bytes themselves.
    """
    calls = [call for group in groups for call in group]
    places = KEPT[::PLACE]
    every = (1 << len(places)) - 1
    # The free places at each call as the bits of a number, and (call, form, whether it has no ADDI, piece) of each port of a
    # value. A piece has the (value, offset) of its tiles.
    free, uses = [], {}
    for number, call in enumerate(calls):
        if symbol(call) not in images:
            free.append(every)
            continue
        abi, (bare, used) = images[symbol(call)][0].abi, moves[symbol(call)] or ((), every)
        free.append(every & ~used)
        values, ports = [*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]]
        for start, _, members in _pieces(abi):
            piece = tuple((values[i], ports[i]["address"] - start) for i in members)
            for i in members:
                uses.setdefault(values[i], []).append((number, _form(ports[i]), start in bare, piece))

    def waits(value, offset, piece):
        rows = uses[value]
        return (calls[rows[0][0]] is value.owner and len(rows) > 1 and only_launched(value, images)
                and len({form for _, form, *_ in rows}) == 1 and all(
                    other == piece or other == ((value, 0),) and not (bare and offset % SLOT_BYTES) for *_, bare, other in rows))

    def cost(piece):
        rows = uses[piece[0][0]]
        return (rows[-1][0] - rows[0][0]) / len(rows) / rows[0][1][2]

    pieces = dict.fromkeys(max((piece for *_, piece in rows), key=len) for rows in uses.values())
    waiting = [piece for piece in pieces if len(dict(piece)) == len(piece) and all(waits(*tile, piece) for tile in piece)]
    # The published launch names a result in DRAM, so if all of its results could wait, the smallest piece stays there.
    for group in groups:
        results = {value for call in group for value in call.results}
        ready = [piece for piece in waiting if any(value in results for value, _ in piece)]
        if results and results <= {value for piece in ready for value, _ in piece}:
            waiting.remove(min(ready, key=lambda piece: sum(uses[value][0][1][2] for value, _ in piece)))
    kept, whole = {}, sum(1 << bit for bit in range(0, len(places), SLOT_BYTES // PLACE))
    # First the tiles that save the most bytes for the calls that they wait.
    for piece in sorted(waiting, key=cost):
        held = [(number, place) for value, offset in piece for rows in [uses[value]]
                for number in range(rows[0][0], rows[-1][0] + 1)
                for place in range(offset // PLACE, -(-(offset + rows[0][1][2]) // PLACE))]
        room = reduce(operator.and_, (free[number] >> place for number, place in held))
        # One LUI without an ADDI reaches only a whole slot.
        if room := room & whole if any(bare for value, _ in piece for *_, bare, _ in uses[value]) else room:
            bit = (room & -room).bit_length() - 1
            kept.update((value, places[bit] + offset) for value, offset in piece)
            for number, place in held:
                free[number] &= ~(1 << bit + place)
    return kept


def _relayed(groups, images, moves):
    """Return the (value, call) pairs that can read a tensor where an earlier launch stored it, and the last such launch
    of each value.

    That needs one form on both sides, and one LUI without an ADDI reaches only a multiple of a slot. An image reads the
    tiles of a range there if one stored piece has them at the same distances. The tiles of a launch have their places
    together, so what one image cannot read there, the host copies for all. A launch that cannot move may lie on any
    place, so no relay goes past it.
    """
    stored, reads, last = {}, set(), {}  # STORED has the piece of each (value, form) and its offset there.
    for number, calls in enumerate(groups):
        if symbol(calls[0]) not in images:
            continue
        rows = [(call, images[symbol(call)][0].abi, (moves[symbol(call)] or (None,))[0]) for call in calls]
        stays, made, pieces, copied = any(bare is None for *_, bare in rows), {}, [], set()
        if stays:
            stored = {}
        for call, abi, bare in rows:
            values, ports = [*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]]
            for start, _, members in _pieces(abi):
                pieces.append({values[i] for i in members})
                found = set()  # The stored piece of each tile, and where this piece would start in it.
                for i in members:
                    tile, offset = (values[i], _form(ports[i])), ports[i]["address"] - start
                    piece, place = stored.get(tile, (None, 0))
                    found.add((piece, place - offset))
                    # A tile in a range of the launch stands there. Else its piece starts at a whole slot if the launch moves.
                    if values[i].owner in calls and (len(members) > 1 or tile not in made):
                        made[tile] = (call, start), offset + (start if stays else 0)
                piece, first = found.pop()
                if piece is None or found or start in bare and first % SLOT_BYTES:
                    copied |= pieces[-1]
        while more := [piece for piece in pieces if piece & copied and piece - copied]:
            copied.update(*more)
        for call in calls:
            relayed = set(call.arguments) - copied
            reads.update((value, call) for value in relayed)
            last.update(dict.fromkeys(relayed, number))
        stored |= made
    return reads, last


def place_launches(groups, images, moves, slots=None):
    """Return {launch number: the port addresses of each image}, and the (value, call) pairs that read a tensor where an
    earlier launch stored it, so that the host does not copy it.

    A stored tensor keeps its place until its last reader is through. Until then no launch puts another tensor there, so
    a program can need more memory than with copies.
    """
    kept = _keep(groups, images, moves)
    reads, last = _relayed(groups, images, moves)
    live, placed, end = {}, {}, 0
    for number, calls in enumerate(groups):
        if symbol(calls[0]) not in images:
            continue
        members = [images[symbol(call)][0] for call in calls]
        live = {value: span for value, span in live.items() if last[value] >= number}
        fixed = slots.places(calls, images) if slots else [{} for _ in calls]
        for call, image, still in zip(calls, members, fixed, strict=True):
            values, ports = [*call.arguments, *call.results], [*image.abi["inputs"], *image.abi["outputs"]]
            known = {value: live[value][0] for value in call.arguments if (value, call) in reads} | kept
            still.update((start, known[values[i]] - ports[i]["address"] + start) for start, _, (i, *_) in _pieces(image.abi)
                         if values[i] in known)
        base = members[0].abi["geometry"]["input_base"]
        # Only pieces at whole slots serve every reader, so one image alone does not keep its addresses for a relay.
        whole = moves[symbol(calls[0])] is not None and any(value in last for call in calls for value in call.results)
        free = []  # The (image, port, bytes) that have no place yet.
        for k, (image, still) in enumerate(zip(members, fixed, strict=True)):
            ports = [*image.abi["inputs"], *image.abi["outputs"]]
            free += [(k, i, ports[i]["bytes"]) for start, _, piece in _pieces(image.abi) if start not in still for i in piece]
        while True:
            placed[number] = _addresses(calls, members, fixed, base, whole)
            spans = [(at, at + size) for k, i, size in free for at in [placed[number][k][i]]]
            taken = [end for begin, end in live.values() if any(begin < stop and start < end for start, stop in spans)]
            if not taken:
                break
            base = -(-max(taken) // SLOT_BYTES) * SLOT_BYTES
        end = max(end, max((stop for _, stop in spans), default=0))
        if slots and end > slots.base:
            raise ValueError(f"{slots.bytes} bytes of constants leave too little device memory for a launch")
        for call, image, at in zip(calls, members, placed[number], strict=True):
            live.update((value, (address, address + port["bytes"])) for value, port, address in zip(
                call.results, image.abi["outputs"], at[len(call.arguments):], strict=True) if value in last)
    if slots and slots.rows:
        slots.pack(groups, images, placed, end)
    return placed, reads


def launch_groups(calls, images, capacity, design, moves=None, slots=None):
    """Keep each host call alone and fill launches with adjacent images up to CAPACITY bytes of program.

    An image that needs a tensor of the launch in another layout or in another range starts the next one, which reads it
    where it stands or gets it from the host. One that reads the same tensor in two layouts runs alone, where each port has
    a place of its own. One whose addresses cannot be followed runs alone and keeps them. The loops of a launch, which alone
    run long, stay below the cycles that a launch may take. MOVES takes what `_can_move` returns for each image. A constant
    in SLOTS ends no launch, since each of its layouts has a place of its own.
    """
    groups, room, cycles, forms, placed = [], 0, 0, {}, []
    moves, walked = {} if moves is None else moves, {}
    for call in calls:
        if symbol(call) not in images:
            groups.append([call])
            room = 0
            continue
        image = images[symbol(call)][0]
        name = symbol(call)
        if name not in moves:
            same = image.code, tuple((start, size) for start, size, _ in _pieces(image.abi))
            if same not in walked:
                walked[same] = _can_move(name, image, design)
            moves[name] = walked[same]
        bare, _ = moves[name] or (None, None)
        own = slots.pieces(call, image) if slots else []
        fixed, held = {start: 0 for start, *_ in own}, {i for *_, members in own for i in members}
        rows = [row for i, row in enumerate(_forms(call, image)) if i not in held]
        alone = len(set(rows)) != len(dict(rows)) or bare is None
        row = call, image, bare, fixed
        cycles += (own_cycles := image.abi.get("loop", {}).get("cycles", 0))
        if (not alone and len(image.code) <= room and cycles < IMAGE_MAX_CYCLES
                and all(forms.get(value, form) == form for value, form in rows) and None not in _placed([*placed, row])):
            groups[-1].append(call)
        else:
            groups.append([call])
            forms, placed, cycles = {}, [], own_cycles
            room = 0 if alone else capacity
        placed.append(row)
        forms.update(rows)
        room -= len(image.code)
    return groups


def keeps_gathers(calls, images, packed, capacity, design, constants):
    """Accept the packed images only if every tile waits in VMEM and no launch splits."""
    moves = {}
    slots = ConstantSlots(constants, 0, moves)
    before = launch_groups(calls, images, capacity, design, moves, slots)
    for name in packed:
        del moves[name]
    images = images | packed
    after = launch_groups(calls, images, capacity, design, moves, slots)
    if not {group[0] for group in after} <= {group[0] for group in before}:
        return False
    kept = _keep(after, images, moves)
    return all(value in kept for call in calls if symbol(call) in packed for value in call.results)


def _can_move(name, image, design):
    """Return the ports and ranges that a LUI without an ADDI reaches, and the places in the VMEM that the image uses as
    the bits of a number, or None if the image cannot move."""
    pieces, constants, bare = [(start, start + size) for start, size, _ in _pieces(image.abi)], {}, set()
    used = set()
    try:
        for constant, address in _walk(image.code, image.abi, design, used.add):
            (word, *low), value = constant
            start = next((start for start, end in pieces if start <= address < end), None)
            if start is None or constants.setdefault(constant, start) != start:
                raise ValueError(f"word {word}: a constant reaches {address:#x}, outside one port or range")
            if not low and (value - start) % SLOT_BYTES:
                raise ValueError(f"word {word}: one LUI does not state every place of its port or range")
            if not low:
                bare.add(start)
    except ValueError as error:
        print(f"image {name} runs alone, {error}", flush=True)
        return None
    # An access at an address from data can be anywhere.
    places = range(len(KEPT) // PLACE) if None in used else {
        place for start, end in used for place in range(start // PLACE, -(-end // PLACE))}
    return bare, sum(1 << place for place in places)


def _walk(code, abi, design, used=None, moves=None, unmoved=None, adds=None, increments=(), copies=False, transfer=None):
    """Run the scalar words of an image, and return (constant, address) for each DMA that it executes, in order.
    USED is called with the VMEM bytes (start, end) of each access, or None where they are not known.
    MOVES takes (VMEM byte or None, address, operation, size). ADDS records offsets added to DRAM addresses.
    A replacement LUI in INCREMENTS may only provide such an offset.
    UNMOVED has the words of a moved image before its move. They tell its constants, since a moved LUI can state any address.
    With COPIES, scalar loads give unknown values that only a store may read as data.

    CONSTANT is the LUI and ADDI words that the address starts from, and their value. A register holds its value, this
    constant if it is a DRAM address, or its word alone if it depends on where the image stands, and whether nothing has
    read it since its LUI, so that an ADDI still completes it.
    A branch on data runs both ways up to the word where they meet, without a DMA, and only what both agree on is known.
    """
    checker = _tool("check_delay_floors")
    # What a JAL and an AUIPC write depends on where the image stands in the launch. Only the return of a call may read it.
    places = {pc: {word >> 7 & 31: (None, ((pc,), None), False)} for pc, (word,) in enumerate(struct.iter_unpack("<I", code))
              if word & 0x7F in (0x17, 0x6F) and word & 0xF80}
    stated = [word for word, in struct.iter_unpack("<I", unmoved or code)]
    # A call of a transfer routine or of a run runs it in its place.
    callers = {} if transfer else None
    flat, origin = _tool("transfer_calls").written_out([word for word, in struct.iter_unpack("<I", code)], callers=callers)
    code = struct.pack(f"<{len(flat)}I", *flat)
    decoded = checker.decode_image(design, code)
    targets = checker.branch_targets(decoded, code)
    if (halts := [name for name, _ in decoded].count("ECALL")) != 1:
        raise ValueError(f"the image has {halts} ECALL words and not one")
    base, nothing = abi["geometry"]["input_base"], (None, (), False)
    stride = object()
    registers, found, pc, later, before = {0: (0, (), False)}, [], 0, None, 0
    seen, other = None, None  # The registers at each word of the first way, and the state in which the second one starts.
    for _ in range(WALK_WORDS):
        if pc == len(decoded):
            raise ValueError(f"word {origin[before]}: the image has no word after it")
        if seen is not None and later is None:
            if other:
                seen[pc] = dict(registers)
            elif pc in seen:
                first, seen = seen[pc], None
                pairs = {n: (first.get(n, nothing), registers.get(n, nothing)) for n in {*first, *registers}}
                registers = {n: (*a[:2], a[2] and b[2]) if a[:2] == b[:2] else (None, a[1] or b[1], False)
                             for n, (a, b) in pairs.items()}
        name, row = decoded[pc]
        if used is not None and (span := checker.vmem_span(
                design.software["configuration"], name, row, lambda n: registers.get(n, nothing)[0])) != ():
            used(span)
        (a, first, fresh), (b, second, _) = (registers.get(row.get(field), nothing) for field in ("rs1", "rs2"))
        if second is stride and name == "ADD" and first:
            second = ()
        if first is stride or second is stride or (name == "ADDI" and origin[pc] in increments and not first):
            raise ValueError("a loop step has another use")
        if copies and ("rs1" in row and a is None or "rs2" in row and b is None and name not in ("SB", "SW")
                       or name.startswith(_DMA) and registers.get(row["local_address_register"], nothing)[0] is None):
            raise ValueError(f"word {origin[pc]}: {name} uses gathered data outside a copy")
        unknown = pc in targets and name != "JAL" and None in (a, b)
        if seen is not None and (unknown or name == "ECALL" or name.startswith(_DMA)):
            if not other:
                raise ValueError(f"word {origin[pc]}: {name} comes before the two ways of a branch meet")
            (pc, registers, later, before), other = other, None
            continue
        if name == "ECALL" and decoded[before][0] == "CSRRW":
            return found
        if name in ("ECALL", "EBREAK") or name == "CSRRW" and later is not None:
            raise ValueError(f"word {origin[pc]}: {name} halts without its completion")
        result, target = nothing, None
        if name == "LUI":
            value = row["upper_immediate"] << 12
            result = value, ((origin[pc],), value) if stated[origin[pc]] & 0xFFFFF000 >= base else (), True
            if origin[pc] in increments:
                result = value, stride, False
        elif name == "ADDI" and a is not None:
            whole = first and fresh and row["rd"] == row["rs1"]
            value = a + _signed(row["immediate"], 12) & 0xFFFFFFFF
            result = value, ((*first[0], origin[pc]), value) if whole else first, False
        elif name == "ADD" and None not in (a, b) and not (first and second):
            if adds is not None and first:
                adds.setdefault(origin[pc], set()).add((first[1], b))
            result = a + b & 0xFFFFFFFF, first or second, False
        elif first or second or any(registers.get(row.get(field), nothing)[1] for field in (
                "local_address_register", "size_register", "host_base_register")):
            raise ValueError(f"word {origin[pc]}: {name} reads {'its own place or ' if places else ''}a DRAM address")
        elif name in ("SUB", "AND") and None not in (a, b):
            result = (a - b if name == "SUB" else a & b) & 0xFFFFFFFF, (), False
        elif name.startswith("DMA_CONFIG") and row["host_base_register"]:
            raise ValueError(f"word {origin[pc]}: a DMA base other than zero")
        elif name.startswith(_DMA):
            address, constant, _ = registers.get(row["host_address_register"], nothing)
            if address is None or not constant or constant is stride:
                raise ValueError(f"word {origin[pc]}: a DMA address does not start from a constant")
            if registers.get(row["size_register"], nothing)[0] is None:
                raise ValueError(f"word {origin[pc]}: a DMA size is not known")
            found.append((constant, address))
            if transfer:
                transfer(callers.get(pc, origin[pc]), name == "DMA_STORE_ANY", address,
                         registers[row["size_register"]][0], lambda n: registers.get(n, nothing)[0])
            if moves is not None:
                span = checker.vmem_span(design.software["configuration"], name, row, lambda n: registers.get(n, nothing)[0])
                size = registers[row["size_register"]][0]
                moves += [(at, address + at - span[0], name, size) for at in range(*span, 32)] if span else [(None, address, name, size)]
        elif unknown:
            seen, other = {}, (pc + 1, dict(registers), targets[pc], pc)
        elif pc in targets:
            if name not in _BRANCHES:
                raise ValueError(f"word {origin[pc]}: {name} is a branch that the walk does not take")
            target = targets[pc] if _BRANCHES[name](a, b) else None
        elif name in _SCALAR and a is not None:
            result = _SCALAR[name](a, row["shift" if name == "SLLI" else "immediate"]), (), False
        for field in ("rs1", "rs2", "host_address_register"):
            if row.get(field) in registers:
                registers[row[field]] = (*registers[row[field]][:2], False)
        if row.get("rd"):
            registers[row["rd"]] = result
        registers |= places.get(origin[pc], {})
        pc, later, before = pc + 1 if later is None else later, target, pc
    raise ValueError(f"the image does not end within {WALK_WORDS} words")


def _ports(moves):
    """Return the function that finds the move of the port that holds a range. The ports of an image share no byte."""
    ordered = sorted(moves)
    starts = [address for address, _, _ in ordered]
    if any(size < 1 or address + size > end for (address, size, _), end in zip(ordered, [*starts[1:], 1 << 64])):
        raise ValueError("the image has an empty port, or two ports that share a byte")

    def port(address, size):
        at = bisect_right(starts, address) - 1
        return ordered[at] if at >= 0 and address + size <= starts[at] + ordered[at][1] else None

    return port


def move_ports(code, abi, moves, design):
    """Rewrite the words that set each DMA's DRAM address, and return the words with the new addresses.

    MOVES holds (address, bytes, new) for each port. A constant moves as far as the addresses that start from it.
    """
    from merlin.contracts import isa

    modes, words, addresses, distances = design.isa["instructions"], [w for w, in struct.iter_unpack("<I", code)], [], {}
    if "loop" in abi and any("step" in p for p in abi["outputs"]):
        steps = {p["address"]: p["step"] for p in abi["outputs"] if "step" in p}
        moves = [(at + i, 64 if at in steps else size, dest + i) for at, size, dest in moves
                 for i in (range(0, size, steps[at]) if at in steps else [0])]
    port = _ports(moves)
    for constant, value in _walk(code, abi, design):
        word = constant[0][0]
        if (found := port(value, 1)) is None:
            raise ValueError(f"word {word}: a DMA at {value:#x} leaves the image's ports")
        distance = found[2] - found[0]
        if distances.setdefault(constant, distance) != distance:
            raise ValueError(f"word {word}: the ports of one range move apart")
        addresses.append(value + distance)
    for ((word, *low), value), distance in distances.items():
        new, register = value + distance, isa.decode(modes, words[word])[1]["rd"]
        words[word] = isa.encode(modes, "LUI", {"rd": register, "upper_immediate": (new + 0x800 >> 12) & 0xFFFFF})
        for word in low:
            words[word] = isa.encode(modes, "ADDI", {"rd": register, "rs1": register, "immediate": new & 0xFFF})
    return words, addresses


def moved_transfers(transfers, moves, strided=()):
    """Return the DMAs that an image ran as (operation, address, VMEM address, bytes) at its launch addresses."""
    port, moved = _ports(moves), []
    for row in transfers:
        address, size = row["addr"], row["bytes"]
        if (found := port(address, size)) is None:
            raise ValueError(f"a DMA of {size} bytes at {address:#x} leaves its port")
        offset = address - found[0]
        if found[0] in strided:
            step, halves = strided[found[0]]
            offset = row_offset(offset, step, halves)
        moved.append((row["op"], found[2] + offset, row["vmem"], size))
    return moved


def port_moves(abi, addresses):
    """Return (address, bytes, new address) for each port of an image that moves to ADDRESSES."""
    ports = [port for role in ("inputs", "outputs") for port in abi[role]]
    return [(port["address"], port["bytes"], address) for port, address in zip(ports, addresses, strict=True)]


def join_images(images, addresses, design, short=(), shortened=None):
    """Join IMAGES, (name, code, ABI) in order, with their ports at ADDRESSES. One image that stays keeps its words."""
    if short:
        try:
            return _join(images, addresses, design, short, shortened)
        except ValueError as error:
            print(f"keeping full transfers for {', '.join(name for name, _, _ in images)}, {error}", flush=True)
    if (len(images) == 1 and list(addresses[0]) == port_addresses(images[0][2])
            and not any("step" in port for port in images[0][2]["outputs"])):
        return images[0][1]
    return _join(images, addresses, design, (), None)


def _join(images, addresses, design, short, shortened):
    from merlin.contracts import isa
    from .compact_transfers import compact

    modes, joined, applied = design.isa["instructions"], [], []
    uses = Counter(at for row in addresses for at in row) if short else {}
    specs = {spec[1]: spec for spec in short if uses[spec[1]] == 1}
    for index, ((name, code, abi), new) in enumerate(zip(images, addresses, strict=True)):
        moves = port_moves(abi, new)
        try:
            words, placed = move_ports(code, abi, moves, design)
            moved = struct.pack(f"<{len(words)}I", *words)
            if [address for _, address in _walk(moved, abi, design, unmoved=code)] != placed:
                raise ValueError("a DMA of the moved words does not use its slot")
        except ValueError as error:
            raise ValueError(f"image {name}, {error}") from None
        candidates = [specs[at] for i, (_, size, at) in enumerate(moves) if at in specs
                      and specs[at][2] == size and specs[at][0] == (i >= len(abi["inputs"]))]
        if candidates:
            _ports([(at, size, at) for _, at, size, _ in candidates])
            trial, used = compact(code, moved, words, abi, design, candidates)
            if used:
                binary = struct.pack(f"<{len(trial)}I", *trial)
                if not _tool("check_delay_floors").check_floors(design, binary):
                    words, moved = trial, binary
                    applied.extend(used)
                else:
                    used = ()
            if len(used) < len(candidates):
                print(f"image {name} keeps {len(candidates) - len(used)} full transfers", flush=True)
        # An image may publish its completion before the body of its loop.
        decoded = _tool("check_delay_floors").decode_image(design, moved)
        end = [mode for mode, _ in decoded].index("ECALL") - 1
        if decoded[end][1]["csr"] != COMPLETION_CSR:
            raise ValueError(f"image {name} does not end by publishing its completion")
        # Each image waits for its own DMAs, so the next one may load what it stored.
        if (order := _tool("check_dma_ring").check_binary(moved))["status"] != "PASS":
            raise ValueError(f"image {name}, DMA order check failed at word {order['word']}: {order['reason']}")
        if index < len(images) - 1:
            rest = len(words) - end
            # The completion becomes a jump to the next image and its delay slot, or nothing when that image follows.
            words[end:end + 2] = [] if rest == 2 else [
                isa.encode(modes, "JAL", {"rd": 0, "immediate_10_1": rest & 0x3FF, "immediate_11": rest >> 10 & 1,
                                          "immediate_19_12": rest >> 11 & 0xFF, "immediate_20": rest >> 19}),
                isa.encode(modes, "ADDI", {"rd": 0, "rs1": 0, "immediate": 0})]
        joined += words
    code = struct.pack(f"<{len(joined)}I", *joined)
    if applied and len(code) > design.software["programming"]["image_capacity"]["imem_bytes"]:
        raise ValueError("shorter transfers exceed instruction memory")
    _tool("check_delay_floors").require_floors(design, code, "the launch of " + ", ".join(name for name, *_ in images))
    if shortened is not None:
        shortened.extend(applied)
    return code


def link_launch(calls, images, design, slots=None, addresses=None, reads=frozenset(), compact=None):
    """Join the images of adjacent calls, and give each of their tensors one place.

    A constant with a place in SLOTS stays there, and the loader writes it. ADDRESSES and READS are what `place_launches`
    returns for this launch. One image alone moves only for these.
    """
    names, members = tuple(map(symbol, calls)), [images[symbol(call)][0] for call in calls]
    fixed = slots.places(calls, images) if slots else [{}] * len(calls)
    kept = {address for places in addresses or () for address in places if address in KEPT}
    if addresses is None:
        addresses = _addresses(calls, members, fixed, members[0].abi["geometry"]["input_base"])
    taken, ports, inputs, constants, relayed, outputs = {}, [], {}, {}, {}, []
    for call, image, still, places in zip(calls, members, fixed, addresses, strict=True):
        abi, new = {}, iter(places)
        held = {i for start, _, piece in _pieces(image.abi) if start in still for i in piece}
        for role, values in (("inputs", call.arguments), ("outputs", call.results)):
            rows = [(value, dict(port, address=address))
                    for (value, port), address in zip(zip(values, image.abi[role], strict=True), new)]
            if len(calls) > 1 or places != port_addresses(image.abi):
                taken.update(((value, port["address"]), port["bytes"]) for value, port in rows
                             if port["address"] not in kept and "step" not in port)
            abi[role] = [port for _, port in rows]
            if role == "inputs":
                for i, (value, port) in enumerate(rows):
                    if value.owner not in calls and port["address"] not in kept:
                        if slots and (call, i) in slots.packed:
                            port["source_rows"] = slots.rows[value]
                            source = inputs if slots.packed[call, i] else relayed
                        else:
                            source = (relayed if (value, call) in reads or "step" in port else
                                      constants if i in held else inputs)
                        source.setdefault(port["address"], (value, port))
            else:
                outputs += [(value, port) for value, port in rows if port["address"] not in kept and any(
                    use.operation not in calls and (value, use.operation) not in reads for use in value.uses)]
        ports.append(abi)
    spans = sorted((address, size) for (_, address), size in taken.items())
    if any(start + size > after for (start, size), (after, _) in zip(spans, spans[1:])):
        raise ValueError("two tensors of a launch overlap")
    words = [(name, image.code, image.abi) for name, image in zip(names, members, strict=True)]
    addresses = list(map(port_addresses, ports))
    launch = Launch(names, b"", tuple(ports), tuple(inputs.values()), tuple(outputs), tuple(constants.values()),
                    tuple(relayed.values()),
                    values=tuple((*call.arguments, *call.results) for call in calls), kept=frozenset(kept))
    shortened = []
    short = compact(launch) if compact else ()
    code = join_images(words, addresses, design, short, shortened)
    return replace(launch, code=code, short=tuple(shortened))


def _addresses(calls, members, fixed, base, whole=False):
    """Return the address of each port of each image of a launch, with the pieces side by side from BASE but for the FIXED
    ones. An image alone at its own base keeps its addresses, gaps too, if it has no such piece and is not to be WHOLE."""
    if len(calls) == 1:
        abi, still = members[0].abi, fixed[0]
        if not still and not whole and base == abi["geometry"]["input_base"]:
            return [port_addresses(abi)]
        # It may read a tensor in two layouts, so each piece has its own place.
        ports, addresses = [*abi["inputs"], *abi["outputs"]], {}
        for start, size, piece in _pieces(abi):
            place = still.get(start, base)
            addresses.update((i, place + ports[i]["address"] - start) for i in piece)
            base += 0 if start in still else -(-size // SLOT_BYTES) * SLOT_BYTES
        return [[addresses[i] for i in range(len(ports))]]
    found = _placed([(call, image, (), still) for call, image, still in zip(calls, members, fixed, strict=True)], base)
    if None in found:
        raise ValueError(f"image {symbol(calls[found.index(None)])} needs a tensor of the launch in another place")
    return found


def _tool(name):
    if (tools := str(data_root() / "tools")) not in sys.path:
        sys.path.insert(0, tools)
    return import_module(name)
