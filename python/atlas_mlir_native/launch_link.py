"""Link adjacent compiled images into one launch, so the host starts Atlas once for all of them.

Each image is compiled and checked alone at its own port addresses. A launch gives each port an address in DRAM or VMEM, so
an image reads what an earlier one stored, and moves the port addresses there. A counted loop steps through its
ports from one constant, so the ports of a range that `loop` names in the ABI move as one piece.
"""
from bisect import bisect_right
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
    relayed: tuple = ()  # The (value, port) pairs that an earlier launch stored in place, or that stand in an input.
    values: tuple = ()  # The values that the call of each image reads and then those that it makes, in port order.
    kept: frozenset = frozenset()  # The addresses of the tiles in VMEM, which the host never reads or writes.

    @property
    def stored(self):
        return [port for abi in self.ports for port in abi["outputs"] if port["address"] not in self.kept]

    @property
    def record(self):
        """What a verifier needs to join the images again and compare the bytes."""
        return dict(images=list(self.symbols), addresses=list(map(port_addresses, self.ports)), steps=[
                        [[i, port["step"]] for i, port in enumerate(abi["inputs"]) if "step" in port] for abi in self.ports],
                    sha256=sha256(self.code).hexdigest())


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


def in_place(image, steps, design):
    """Return IMAGE with words that load each input in STEPS from rows that lie that many bytes apart at any place.

    That takes an input that one call of the transfer routine loads, and no other word. The call gets a routine with the step,
    and its delay slot completes the address if the LUI has no ADDI. The port gets the step, all its bytes from the first row
    to the last one, and an address behind the others. Any other input keeps its port.
    """
    if not steps or _can_move("with rows apart", image, design) is None:
        return image
    transfer, loads, moved, forms, routines = _tool("transfer_calls"), {}, {}, {}, {}
    before, after = [], []
    words, ports = [w for w, in struct.iter_unpack("<I", image.code)], [*image.abi["inputs"], *image.abi["outputs"]]
    for constant, address in _walk(image.code, image.abi, design, moves=before):
        loads.setdefault(constant, []).append(address)
    calls, inside = transfer._routines(words)
    runs = {first for pc, first in calls.items() if words[pc + 1] == transfer.NOP}
    calls, inside = ({at: first for at, first in row.items() if first not in runs} for row in (calls, inside))
    new, end = words[:min(inside, default=0)], max(p["address"] + p["bytes"] for p in ports)
    for i, step in steps.items():
        port, start = ports[i], ports[i]["address"]
        tile = range(start, start + transfer.TILE, transfer.HALF)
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
        forms[call] = step, port["layout"] == "bf16_column_halves"
        for number, at in enumerate(tile):
            half, row = divmod(number, 32) if forms[call][1] else divmod(number, 2)[::-1]
            moved[at] = end + row * step + half * transfer.HALF
        ports[i] = dict(port, address=end, bytes=step * 31 + 64, step=step)
        end += ports[i]["bytes"]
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
    count = len(image.abi["inputs"])
    try:
        result = replace(image, code=struct.pack(f"<{len(new)}I", *new),
                         abi=dict(image.abi, inputs=ports[:count], outputs=ports[count:]))
        places = [port["address"] + 32 * ("step" in port) for port in ports]
        join_images([("with rows apart", result.code, result.abi)], [places], design)
        _walk(result.code, result.abi, design, moves=after)
    except (ValueError, struct.error) as error:
        print(f"{error}, so its inputs keep their ports", flush=True)
        return image
    # The next call may be another one than the one that loads the tile, so each place in VMEM has to get the same half lines
    # in the same order, and has to be known.
    right, place = [(at, moved.get(address, address)) for at, address in before], operator.itemgetter(0)
    return result if None not in dict(right + after) and sorted(after, key=place) == sorted(right, key=place) else image


class ConstantSlots:
    """One read-only place for each piece of constants that a movable image reads, so that the host does not copy it.

    CONSTANTS holds the entry's constant arguments. A constant that two images read in other layouts, or as a tile and in
    the range of a loop, has a slot for each. The slots end at END, and a slot has its address once every launch is added.
    A tile whose rows stand in an input of the program is no part of a launch either, and WHERE has the place of each.
    MOVES has what `_can_move` returns for each image, and one that cannot move has no slots.
    """

    def __init__(self, constants, end, moves):
        self.constants, self.end, self.bytes, self.slots, self.moves = frozenset(constants), end, 0, {}, moves
        self.where = {}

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
    live, placed = {}, {}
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
        if slots and any(end > slots.base for _, end in spans):
            raise ValueError(f"{slots.bytes} bytes of constants leave too little device memory for a launch")
        for call, image, at in zip(calls, members, placed[number], strict=True):
            live.update((value, (address, address + port["bytes"])) for value, port, address in zip(
                call.results, image.abi["outputs"], at[len(call.arguments):], strict=True) if value in last)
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


def _walk(code, abi, design, used=None, moves=None, unmoved=None, copies=False):
    """Run the scalar words of an image, and return (constant, address) for each DMA that it executes, in order.
    USED takes the VMEM bytes (start, end) of each access, or None where they are not known.
    MOVES takes (VMEM byte, address) for each half line of a DMA, or None in place of a byte that is not known.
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
    # A call of a transfer routine runs the routine in its place.
    flat, origin = _tool("transfer_calls").written_out([word for word, in struct.iter_unpack("<I", code)])
    code = struct.pack(f"<{len(flat)}I", *flat)
    decoded = checker.decode_image(design, code)
    targets = checker.branch_targets(decoded, code)
    if (halts := [name for name, _ in decoded].count("ECALL")) != 1:
        raise ValueError(f"the image has {halts} ECALL words and not one")
    base, nothing = abi["geometry"]["input_base"], (None, (), False)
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
        elif name == "ADDI" and a is not None:
            whole = first and fresh and row["rd"] == row["rs1"]
            value = a + _signed(row["immediate"], 12) & 0xFFFFFFFF
            result = value, ((*first[0], origin[pc]), value) if whole else first, False
        elif name == "ADD" and None not in (a, b) and not (first and second):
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
            if address is None or not constant:
                raise ValueError(f"word {origin[pc]}: a DMA address does not start from a constant")
            if registers.get(row["size_register"], nothing)[0] is None:
                raise ValueError(f"word {origin[pc]}: a DMA size is not known")
            found.append((constant, address))
            if moves is not None:
                span = checker.vmem_span(design.software["configuration"], name, row, lambda n: registers.get(n, nothing)[0])
                moves += [(at, address + at - span[0]) for at in range(*span, 32)] if span else [(None, address)]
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


def moved_transfers(transfers, moves):
    """Return the DMAs that an image ran as (operation, address, VMEM address, bytes) at its launch addresses."""
    port, moved = _ports(moves), []
    for row in transfers:
        address, size = row["addr"], row["bytes"]
        if (found := port(address, size)) is None:
            raise ValueError(f"a DMA of {size} bytes at {address:#x} leaves its port")
        moved.append((row["op"], found[2] + address - found[0], row["vmem"], size))
    return moved


def port_moves(abi, addresses):
    """Return (address, bytes, new address) for each port of an image that moves to ADDRESSES."""
    ports = [port for role in ("inputs", "outputs") for port in abi[role]]
    return [(port["address"], port["bytes"], address) for port, address in zip(ports, addresses, strict=True)]


def join_images(images, addresses, design):
    """Join IMAGES, (name, code, ABI) in order, with their ports at ADDRESSES. One image that stays keeps its words."""
    from merlin.contracts import isa

    if len(images) == 1 and list(addresses[0]) == port_addresses(images[0][2]):
        return images[0][1]
    modes, joined = design.isa["instructions"], []
    for index, ((name, code, abi), new) in enumerate(zip(images, addresses, strict=True)):
        try:
            words, placed = move_ports(code, abi, port_moves(abi, new), design)
            moved = struct.pack(f"<{len(words)}I", *words)
            if [address for _, address in _walk(moved, abi, design, unmoved=code)] != placed:
                raise ValueError("a DMA of the moved words does not use its slot")
        except ValueError as error:
            raise ValueError(f"image {name}, {error}") from None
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
    _tool("check_delay_floors").require_floors(design, code, "the launch of " + ", ".join(name for name, *_ in images))
    return code


def link_launch(calls, images, design, slots=None, addresses=None, reads=frozenset()):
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
    code = join_images([(name, image.code, image.abi) for name, image in zip(names, members, strict=True)],
                       list(map(port_addresses, ports)), design)
    return Launch(names, code, tuple(ports), tuple(inputs.values()), tuple(outputs), tuple(constants.values()),
                  tuple(relayed.values()),
                  values=tuple((*call.arguments, *call.results) for call in calls), kept=frozenset(kept))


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
