"""Replace each eligible DMA command of 1 KiB or more by a call of the routine of transfer_calls.py.

Every other word stays, also the DELAY before a command and the wait behind it, and a call right behind a VSTORE to its
bank, or when one of the two addresses is not known, gets a DELAY. So two instructions without a call between them keep
their distance, and a call takes longer than any instruction is at work. The routine first waits for its four channels
and ends when its own transfers have ended, so each wait of the program still stands behind all that it is for.
"""
from __future__ import annotations

import struct

from atlas_issue_rules_table import read_table
from check_delay_floors import (
    _HALTS, _SCALAR_LOADS, _SCALAR_STORES, _registers, _signed12, branch_targets, decode_image, floors, vmem_span)
from merlin.contracts import isa
from transfer_calls import _BRANCH, _JAL, GROUP, LOAD, SLOT, STORE, _distance, _routines, aimed, call, completed, routine, written_out

LEAST = 1024
_MOVES = {"DMA_LOAD_ANY": LOAD, "DMA_STORE_ANY": STORE}
_LOADED = "loaded"  # In place of the number of a register that a scalar load or a counter may have set.


class _Program:
    """The decoded words of an image, and what its scalar registers hold."""

    def __init__(self, design, image):
        rows = {row["id"]: row for row in design.isa["instructions"]}
        self.words = decode_image(design, image)
        self.targets = branch_targets(self.words, image)
        self.read, self.written = ([{index for file, index in _registers(rows[name], operands, access) if file == "scalar_register"}
                                    for name, operands in self.words] for access in ("read", "write"))

    def after(self, pc):
        """The words that can follow a word. A redirect goes on from its delay slot."""
        if self.words[pc][0] in _HALTS:
            return []
        if pc - 1 in self.targets:
            return [self.targets[pc - 1]] + [pc + 1] * (self.words[pc - 1][0] != "JAL")
        return [pc + 1]

    def numbers(self):
        """The number that each register holds before each word, if it is the same on every path. None at a word that no
        path reaches. A register that a load sets anew holds the new value for every reader, or strict Penguin refuses it."""
        found, work = [None] * (len(self.words) + 1), [(0, {0: 0})]
        while work:
            pc, now = work.pop()
            if (held := found[pc]) is not None:
                loaded = [r for r in {*held, *now} if _LOADED in (held.get(r), now.get(r))]
                now = dict(held.items() & now.items()) | dict.fromkeys(loaded, _LOADED)
            if now == held:
                continue
            found[pc] = now
            if pc == len(self.words):
                continue
            (name, row), value = self.words[pc], None
            if name in _SCALAR_LOADS or name.startswith("CSR") or any(now.get(r) == _LOADED for r in self.read[pc]):
                value = _LOADED
            elif name == "LUI":
                value = row["upper_immediate"] << 12
            elif name == "ADDI" and row["rs1"] in now:
                value = now[row["rs1"]] + _signed12(row["immediate"]) & 0xFFFFFFFF
            now = {r: held for r, held in now.items() if r not in self.written[pc]}
            if value is not None:
                now |= dict.fromkeys(self.written[pc], value)
            work += [(to, now) for to in self.after(pc)]
        return found

    def live(self):
        """The scalar registers that some path from a word reads before it writes them."""
        live, changed = [set() for _ in range(len(self.words) + 1)], True
        while changed:
            changed = False
            for pc in reversed(range(len(self.words))):
                before = set().union(*(live[to] for to in self.after(pc))) - self.written[pc] | self.read[pc]
                changed |= before != live[pc]
                live[pc] = before
        return live


def _behind_store(design, words, numbers, pc):
    """Whether the word before a command is a VSTORE to the bank of the command, or one of them has an unknown address."""
    if pc == 0 or words[pc - 1][0] != "VSTORE" or numbers[pc - 1] is None:
        return False
    configuration = design.software["configuration"]
    stored, moved = (vmem_span(configuration, *words[at], numbers[at].get) for at in (pc - 1, pc))
    bank = configuration["vmem_bank_bytes"]
    return None in (stored, moved) or moved[0] // bank <= stored[0] // bank <= (moved[1] - 1) // bank


def call_blocks(design, image):
    """Replace commands by calls. Return the new image, the place of each call and of each routine, and the new place of
    each word. An image that keeps its words comes back with the reason and None.

    No word count decides here, since a call pays by time. A block of 1 KiB saves about 5,400 cycles of the chip as a load
    and 3,600 as a store, and the 33 words of its routine take about 2,500 to load.
    """
    program = _Program(design, image)
    words, numbers = program.words, program.numbers()

    def kept(why):
        return image, why, None

    if any(name in ("AUIPC", "JALR") or name == "JAL" and row["rd"] for name, row in words):
        return kept("a word depends on its own place")
    if numbers[-1] is not None:
        return kept("a path runs on past the last word")
    # A scalar load writes its register in the third cycle behind it. If a JAL writes its link in that cycle, the load has
    # the only write port and the link is lost (ScalarCore.scala:467 and 471 to 473). A wait or a DELAY between them may
    # bring that about. Right behind the load nothing stands between, and SLOT is long enough.
    near, barred = {pc for pc, (name, _) in enumerate(words) if name in _SCALAR_LOADS}, set()
    for step in range(3):
        near = {to for pc in near for to in program.after(pc) if to < len(words)}
        barred |= near if step else set()
    sites = {}
    for pc, (name, row) in enumerate(words):
        if numbers[pc] is None:
            continue
        if (name in _SCALAR_LOADS or not program.written[pc]) and _LOADED in (
                numbers[pc].get(r) for r in ({row["rs1"]} if name in _SCALAR_STORES else program.read[pc])):
            return kept("a loaded value may reach a branch or an address, so no run shows every path")
        if name in _MOVES and pc - 1 not in program.targets and pc not in barred:
            registers = tuple(row[f"{field}_register"] for field in ("host_address", "local_address", "size"))
            size = numbers[pc].get(registers[2])
            if size and size >= LEAST and size % GROUP == 0:
                sites[pc] = registers
    if len(set(sites.values())) != 1:
        return kept("the commands do not share their registers" if sites else "no command that a call can replace")
    (block,), live = set(sites.values()), program.live()
    free = [r for r in range(1, 32) if r not in block and not any(r in live[pc + 1] for pc in sites)][:6]
    if len(free) < 6:
        return kept("no six registers are free at every call")
    # A VSTORE takes its bank only some cycles after its issue, so a command right behind it still goes before. The first
    # command of a routine comes later and would meet it. So such a call waits until the bank is free again, less the cycles in
    # which the VSTORE and the DELAY issue.
    clear = isa.encode(design.isa["instructions"], "DELAY", {"cycles": floors(read_table(), design).banks["VSTORE"] - 2})
    code, places, calls, routines = [], [], [], {}
    # Whether a LUI alone states the address in DRAM, on the only way to this word. Then the slot has its ADDI, so that the
    # linker can choose any place. Elsewhere it could run more than once for one LUI.
    alone, turns = False, {*program.targets.values()}
    for pc, (word,) in enumerate(struct.iter_unpack("<I", image)):
        if pc in sites and _behind_store(design, words, numbers, pc):
            code.append(clear)
        places.append(len(code))
        alone = alone and pc not in turns
        code.append(word)
        if pc in sites:
            code.append(completed(block[0]) if alone and words[pc - 1][0] not in _SCALAR_LOADS else SLOT)
        if block[0] in program.written[pc]:
            alone = words[pc][0] == "LUI"
    for name in sorted({words[pc][0] for pc in sites}):
        routines[name] = len(code)
        code += routine(_MOVES[name], (*block, *free))
    try:
        for pc, target in program.targets.items():
            code[places[pc]] = aimed(code[places[pc]], places[target] - places[pc])
        for pc in sites:
            calls.append(places[pc])
            code[places[pc]] = call(free[0], routines[words[pc][0]] - places[pc])
        written_out(code)
    except ValueError as error:
        return kept(str(error))
    return struct.pack(f"<{len(code)}I", *code), {"calls": calls, "routines": sorted(routines.values())}, places


def check_blocks(design, before, after):
    """Refuse AFTER unless it has the words of BEFORE in order, with calls in place of transfers and a DELAY at most before a call,
    and no call writes a register that the program still reads.

    `check_calls` counts the moves of each transfer, and the length of the DELAY is left to it. Its random operands hide many
    vector words, a lost wait, and a register in use. `live` also chooses the registers of `call_blocks`, so a fault in it stays
    unseen.
    """
    old, new = ([word for word, in struct.iter_unpack("<I", image[:len(image) & -4])] for image in (before, after))
    (calls, inside), live = _routines(new), _Program(design, before).live()
    places, at = [], 0
    for word in old:
        at += at + 1 in calls and new[at] & 0xFFFFF == SLOT & 0xFFFFF and word & 0x7F == LOAD
        places.append(at)
        at += 1 + (at in calls)
    if 4 * (at + len(inside)) != len(after) or min(inside, default=at) != at:
        raise ValueError("the image with calls has more or fewer words than the program")
    for pc, word in enumerate(old):
        place = places[pc]
        if word & 0x7F in (_JAL, _BRANCH):
            word = aimed(word, places[pc + _distance(word)] - place)
        if word & 0x7F != LOAD if place in calls else word != new[place]:
            raise ValueError(f"word {place}: another word than the program had")
        # The call writes its link, and the first five words of its routine write every other register that it changes.
        if place in calls and live[pc + 1] & {new[n] >> 7 & 31 for n in (place, *range(calls[place], calls[place] + 5))}:
            raise ValueError(f"word {place}: the call writes a register that the program reads behind it")
