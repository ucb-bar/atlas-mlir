"""The two forms of call that an image may hold, and the image with these calls written out in place.

A routine moves one block between DRAM and VMEM, line by line. The hub takes one access of a 64-byte DRAM line at a time and
works on four lines. The DMA engine sends the two halves of a line one after the other, so a command longer than half a
line waits for itself. The routine has commands of half a line on four lines under way, and moves the lower half of each
line first. It stands behind a word that does not run on into it. `JAL link` with SLOT in the delay slot enters it at its
first word, and it returns by `JALR x0, link, 1`, since the link names that slot. The slot can also hold the ADDI that
completes the address in DRAM.

A run is a part of the program that stands there once and is called wherever it belongs (call_runs.py). `JAL link` with a NOP
in the delay slot enters it, and it returns as a routine does. It holds no call itself.

A tool that follows an image writes the calls out first, and then needs no rule for a call or a return.
"""
from __future__ import annotations

from itertools import takewhile
import json
from pathlib import Path

NOP = 0x13
SLOT = 0x301067  # DELAY 3. A scalar load right before the call writes its register in that time, and nothing else may.
_HOST = json.loads((Path(__file__).resolve().parents[1] / "runtime/selected-host-map.json").read_text())
LINE, CHANNELS = _HOST["dram_line_bytes"], _HOST["dram_lines_in_flight"]  # The lines that the hub works on at once.
HALF = LINE // 2  # The loop of load-atlas-lines loads this much at a time too.
GROUP = LINE * CHANNELS  # The bytes whose half lines one pass of the loop of a routine moves.
TILE = 32 * LINE  # The rows of a tile, a line each.
REACH = 2048 - HALF  # The most half lines, in bytes, that one ADDI goes ahead, since it adds less than 2 KiB.
LOAD, STORE = 0x7B, 0x200007B  # The commands without their fields.
_JAL, _BRANCH, _BNE, _JALR, _WAIT = 0x6F, 0x63, 0x1063, 0x67, 0x200007F
WAITS = [_WAIT | channel << 12 for channel in range(CHANNELS)]
_HALTS = 0x73, 0x100073
_REPEAT = 2  # A repeated row loads just two half-lines.


def _distance(word):
    """The words from a JAL or a branch to its target."""
    if word & 0x7F == _JAL:
        value, bits = (word >> 21 & 0x3FF) | (word >> 20 & 1) << 10 | (word >> 12 & 0xFF) << 11 | (word >> 31) << 19, 20
    else:
        value, bits = (word >> 8 & 15) | (word >> 25 & 63) << 4 | (word >> 7 & 1) << 10 | (word >> 31) << 11, 12
    return value - (value >> bits - 1 << bits)


def aimed(word, distance):
    """A JAL or a branch with another distance."""
    bits = 20 if word & 0x7F == _JAL else 12
    if not -(1 << bits - 1) <= distance < 1 << bits - 1:
        raise ValueError(f"a branch over {distance} words, with the calls written out")
    if bits == 20:
        return word & 0xFFF | (distance & 0x3FF) << 21 | (distance >> 10 & 1) << 20 | (distance >> 11 & 0xFF) << 12 | (
            distance >> 19 & 1) << 31
    return word & 0x1FFF07F | (distance & 15) << 8 | (distance >> 4 & 63) << 25 | (distance >> 10 & 1) << 7 | (
        distance >> 11 & 1) << 31


def call(link, distance):
    return aimed(_JAL | link << 7, distance)


def add(rd, rs1, immediate):
    return NOP | rd << 7 | rs1 << 15 | (immediate & 0xFFF) << 20


def completed(register):
    """The ADDI, still of 0, that completes the address that a LUI states in REGISTER."""
    return NOP | register << 7 | register << 15


def routine(command, registers, step=LINE, halves=False):
    """The words that move a block of a multiple of GROUP bytes. They change the last six of the REGISTERS.

    A line in DRAM starts STEP bytes after the one before. With HALVES the block is one tile with a row in each line, and
    VMEM has the first halves of all rows before the second ones. STEP zero repeats one aligned input row.
    """
    dram, vmem, size, link, half, host, local, left, again = registers
    ahead, second = (HALF // 4, TILE // 8) if halves else (LINE // 4, HALF // 4)
    fields = (host << 15 | local << 7 if command == LOAD else host << 7 | local << 15) | half << 20

    if not step:
        if command != LOAD or not halves:
            raise ValueError("a repeated row needs a load of BF16 column halves")

        # DMA uses word addresses. After the VSTORE floor, repeat each word using byte addresses.
        def store(src, offset):
            return (offset >> 5) << 25 | src << 20 | local << 15 | (offset & 31) << 7 | 0x2023

        copies = [store(reg, offset + row * HALF) for offset, reg in ((0, half), (TILE // 2, host))
                  for row in range(1, TILE // LINE)]
        spread = [0x2003 | local << 15 | half << 7, SLOT, 0x40002003 | local << 15 | host << 7, SLOT,
                  *copies, add(local, local, 4)]
        return [add(half, 0, HALF), add(host, dram, 0), add(local, vmem, 0), add(again, 0, _REPEAT),
                add(left, size, 0), _WAIT, LOAD | fields, add(host, host, HALF), add(local, local, second),
                _WAIT | 1 << 12, LOAD | 1 << 12 | fields, _WAIT, _WAIT | 1 << 12,
                34 << 20 | 0x1067, 0x201013 | vmem << 15 | local << 7, add(left, local, HALF), *spread,
                aimed(_BNE | local << 15 | left << 20, -len(spread)), NOP, _JALR | link << 15 | 1 << 20, NOP]

    steps = [add(host, host, min(REACH, step - at)) for at in range(0, step, REACH)]
    lines = [word for channel, wait in enumerate(WAITS) for word in (
        *steps, wait, command | channel << 12 | fields, add(local, local, ahead))][len(steps):]
    inner = [*lines, *steps[1:], add(left, left, -GROUP), aimed(_BNE | left << 15, -len(lines) - len(steps)), steps[0]]
    # Once from the first byte, and once more for the upper half of each line. The word behind a branch is in its delay slot.
    return [add(half, 0, HALF), add(host, dram, 0), add(local, vmem, 0), add(again, 0, 1),
            add(left, size, 0), *inner, add(host, dram, HALF), add(local, vmem, second),
            aimed(_BNE | again << 15, -len(inner) - 3), add(again, 0, 0),
            *WAITS, _JALR | link << 15 | 1 << 20, NOP]


SIZE = len(routine(LOAD, range(1, 10)))


def routine_form(body, link):
    """The registers, the step, and the halves of the routine that BODY can only be, if a call with LINK goes there."""
    half, host, local, again, left = (word >> 7 & 31 for word in body[:5])
    dram, vmem, size = (body[at] >> 15 & 31 for at in (1, 2, 4))
    registers = (dram, vmem, size, link, half, host, local, left, again)
    if body[3] >> 20 == _REPEAT:
        return registers, 0, True
    step = sum(word >> 20 for word in takewhile(lambda word: word & 0x7F == NOP, body[8:]))
    return registers, step, body[7] >> 20 == HALF // 4


def _routines(words):
    """Return {call: first word of its routine or run} and {word in one: its first word}, and check the form of each call and
    return."""
    jumps = {pc: pc + _distance(word) for pc, word in enumerate(words) if word & 0x7F in (_JAL, _BRANCH)}
    calls = {pc: target for pc, target in jumps.items() if words[pc] & 0x7F == _JAL and words[pc] >> 7 & 31}
    returns, inside, runs = {pc for pc, word in enumerate(words) if word & 0x707F == _JALR}, {}, {}

    def need(good, pc, why):
        if not good:
            raise ValueError(f"word {pc}: {why}")

    for pc, first in calls.items():
        body, slot = words[max(first, 0):], words[pc + 1:pc + 2]
        if run := slot == [NOP]:
            last = min((at for at in returns if at >= first), default=first - 2)
            body = body[:last + 2 - first]
            need(body[-1:] == [NOP] and last - 1 not in jumps and not calls.keys() & {*range(first, last)}, pc,
                 "a JAL that links calls no run")
        else:
            need(len(body) >= SIZE, pc, "a JAL that links calls no routine")
            registers, *form = routine_form(body, words[pc] >> 7 & 31)
            need(len({0, *registers}) == 10 and (form[0] or body[3] >> 20 == _REPEAT), pc, "a JAL that links calls no routine")
            need(form[0] or body[6] & STORE == LOAD, pc, "a repeated row must be a load")
            good = routine(body[6] & STORE, registers, *form)
            body = body[:len(good)]
            need(body == good, pc, "a JAL that links calls no routine")
        need(all(inside.setdefault(at, first) == first for at in range(first, first + len(body))), pc, "a call goes into a run")
        # In numbers of its own, since the comparison above would follow a fault in `routine`.
        need(body[-2] == 0x100067 | (words[pc] >> 7 & 31) << 15, pc, "a routine returns to another word than the one behind the slot")
        need((run or slot == [SLOT] or [word & 0xFFFFF for word in slot] == [completed(registers[0])]) and pc - 1 not in jumps
             and pc - 1 not in returns and runs.setdefault(first, run) == run, pc,
             "a call has another word in its delay slot, or is in one")
        ends = first > 0 and words[first - 1] in _HALTS and first - 2 not in jumps
        need(ends or first > 1 and (first - 2 in returns or words[first - 2] & 0xFFF == _JAL), first,
             "the word before a routine runs on into it")
    for pc in returns:
        need(pc in inside, pc, "JALR target is unknown")
    for pc, target in jumps.items():
        need(pc in calls or inside.get(pc) == inside.get(target), pc, "a jump into or out of a routine")
        need(target - 1 not in calls and target - 1 not in returns, pc, "a jump to the delay slot of a call")
    return calls, inside


def written_out(words, once=False, callers=None):
    """Return the words with each call replaced by what it calls, and the word that each of them comes from.

    The JAL and the JALR become NOPs, which take the same cycle. With ONCE the loops of a routine run once, so that the time
    through it is a lower bound and nothing splits the block around a call. A run keeps the loops of the program, and the four
    NOPs of its call come from the JAL and its slot.
    """
    if not any(word & 0x707F == _JALR for word in words):
        return list(words), range(len(words))
    calls, inside = _routines(words)
    flat, origin, starts = [], [], {}
    for pc, word in enumerate(words):
        if pc in inside:
            continue
        starts[pc] = len(flat)
        flat.append(NOP if pc in calls else word)
        origin.append(pc)
        if first := calls.get(pc - 1):
            body = [at for at, start in inside.items() if start == first]
            if callers is not None and word != NOP:
                callers.update((at, pc - 1) for at in range(len(flat), len(flat) + len(body)))
            single = once and word != NOP
            flat += [NOP if words[at] & 0x707F == _JALR or single and words[at] & 0x7F == _BRANCH else words[at] for at in body]
            origin += body if word != NOP else [*body[:-2], pc, pc]
    starts[len(words)] = len(flat)
    for pc, at in starts.items():
        if pc < len(words) and pc not in calls and words[pc] & 0x7F in (_JAL, _BRANCH):
            target = pc + _distance(words[pc])
            if target not in starts:
                raise ValueError(f"word {pc}: redirect leaves the program")
            try:
                flat[at] = aimed(words[pc], starts[target] - at)
            except ValueError as error:
                raise ValueError(f"word {pc}: {error}") from None
    return flat, origin
