"""Shorten whole-tile transfer calls without changing the port or VMEM layout."""

from collections import defaultdict
from itertools import groupby

from .launch_link import _tool, _walk


def live_lines(rows, width, halves):
    """The live 32-byte lines of a 32 by 32 BF16 tile."""
    return sum(1 << (part * 32 + row if halves else row * 2 + part)
               for part in range(2) if width > part * 32 for row in range(rows))


def omitted(specs, direction):
    """The half lines that a shortened launch leaves out, in DRAM."""
    return {address + i * 32 for op, address, size, mask in specs if op == direction
            for i in range(size // 32) if not mask >> i & 1}


def _runs(lines):
    for _, group in groupby(enumerate(lines), lambda item: item[1] - item[0]):
        values = [line for _, line in group]
        yield values[0], len(values)


def _clear(transfer, pointer):
    return [0x2023 | pointer << 15 | offset << 7 for offset in range(0, 32, 4)] + [transfer.add(pointer, pointer, 32)]


def _body(transfer, command, registers, halves, size, mask, slot):
    dram, vmem, _, link, half, host, local, left, _ = registers
    add, waits = transfer.add, transfer.WAITS

    def loop(body, count):
        if count == 1:
            return body
        branch = transfer.aimed(0x1063 | left << 15, -len(body) - 1)
        return [add(left, 0, count), *body, add(left, left, -1), branch, transfer.NOP]

    words = [slot, add(half, 0, 32)]
    fields = (host << 7 | local << 15 if command == transfer.STORE else host << 15 | local << 7) | half << 20
    for parity in range(2):
        local_start, local_step = (parity * (size // 8), 8) if halves else (parity * 8, 16)
        for start, count in _runs(row for row in range(size // 64) if mask >> (2 * row + parity) & 1):
            words += [add(host, dram, start * 64 + parity * 32), add(local, vmem, local_start + start * local_step)]
            groups, tail = divmod(count, len(waits))

            def batch(n):
                return [word for channel in range(n) for word in
                        (waits[channel], command | channel << 12 | fields, add(host, host, 64), add(local, local, local_step))]

            if groups:
                words += loop(batch(len(waits)), groups)
            if tail:
                words += batch(tail)
    words += waits
    if command == transfer.LOAD:
        # A removed input line was zero. Restore exactly those bytes even when a previous image used the VMEM slot.
        missing = (i % 2 * (size // 64) + i // 2 if halves else i for i in range(size // 32) if not mask >> i & 1)
        for start, count in _runs(sorted(missing)):
            words += [0x201013 | host << 7 | vmem << 15, add(host, host, start * 32)]
            words += loop(_clear(transfer, host), count)
        words.append(0x2801067)
    return [*words, 0x100067 | link << 15, transfer.NOP]


def compact(code, moved, words, abi, design, specs):
    """Specialize only calls whose every execution has the same shape and whose ports have no other users."""
    tool = _tool("transfer_calls")
    calls, inside = tool._routines(words)
    if not inside or len(inside) != len(words) - min(inside):
        return words, ()
    forms = {pc: tool.routine_form(words[first:], words[pc] >> 7 & 31)
             for pc, first in calls.items() if words[pc + 1] != tool.NOP}
    lines = {at: spec for spec in specs for at in range(spec[1], spec[1] + spec[2], 32)}
    seen = defaultdict(set)

    def visit(pc, write, address, size, reg):
        # A load of even one output line may observe a previous store. Refuse ambiguous footprints too.
        spec = lines.get(address)
        if size != 32 or address % 32:
            raise ValueError("unproven tile access")
        seen[pc].add(spec)
        if spec and pc in forms and write == spec[0]:
            registers, step, _ = forms[pc]
            if (step == 64 and reg(registers[0]) == spec[1] and reg(registers[2]) == spec[2]):
                return
        seen[pc].add(None)

    _walk(moved, abi, design, unmoved=code, transfer=visit)
    kept = {pc: next(iter(uses))[2:] for pc, uses in seen.items()
            if None not in uses and len({spec[2:] for spec in uses}) == 1}
    applied = {spec for pc in kept for spec in seen[pc]}
    if not applied or any(applied & uses for pc, uses in seen.items() if pc not in kept):
        return words, ()
    rebuilt, blocks = words[:min(inside)], {}
    for pc, first in calls.items():
        if pc in kept:
            registers, _, halves = forms[pc]
            body = _body(tool, words[first + 6] & tool.STORE, registers, halves, *kept[pc], words[pc + 1])
            rebuilt[pc + 1] = tool.NOP
        else:
            body = [words[i] for i, start in inside.items() if start == first]
        key = tuple(body)
        if key not in blocks:
            blocks[key] = len(rebuilt)
            rebuilt += body
        rebuilt[pc] = tool.call(words[pc] >> 7 & 31, blocks[key] - pc)
    return rebuilt, [spec for spec in specs if spec in applied]
