#!/usr/bin/env python3
"""Refuse Atlas programs that may issue DMA launch n before launch n - 7 completes.

The DMA writes launch n into command-ring slot n mod 8 without checking that the
slot is free, and formal verification found that a store still live when the
dispatch pointer wraps back to its slot is read from VMEM twice. The rule that
passed formal is an order rule: launch n issues only after launch n - W is known
complete, where W is the target's DMA command slots (runtime/selected-host-map.json)
minus one. A launch is known complete after a DMA.WAIT on its channel while it is
that channel's only launch not yet known complete.

This check reads only instruction words. It decodes the words control can reach
with the selected RTL BitPats (docs/selected-variant-inventory.json), follows
every branch both ways (one way when it compares a register with itself), with
one delay slot after each branch and JAL, and refuses
a JALR, since its target is unknown. A program starts with every earlier launch
complete and must end (ECALL, EBREAK, or the last word) with every launch known
complete, so programs the host runs one after another, such as the regions of one
application, cannot carry a live launch across their boundary.

Run it over raw little-endian words (.bin), one hex word per line (.hex), or an
ELF, whose Atlas programs are the symbols named atlas_image_<sha256> (compiled
deployments) or atlas_program (hand-written baremetal tests); --symbol selects
others. Exit status: 0 if every program passes, 1 if any is refused, 2 if an
input cannot be read.

    python3 tools/check_dma_ring.py kit/host.elf out/region/program.bin
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys

if __package__:
    from .check_program_decode import _mask, _operands
    from .check_variant_inventory import INVENTORY
else:
    from check_program_decode import _mask, _operands
    from check_variant_inventory import INVENTORY

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOST_MAP = ROOT / "runtime/selected-host-map.json"
DEFAULT_SYMBOLS = r"atlas_image_[0-9a-f]{64}|atlas_program"
STATE_LIMIT = 1 << 18


class Unreadable(ValueError):
    """The input is not a program this check can read."""


def launch_window(host_map: pathlib.Path = HOST_MAP) -> int:
    """Launches that may be in flight at once: the declared command slots minus one."""
    slots = json.loads(pathlib.Path(host_map).read_text()).get("dma_command_slots")
    if type(slots) is not int or slots < 2:
        raise Unreadable(f"{host_map} declares no DMA command slots")
    return slots - 1


def _decoder(inventory: dict):
    patterns = [(row, *_mask(row["rtl_bitpat"])) for row in inventory["variants"]]

    def decode(word: int) -> tuple[str, dict]:
        matches = [row for row, mask, value in patterns if word & mask == value]
        if len(matches) != 1:
            raise Unreadable(f"word 0x{word:08x} has {len(matches)} selected RTL decode modes")
        fields = dict(matches[0]["mode_attrs"])
        fields.update(_operands(matches[0]["dialect_op"], word, fields))
        return matches[0]["dialect_op"], fields

    return decode


def check_words(words: list[int], window: int, inventory: dict) -> dict:
    """PASS, or REFUSED with the first word found that breaks the rule and why."""
    decode = _decoder(inventory)
    decoded: dict[int, tuple[str, dict]] = {}

    def at(pc: int) -> tuple[str, dict]:
        if pc not in decoded:
            try:
                decoded[pc] = decode(words[pc])
            except Unreadable as error:
                raise Unreadable(f"word {pc}: {error}") from None
        return decoded[pc]

    # A state lists the launches not known complete, oldest first, as (word,
    # channel, complete) back to the oldest one still pending. Anything older is
    # complete, so leading complete entries carry no information and are dropped.
    def trim(state):
        while state and state[0][2]:
            state = state[1:]
        return state

    def refused(pc, why):
        return dict(status="REFUSED", word=pc, reason=why, launches=len(launch_words))

    def step(pc, state):
        """The state after word pc, or a refusal string."""
        operation, fields = at(pc)
        if operation == "atlas.dma":
            if len(state) >= window and not state[-window][2]:
                old = state[-window]
                return (f"DMA launch on channel {fields['channel']} may issue while the launch {window} "
                        f"earlier (word {old[0]}, channel {old[1]}) is not known complete; add its DMA.WAIT first")
            launch_words.add(pc)
            return trim(state + ((pc, fields["channel"], False),))
        if operation == "atlas.dma_wait":
            live = [i for i, entry in enumerate(state) if entry[1] == fields["channel"] and not entry[2]]
            if len(live) == 1:
                # With two launches live on one channel, one wait establishes neither.
                state = state[:live[0]] + ((state[live[0]][0], state[live[0]][1], True),) + state[live[0] + 1:]
            return trim(state)
        return state

    def exit_refusal(pc, state):
        if any(not entry[2] for entry in state):
            entry = next(entry for entry in state if not entry[2])
            return (f"program ends while the DMA launch at word {entry[0]} (channel {entry[1]}) is not known "
                    "complete, so a later program could reuse its ring slot")
        return None

    launch_words: set[int] = set()
    seen: set[tuple[int, tuple]] = set()
    work = [(0, ())]
    while work:
        pc, state = work.pop()
        if (pc, state) in seen:
            continue
        seen.add((pc, state))
        if len(seen) > STATE_LIMIT:
            return refused(pc, f"more than {STATE_LIMIT} DMA states; the order rule cannot be shown")
        if pc >= len(words):
            why = exit_refusal(pc, state)
            if why:
                return refused(pc, why)
            continue
        operation, fields = at(pc)
        if operation == "atlas.trap":
            why = exit_refusal(pc, state)
            if why:
                return refused(pc, why)
            continue
        if operation == "atlas.jump" and fields["kind"] == "jalr":
            return refused(pc, "JALR target is unknown; the order rule cannot be followed")
        after = step(pc, state)
        if isinstance(after, str):
            return refused(pc, after)
        if operation not in ("atlas.branch", "atlas.jump"):
            work.append((pc + 1, after))
            continue
        # A redirect's delay slot executes on both paths before control moves.
        slot = pc + 1
        if slot < len(words):
            slot_operation, slot_fields = at(slot)
            if slot_operation in ("atlas.branch", "atlas.jump", "atlas.trap"):
                return refused(slot, "a delay slot holds a redirect or a halt")
            after = step(slot, after)
            if isinstance(after, str):
                return refused(slot, after)
        # The encoded displacement counts two units per instruction word, from the redirect itself.
        offset = fields["offset_bytes"] if operation == "atlas.branch" else fields["offset"]
        if offset % 2:
            return refused(pc, "redirect target is not an instruction word")
        target = pc + offset // 2
        if not 0 <= target <= len(words):
            return refused(pc, "redirect leaves the program")
        # A branch comparing a register with itself always goes one way.
        same = operation == "atlas.branch" and fields["lhs"] == fields["rhs"]
        if not same or fields["kind"] in ("beq", "bge", "bgeu"):
            work.append((target, after))
        if operation == "atlas.branch" and (not same or fields["kind"] in ("bne", "blt", "bltu")):
            work.append((pc + 2, after))
    return dict(status="PASS", launches=len(launch_words), window=window)


def _elf_programs(raw: bytes, symbols: str) -> list[tuple[str, bytes]]:
    if raw[4:6] != b"\x02\x01":
        raise Unreadable("only 64-bit little-endian ELF files are supported")
    shoff, = struct.unpack_from("<Q", raw, 40)
    shsize, shcount = struct.unpack_from("<2H", raw, 58)
    if shsize != 64 or shoff + shsize * shcount > len(raw):
        raise Unreadable("invalid ELF section header table")
    sections = [struct.unpack_from("<IIQQQQIIQQ", raw, shoff + i * shsize) for i in range(shcount)]
    found = {}
    for table in sections:
        if table[1] != 2:  # SHT_SYMTAB
            continue
        names = sections[table[6]]
        strings = raw[names[4]:names[4] + names[5]]
        for offset in range(table[4], table[4] + table[5], 24):
            name, _, _, index, value, size = struct.unpack_from("<IBBHQQ", raw, offset)
            name = strings[name:].split(b"\0")[0].decode(errors="replace")
            if not re.fullmatch(symbols, name):
                continue
            if not 0 < index < len(sections) or sections[index][1] == 8:  # SHT_NOBITS
                raise Unreadable(f"{name} has no file contents")
            section = sections[index]
            start = section[4] + value - section[3]
            if size % 4 or not section[3] <= value <= value + size <= section[3] + section[5]:
                raise Unreadable(f"{name} lies outside its section or is not whole words")
            found[name] = raw[start:start + size]
    return sorted(found.items())


def programs(path: pathlib.Path, symbols: str = DEFAULT_SYMBOLS) -> list[tuple[str, bytes]]:
    """(label, little-endian words) of every Atlas program in a .bin, .hex, or ELF file."""
    raw = path.read_bytes()
    if raw[:4] == b"\x7fELF":
        found = _elf_programs(raw, symbols)
        if not found:
            raise Unreadable(f"no symbol matches {symbols!r}")
        return [(f"{path}:{name}", data) for name, data in found]
    if path.suffix == ".hex":
        words = [int(line, 16) for line in raw.decode().split() if line]
        return [(str(path), b"".join(word.to_bytes(4, "little") for word in words))]
    if len(raw) % 4:
        raise Unreadable("program has a partial instruction word")
    return [(str(path), raw)]


def check_binary(binary: bytes, *, window: int | None = None, inventory: dict | None = None) -> dict:
    words = [word for (word,) in struct.iter_unpack("<I", binary)]
    if not words:
        raise Unreadable("program has no instruction words")
    return check_words(words, launch_window() if window is None else window,
                       json.loads(INVENTORY.read_text()) if inventory is None else inventory)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=pathlib.Path)
    parser.add_argument("--symbol", default=DEFAULT_SYMBOLS, help="ELF symbol names to check (a regular expression)")
    parser.add_argument("--host-map", type=pathlib.Path, default=HOST_MAP)
    parser.add_argument("--json", action="store_true", help="print one JSON record per program")
    args = parser.parse_args()
    inventory = json.loads(INVENTORY.read_text())
    status = 0
    try:
        window = launch_window(args.host_map)
    except (OSError, ValueError) as error:
        print(f"check_dma_ring: {error}", file=sys.stderr)
        return 2
    for path in args.inputs:
        try:
            found = programs(path, args.symbol)
        except (OSError, ValueError) as error:
            print(f"UNREADABLE {path}: {error}")
            status = max(status, 2)
            continue
        for label, binary in found:
            try:
                result = check_binary(binary, window=window, inventory=inventory)
            except Unreadable as error:
                result = dict(status="UNREADABLE", reason=str(error))
            result = dict(program=label, **result)
            if args.json:
                print(json.dumps(result, sort_keys=True))
            elif result["status"] == "PASS":
                print(f"PASS {label}: {result['launches']} DMA launch instructions, window {window}")
            else:
                where = f" word {result['word']}" if "word" in result else ""
                print(f"{result['status']} {label}{where}: {result['reason']}")
            status = max(status, {"PASS": 0, "REFUSED": 1}.get(result["status"], 2))
    return status


if __name__ == "__main__":
    sys.exit(main())
