#!/usr/bin/env python3
"""Check the DMA launch window and completion at program exits in emitted words."""

from __future__ import annotations

import json
import pathlib
import struct
import sys

if __package__:
    from .check_program_decode import _mask, _operands
    from .check_variant_inventory import INVENTORY
    from .transfer_calls import written_out
else:
    from check_program_decode import _mask, _operands
    from check_variant_inventory import INVENTORY
    from transfer_calls import written_out

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOST_MAP = ROOT / "runtime/selected-host-map.json"
STATE_LIMIT = 1 << 18


def launch_window() -> int:
    """Launches that may be in flight at once: the declared command slots minus one."""
    slots = json.loads(HOST_MAP.read_text()).get("dma_command_slots")
    if type(slots) is not int or slots < 2:
        raise ValueError(f"{HOST_MAP} declares no DMA command slots")
    return slots - 1


def check_words(words: list[int], window: int, inventory: dict) -> dict:
    """Follow the launches and waits of a program on every path. The routine of a call is followed at each of its calls."""
    try:
        code, (words, origin) = words, written_out(words)
    except ValueError as error:
        word, _, reason = str(error).removeprefix("word ").partition(": ")
        return dict(status="REFUSED", word=int(word), reason=f"{reason}; the order rule cannot be followed")
    places = [*origin, len(origin) and origin[-1] + 1]
    returns = {at for at, pc in enumerate(origin) if code[pc] & 0x707F == 0x67}
    patterns = [(row, *_mask(row["rtl_bitpat"])) for row in inventory["variants"]]
    decoded: dict[int, tuple[str, dict]] = {}

    def at(pc: int) -> tuple[str, dict]:
        if pc not in decoded:
            word = words[pc]
            matches = [row for row, mask, value in patterns if word & mask == value]
            if len(matches) != 1:
                raise ValueError(f"word {pc}: word 0x{word:08x} has {len(matches)} selected RTL decode modes")
            row, = matches
            operation = row["dialect_op"]
            fields = dict(row["mode_attrs"])
            fields.update(_operands(operation, word, fields))
            decoded[pc] = operation, fields
        return decoded[pc]

    # Each state starts at the oldest pending launch and retains newer launches in order.
    def trim(state):
        while state and state[0][2]:
            state = state[1:]
        return state

    def refused(pc, why):
        return dict(status="REFUSED", word=places[pc], reason=why)

    def step(pc, state):
        operation, fields = at(pc)
        if operation == "atlas.dma":
            if len(state) == window:
                old = state[0]
                return (f"DMA launch on channel {fields['channel']} may issue while the launch {window} "
                        f"earlier (word {places[old[0]]}, channel {old[1]}) is not known complete; add its DMA.WAIT first")
            return state + ((pc, fields["channel"], False),)
        if operation == "atlas.dma_wait":
            live = [i for i, entry in enumerate(state) if entry[1] == fields["channel"] and not entry[2]]
            if len(live) == 1:
                # With two launches live on one channel, one wait establishes neither.
                i = live[0]
                return trim(state[:i] + ((*state[i][:2], True),) + state[i + 1:])
        return state

    seen: set[tuple[int, tuple]] = set()
    work = [(0, ())]
    while work:
        pc, state = work.pop()
        if (pc, state) in seen:
            continue
        seen.add((pc, state))
        if len(seen) > STATE_LIMIT:
            return refused(pc, f"more than {STATE_LIMIT} DMA states; the order rule cannot be shown")
        operation, fields = at(pc) if pc < len(words) else ("atlas.trap", {})
        if operation == "atlas.trap":
            if state:
                word, channel, _ = state[0]
                return refused(pc, f"program ends while the DMA launch at word {places[word]} (channel {channel}) is not "
                               "known complete, so a later program could reuse its ring slot")
            continue
        if pc in returns and state:
            return refused(pc, f"a routine returns while the DMA launch at word {places[state[0][0]]} (channel {state[0][1]}) is "
                               "not known complete")
        after = step(pc, state)
        if isinstance(after, str):
            return refused(pc, after)
        if operation not in ("atlas.branch", "atlas.jump"):
            work.append((pc + 1, after))
            continue
        # A redirect's delay slot executes on both paths before control moves.
        slot = pc + 1
        if slot >= len(words):
            return refused(pc, "redirect is missing its delay slot")
        slot_operation, _ = at(slot)
        if slot_operation in ("atlas.branch", "atlas.jump", "atlas.trap"):
            return refused(slot, "a delay slot holds a redirect or a halt")
        after = step(slot, after)
        if isinstance(after, str):
            return refused(slot, after)
        # The encoded displacement counts two units per instruction word, from the redirect itself.
        offset = fields["offset_bytes"] if operation == "atlas.branch" else fields["offset"]
        target = pc + offset // 2
        if not 0 <= target <= len(words):
            return refused(pc, "redirect leaves the program")
        # A branch comparing a register with itself always goes one way.
        same = operation == "atlas.branch" and fields["lhs"] == fields["rhs"]
        if not same or fields["kind"] in ("beq", "bge", "bgeu"):
            work.append((target, after))
        if operation == "atlas.branch" and (not same or fields["kind"] in ("bne", "blt", "bltu")):
            work.append((pc + 2, after))
    return dict(status="PASS")


def check_binary(binary: bytes, *, window: int | None = None, inventory: dict | None = None) -> dict:
    if len(binary) % 4:
        raise ValueError("program has a partial instruction word")
    words = [word for (word,) in struct.iter_unpack("<I", binary)]
    if not words:
        raise ValueError("program has no instruction words")
    return check_words(words, launch_window() if window is None else window,
                       json.loads(INVENTORY.read_text()) if inventory is None else inventory)


def main() -> int:
    inventory = json.loads(INVENTORY.read_text())
    window = launch_window()
    status = 0
    for name in sys.argv[1:]:
        try:
            result = check_binary(pathlib.Path(name).read_bytes(), window=window, inventory=inventory)
        except (OSError, ValueError) as error:
            print(f"UNREADABLE {name}: {error}")
            status = 2
            continue
        if result["status"] != "PASS":
            print(f"REFUSED {name} word {result['word']}: {result['reason']}")
            status = max(status, 1)
    return status


if __name__ == "__main__":
    sys.exit(main())
