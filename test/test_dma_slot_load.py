"""A DMA load straight into a VMEM slot: what it lowers to, and what the checks refuse."""
import re

import pytest
from test_virtual_spilling import FP8, SAVED, STATE, compile_program, execute_copies, run, wrap

COUNT = 6
PIPELINE = ("--spill-atlas-virtual", "--lower-atlas-virtual-to-machine", "--insert-atlas-dma-waits", "--insert-atlas-delays",
            "--verify-atlas-generated-schedule", "--verify-atlas-timing")


def program(*, count=COUNT, kind="fp8", words=256, size=1024, skip=None, store_first=False):
    """Load COUNT tiles into slots, then restore and store each of them."""
    body = [f'%s0 = "atlas.virtual_start"() : () -> {STATE}', '%size = arith.constant 1024 : i32',
            f'%part = arith.constant {size} : i32']
    body += [f'%slot{i} = "atlas.virtual_slot"() {{kind = "{kind}", words = {words} : i32, slot_word = -1 : i32, '
             f'purpose = "scratch"}} : () -> {SAVED}' for i in range(count)]
    state = 0

    def step(text, results=""):
        nonlocal state
        state += 1
        body.append(f"%s{state}{results} = " + text.replace("%state", f"%s{state - 1}"))

    if store_first:
        step(f'"atlas.virtual_input_fp8"(%state) {{index = 0 : i32}} : ({STATE}) -> ({STATE}, {FP8})', ", %early")
        body.append(f"%first = arith.constant {0x90020000 + 1024 * count - 2**32} : i32")
        step(f'"atlas.virtual_dma_store_fp8"(%state, %early, %first, %size) : ({STATE}, {FP8}, i32, i32) -> {STATE}')
    for i in range(count):
        if i != skip:
            body.append(f"%from{i} = arith.constant {0x90001000 + 1024 * i - 2**32} : i32")
            step(f'"atlas.virtual_dma_load_slot"(%state, %from{i}, %part, %slot{i}) : ({STATE}, i32, i32, {SAVED}) -> {STATE}')
    for i in range(count):
        step(f'"atlas.virtual_restore"(%state, %slot{i}) : ({STATE}, {SAVED}) -> ({STATE}, {FP8})', f", %v{i}")
        body.append(f"%to{i} = arith.constant {0x90020000 + 1024 * i - 2**32} : i32")
        step(f'"atlas.virtual_dma_store_fp8"(%state, %v{i}, %to{i}, %size) : ({STATE}, {FP8}, i32, i32) -> {STATE}')
    return wrap([*body, f"return %s{state} : {STATE}"])


@pytest.mark.parametrize("store_first", [False, True])
def test_the_loads_stay_together_and_fill_their_slots(store_first):
    _, emitted = compile_program(program(store_first=store_first))
    names = ["wait" if row["operation"] == "atlas.dma_wait" else row["fields"]["direction"]
             for row in emitted["instructions"] if row["operation"] in ("atlas.dma", "atlas.dma_wait")]
    # Nothing is in flight beside them: a store before them is complete, and so are they before the first store behind.
    early = ["load", "wait", "store", "wait"] * store_first
    assert names[:len(early)] == early
    assert names[len(early):len(early) + 2 * COUNT] == ["load"] * COUNT + ["wait"] * COUNT


def test_each_tile_arrives():
    _, emitted = compile_program(program())
    tiles = [bytes((i * 37 + at) % 251 for at in range(1024)) for i in range(COUNT)]
    runtime = {}
    execute_copies(emitted, [(0x90001000 + 1024 * i, tile) for i, tile in enumerate(tiles)], runtime=runtime)
    for i, tile in enumerate(tiles):
        assert bytes(runtime["dram"][0x90020000 + 1024 * i + at] for at in range(1024)) == tile


@pytest.mark.parametrize("change, reason", [
    (dict(kind="bf16", words=512), "FP8 slot"),
    (dict(size=512), "whole FP8 tile"),
    (dict(skip=2), "slot"),  # a tile is read from a slot that nothing filled
])
def test_a_wrong_slot_load_is_refused(change, reason):
    result = run(program(**change), *PIPELINE)
    assert result.returncode and reason in result.stderr


def lowered():
    result = run(program(), *PIPELINE[:4])
    assert not result.returncode, result.stderr
    return result.stdout


@pytest.mark.parametrize("change, reason", [("other slot", "buffer contract"), ("no wait", "its channel is pending")])
def test_a_changed_machine_program_is_refused(change, reason):
    lines = lowered().splitlines()
    at = [n for n, line in enumerate(lines) if "atlas.dma_slot_load" in line and "wait" in line and "dma" in line]
    assert len(at) == COUNT
    if change == "no wait":
        after, before = re.search(r"(%\w+) = .*?\((%\w+)", lines.pop(at[2])).groups()
        lines[at[2]] = lines[at[2]].replace(f"({after})", f"({before})")
    else:
        text = "\n".join(lines)
        slots = sorted(set(re.findall(r"slot_word = (\d+) : i32", text)))
        assert len(slots) >= COUNT
        # Only the contract's first slot changes its word, so the load that names it has another place.
        lines = text.replace(f"slot_word = {slots[0]} : i32", f"slot_word = {slots[1]} : i32", 1).splitlines()
    text = "\n".join(lines)
    assert not run(text).returncode
    result = run(text, *PIPELINE[4:])
    assert result.returncode and reason in result.stderr
