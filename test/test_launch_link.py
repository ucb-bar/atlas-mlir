"""Join images made of a few real instruction words, and refuse the joins that would run wrong."""
import itertools
import os
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
from merlin.compiler.frontend import ir
from merlin.contracts import isa, load_design
from merlin.runtime.device_image import DeviceImage

from atlas_mlir_native import authored_application, launch_link
from atlas_mlir_native.launch_link import (
    KEPT, PLACE, SLOT_BYTES, join_images, launch_groups, link_launch, moved_transfers, place_launches)

BASE = 0x90000000
GRAPH = """
func.func private @a(tensor<32x32xbf16>) -> tensor<32x32xbf16>
func.func private @host(tensor<32x32xbf16>) -> tensor<32x32xbf16>
func.func private @b(tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16>
func.func @main(%x: tensor<32x32xbf16>) -> tensor<32x32xbf16> {
  %0 = func.call @a(%x) : (tensor<32x32xbf16>) -> tensor<32x32xbf16>
  %1 = func.call @b(%x, %0) : (tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16>
  %2 = func.call @host(%1) : (tensor<32x32xbf16>) -> tensor<32x32xbf16>
  %3 = func.call @a(%2) : (tensor<32x32xbf16>) -> tensor<32x32xbf16>
  func.return %3 : tensor<32x32xbf16>
}
"""


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ.get(
        "ATLAS_MERLIN_SPEC", Path(__file__).resolve().parents[2] / "merlin/examples/designs/atlas/spec")))


COMPLETION = ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), ("ECALL", {})


def program(design, inputs, *, wait_store=True, first=(), early=(), late=(), end=COMPLETION):
    """Load each input port and store one output port, as the compiler numbers them.

    FIRST words come first, EARLY words between the last address and its DMA, and LATE words after all DMAs.
    """
    modes = design.isa["instructions"]
    words = [*first, ("LUI", dict(rd=9, upper_immediate=1)), ("ADDI", dict(rd=9, rs1=9, immediate=2048)),
             ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), ("LUI", dict(rd=4, upper_immediate=32))]
    ports = []
    for index in range(inputs + 1):
        address, store = BASE + 2048 * index, index == inputs
        words.append(("LUI", dict(rd=7, upper_immediate=address + 0x800 >> 12)))
        if address & 0xFFF:
            words.append(("ADDI", dict(rd=7, rs1=7, immediate=address & 0xFFF)))
        words += early if store else ()
        words.append(("DMA_STORE_ANY" if store else "DMA_LOAD_ANY", dict(
            channel=index, host_address_register=7, local_address_register=4, size_register=9)))
        if wait_store or not store:
            words.append(("DMA_WAIT_ANY", dict(channel=index)))
        ports.append(dict(index=0 if store else index, address=address, bytes=2048, dtype="bf16", layout="bf16_column_halves"))
    words += late
    words += [("ADDI", dict(rd=1, rs1=0, immediate=1)), *end]
    code = struct.pack(f"<{len(words)}I", *(isa.encode(modes, name, operands) for name, operands in words))
    abi = dict(geometry=dict(input_base=BASE), inputs=ports[:-1], outputs=ports[-1:])
    return SimpleNamespace(code=code, abi=abi)


def decoded(design, code):
    return [isa.decode(design.isa["instructions"], word) for word, in struct.iter_unpack("<I", code)]


def transfers(design, code):
    registers, found = {}, []
    for name, row in decoded(design, code):
        if name == "LUI":
            registers[row["rd"]] = row["upper_immediate"] << 12
        elif name == "ADDI":
            registers[row["rd"]] = registers.get(row["rs1"], 0) + (row["immediate"] ^ 0x800) - 0x800
        elif name in ("DMA_LOAD_ANY", "DMA_STORE_ANY"):
            found.append((name, registers[row["host_address_register"]]))
    return found


@pytest.fixture
def linked(design):
    module = ir.parse(GRAPH)
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    images = {"a": (program(design, 1), None), "b": (program(design, 2), None)}
    return calls, images, module


def test_adjacent_images_share_one_launch_and_a_stored_tensor(design, linked):
    calls, images, _ = linked
    groups = launch_groups(calls, images, 1 << 17, design)
    assert groups == [calls[:2], calls[2:3], calls[3:]]
    launch = link_launch(groups[0], images, design)
    slot = [BASE + SLOT_BYTES * i for i in range(3)]
    load, store = "DMA_LOAD_ANY", "DMA_STORE_ANY"
    assert transfers(design, launch.code) == [
        (load, slot[0]), (store, slot[1]), (load, slot[0]), (load, slot[1]), (store, slot[2])]
    # The host writes %x once and reads back only the tensor that the host call uses.
    assert [port["address"] for _, port in launch.inputs] == slot[:1]
    assert [port["address"] for _, port in launch.outputs] == slot[2:]
    assert [port["address"] for port in launch.stored] == slot[1:]
    names = [name for name, _ in decoded(design, launch.code)]
    assert names.count("ECALL") == names.count("CSRRW") == 1 and names[-1] == "ECALL"


def test_a_launch_of_one_image_keeps_its_words(design, linked):
    calls, images, _ = linked
    launch = link_launch(calls[3:], images, design)
    assert launch.code == images["a"][0].code and launch.ports[0] == {
        role: images["a"][0].abi[role] for role in ("inputs", "outputs")}


def test_instruction_memory_ends_a_launch(design, linked):
    calls, images, _ = linked
    size = len(images["a"][0].code) + len(images["b"][0].code)
    assert launch_groups(calls, images, size, design)[0] == calls[:2]
    assert launch_groups(calls, images, size - 4, design)[:2] == [calls[:1], calls[1:2]]
    assert launch_groups(calls, images, 0, design) == [[call] for call in calls]


def test_a_wait_that_the_move_drops_is_refused(design, linked, monkeypatch):
    calls, images, _ = linked
    move = launch_link.move_ports

    def dropping(code, *args):
        words, addresses = move(code, *args)
        wait = next(i for i, (name, _) in enumerate(decoded(design, code)) if name == "DMA_WAIT_ANY")
        words[wait] = isa.encode(design.isa["instructions"], *NOP)
        return words, addresses

    monkeypatch.setattr(launch_link, "move_ports", dropping)
    with pytest.raises(ValueError, match="image a, DMA order check failed"):
        link_launch(calls[:2], images, design)


def test_a_transfer_outside_the_ports_is_refused(design, linked):
    calls, images, _ = linked
    images["a"][0].abi["outputs"][0]["address"] += 8192
    with pytest.raises(ValueError, match="leaves the image's ports"):
        link_launch(calls[:2], images, design)


NOP = "ADDI", dict(rd=0, rs1=0, immediate=0)


def branch(words):
    offset = words & 0xFFF
    return "BLT", dict(rs1=0, rs2=9, immediate_4_1=offset & 15, immediate_10_5=offset >> 4 & 63,
                       immediate_11=offset >> 10 & 1, immediate_12=offset >> 11)


def on_data(words, name="BNE"):
    """A branch that compares zero with x5, which the walk does not know."""
    return name, dict(branch(words)[1], rs1=0, rs2=5)


UPPER = "LUI", dict(rd=7, upper_immediate=0x90001)
STORE = "DMA_STORE_ANY", dict(channel=1, host_address_register=7, local_address_register=4, size_register=9)


@pytest.mark.parametrize("early, late, message", [
    # A branch on data skips a second LUI, so two different words can set the address of the store.
    ([on_data(3), NOP, UPPER], [], "a DMA address does not start from a constant"),
    ([], [branch(2), NOP, ("SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0))], "SW reads a DRAM address"),
    ([], [("ECALL", {}), NOP], "the image has 2 ECALL words and not one"),
    ([], [branch(5), NOP, NOP], "ECALL halts without its completion"),
])
def test_words_that_a_move_could_break_are_refused(design, linked, early, late, message):
    calls, images, _ = linked
    images["a"] = program(design, 1, early=early, late=late), None
    with pytest.raises(ValueError, match=message):
        link_launch(calls[:2], images, design)


def test_the_record_rebuilds_the_launch(design, linked):
    calls, images, _ = linked
    launch = link_launch(calls[:2], images, design)
    members = [(name, images[name][0].code, images[name][0].abi) for name in launch.record["images"]]
    assert join_images(members, launch.record["addresses"], design) == launch.code
    assert join_images(members[::-1], launch.record["addresses"][::-1], design) != launch.code


def test_a_layout_change_between_images_ends_the_launch(design, linked):
    calls, images, _ = linked
    images["b"][0].abi["inputs"][1]["layout"] = "row_major"
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]


@pytest.mark.parametrize("change", (None, "rows", "range", "fixed", "full", "layout"))
def test_only_a_whole_movable_input_tile_gets_a_shared_slot(design, linked, change):
    calls, images, _ = linked
    groups = [calls[:1], calls[2:3], calls[3:]]
    first, last = calls[0], calls[3]
    moves = {"a": (set(), -1)}
    slots = launch_link.ConstantSlots([], BASE + (1 if change == "full" else 2) * SLOT_BYTES, moves)
    rows = (("x", 0, 70, 20), ("y", 64, 80, 12))
    slots.rows = {first.arguments[0]: rows, last.arguments[0]: rows[::-1] if change == "rows" else rows}
    if change == "layout":
        last.callee = calls[1].callee
        images["b"] = program(design, 1), None
        images["b"][0].abi["inputs"][0]["layout"] = "row_major"
        moves["b"] = moves["a"]
    if change == "range":
        images["a"][0].abi["loop"] = dict(lhs_base=BASE, lhs_bytes=SLOT_BYTES)
    if change == "fixed":
        moves["a"] = None
    placed, reads = place_launches(groups, images, moves, slots)
    assert placed[0] == placed[2]
    assert placed[0][0][0] == (BASE if change else BASE + SLOT_BYTES)
    if not change:
        # The launch order alone decides which reader fills the slot.
        slots.pack(groups, images, dict(reversed(placed.items())), BASE + SLOT_BYTES)
        a, b = (link_launch(groups[i], images, design, slots, placed[i], reads) for i in (0, 2))
        assert len(a.inputs) == len(b.relayed) == 1 and not b.inputs
        assert a.inputs[0][1]["source_rows"] == b.relayed[0][1]["source_rows"] == rows


@pytest.mark.parametrize("room, shared", [(15 * 1024, False), (17 * 1024, True)])
def test_the_shared_slot_must_fit_beside_the_application(tmp_path, monkeypatch, design, room, shared):
    tile = "tensor<32x32xbf16>"
    linked = tmp_path / "linked.mlir"
    linked.write_text(f"""
func.func private @a({tile}) -> {tile}
func.func @main(%x: {tile}) -> ({tile}, {tile}) {{
  %0 = func.call @a(%x) : ({tile}) -> {tile}
  %1 = func.call @a(%x) : ({tile}) -> {tile}
  func.return %0, %1 : {tile}, {tile}
}}""")
    image = program(design, 1)
    image.abi["geometry"].update(tile_m=32, register_bytes=1024, result_registers=2)
    image.abi["loop"] = dict(cycles=launch_link.IMAGE_MAX_CYCLES // 2 + 1)
    for name in ("image-graph.json", "compile.json", "input.mlir", "abi.json", "program.bin"):
        (tmp_path / name).touch()
    arg = SimpleNamespace(dtype="bf16", shape=(32, 32), nbytes=2048)
    case = SimpleNamespace(inputs=[arg], outputs=[arg, arg])
    memory = SimpleNamespace(base=BASE - SLOT_BYTES, end=BASE + room)
    monkeypatch.setattr(authored_application, "deployment_ddr", lambda _: (memory,))
    (_, last), *_ = authored_application.publish_placed(
        tmp_path / "out", linked, {"a": (image, tmp_path / "compile.json")}, {}, [dict(name="x", kind="input")],
        [None], case, "test", design=design, clock=1, onchip=False, last_steps=[None])
    assert bool(last.relayed) == shared and bool(last.inputs) != shared


def test_a_constant_in_two_layouts_ends_no_launch(design, linked):
    calls, images, _ = linked
    images["b"][0].abi["inputs"][0]["layout"] = "row_major"
    moves = {}
    slots = launch_link.ConstantSlots(calls[0].arguments, 0xC0000000, moves)
    assert launch_groups(calls, images, 1 << 17, design, moves)[:2] == [calls[:1], calls[1:2]]
    assert launch_groups(calls, images, 1 << 17, design, moves, slots)[0] == calls[:2]
    slots.add(calls[:2], images)
    launch = link_launch(calls[:2], images, design, slots)
    load, store = "DMA_LOAD_ANY", "DMA_STORE_ANY"
    assert transfers(design, launch.code) == [(load, slots.base), (store, BASE), (load, slots.base + SLOT_BYTES),
                                              (load, BASE), (store, BASE + SLOT_BYTES)]
    assert not launch.inputs and [port["address"] for _, port in launch.constants] == [slots.base, slots.base + SLOT_BYTES]


def test_an_image_that_reads_one_tensor_twice_gets_both_ports(design):
    module = ir.parse(GRAPH.replace("@b(%x, %0)", "@b(%0, %0)"))
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    images = {"a": (program(design, 1), None), "b": (program(design, 2), None)}
    assert [port["address"] for _, port in link_launch(calls[1:2], images, design).inputs] == [BASE, BASE + 2048]
    joined = link_launch(calls[:2], images, design)
    assert [address for _, address in transfers(design, joined.code)][2:4] == [BASE + SLOT_BYTES] * 2


def test_a_reader_at_the_head_of_a_loop_is_refused(design, linked):
    calls, images, _ = linked
    store = "SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0)
    length = len(program(design, 1).code) // 4 - 3
    images["a"] = program(design, 1, first=[store], late=[branch(-1 - length), NOP]), None
    with pytest.raises(ValueError, match="SW reads a DRAM address"):
        link_launch(calls[:2], images, design)


@pytest.mark.parametrize("end, message", [
    ((branch(-3), *COMPLETION), "CSRRW halts without its completion"),
    ((("CSRRW", dict(rd=0, rs1=1, csr=0xC11)), ("ECALL", {})), "does not end by publishing its completion"),
    ((COMPLETION[0], NOP), "the image has 0 ECALL words and not one"),
])
def test_an_image_must_end_with_its_completion(design, linked, end, message):
    calls, images, _ = linked
    images["a"] = program(design, 1, end=end), None
    with pytest.raises(ValueError, match=message):
        link_launch(calls[:2], images, design)


def test_a_store_in_flight_at_a_seam_is_refused(design, linked):
    """The next image waits for the channel at its end, so the joined words alone pass the check."""
    calls, images, _ = linked
    images["a"] = program(design, 1, wait_store=False), None
    images["b"] = program(design, 2, late=[("DMA_WAIT_ANY", dict(channel=1))]), None
    with pytest.raises(ValueError, match="image a, DMA order check failed"):
        link_launch(calls[:2], images, design)


def test_a_result_that_is_read_too_soon_at_a_seam_is_refused(design, linked):
    calls, images, _ = linked
    images["a"] = program(design, 1, late=[("LW", dict(rd=5, rs1=0, immediate=0))]), None
    images["b"] = program(design, 2, first=[("ADDI", dict(rd=6, rs1=5, immediate=0))]), None
    with pytest.raises(ValueError, match="floor violation in the launch of a, b: "):
        link_launch(calls[:2], images, design)


def test_a_port_takes_as_many_slots_as_it_needs(design, linked):
    calls, images, _ = linked
    images["a"][0].abi["outputs"][0]["bytes"] = 2 * SLOT_BYTES
    assert link_launch(calls[:2], images, design).record["addresses"][1] == [BASE, BASE + SLOT_BYTES, BASE + 3 * SLOT_BYTES]


def test_an_image_that_reads_one_tensor_in_two_layouts_runs_alone(design):
    module = ir.parse(GRAPH.replace("@b(%x, %0)", "@b(%0, %0)"))
    calls = list(ir.entry_function(module).body.block.ops)[:-1]
    images = {"a": (program(design, 1), None), "b": (program(design, 2), None)}
    images["b"][0].abi["inputs"][1]["layout"] = "row_major"
    assert launch_groups([calls[1], calls[3]], images, 1 << 17, design) == [[calls[1]], [calls[3]]]


@pytest.mark.parametrize("ports", [
    [(BASE, 64), (BASE, 64)], [(BASE, 128), (BASE + 32, 32)], [(BASE + 64, 64), (BASE, 65)], [(BASE, 0)],
])
def test_ports_that_share_a_byte_are_refused(ports):
    row = dict(op="load", addr=BASE, bytes=32, vmem=0)
    with pytest.raises(ValueError, match="an empty port, or two ports that share a byte"):
        moved_transfers([row], [(address, size, BASE + 4096 * n) for n, (address, size) in enumerate(ports)])
    # Two ports may move to one place, and neighbors share no byte.
    assert moved_transfers([row], [(BASE, 32, BASE + 4096), (BASE + 32, 32, BASE + 4096)]) == [("load", BASE + 4096, 0, 32)]


def test_a_transfer_longer_than_its_port_is_refused():
    moves = [(BASE, 2048, BASE + SLOT_BYTES), (BASE + 2048, 2048, BASE)]
    row = dict(op="load", addr=BASE + 1024, vmem=64, bytes=1024)
    assert moved_transfers([row], moves) == [("load", BASE + SLOT_BYTES + 1024, 64, 1024)]
    with pytest.raises(ValueError, match="a DMA of 2048 bytes at 0x90000400 leaves its port"):
        moved_transfers([dict(row, bytes=2048)], moves)


def jump(words):
    offset = words & 0xFFFFF
    return "JAL", dict(rd=0, immediate_10_1=offset & 0x3FF, immediate_11=offset >> 10 & 1,
                       immediate_19_12=offset >> 11 & 0xFF, immediate_20=offset >> 19)


STEP = "ADDI", dict(rd=7, rs1=7, immediate=1024)
WAIT_STORE = "DMA_WAIT_ANY", dict(channel=1)


@pytest.mark.parametrize("late, reason", [
    # A loop that steps the address of its store, for as many rounds as the data say, or for ever.
    ([STEP, on_data(-3), NOP], "DMA_STORE_ANY comes before the two ways of a branch meet"),
    ([STEP, branch(-3), NOP], "the image does not end within 1000 words"),
    ([("JALR", dict(rd=0, rs1=5, immediate=0)), NOP], "JALR target is unknown"),
    ([("EBREAK", {}), NOP], "EBREAK halts without its completion"),
    ([("SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0))], "SW reads a DRAM address"),
    ([("DMA_CONFIG_ANY", dict(channel=0, host_base_register=5))], "a DMA base other than zero"),
])
def test_an_image_whose_addresses_cannot_be_followed_runs_alone(design, linked, capsys, monkeypatch, late, reason):
    monkeypatch.setattr(launch_link, "WALK_WORDS", 1000)
    calls, images, _ = linked
    images["b"] = program(design, 2, late=late), None
    calls = [calls[0], calls[1], calls[3], calls[3]]
    groups = launch_groups(calls, images, 1 << 17, design)
    assert groups == [[calls[0]], [calls[1]], calls[2:]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image b runs alone, ") and line.endswith(reason)
    alone = link_launch(groups[1], images, design)
    assert alone.code == images["b"][0].code and [port["address"] for _, port in alone.inputs] == [BASE, BASE + 2048]
    with pytest.raises(ValueError, match="image b, "):
        link_launch(calls[:2], images, design)


def test_a_completion_in_a_delay_slot_runs_alone(design, linked, capsys):
    calls, images, _ = linked
    images["a"] = program(design, 1, end=[jump(2), *COMPLETION]), None
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]
    assert "CSRRW halts without its completion" in capsys.readouterr().out


def test_an_image_that_runs_past_its_last_word_runs_alone(design, linked, capsys):
    calls, images, _ = linked
    images["a"] = program(design, 1, end=[jump(4), NOP, *COMPLETION]), None
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]
    assert "the image has no word after it" in capsys.readouterr().out


def test_a_jump_forward_joins(design, linked):
    calls, images, _ = linked
    images["a"] = program(design, 1, late=[jump(2), NOP]), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    assert transfers(design, link_launch(calls[:2], images, design).code)[1] == ("DMA_STORE_ANY", BASE + SLOT_BYTES)


def test_a_store_that_a_jump_back_reaches_moves(design, linked):
    calls, images, _ = linked
    store = [("LUI", dict(rd=7, upper_immediate=0x90001)), ("ADDI", dict(rd=7, rs1=7, immediate=0x800)),
             ("DMA_STORE_ANY", dict(channel=1, host_address_register=7, local_address_register=4, size_register=9)),
             ("DMA_WAIT_ANY", dict(channel=1))]
    # The first jump goes to the last one, which goes back to the store, and the second jump leaves.
    images["a"] = program(design, 1, late=[jump(8), NOP, *store, jump(4), NOP, jump(-6), NOP]), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    code = link_launch(calls[:2], images, design).code
    assert transfers(design, code)[1:3] == [("DMA_STORE_ANY", BASE + SLOT_BYTES)] * 2


@pytest.mark.parametrize("words", [3, 1024 + 3, 2048 + 3])
def test_a_jump_over_a_constant_moves_the_one_that_the_store_uses(design, linked, words):
    calls, images, _ = linked
    images["a"] = program(design, 1, early=[jump(words), *[NOP] * (words - 2), UPPER]), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    assert executed(link_launch(calls[:2], images, design).code)[0] == [0, 4096, 0, 4096, 8192]


@pytest.mark.parametrize("late, stores", [
    # A copy, a step inside the port, and a new constant after the DMA leave the first constant as it is.
    ([("ADDI", dict(rd=6, rs1=7, immediate=0)), ("ADDI", dict(rd=7, rs1=6, immediate=0)), STORE, WAIT_STORE], [4096]),
    ([STEP, STORE, WAIT_STORE], [5120]),
    ([UPPER, ("ADDI", dict(rd=7, rs1=7, immediate=0x800)), STORE, WAIT_STORE], [4096]),
    ([jump(3), NOP], []),  # Straight to the completion, which is the next image after the join.
])
def test_an_address_may_be_used_again(design, linked, late, stores):
    calls, images, _ = linked
    images["a"] = program(design, 1, late=late), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    assert executed(link_launch(calls[:2], images, design).code)[0] == [0, 4096, *stores, 0, 4096, 8192]


# The first lane that the image loaded, which scalar loads find at four times its VMEM address.
READ = [("LUI", dict(rd=10, upper_immediate=128)), ("LHU", dict(rd=5, rs1=10, immediate=0)), *[NOP] * 3]
# Three rounds of a counter.
LANES = [("ADDI", dict(rd=6, rs1=0, immediate=0)), ("ADDI", dict(rd=6, rs1=6, immediate=1)),
         ("SLTIU", dict(rd=8, rs1=6, immediate=3)), ("BNE", dict(branch(-2)[1], rs1=8, rs2=0)), NOP]


@pytest.mark.parametrize("between", [
    [*READ, on_data(len(LANES) + 2), NOP, *LANES], [*READ, on_data(4, "BEQ"), NOP, jump(len(LANES) + 2), NOP, *LANES],
    # Each way sets a register of its own, and the delay slot that completes the address belongs to both.
    [*READ, UPPER, on_data(4), ("ADDI", dict(rd=7, rs1=7, immediate=0x800)), jump(3), ("ADDI", dict(rd=6, rs1=0, immediate=1)),
     ("ADDI", dict(rd=6, rs1=0, immediate=2))],
    # Two branches in a row, and any kind of branch.
    [*READ, on_data(3, "BGEU"), NOP, NOP, on_data(4, "BLT"), NOP, NOP, NOP],
])
def test_a_branch_on_data_joins_when_both_ways_meet(design, linked, between):
    """A tile of zeros takes one way and a tile of ones the other, and both ways run the same transfers."""
    calls, images, _ = linked
    images["a"] = program(design, 1, early=between), None
    assert launch_groups(calls, images, 1 << 17, design)[0] == calls[:2]
    code = link_launch(calls[:2], images, design).code
    lengths = set()
    for byte in b"\0\1":
        places, after, length = executed(code, bytes([byte]) * 2048 + bytes((1 << 16) - 2048))
        assert places == [0, 4096, 0, 4096, 8192] and after[4096:6144] == bytes([byte]) * 2048
        lengths.add(length)
    assert len(lengths) == 2


@pytest.mark.parametrize("early, late, reason", [
    # Only one way changes the address, reads the LUI, or takes a DMA.
    ([on_data(3), NOP, STEP], [], "a DMA address does not start from a constant"),
    ([on_data(3), NOP, ("LUI", dict(rd=9, upper_immediate=1))], [], "a DMA size is not known"),
    ([], [UPPER, on_data(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)), ("ADDI", dict(rd=7, rs1=7, immediate=0x800)),
          STORE, WAIT_STORE], "one LUI does not state every place of its port or range"),
    ([], [on_data(4), NOP, STORE, WAIT_STORE], "ECALL comes before the two ways of a branch meet"),
    ([], [on_data(4), NOP, jump(4), NOP, STORE, WAIT_STORE], "DMA_STORE_ANY comes before the two ways of a branch meet"),
    # A register holds an address after one way only, and a word reads it after both.
    ([], [on_data(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)), ("SW", dict(rs1=0, rs2=6, immediate_low=0, immediate_high=0))],
     "SW reads a DRAM address"),
    # The same, when a DMA or the other way comes in between.
    ([], [on_data(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)), STORE, WAIT_STORE,
          ("SW", dict(rs1=0, rs2=6, immediate_low=0, immediate_high=0))], "SW reads a DRAM address"),
    ([], [on_data(4), NOP, jump(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)),
          ("SW", dict(rs1=0, rs2=6, immediate_low=0, immediate_high=0))], "SW reads a DRAM address"),
    # Both ways set the same address from a LUI of their own, and a move must change both.
    ([on_data(5), NOP, UPPER, jump(3), NOP, UPPER], [], "a DMA address does not start from a constant"),
    # The other way reads the LUI.
    ([], [UPPER, on_data(4), NOP, jump(3), NOP, ("ADDI", dict(rd=6, rs1=7, immediate=0)),
          ("ADDI", dict(rd=7, rs1=7, immediate=0x800)), STORE, WAIT_STORE],
     "one LUI does not state every place of its port or range"),
    # Each way leaves another count, so the next branch is on data too, and it holds a store.
    ([], [("ADDI", dict(rd=6, rs1=0, immediate=0)), on_data(3), NOP, ("ADDI", dict(rd=6, rs1=0, immediate=1)),
          ("BNE", dict(branch(4)[1], rs1=6, rs2=0)), NOP, STORE, WAIT_STORE],
     "ECALL comes before the two ways of a branch meet"),
    # A second branch on data comes before the two ways of the first one meet.
    ([], [on_data(4), NOP, jump(6), NOP, on_data(3), NOP, NOP, NOP], "BNE comes before the two ways of a branch meet"),
    ([], [branch(3), on_data(2), NOP], "illegal redirect delay slot"),
])
def test_a_branch_on_data_that_changes_the_transfers_runs_alone(design, linked, capsys, early, late, reason):
    calls, images, _ = linked
    images["b"] = program(design, 2, early=early, late=late), None
    assert launch_groups(calls, images, 1 << 17, design)[:2] == [[calls[0]], [calls[1]]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image b runs alone, word ") and line.endswith(reason)


SIZE = 2048
PANEL = "tensor<32x32xbf16>"
LOOPS = f"""
func.func private @loop({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})
func.func private @one({PANEL}) -> {PANEL}
func.func private @two({PANEL}, {PANEL}) -> {PANEL}
func.func private @busy({PANEL}) -> {PANEL}
func.func @main(%x: {PANEL}, %y: {PANEL}, %z: {PANEL}) -> ({PANEL}, {PANEL}) {{
  %a, %b = func.call @loop(%x, %y) : ({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})
  NEXT
  func.return %c, %d : {PANEL}, {PANEL}
}}
"""


def constant(register, value):
    return [("LUI", dict(rd=register, upper_immediate=value + 0x800 >> 12)),
            ("ADDI", dict(rd=register, rs1=register, immediate=value & 0xFFF))][:1 + bool(value & 0xFFF)]


def looped(design, *, streamed=BASE, output=BASE + 3 * SIZE, bases=None, step=SIZE, apart=SLOT_BYTES, extra=()):
    """Copy two tiles in a loop of two rounds. Its completion comes before its body, and its results stand APART."""
    first, last = bases or (constant(18, streamed), constant(19, output))
    transfer = dict(host_address_register=7, local_address_register=4, size_register=9)
    body = [("ADDI", dict(rd=7, rs1=18, immediate=0)), ("DMA_LOAD_ANY", dict(channel=0, **transfer)),
            ("DMA_WAIT_ANY", dict(channel=0)), ("ADDI", dict(rd=7, rs1=19, immediate=0)),
            ("DMA_STORE_ANY", dict(channel=1, **transfer)), ("DMA_WAIT_ANY", dict(channel=1)), *extra,
            ("ADD", dict(rd=18, rs1=18, rs2=22)), ("ADD", dict(rd=19, rs1=19, rs2=23)),
            ("ADDI", dict(rd=20, rs1=20, immediate=1))]
    words = [*constant(9, SIZE), ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), *constant(4, 0x20000), *first, *last,
             *constant(22, step), *constant(23, apart), ("ADDI", dict(rd=20, rs1=0, immediate=0)),
             ("SLTIU", dict(rd=21, rs1=20, immediate=2)), ("BNE", dict(branch(5)[1], rs1=21, rs2=0)), NOP,
             ("ADDI", dict(rd=1, rs1=0, immediate=1)), *COMPLETION, *body, jump(-len(body) - 6), NOP]
    code = b"".join(struct.pack("<I", isa.encode(design.isa["instructions"], *word)) for word in words)
    ports = [[dict(index=i, address=base + away * i, bytes=SIZE, dtype="bf16", layout="bf16_column_halves") for i in (0, 1)]
             for base, away in ((streamed, step), (output, apart))]
    ranges = dict(streamed_base=streamed, streamed_bytes=2 * step, output_base=output, output_bytes=2 * apart)
    return SimpleNamespace(code=code, abi=dict(geometry=dict(input_base=BASE), inputs=ports[0], outputs=ports[1], loop=ranges))


def loops(design, following, **form):
    calls = list(ir.entry_function(ir.parse(LOOPS.replace("NEXT", following))).body.block.ops)[:-1]
    return calls, {"loop": (looped(design, **form), None), "one": (program(design, 1), None), "two": (program(design, 2), None)}


def then(names):
    return f"%c, %d = func.call @loop({names}) : ({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})"


def ones(name):
    return f"%c = func.call @one({name}) : ({PANEL}) -> {PANEL}\n  %d = func.call @one(%c) : ({PANEL}) -> {PANEL}"


def both(names):
    return f"%c = func.call @two({names}) : ({PANEL}, {PANEL}) -> {PANEL}\n  %d = func.call @one(%c) : ({PANEL}) -> {PANEL}"


def executed(code, memory=bytes(1 << 16)):
    from atlas_mlir.exactness.penguin_model import penguin_binary, run_at

    run, after = run_at(code, BASE, memory, max_cycles=100_000, binary=penguin_binary())
    assert run.halt == "ecall"
    return [row["addr"] - BASE for row in run.dma], after, run.instructions


@pytest.mark.parametrize("following, first, second", [
    # The next loop reads the range that this one read.
    (then("%x, %y"), 0, 12288),
    # An image without a loop follows, with one slot for each tensor.
    (ones("%z"), 12288, 16384),
])
def test_a_looped_image_joins_its_neighbors(design, following, first, second):
    calls, images = loops(design, following)
    assert launch_groups(calls, images, 1 << 17, design) == [calls]
    tiles = b"".join(bytes([n]) * SIZE for n in (1, 2))
    places, after, _ = executed(link_launch(calls, images, design).code, tiles.ljust(1 << 16, b"\0"))
    # Each loop loads and stores one tile a round, and the ports of a range keep their distance.
    assert places[:4] == [0, 4096, 2048, 8192] and after[4096:][:SIZE] + after[8192:][:SIZE] == tiles
    assert places[4:6] == [first, second]
    if len(calls) == 2:
        assert places[6:] == [first + SIZE, second + SLOT_BYTES]
        assert after[second:][:SIZE] + after[second + SLOT_BYTES:][:SIZE] == tiles


@pytest.mark.parametrize("following", [then("%a, %b"), then("%b, %a"), then("%y, %x"), then("%a, %x")])
def test_a_tensor_in_another_piece_starts_the_next_launch(design, following):
    calls, images = loops(design, following)
    assert [len(group) for group in launch_groups(calls, images, 1 << 17, design)] == [1, 1]
    with pytest.raises(ValueError, match="needs a tensor of the launch in another place"):
        link_launch(calls, images, design)


@pytest.mark.parametrize("following, loads", [
    (both("%a, %b"), [4096, 8192]), (both("%b, %a"), [8192, 4096]), (both("%x, %y"), [0, 2048]),
    (both("%a, %y"), [4096, 2048]), (ones("%x"), [0]), (ones("%b"), [8192])])
def test_a_port_uses_its_place_inside_an_earlier_range(design, following, loads):
    calls, images = loops(design, following)
    assert launch_groups(calls, images, 1 << 17, design) == [calls]
    launch = link_launch(calls, images, design)
    tiles = b"".join(bytes([n]) * SIZE for n in (1, 2))
    places, after, _ = executed(launch.code, tiles.ljust(1 << 16, b"\0"))
    assert places[4:] == [*loads, 12288, 12288, 16384]
    # The image without a loop stores the last tile that it loaded, and the host writes each tile once.
    last = tiles[SIZE * (loads[-1] in (2048, 8192)):][:SIZE]
    assert after[12288:][:SIZE] == after[16384:][:SIZE] == last
    assert [port["address"] - BASE for _, port in launch.inputs] == [0, 2048]


@pytest.mark.parametrize("following", [both("%y, %x"), ones("%y")])
def test_a_port_without_an_addi_needs_a_whole_slot(design, following):
    calls, images = loops(design, following)
    assert [len(group) for group in launch_groups(calls, images, 1 << 17, design)] == [1, 2]
    with pytest.raises(ValueError, match="does not use its slot"):
        link_launch(calls, images, design)


FIXED = [("SW", dict(rs1=0, rs2=7, immediate_low=0, immediate_high=0))]  # An image with this word cannot move.


@pytest.mark.parametrize("late, following, relayed", [
    ((), ones, [0, 1, 1]), (FIXED, ones, [0, 0, 1]), (FIXED, lambda name: both(f"{name}, %c"), [0, 1, 1]),
    ((), lambda name: both("%c, %c"), [0, 1, 1])])
def test_one_lui_reads_a_tensor_that_an_earlier_launch_stored(design, late, following, relayed):
    # Alone, an image stores half a slot after its base, where a LUI without an ADDI does not reach.
    rows = ones("%x").replace("@one", "@first", 1).splitlines()[:1] + [
        row.replace("%d", "%e").replace("%c =", "%d =").replace("(%c)", "(%d)") for row in following("%x").splitlines()]
    if following is ones:
        rows[1] = rows[1].replace("(%x)", "(%c)")
    calls, images = loops(design, "\n  ".join(rows))
    images["first"], calls, moves = (program(design, 1, late=late), None), calls[1:], {}
    groups = launch_groups(calls, images, 1, design, moves)
    placed, reads = place_launches(groups, images, moves)
    launches = [link_launch(group, images, design, None, placed[number], reads) for number, group in enumerate(groups)]
    assert [len(launch.relayed) for launch in launches] == relayed
    for before, after, held in zip(launches, launches[1:], relayed[1:], strict=False):
        (_, store), loads = transfers(design, before.code)[-1], transfers(design, after.code)[:-1]
        assert (("DMA_LOAD_ANY", store) in loads) == bool(held)


def test_a_first_image_without_an_addi_for_a_port_inside_its_range_runs_alone(design):
    calls, images = loops(design, ones("%z"))
    apart = BASE + 5 * SLOT_BYTES
    wide = looped(design, extra=[*constant(8, apart), ("DMA_LOAD_ANY", dict(
        channel=2, host_address_register=8, local_address_register=4, size_register=9)), ("DMA_WAIT_ANY", dict(channel=2))])
    wide.abi["inputs"].append(dict(wide.abi["inputs"][1], index=2, address=apart))
    text = LOOPS.replace(f"@loop({PANEL}, ", f"@loop({PANEL}, {PANEL}, ").replace(
        "@loop(%x, %y) : (", f"@loop(%x, %y, %y) : ({PANEL}, ")
    calls, images["loop"] = list(ir.entry_function(ir.parse(text.replace("NEXT", ones("%z")))).body.block.ops)[:-1], (wide, None)
    groups = launch_groups(calls, images, 1 << 17, design)
    assert [len(group) for group in groups] == [1, 2]
    assert link_launch(groups[0], images, design).code == wide.code


def test_equal_code_with_other_ranges_is_followed_again(design):
    # Three loads at 0, 2048, and 4096. In one range only the first address needs a whole slot, and as ports the third too.
    calls = list(ir.entry_function(ir.parse(f"""
func.func private @range({PANEL}, {PANEL}, {PANEL}) -> {PANEL}
func.func private @loop({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})
func.func private @ports({PANEL}, {PANEL}, {PANEL}) -> {PANEL}
func.func @main(%x: {PANEL}, %y: {PANEL}, %z: {PANEL}) -> ({PANEL}, {PANEL}) {{
  %c = func.call @range(%x, %y, %z) : ({PANEL}, {PANEL}, {PANEL}) -> {PANEL}
  %a, %b = func.call @loop(%x, %y) : ({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})
  %d = func.call @ports(%a, %z, %y) : ({PANEL}, {PANEL}, {PANEL}) -> {PANEL}
  func.return %c, %d : {PANEL}, {PANEL}
}}
""")).body.block.ops)[:-1]
    images = {"range": (program(design, 3), None), "loop": (looped(design), None), "ports": (program(design, 3), None)}
    images["range"][0].abi["loop"] = dict(streamed_base=BASE, streamed_bytes=3 * SIZE)
    assert images["range"][0].code == images["ports"][0].code
    assert launch_groups(calls, images, 1 << 17, design) == [[call] for call in calls]


def test_a_port_inside_a_padded_range_needs_a_whole_slot_at_the_base_of_the_range():
    port = dict(bytes=SIZE, dtype="bf16", layout="bf16_column_halves")
    abi = dict(inputs=[dict(port, address=BASE), dict(port, address=BASE + SIZE)], outputs=[],
               loop=dict(streamed_base=BASE, streamed_bytes=2 * SIZE))
    padded = SimpleNamespace(abi=dict(abi, inputs=abi["inputs"][1:]))
    places = launch_link._Places(BASE)
    assert places.add(SimpleNamespace(arguments=["a", "b"], results=[]), SimpleNamespace(abi=abi)) == [BASE, BASE + SIZE]
    assert places.add(SimpleNamespace(arguments=["b"], results=[]), padded, {BASE}) == [BASE + SIZE]
    assert places.add(SimpleNamespace(arguments=["a"], results=[]), padded, {BASE}) is None


def test_a_range_of_three_tiles_gets_its_place_first():
    port = dict(bytes=SIZE, dtype="bf16", layout="bf16_column_halves")
    single = SimpleNamespace(abi=dict(inputs=[dict(port, address=BASE)], outputs=[]))
    three = SimpleNamespace(abi=dict(inputs=[dict(port, address=BASE + i * SIZE) for i in range(3)], outputs=[],
                                     loop=dict(streamed_base=BASE, streamed_bytes=3 * SIZE)))
    rows = [(SimpleNamespace(arguments=[*names], results=[]), image) for names, image in (("c", single), ("abc", three))]
    assert launch_link._placed(rows, BASE) == [[BASE + 2 * SIZE], [BASE, BASE + SIZE, BASE + 2 * SIZE]]


def test_a_range_gets_its_place_before_an_earlier_port(design):
    """The first image stores one tile of the range that the loop reads."""
    _, images = loops(design, ones("%a"))
    calls = list(ir.entry_function(ir.parse(LOOPS.replace("@loop(%x, %y)", "@loop(%c, %y)").replace(
        "  %a, %b =", f"  %c = func.call @one(%x) : ({PANEL}) -> {PANEL}\n  %a, %b =").replace("  NEXT\n", "").replace(
        "return %c, %d", "return %a, %b"))).body.block.ops)[:-1]
    assert launch_groups(calls, images, 1 << 17, design) == [calls]
    places, after, _ = executed(link_launch(calls, images, design).code, b"".join(bytes([n]) * SIZE for n in range(32)))
    (load, made), (first, stored, second, last) = places[:2], places[2:]
    assert (first, second) == (made, made + SIZE)
    assert (after[stored], after[last]) == (load // SIZE, second // SIZE)


@pytest.mark.parametrize("names", [
    "%e, %e",  # An image stores the tile in one place, and the loop reads two.
    "%z, %g",  # The store of %g has no ADDI, so it does not reach the second tile of the range.
])
def test_a_range_that_an_earlier_store_does_not_reach_starts_a_launch(design, names):
    calls, images = loops(design, f"""%e = func.call @one(%z) : ({PANEL}) -> {PANEL}
  %g = func.call @two(%z, %y) : ({PANEL}, {PANEL}) -> {PANEL}
  {then(names)}""")
    assert launch_groups(calls, images, 1 << 17, design) == [calls[:-1], calls[-1:]]


def test_a_launch_without_an_addi_does_not_read_a_tile_inside_an_earlier_range(design):
    calls, images = loops(design, f"""%e = func.call @one(%z) : ({PANEL}) -> {PANEL}
  %f, %d = func.call @loop(%z, %e) : ({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})
  %g = func.call @two(%z, %e) : ({PANEL}, {PANEL}) -> {PANEL}
  %c = func.call @one(%e) : ({PANEL}) -> {PANEL}
  %h = func.call @one(%z) : ({PANEL}) -> {PANEL}""")
    moves = {}
    groups = launch_groups(calls, images, 1 << 17, design, moves)
    assert groups == [calls[:4], calls[4:]]
    places, reads = place_launches(groups, images, moves)
    first, last = (link_launch(group, images, design, None, places[number], reads) for number, group in enumerate(groups))
    assert not last.relayed and [value for value, _ in last.inputs] == [calls[1].results[0], calls[1].arguments[0]]
    memory = b"".join(bytes([n]) * SIZE for n in range(32))
    source, at = (first.ports[1][role][0]["address"] - BASE for role in ("inputs", "outputs"))
    assert executed(first.code, memory)[1][at:at + SIZE] == memory[source:source + SIZE]


def test_places_that_overlap_are_refused(design, monkeypatch):
    calls, images = loops(design, then("%x, %y"))
    add = launch_link._Places.add

    def close(places, *image, **ranges):
        addresses = add(places, *image, **ranges)
        places.end -= SLOT_BYTES
        return addresses

    monkeypatch.setattr(launch_link._Places, "add", close)
    with pytest.raises(ValueError, match="two tensors of a launch overlap"):
        link_launch(calls, images, design)


def test_ports_that_overlap_in_one_range_are_refused(design):
    calls, images = loops(design, then("%x, %y"))
    images["loop"][0].abi["inputs"][1]["address"] -= SIZE // 2
    with pytest.raises(ValueError, match="two tensors of a launch overlap"):
        link_launch(calls, images, design)


def test_a_loop_whose_abi_names_no_range_runs_alone(design, capsys):
    calls, images = loops(design, then("%x, %y"))
    del images["loop"][0].abi["loop"]
    assert launch_groups(calls, images, 1 << 17, design) == [calls[:1], calls[1:]]
    assert capsys.readouterr().out.endswith("a constant reaches 0x90000800, outside one port or range\n")


def test_packing_needs_room_for_the_whole_range(design, monkeypatch):
    calls, images = loops(design, both("%a, %b"))
    packed = {"loop": (looped(design, apart=SIZE), None)}
    assert launch_link.keeps_gathers(calls, images, packed, 1 << 17, design, ())
    monkeypatch.setattr(launch_link, "KEPT", KEPT[:SIZE])
    assert not launch_link.keeps_gathers(calls, images, packed, 1 << 17, design, ())


def test_a_range_moves_as_one_piece(design, monkeypatch):
    calls, images = loops(design, then("%x, %y"))
    members = [("loop", images["loop"][0].code, images["loop"][0].abi)] * 2
    addresses = link_launch(calls, images, design).record["addresses"]
    apart = [addresses[0], [addresses[1][0], addresses[1][1] + SLOT_BYTES, *addresses[1][2:]]]
    with pytest.raises(ValueError, match="the ports of one range move apart"):
        join_images(members, apart, design)
    move = launch_link.move_ports
    monkeypatch.setattr(launch_link, "move_ports", lambda code, *rest: ([w for w, in struct.iter_unpack("<I", code)], move(code, *rest)[1]))
    with pytest.raises(ValueError, match="does not use its slot"):
        link_launch(calls, images, design)


def test_a_constant_moves_with_the_addresses_that_it_reaches(design):
    """The LUI of the output base alone states an address of the streamed range, and its ADDI comes later."""
    streamed, output = BASE + 0x400, BASE + 0x1400
    upper, lower = constant(19, output)
    calls, images = loops(design, then("%x, %y"), streamed=streamed, output=output,
                          bases=([*constant(18, streamed), upper], [NOP, lower]))
    assert launch_groups(calls, images, 1 << 17, design) == [calls]
    places, _, _ = executed(link_launch(calls, images, design).code)
    assert places == [0, 4096, 2048, 8192, 0, 12288, 2048, 16384]


def test_a_loop_may_start_after_the_first_tile_of_its_range(design):
    calls, images = loops(design, then("%x, %y"), output=BASE + 5 * SIZE)
    images["loop"][0].abi["loop"].update(output_base=BASE + 4 * SIZE, output_bytes=5 * SIZE)
    images["loop"][0].abi["outputs"].insert(0, dict(images["loop"][0].abi["outputs"][0], address=BASE + 4 * SIZE))
    members = [("loop", images["loop"][0].code, images["loop"][0].abi)] * 2
    new = [[BASE + 4096 * n, BASE + 4096 * n + SIZE, *(BASE + 4096 * (n + 1) + SIZE * i for i in (0, 1, 3))] for n in (0, 4)]
    assert executed(join_images(members, new, design))[0] == [0, 6144, 2048, 10240, 16384, 22528, 18432, 26624]


LOAD = "DMA_LOAD_ANY", dict(channel=0, host_address_register=7, local_address_register=4, size_register=9)
WAIT = "DMA_WAIT_ANY", dict(channel=0)


@pytest.mark.parametrize("form, reason", [
    (dict(step=2 * SIZE), "outside one port or range"),
    # A second step takes the streamed address into the output range.
    (dict(output=BASE + 2 * SIZE, extra=[("ADD", dict(rd=18, rs1=18, rs2=22))]), "outside one port or range"),
    (dict(streamed=BASE + SIZE, output=BASE + 4 * SIZE, bases=(
        [("LUI", dict(rd=17, upper_immediate=0x90001)), ("ADDI", dict(rd=18, rs1=17, immediate=0x800))],
        constant(19, BASE + 4 * SIZE))), "one LUI does not state every place of its port or range"),
    # A word reads the LUI before the ADDI, so the two are not one constant.
    (dict(streamed=BASE + SIZE, output=BASE + 4 * SIZE, bases=(
        [("LUI", dict(rd=18, upper_immediate=0x90001)), ("ADDI", dict(rd=16, rs1=18, immediate=0)),
         ("ADDI", dict(rd=18, rs1=18, immediate=0x800))], constant(19, BASE + 4 * SIZE))),
     "one LUI does not state every place of its port or range"),
    (dict(extra=[("ADD", dict(rd=5, rs1=18, rs2=19))]), "ADD reads a DRAM address"),
    (dict(extra=[("SW", dict(rs1=0, rs2=18, immediate_low=0, immediate_high=0))]), "SW reads a DRAM address"),
    (dict(extra=[("DMA_LOAD_ANY", dict(LOAD[1], size_register=18)), WAIT]), "DMA_LOAD_ANY reads a DRAM address"),
    (dict(extra=[("ADDI", dict(rd=7, rs1=0, immediate=0)), LOAD, WAIT]), "a DMA address does not start from a constant"),
    (dict(extra=[("DMA_CONFIG_ANY", dict(channel=0, host_base_register=5))]), "a DMA base other than zero"),
    (dict(extra=[("BGE", dict(branch(2)[1], rs1=0, rs2=22)), NOP]), "BGE is a branch that the walk does not take"),
    (dict(extra=[("ECALL", {})]), "the image has 2 ECALL words and not one"),
    (dict(extra=[jump(-7), NOP]), "ECALL halts without its completion"),
    (dict(extra=[jump(5000), NOP]), "redirect leaves the program"),
    (dict(extra=[jump(0), NOP]), "the image does not end within 1000 words"),
])
def test_a_loop_that_cannot_be_followed_runs_alone(design, capsys, monkeypatch, form, reason):
    monkeypatch.setattr(launch_link, "WALK_WORDS", 1000)
    calls, images = loops(design, then("%x, %y"), **form)
    assert launch_groups(calls, images, 1 << 17, design) == [calls[:1], calls[1:]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image loop runs alone, ") and line.endswith(reason)


@pytest.mark.parametrize("value, compare", [
    (("XORI", dict(rd=5, rs1=20, immediate=1)), ("BEQ", 5, 0)), (("XORI", dict(rd=5, rs1=20, immediate=1)), ("BNE", 5, 0)),
    (("ADDI", dict(rd=5, rs1=20, immediate=-1 & 0xFFF)), ("BLT", 5, 0)), (("ADDI", dict(rd=5, rs1=20, immediate=0)), ("BLT", 0, 5)),
    (("SLTIU", dict(rd=5, rs1=20, immediate=1)), ("BEQ", 5, 0)), (("SLTIU", dict(rd=5, rs1=4, immediate=-1 & 0xFFF)), ("BEQ", 5, 0)),
])
def test_the_walk_lists_the_transfers_that_the_words_run(design, value, compare):
    """In one round, in both, or in none, a branch skips a load. Its delay slot sets the address of the next one."""
    name, first, second = compare
    skip = name, dict(branch(4)[1], rs1=first, rs2=second)
    image = looped(design, extra=[value, skip, ("ADDI", dict(rd=7, rs1=18, immediate=0)), LOAD, WAIT, LOAD, WAIT])
    walked = launch_link._walk(image.code, image.abi, design)
    assert [address - BASE for _, address in walked] == executed(image.code)[0]


def test_a_range_takes_as_many_slots_as_it_needs(design):
    calls, images = loops(design, then("%x, %y"), output=BASE + 4 * SIZE)
    images["loop"][0].abi["loop"]["streamed_bytes"] = 3 * SIZE
    assert link_launch(calls, images, design).record["addresses"][0] == [
        BASE, BASE + SIZE, BASE + 8192, BASE + 8192 + SLOT_BYTES]


LINK = 24
MOVED = "ADD", dict(rd=4, rs1=4, rs2=LINK)


@pytest.mark.parametrize("early, reader", [
    # The link was zero before the call, and with zero the branch would skip a second address of the store.
    ([("BEQ", dict(branch(3)[1], rs1=LINK, rs2=0)), NOP, UPPER], "BEQ"),
    # The store takes its tile from another place in VMEM.
    ([MOVED], "ADD"),
    ([("AUIPC", dict(rd=LINK, upper_immediate=0)), MOVED], "ADD"),
    # The same, unless the bytes that the image loaded are zero and the link gets another value.
    ([*constant(5, 0), *constant(10, 0x80000), ("LHU", dict(rd=5, rs1=10, immediate=0)), *[NOP] * 4, on_data(3), NOP,
      *constant(LINK, 0), MOVED], "ADD"),
])
def test_an_image_that_uses_its_own_place_as_a_value_runs_alone(design, linked, capsys, early, reader):
    """What a call and an AUIPC write depends on where the image stands, and a launch moves the image."""
    calls, images, _ = linked
    tool = launch_link._tool("transfer_calls")
    image = program(design, 2, first=[("ADDI", dict(rd=LINK, rs1=0, immediate=0))], early=early)
    names, words = [name for name, _ in decoded(design, image.code)], [word for word, in struct.iter_unpack("<I", image.code)]
    load = names.index("DMA_LOAD_ANY")
    words[load:load + 2] = tool.call(LINK, len(words) - load), tool.SLOT
    words += tool.routine(tool.LOAD, (7, 4, 9, LINK, 25, 26, 27, 28, 29))
    images["b"] = SimpleNamespace(code=struct.pack(f"<{len(words)}I", *words), abi=image.abi), None
    assert launch_groups(calls, images, 1 << 17, design)[:2] == [[calls[0]], [calls[1]]]
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith("image b runs alone, word ") and line.endswith(f"{reader} reads its own place or a DRAM address")


@pytest.mark.parametrize("room, enabled, direct", [(12 * 1024, True, False), (16 * 1024, True, True), (16 * 1024, False, False)])
def test_direct_output_must_fit_with_workspace_and_images(tmp_path, monkeypatch, design, room, enabled, direct):
    linked = tmp_path / "linked.mlir"
    linked.write_text(f"""
func.func private @a({PANEL}) -> {PANEL}
func.func @main(%x: {PANEL}) -> {PANEL} {{
  %0 = func.call @a(%x) : ({PANEL}) -> {PANEL}
  func.return %0 : {PANEL}
}}""")
    for name in ("image-graph.json", "compile.json", "input.mlir", "abi.json", "program.bin"):
        (tmp_path / name).touch()
    plain = program(design, 1)
    plain.abi["geometry"].update(tile_m=32, register_bytes=1024, result_registers=2)
    code, _, _ = launch_link._tool("call_blocks").call_blocks(design, plain.code)
    image = DeviceImage({}, plain.abi, code, "")
    # The input needs padding. Aligning the output costs more than the copy saves in workspace.
    case = SimpleNamespace(inputs=[SimpleNamespace(dtype="bf16", shape=(32, 16), nbytes=1024)],
                           outputs=[SimpleNamespace(dtype="bf16", shape=(32, 32), nbytes=SIZE)])
    memory = SimpleNamespace(base=BASE - SLOT_BYTES, end=BASE + room)
    monkeypatch.setattr(authored_application, "deployment_ddr", lambda _: (memory,))
    (launch,), *_ = authored_application.publish_placed(
        tmp_path / "out", linked, {"a": (image, tmp_path / "compile.json")}, {}, [dict(name="x", kind="input")],
        [None], case, "test", design=design, clock=1, onchip=False, last_steps=[None], direct_output=enabled)
    assert ("staging" in launch.stored[0]) == direct
    assert bool(launch.outputs) != direct
    driver = (tmp_path / "out/handoff/capsule_combined.c").read_text()
    assert ("join_outputs(NULL, list)" in driver) != direct
    assert "memmove(outputs" not in driver
    assert "move(ctx, ports, writes, 0, outputs, 0)" in driver


@pytest.mark.parametrize("fault", (None, "step", "base", "short", "twice", "reader"))
def test_loop_stores_partition_the_result(design, fault):
    (call, last), _ = loops(design, then("%a, %b" if fault == "reader" else "%x, %y"))
    a, b = call.results
    join = last.next_op
    join.set_operands((a, b))
    parts = [(0, 64 if fault == "step" else 128, 32, 64),
             (dict(base=32, twice=0).get(fault, 64), 128, 31 if fault == "short" else 32, 64)]
    rows = authored_application._output_rows(join, parts, SLOT_BYTES)
    if fault:
        assert not rows
        return
    output = BASE + SLOT_BYTES
    plain = looped(design, apart=SIZE, output=output)
    plain.abi["loop"]["held_lines"] = 1
    code, _, _ = launch_link._tool("call_blocks").call_blocks(design, plain.code)
    image = DeviceImage({}, plain.abi, code, "")
    moved = launch_link.in_place(image, {i: rows[v][1] for i, v in enumerate(call.results, 2)}, design)
    addresses = [BASE, BASE + SIZE, output, output + 64]
    with pytest.raises(ValueError, match="range move apart"):
        join_images([("direct", moved.code, moved.abi)], [[*addresses[:3], output]], design)
    words = join_images([("direct", moved.code, moved.abi)], [addresses], design)
    original = b"".join(bytes([i]) * 32 for i in range(128))
    _, actual, _ = executed(words, original + b"\xff" * 4160)
    assert actual == original + b"".join(bytes([row + half]) * 32 for row in range(32)
                                         for half in (0, 32, 64, 96)) + b"\xff" * 64


def test_a_direct_store_must_finish_before_completion(design):
    image = program(design, 1, wait_store=False)
    image.abi["outputs"][0]["step"] = 64
    with pytest.raises(ValueError, match="DMA order check failed.*program ends while the DMA"):
        join_images([("direct", image.code, image.abi)], [launch_link.port_addresses(image.abi)], design)


@pytest.mark.parametrize("delta", (-2048, -64, 32))
def test_a_wrong_loop_increment_keeps_the_join(design, delta):
    plain = looped(design, apart=SIZE, extra=[("ADDI", dict(rd=19, rs1=19, immediate=delta & 4095))])
    plain.abi["loop"]["held_lines"] = 1
    code, _, _ = launch_link._tool("call_blocks").call_blocks(design, plain.code)
    image = DeviceImage({}, plain.abi, code, "")
    assert launch_link.in_place(image, {2: 128, 3: 128}, design) is image


def test_images_with_calls_share_a_launch_and_a_stored_tensor(design, linked):
    """The routines of an image stand behind its last word, and the launch jumps over them to the next image."""
    from atlas_mlir.exactness.penguin_model import run_at

    calls, images, _ = linked
    call_blocks = launch_link._tool("call_blocks").call_blocks
    plain, called = link_launch(calls[:2], images, design), {}
    for name, (image, group) in images.items():
        code, record, _ = call_blocks(design, image.code)
        assert len(record["calls"]) == len(image.abi["inputs"]) + 1
        called[name] = SimpleNamespace(code=code, abi=image.abi), group
        # Each call has the ADDI of its address, so every port reaches any place.
        assert launch_link._can_move(name, called[name][0], design) == (set(), launch_link._can_move(name, image, design)[1])
    assert launch_groups(calls, called, 1 << 17, design) == launch_groups(calls, images, 1 << 17, design)
    launch = link_launch(calls[:2], called, design)
    assert launch.record["addresses"] == plain.record["addresses"]
    # One jump and its NOP stand in place of the two words that publish the completion of the first image.
    assert len(launch.code) == sum(len(called[name][0].code) for name in "ab")
    memory, found = bytes(at * 31 % 253 for at in range(4 * SLOT_BYTES)), []
    for code, size in ((plain.code, 2048), (launch.code, 32)):
        run, after = run_at(code, BASE, memory, max_cycles=200_000)
        assert run.halt == "ecall" and {row["bytes"] for row in run.dma} == {size}
        found.append((after, [sorted((row["op"], row["addr"] + at) for row in run.dma[start:start + 2048 // size]
                                     for at in range(0, size, 32)) for start in range(0, len(run.dma), 2048 // size)]))
    assert found[0] == found[1]


ALL_USED = (1 << len(KEPT) // PLACE) - 1  # A bit for each place in the VMEM.


def chain(design, *swap):
    """Six images and a host step. %1 has three readers, one of them behind the host step, and %2 and %3 have one each."""
    text = f"""
func.func private @one({PANEL}) -> {PANEL}
func.func private @other({PANEL}) -> {PANEL}
func.func private @two({PANEL}, {PANEL}) -> {PANEL}
func.func private @host({PANEL}) -> {PANEL}
func.func @main(%x: {PANEL}) -> {PANEL} {{
  %0 = func.call @one(%x) : ({PANEL}) -> {PANEL}
  %1 = func.call @one(%0) : ({PANEL}) -> {PANEL}
  %2 = func.call @one(%1) : ({PANEL}) -> {PANEL}
  %3 = func.call @two(%1, %2) : ({PANEL}, {PANEL}) -> {PANEL}
  %4 = func.call @other(%3) : ({PANEL}) -> {PANEL}
  %5 = func.call @host(%4) : ({PANEL}) -> {PANEL}
  %6 = func.call @two(%5, %1) : ({PANEL}, {PANEL}) -> {PANEL}
  func.return %6 : {PANEL}
}}"""
    for old, new in zip(swap[::2], swap[1::2], strict=True):
        text = text.replace(old, new)
    calls = list(ir.entry_function(ir.parse(text)).body.block.ops)[:-1]
    return calls, {name: (program(design, inputs), None) for name, inputs in (("one", 1), ("other", 1), ("two", 2))}


def link_chain(design, room=None):
    """Link the images before and after the host step. With ROOM they leave only that many bytes at the end of the VMEM."""
    calls, images = chain(design)
    moves = {}
    groups = launch_groups(calls, images, 1 << 17, design, moves)
    assert groups == [calls[:5], calls[5:6], calls[6:]]
    if room is not None:
        moves = {name: (bare, ALL_USED >> room // PLACE) for name, (bare, _) in moves.items()}
    places, reads = place_launches(groups, images, moves)
    return calls, [link_launch(groups[number], images, design, None, places[number], reads) for number in (0, 2)]


def test_tiles_that_only_images_read_wait_in_vmem_for_a_later_launch(design):
    from atlas_mlir.exactness.penguin_model import run_at

    calls, (first, last) = link_chain(design)
    tile, vmem = bytes(range(256)) * 8, b"\xcd" * len(KEPT)
    made = []
    for launch, given in (first, tile), (last, bytes(SIZE)):
        run, after = run_at(launch.code, BASE, given.ljust(1 << 15, b"\0"), max_cycles=100_000,
                            vmem=[(0, vmem)], dump_vmem=[(0, len(vmem))])
        (_, port), = launch.outputs
        vmem, at = run.vmem[0], port["address"] - BASE
        made.append(after[at:at + SIZE])
        # The host, which names the ports in DRAM, hears nothing of a tile in VMEM.
        dram = {row["addr"] for row in run.dma if row["mem"] == "dram"}
        assert dram == {port["address"] for port in [*(port for _, port in launch.inputs), *launch.stored]}
    # Each image stores the last tile that it loaded, and the second launch loads %1 from where the first one stored it.
    assert made == [tile, tile] and not last.relayed and first.kept > last.kept and len(last.kept) == 1


def test_a_tile_of_2_kib_waits_at_an_odd_kib(design):
    from atlas_mlir.exactness.penguin_model import run_at

    # Two tiles take the lowest place in turn, also where it starts a whole slot.
    assert link_chain(design, SLOT_BYTES)[1][0].kept == {KEPT.stop - SLOT_BYTES}
    _, (launch, _) = link_chain(design, SIZE + PLACE)
    assert launch.kept == {KEPT.stop - SIZE - PLACE}
    tile, (_, port), = bytes(range(256)) * 8, *launch.outputs
    _, after = run_at(launch.code, BASE, tile.ljust(1 << 15, b"\0"), max_cycles=100_000, vmem=[(0, b"\xcd" * len(KEPT))])
    assert after[port["address"] - BASE:][:SIZE] == tile


def test_tiles_wait_at_the_first_place_for_a_lui_that_points_below_it(design):
    from atlas_mlir.exactness.penguin_model import run_at

    calls, images = loops(design, then("%a, %b").replace("@loop", "@next"), apart=SIZE)
    first = [*constant(18, BASE), *constant(24, SLOT_BYTES), ("ADD", dict(rd=18, rs1=18, rs2=24))]
    images["next"] = looped(design, streamed=BASE + SLOT_BYTES, bases=(first, constant(19, BASE + 3 * SIZE + SLOT_BYTES)),
                            output=BASE + 3 * SIZE + SLOT_BYTES), None
    moves = {}
    groups = launch_groups(calls, images, 1 << 17, design, moves)
    assert groups == [calls]
    places, reads = place_launches(groups, images, moves)
    launch = link_launch(calls, images, design, None, places[0], reads)
    assert launch.kept == {KEPT.start, KEPT.start + SIZE}
    memory = b"\1" * SIZE + b"\2" * SIZE  # The loop loads both tiles, wherever the range of its inputs stands.
    _, after = run_at(launch.code, BASE, memory.ljust(1 << 16, b"\0"), max_cycles=100_000)
    assert [after[port["address"] - BASE:][:SIZE] for _, port in launch.outputs] == [memory[:SIZE], memory[SIZE:]]


@pytest.mark.parametrize("room, waiting", [
    # %0 and then %2 take the first place, and %3 and %1 have ports without an ADDI, so each needs a slot of its own.
    (3 * SLOT_BYTES, {0, 1, 2, 3}), (2 * SLOT_BYTES, {0, 2, 3}), (SLOT_BYTES, {0, 2}), (SIZE, {2}), (0, set())])
def test_a_place_in_vmem_has_one_tile_until_its_last_reader(design, room, waiting):
    calls, launches = link_chain(design, room)
    lives = {}
    for call, abi in zip([*calls[:5], calls[6]], [abi for launch in launches for abi in launch.ports], strict=True):
        for value, port in zip([*call.arguments, *call.results], [*abi["inputs"], *abi["outputs"]], strict=True):
            if port["address"] < BASE:
                lives.setdefault((calls.index(value.owner), port["address"]), []).append(calls.index(call))
    assert {number for number, _ in lives} == waiting and all(address >= KEPT.stop - room for _, address in lives)
    for (one, place), ours in lives.items():
        for (other, taken), theirs in lives.items():
            assert one == other or abs(place - taken) >= SIZE or ours[-1] < theirs[0] or theirs[-1] < ours[0]


def sized(images, size):
    for image, _ in images.values():
        for i, port in enumerate([*image.abi["inputs"], *image.abi["outputs"]]):
            port.update(address=BASE + size * i, bytes=size)


def ranged(images, tile):
    """Let the second port of an image be the first or the second tile, 0 or 1, of a range that has no other port."""
    sized(images, SIZE // 2)
    two = images["two"][0].abi
    two["inputs"][1]["address"] = BASE + SLOT_BYTES
    two["loop"] = dict(streamed_base=BASE + SLOT_BYTES - tile * SIZE // 2, streamed_bytes=SIZE)


def small(images):
    """Make %3 a quarter of a tile, so that the other tiles get their places first."""
    for port in (images["two"][0].abi["outputs"][0], images["other"][0].abi["inputs"][0]):
        port.update(bytes=SIZE // 4)


@pytest.mark.parametrize("change, waiting", [
    (lambda images, moves: None, {0, 1, 2, 3}),
    # The host writes %x, which two images read.
    (("@one(%0)", "@one(%x)"), {1, 2, 3}),
    # The host reads %3 too.
    (("@host(%4)", "@host(%3)"), {0, 1, 2}),
    # %1 is stored in another layout than one image reads.
    (lambda images, moves: images["two"][0].abi["inputs"][0].update(layout="bf16_row_halves"), {0, 2, 3}),
    # One image reads %1 in one call and %2 in another as the first or second tile of a loop's range, which moves as a
    # whole. The other images have no place for the start of the range.
    (lambda images, moves: ranged(images, 0), {0, 1, 2, 3}),
    (lambda images, moves: ranged(images, 1), {0, 3}),
    # %1 is the first tile of a range in one call and the second one in another.
    (lambda images, moves: images["two"][0].abi.update(loop=dict(streamed_base=BASE, streamed_bytes=2 * SIZE)), {0, 3}),
    # Without the last reader of %1, it and %2 are a range of two tiles, whose places %3 does not get too. The last place of
    # all is none for them, since the image that reads the range and stores %3 uses it.
    (("@two(%5, %1)", "@two(%5, %5)", lambda images, moves: [
        sized(images, SIZE // 2), small(images), moves.update(two=(set(), ALL_USED + 1 >> 1)),
        images["two"][0].abi.update(loop=dict(streamed_base=BASE, streamed_bytes=SIZE))]), {0, 1, 2, 3}),
    # All six places of %1 are taken, between the first and the last call too.
    (lambda images, moves: [sized(images, 3 * SIZE), small(images)], {0, 1, 2, 3}),
    # Two places of a tile are free, and only the second one starts a whole slot, which %3 needs. So %2 takes the first one.
    (lambda images, moves: moves.update(
        dict.fromkeys(moves, (set(), ALL_USED & ~0b111100)), other=({BASE}, ALL_USED & ~0b111100)), {0, 2, 3}),
    # Two tiles of 1 KiB share the last 2 KiB.
    (lambda images, moves: [sized(images, SIZE // 2), moves.update(
        dict.fromkeys(moves, (set(), ALL_USED >> SIZE // PLACE)))], {0, 2, 3}),
    # The host reads %3 from DRAM, so %4, the last result of the launch, waits for a later one.
    (("@host(%4)", "@host(%3)", "@two(%5, %1)", "@two(%5, %4)"), {0, 1, 2, 4}),
    # All results of the launch could wait, so the smallest one, %3, stays in DRAM.
    (("@host(%4)", "@host(%x)", "@two(%5, %1)", "@two(%4, %1)", lambda images, moves: small(images)), {0, 1, 2, 4}),
    # The image cannot move, so the linker takes it as using all of the VMEM.
    (lambda images, moves: moves.update(two=None), {0})])
def test_a_tile_waits_in_vmem_only_with_one_form_and_one_place(design, change, waiting):
    changes = change if isinstance(change, tuple) else (change,)
    calls, images = chain(design, *(swap for swap in changes if isinstance(swap, str)))
    moves = dict.fromkeys(images, (set(), 0))
    for edit in filter(callable, changes):
        edit(images, moves)
    kept = launch_link._keep([calls[:5], calls[5:6], calls[6:]], images, moves)
    assert {calls.index(value.owner) for value in kept} == waiting
    # The image that reads %2 also reads %1 and stores %3.
    spans = sorted((at, at + images[launch_link.symbol(value.owner)][0].abi["outputs"][0]["bytes"])
                   for value, at in kept.items() if 0 < calls.index(value.owner) < 4)
    assert all(end <= start for (_, end), (start, _) in itertools.pairwise(spans))


ONES = "\n  ".join(f"%{name} = func.call @one(%z) : ({PANEL}) -> {PANEL}" for name in "efgh")


@pytest.mark.parametrize("sizes, following, waiting", [
    # Two launches make two tiles each, and each keeps its first one in DRAM.
    ((1, 2, 2, 2), f"""{ONES}
  %c = func.call @two(%e, %f) : ({PANEL}, {PANEL}) -> {PANEL}
  %d = func.call @two(%g, %h) : ({PANEL}, {PANEL}) -> {PANEL}""", {"f", "h"}),
    # The only tile of the first launch is the second one of a range, so the whole range stays there. The next launch may
    # make only the other tile.
    ((1, 1, 3, 1), f"{ONES}\n  {then('%f, %e')}", set()), ((1, 1, 1, 2, 1), f"{ONES}\n  {then('%f, %e')}", set()),
    # A host step without results has nothing to keep.
    ((1, 1, 1, 1), f"func.call @host(%z) : ({PANEL}) -> ()\n  {both('%a, %b')}", set()),
    # Two ranges have as many bytes, and the first one, which stays, has a gap.
    ((2, 2), f"""%e, %f = func.call @next(%x, %y) : ({PANEL}, {PANEL}) -> ({PANEL}, {PANEL})
  %c = func.call @two(%a, %b) : ({PANEL}, {PANEL}) -> {PANEL}
  %d = func.call @two(%e, %f) : ({PANEL}, {PANEL}) -> {PANEL}""", {"e", "f"})])
def test_each_launch_keeps_a_result_of_its_own_in_dram(design, sizes, following, waiting):
    calls, images = loops(design, following)
    images["next"] = looped(design, apart=SIZE), None
    rest = iter(calls)
    groups = [[*itertools.islice(rest, size)] for size in sizes]
    kept = launch_link._keep(groups, images, dict.fromkeys(images, (set(), 0)))
    assert {value.name_hint for value in kept} == waiting


@pytest.mark.parametrize("word, known, start", [
    # The word lies where the second tile would, or between the two tiles.
    (SLOT_BYTES, True, 2 * SLOT_BYTES), (SLOT_BYTES, False, 0), (SIZE, True, 0)])
def test_the_tiles_of_a_range_wait_together_on_bytes_that_no_image_uses(design, word, known, start):
    """A loop stores %a and %b, and two launches later an image reads them. Between them one writes a WORD into bank 0."""
    from atlas_mlir.exactness.penguin_model import run_at

    calls, images = loops(design, f"""%e = func.call @one(%z) : ({PANEL}) -> {PANEL}
  %f = func.call @busy(%e) : ({PANEL}) -> {PANEL}
  {both("%b, %a")}""")
    images["loop"][0].abi["outputs"].reverse()  # The first result, %a, is the second tile of the range.
    images["busy"] = program(design, 1, first=[
        *constant(8, word), ("SW", dict(rs1=8, rs2=0, immediate_low=4, immediate_high=0))]), None
    groups, moves = [calls[:2], calls[2:3], calls[3:]], {}
    launch_groups(calls, images, 1 << 17, design, moves)
    # Only the first four slots are free, and the range needs one and a half.
    others = ALL_USED & ~0xFFFF
    moves = {name: (bare, others | (used if known else 0)) for name, (bare, used) in moves.items()}
    places, reads = place_launches(groups, images, moves)
    tiles, vmem = [bytes([n]) * SIZE for n in (1, 2, 3)], b"\xcd" * len(KEPT)
    memory, stored = b"".join(tiles).ljust(1 << 16, b"\0"), []
    for number, group in enumerate(groups):
        launch = link_launch(group, images, design, None, places[number], reads)
        # The next launch reads %e, which stays in DRAM, since the two tiles of the range are more bytes.
        assert (len(launch.relayed), len(launch.kept)) == ((1, 0) if number == 1 else (0, 2))
        run, memory = run_at(launch.code, BASE, memory, max_cycles=100_000, vmem=[(0, vmem)], dump_vmem=[(0, len(vmem))])
        vmem, = run.vmem
        stored.append(memory[launch.stored[-1]["address"] - BASE:][:SIZE])
    first, second = sorted(launch.kept)
    assert (first - KEPT.start, second - first) == (start, SLOT_BYTES)
    # The last image stores the tile that it loaded last, %a, and the others store %z.
    assert stored[:2] == [tiles[2]] * 2 and (stored[2] == tiles[1]) == known


@pytest.mark.parametrize("names, waiting", [
    # Two images store the tiles of a range 2 KiB apart. The store of %g has no ADDI, so it reaches only the first of them.
    ("%e, %f", 2), ("%g, %f", 2), ("%e, %g", 0),
    # A tile has one place, and here it needs two.
    ("%e, %e", 0)])
def test_a_range_waits_only_where_every_image_reaches_its_tiles(design, names, waiting):
    calls, images = loops(design, f"""%e = func.call @one(%z) : ({PANEL}) -> {PANEL}
  %f = func.call @one(%z) : ({PANEL}) -> {PANEL}
  %g = func.call @two(%z, %e) : ({PANEL}, {PANEL}) -> {PANEL}
  %h = func.call @one(%z) : ({PANEL}) -> {PANEL}
  {then(names)}""")
    moves = {}
    # The room ends before the last loop.
    room = sum(len(images[launch_link.symbol(call)][0].code) for call in calls[:-1])
    groups = launch_groups(calls, images, room, design, moves)
    assert groups == [calls[:-1], calls[-1:]]
    places, reads = place_launches(groups, images, moves)
    first, last = (link_launch(group, images, design, None, places[number], reads) for number, group in enumerate(groups))
    # The host hears nothing of a tile that waits for the loop of the next launch.
    assert len(last.kept) == waiting and not first.kept & {port["address"] for _, port in first.outputs}
    assert authored_application._placed_source("first", first, 32, [0] * len(first.inputs), [0] * len(first.outputs))


def test_the_walk_finds_the_vmem_that_an_image_uses(design):
    store = [("LUI", dict(rd=8, upper_immediate=0xC1)), ("SW", dict(rs1=8, rs2=0, immediate_low=4, immediate_high=0))]
    data = [*store, ("LW", dict(rd=10, rs1=8, immediate=0)), ("SW", dict(rs1=10, rs2=0, immediate_low=0, immediate_high=0))]
    used = lambda words, **more: launch_link._can_move("image", program(design, 1, first=words, **more), design)[1]
    shifted = [("ADDI", dict(rd=8, rs1=0, immediate=0xC1)), ("SLLI", dict(rd=8, rs1=8, shift=12)), store[1]]
    # The image itself holds one tile at the start of bank 2.
    assert used([]) == 0b11 << 512 and used(store) == used(shifted) == 0b11 << 512 | 1 << 0xC1000 // PLACE
    # It loads the tile, and stores one a KiB behind.
    assert used([], early=[("ADDI", dict(rd=4, rs1=4, immediate=SIZE // 2 // 4))]) == 0b111 << 512
    # An address from data can be anywhere.
    assert used(data) == ALL_USED


@pytest.mark.parametrize("operation, address", [
    pytest.param(("AND", dict(rs1=8, rs2=9)), 0xC1000, id="and"),
    pytest.param(("ANDI", dict(rs1=8, immediate=0x800)), 0xC1000, id="andi-negative"),
    pytest.param(("SUB", dict(rs1=8, rs2=12)), None, id="sub-unknown"),
    pytest.param(("AND", dict(rs1=12, rs2=9)), None, id="and-unknown"),
    pytest.param(("ANDI", dict(rs1=12, immediate=0)), None, id="andi-unknown"),
])
def test_the_walk_follows_integer_vmem_addresses(design, operation, address):
    name, operands = operation
    words = [*constant(8, 0xC1404), *constant(9, 0xC3000),
             ("LW", dict(rd=12, rs1=8, immediate=0)),
             (name, dict(rd=10, **operands)),
             ("SW", dict(rs1=10, rs2=0, immediate_low=0, immediate_high=0))]
    image = program(design, 1, first=words)
    spans = []
    launch_link._walk(image.code, image.abi, design, spans.append)
    assert spans[1] == (None if address is None else (address, address + 4))
    if address is None:
        assert launch_link._can_move("image", image, design)[1] == ALL_USED


def test_the_walk_wraps_subtraction_to_32_bits(design):
    words = [("ADDI", dict(rd=8, rs1=0, immediate=1)),
             ("ADDI", dict(rd=11, rs1=0, immediate=2)),
             ("SUB", dict(rd=9, rs1=8, rs2=11)),
             ("ADDI", dict(rd=10, rs1=0, immediate=0xFFF)),
             ("BNE", dict(branch(3)[1], rs1=9, rs2=10)), NOP,
             ("SW", dict(rs1=9, rs2=0, immediate_low=1, immediate_high=0))]
    image = program(design, 1, first=words)
    spans = []
    launch_link._walk(image.code, image.abi, design, spans.append)
    assert spans[0] == (0, 4)


@pytest.mark.parametrize("before, tiles, form, relayed", [
    # The third port of @next is no part of its range.
    ("", "%a, %b, %a", {}, 2),
    # The tiles stand at another distance or in another layout.
    ("", "%a, %b, %z", dict(apart=SIZE), 0),
    ("", "%a, %b, %z", dict(layout="bf16_row_halves"), 0),
    # The range of @next starts below the DRAM of the program, where only its one LUI points.
    ("", "%a, %b, %z", dict(pad=3 * SLOT_BYTES), 2),
    # The one LUI of the range, or of the third port, does not reach the middle of a slot. Then the host copies both tiles.
    ("", "%a, %b, %z", dict(shift=SIZE), 0),
    ("", "%a, %b, %z", dict(shift=SIZE, pad=SIZE), 2),
    ("", "%a, %b, %a", dict(shift=SIZE, pad=SIZE), 0),
    # A range with an ADDI does reach it, but not if another image of the launch has one LUI for %a.
    ("", "%a, %b, %z", dict(shift=SIZE, low=SIZE), 2),
    (f"%e = func.call @one(%a) : ({PANEL}) -> {PANEL}", "%a, %b, %z", dict(shift=SIZE, low=SIZE), 0),
    # The tiles wait over a launch between, but one that cannot move may lie on them.
    (f"%e = func.call @one(%z) : ({PANEL}) -> {PANEL}", "%a, %b, %z", {}, 2),
    (f"%e = func.call @busy(%z) : ({PANEL}) -> {PANEL}", "%a, %b, %z", {}, 0),
    # The tiles come from two launches, from two ranges of one launch, or from two pieces of one image.
    (f"%e = func.call @one(%z) : ({PANEL}) -> {PANEL}", "%a, %e, %z", {}, 0),
    (then("%x, %y").replace("%c, %d", "%e, %f"), "%a, %f, %z", {}, 0),
    (f"%e, %f = func.call @split(%z) : ({PANEL}) -> ({PANEL}, {PANEL})", "%e, %f, %z", {}, 0)])
def test_a_loop_reads_a_range_that_an_earlier_launch_stored(design, before, tiles, form, relayed):
    """The results of @loop stand APART in a range that starts SHIFT bytes before them, and @next reads tiles a slot apart in
    a range that starts PAD bytes before them, and LOW bytes after a slot of the image."""
    from atlas_mlir.exactness.penguin_model import run_at

    pad, shift, start = form.get("pad", 0), form.get("shift", 0), BASE + form.get("low", 0)
    third, last, output = BASE + 8 * SLOT_BYTES, BASE + 3 * SLOT_BYTES, BASE + 6 * SLOT_BYTES
    more = lambda name, address: [*constant(8, address), (name, dict(LOAD[1], channel=2, host_address_register=8)),
                                  ("DMA_WAIT_ANY", dict(channel=2))]
    first = [*constant(18, start), *constant(24, pad), ("ADD", dict(rd=18, rs1=18, rs2=24))]
    reader = looped(design, streamed=start + pad, step=SLOT_BYTES, output=output, bases=(first, constant(19, output)),
                    extra=more(LOAD[0], third))
    reader.abi["inputs"].append(dict(reader.abi["inputs"][1], index=2, address=third))
    reader.abi["loop"].update(streamed_base=start, streamed_bytes=pad + 2 * SLOT_BYTES)
    for port in reader.abi["inputs"]:
        port["layout"] = form.get("layout", port["layout"])
    split = program(design, 1, late=more("DMA_STORE_ANY", last))
    split.abi["outputs"].append(dict(split.abi["outputs"][0], index=1, address=last))
    split.abi["loop"] = dict(output_base=last - SLOT_BYTES, output_bytes=SLOT_BYTES + SIZE)
    calls, images = loops(design, f"{before}\n  %c, %d = func.call @next({tiles}) : ({', '.join([PANEL] * 3)}) -> ({PANEL}, {PANEL})",
                          output=BASE + 2 * SLOT_BYTES + shift, apart=form.get("apart", SLOT_BYTES))
    images["loop"][0].abi["loop"].update(output_base=BASE + 2 * SLOT_BYTES, output_bytes=shift + 2 * SLOT_BYTES)
    images |= {"next": (reader, None), "busy": (program(design, 1, late=FIXED), None), "split": (split, None)}
    moves = {}
    launch_groups(calls, images, 1 << 17, design, moves)
    groups = [[call] for call in calls]
    if "@loop" in before or "(%a)" in before:
        groups = [calls[:-1], calls[-1:]] if "@loop" in before else [calls[:1], calls[1:]]
    moves = {name: move and (move[0], ALL_USED) for name, move in moves.items()}  # Nothing waits in VMEM.
    places, reads = place_launches(groups, images, moves)
    launches = [link_launch(group, images, design, None, places.get(n), reads) for n, group in enumerate(groups)]
    assert len(launches[-1].relayed) == relayed
    held, memory = {value: bytes([n]) * SIZE for n, value in enumerate(calls[0].parent.args, 1)}, bytes(1 << 17)
    for call in calls:  # Each image copies its tiles, and @split its one tile twice.
        held.update(zip(call.results, map(held.get, [*call.arguments] * 2)))
    for launch in launches:
        for value, port in launch.inputs:
            at = port["address"] - BASE
            memory = memory[:at] + held[value] + memory[at + SIZE:]
        memory = run_at(launch.code, BASE, memory, max_cycles=100_000)[1]
        assert all(memory[port["address"] - BASE:][:SIZE] == held[value] for value, port in launch.outputs)
    assert [value for value, _ in launch.outputs] == list(calls[-1].results)


def test_a_tile_that_the_host_copies_takes_all_ranges_with_it():
    port = lambda number: dict(address=BASE + number * SIZE, bytes=SIZE, dtype="bf16", layout="bf16_column_halves")
    abi = lambda inputs, outputs, **loop: SimpleNamespace(abi=dict(inputs=[*map(port, inputs)], outputs=[*map(port, outputs)], loop=loop))
    calls = list(ir.entry_function(ir.parse(f"""
func.func private @store({PANEL}) -> ({PANEL}, {PANEL}, {PANEL})
func.func private @read({', '.join([PANEL] * 5)}) -> {PANEL}
func.func @main(%x: {PANEL}) -> {PANEL} {{
  %a, %b, %c = func.call @store(%x) : ({PANEL}) -> ({PANEL}, {PANEL}, {PANEL})
  %d = func.call @read(%b, %c, %a, %b, %a) : ({', '.join([PANEL] * 5)}) -> {PANEL}
  func.return %d : {PANEL}
}}""")).body.block.ops)[:-1]
    # The three tiles are stored from the middle of a slot on, where the last port of @read, one LUI, does not reach %a.
    images = {"store": (abi([0], [3, 4, 5], output_base=BASE + 2 * SIZE, output_bytes=4 * SIZE), None),
              "read": (abi([0, 1, 2, 3, 4], [6], lhs_base=BASE, lhs_bytes=2 * SIZE, rhs_base=BASE + 2 * SIZE, rhs_bytes=2 * SIZE), None)}
    relayed = lambda bare: launch_link._relayed([[call] for call in calls], images, {"store": (set(), 0), "read": (bare, 0)})[0]
    assert {value.name_hint for value, _ in relayed(set())} == {"a", "b", "c"} and not relayed({BASE + 4 * SIZE})
