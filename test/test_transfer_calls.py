"""Transfers of blocks become calls of a routine, and each other form of such a call is refused."""
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest
from merlin.contracts import isa, load_design

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from call_blocks import LEAST, _Program, call_blocks, check_blocks  # noqa: E402
from check_delay_floors import _signed12, check_floors, decode_image  # noqa: E402
from compile import check_calls  # noqa: E402
from check_dma_ring import check_binary  # noqa: E402
from transfer_calls import SIZE as ROUTINE, _distance, aimed, routine, written_out  # noqa: E402

DRAM, SIZE, VMEM = 0x90000000, 2048, 0x8000  # the first block, its bytes, and its VMEM word
LOAD, STORE, WAIT = "DMA_LOAD_ANY", "DMA_STORE_ANY", "DMA_WAIT_ANY"
NOP, HALT = ("ADDI", dict(rd=0, rs1=0, immediate=0)), ("ECALL", {})


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ.get("ATLAS_MERLIN_SPEC", ROOT.parent / "merlin/examples/designs/atlas/spec")))


def pack(design, words):
    return struct.pack(f"<{len(words)}I", *(
        word if type(word) is int else word(design) if callable(word) else isa.encode(design.isa["instructions"], *word)
        for word in words))


def unpack(image):
    return [word for word, in struct.iter_unpack("<I", image)]


def addi(rd, rs1, immediate):
    return "ADDI", dict(rd=rd, rs1=rs1, immediate=immediate & 0xFFF)


def lui(rd, upper):
    return "LUI", dict(rd=rd, upper_immediate=upper)


def move(name, channel, size=9):
    return name, dict(channel=channel, host_address_register=7, local_address_register=4, size_register=size)


def wait(channel):
    return WAIT, dict(channel=channel)


def delay(cycles):
    return "DELAY", dict(cycles=cycles)


def jump(name, words, **registers):
    fields = "10_1 11 19_12 20" if name == "JAL" else "4_1 10_5 11 12"
    row = dict(registers, **{f"immediate_{field}": 0 for field in fields.split()})
    return lambda design: aimed(isa.encode(design.isa["instructions"], name, row), words)


LW, SW = ("LW", dict(rd=20, rs1=0, immediate=0)), ("SW", dict(rs1=0, rs2=20, immediate_high=0, immediate_low=4))


def straight(*, blocks=4, before=(delay(8),), first=(), behind=(), last=(), size=SIZE):
    """Load each block and store it again behind the blocks. BEFORE stands right before each command."""
    words = [*first, ("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), lui(9, size + 0x800 >> 12)]
    words += [addi(9, 9, size), *[NOP] * 20]
    for step in range(2 * blocks):
        dram, vmem = DRAM + step * size, VMEM + step % blocks * size // 4
        words += [lui(4, vmem + 0x800 >> 12), addi(4, 4, vmem), lui(7, dram + 0x800 >> 12), addi(7, 7, dram)]
        words += [*before, move(LOAD if step < blocks else STORE, step % 4), wait(step % 4), *behind]
    return [*words, *last, NOP, NOP, addi(1, 0, 1), ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), HALT]


def called(design, words):
    """The image before and after the step, and the word before it that each call stands for. Every other word stays."""
    old = pack(design, words)
    new, record, places = call_blocks(design, old)
    assert places is not None, record
    was, now = unpack(old), unpack(new)
    sites = [places.index(at) for at in record["calls"]]
    assert places == [pc + sum(site < pc for site in sites) for pc in range(len(was))]
    code = now[:min(record["routines"])]
    assert {code[at + 1] for at in record["calls"]} <= set(unpack(pack(design, [delay(3), addi(7, 7, 0)])))
    assert len(now) == len(was) + len(sites) + ROUTINE * len(record["routines"])
    for pc, word in enumerate(was):
        jumps = word & 0x7F in (0x63, 0x6F)
        assert pc in sites or (code[places[pc]] == word if not jumps else
                               places[pc] + _distance(code[places[pc]]) == places[pc + _distance(word)])
    assert check_binary(new)["status"] == "PASS" and not check_floors(design, new)
    return SimpleNamespace(old=old, new=new, words=now, sites=sites, calls=record["calls"], routines=record["routines"],
                           link=now[record["calls"][0]] >> 7 & 31)


@pytest.fixture(scope="module")
def pair(design):
    pair = called(design, straight())
    assert len(pair.calls) == 8
    pair.load, pair.store = pair.routines
    return pair


def written(new):
    """The registers that the calls change."""
    return {word >> 7 & 31 for word in new.words[new.routines[0]:new.routines[0] + 5]} | {new.link}


def run(code, **options):
    from atlas_mlir.exactness.penguin_model import run_at

    data = bytes((7 * at + at // 256) % 251 for at in range(8 * SIZE))
    return run_at(code, DRAM, data[:4 * SIZE] + bytes(12 * SIZE), max_cycles=200_000, **options)


def refusal(*args):
    """Why the build of an image stops at its calls."""
    with pytest.raises(ValueError) as error:
        check_calls(*args)
    return str(error.value)


def test_calls_move_the_same_bytes_line_by_line(design, pair):
    (was, wanted), (now, found) = run(pair.old), run(pair.new)
    assert was.halt == now.halt == "ecall" and wanted == found and wanted[:4 * SIZE] == wanted[4 * SIZE:8 * SIZE]
    for op, start in (("load", 0), ("store", 4 * SIZE)):
        rows = [(row["addr"] - DRAM, row["bytes"]) for row in now.dma if row["op"] == op]
        # Each byte once: the lower halves of a block, and then the upper ones.
        assert rows == [(start + block + half + line, 32) for block in range(0, 4 * SIZE, SIZE)
                        for half in (0, 32) for line in range(0, SIZE, 64)]


def test_the_return_goes_to_the_word_behind_the_delay_slot(design):
    """JAL links the index of its delay slot on the reference, so `JALR x0, link, 1` skips it and `, 0` runs it again."""
    for offset, steps in ((1, 1), (0, 2)):
        words = [lui(7, DRAM >> 12), lui(4, 8), addi(9, 0, 32), addi(20, 0, 0),
                 jump("JAL", 7, rd=8), addi(7, 7, 64), move(LOAD, 0), wait(0), addi(1, 0, 1),
                 ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), HALT]
        # The second way back leaves for the word behind the call after two runs of its slot.
        routine = [addi(20, 20, 1), ("JALR", dict(rd=0, rs1=8, immediate=offset)), NOP]
        found, _ = run(pack(design, [*words, *routine]))
        assert found.halt == "ecall" and [row["addr"] - DRAM for row in found.dma] == [64 * steps]


# Each fault puts one word at a place of the image.
FAULTS = {
    "a return to the delay slot": (lambda p: p.load + ROUTINE - 2, lambda p: ("JALR", dict(rd=0, rs1=p.link, immediate=0)), "calls no"),
    "a return by another register": (lambda p: p.load + ROUTINE - 2, ("JALR", dict(rd=0, rs1=20, immediate=1)), "calls no"),
    "a word in the slot of the return": (lambda p: p.load + ROUTINE - 1, addi(20, 0, 1), "calls no routine"),
    "another word in it": (lambda p: p.store + 1, addi(20, 20, 0), "calls no routine"),
    "a program that runs on into it": (lambda p: p.load - 1, NOP, "runs on into it"),
    "a call of its second word": (lambda p: p.calls[1], lambda p: jump("JAL", p.load + 1 - p.calls[1], rd=p.link), "calls no"),
    "a call past the end": (lambda p: p.calls[1], lambda p: jump("JAL", p.store + 9 - p.calls[1], rd=p.link), "calls no"),
    "a call with another link": (lambda p: p.calls[1], lambda p: jump("JAL", p.load - p.calls[1], rd=20), "calls no routine"),
    "a call whose link the routine sets": (
        lambda p: p.calls[1], lambda p: jump("JAL", p.load - p.calls[1], rd=p.words[p.load] >> 7 & 31), "calls no routine"),
    "a call that does not link": (lambda p: p.calls[1], lambda p: jump("JAL", p.load - p.calls[1], rd=0), "a jump into"),
    "a call in a delay slot": (lambda p: p.calls[1] - 1, jump("BEQ", 3, rs1=1, rs2=2), "or is in one"),
    "a word in the slot": (lambda p: p.calls[1] + 1, NOP, "another word in its delay slot"),
    "a jump into it": (lambda p: 4, lambda p: jump("BEQ", p.load + 5 - 4, rs1=1, rs2=2), "a jump into"),
    "a jump to the slot of a call": (lambda p: 4, lambda p: jump("BEQ", p.calls[0] + 1 - 4, rs1=1, rs2=2), "to the delay slot"),
    "a return elsewhere": (lambda p: 4, ("JALR", dict(rd=0, rs1=20, immediate=1)), "JALR target is unknown"),
}


@pytest.mark.parametrize("name", FAULTS)
def test_every_tool_that_follows_an_image_refuses_another_form(design, pair, name):
    at, word, reason = FAULTS[name]
    words = list(pair.words)
    # A jump and a fault that depends on the image are both functions.
    words[at(pair)] = word(pair) if callable(word) and word.__code__.co_varnames[0] == "p" else word
    image = pack(design, words)
    assert image != pair.new
    result = check_binary(image)
    assert result["status"] == "REFUSED" and "cannot be followed" in result["reason"]
    with pytest.raises(ValueError, match=reason):
        check_floors(design, image)


@pytest.mark.parametrize("change, reason", [
    # The program waits for all channels at its end, so only the return shows that the routine has not waited for one.
    (lambda body: [*body[:-6], 0x13, *body[-5:]], "a routine returns while the DMA launch"),
    (lambda body: [*body[:-3], 0x13, *body[-2:]], "a routine returns while the DMA launch"),
    (lambda body: [*body[:-2], body[-2] + (1 << 20), body[-1]], "returns to another word"),
    (lambda body: [*body[:-2], body[-2] - (1 << 20), body[-1]], "returns to another word"),
], ids=("without its last wait of channel 0", "without that of channel 3", "a return one word later", "a return to the slot"))
def test_a_fault_in_the_routine_that_we_write_is_refused(design, monkeypatch, change, reason):
    """Every tool compares a routine with the one that `routine` writes, so that comparison follows a fault in it."""
    import call_blocks as step
    import transfer_calls

    good = transfer_calls.routine
    for module in (step, transfer_calls):
        monkeypatch.setattr(module, "routine", lambda *args: change(good(*args)))
    old = pack(design, straight(last=[wait(channel) for channel in range(4)]))
    new, why, places = call_blocks(design, old)
    assert reason in (why if places is None else refusal(design, old, new, ports(4, 4)))


def test_a_refusal_names_a_word_of_the_image_with_calls(design):
    small = [addi(22, 0, 32), lui(4, 8), lui(7, (DRAM >> 12) + 5), delay(8), move(STORE, 3, size=22), wait(3)]
    new = called(design, straight(last=[*small, LW, delay(8), addi(21, 20, 0)]))
    launch, load = (new.words.index(unpack(pack(design, [word]))[0]) for word in (small[4], LW))
    new.words[launch + 1] = unpack(pack(design, [NOP]))[0]
    image = pack(design, new.words)
    result = check_binary(image)
    assert decode_image(design, image)[result["word"]] == HALT and f"DMA launch at word {launch} " in result["reason"]
    new.words[load + 1] = unpack(pack(design, [NOP]))[0]
    assert [(row["word"], row["reader_word"]) for row in check_floors(design, pack(design, new.words))] == [(load, load + 2)]


def test_a_branch_that_the_calls_put_out_of_reach_is_refused_with_its_word(design):
    new = called(design, straight(first=[NOP], last=[NOP] * 2000))
    new.words[0], = unpack(pack(design, [jump("BEQ", 2047, rs1=20, rs2=21)]))
    result = check_binary(pack(design, new.words))
    assert (result["status"], result["word"]) == ("REFUSED", 0) and "a branch over" in result["reason"]


def ports(inputs, outputs):
    """The ABI of an image whose operands and results are tiles of 2 KiB, one behind the other."""
    tiles = [dict(address=DRAM + at * SIZE, bytes=SIZE, dtype="bf16", layout="row_major") for at in range(inputs + outputs)]
    return dict(schema="atlas.oot.tile-abi.v1", inputs=[dict(tile, index=at) for at, tile in enumerate(tiles[:inputs])],
                outputs=[dict(tile, index=at) for at, tile in enumerate(tiles[inputs:])])


def test_calls_that_compute_something_else_stop_the_build(design, pair):
    assert check_calls(design, pair.old, pair.new, ports(4, 4)) is None
    words = list(pair.words)
    words[pair.calls[1] - 2] = addi(7, 7, SIZE + 32)  # another address
    with pytest.raises(ValueError, match="computes something else"):
        check_calls(design, pair.old, pack(design, words), ports(4, 4))


@pytest.mark.parametrize("place, word", ((-3, lui(4, 9)), (-2, lui(7, (DRAM >> 12) + 1)), (3, addi(22, 0, 32))), ids=("VMEM", "DRAM", "size"))
def test_calls_that_move_other_bytes_stop_the_build(design, place, word):
    """No result shows the last block and the 64 bytes behind it."""
    new = called(design, straight(last=[lui(4, 8), lui(7, DRAM >> 12), delay(8), move(LOAD, 0), wait(0),
                                        addi(22, 0, 64), delay(8), move(LOAD, 1, size=22), wait(1)]))
    assert check_calls(design, new.old, new.new, ports(4, 4)) is None
    words = list(new.words)
    words[new.calls[-1] + place] = word
    with pytest.raises(ValueError, match="moves other bytes"):
        check_calls(design, new.old, pack(design, words), ports(4, 4))


@pytest.mark.parametrize("fault", ("two loads exchanged", "a lost wait", "a lost DELAY", "a jump one word off", "a word more"))
def test_a_changed_word_beside_the_calls_stops_the_build(design, fault):
    """The run on random operands accepts each of these images."""
    first, second = (("VLOAD", dict(destination=register, rs1=0, immediate=0)) for register in (2, 3))
    new = called(design, straight(last=[first, delay(40), second, delay(40), delay(9), jump("BEQ", 3, rs1=0, rs2=0), *[NOP] * 4]))
    check_blocks(design, new.old, new.new)
    words, at = list(new.words), new.words.index(unpack(pack(design, [first]))[0])
    if fault == "two loads exchanged":
        words[at], words[at + 2] = words[at + 2], words[at]
    elif fault == "a jump one word off":
        words[at + 5] = aimed(words[at + 5], 4)
    elif fault == "a word more":
        words.append(0x13)
    else:
        words[at + 4 if fault == "a lost DELAY" else new.calls[-1] + 2] = 0x13
    assert check_calls(design, new.old, pack(design, words), ports(4, 4)) is None
    with pytest.raises(ValueError, match="more or fewer words" if fault == "a word more" else "another word than the program had"):
        check_blocks(design, new.old, pack(design, words))


def test_a_call_stands_only_for_a_transfer_and_an_image_has_whole_words(design, pair):
    was = unpack(pair.old)
    was[pair.sites[0]] = 0x13
    with pytest.raises(ValueError, match=f"word {pair.calls[0]}: another word than the program had"):
        check_blocks(design, pack(design, was), pair.new)
    with pytest.raises(ValueError, match="more or fewer words"):
        check_blocks(design, pair.old, pair.new + bytes(2))


def test_a_call_that_writes_a_register_in_use_stops_the_build(design, monkeypatch):
    """No result shows the word that the program stores from the register, so the run accepts both images."""
    old = pack(design, straight(first=[addi(1, 0, 5)], last=[("SW", dict(rs1=0, rs2=1, immediate_high=0, immediate_low=4))]))
    with monkeypatch.context() as patch:  # The step takes the register for its link.
        patch.setattr(_Program, "live", lambda program: [set()] * (len(program.words) + 1))
        blind, _, _ = call_blocks(design, old)
    new, record, _ = call_blocks(design, old)
    check_blocks(design, old, new)
    words, start = unpack(new), record["routines"][0]
    half, host, local, _, left = (word >> 7 & 31 for word in words[start:start + 5])
    link = words[record["calls"][0]] >> 7 & 31
    words[start:start + ROUTINE] = routine(words[start + 6] & 0x200007B, (7, 4, 9, link, half, host, local, left, 1))
    for image in blind, pack(design, words):
        assert check_calls(design, old, image, ports(4, 4)) is None
        with pytest.raises(ValueError, match="a register that the program reads"):
            check_blocks(design, old, image)


def test_calls_that_pass_the_cycle_limit_are_refused(design, pair, monkeypatch):
    from atlas_mlir_native.reference_eval.device import penguin

    monkeypatch.setattr(penguin()[0], "IMAGE_MAX_CYCLES", 100)
    assert "takes more than 100 cycles" in refusal(design, pair.old, pair.new, ports(4, 4))


def test_a_register_that_is_read_later_is_not_taken(design):
    """No output shows what the CSR write reads, at the end, behind a loop, or between the first two blocks."""
    loop = [addi(13, 0, 3), lui(4, 8), lui(7, DRAM >> 12), delay(8), move(LOAD, 0), wait(0), addi(13, 13, -1),
            jump("BNE", -6, rs1=13, rs2=0), NOP]
    words = straight()
    second = words.index(wait(0)) + 1
    for place in (lambda *word: straight(last=word), lambda *word: straight(last=[*loop, *word]),
                  lambda *word: [*words[:second], *word, *words[second:]]):
        for register in written(called(design, place())):
            for word in (addi(21, register, 0), ("CSRRW", dict(rd=0, rs1=register, csr=0xC11))):
                assert register not in written(called(design, place(word)))


@pytest.mark.parametrize("words, reason", [
    (straight(size=512), "no command that a call can replace"),
    (straight(first=[("AUIPC", dict(rd=20, upper_immediate=0))]), "a word depends on its own place"),
    (straight()[:-1], "a path runs on past the last word"),
    (straight(last=[LW, addi(21, 20, 8), addi(22, 21, 8), ("VLOAD", dict(destination=2, rs1=22, immediate=0))]),
     "a loaded value may reach a branch or an address"),
    (straight(last=[LW, jump("BNE", 2, rs1=20, rs2=0), NOP]), "a loaded value"),
    # A register holds a loaded value where the loop comes back, and a number where it begins.
    (straight(last=[addi(20, 0, 1), jump("BNE", 4, rs1=20, rs2=0), NOP, NOP, NOP, LW, jump("JAL", -5, rd=0), NOP]), "a loaded value"),
    (straight(last=[("CSRRS", dict(rd=20, rs1=0, csr=0xC00)), jump("BNE", 2, rs1=20, rs2=0), NOP]), "a loaded value"),
    (straight(last=[addi(21, register, 0) for register in range(5, 32)]), "no six registers are free at every call"),
    (straight(last=[addi(22, 0, 1024), move(STORE, 6, size=22), wait(6)]), "the commands do not share their registers"),
    # The words fit, and a branch around 2,044 of them does not reach over the calls between.
    (straight(first=[jump("BEQ", 2046, rs1=20, rs2=21), *[NOP] * 1900], last=[NOP] * 200), "a branch over"),
    ([*straight(), NOP], "the word before a routine runs on into it"),
])
def test_an_image_that_keeps_its_form_says_why(design, words, reason):
    old = pack(design, words)
    image, why, places = call_blocks(design, old)
    assert image == old and places is None and reason in why


@pytest.mark.parametrize("last", (
    [LW, *[NOP] * 20, SW], [LW, *[NOP] * 20, addi(20, 0, 2), addi(20, 20, -1), jump("BNE", -1, rs1=20, rs2=0), NOP],
    [LW, *[NOP] * 20, lui(20, 16), ("VLOAD", dict(destination=2, rs1=20, immediate=0)), delay(140)],
), ids=("only stored", "a counter", "an address"))
def test_a_loaded_value_that_reaches_no_branch_and_no_address_does_not_matter(design, last):
    new = called(design, straight(last=last))
    assert len(new.calls) == 8 and check_calls(design, new.old, new.new, ports(4, 4)) is None


def test_a_command_in_a_delay_slot_stays(design):
    words = straight()
    third, fourth = [pc for pc, (name, _) in enumerate(words) if name in (LOAD, STORE)][2:4]
    words[third - 1] = jump("BEQ", 2, rs1=0, rs2=0)
    words[4] = jump("BEQ", fourth - 4, rs1=1, rs2=2)  # A command that a jump goes to becomes a call.
    new = called(design, words)
    assert third not in new.sites and fourth in new.sites and len(new.sites) == 7


@pytest.mark.parametrize("word", (wait(3), addi(20, 0, 5)), ids=("wait", "scalar word"))
def test_a_word_in_the_delay_slot_of_a_branch_stays(design, word):
    """It runs on both ways of the branch. A block stands right behind it."""
    small = [addi(22, 0, 32), lui(4, 8), lui(7, (DRAM >> 12) + 5), delay(8), move(STORE, 3, size=22), lui(4, 12), lui(7, DRAM >> 12)]
    new = called(design, straight(last=[*small, jump("BEQ", 5, rs1=20, rs2=21), word, move(LOAD, 1), wait(1), NOP, wait(3)]))
    assert len(new.calls) == 9 and run(new.old)[1] == run(new.new)[1]


def test_calls_written_out_do_what_the_calls_do(pair):
    flat, origin = written_out(pair.words)
    assert len(flat) == len(origin) == pair.load + 8 * ROUTINE and max(origin) < len(pair.words)
    straight_run, called = (run(struct.pack(f"<{len(words)}I", *words)) for words in (flat, pair.words))
    assert [(row["op"], row["addr"], row["bytes"]) for row in straight_run[0].dma] == [
        (row["op"], row["addr"], row["bytes"]) for row in called[0].dma]
    assert straight_run[1] == called[1] and straight_run[0].cycles == called[0].cycles


def test_a_size_that_differs_by_path_is_not_known(design):
    """The size is 2,048 on one path, and another multiple of a group or none of them on the other."""
    for other in (1056, 3072):
        words = straight()
        # Branch over the word that sets the other size.
        words[5:8] = [jump("BEQ", 3, rs1=1, rs2=2), NOP, addi(9, 0, other) if other < 2048 else lui(9, 1)]
        image = pack(design, words)
        numbers = _Program(design, image).numbers()
        assert 9 not in numbers[words.index(move(LOAD, 0))] and numbers[5][9] == SIZE
        assert call_blocks(design, image)[1] == "no command that a call can replace"


def test_a_size_that_is_no_multiple_of_a_group_of_lines_stays_a_command(design):
    words = straight()
    first = words.index(move(LOAD, 0))
    words[first - 5] = addi(9, 0, 1152)  # a multiple of 128
    _, record, places = call_blocks(design, pack(design, words))
    assert places is None or places[first] not in record["calls"]


def test_a_register_that_is_read_only_behind_a_jump_is_not_taken(design):
    """The program ends on one path of a branch and reads the registers on the other one."""
    held = 2, 3, 5, 6, 8, 10  # straight() itself sets x1 at its end.
    end = [jump("BEQ", 4, rs1=20, rs2=21), NOP, HALT, NOP, *[addi(0, register, 0) for register in held], HALT]
    new = called(design, [*[addi(register, 0, register) for register in held], *straight()[:-1], *end])
    assert len(new.calls) == 8 and not set(held) & written(new)


def test_a_register_that_the_next_round_of_a_loop_reads_is_not_taken(design):
    """Each round reads the registers before its block, so only the way back needs them behind it."""
    held = 2, 3, 5, 6, 8, 10
    body = [*[addi(0, register, 0) for register in held], lui(4, 8), lui(7, DRAM >> 12), delay(8), move(LOAD, 0), wait(0)]
    body += [addi(13, 13, -1)]
    # Set right before the loop, so that nothing else keeps the registers alive at a call.
    new = called(design, straight(last=[*[addi(register, 0, register) for register in held], addi(13, 0, 3), *body,
                                        jump("BNE", -len(body), rs1=13, rs2=0), NOP]))
    assert len(new.calls) == 9 and not {*held, 13} & written(new) and run(new.old)[1] == run(new.new)[1]


def test_another_transfer_in_flight_at_a_call(design):
    """A call waits for the four channels that it uses. A transfer on another one would still hold its slot of the ring."""
    def words(channel):
        small = [addi(22, 0, 32), lui(4, 8), lui(7, (DRAM >> 12) + 5), delay(8), move(STORE, channel, size=22)]
        block = [lui(4, 12), lui(7, DRAM >> 12), delay(8), move(LOAD, 1), wait(1), wait(channel)]
        late = [lui(4, 12), lui(7, (DRAM >> 12) + 6), delay(8), move(STORE, 1), wait(1)]
        return straight(last=[*small, *block, *late])

    new = called(design, words(3))
    (was, wanted), (now, found) = run(new.old), run(new.new)
    assert was.halt == now.halt == "ecall" and wanted == found and any(wanted[0x5000:0x5020]) and any(wanted[0x6000:0x6800])
    old = pack(design, words(6))
    assert check_binary(old)["status"] == "PASS" and run(old)[1] == wanted
    assert "channel 6) is not known complete" in refusal(design, old, call_blocks(design, old)[0], ports(4, 4))


def between(*row, first=("VLI_ALL", dict(destination=32, immediate=1)), last=("VLOAD", dict(destination=0, rs1=0, immediate=0))):
    """Three blocks in flight, whose waits may stand in the ROW between two instructions that occupy a unit."""
    words = [("DMA_CONFIG_ANY", dict(channel=0, host_base_register=0)), addi(9, 0, 1024), *[NOP] * 20]
    for channel in range(3):
        words += [lui(4, 0x10), addi(4, 4, 256 * channel), lui(7, (DRAM >> 12) + channel), move(LOAD, channel)]
    left = [wait(channel) for channel in range(3) if wait(channel) not in row]
    return [*words, first, *row, last, *left, delay(140), addi(1, 0, 1), ("CSRRW", dict(rd=0, rs1=1, csr=0xC10)), HALT]


@pytest.mark.parametrize("row, pair_of, given, wrong", (
    # VLI_ALL writes m32 for 32 cycles and VLOAD m0 from its third one, so 30 cycles are the least.
    ([wait(0), wait(1), delay(25), wait(2)], {}, 25, 24),
    # VREDSUM_BF16 writes m32 so late that VLI_ONE still writes m0 before it, for 31 cycles at the most. The RTL writes the
    # sum one cycle later than Penguin, so the floors allow one more.
    ([delay(30)], dict(first=("VREDSUM_BF16", dict(destination=32, source=4)), last=("VLI_ONE", dict(destination=0, immediate=1))),
     30, 31),
    # A reader of a register that a scalar load sets.
    ([addi(5, 0, 1), wait(0), wait(1), wait(2), NOP, addi(21, 20, 0), delay(30)], dict(first=LW, last=SW), 30, None),
), ids=("shorter", "longer", "scalar load"))
def test_the_words_between_two_instructions_keep_their_distance(design, row, pair_of, given, wrong):
    """Both write one bank of the registers, or the second reads what a scalar load sets. A longer distance can be wrong too."""
    new = called(design, between(*row, **pair_of))
    assert len(new.calls) == 3 and run(new.old)[0].halt == run(new.new)[0].halt == "ecall"
    assert check_calls(design, new.old, new.new, ports(6, 1)) is None
    if wrong is None:
        return
    new.words[new.words.index(unpack(pack(design, [delay(given)]))[0])], = unpack(pack(design, [delay(wrong)]))
    bad = pack(design, new.words)
    assert bool(check_floors(design, bad)) == (wrong < given)
    with pytest.raises(RuntimeError, match=r"MrfBankWrite\(0\) taken"):
        run(bad)
    assert "MrfBankWrite(0) taken" in refusal(design, new.old, bad, ports(6, 1))


VLI, VL = ("VLI_ALL", dict(destination=32, immediate=5)), lambda to: ("VLOAD", dict(destination=to, rs1=15, immediate=32))
WIDE = ("VMUL_BF16", dict(destination=8, lhs=0, rhs=2)), ("VREDSUM_BF16", dict(destination=12, source=6))
SMALL = [lui(4, 12), lui(7, (DRAM >> 12) + 16), delay(8), move(STORE, 6, size=22)]


@pytest.mark.parametrize("first, then, small, taken", (
    (VLI, VL(0), False, "MrfBankWrite"), (VL(2), VL(4), False, "VmemReadPort"), (*WIDE, False, "MrfReadPort"),
    (VLI, VL(0), True, "MrfBankWrite"),
), ids=("bank of the registers", "port of a unit", "lanes", "a small transfer"))
def test_an_image_that_needs_a_stall_is_refused(design, first, then, small, taken):
    """Only a wait keeps two instructions apart, and behind a call it does not stall. Behind a small transfer the model still
    has the stall, but nothing says that the chip has it too."""
    words = straight(blocks=1, first=[lui(15, 16), addi(22, 0, 32)])
    at = words.index(wait(0))
    words[at:at + 1] = [wait(0), *SMALL, first, wait(6), then] if small else [first, wait(0), then]
    old = pack(design, [*words[:-4], delay(140), *words[-4:]])
    new, record, _ = call_blocks(design, old)
    assert len(record["calls"]) == 2 and run(old)[0].halt == "ecall"
    if small:
        assert run(new)[0].halt == "ecall"
    assert taken in refusal(design, old, new, ports(1, 1))


@pytest.mark.parametrize("kind", (LOAD, STORE))
def test_a_call_right_behind_a_store_waits_until_the_bank_is_free(design, kind):
    """The VSTORE takes its bank in the third cycle behind it. The command goes before that, and a routine would not."""
    # Offsets of 32 KiB and 128 KiB, so the same bank and the next one. The ADD copies the address, and the step does not follow it.
    for immediate, base, waits in ((256, 4, True), (1024, 4, False), (256, 15, True)):
        words = straight(blocks=1, last=[delay(40)], before=[("ADD", dict(rd=15, rs1=4, rs2=0)), delay(8)])
        at = next(pc for pc, (name, _) in enumerate(words) if name == kind)
        words.insert(at, ("VSTORE", dict(source=1, rs1=base, immediate=immediate)))
        old = pack(design, words)
        new, record, places = call_blocks(design, old)
        assert places[at + 1] in record["calls"] and len(record["calls"]) == 2
        between = unpack(new)[places[at] + 1:places[at + 1]]
        assert between == unpack(pack(design, [delay(32)] * waits))
        check_blocks(design, old, new)
        assert check_calls(design, old, new, ports(1, 1)) is None


@pytest.mark.parametrize("between, taken", [
    ([], True), ([delay(0)], False), ([wait(3)], False), ([delay(0)] * 2, False), ([wait(3), delay(0)], False), ([delay(0)] * 3, True),
], ids=("nothing", "a word", "a wait", "two words", "a wait and a word", "three words"))
def test_a_scalar_load_near_a_call(design, between, taken):
    """A load writes in the third cycle behind it, a JAL its link at once, and in one cycle the link would be lost. A wait
    between them may stall for any time. Right behind the load the SLOT keeps the first word of the routine out of that cycle."""
    small = [addi(22, 0, 32), lui(4, 8), lui(7, (DRAM >> 12) + 5), delay(8), move(STORE, 3, size=22)]
    block = [lui(4, 12), lui(7, DRAM >> 12), delay(8), LW, *between, move(LOAD, 1), wait(1), wait(3)]
    new = called(design, straight(last=[*small, *block]))
    assert len(new.calls) == 8 + taken and check_calls(design, new.old, new.new, ports(4, 4)) is None


def test_a_scalar_load_in_the_slot_of_a_branch_to_a_command(design):
    """The words before a command are those that run before it, not those that stand there."""
    words = straight(last=[lui(4, 12), lui(7, DRAM >> 12), delay(8), jump("BEQ", 4, rs1=0, rs2=0), LW, NOP, delay(0), delay(0),
                           move(LOAD, 1), wait(1)])
    assert len(call_blocks(design, pack(design, words))[1]["calls"]) == 8


def test_the_reason_names_the_words_that_strict_penguin_refuses(design, pair):
    bad = pack(design, between(delay(2)))  # VLOAD follows VLI_ALL too soon.
    assert refusal(design, bad, pair.new, ports(4, 4)).startswith("the words before the calls: ")
    assert refusal(design, pair.old, bad, ports(4, 4)).startswith("the words with calls and without transfers: ")


def test_a_call_takes_longer_than_any_instruction_is_at_work(design, pair):
    """So the distance between two words with a call between them needs no check."""
    from check_delay_floors import floors, read_table

    timing = floors(read_table(), design)
    longest = max(*timing.uses.values(), *timing.paths.values(), *timing.banks.values(), *timing.drain.values(), timing.completion)
    # The shortest block, one cycle for each word, as if no transfer ever held it up.
    pc, cycles, later, held = pair.load, 0, None, {9: LEAST}
    while (word := decode_image(design, pair.new)[pc])[0] != "JALR":
        (name, row), cycles, target = word, cycles + 1, None
        if name == "ADDI":
            held[row["rd"]] = held.get(row["rs1"], 0) + _signed12(row["immediate"])
        elif name == "BNE" and held[row["rs1"]] != held.get(row["rs2"], 0):
            target = pc + _distance(pair.words[pc])
        pc, later = (pc + 1, target) if later is None else (later, target)
    assert longest == 130 < cycles


def apart(design, words, steps, layout="row_major"):
    """The image of WORDS that loads the tiles in STEPS with their rows apart. Tiles 0 and 2 have one LUI for their address."""
    from atlas_mlir_native import launch_link
    from merlin.runtime.device_image import DeviceImage

    code = called(design, [NOP if word == addi(7, 7, 0) else word for word in words]).new
    abi = dict(ports(4, 4), geometry=dict(input_base=DRAM))
    abi["inputs"] = [dict(port, layout=layout) for port in abi["inputs"]]
    return launch_link.in_place(DeviceImage(code=code, abi=abi, record={}, compile_sha256=""), steps, design)


@pytest.mark.parametrize("layout", ("bf16_column_halves", "row_major"))
@pytest.mark.parametrize("steps", ({1: 64, 3: 64}, dict.fromkeys(range(4), 1536), {0: 64, 1: 4096, 2: 4096}), ids=str)
def test_a_tile_is_loaded_where_its_rows_stand(design, steps, layout):
    """The image then stores the same bytes and moves the same ones, and it stores others if the tiles lie a row lower."""
    from atlas_mlir.exactness.penguin_model import run_at
    from atlas_mlir_native import launch_link

    # A jump behind the LUI goes to the word that comes next anyway.
    image = apart(design, straight(before=(jump("BEQ", 2, rs1=0, rs2=0), NOP, delay(8))), steps, layout)
    assert {i: port["step"] for i, port in enumerate(image.abi["inputs"]) if "step" in port} == steps
    tiles = [bytes((7 * at + at // 256 + i) % 251 for at in range(SIZE)) for i in range(4)]
    # Tiles start at half a line, and those with a step stand side by side.
    where = [DRAM + (SIZE * i if i not in steps else 0xA020 + 64 * i if steps[i] > 64 else 0x9020 + 0x840 * i) for i in range(4)]
    places = [*where, *(port["address"] for port in image.abi["outputs"])]
    halves = [(row, half) for half in (0, 32) for row in range(32)] if layout == "bf16_column_halves" else [
        (row, half) for row in range(32) for half in (0, 32)]
    rows = [[at + row * steps[i] + half for row, half in halves] if i in steps else range(at, at + SIZE, 32)
            for i, at in enumerate(places)]
    code = launch_link.join_images([("image", image.code, image.abi)], [places], design)

    def outputs(lower):
        memory = bytearray(0x2A000)
        for number, tile in enumerate(tiles):
            for i, at in enumerate(rows[number]):
                at += lower * steps.get(number, 0) - DRAM
                memory[at:at + 32] = tile[32 * i:32 * i + 32]
        found, after = run_at(code, DRAM, bytes(memory), max_cycles=200_000)
        return found.dma, after[4 * SIZE:8 * SIZE]

    dma, stored = outputs(0)
    assert stored == b"".join(tiles) != outputs(1)[1]
    moved = [(row["op"], rows[(row["addr"] - DRAM) // SIZE][(row["addr"] - DRAM) % SIZE // 32], row["vmem"], row["bytes"])
             for row in run(called(design, straight()).new)[0].dma]
    assert sorted((row["op"], row["addr"], row["vmem"], row["bytes"]) for row in dma) == sorted(moved)


STEPPED = [addi(13, 0, 2), lui(4, 8), lui(7, DRAM >> 12), delay(8), move(LOAD, 0), wait(0), addi(7, 7, 1024), addi(13, 13, -1),
           jump("BNE", -4, rs1=13, rs2=0), NOP]


@pytest.mark.parametrize("more, completed, apart", [
    ({}, 4, SIZE), (dict(before=(delay(8), LW)), 0, 2 * SIZE), (dict(last=STEPPED), 4, 2 * SIZE),
    (dict(last=[*STEPPED[:-2], NOP]), 5, SIZE),
], ids=("four LUIs without an ADDI", "a scalar load before each call", "a LUI before a loop", "the same words without the loop"))
def test_the_slot_of_a_call_completes_an_address_that_a_lui_states(design, more, completed, apart):
    """The linker can then move the tile by half a slot. In a loop behind the LUI the ADDI would run again on
    the address of the last round."""
    from atlas_mlir_native import launch_link

    new = called(design, [word for word in straight(**more) if word != addi(7, 7, 0)])
    assert [new.words[at + 1] for at in new.calls].count(unpack(pack(design, [addi(7, 7, 0)]))[0]) == completed
    abi = dict(ports(4, 4), geometry=dict(input_base=DRAM))
    places = [port["address"] + apart for port in (*abi["inputs"], *abi["outputs"])]
    moved = launch_link.join_images([("image", new.new, abi)], [places], design)
    assert [row["addr"] - apart for row in run(moved)[0].dma] == [row["addr"] for row in run(new.new)[0].dma]


def test_a_tile_stays_in_its_port_if_no_words_can_load_its_rows(design):
    tile = DRAM + SIZE
    again = lui(7, tile + 0x800 >> 12), addi(7, 7, tile), move(LOAD, 0), wait(0)
    image = apart(design, straight(before=(delay(8), LW), last=again), dict.fromkeys(range(4), 1536))
    # The load before each call would write its register together with the ADDI in the slot of tiles 0 and 2. Tile 1 has two
    # calls.
    assert [i for i, port in enumerate(image.abi["inputs"]) if "step" in port] == [3]
    # Words outside of the routine load the last tile, and the call after them loads tile 0.
    tile = DRAM + 7 * SIZE
    words = [lui(7, tile + 0x800 >> 12), addi(7, 7, tile), addi(10, 0, 32), *[move(LOAD, 0, 10), wait(0), addi(7, 7, 32)] * 64]
    image = apart(design, straight(blocks=3, first=words), {7: 1536})
    assert not any("step" in port for port in image.abi["outputs"])
    # The longer words have to fit the instruction memory, and the reach of a branch over two calls.
    words = straight()
    over = [*words[:23], addi(20, 0, 1), jump("BEQ", 16, rs1=20, rs2=0), NOP, *words[23:]]
    for words, step, stays in (([NOP] * 32500 + words, 128, False), ([NOP] * 32600 + words, 128, True),
                               (over, 64, False), (over, 1 << 19, True)):
        assert ("step" not in apart(design, words, {0: step, 1: step}).abi["inputs"][0]) is stays


@pytest.mark.parametrize("slot, add", ((False, "ADDI"), (False, "ORI"), (True, "ADDI")),
                         ids=("one call for two tiles", "a place that is not known", "calls in the other order"))
def test_a_tile_stays_in_its_port_if_a_jump_brings_another_tile_to_the_call_behind_its_address(design, slot, add):
    """The rows are 64 bytes apart, so all addresses would be right, and only the halves would trade places. In the other order
    the halves are right too, but the ADDI in the slot would move another tile."""
    words = straight()
    head, (one, other, third), rest = words[:23], [words[at:at + 7] for at in (23, 30, 37)], words[37:]
    if slot:  # The slots of two jumps state the addresses of the first and the third tile, and the third call stands first.
        first, last = ([*tile[:2], *tile[4:]] for tile in (one, third))
        words = [*head, jump("JAL", 11, rd=0), one[2], *last, jump("JAL", 11, rd=0), NOP, jump("JAL", -7, rd=0), third[2],
                 *first, jump("JAL", -7, rd=0), NOP, *other, *rest[7:]]
    else:  # The call of the second tile runs again for the first one.
        one[1] = add, one[1][1]
        words = [*head, addi(20, 0, 0), *other, jump("BNE", 10, rs1=20, rs2=0), NOP, addi(20, 0, 1), *one[:5],
                 jump("JAL", -10, rd=0), NOP, *rest]
    image = apart(design, words, {0: 64} if slot else {1: 64}, "row_major" if slot else "bf16_column_halves")
    assert not any("step" in port for port in image.abi["inputs"])


@pytest.mark.parametrize("ahead, back, line", ((11, "BNE", False), (2, "BNE", False), (2, "BEQ", False), (11, "BNE", True)),
                         ids=("swapped", "doubled", "dropped", "swapped with a whole line"))
def test_a_tile_stays_in_its_port_if_the_new_address_changes_the_order_of_the_transfers(design, ahead, back, line):
    """The ADDI of the second tile runs once more on zero, and what it leaves decides on the loads of the other two, which
    have one place in VMEM."""
    words = straight()
    head, (one, other, third), rest = words[:23], [words[at:at + 7] for at in (23, 30, 37)], words[44:]
    first = [*one[:4], addi(10, 0, 64), move(LOAD, 0, 10), wait(0)] if line else one
    words = [*head, addi(20, 0, 0), *other[:4], jump("BNE", 9, rs1=20, rs2=0), NOP, *other[4:], addi(20, 0, 1), addi(7, 0, 0),
             jump("JAL", -8, rd=0), NOP, ("SLTIU", dict(rd=21, rs1=7, immediate=2047)), addi(22, 0, 0),
             jump("BNE", ahead, rs1=21, rs2=0), NOP, *first, jump("BNE", 12, rs1=22, rs2=0), NOP, *one[:2], *third[2:], addi(22, 0, 1),
             jump(back, -17, rs1=21, rs2=0), NOP, *rest]
    image = apart(design, words, {1: 64})
    assert not any("step" in port for port in image.abi["inputs"])


def test_a_tile_stands_only_where_a_routine_can_step_from_row_to_row():
    from atlas_mlir_native.authored_application import _standing
    from xdsl.dialects.builtin import BFloat16Type, TensorType
    from xdsl.ir import Block

    block, far = Block(arg_types=[TensorType(BFloat16Type(), [32, 32])]), 1 << 19
    tile, = block.args
    assert routine(0x7B, range(1, 10), far)
    for step, stands in ((32, True), (far, True), (far + 32, False), (0, False), (-32, False)):
        assert (tile in _standing(block, {}, {tile: [("x", 0, step, 32)]}, {})) is stands
