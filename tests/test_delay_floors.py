"""Issue floors for dependent instructions and control-flow block ends."""

import os
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_delay_floors  # noqa: E402

# Give the final instruction 95 cycles before stream end in reader-floor tests.
_STREAM_DRAIN = ("DELAY", dict(cycles=93))


@pytest.fixture(scope="module")
def design():
    from merlin.contracts import load_design

    path = os.environ.get("MERLIN_OOT_DESIGN")
    assert path, "set MERLIN_OOT_DESIGN to the Atlas design"
    return load_design(Path(path))


def image(design, program):
    from merlin.contracts import isa

    modes = design.isa["instructions"]
    return b"".join(struct.pack("<I", isa.encode(modes, name, operands)) for name, operands in program)


def check(design, program):
    return check_delay_floors.check_image(design, image(design, program))


def push_then_pop(load_delay, push_delay, matmul_delay):
    return [
        ("VLOAD", dict(destination=0, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=33)),
        ("VLOAD", dict(destination=1, rs1=0, immediate=8)),
        ("DELAY", dict(cycles=load_delay)),
        ("VMATPUSH_W_MXU1", dict(source=1, weight_slot=0)),
        ("DELAY", dict(cycles=push_delay)),
        ("VMATMUL_MXU1", dict(activation=0, accumulator=0, weight_slot=0)),
        ("DELAY", dict(cycles=matmul_delay)),
        ("VMATPOP_BF16_MXU1", dict(destination=32, accumulator=0)),
        ("ECALL", {}),
    ]


def test_floors_met_pass(design):
    # Each gap is the producer's word, the DELAY word, and the DELAY count: vload 33, push 32, matmul to pop 4.
    assert check(design, push_then_pop(31, 30, 2)) == []


@pytest.mark.parametrize("delays, producer, floor", [
    ((30, 30, 2), "VLOAD", 33),
    ((31, 29, 2), "VMATPUSH_W_MXU1", 32),
    ((31, 30, 1), "VMATMUL_MXU1", 4),
])
def test_one_short_delay_fails(design, delays, producer, floor):
    violations = check(design, push_then_pop(*delays))
    assert [(row["producer"], row["floor"], row["distance"]) for row in violations] == [(producer, floor, floor - 1)]


@pytest.mark.parametrize("delay, violations", [(30, []), (29, [("VMATMUL_ACC_MXU1", 31, 32)])])
def test_pop_after_accumulating_matmul_needs_32(design, delay, violations):
    program = push_then_pop(31, 30, delay)
    program[6] = ("VMATMUL_ACC_MXU1", dict(activation=0, accumulator=0, weight_slot=0))
    assert [(row["producer"], row["distance"], row["floor"]) for row in check(design, program)] == violations


@pytest.mark.parametrize("delay, violations", [(30, []), (29, [("VMATMUL_MXU1", "VMATMUL_ACC_MXU1", 31, 32)])])
def test_matmul_after_matmul_on_one_accumulator_needs_32(design, delay, violations):
    program = [
        ("VMATMUL_MXU1", dict(activation=0, accumulator=1, weight_slot=0)),
        ("DELAY", dict(cycles=delay)),
        ("VMATMUL_ACC_MXU1", dict(activation=2, accumulator=1, weight_slot=1)),
        ("ECALL", {}),
    ]
    found = [(row["producer"], row["reader"], row["distance"], row["floor"]) for row in check(design, program)]
    assert found == violations


@pytest.mark.parametrize("producer", ["VMATPUSH_AFP8_MXU1", "VMATPUSH_ABF16_MXU1"])
@pytest.mark.parametrize("reader", ["VMATMUL_MXU1", "VMATMUL_ACC_MXU1"])
@pytest.mark.parametrize("distance", [32, 33])
def test_matmul_waits_for_a_pushed_accumulator(design, producer, reader, distance):
    program = [
        (producer, dict(source=2, accumulator=1)),
        ("DELAY", dict(cycles=distance - 2)),
        (reader, dict(activation=0, accumulator=1, weight_slot=0)),
        ("ECALL", {}),
    ]
    violations = check(design, program)
    assert [(row["producer"], row["reader"], row["distance"], row["floor"]) for row in violations] == (
        [(producer, reader, 32, 33)] if distance == 32 else []
    )


_MXU0_OPERANDS = {
    "VMATMUL": dict(activation=0, accumulator=1, weight_slot=0),
    "VMATMUL_ACC": dict(activation=0, accumulator=1, weight_slot=0),
    "VMATPOP_BF16": dict(destination=32, accumulator=1),
    "VMATPOP_FP8": dict(destination=32, accumulator=1, scale_register=0),
    "VMATPUSH_ABF16": dict(source=2, accumulator=1),
    "VMATPUSH_AFP8": dict(source=2, accumulator=1),
    "VMATPUSH_W": dict(source=2, weight_slot=0),
    "VSTORE": dict(source=32, rs1=0, immediate=0),
    "VTRPOSE_XLU": dict(destination=2, source=32),
    "VMOV": dict(destination=2, source=32),
}


def mxu0_command(name, **overrides):
    return (f"{name}_MXU0" if name.startswith("VMAT") else name, _MXU0_OPERANDS[name] | overrides)


@pytest.mark.parametrize("producer, user, overrides, floor", [
    *[(producer, user, {}, floor) for producer in ("VMATMUL", "VMATMUL_ACC")
      for user, floor in (("VMATMUL", 64), ("VMATPUSH_ABF16", 94), ("VMATPUSH_AFP8", 94), ("VMATPUSH_W", 63),
                          ("VMATMUL_ACC", 64), ("VMATPOP_BF16", 64), ("VMATPOP_FP8", 64))],
    *[(producer, user, dict(accumulator=0), 32)
      for producer in ("VMATMUL", "VMATMUL_ACC", "VMATPUSH_ABF16") for user in ("VMATMUL", "VMATMUL_ACC")],
    ("VMATPUSH_ABF16", "VMATMUL_ACC", {}, 32),
    *[(producer, "VMATPUSH_ABF16", dict(accumulator=0), 32)
      for producer in ("VMATMUL", "VMATMUL_ACC", "VMATPUSH_W", "VMATPUSH_AFP8", "VMATPUSH_ABF16")],
    ("VMATPUSH_ABF16", "VMATPUSH_AFP8", dict(accumulator=0), 32),
    ("VMATPUSH_ABF16", "VMATPUSH_W", {}, 32),
    *[(producer, "VMATMUL_ACC", {}, 32) for producer in ("VMATPOP_BF16", "VMATPOP_FP8")],
    *[(producer, user, dict(destination=34, accumulator=0), 32)
      for producer in ("VMATPOP_BF16", "VMATPOP_FP8") for user in ("VMATPOP_BF16", "VMATPOP_FP8")],
    ("VMATPOP_BF16", "VSTORE", {}, 33),
    ("VMATPOP_BF16", "VSTORE", dict(source=33), 33),
    ("VMATPOP_FP8", "VSTORE", {}, 33),
    *[(producer, user, overrides, 33) for producer in ("VMATPOP_BF16", "VMATPOP_FP8")
      for user, overrides in (("VMATMUL", dict(activation=32, accumulator=0)),
                              ("VMATPUSH_W", dict(source=32)), ("VTRPOSE_XLU", {}), ("VMOV", {}))],
])
@pytest.mark.parametrize("short", [0, 1])
def test_mxu0_pair_floors(design, producer, user, overrides, floor, short):
    first, second = mxu0_command(producer), mxu0_command(user, **overrides)
    program = [first, ("DELAY", dict(cycles=floor - short - 2)), second, _STREAM_DRAIN]
    assert check(design, program) == ([dict(word=0, producer=first[0], reader_word=2, reader=second[0],
                                            distance=floor - 1, floor=floor)] if short else [])


@pytest.mark.parametrize("matmul", ["VMATMUL_MXU1", "VMATMUL_ACC_MXU1"])
@pytest.mark.parametrize("gap", [31, 32])
def test_mxu1_weight_use_waits_32(design, matmul, gap):
    program = [("VMATPUSH_W_MXU1", dict(source=1, weight_slot=0)), ("DELAY", dict(cycles=gap - 2)),
               (matmul, dict(activation=0, accumulator=0, weight_slot=0)), _STREAM_DRAIN]
    assert [(row["producer"], row["reader"], row["distance"], row["floor"]) for row in check(design, program)] == (
        [("VMATPUSH_W_MXU1", matmul, 31, 32)] if gap == 31 else [])


@pytest.mark.parametrize("matmul", ["VMATMUL", "VMATMUL_ACC"])
@pytest.mark.parametrize("before, source, gap, floor", [
    ([], 1, 1, None),
    ([], 32, 1, 32), ([], 32, 31, 32), ([], 32, 32, None),
    ([mxu0_command("VMATPUSH_AFP8", accumulator=0), ("DELAY", dict(cycles=29))], 1, 1, 32),
    ([mxu0_command("VMATPUSH_AFP8", accumulator=0), ("DELAY", dict(cycles=30))], 1, 1, None),
])
def test_mxu0_weight_use_at_1_needs_port_1_and_another_bank(design, matmul, before, source, gap, floor):
    weights = mxu0_command("VMATPUSH_W", source=source)
    wait = [("DELAY", dict(cycles=gap - 2))] if gap > 1 else []
    program = [*before, weights, *wait, mxu0_command(matmul, accumulator=1), _STREAM_DRAIN]
    found = [(row["producer"], row["distance"], row["floor"]) for row in check(design, program)]
    assert found == ([] if floor is None else [("VMATPUSH_W_MXU0", gap, floor)])


def push(unit, kind, source, target):
    field = "weight_slot" if kind == "W" else "accumulator"
    return f"VMATPUSH_{kind}_MXU{unit}", {"source": source, field: target}


@pytest.mark.parametrize("producer, writer", [
    (push(0, "W", 0, 0), ("VMOV", dict(source=2, destination=0))),
    (push(1, "W", 0, 0), ("VMATPOP_BF16_MXU0", dict(destination=0, accumulator=1))),
    (push(0, "AFP8", 1, 0), ("VMATPOP_BF16_MXU1", dict(destination=0, accumulator=1))),
    (push(1, "ABF16", 0, 0), ("VMATPOP_FP8_MXU0", dict(destination=1, accumulator=1, scale_register=0))),
    (mxu0_command("VMATMUL"), ("VTRPOSE_XLU", dict(source=2, destination=0))),
    (mxu0_command("VMATMUL_ACC"), ("VLI_ALL", dict(destination=0, immediate=0))),
    (("VMATMUL_MXU1", dict(activation=0, accumulator=0, weight_slot=0)),
     ("VMATPOP_FP8_MXU1", dict(destination=0, accumulator=1, scale_register=0))),
    (("VMATMUL_ACC_MXU1", dict(activation=0, accumulator=0, weight_slot=0)),
     ("VMOV", dict(source=2, destination=0))),
])
@pytest.mark.parametrize("gap", [32, 33])
def test_mxu_source_overwrite(design, producer, writer, gap):
    program = [producer, ("DELAY", dict(cycles=gap - 2)), writer, _STREAM_DRAIN]
    assert check(design, program) == ([dict(word=0, producer=producer[0], reader_word=2, reader=writer[0],
                                            distance=gap, floor=33)] if gap == 32 else [])


@pytest.mark.parametrize("writer", [
    ("VLOAD", dict(destination=0, rs1=0, immediate=0)),
    ("VMOV", dict(source=0, destination=2)),
])
def test_mxu_source_read_allows_vload_and_disjoint_destinations(design, writer):
    assert check(design, [push(0, "W", 0, 0), ("DELAY", dict(cycles=30)), writer, _STREAM_DRAIN]) == []


@pytest.mark.parametrize("gap", [32, 33])
def test_mxu_source_drains_before_successor_overwrite(design, gap):
    nop = ("ADDI", dict(rd=0, rs1=0, immediate=0))
    jump = ("JAL", dict(rd=0, immediate_20=0, immediate_10_1=2, immediate_11=0, immediate_19_12=0))
    pop = ("VMATPOP_BF16_MXU1", dict(destination=0, accumulator=1))
    program = [push(0, "W", 0, 0), ("DELAY", dict(cycles=gap - 4)), jump, nop, pop,
               ("DELAY", dict(cycles=31)), nop, ("ECALL", {})]
    assert check(design, program) == ([dict(word=0, producer="VMATPUSH_W_MXU0", block_end=4,
                                            distance=32, floor=33)] if gap == 32 else [])


@pytest.mark.parametrize("unit", [0, 1])
@pytest.mark.parametrize("first, second", [
    ("AFP8", "AFP8"), ("AFP8", "ABF16"), ("ABF16", "AFP8"), ("ABF16", "ABF16"),
    ("ABF16", "W"), ("W", "ABF16"), ("W", "W"),
])
@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize("short", [0, 1])
def test_push_pair_floor(design, unit, first, second, target, short):
    producer, reader = push(unit, first, 0, 0), push(unit, second, 2, target)
    floor = 33 if unit == 1 and second == "AFP8" and target == 0 else 32
    gap = floor - short
    program = [producer, ("DELAY", dict(cycles=gap - 2)), reader, ("ECALL", {})]
    assert check(design, program) == ([dict(word=0, producer=producer[0], reader_word=2, reader=reader[0],
                                            distance=gap, floor=floor)] if short else [])


@pytest.mark.parametrize("unit", [0, 1])
@pytest.mark.parametrize("first, second", [("AFP8", "W"), ("W", "AFP8")])
@pytest.mark.parametrize("target", [0, 1])
def test_push_streams_can_overlap(design, unit, first, second, target):
    program = [push(unit, first, 0, 0), push(unit, second, 2, target),
               push(1 - unit, first, 4, 0), ("ECALL", {})]
    assert check(design, program) == []


@pytest.mark.parametrize("producer, reader, field, floor", [
    ("VMATPUSH_AFP8_MXU0", "VMATPUSH_AFP8_MXU0", "accumulator", 33),
    ("VMATPUSH_AFP8_MXU1", "VMATPUSH_AFP8_MXU1", "accumulator", 33),
    ("VMATPUSH_ABF16_MXU1", "VMATPUSH_AFP8_MXU1", "accumulator", 33),
    *[(f"VMATPUSH_W_MXU{unit}", f"VMATPUSH_W_MXU{unit}", "weight_slot", 33) for unit in (0, 1)],
])
@pytest.mark.parametrize("short", [0, 1])
def test_push_stream_drains_before_branch_target(design, producer, reader, field, floor, short):
    jump = ("JAL", dict(rd=0, immediate_20=0, immediate_10_1=2, immediate_11=0, immediate_19_12=0))
    gap = floor - short
    program = [(producer, {"source": 0, field: 0}), ("DELAY", dict(cycles=gap - 4)), jump,
               ("ADDI", dict(rd=0, rs1=0, immediate=0)), (reader, {"source": 2, field: 0}),
               ("DELAY", dict(cycles=31)), ("ECALL", {})]
    assert check(design, program) == ([dict(word=0, producer=producer, block_end=4,
                                            distance=gap, floor=floor)] if short else [])


@pytest.mark.parametrize("producer, user, overrides, gap", [
    ("VMATMUL", "VMATPUSH_W", dict(weight_slot=1), 62),
    ("VMATMUL", "VMATPUSH_AFP8", dict(accumulator=0), 93),
    *[("VMATMUL", user, dict(accumulator=0), 63) for user in ("VMATMUL_ACC", "VMATPOP_BF16", "VMATPOP_FP8")],
    ("VMATPOP_BF16", "VMATMUL_ACC", dict(accumulator=0), 31),
    ("VMATPOP_BF16", "VSTORE", dict(source=34), 32),
])
def test_mxu0_resource_floors_allow_disjoint_operands(design, producer, user, overrides, gap):
    assert check(design, [mxu0_command(producer), ("DELAY", dict(cycles=gap - 2)),
                          mxu0_command(user, **overrides), _STREAM_DRAIN]) == []


@pytest.mark.parametrize("gap", [93, 94])
def test_mxu0_write_floor_survives_an_intervening_reader(design, gap):
    program = [mxu0_command("VMATMUL"), ("DELAY", dict(cycles=62)), mxu0_command("VMATPOP_BF16"),
               ("DELAY", dict(cycles=gap - 66)), mxu0_command("VMATPUSH_AFP8"), _STREAM_DRAIN]
    assert [(row["reader"], row["floor"]) for row in check(design, program)] == (
        [("VMATPUSH_AFP8_MXU0", 94)] if gap == 93 else [])


@pytest.mark.parametrize("producer, floor", [
    ("VMATMUL", 95), ("VMATMUL_ACC", 95), ("VMATPUSH_ABF16", 33), ("VMATPOP_BF16", 33),
])
@pytest.mark.parametrize("short", [0, 1])
def test_mxu0_floors_drain_before_branch_target(design, producer, floor, short):
    jump = ("JAL", dict(rd=0, immediate_20=0, immediate_10_1=2, immediate_11=0, immediate_19_12=0))
    program = [mxu0_command(producer), ("DELAY", dict(cycles=floor - short - 4)), jump,
               ("ADDI", dict(rd=0, rs1=0, immediate=0)), ("ECALL", {})]
    assert check(design, program) == ([dict(word=0, producer=f"{producer}_MXU0", block_end=4,
                                            distance=floor - 1, floor=floor)] if short else [])


@pytest.mark.parametrize("producer", ["VMATMUL", "VMATMUL_ACC"])
@pytest.mark.parametrize("halt", ["ECALL", "EBREAK"])
@pytest.mark.parametrize("edge", ["fallthrough", "redirect"])
@pytest.mark.parametrize("gap", [94, 95])
def test_mxu0_matmul_drains_before_halt_successor(design, producer, halt, edge, gap):
    nop = ("ADDI", dict(rd=0, rs1=0, immediate=0))
    if edge == "fallthrough":
        branch = ("BNE", dict(rs1=1, rs2=2, immediate_12=0, immediate_10_5=0,
                              immediate_4_1=5, immediate_11=0))
        program = [branch, nop, mxu0_command(producer), ("DELAY", dict(cycles=gap - 3)), nop, (halt, {})]
        start, end = 2, 5
    else:
        jump = ("JAL", dict(rd=0, immediate_20=0, immediate_10_1=3, immediate_11=0, immediate_19_12=0))
        program = [mxu0_command(producer), ("DELAY", dict(cycles=gap - 4)), jump, nop, nop, (halt, {})]
        start, end = 0, 4
    assert check(design, program) == ([dict(word=start, producer=f"{producer}_MXU0", block_end=end,
                                            distance=gap, floor=95)] if gap == 94 else [])


@pytest.mark.parametrize("producer", ["VMATMUL", "VMATMUL_ACC"])
@pytest.mark.parametrize("halt", ["ECALL", "EBREAK"])
@pytest.mark.parametrize("redirect", [False, True])
@pytest.mark.parametrize("gap", [94, 95])
@pytest.mark.parametrize("spacing", ["guarded_delay", "scalar_only", "unguarded_delay"])
def test_mxu0_matmul_halt(design, producer, halt, redirect, gap, spacing):
    nop = ("ADDI", dict(rd=0, rs1=0, immediate=0))
    jump = ("JAL", dict(rd=0, immediate_20=0, immediate_10_1=2, immediate_11=0, immediate_19_12=0))
    program = [jump, nop] if redirect else []
    start = len(program)
    program.append(mxu0_command(producer))
    if spacing == "scalar_only":
        program.extend([nop] * (gap - 1))
    elif spacing == "guarded_delay":
        program.extend([("DELAY", dict(cycles=gap - 3)), nop])
    else:
        program.append(("DELAY", dict(cycles=gap - 2)))
    end = len(program)
    program.append((halt, {}))
    expected = dict(word=start, producer=f"{producer}_MXU0", block_end=end, distance=gap, floor=95)
    if spacing == "unguarded_delay":
        expected.update(distance=2, reason="halt does not wait for a preceding DELAY")
    assert check(design, program) == ([expected] if gap == 94 or spacing == "unguarded_delay" else [])


def test_reviewed_mxu0_halt_witness(design):
    binary = bytes.fromhex("6f00400013000000770000146710b0051300000073000000")
    assert check_delay_floors.check_image(design, binary) == [
        dict(word=2, producer="VMATMUL_MXU0", block_end=5, distance=94, floor=95)
    ]


@pytest.mark.parametrize("producer, opcode", [("VMATMUL_MXU0", "77000014"), ("VMATMUL_ACC_MXU0", "77000018")])
@pytest.mark.parametrize("distance, delay", [(94, "6710b005"), (95, "6710c005")])
def test_mxu0_matmul_drains_at_straight_line_stream_end(design, producer, opcode, distance, delay):
    binary = bytes.fromhex(opcode + delay + "13000000")
    expected = [dict(word=0, producer=producer, block_end=3, distance=94, floor=95)] if distance == 94 else []
    assert check_delay_floors.check_image(design, binary) == expected


@pytest.mark.parametrize("gap", [94, 95])
@pytest.mark.parametrize("edge", ["fallthrough", "jump", "branch"])
def test_mxu0_matmul_drains_at_stream_end(design, gap, edge):
    nop = ("ADDI", dict(rd=0, rs1=0, immediate=0))
    jump = ("JAL", dict(rd=0, immediate_20=0, immediate_10_1=2, immediate_11=0, immediate_19_12=0))
    matmul = mxu0_command("VMATMUL")
    if edge == "fallthrough":
        program = [jump, nop, matmul, ("DELAY", dict(cycles=gap - 3)), nop]
        start = 2
    else:
        program = [matmul, ("DELAY", dict(cycles=gap - 4)), jump if edge == "jump" else branch(-2), nop]
        start = 0
    assert check(design, program) == ([dict(word=start, producer="VMATMUL_MXU0", block_end=len(program),
                                            distance=94, floor=95)] if gap == 94 else [])


def test_vpu_and_vstore_floors(design):
    program = [
        ("VLI_ALL", dict(destination=2, immediate=0x3F80)),
        ("DELAY", dict(cycles=61)),
        ("VEXP", dict(destination=4, source=2)),
        ("DELAY", dict(cycles=62)),
        ("VSTORE", dict(source=4, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=30)),
        ("DMA_STORE_ANY", dict(host_address_register=1, channel=1, local_address_register=0, size_register=2)),
        ("DELAY", dict(cycles=33)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert [(row["producer"], row["distance"], row["floor"]) for row in check(design, program)] == [("VSTORE", 32, 33)]


def test_overwritten_result_has_no_reader(design):
    program = [
        ("VLOAD", dict(destination=0, rs1=0, immediate=0)),
        ("VLI_COL", dict(destination=0, immediate=0)),
        ("DELAY", dict(cycles=40)),
        ("VMOV", dict(destination=2, source=0)),
        ("ECALL", {}),
    ]
    assert check(design, program) == []


def test_halt_in_redirect_slot_is_refused(design):
    program = [("BNE", dict(rs1=1, rs2=2, immediate_4_1=2, immediate_10_5=0, immediate_11=0, immediate_12=0)),
               ("ECALL", {})]
    with pytest.raises(ValueError, match="illegal redirect delay slot"):
        check(design, program)


@pytest.mark.parametrize("delay", [32, 33])
def test_row_result_must_drain_before_a_backedge(design, delay):
    program = [
        ("VREDMAX_ROW_BF16", dict(destination=2, source=0)),
        ("DELAY", dict(cycles=delay)),
        ("JAL", dict(rd=0, immediate_10_1=1022, immediate_11=1, immediate_19_12=255, immediate_20=1)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
    ]
    violations = check(design, program)
    assert violations == ([dict(word=0, producer="VREDMAX_ROW_BF16", block_end=4, distance=36, floor=37)]
                          if delay == 32 else [])


@pytest.mark.parametrize("delay", [34, 35])
def test_fallthrough_must_drain_at_a_branch_target(design, delay):
    program = [
        ("BNE", dict(rs1=1, rs2=2, immediate_4_1=4, immediate_10_5=0, immediate_11=0, immediate_12=0)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("VREDMIN_ROW_BF16", dict(destination=2, source=0)),
        ("DELAY", dict(cycles=delay)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    violations = check(design, program)
    assert violations == ([dict(word=2, producer="VREDMIN_ROW_BF16", block_end=4, distance=36, floor=37)]
                          if delay == 34 else [])


def branch(delta):
    delta &= 0xfff
    return ("BNE", dict(rs1=1, rs2=2, immediate_4_1=delta & 15, immediate_10_5=(delta >> 4) & 63,
                        immediate_11=(delta >> 10) & 1, immediate_12=delta >> 11))


@pytest.mark.parametrize("first, second, target, floor", [
    ("AFP8", "ABF16", 0, 33), ("ABF16", "ABF16", 0, 33), ("ABF16", "AFP8", 1, 33),
    ("ABF16", "W", 0, 33), ("W", "ABF16", 0, 33),
])
@pytest.mark.parametrize("edge", ["redirect", "fallthrough", "backedge"])
@pytest.mark.parametrize("short", [0, 1])
def test_mxu1_bf16_push_pair_across_edge(design, first, second, target, floor, edge, short):
    producer, reader = push(1, first, 0, 0), push(1, second, 2, target)
    nop = ("ADDI", dict(rd=0, rs1=0, immediate=0))
    drain = ("DELAY", dict(cycles=31))
    gap = floor - short
    if edge == "redirect":
        program = [producer, ("DELAY", dict(cycles=gap - 4)), branch(2), nop, reader, drain]
        word, block_end = 0, 4
    elif edge == "fallthrough":
        program = [branch(4), nop, producer, ("DELAY", dict(cycles=gap - 2)), reader, drain]
        word, block_end = 2, 4
    else:
        program = [reader, drain, producer, ("DELAY", dict(cycles=gap - 4)), branch(-4), nop]
        word, block_end = 2, 6
    assert check(design, program + [("ECALL", {})]) == (
        [dict(word=word, producer=producer[0], block_end=block_end, distance=gap, floor=floor)] if short else [])


@pytest.mark.parametrize("distance", [36, 37])
def test_taken_arm_can_skip_delay(design, distance):
    program = [
        ("VREDMIN_ROW_BF16", dict(destination=2, source=0)),
        ("DELAY", dict(cycles=distance - 4)),
        branch(3),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=37)),
        ("VMOV", dict(destination=4, source=2)),
        ("DELAY", dict(cycles=63)),
        ("ECALL", {}),
    ]
    assert check(design, program) == ([dict(word=0, producer="VREDMIN_ROW_BF16", block_end=4, distance=36, floor=37)]
                                      if distance == 36 else [])


@pytest.mark.parametrize("distance", [32, 34, 35])
def test_loop_exit_reads_a_drained_result(design, distance):
    program = [
        ("VSTORE", dict(source=4, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=distance - 4)),
        branch(-2),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("VLOAD", dict(destination=0, rs1=0, immediate=8)),
        ("DELAY", dict(cycles=32)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert check(design, program) == ([dict(word=0, producer="VSTORE", block_end=4, distance=distance, floor=35)]
                                      if distance < 35 else [])


@pytest.mark.parametrize("distance", [34, 35])
def test_vector_store_drains_before_a_reload_on_a_backedge(design, distance):
    program = [
        ("VLOAD", dict(destination=0, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=31)),
        ("VSTORE", dict(source=0, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=distance - 4)),
        branch(-4),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert check(design, program) == ([dict(word=2, producer="VSTORE", block_end=6, distance=34, floor=35)]
                                      if distance == 34 else [])


@pytest.mark.parametrize("producer, operands", [
    ("VLOAD", dict(destination=32, rs1=4, immediate=0)),
    ("VSTORE", dict(source=62, rs1=4, immediate=0)),
])
@pytest.mark.parametrize("distance", [32, 34, 35])
def test_vector_path_takes_one_command_at_a_time(design, producer, operands, distance):
    program = [
        (producer, operands),
        ("ADDI", dict(rd=4, rs1=4, immediate=256)),
        ("DELAY", dict(cycles=distance - 3)),
        (producer, operands),
        ("DELAY", dict(cycles=33)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert check(design, program) == ([dict(word=0, producer=producer, reader_word=3, reader=producer,
                                             distance=distance, floor=35)] if distance < 35 else [])


@pytest.mark.parametrize("producer, operands, floor", [
    ("VLOAD", dict(destination=32, rs1=4, immediate=0), 35),
    ("VSTORE", dict(source=62, rs1=4, immediate=0), 35),
    ("VTRPOSE_XLU", dict(destination=2, source=0), 66),
    *[(name, dict(destination=2, source=0), 129) for name in ("VREDSUM_BF16", "VREDMAX_BF16", "VREDMIN_BF16")],
])
@pytest.mark.parametrize("halt", ["ECALL", "EBREAK"])
@pytest.mark.parametrize("short", [0, 1])
@pytest.mark.parametrize("spacing", ["direct", "guarded_delay", "unguarded_delay"])
def test_busy_unit_drains_before_halt(design, producer, operands, floor, halt, short, spacing):
    gap = floor - short
    program = [(producer, operands)]
    if spacing == "guarded_delay":
        program.extend([("DELAY", dict(cycles=gap - 3)), ("ADDI", dict(rd=0, rs1=0, immediate=0))])
    elif spacing == "unguarded_delay":
        program.append(("DELAY", dict(cycles=gap - 2)))
    program.append((halt, {}))
    expected = dict(word=0, producer=producer, block_end=len(program) - 1, distance=gap, floor=floor)
    if spacing == "direct":
        expected.update(distance=1)
    if spacing == "unguarded_delay":
        expected.update(distance=2, reason="halt does not wait for a preceding DELAY")
    assert check(design, program) == ([expected] if short or spacing != "guarded_delay" else [])


@pytest.mark.parametrize("halt", ["ECALL", "EBREAK"])
def test_first_halt_ends_a_branch_free_image(design, halt):
    program = [("VLOAD", dict(destination=32, rs1=4, immediate=0)), (halt, {}), ("DELAY", dict(cycles=40)),
               ("ECALL", {})]
    assert check(design, program) == [dict(word=0, producer="VLOAD", block_end=1, distance=1, floor=35)]


@pytest.mark.parametrize("producer", ["VREDSUM_BF16", "VREDMAX_BF16", "VREDMIN_BF16"])
@pytest.mark.parametrize("user, operands", [
    ("VMIN_BF16", dict(destination=8, lhs=4, rhs=6)),
    ("VREDMAX_ROW_BF16", dict(destination=8, source=4)),
    (None, dict(destination=8, source=4)),
])
@pytest.mark.parametrize("distance", [128, 129])
def test_column_reduction_holds_its_vpu_slot(design, producer, user, operands, distance):
    user = user or producer
    program = [
        (producer, dict(destination=2, source=0)),
        ("DELAY", dict(cycles=distance - 2)),
        (user, operands),
        ("DELAY", dict(cycles=127)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert check(design, program) == ([dict(word=0, producer=producer, reader_word=2, reader=user,
                                             distance=distance, floor=129)] if distance < 129 else [])


def test_column_reduction_leaves_the_other_slot_free(design):
    program = [
        ("VREDMAX_BF16", dict(destination=2, source=0)),
        ("VEXP", dict(destination=8, source=4)),
        ("DELAY", dict(cycles=126)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert check(design, program) == []


@pytest.mark.parametrize("distance", [64, 65, 66])
def test_xlu_takes_one_command_at_a_time(design, distance):
    program = [
        ("VTRPOSE_XLU", dict(destination=2, source=0)),
        ("DELAY", dict(cycles=distance - 2)),
        ("VTRPOSE_XLU", dict(destination=4, source=1)),
        ("DELAY", dict(cycles=64)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert check(design, program) == ([dict(word=0, producer="VTRPOSE_XLU", reader_word=2, reader="VTRPOSE_XLU",
                                             distance=distance, floor=66)] if distance < 66 else [])


def test_cannot_enter_redirect_slot(design):
    program = [
        ("JAL", dict(rd=0, immediate_10_1=1, immediate_11=0, immediate_19_12=0, immediate_20=0)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    with pytest.raises(ValueError, match="targets a delay slot"):
        check(design, program)


@pytest.mark.parametrize("base, idle, hit", [(0, False, True), (0, True, False), (8, False, False), (None, False, True)])
def test_scalar_store_to_dma_store_byte_range(design, base, idle, hit):
    program = [
        ("ADDI", dict(rd=2, rs1=0, immediate=32)),
        *([("ADDI", dict(rd=9, rs1=0, immediate=base))] if base is not None else []),
        ("SW", dict(rs1=0, rs2=1, immediate_low=0, immediate_high=0)),
        *([("ADDI", dict(rd=0, rs1=0, immediate=0))] if idle else []),
        ("DMA_STORE_ANY", dict(host_address_register=1, channel=1, local_address_register=9, size_register=2)),
        ("ECALL", {}),
    ]
    assert [row["floor"] for row in check(design, program)] == ([2] if hit else [])


@pytest.mark.parametrize("producer, operands, floor", [
    ("VSTORE", {"source": 4}, 34),
    ("VLOAD", {"destination": 4}, 32),
])
@pytest.mark.parametrize("reader, operands_reader", [
    ("LB", {"rd": 1, "immediate": 1024}), ("LBU", {"rd": 1, "immediate": 1024}),
    ("LH", {"rd": 1, "immediate": 1024}), ("LHU", {"rd": 1, "immediate": 1024}),
    ("LW", {"rd": 1, "immediate": 1024}), ("SELD", {"scale_register": 1, "immediate": 1024}),
    ("SB", {"rs2": 1, "immediate_low": 0, "immediate_high": 32}),
    ("SH", {"rs2": 1, "immediate_low": 0, "immediate_high": 32}),
    ("SW", {"rs2": 1, "immediate_low": 0, "immediate_high": 32}),
])
@pytest.mark.parametrize("bank, short, fails", [
    (0, 1, True), (0, 0, False), (1, 1, False), (None, 1, True),
])
def test_scalar_access_after_vector_bank_hold(design, producer, operands, floor, reader, operands_reader,
                                              bank, short, fails):
    bank_bytes = design.software["configuration"]["vmem_bank_bytes"]
    distance = floor - short
    program = [
        *([("LUI", dict(rd=8, upper_immediate=(bank * bank_bytes) >> 12))] if bank is not None else []),
        (producer, dict(**operands, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=distance - 2)),
        (reader, dict(**operands_reader, rs1=8)),
        ("DELAY", dict(cycles=33)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert [(row["producer"], row["reader"], row["distance"], row["floor"]) for row in check(design, program)] == (
        [(producer, reader, distance, floor)] if fails else [])


@pytest.mark.parametrize("bank, distance, fails", [(0, 33, True), (0, 34, False), (1, 33, False), (None, 33, True)])
def test_vector_store_before_vector_load_in_same_bank(design, bank, distance, fails):
    bank_bytes = design.software["configuration"]["vmem_bank_bytes"]
    program = [
        *([("LUI", dict(rd=8, upper_immediate=(bank * bank_bytes // 4) >> 12))] if bank is not None else []),
        ("VSTORE", dict(source=4, rs1=0, immediate=0)),
        ("DELAY", dict(cycles=distance - 2)),
        ("VLOAD", dict(destination=0, rs1=8, immediate=8)),
        ("DELAY", dict(cycles=33)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert [(row["distance"], row["floor"]) for row in check(design, program)] == ([(33, 34)] if fails else [])


@pytest.mark.parametrize("distance", [38, 39])
def test_row_sum_whole_result_floor(design, distance):
    program = [
        ("VREDSUM_ROW_BF16", dict(destination=2, source=0)),
        ("DELAY", dict(cycles=distance - 2)),
        ("VREDMAX_BF16", dict(destination=4, source=2)),
        ("DELAY", dict(cycles=126)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert [(row["distance"], row["floor"]) for row in check(design, program)] == ([(38, 39)] if distance == 38 else [])


def test_vstore_address_uses_signed_immediates(design):
    # The decoder returns raw 12-bit fields. vstore at x8 + (-8 * 32) and the DMA at x8 + (-256)
    # name the same VMEM word only when both immediates are sign-extended.
    program = [
        ("LUI", dict(rd=8, upper_immediate=16)),
        ("ADDI", dict(rd=9, rs1=8, immediate=0xF00)),
        ("ADDI", dict(rd=2, rs1=0, immediate=1024)),
        ("VSTORE", dict(source=4, rs1=8, immediate=0xFF8)),
        ("DELAY", dict(cycles=20)),
        ("DMA_STORE_ANY", dict(host_address_register=1, channel=1, local_address_register=9, size_register=2)),
        ("DELAY", dict(cycles=33)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert [(row["word"], row["reader_word"], row["distance"]) for row in check(design, program)] == [(3, 5, 22)]


@pytest.mark.parametrize("dma_start, dma_bytes, hit", [
    (0, 4100, True),
    (0, 4096, False),
    (1280, 4, False),
    (1279, 8, True),
    (0, None, True),
])
def test_vstore_reader_is_any_overlapping_dma(design, dma_start, dma_bytes, hit):
    # vstore covers VMEM words [1024, 1280): one MREG of 32 lines of 8 words.
    program = [
        ("ADDI", dict(rd=8, rs1=0, immediate=1024)),
        ("ADDI", dict(rd=9, rs1=0, immediate=dma_start)),
        *([("LUI", dict(rd=2, upper_immediate=dma_bytes >> 12)),
           ("ADDI", dict(rd=2, rs1=2, immediate=dma_bytes & 0xFFF))] if dma_bytes is not None else []),
        ("VSTORE", dict(source=4, rs1=8, immediate=0)),
        ("DELAY", dict(cycles=0)),
        ("DMA_STORE_ANY", dict(host_address_register=1, channel=1, local_address_register=9, size_register=2)),
        ("DELAY", dict(cycles=33)),
        ("ADDI", dict(rd=0, rs1=0, immediate=0)),
        ("ECALL", {}),
    ]
    assert [row["producer"] for row in check(design, program)] == (["VSTORE"] if hit else [])


@pytest.mark.parametrize("matmul_delay, refused", [(2, False), (1, True)])
def test_virtual_to_image_refuses_a_late_reader(design, tmp_path, matmul_delay, refused):
    from types import SimpleNamespace

    from atlas_mlir_native.device_image import virtual_to_image

    words = image(design, push_then_pop(31, 30, matmul_delay))
    emit = tmp_path / "emit"
    emit.write_text("#!/bin/sh\nprintf '%s\\n' " + " ".join(f"{word:08x}" for (word,) in struct.iter_unpack("<I", words)))
    emit.chmod(0o755)
    policy = SimpleNamespace(passes=[], manifest=SimpleNamespace(
        conversions=[SimpleNamespace(source="tile", pass_name="atlas-compile-unscheduled")]))
    args = (tmp_path, lambda *_: None, emit, design, policy, {}, SimpleNamespace(imem_bytes=131072),
            lambda _: {"status": "PASS"}, check_delay_floors.check_image)
    if refused:
        with pytest.raises(ValueError, match="delay floor check failed"):
            virtual_to_image(*args)
        assert not (tmp_path / "program.bin").exists()
    else:
        assert bytes(virtual_to_image(*args)[0]) == words
