#!/usr/bin/env python3
"""Check that Atlas producers reach their issue floors before dependent instructions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys

if __package__:
    from .check_program_decode import _operands, redirect_slot, redirect_target
else:
    from check_program_decode import _operands, redirect_slot, redirect_target

# Vector result floors follow atlas-npu eee27e2 baremetal/agentic/resources/isa_docs.md:35.
# Row sums use kVpuRowSumTiming's whole-result latency and scalar reads use kScalarLsuTiming.
_VPU_OTHER = ("VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VMIN_BF16", "VMAX_BF16", "VMOV", "VRECIP_BF16", "VEXP",
              "VEXP2", "VSQUARE_BF16", "VCUBE_BF16", "VFP8PACK", "VRELU", "VSIN", "VCOS", "VTANH", "VLOG2", "VSQRT")
FLOORS = {
    **{name: 2 for name in ("LB", "LH", "LW", "LBU", "LHU", "SELD")},
    # A DMA of lines a VSTORE wrote waits 33 cycles; that is a conservative bound, not the RTL minimum.
    "VLOAD": 33, "VSTORE": 33,
    "VTRPOSE_XLU": 64,
    # Native timing lets a pop follow an MXU0 BF16 accumulator push at +2; this checker keeps 31.
    **{f"{name}_MXU{unit}": 31 for unit in (0, 1)
       for name in ("VMATPUSH_AFP8", "VMATPUSH_ABF16", "VMATPOP_FP8", "VMATPOP_BF16")},
    # Same-slot matmuls after a weight push: SA:393-398,435-459 and IPT:277-280,306-310,334-335,520-542.
    "VMATPUSH_W_MXU0": 1, "VMATPUSH_W_MXU1": 32,
    "VFP8UNPACK": 65,
    "VREDSUM_ROW_BF16": 39,
    # Row min and max results: 37, as native timing, over the table's 34. A conservative bound, not the RTL minimum.
    **{name: 37 for name in ("VREDMIN_ROW_BF16", "VREDMAX_ROW_BF16")},
    **{name: 128 for name in ("VREDSUM_BF16", "VREDMIN_BF16", "VREDMAX_BF16")},
    "VLI_ALL": 63, "VLI_ROW": 63, "VLI_COL": 31, "VLI_ONE": 31,
    **{name: 64 for name in _VPU_OTHER},
}
# MXU1 matmuls, per command that next uses the same accumulator (atlas-npu eee27e2 src/main/scala/atlas/mxu). A pop or
# accumulator push within 4 cycles is dropped (ipt/InnerProductTreesSequencer.scala:309-319). A matmul within 32 cycles
# is dropped because the compute port takes a command only at its row boundary (:198, :309, :330, :480-486, :491-497).
# A pop within 32 cycles of vmatmul.acc loses the accumulator read port (AccumulationBuffers.scala:96-98, :147-156).
_MATMULS = ("VMATMUL", "VMATMUL_ACC")
PAIR_FLOORS = {
    (f"{producer}_MXU1", f"{user}_MXU1"):
        32 if user in _MATMULS or (producer == "VMATMUL_ACC" and user.startswith("VMATPOP")) else 4
    for producer in _MATMULS
    for user in ("VMATPUSH_AFP8", "VMATPUSH_ABF16", "VMATPOP_FP8", "VMATPOP_BF16", *_MATMULS)
}
_PAIRED = {producer for producer, _ in PAIR_FLOORS}
_PAIR_DRAIN = {producer: max(floor for (mode, _), floor in PAIR_FLOORS.items() if mode == producer)
               for producer in _PAIRED}
_MXU0_MATMULS = {f"{name}_MXU0" for name in _MATMULS}
_MXU0_COMPLETION_FLOOR = 95
_MXU0_POPS = {"VMATPOP_FP8_MXU0", "VMATPOP_BF16_MXU0"}
_MXU0_BF16_PUSH = "VMATPUSH_ABF16_MXU0"
_MXU0_PUSHES = {_MXU0_BF16_PUSH, "VMATPUSH_AFP8_MXU0", "VMATPUSH_W_MXU0"}
_MXU1_BF16_PUSH = "VMATPUSH_ABF16_MXU1"
_MXU1_PUSHES = {_MXU1_BF16_PUSH, "VMATPUSH_AFP8_MXU1", "VMATPUSH_W_MXU1"}
_SINGLE_PORT_PUSHES = tuple(f"VMATPUSH_{kind}_MXU{unit}" for unit in (0, 1) for kind in ("AFP8", "W"))
# atlas-npu eee27e2 src/main/scala/atlas/mxu/sa/SystolicArraySequencer.scala (SA).
_MXU_PAIR_RULES = (
    # https://github.com/ucb-bar/atlas-mlir/pull/38 qualifies matmul to pop at 64 (63 asserts).
    # SA:250-256,289-301,454-459,536-552,616-626 and SystolicArray.scala:94-95.
    (_MXU0_MATMULS, _MXU0_MATMULS | _MXU0_POPS, "accumulator", 64),
    # SA:393-405,417-434,616-626 and AccumulationBuffers.scala:87-89,106-129. Write windows are +63..94 and +1..32.
    (_MXU0_MATMULS, {_MXU0_BF16_PUSH, "VMATPUSH_AFP8_MXU0"}, "accumulator", 94),
    # SA:119,291,295-298,646-651. The weight countdown reaches zero at issue +63.
    (_MXU0_MATMULS, {"VMATPUSH_W_MXU0"}, "weight_slot", 63),
    # SA:207,294,299,465-469,505-509. Both matmuls and a BF16 push occupy read port 0.
    (_MXU0_MATMULS | {_MXU0_BF16_PUSH}, _MXU0_MATMULS, None, 32),
    # SA:295-299. A BF16 push needs both read ports at their boundaries.
    (_MXU0_MATMULS | _MXU0_PUSHES, {_MXU0_BF16_PUSH}, None, 32),
    ({_MXU0_BF16_PUSH}, _MXU0_PUSHES - {_MXU0_BF16_PUSH}, None, 32),
    # SA:454-459,536-552 and AccumulationBuffers.scala:96-98,147-156. Shared accumulator read port.
    (_MXU0_POPS, {"VMATMUL_ACC_MXU0"}, "accumulator", 32),
    # SA:209-210,300-301. Both pop forms occupy write port 0.
    (_MXU0_POPS, _MXU0_POPS, None, 32),
    # SA:522-533,670-673 and scalar/ScalarCore.scala:126-146. Popped MREGs are busy through cycle +32.
    (_MXU0_POPS, None, "mreg", 33),
    # SA:393-405,418-420,480-482 and ipt/InnerProductTreesSequencer.scala:423-435,451,522.
    # Each push stream writes rows at +1..32 through one output per MXU, even across targets.
    *(({mode}, {mode}, None, 32) for mode in _SINGLE_PORT_PUSHES),
    # IPT:198-199,311-317. A BF16 push occupies both read ports through their boundary.
    (_MXU1_PUSHES, {_MXU1_BF16_PUSH}, None, 32),
    ({_MXU1_BF16_PUSH}, _MXU1_PUSHES - {_MXU1_BF16_PUSH}, None, 32),
    # IPT:203-210,281-284,305-316. An FP8 push or matmul sees either accumulator push active through row 31.
    ({"VMATPUSH_AFP8_MXU1", _MXU1_BF16_PUSH},
     {"VMATPUSH_AFP8_MXU1", "VMATMUL_MXU1", "VMATMUL_ACC_MXU1"}, "accumulator", 33),
    # The native scheduler holds MXU source MREGs through cycle +32 against overwrites.
    (_MXU0_PUSHES | _MXU1_PUSHES | _MXU0_MATMULS | {f"{name}_MXU1" for name in _MATMULS},
     None, "source_mreg", 33),
)
_MXU_RULES_BY_PRODUCER = {
    producer: [(users, resource, floor) for producers, users, resource, floor in _MXU_PAIR_RULES if producer in producers]
    for producer in set().union(*(producers for producers, _, _, _ in _MXU_PAIR_RULES))
}
_MXU_DRAIN = {producer: max(floor for _, _, floor in rules)
              for producer, rules in _MXU_RULES_BY_PRODUCER.items()}
_CONTROL = {"BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU", "JAL", "JALR"}
_HALTS = {"ECALL", "EBREAK"}
_SCALAR_STORES = {"SB": 1, "SH": 2, "SW": 4}
_SCALAR_LOADS = {"LB", "LH", "LW", "LBU", "LHU", "SELD"}
_SCALAR_ACCESSES = _SCALAR_LOADS | _SCALAR_STORES.keys()
# LSU.scala:238-329,332-350. Vector accesses end at issue +32 or +34.
# Scalar accesses and the first VLOAD row reach VMEM at issue +1.
_BANK_FLOORS = {"VLOAD": 32, "VSTORE": 34}
# LSU.scala:193-203,238-311. A vector path takes a command only when idle, and stays busy through issue +34.
# XLU.scala:137-188. The XLU takes a command only when idle, busy through issue +65.
# vector/VectorFSM.scala:200-235,319. A column reduction holds its slot through its last write at issue +129, and
# the FSM does not admit a two-port or same-box command before then; one issued anyway takes the free slot illegally.
# The VPU slot count (two column reductions, then another VPU op) is enforced by the native scheduler, not here.
_COL_REDUCTIONS = ("VREDSUM_BF16", "VREDMAX_BF16", "VREDMIN_BF16")
_VPU_TWO_PORT = {"VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VMAX_BF16", "VMIN_BF16", "VREDSUM_ROW_BF16",
                 "VREDMAX_ROW_BF16", "VREDMIN_ROW_BF16"}
_PATH_FLOORS = {"VLOAD": 35, "VSTORE": 35, "VTRPOSE_XLU": 66, **{name: 129 for name in _COL_REDUCTIONS}}
_PATH_USERS = {name: _VPU_TWO_PORT | {name} for name in _COL_REDUCTIONS}
# SA:199-208,294-298 and mreg/MregFile.scala:200-216. An MXU0 weight push falls back to port 0 while port 1 is busy,
# and reads its source MREG through +31; an earlier matmul needs port 1 free and another MREG bank.
_MXU0_WEIGHT_PORT_FLOOR = 32
_MREG_BANKS = 32
_SCALAR_STORE_DMA_FLOOR = 2


def _signed12(value):
    return value - 4096 if value & 2048 else value


def _decode(design, image):
    from merlin.contracts import isa

    if len(image) % 4:
        raise ValueError("image length is not a whole number of words")
    modes = design.isa["instructions"]
    return [isa.decode(modes, word) for (word,) in struct.iter_unpack("<I", image)]


def _blocks(words, image):
    """Split at block entries and mark edges that lead directly to completion."""
    entries, slots = {0, len(words)}, set()
    targets = {}
    for pc, (name, _) in enumerate(words):
        if name in _HALTS:
            entries.add(pc + 1)
        if name not in _CONTROL:
            continue
        if name == "JALR":
            raise ValueError(f"word {pc}: JALR target is unknown")
        word, = struct.unpack_from("<I", image, pc * 4)
        if name == "JAL":
            offset = _operands("atlas.jump", word, {"kind": "jal"})["offset"]
        else:
            offset = _operands("atlas.branch", word, {})["offset_bytes"]
        try:
            slot = redirect_slot(pc, len(words))
            if words[slot][0] in _CONTROL | _HALTS | {"DELAY"}:
                raise ValueError("illegal redirect delay slot")
            target = redirect_target(pc, len(words), offset)
        except ValueError as error:
            raise ValueError(f"word {pc}: {error}") from error
        slots.add(slot)
        targets[pc] = target
        entries.update((target, pc + 2))
    if entries & slots:
        raise ValueError(f"word {min(entries & slots)}: redirect targets a delay slot")
    starts = sorted(entries)
    for start, end in zip(starts, starts[1:]):
        redirect = end - 2
        target = targets.get(redirect) if redirect >= start else None
        successors = []
        if target is not None:
            successors.append(target)
        if words[end - 1][0] not in _HALTS and (target is None or words[redirect][0] != "JAL"):
            successors.append(end)
        completion_edge = any(at == len(words) or words[at][0] in _HALTS for at in successors)
        yield start, end, completion_edge


def _registers(row, operands, access):
    unit = row["id"].rpartition("_")[2] if row["id"].endswith(("_MXU0", "_MXU1")) else ""
    found = set()
    for spec in row.get("register_operands", ()):
        if spec["access"] not in (access, "read_write"):
            continue
        index = operands[spec["field"]]
        if spec["register_file"] == "scalar_register" and index == 0:
            continue
        name = spec["register_file"] + (f"@{unit}" if spec["register_file"].startswith("mxu_") else "")
        found.update((name, index + step) for step in range(spec["span"]))
    return found


def _vmem_ranges(design, words):
    """Return VMEM byte ranges, with None for ranges that may alias anywhere.

    Scalar addresses name bytes. Vector and DMA addresses name words, and
    vector transfers align the start to a line.
    """
    configuration = design.software["configuration"]
    line_bytes = configuration["vmem_line_bytes"]
    register_bytes = configuration["tile"] * line_bytes
    scalars, ranges = {0: 0}, []
    for name, operands in words:
        rd = operands.get("rd")
        value = None
        if name == "LUI":
            value = operands["upper_immediate"] << 12
        elif name == "ADDI" and operands["rs1"] in scalars:
            value = scalars[operands["rs1"]] + _signed12(operands["immediate"])
        elif name == "ADD" and operands["rs1"] in scalars and operands["rs2"] in scalars:
            value = scalars[operands["rs1"]] + scalars[operands["rs2"]]
        span = None
        if name in ("VLOAD", "VSTORE") and operands["rs1"] in scalars:
            address = scalars[operands["rs1"]] + _signed12(operands["immediate"]) * 32
            start = ((address >> 3) & 0xFFFF) * line_bytes
            span = (start, start + register_bytes)
        elif name == "DMA_STORE_ANY" and {operands["local_address_register"], operands["size_register"]} <= set(scalars):
            start = scalars[operands["local_address_register"]] * (line_bytes // 8)
            span = (start, start + (scalars[operands["size_register"]] & 0x1FFF))
        elif name in _SCALAR_ACCESSES and operands["rs1"] in scalars:
            if name in _SCALAR_STORES:
                immediate = (operands["immediate_high"] << 5) | operands["immediate_low"]
            else:
                immediate = operands["immediate"]
            width = _SCALAR_STORES.get(name, 4)
            address = scalars[operands["rs1"]] + _signed12(immediate)
            start = address & (0x1FFFFF & -width)
            span = (start, start + width)
        ranges.append(span)
        if rd is not None and rd != 0:
            if value is None:
                scalars.pop(rd, None)
            else:
                scalars[rd] = value & 0xFFFFFFFF
    return ranges


def _mxu_pair_floor(rules, rows, name, operands, reader, reader_operands):
    floor = 0
    for users, resource, minimum in rules:
        if users is not None and reader not in users:
            continue
        if resource == "mreg":
            overlap = _registers(rows[name], operands, "write") & _registers(rows[reader], reader_operands, "read")
            if not any(file == "mreg" for file, _ in overlap):
                continue
        elif resource == "source_mreg":
            if reader == "VLOAD":
                continue
            overlap = _registers(rows[name], operands, "read") & _registers(rows[reader], reader_operands, "write")
            if not any(file == "mreg" for file, _ in overlap):
                continue
        elif resource is not None and operands[resource] != reader_operands[resource]:
            continue
        floor = max(floor, minimum)
    return floor


def _mxu0_weight_floor(words, issues, start, reader_operands):
    port_busy = any(words[at][0] in _MXU0_PUSHES and issues[start] - issues[at] < _MXU0_WEIGHT_PORT_FLOOR
                    for at in range(start))
    same_bank = words[start][1]["source"] % _MREG_BANKS == reader_operands["activation"] % _MREG_BANKS
    return _MXU0_WEIGHT_PORT_FLOOR if port_busy or same_bank else FLOORS["VMATPUSH_W_MXU0"]


def _check_block(design, rows, words, offset, require_drain, completion_edge, halt_fallthrough=False):
    issues = [0]
    violations = []
    matmul = None
    for at, (name, operands) in enumerate(words):
        if name in _MXU0_MATMULS:
            matmul = at
        elif name in _HALTS and matmul is not None:
            distance = issues[at] - issues[matmul]
            record = dict(word=offset + matmul, producer=words[matmul][0], block_end=offset + at,
                          distance=distance, floor=_MXU0_COMPLETION_FLOOR)
            if words[at - 1][0] == "DELAY":
                # The native verifier requires a scalar guard after a DELAY before halt.
                record.update(distance=issues[at - 1] + 1 - issues[matmul],
                              reason="halt does not wait for a preceding DELAY")
                violations.append(record)
            elif distance < _MXU0_COMPLETION_FLOOR:
                violations.append(record)
            matmul = None
        # delay imm holds the next word for imm cycles after its own (atlas-npu ScalarCore.scala:320-329).
        issues.append(issues[-1] + (operands["cycles"] + 1 if name == "DELAY" else 1))
    end = len(words) - bool(words and words[-1][0] in _HALTS)
    ranges = _vmem_ranges(design, words)
    bank_bytes = design.software["configuration"]["vmem_bank_bytes"]
    for start, (name, operands) in enumerate(words):
        store = name in _SCALAR_STORES
        if name not in FLOORS and name not in _PAIRED and name not in _MXU_RULES_BY_PRODUCER and not store:
            continue
        if name in _MXU_RULES_BY_PRODUCER:
            rules = _MXU_RULES_BY_PRODUCER[name]
            for at in range(start + 1, end):
                distance = issues[at] - issues[start]
                if distance >= _MXU_DRAIN[name]:
                    break
                reader, reader_operands = words[at]
                floor = _mxu_pair_floor(rules, rows, name, operands, reader, reader_operands)
                if distance < floor:
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at, reader=reader,
                                           distance=distance, floor=floor))
        if name in _BANK_FLOORS:
            floor = _BANK_FLOORS[name]
            readers = _SCALAR_ACCESSES | {"VLOAD"} if name == "VSTORE" else _SCALAR_ACCESSES
            for at in range(start + 1, end):
                distance = issues[at] - issues[start]
                if distance >= floor:
                    break
                reader = words[at][0]
                if reader not in readers:
                    continue
                left, right = ranges[start], ranges[at]
                if (left is None or right is None or
                        (left[0] // bank_bytes <= (right[1] - 1) // bank_bytes and
                         right[0] // bank_bytes <= (left[1] - 1) // bank_bytes)):
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at, reader=reader,
                                           distance=distance, floor=floor))
                    break
        if name in _PATH_FLOORS:
            floor = _PATH_FLOORS[name]
            for at in range(start + 1, end):
                distance = issues[at] - issues[start]
                if distance >= floor:
                    break
                if words[at][0] in _PATH_USERS.get(name, {name}):
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at,
                                           reader=words[at][0], distance=distance, floor=floor))
                    break
        live = _registers(rows[name], operands, "write") if name in FLOORS or name in _PAIRED else set()
        for at in range(start + 1, len(words)):
            if name != "VSTORE" and not store and not live:
                break
            distance = issues[at] - issues[start]
            reader, reader_operands = words[at]
            if reader in _HALTS and require_drain:
                break
            if name == "VSTORE" or store:
                stored, read = ranges[start], ranges[at]
                if reader != "DMA_STORE_ANY":
                    continue
                hit = stored is None or read is None or (stored[0] < read[1] and read[0] < stored[1])
            else:
                reads = _registers(rows[reader], reader_operands, "read")
                writes = _registers(rows[reader], reader_operands, "write")
                hit = bool(live & (reads | writes)) if name in _PAIRED else bool(live & reads)
                if name not in _PAIRED:
                    live -= writes
            if hit:
                if store:
                    floor = _SCALAR_STORE_DMA_FLOOR
                else:
                    floor = PAIR_FLOORS.get((name, reader)) if name in _PAIRED else FLOORS[name]
                    if name == "VMATPUSH_W_MXU0" and reader in _MXU0_MATMULS:
                        floor = _mxu0_weight_floor(words, issues, start, reader_operands)
                if floor is None:
                    raise ValueError(f"word {offset + at}: no floor for {reader} after {name}")
                if distance < floor:
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at, reader=reader,
                                           distance=distance, floor=floor))
                break
        if name in _PATH_FLOORS:
            record = dict(word=offset + start, producer=name, block_end=offset + end,
                          distance=issues[end] - issues[start], floor=_PATH_FLOORS[name])
            if (end < len(words) or halt_fallthrough) and words[end - 1][0] == "DELAY":
                record.update(distance=issues[end - 1] + 1 - issues[start],
                              reason="halt does not wait for a preceding DELAY")
            if record["distance"] < record["floor"]:
                violations.append(record)
            continue
        if not require_drain or (end < len(words) and name in _MXU0_MATMULS):
            continue
        # A reader completing its check does not discharge an edge to another block.
        if store:
            floor = _SCALAR_STORE_DMA_FLOOR
        elif name == "VSTORE":
            floor = _BANK_FLOORS[name]
        elif name in _MXU0_MATMULS and completion_edge:
            floor = _MXU0_COMPLETION_FLOOR
        else:
            floor = max(_PAIR_DRAIN.get(name, FLOORS.get(name, 0)), _MXU_DRAIN.get(name, 0))
        distance = issues[end] - issues[start]
        if halt_fallthrough and name in _MXU0_MATMULS and words[end - 1][0] == "DELAY":
            violations.append(dict(word=offset + start, producer=name, block_end=offset + end,
                                   distance=issues[end - 1] + 1 - issues[start], floor=floor,
                                   reason="halt does not wait for a preceding DELAY"))
            continue
        if distance < floor:
            violations.append(dict(word=offset + start, producer=name, block_end=offset + end,
                                   distance=distance, floor=floor))
    return violations


def check_image(design, image):
    """Return reader and block-end floor violations."""
    words = _decode(design, image)
    rows = {row["id"]: row for row in design.isa["instructions"]}
    if not any(name in _CONTROL for name, _ in words):
        halt = next((at for at, (name, _) in enumerate(words) if name in _HALTS), len(words))
        falls_off_end = halt == len(words)
        return _check_block(design, rows, words[:halt + 1], 0, require_drain=falls_off_end,
                            completion_edge=falls_off_end)
    return [record for start, end, completion_edge in _blocks(words, image)
            for record in _check_block(
                design, rows, words[start:end], start, require_drain=True, completion_edge=completion_edge,
                halt_fallthrough=end < len(words) and words[end][0] in _HALTS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--design", type=Path, default=os.environ.get("MERLIN_OOT_DESIGN"))
    args = parser.parse_args()
    if args.design is None:
        parser.error("--design or MERLIN_OOT_DESIGN is required")
    from merlin.contracts import load_design

    design = load_design(args.design)
    failed = False
    for path in args.images:
        violations = check_image(design, path.read_bytes())
        failed |= bool(violations)
        print(json.dumps({"image": str(path), "status": "FAIL" if violations else "PASS", "violations": violations}))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
