#!/usr/bin/env python3
"""Check the issue floors of Atlas instructions, and that no two of them need one port of a register bank in one cycle.

A VPU instruction with two operands needs both slots of the unit. Whether two others find a free slot and lane box is not
checked here. The native timing check does that.
"""

from __future__ import annotations

import struct
from types import SimpleNamespace

if __package__:
    from .atlas_issue_rules_table import read_table
    from .check_program_decode import _operands, redirect_slot, redirect_target
    from .transfer_calls import _JAL, written_out
else:
    from atlas_issue_rules_table import read_table
    from check_program_decode import _operands, redirect_slot, redirect_target
    from transfer_calls import _JAL, written_out

_CONTROL = {"BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU", "JAL", "JALR"}
_HALTS = {"ECALL", "EBREAK"}
# Single-cycle scalar results and instructions with no producer issue floor.
_NO_FLOOR = _CONTROL | _HALTS | {
    "ADD", "SUB", "SLL", "SLT", "SLTU", "XOR", "SRL", "SRA", "OR", "AND",
    "ADDI", "SLTI", "SLTIU", "XORI", "ORI", "ANDI", "SLLI", "SRLI", "SRAI", "LUI", "AUIPC",
    "CSRRW", "CSRRS", "CSRRC", "CSRRWI", "CSRRSI", "CSRRCI", "SELI", "DELAY", "FENCE", "CALL",
    "DMA_LOAD_ANY", "DMA_STORE_ANY", "DMA_CONFIG_ANY", "DMA_WAIT_ANY",
}
_SCALAR_STORES = {"SB": 1, "SH": 2, "SW": 4}
_SCALAR_LOADS = {"LB", "LH", "LW", "LBU", "LHU", "SELD"}
_SCALAR_ACCESSES = _SCALAR_LOADS | _SCALAR_STORES.keys()
_MXU0_MATMULS = {"VMATMUL_MXU0", "VMATMUL_ACC_MXU0"}
_MXU0_PUSHES = {"VMATPUSH_AFP8_MXU0", "VMATPUSH_ABF16_MXU0", "VMATPUSH_W_MXU0"}
_COL_REDUCTIONS = ("VREDSUM_BF16", "VREDMAX_BF16", "VREDMIN_BF16")
_VPU_TWO_PORT = {"VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VMAX_BF16", "VMIN_BF16", "VREDSUM_ROW_BF16",
                 "VREDMAX_ROW_BF16", "VREDMIN_ROW_BF16"}


def floors(table, design):
    """Translate AtlasTiming.cpp issue windows into minimum issue distances."""
    cfg = design.software["configuration"]
    if table["geometry"] != {"line_bytes": cfg["vmem_line_bytes"], "bank_bytes": cfg["vmem_bank_bytes"]}:
        raise ValueError("Atlas issue table and design disagree on VMEM")
    _, load_write, load_latency, load_path, load_bank = table["kVloadTiming"]
    store_read, _, store_release, store_path, store_bank = table["kVstoreTiming"]
    transpose_read, transpose_write, transpose_release, transpose, xlu_path = table["kXluTiming"]
    _, scalar_access, _, scalar_load, _, (load_writeback, _) = table["kScalarLsuTiming"]
    rules = {}

    def pair(producers, users, resource, distance):
        for name in producers:
            rules.setdefault(name, []).append((users, resource, distance))

    uses = dict.fromkeys(_SCALAR_LOADS, scalar_load)
    # Each pass over an operand: the ages of row 0 of its first and second register, and the cycles from row to row.
    reads = {"VSTORE": [(store_read, 0, 1)], "VTRPOSE_XLU": [(transpose_read, 0, 1)]}
    vpu, writes = set(), {"VLOAD": [(load_write, 0, 1)], "VTRPOSE_XLU": [(transpose_write, 0, 1)]}
    uses.update(VLOAD=load_latency, VSTORE=store_bank[1] + 1, VTRPOSE_XLU=transpose)
    for family, names in {
        "Elementwise": ("VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VMIN_BF16", "VMAX_BF16", "VMOV",
                        "VRECIP_BF16", "VEXP", "VEXP2", "VSQUARE_BF16", "VCUBE_BF16", "VRELU", "VSIN",
                        "VCOS", "VTANH", "VLOG2", "VSQRT"),
        "Pack": ("VFP8PACK",), "Unpack": ("VFP8UNPACK",), "RowSum": ("VREDSUM_ROW_BF16",),
        "RowMinMax": ("VREDMIN_ROW_BF16", "VREDMAX_ROW_BF16"), "ColReduce": _COL_REDUCTIONS,
        "LoadImmPair": ("VLI_ALL", "VLI_ROW"), "LoadImmSingle": ("VLI_COL", "VLI_ONE"),
    }.items():
        sources, results, release, result = table[f"kVpu{family}Timing"]
        uses.update(dict.fromkeys(names, result))
        vpu.update(names)
        reads.update(dict.fromkeys(names, [sources]))
        writes.update(dict.fromkeys(names, [results]))
        pair(names, None, "source_mreg", release + 1)
        # A lane with two operands waits for both slots and holds them until its last write (VectorFSM.scala:223-237).
        for name in names:
            pair({name}, vpu if name in _VPU_TWO_PORT else _VPU_TWO_PORT, None, result - 1)
    first, second, step = table["kVpuColReduceTiming"][0]
    interval = table["kVpuColReducePassInterval"]
    reads.update(dict.fromkeys(_COL_REDUCTIONS, [(first, second, step), (first + interval, second + interval, step)]))
    banks = {"VLOAD": load_bank[1], "VSTORE": store_bank[1]}
    paths = {"VLOAD": load_path[1] + 1, "VSTORE": store_path[1] + 1, "VTRPOSE_XLU": xlu_path[1] + 1,
             **{name: uses[name] - 1 for name in _COL_REDUCTIONS}}
    pair({"VSTORE"}, None, "source_mreg", store_release + 1)
    pair({"VTRPOSE_XLU"}, None, "source_mreg", transpose_release + 1)
    push_age = table["kMxuPushResultAge"]
    for unit, ((row0, popped), weight_age, release, _, overwrite, windows) in enumerate(table["kMxuTiming"]):
        source, result, stream, read = windows
        mat, acc, pop, pop8, bf, fp, weight = (f"VMAT{name}_MXU{unit}" for name in
                                              ("MUL", "MUL_ACC", "POP_BF16", "POP_FP8", "PUSH_ABF16", "PUSH_AFP8", "PUSH_W"))
        products, pushes, pops = {mat, acc}, {bf, fp, weight}, {pop, pop8}
        uses.update(dict.fromkeys(pops, popped))
        reads.update(dict.fromkeys(products | pushes, [(table["kMxuSourceReadAge"], table["kMxuSourceReadAge"], 1)]))
        writes.update(dict.fromkeys(pops, [(table["kMxuPopResultAge"], table["kMxuPopResultAge"], 1)]))
        uses.update(dict.fromkeys({bf, fp}, push_age + 1))
        pair(products, products | pops, "accumulator", row0)
        # A product writes from row0 - 1 through row0 + tile - 2, inclusive.
        pair(products, {bf, fp}, "accumulator", row0 + cfg["tile"] - 1 - push_age)
        pair(products, {weight}, "weight_slot", overwrite)
        pair(products, products, None, source[1] + 1)
        pair(pushes, {bf}, None, source[1] + 1)
        pair({bf}, {fp, weight}, None, source[1] + 1)
        for mode in (fp, weight):
            pair({mode}, {mode}, None, stream[1] - stream[0] + 1)
        pair(pushes | products, None, "source_mreg", release + 1)
        if unit == 0:
            completion = row0 + cfg["tile"] - 1
            weight_port = source[1] + 1
            uses[weight] = max(1, push_age + 1 - weight_age)
            pair(products, {bf}, None, weight_port)
            pair({bf}, products, None, weight_port)
            pair(pops, {acc}, "accumulator", read[1] + 1)
            pair(pops, pops, None, result[1] - result[0] + 1)
        else:
            uses[weight] = table["kMxu1WeightUseAfterPush"]
            pair({acc}, pops, "accumulator", read[1] + 1)
            pair({fp, bf}, products | {fp}, "accumulator", table["kMxu1AccumulatorUseAfterPush"])
    drain = {name: max(rule[2] for rule in entries) for name, entries in rules.items()}
    return SimpleNamespace(uses=uses, ports={"read": reads, "write": writes}, vpu=vpu, tile=cfg["tile"], banks=banks,
                           paths=paths, pairs=rules, drain=drain, completion=completion, weight_port=weight_port,
                           mreg_banks=cfg["mreg_banks"], scalar_store=scalar_access + 1, load_writeback=load_writeback,
                           store_bank_age=store_bank[0] - 1)


def _signed12(value):
    return value - 4096 if value & 2048 else value


def decode_image(design, image):
    from merlin.contracts import isa

    if len(image) % 4:
        raise ValueError("image length is not a whole number of words")
    modes = design.isa["instructions"]
    return [isa.decode(modes, word) for (word,) in struct.iter_unpack("<I", image)]


def branch_targets(words, image):
    """Return {word: target word} for each branch and jump, and refuse one without a legal delay slot or target."""
    targets = {}
    for pc, (name, _) in enumerate(words):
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
            # A transfer call may have a DELAY there. Only `written_out` admits it, and `check_floors` calls that first.
            if words[redirect_slot(pc, len(words))][0] in _CONTROL | _HALTS | {"DELAY"}:
                raise ValueError("illegal redirect delay slot")
            targets[pc] = redirect_target(pc, len(words), offset)
        except ValueError as error:
            raise ValueError(f"word {pc}: {error}") from error
    return targets


def _blocks(words, image):
    """Split at block entries and mark edges that lead directly to completion."""
    targets = branch_targets(words, image)
    slots = {pc + 1 for pc in targets}
    entries = {0, len(words), *targets.values(), *(pc + 2 for pc in targets),
               *(pc + 1 for pc, (name, _) in enumerate(words) if name in _HALTS)}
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


def vmem_span(configuration, name, operands, value):
    """Return the VMEM bytes (start, end) that an instruction accesses, () if it accesses none, or None if VALUE, which
    returns what a scalar register holds, does not know them.

    Scalar addresses name bytes. Vector and DMA addresses name words, and vector transfers align the start to a line.
    """
    line_bytes = configuration["vmem_line_bytes"]
    if name in ("VLOAD", "VSTORE"):
        if (address := value(operands["rs1"])) is None:
            return None
        start = ((address + _signed12(operands["immediate"]) * configuration["tile"] >> 3) & 0xFFFF) * line_bytes
        return start, start + configuration["tile"] * line_bytes
    if name in ("DMA_STORE_ANY", "DMA_LOAD_ANY"):
        start, size = value(operands["local_address_register"]), value(operands["size_register"])
        return None if None in (start, size) else (start * 4, start * 4 + (size & 0x1FFF))
    if name in _SCALAR_ACCESSES:
        if (address := value(operands["rs1"])) is None:
            return None
        immediate = (operands["immediate_high"] << 5 | operands["immediate_low"] if name in _SCALAR_STORES
                     else operands["immediate"])
        width = _SCALAR_STORES.get(name, 4)
        start = address + _signed12(immediate) & 0x1FFFFF & -width
        return start, start + width
    return ()


def _vmem_ranges(design, words, block=None):
    """Return VMEM byte ranges, with None for ranges that may alias anywhere.

    If the words are the block that starts at word BLOCK, a DMA is refused where the registers that the block itself sets
    show that it leaves the VMEM.
    """
    configuration = design.software["configuration"]
    scalars, ranges = {0: 0}, []
    for at, (name, operands) in enumerate(words):
        rd = operands.get("rd")
        value = None
        if name == "LUI":
            value = operands["upper_immediate"] << 12
        elif name == "ADDI" and operands["rs1"] in scalars:
            value = scalars[operands["rs1"]] + _signed12(operands["immediate"])
        elif name == "ADD" and operands["rs1"] in scalars and operands["rs2"] in scalars:
            value = scalars[operands["rs1"]] + scalars[operands["rs2"]]
        span = vmem_span(configuration, name, operands, scalars.get) or None
        if block is not None and name in ("DMA_STORE_ANY", "DMA_LOAD_ANY") and operands["local_address_register"] in scalars:
            # AtlasCore.scala cuts the address to the bits of the VMEM, so a larger one would reach other lines. This sees
            # only the registers that the block itself sets. The native timing check follows them across blocks.
            end = span[1] if span else scalars[operands["local_address_register"]] * 4 + 1
            if end > configuration["vmem_banks"] * configuration["vmem_bank_bytes"]:
                raise ValueError(f"word {block + at}: {name} leaves the VMEM")
        ranges.append(span)
        if rd is not None and rd != 0:
            if value is None:
                scalars.pop(rd, None)
            else:
                scalars[rd] = value & 0xFFFFFFFF
    return ranges


def _mxu_pair_floor(timing, rows, name, operands, reader, reader_operands):
    floor = 0
    for users, resource, minimum in timing.pairs[name]:
        if users is not None and reader not in users:
            continue
        if resource == "source_mreg":
            if reader == "VLOAD":
                # A load may follow the reads row by row. ScalarCore.scala:160 looks only at writers, so nothing holds it back.
                (_, _, written, _), = _passes(timing, rows, reader, reader_operands)
                floor = max([floor] + [age - written + 1 for port, register, age, _ in _passes(timing, rows, name, operands)
                                       if port == "read" and register == reader_operands["destination"]])
                continue
            overlap = _registers(rows[name], operands, "read") & _registers(rows[reader], reader_operands, "write")
            if not any(file == "mreg" for file, _ in overlap):
                continue
        elif resource is not None and operands[resource] != reader_operands[resource]:
            continue
        floor = max(floor, minimum)
    return floor


def _mxu0_weight_floor(timing, words, issues, start, reader_operands):
    port_busy = any(words[at][0] in _MXU0_PUSHES and issues[start] - issues[at] < timing.weight_port
                    for at in range(start))
    same_bank = words[start][1]["source"] % timing.mreg_banks == reader_operands["activation"] % timing.mreg_banks
    return timing.weight_port if port_busy or same_bank else timing.uses["VMATPUSH_W_MXU0"]


def _passes(timing, rows, name, operands):
    """Yield (port, register, cycle after issue of row 0, cycles from row to row) for each pass over a tensor register."""
    for port, users in timing.ports.items():
        for *ages, step in users.get(name, ()):
            for spec in rows[name].get("register_operands", ()):
                if spec["register_file"] == "mreg" and spec["access"] in (port, "read_write"):
                    for register, age in zip(range(operands[spec["field"]], 64), ages[:spec["span"]]):
                        yield port, register, age, step


def _bank_slots(timing, rows, name, operands):
    """Return ((port, register bank), cycle after issue, row) for each row that an instruction reads or writes.

    The VPU reads one row for both of its slots (VectorEngineTop.scala:94-120), so its reads name their row. Every other
    access has the port alone. In the cycle in which the word of a scalar load arrives, the RTL takes no SELI and no other
    write of a scalar register (ScalarCore.scala:454-473). Both write in their issue cycle.
    """
    load = name in _SCALAR_LOADS
    scalar = load or name == "SELI" or any(file == "scalar_register" for file, _ in _registers(rows[name], operands, "write"))
    return [((port, register % timing.mreg_banks), age + step * row,
             (register, row) if port == "read" and name in timing.vpu else None)
            for port, register, age, step in _passes(timing, rows, name, operands) for row in range(timing.tile)] + [
        (("write", "scalar"), timing.load_writeback if load else 0, None)] * scalar


def _check_block(timing, design, rows, words, offset, require_drain, completion_edge, halt_fallthrough=False):
    issues = [0]
    violations = []
    matmul = None
    for at, (name, operands) in enumerate(words):
        if name in _MXU0_MATMULS:
            matmul = at
        elif name in _HALTS and matmul is not None:
            distance = issues[at] - issues[matmul]
            record = dict(word=offset + matmul, producer=words[matmul][0], block_end=offset + at,
                          distance=distance, floor=timing.completion)
            if words[at - 1][0] == "DELAY":
                # The native verifier requires a scalar guard after a DELAY before halt.
                record.update(distance=issues[at - 1] + 1 - issues[matmul],
                              reason="halt does not wait for a preceding DELAY")
                violations.append(record)
            elif distance < timing.completion:
                violations.append(record)
            matmul = None
        # delay imm holds the next word for imm cycles after its own (atlas-npu ScalarCore.scala:320-329).
        issues.append(issues[-1] + (operands["cycles"] + 1 if name == "DELAY" else 1))
    end = len(words) - bool(words and words[-1][0] in _HALTS)
    # A bank of registers reads one row and writes one row in a cycle. The RTL drops a second access, and only assertions of
    # the simulation see it (MregFile.scala:200-245). A DMA wait may end in any cycle, so what follows it can meet each
    # access that is still ahead. This also covers a call of a transfer routine, which waits before it returns.
    taken, last, held = {}, {}, {}
    for at, (name, operands) in enumerate(words[:end]):
        if name == "DMA_WAIT_ANY":
            held = dict(last)
        slots, blockers = _bank_slots(timing, rows, name, operands), {}
        for port, age, row in slots:
            cycle = issues[at] + age
            start, other = taken.setdefault((port, cycle), (at, row))
            if (start, other) != (at, row) and (row is None or row != other):
                blockers.setdefault(start, 0)
            until, start = held.get(port, (-1, 0))
            if cycle <= until:
                blockers[start] = max(blockers.get(start, 0), until - cycle + 1)
        for port, age, _ in slots:
            last[port] = max(last.get(port, (-1, 0)), (issues[at] + age, at))
        for start, wait in sorted(blockers.items()):
            record = dict(word=offset + start, producer=words[start][0], reader_word=offset + at, reader=name)
            if start == at:
                violations.append(record | dict(reason="one instruction needs a port of a register bank twice in one cycle"))
                continue
            distance = issues[at] - issues[start]
            if wait:
                record["reason"] = "a DMA wait may end in any cycle, and both need one port of the registers"
            busy = {(port, age): row for port, age, row in _bank_slots(timing, rows, *words[start])}
            floor = distance + wait
            while any((port, floor + age) in busy and (row is None or row != busy[port, floor + age])
                      for port, age, row in slots):
                floor += 1
            violations.append(record | dict(distance=distance, floor=floor))
    ranges = _vmem_ranges(design, words, offset)
    bank_bytes = design.software["configuration"]["vmem_bank_bytes"]
    for start, (name, operands) in enumerate(words):
        store = name in _SCALAR_STORES
        if name not in timing.uses and name not in timing.pairs and not store:
            if name not in _NO_FLOOR:
                raise ValueError(f"word {offset + start}: no issue floor for {name}")
            continue
        if name in timing.pairs:
            for at in range(start + 1, end):
                distance = issues[at] - issues[start]
                if distance >= timing.drain[name]:
                    break
                reader, reader_operands = words[at]
                floor = _mxu_pair_floor(timing, rows, name, operands, reader, reader_operands)
                if distance < floor:
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at, reader=reader,
                                           distance=distance, floor=floor))
        if name in timing.banks:
            floor = timing.banks[name]
            readers = _SCALAR_ACCESSES | {"DMA_LOAD_ANY", "DMA_STORE_ANY", "VLOAD" if name == "VSTORE" else "VSTORE"}
            for at in range(start + 1, end):
                distance = issues[at] - issues[start]
                if distance >= floor:
                    break
                reader = words[at][0]
                least = floor - timing.store_bank_age if reader == "VSTORE" else floor
                if reader not in readers or distance >= least:
                    continue
                left, right = ranges[start], ranges[at]
                # The DMA waits until a busy bank grants it a line (VMEM.scala, DMA.scala), so only shared bytes conflict.
                size = 1 if reader.startswith("DMA_") else bank_bytes
                if (left is None or right is None or
                        (left[0] // size <= (right[1] - 1) // size and right[0] // size <= (left[1] - 1) // size)):
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at, reader=reader,
                                           distance=distance, floor=least))
                    break
        if name in timing.paths:
            floor = timing.paths[name]
            for at in range(start + 1, end):
                distance = issues[at] - issues[start]
                if distance >= floor:
                    break
                if words[at][0] == name:
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at,
                                           reader=words[at][0], distance=distance, floor=floor))
                    break
        live = _registers(rows[name], operands, "write") if name in timing.uses else set()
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
                # The RTL also refuses a second write of a tensor register that is still being written.
                hit = bool(live & reads) or any(file == "mreg" for file, _ in live & writes)
                live -= writes
            if hit:
                if store:
                    floor = timing.scalar_store
                else:
                    floor = timing.uses[name]
                    if name == "VMATPUSH_W_MXU0" and reader in _MXU0_MATMULS:
                        floor = _mxu0_weight_floor(timing, words, issues, start, reader_operands)
                if distance < floor:
                    violations.append(dict(word=offset + start, producer=name, reader_word=offset + at, reader=reader,
                                           distance=distance, floor=floor))
                break
        if name in timing.paths:
            floor = timing.paths[name]
            if require_drain:
                floor = max(floor, timing.uses[name], timing.drain.get(name, 0))
            record = dict(word=offset + start, producer=name, block_end=offset + end,
                          distance=issues[end] - issues[start], floor=floor)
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
            floor = timing.scalar_store
        elif name in _MXU0_MATMULS and completion_edge:
            floor = timing.completion
        else:
            floor = max(timing.uses.get(name, 0), timing.drain.get(name, 0))
        distance = issues[end] - issues[start]
        if halt_fallthrough and name in _MXU0_MATMULS and words[end - 1][0] == "DELAY":
            violations.append(dict(word=offset + start, producer=name, block_end=offset + end,
                                   distance=issues[end - 1] + 1 - issues[start], floor=floor,
                                   reason="halt does not wait for a preceding DELAY"))
            continue
        if distance < floor:
            violations.append(dict(word=offset + start, producer=name, block_end=offset + end,
                                   distance=distance, floor=floor))
    # One pair can contend for both a bank and the stored bytes.
    strongest = {}
    for record in violations:
        key = record["word"], record.get("reader_word")
        if key not in strongest or record["floor"] > strongest[key]["floor"]:
            strongest[key] = record
    return list(strongest.values())


def _check_links(rows, words, origin, targets, runs):
    """RUNS has {call: return}. Refuse a run that uses the link of its call, and a later read before a write replaces it."""
    work, seen = [(at + 1, words[at][1]["rd"], end) for at, end in runs.items()], set()
    while work:
        at, link, end = state = work.pop()
        if state in seen or at == len(words):
            continue
        seen.add(state)
        name, row = words[at]
        reads, writes = (("scalar_register", link) in _registers(rows[name], row, access) for access in ("read", "write"))
        if at == end:
            work.append((at + 2, link, None))
        elif reads or writes and end:
            raise ValueError(f"word {origin[at]}: {name} uses its link register")
        elif not writes and name not in _HALTS:  # The delay slot precedes both successors.
            to = targets.get(at - 1)
            work += [(at, link, end) for at in ([] if to is None else [to]) + ([] if words[at - 1][0] == "JAL" else [at + 1])]


def check_floors(design, image, table=None):
    """Return reader and block-end floor violations. A call of a transfer routine takes at least one pass through it."""
    timing = floors(read_table() if table is None else read_table(table), design)
    if len(image) % 4:
        raise ValueError("image length is not a whole number of words")
    code = [word for word, in struct.iter_unpack("<I", image)]
    flat, origin = written_out(code, once=True)
    image = struct.pack(f"<{len(flat)}I", *flat)
    words = decode_image(design, image)
    rows = {row["id"]: row for row in design.isa["instructions"]}
    # A call became a NOP there, but its JAL writes the link register.
    rows["CALL"] = rows["JAL"]
    for at, pc in enumerate(origin):
        if code[pc] & 0x7F == _JAL and words[at][0] != "JAL":
            words[at] = "CALL", {"rd": code[pc] >> 7 & 31}
    # The two words of the return of a run come from the slot of its call, like the slot itself.
    slots = {pc: at for at, pc in reversed([*enumerate(origin)])}
    runs = {slots[pc] - 1: at for at, pc in enumerate(origin) if slots[pc] < at and origin[at - 1] != pc}
    if runs := {call: at for call, at in runs.items() if words[call][0] == "CALL"}:
        _check_links(rows, words, origin, branch_targets(words, image), runs)
    if not any(name in _CONTROL for name, _ in words):
        halt = next((at for at, (name, _) in enumerate(words) if name in _HALTS), len(words))
        falls_off_end = halt == len(words)
        found = _check_block(timing, design, rows, words[:halt + 1], 0, require_drain=falls_off_end,
                             completion_edge=falls_off_end)
    else:
        found = [record for start, end, completion_edge in _blocks(words, image)
                 for record in _check_block(
                     timing, design, rows, words[start:end], start, require_drain=True, completion_edge=completion_edge,
                     halt_fallthrough=end < len(words) and words[end][0] in _HALTS)]
    places = [*origin, len(origin) and origin[-1] + 1]
    return [{key: places[value] if key in ("word", "reader_word", "block_end") else "JAL" if value == "CALL" else value
             for key, value in record.items()} for record in found]


def require_floors(design, image, name="the image"):
    violations = check_floors(design, image)
    if violations:
        raise ValueError(f"Atlas issue floor violation in {name}: {violations[0]}")
