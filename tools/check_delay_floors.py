#!/usr/bin/env python3
"""Check that Atlas producers reach their issue floors before dependent instructions."""

from __future__ import annotations

import struct
from types import SimpleNamespace

if __package__:
    from .atlas_issue_rules_table import read_table
    from .check_program_decode import _operands, redirect_slot, redirect_target
else:
    from atlas_issue_rules_table import read_table
    from check_program_decode import _operands, redirect_slot, redirect_target

_CONTROL = {"BEQ", "BNE", "BLT", "BGE", "BLTU", "BGEU", "JAL", "JALR"}
_HALTS = {"ECALL", "EBREAK"}
# Single-cycle scalar results and instructions with no producer issue floor.
_NO_FLOOR = _CONTROL | _HALTS | {
    "ADD", "SUB", "SLL", "SLT", "SLTU", "XOR", "SRL", "SRA", "OR", "AND",
    "ADDI", "SLTI", "SLTIU", "XORI", "ORI", "ANDI", "SLLI", "SRLI", "SRAI", "LUI", "AUIPC",
    "CSRRW", "CSRRS", "CSRRC", "CSRRWI", "CSRRSI", "CSRRCI", "SELI", "DELAY", "FENCE",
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
_PATH_USERS = {name: _VPU_TWO_PORT | {name} for name in _COL_REDUCTIONS}


def floors(table, design):
    """Translate AtlasTiming.cpp issue windows into minimum issue distances."""
    cfg = design.software["configuration"]
    if table["geometry"] != {"line_bytes": cfg["vmem_line_bytes"], "bank_bytes": cfg["vmem_bank_bytes"]}:
        raise ValueError("Atlas issue table and design disagree on VMEM")
    _, _, load_latency, load_path, load_bank = table["kVloadTiming"]
    _, _, store_release, store_path, store_bank = table["kVstoreTiming"]
    _, _, transpose_release, transpose, xlu_path = table["kXluTiming"]
    _, scalar_access, _, scalar_load, _, _ = table["kScalarLsuTiming"]
    rules = {}

    def pair(producers, users, resource, distance):
        for name in producers:
            rules.setdefault(name, []).append((users, resource, distance))

    uses = dict.fromkeys(_SCALAR_LOADS, scalar_load)
    uses.update(VLOAD=load_latency, VSTORE=store_bank[1] + 1, VTRPOSE_XLU=transpose)
    for family, names in {
        "Elementwise": ("VADD_BF16", "VSUB_BF16", "VMUL_BF16", "VMIN_BF16", "VMAX_BF16", "VMOV",
                        "VRECIP_BF16", "VEXP", "VEXP2", "VSQUARE_BF16", "VCUBE_BF16", "VRELU", "VSIN",
                        "VCOS", "VTANH", "VLOG2", "VSQRT"),
        "Pack": ("VFP8PACK",), "Unpack": ("VFP8UNPACK",), "RowSum": ("VREDSUM_ROW_BF16",),
        "RowMinMax": ("VREDMIN_ROW_BF16", "VREDMAX_ROW_BF16"), "ColReduce": _COL_REDUCTIONS,
        "LoadImmPair": ("VLI_ALL", "VLI_ROW"), "LoadImmSingle": ("VLI_COL", "VLI_ONE"),
    }.items():
        _, _, release, result = table[f"kVpu{family}Timing"]
        uses.update(dict.fromkeys(names, result))
        pair(names, None, "source_mreg", release + 1)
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
    return SimpleNamespace(uses=uses, banks=banks, paths=paths, pairs=rules, drain=drain,
                           completion=completion, weight_port=weight_port, mreg_banks=cfg["mreg_banks"],
                           scalar_store=scalar_access + 1, store_bank_age=store_bank[0] - 1)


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


def _vmem_ranges(design, words, block=None):
    """Return VMEM byte ranges, with None for ranges that may alias anywhere.

    Scalar addresses name bytes. Vector and DMA addresses name words, and
    vector transfers align the start to a line. If the words are the block that starts at word BLOCK, a DMA is refused
    where the registers that the block itself sets show that it leaves the VMEM.
    """
    configuration = design.software["configuration"]
    line_bytes = configuration["vmem_line_bytes"]
    register_bytes = configuration["tile"] * line_bytes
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
        span = None
        if name in ("VLOAD", "VSTORE") and operands["rs1"] in scalars:
            address = scalars[operands["rs1"]] + _signed12(operands["immediate"]) * configuration["tile"]
            start = ((address >> 3) & 0xFFFF) * line_bytes
            span = (start, start + register_bytes)
        elif name in ("DMA_STORE_ANY", "DMA_LOAD_ANY") and operands["local_address_register"] in scalars:
            start, size = scalars[operands["local_address_register"]] * 4, scalars.get(operands["size_register"])
            span = None if size is None else (start, start + (size & 0x1FFF))
            # AtlasCore.scala cuts the address to the bits of the VMEM, so a larger one would reach other lines. This sees
            # only the registers that the block itself sets. The native timing check follows them across blocks.
            end = span[1] if span else start + 1
            if block is not None and end > configuration["vmem_banks"] * configuration["vmem_bank_bytes"]:
                raise ValueError(f"word {block + at}: {name} leaves the VMEM")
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
        if resource == "source_mreg":
            if reader == "VLOAD":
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
    ranges = _vmem_ranges(design, words, offset)
    bank_bytes = design.software["configuration"]["vmem_bank_bytes"]
    for start, (name, operands) in enumerate(words):
        store = name in _SCALAR_STORES
        if name not in timing.uses and name not in timing.pairs and not store:
            if name not in _NO_FLOOR:
                raise ValueError(f"word {offset + start}: no issue floor for {name}")
            continue
        if name in timing.pairs:
            rules = timing.pairs[name]
            for at in range(start + 1, end):
                distance = issues[at] - issues[start]
                if distance >= timing.drain[name]:
                    break
                reader, reader_operands = words[at]
                floor = _mxu_pair_floor(rules, rows, name, operands, reader, reader_operands)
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
                if words[at][0] in _PATH_USERS.get(name, {name}):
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


def check_floors(design, image, table=None):
    """Return reader and block-end floor violations."""
    timing = floors(read_table() if table is None else read_table(table), design)
    words = decode_image(design, image)
    rows = {row["id"]: row for row in design.isa["instructions"]}
    if not any(name in _CONTROL for name, _ in words):
        halt = next((at for at, (name, _) in enumerate(words) if name in _HALTS), len(words))
        falls_off_end = halt == len(words)
        return _check_block(timing, design, rows, words[:halt + 1], 0, require_drain=falls_off_end,
                            completion_edge=falls_off_end)
    return [record for start, end, completion_edge in _blocks(words, image)
            for record in _check_block(
                timing, design, rows, words[start:end], start, require_drain=True, completion_edge=completion_edge,
                halt_fallthrough=end < len(words) and words[end][0] in _HALTS)]


def require_floors(design, image, name="the image"):
    violations = check_floors(design, image)
    if violations:
        raise ValueError(f"Atlas issue floor violation in {name}: {violations[0]}")
