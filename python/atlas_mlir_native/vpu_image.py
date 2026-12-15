"""Standalone Atlas VPU images from family sequences.

Tile j of a launch reads input slots j * len(row.inputs) + i and writes output slot j, all in one BF16 tile layout.
"""
from __future__ import annotations

from functools import cache
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from .families import BINARY_KINDS, REDUCE_KINDS, UNARY_KINDS, reduction_params

STATE, BF16 = "!atlas.virtual_state", "!atlas.virtual_bf16"
SLOT = "!atlas.virtual_spill"
LANES, TILE, REG_WORDS = 32, 1024, 256
LOW, HIGH = 0xFFFF, 0x7FFF


def _constant(bits):
    return f"k{bits:04x}"


def reduce(kind, source):
    if kind not in REDUCE_KINDS:
        raise ValueError("invalid VPU reduction")
    return f'"atlas.virtual_vpu_reduce"({source}) {{kind = "{kind}"}} : ({BF16}) -> {BF16}'


def _pointwise(kind, args):
    if kind in BINARY_KINDS:
        return f'"atlas.virtual_vpu_binary"({args[0]}, {args[1]}) {{kind = "{kind}"}} : ({BF16}, {BF16}) -> {BF16}'
    if kind in UNARY_KINDS:
        return f'"atlas.virtual_vpu_unary"({args[0]}) {{kind = "{kind}"}} : ({BF16}) -> {BF16}'
    raise ValueError(f"unsupported pointwise VPU step {kind}")


def _module(lines, input_base, output_base):
    body = "\n".join("    " + line for line in lines)
    return (f"module {{\n  func.func @forward() -> {STATE} attributes {{atlas.input_dram_base = {input_base} : i64, "
            f"atlas.output_dram_base = {output_base} : i64}} {{\n{body}\n  }}\n}}\n")


def virtual_program(row, tiles, input_base, output_base):
    """Virtual Atlas MLIR for a pointwise row."""
    if tiles < 1:
        raise ValueError("a VPU launch processes at least one tile")
    if row.plan or not row.inputs:
        raise ValueError("pointwise launch requires a pointwise sequence")
    sequence = row.sequence
    count = len(row.inputs)
    lines = ['%s0 = "atlas.virtual_start"() : () -> ' + STATE]
    constants = sorted({operand for _, _, operands in sequence for operand in operands
                        if isinstance(operand, int)})
    for bits in constants:
        lines.append(f'%{_constant(bits)} = "atlas.virtual_vpu_splat"() {{bits = {bits} : i32}} : () -> {BF16}')
    state = "s0"
    for tile in range(tiles):
        env = {}
        for position, name in enumerate(row.inputs):
            value, nxt = f"t{tile}{name}", f"s{tile}i{position}"
            lines.append(f'%{nxt}, %{value} = "atlas.virtual_input_bf16"(%{state}) '
                         f'{{index = {tile * count + position} : i32}} : ({STATE}) -> ({STATE}, {BF16})')
            env[name], state = value, nxt
        for result, kind, operands in sequence:
            name = env[result] = f"t{tile}{result}"
            names = [f"%{_constant(op)}" if isinstance(op, int) else f"%{env[op]}"
                     for op in operands]
            operation = _pointwise(kind, names)
            lines.append(f"%{name} = {operation}")
        nxt = f"s{tile}o"
        lines.append(f'%{nxt} = "atlas.virtual_output_bf16"(%{state}, %{env[sequence[-1][0]]}) {{index = {tile} : i32}} '
                     f': ({STATE}, {BF16}) -> {STATE}')
        state = nxt
    lines.append(f"return %{state} : {STATE}")
    return _module(lines, input_base, output_base)


def merge_lane(binary, accumulated, value, mask):
    return binary("max", accumulated, binary("min", value, mask))


def handoff_masks():
    return tuple(tuple(HIGH if lane == index else LOW for lane in range(LANES)) for index in range(2))


class TileReduction:
    def __init__(self, builder, row):
        if row.plan != "tile":
            raise ValueError("tile extrema require a flat tile plan")
        self.steps = row.sequence[:4]
        self.operands = row.sequence[4][2]
        self.builder = builder

    def tile(self, tile):
        values = {"x": tile}
        for result, kind, (source, _) in self.steps:
            values[result] = self.builder.value(reduce(kind, values[source]), BF16)
        return tuple(values[name] for name in self.operands)

    def combine(self, accumulated, tile):
        return tuple(self.builder.combine(kind, old, new)
                     for kind, old, new in zip(("min", "max"), accumulated, self.tile(tile), strict=True))

    def handoff(self, state, scratch, extrema, masks):
        (minimum, maximum), (min_mask, max_mask) = extrema, masks
        kept = self.builder.combine("min", minimum, min_mask)
        packed = merge_lane(self.builder.combine, kept, maximum, max_mask)
        state = self.builder.save(state, scratch, packed, BF16)
        b = self.builder
        state, pair = b.op("virtual_slot_load", [state, scratch], [STATE, SLOT], [STATE, "i32"],
                           'kind = "lw", byte_offset = 0 : i32')
        minimum = b.binary("and", pair, b.constant(0x7fff))
        maximum = b.binary("and", b.binary("shr", pair, b.constant(16)), b.constant(0x7fff))
        return state, b.select(minimum, maximum, b.compare("ult", maximum, minimum))


class _StagedProgram:
    def __init__(self, row, tiles, width):
        self.lines = []
        self.serial = 0
        if type(width) is not int or width < 1:
            raise ValueError("staged_row requires a positive logical group width")
        self.width = width
        self.parts = (width + TILE - 1) // TILE
        if tiles < 1 or tiles % self.parts:
            raise ValueError("staged_row launch needs whole logical groups")
        self.inputs = row.inputs
        self.masks = {}
        self.constants = {}
        self.tensor_ports = len(self.inputs) * tiles
        self.state = self.value(f'"atlas.virtual_start"() : () -> {STATE}')
        if self.width > LANES:
            self.slot = self.value(f'"atlas.virtual_slot"() {{kind = "raw", words = {REG_WORDS} : i32, '
                                   f'slot_word = -1 : i32, purpose = "scratch"}} : () -> {SLOT}')
        params = reduction_params(row, width)
        for start in range(0, tiles, self.parts):
            self.group(row, start, params)
        self.lines.append(f"return {self.state} : {STATE}")

    def value(self, expression):
        name = f"%v{self.serial}"
        self.serial += 1
        self.lines.append(f"{name} = {expression}")
        return name

    def read(self, index):
        state, value = f"%s{self.serial}", f"%v{self.serial}"
        self.serial += 1
        self.lines.append(f'{state}, {value} = "atlas.virtual_input_bf16"({self.state}) '
                          f'{{index = {index} : i32}} : ({STATE}) -> ({STATE}, {BF16})')
        self.state = state
        return value

    def constant(self, bits):
        if bits not in self.constants:
            self.constants[bits] = self.value(f'"atlas.virtual_vpu_splat"() {{bits = {bits} : i32}} : () -> {BF16}')
        return self.constants[bits]

    def mask(self, predicate, kept, dropped):
        bits = struct.pack("<1024H", *(kept if predicate(r, c) else dropped for r in range(LANES) for c in range(LANES)))
        if bits not in self.masks:
            self.masks[bits] = self.read(self.tensor_ports + len(self.masks))
        return self.masks[bits]

    def binary(self, kind, left, right):
        return self.value(_pointwise(kind, (left, right)))

    def pad(self, source, live, pad_word, *, rows):
        if live == (LANES if rows else TILE):
            return source
        predicate = (lambda r, c: c < live) if rows else (lambda r, c: r * LANES + c < live)
        kept = self.binary("min", source, self.mask(predicate, HIGH, LOW))
        return self.binary("max", kept, self.mask(predicate, LOW, pad_word))

    def splice(self, left, right):
        state, value = f"%s{self.serial}", f"%v{self.serial}"
        self.serial += 1
        self.lines.append(f'{state}, {value} = "atlas.virtual_bf16_splice"({self.state}, {self.slot}, {left}, {right}) '
                          f': ({STATE}, {SLOT}, {BF16}, {BF16}) -> ({STATE}, {BF16})')
        self.state = state
        return value

    def staged(self, kind, tiles, pad_word):
        if self.width == 1:
            return tiles[0]
        partials = []
        for index, tile in enumerate(tiles):
            live = min(TILE, self.width - index * TILE)
            # Pointwise steps can change the tail, including LayerNorm's squared centered values.
            padded = self.pad(tile, live, pad_word, rows=self.width <= LANES)
            partial = self.value(reduce(kind, padded))
            if self.width <= LANES:
                return partial
            halves = []
            for half in range(2):
                diag = self.mask(lambda r, c: r == c and c // (LANES // 2) == half, HIGH, LOW)
                kept = self.binary("min", partial, diag)
                halves.append(self.value(reduce("col_max", kept)))
            gathered = self.splice(*halves)
            chunks = (live + LANES - 1) // LANES
            padded = self.pad(gathered, chunks, pad_word, rows=True)
            partials.append(self.value(reduce(kind, padded)))
        while len(partials) > 1:
            next_stage = []
            for start in range(0, len(partials), LANES):
                group = partials[start:start + LANES]
                lanes = self.constant(LOW)
                for column, part in enumerate(group):
                    keep = self.mask(lambda r, c: c == column, HIGH, LOW)
                    lanes = merge_lane(self.binary, lanes, part, keep)
                lanes = self.pad(lanes, len(group), pad_word, rows=True)
                next_stage.append(self.value(reduce(kind, lanes)))
            partials = next_stage
        return partials[0]

    def group(self, row, base, params):
        values = {name: [self.read(index * len(self.inputs) + operand) for index in range(base, base + self.parts)]
                  for operand, name in enumerate(self.inputs)}
        full_width = set(values)
        values.update({name: [self.constant(bits)] for name, bits in params.items()})
        for result, kind, operands in row.sequence:
            if kind in REDUCE_KINDS:
                source, pad = operands
                tiles = [self.constant(source)] if isinstance(source, int) else values[source]
                values[result] = [self.staged(kind, tiles, pad)] if source in full_width else tiles
                continue
            args = [[self.constant(value)] if isinstance(value, int) else values[value] for value in operands]
            if any(source in full_width for source in operands):
                full_width.add(result)
            size = max(map(len, args))
            values[result] = [self.value(_pointwise(kind, arguments))
                              for arguments in zip(*(arg * size if len(arg) == 1 else arg for arg in args), strict=True)]
        result = values[row.sequence[-1][0]]
        if len(result) == 1:
            result = result * self.parts
        for index, value in enumerate(result, base):
            nxt = f"%sout{index}"
            self.lines.append(f'{nxt} = "atlas.virtual_output_bf16"({self.state}, {value}) '
                              f'{{index = {index} : i32}} : ({STATE}, {BF16}) -> {STATE}')
            self.state = nxt


def ports(row, tiles, geometry):
    """(inputs, outputs) as DRAM slot rows, input slots first, outputs after them."""
    count = len(row.inputs)
    port = dict(dtype="bf16", layout="bf16_column_halves", bytes=geometry.result_bytes)
    base = geometry.input_base
    inputs = [dict(index=i, address=base + i * geometry.result_bytes, **port) for i in range(count * tiles)]
    output_base = base + count * tiles * geometry.result_bytes
    outputs = [dict(index=j, address=output_base + j * geometry.result_bytes, **port) for j in range(tiles)]
    return inputs, outputs


def max_tiles(row, geometry):
    """The most pointwise tiles one launch holds in the TileABI windows."""
    if row.plan or not row.inputs:
        raise ValueError("pointwise launch requires a pointwise sequence")
    return max(0, min(geometry.input_slots // len(row.inputs), geometry.output_slots))


@cache
def _tool_module(name):
    """A checker script in the toolchain's tools/, loaded once per process with tools/ importable for its siblings."""
    from atlas_mlir.toolchain import tool

    path = tool(f"{name}.py")
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(f"atlas_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def _check_arithmetic(image, inputs, outputs, expected, scratch):
    from .reference_eval.device import penguin

    model, _ = penguin()
    binary = Path(model.penguin_identity()["binary"])
    words = np.arange(65536, dtype="<u2").tobytes()
    width = sum(port["bytes"] for port in inputs)
    input_kind, input_at = model.bus_target(inputs[0]["address"], width)
    output_kind, output_at = model.bus_target(outputs[0]["address"], width)

    def sweep(start, **initial_state):
        block = words[start:start + width]
        memory = {input_kind: [(input_at, block.ljust(width, b"\0"))],
                  f"dump_{output_kind}": [(output_at, width)]}
        run = model.run_program(
            image, scratch=scratch, binary=binary, interlocked=True, timeout=60, **memory, **initial_state,
        )
        result, = getattr(run, output_kind)
        if not run.halted or run.halt not in ("ebreak", "ecall") or len(result) != width:
            raise ValueError(f"VPU arithmetic sweep failed at word {start // 2:#06x}: {run.stop}, {run.error}")
        return result

    alternate_start = (0x3f80 * 2 // width) * width
    digest = sha256()
    for start in range(0, len(words), width):
        result = sweep(start)
        digest.update(result[:len(words) - start])
        if start == alternate_start:
            baseline = result
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"VPU arithmetic digest mismatch: expected {expected}, got {actual}")
    if sweep(alternate_start, register_seed=model.REGISTER_SEED ^ 0xff, vmem_fill=model.VMEM_FILL ^ 0xff) != baseline:
        raise ValueError(f"VPU arithmetic depends on the initial model state at word {alternate_start // 2:#06x}")
    return actual



def compile_image(row, tiles, design, geometry, binaries, out):
    """Compile a standalone pointwise program."""
    if not 1 <= tiles <= geometry.output_slots:
        raise ValueError(f"{tiles} tiles do not fit one VPU launch's TileABI windows")
    inputs, outputs = ports(row, tiles, geometry)
    source = virtual_program(row, tiles, geometry.input_base, outputs[0]["address"])
    return _compile_image(row, tiles, source, inputs, outputs, design, geometry, binaries, out)


def staged_tile_limit(row, width, geometry):
    parts = (width + TILE - 1) // TILE
    masks = len(_StagedProgram(row, parts, width).masks)
    slots = min((geometry.input_slots - masks) // len(row.inputs), geometry.output_slots)
    return slots // parts * parts


def compile_staged_image(row, tiles, design, geometry, binaries, out, *, group_width):
    """Compile a staged reduction of pre-grouped BF16 inputs."""
    if row.plan != "staged_row":
        raise ValueError("staged compilation requires a staged_row sequence")
    if not 1 <= tiles <= geometry.output_slots:
        raise ValueError(f"{tiles} tiles do not fit one VPU launch's TileABI windows")
    staged = _StagedProgram(row, tiles, group_width)
    port = dict(dtype="bf16", layout="bf16_column_halves", bytes=geometry.result_bytes)
    names = staged.inputs * tiles
    inputs = [dict(index=i, address=geometry.input_base + i * geometry.result_bytes, operand=name, **port)
              for i, name in enumerate(names)]
    for mask in staged.masks:
        index = len(inputs)
        inputs.append(dict(index=index, address=geometry.input_base + index * geometry.result_bytes,
                           bf16_row_major=mask.hex(), **port))
    base = geometry.input_base + len(inputs) * geometry.result_bytes
    outputs = [dict(index=i, address=base + i * geometry.result_bytes, **port) for i in range(tiles)]
    source = _module(staged.lines, inputs[0]["address"], base)
    return _compile_image(row, tiles, source, inputs, outputs, design, geometry, binaries, out)


def _compile_image(row, tiles, source, inputs, outputs, design, geometry, binaries, out):
    if len(inputs) > geometry.input_slots:
        raise ValueError(f"{len(inputs)} input tiles do not fit one VPU launch's TileABI windows")
    out = Path(out)
    image, words, counts = compile_virtual(source, design, geometry, binaries, out)
    from .device_image import image_passes

    passes = [name.partition("=")[0] for name in sum(image_passes(_policy()), [])] + ["convert-atlas-to-llvm"]
    record = dict(schema="atlas.vpu.compile.v1", sequence=[list(step) for step in row.sequence], tiles=tiles,
                  inputs=inputs, outputs=outputs, passes=passes, word_count=len(words),
                  sha256=sha256(image).hexdigest(), instruction_counts=counts)
    if row.arithmetic_sha256:
        record["arithmetic_sha256"] = _check_arithmetic(image, inputs, outputs, row.arithmetic_sha256, out)
    (out / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    return bytes(image), (inputs, outputs)


def _policy():
    from atlas_mlir.toolchain import data_root
    from .device_image import load_policy

    return load_policy(data_root())


def compile_virtual(source, design, geometry, binaries, out, *, mapping=None, products=None):
    out = Path(out)
    out.mkdir(parents=True)
    (out / "virtual.mlir").write_text(source)
    from .device_image import virtual_to_image

    opt, emit = (Path(binaries).resolve() / name for name in ("atlas-opt", "atlas-emit"))

    def lower(src, dest, names):
        subprocess.run([opt, *(f"--{name}" for name in names), src, "-o", dest], cwd=out, check=True)

    image, words, counts, _ = virtual_to_image(out, lower, emit, design, _policy(), products or {}, geometry,
                                               _tool_module("check_dma_ring").check_binary,
                                               _tool_module("check_delay_floors").check_image, mapping=mapping)
    return bytes(image), words, counts
