"""Standalone Atlas VPU images from family sequences.

Tile j of a launch reads input slots j * len(row.inputs) + i and writes output slot j, all in one BF16 tile layout.
"""
from __future__ import annotations

from functools import cache
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from .device_image import load_policy, virtual_to_image
from .families import BINARY_KINDS, arity, check_sequence

STATE, BF16 = "!atlas.virtual_state", "!atlas.virtual_bf16"


def _constant(bits):
    return f"k{bits:04x}"


def virtual_program(sequence, tiles, input_base, output_base):
    """Virtual Atlas MLIR for `tiles` tiles of `sequence`."""
    check_sequence(sequence)
    if tiles < 1:
        raise ValueError("a VPU launch processes at least one tile")
    count = arity(sequence)
    lines = ['%s0 = "atlas.virtual_start"() : () -> ' + STATE]
    constants = sorted({operand for _, _, operands in sequence for operand in operands if isinstance(operand, int)})
    for bits in constants:
        lines.append(f'%{_constant(bits)} = "atlas.virtual_vpu_splat"() {{bits = {bits} : i32}} : () -> {BF16}')
    state = "s0"
    for tile in range(tiles):
        env = {}
        for position, name in enumerate(("x", "w")[:count]):
            value, nxt = f"t{tile}{name}", f"s{tile}i{position}"
            lines.append(f'%{nxt}, %{value} = "atlas.virtual_input_bf16"(%{state}) '
                         f'{{index = {tile * count + position} : i32}} : ({STATE}) -> ({STATE}, {BF16})')
            env[name], state = value, nxt
        for result, kind, operands in sequence:
            args = [f"%{_constant(op)}" if isinstance(op, int) else f"%{env[op]}" for op in operands]
            name = env[result] = f"t{tile}{result}"
            if kind in BINARY_KINDS:
                lines.append(f'%{name} = "atlas.virtual_vpu_binary"({args[0]}, {args[1]}) {{kind = "{kind}"}} '
                             f': ({BF16}, {BF16}) -> {BF16}')
            else:
                lines.append(f'%{name} = "atlas.virtual_vpu_unary"({args[0]}) {{kind = "{kind}"}} : ({BF16}) -> {BF16}')
        nxt = f"s{tile}o"
        lines.append(f'%{nxt} = "atlas.virtual_output_bf16"(%{state}, %{env[sequence[-1][0]]}) {{index = {tile} : i32}} '
                     f': ({STATE}, {BF16}) -> {STATE}')
        state = nxt
    lines.append(f"return %{state} : {STATE}")
    body = "\n".join("    " + line for line in lines)
    return (f"module {{\n  func.func @forward() -> {STATE} attributes {{atlas.input_dram_base = {input_base} : i64, "
            f"atlas.output_dram_base = {output_base} : i64}} {{\n{body}\n  }}\n}}\n")


def ports(sequence, tiles, geometry):
    """(inputs, outputs) as DRAM slot rows, input slots first, outputs after them."""
    count = arity(sequence)
    port = dict(dtype="bf16", layout="bf16_column_halves", bytes=geometry.result_bytes)
    base = geometry.input_base
    inputs = [dict(index=i, address=base + i * geometry.result_bytes, **port) for i in range(count * tiles)]
    output_base = base + count * tiles * geometry.result_bytes
    outputs = [dict(index=j, address=output_base + j * geometry.result_bytes, **port) for j in range(tiles)]
    return inputs, outputs


def max_tiles(sequence, geometry):
    """The most whole tiles one launch holds in the TileABI windows."""
    count = arity(sequence)
    return max(0, min(geometry.input_slots // count, geometry.output_slots))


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


def compile_image(sequence, tiles, design, geometry, binaries, out):
    """Compile a standalone VPU program into `out`; return (image bytes, (inputs, outputs))."""
    if not 1 <= tiles <= max_tiles(sequence, geometry):
        raise ValueError(f"{tiles} tiles do not fit one VPU launch's TileABI windows")
    inputs, outputs = ports(sequence, tiles, geometry)
    out = Path(out)
    out.mkdir(parents=True)
    (out / "virtual.mlir").write_text(virtual_program(sequence, tiles, inputs[0]["address"], outputs[0]["address"]))
    from atlas_mlir.toolchain import data_root

    opt, emit = (Path(binaries).resolve() / name for name in ("atlas-opt", "atlas-emit"))
    passes = []

    def lower(src, dest, names):
        subprocess.run([opt, *(f"--{name}" for name in names), src, "-o", dest], cwd=out, check=True)
        passes.extend(name.partition("=")[0] for name in names)

    image, words, counts, _ = virtual_to_image(out, lower, emit, design, load_policy(data_root()), {}, geometry,
                                               _tool_module("check_dma_ring").check_binary,
                                               _tool_module("check_delay_floors").check_image)
    record = dict(schema="atlas.vpu.compile.v1", sequence=[list(step) for step in sequence], tiles=tiles,
                  inputs=inputs, outputs=outputs, passes=passes, word_count=len(words),
                  sha256=sha256(image).hexdigest(), instruction_counts=counts)
    (out / "compile.json").write_text(json.dumps(record, indent=2) + "\n")
    return bytes(image), (inputs, outputs)
