"""Read immutable FP8 weight panels directly from the published DDR parameters."""

from dataclasses import dataclass

import numpy as np
from xdsl.context import Context
from xdsl.dialects import arith, builtin, cf, func
from xdsl.parser import Parser
from xdsl.utils.exceptions import ParseError

from .float_virtual import Builder, S
from .vpu_image import compile_virtual

BEAT = 32


def pack(codes, geometry):
    """Store [column tile, K panel, column lane, K lane], zero-filling edges."""
    n, k = codes.shape
    cols, width = geometry.tile_n, geometry.tile_k
    column_tiles, panels = -(-n // cols), -(-k // width)
    padded = np.zeros((column_tiles * cols, panels * width), dtype=np.uint8)
    padded[:n, :k] = codes
    return padded.reshape(column_tiles, cols, panels, width).transpose(0, 2, 1, 3).tobytes()


@dataclass(frozen=True)
class Descriptor:
    address: int
    lower: int
    bytes: int

    def port(self):
        return dict(address=self.address, bytes=BEAT, weight_descriptor=dict(lower=self.lower, bytes=self.bytes))


def _parser(text):
    context = Context(allow_unregistered=True)
    for dialect in (builtin.Builtin, arith.Arith, cf.Cf, func.Func):
        context.load_dialect(dialect)
    try:
        return Parser(context, text).parse_module()
    except ParseError as error:
        raise ValueError("cannot parse the contraction's virtual program") from error


def _is(op, name):
    return isinstance(op, builtin.UnregisteredOp) and op.op_name.data == name


def resident_virtual(source, weights, descriptor, end, panel_bytes):
    module = _parser(source)
    entry, = module.body.block.ops
    loads = {}
    for op in entry.walk():
        if _is(op, "atlas.virtual_mxu_load_weight"):
            load = op.operands[1].owner
            if not _is(load, "atlas.virtual_dma_load_fp8") or not isinstance(load.operands[1].owner, arith.ConstantOp):
                raise ValueError("packed weights require static FP8 panel ports")
            address = load.operands[1].owner.value.value.data & 0xffffffff
            if address in loads and loads[address] is not load:
                raise ValueError("packed weight port has multiple producers")
            loads[address] = load
    if set(loads) != set(weights):
        raise ValueError("packed weight ports differ from the contraction ABI")
    first = next(op for op in entry.walk() if op in loads.values())
    block = first.parent
    if any(load.parent is not block for load in loads.values()):
        raise ValueError("packed weight panel loads must share a block")

    lines = []
    b = Builder(lines)
    b.state = "%incoming"
    b.slot("descriptor")
    b.save("descriptor", b.dma_load(b.constant(descriptor.address), BEAT))
    index = b.load("descriptor", 0, 4)
    # Clamp the descriptor in DMA beat units before forming the byte address. The
    # complete contiguous interval of panels then fits past the staged outputs.
    limit = (end - descriptor.lower - descriptor.bytes) // BEAT + 1
    offset = b.select(index, b.constant(0), b.compare("ult", index, b.constant(limit)))
    base = b.binary("add", b.constant(descriptor.lower), b.binary("shl", offset, b.constant(BEAT.bit_length() - 1)))
    types = f"{S}, i32"
    fragment = _parser(f"module {{func.func @descriptor(%incoming: {S}) -> ({types}) {{\n"
                       + "\n".join(lines) + f"\nreturn {b.state}, {base} : {types}\n}}}}")
    snippet = fragment.body.block.first_op.body.block
    value_map = {snippet.args[0]: first.operands[0]}
    entry_block = entry.body.blocks.first
    for op in snippet.ops:
        if _is(op, "atlas.virtual_slot") and block is not entry_block:
            entry_block.insert_op_before(op.clone(value_map), entry_block.last_op)
        elif not isinstance(op, func.ReturnOp):
            block.insert_op_before(op.clone(value_map), first)
    first.operands[0], base = (value_map[value] for value in snippet.last_op.operands)
    for index, address in enumerate(weights):
        load = loads[address]
        if index:
            displacement = arith.ConstantOp.from_int_and_width(index * panel_bytes, 32)
            addition = arith.AddiOp(base, displacement)
            block.insert_ops_before((displacement, addition), load)
            load.operands[1] = addition.result
        else:
            load.operands[1] = base
    input_base = entry.attributes["atlas.input_dram_base"].value.data
    entry.attributes["atlas.input_dram_bytes"] = builtin.IntegerAttr(end - input_base, 64)
    return str(module).removeprefix("builtin.")


def resident_image(selection, image, source, weights, work):
    _, (inputs, outputs), standalone, sides = image
    outputs = (outputs,) if isinstance(outputs, dict) else outputs
    panel_bytes = selection.geometry.register_bytes
    descriptor = Descriptor(weights[0], max(p['address'] + p['bytes'] for p in outputs), len(weights) * panel_bytes)
    if descriptor.lower + descriptor.bytes > selection.memory.end:
        raise ValueError("packed weight panel interval exceeds DDR")
    virtual = resident_virtual(source, weights, descriptor, selection.memory.end, panel_bytes)
    raw, _, _ = compile_virtual(virtual, selection.design, selection.geometry, selection.binaries, work)
    ports = ([port for port in inputs if port["address"] not in weights] + [descriptor.port()], outputs)
    return raw, ports, standalone, sides, work
