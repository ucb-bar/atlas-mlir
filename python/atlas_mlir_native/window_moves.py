"""Pack an image before its windows are gathered, so that Atlas packs each element once and gathers codes."""

import math

import numpy as np
from merlin.compiler.discovery import elementwise
from merlin.compiler.discovery.moves import closure, computation, mark
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.moves import REGION, is_move, trace
from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import (ArrayAttr, DenseIntOrFPElementsAttr, Float8E4M3FNType, FloatAttr, IntegerAttr,
                                   TensorType, bf16, i64)
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.rewriter import InsertPoint, Rewriter

from . import virtual_gather

FP8, TILE = Float8E4M3FNType(), virtual_gather.CODES


def _scale(op, positions):
    """The fixed exponent byte of a PACK of one tile, or None for any other call."""
    if not isinstance(op, GenericOp) or [value.type for value in op.results] != [TensorType(FP8, (32, 32))]:
        return None
    try:
        lane = elementwise.recognize(elementwise.computation(op, positions)[2].block)
    except InterfaceError:
        return None
    return lane.scale_code if lane.operation == "scaled_e4m3_rne" else None


def _groups(ops):
    """Connected moves of one element type, each group in operation order."""
    parent = {op: op for op in ops if is_move(op) and op.results[0].type.element_type in (bf16, FP8)}

    def find(op):
        while parent[op] is not op:
            parent[op] = op = parent[parent[op]]
        return op

    found = {}
    for op in parent:
        for value in op.operands:
            if value.owner in parent:
                parent[find(op)] = find(value.owner)
    for op in parent:
        found.setdefault(find(op), []).append(op)
    return list(found.values())


def _packed_elsewhere(source, inside, groups, positions):
    """Whether a fixed PACK outside a group reads a value, or elements that other moves take from it.

    Such a PACK can equal one of the image that the group gathers from. The two are then merged into one, and no image
    holds all the PACKs of its codes.
    """
    others = {op for members in groups if members[0] not in inside for op in members
              if any(source in member.operands for member in members)}
    readers = {use.operation for value in (source, *(value for op in others for value in op.results)) for use in value.uses}
    return any(_scale(op, positions) is not None for op in readers - inside.keys())


def _on_codes(op, values):
    """Clone a move, or the zero that it fills with, for E4M3 codes. It keeps the names of its captured calls."""
    if isinstance(op, arith.ConstantOp):
        kind = op.results[0].type
        copy = arith.ConstantOp(FloatAttr(0.0, FP8) if kind == bf16 else DenseIntOrFPElementsAttr.from_list(
            TensorType(FP8, kind.get_shape()), [0.0]))
    else:
        copy = op.clone(values)
        for value in (*copy.results, *(value for region in copy.regions for value in region.block.args)):
            Rewriter.replace_value_with_new_type(value, TensorType(FP8, value.type.get_shape())
                                                 if isinstance(value.type, TensorType) else FP8)
    copy.attributes = {key: value for key, value in op.attributes.items() if key.startswith("prov.")}
    return copy


def _grouped(kind, value, wanted, insert):
    """The same elements in another shape, by one reshape that groups all axes of the longer one."""
    rank = max(len(wanted), len(value.type.get_shape()))
    if len(wanted) == len(value.type.get_shape()) == 1:
        return value
    axes = ArrayAttr([ArrayAttr(IntegerAttr(axis, i64) for axis in range(rank))])
    result = TensorType(value.type.element_type, wanted)
    if kind is tensor.ExpandShapeOp:
        return insert(kind(value, [], axes, wanted, result))
    return insert(kind.create(operands=[value], result_types=[result], properties={"reassociation": axes}))


def _cut(value, insert):
    """The elements of a BF16 value in memory order, as whole tiles."""
    shape = value.type.get_shape()
    if shape == (32, 32):
        return [value]

    def part(source, offsets, sizes):
        return insert(tensor.ExtractSliceOp.from_static_parameters(source, offsets, sizes))

    # Only the last tile takes zeros, so the host copies every other tile straight from the value.
    whole, rest = divmod(math.prod(shape), TILE)
    flat = _grouped(tensor.CollapseShapeOp, value, [math.prod(shape)], insert)
    tiles = []
    if whole:
        most = part(flat, [0], [whole * TILE]) if rest else flat
        rows = _grouped(tensor.ExpandShapeOp, most, [whole * 32, 32], insert)
        tiles = [part(rows, [32 * tile, 0], [32, 32]) for tile in range(whole)]
    if rest:
        zero = insert(arith.ConstantOp(FloatAttr(0.0, bf16)))
        room = insert(tensor.SplatOp(zero, [], TensorType(bf16, [TILE])))
        last = part(flat, [whole * TILE], [rest]) if whole else flat
        tiles.append(_grouped(tensor.ExpandShapeOp, insert(
            tensor.InsertSliceOp.from_static_parameters(last, room, [0], [rest])), [32, 32], insert))
    return tiles


def _joined(codes, shape, insert):
    """The codes of the tiles of _cut in the shape of the value that they came from."""
    if shape == (32, 32):
        return codes[0]
    flat, size = codes[0], math.prod(shape)
    if len(codes) > 1:
        flat = insert(tensor.ConcatOp(codes, 0, TensorType(FP8, [len(codes) * 32, 32])))
    flat = _grouped(tensor.CollapseShapeOp, flat, [len(codes) * TILE], insert)
    if size % TILE:
        flat = insert(tensor.ExtractSliceOp.from_static_parameters(flat, [0], [size]))
    return _grouped(tensor.ExpandShapeOp, flat, shape, insert)


def _in_order(tiles, sources, cut):
    """Whether the tiles hold the elements of the sources one after another, and zeros behind the last one."""
    if not cut:
        return tiles == sources
    reads, body = computation(cut, tiles)
    places = np.concatenate([numbers.reshape(-1) for numbers in trace(body.block)])
    size = sum(math.prod(source.type.get_shape()) for source in sources)
    return reads == sources and np.array_equal(places, np.pad(np.arange(1, size + 1), (0, len(places) - size)))


def pack_before_windows(module, limits):
    """Move fixed PACKs before windows and return the number of window and flatten groups marked for Merlin.

    A fixed PACK works on each element alone and packs zero to zero, so it gives the same codes before a move and after
    it. The exponent of a live PACK is a peak over the tiles that it reads, so such a PACK stays where it is. The moves
    read one value, which the host cuts into tiles, or whole tiles of 32 by 32. The image may have more tiles than its
    windows. The moves of the codes are marked as one region for the gather mapping of the design.
    """
    ops = list(ir.entry_function(module).body.block.ops)
    positions, regions = {op: index for index, op in enumerate(ops)}, 0
    groups = _groups(ops)
    for members in groups:
        inside, sources = closure(members)
        if members[0].results[0].type.element_type == FP8:
            outputs = [v for op in members for v in op.results if any(use.operation not in inside for use in v.uses)]
            if (not outputs or len(outputs) * 32 > limits[0] or any(REGION in op.attributes for op in members)
                    or any(v.type.get_shape() != (32, 32) for v in sources + outputs)):
                continue
            try:
                body = computation(members, outputs)[1]
                if not virtual_gather.flatten(body.block, trace(body.block), limits):
                    continue
                mark(members, outputs, regions, "gather")
            except InterfaceError:
                continue
            regions += 1
            continue
        moves = sorted(inside, key=positions.__getitem__)
        packs = sorted({use.operation for op in members for value in op.results for use in value.uses} - inside.keys(),
                       key=lambda op: positions.get(op, -1))
        if not sources or any(_packed_elsewhere(source, inside, groups, positions) for source in sources):
            continue
        scales = {_scale(op, positions) for op in packs}
        if (len(scales) != 1 or None in scales
                or any(positions.get(source.owner, -1) > positions[packs[0]] for source in sources)):
            continue
        try:
            body = computation(members, [op.inputs[0] for op in packs])[1]
            before = trace(body.block)
            if virtual_gather.window(body.block, before, limits) is None:
                continue
        except InterfaceError:
            continue
        attributes = {key: value for key, value in packs[0].attributes.items() if key.startswith("prov.")}
        attributes["prov.original_sites"] = ArrayAttr(
            dict.fromkeys(site for op in packs for site in op.attributes.get("prov.original_sites", ())))
        point, made = InsertPoint.before(packs[0]), []

        def insert(op):
            Rewriter.insert_op(op, point)
            made.append(op)
            return op.results[0]

        def pack(tile):
            lane = packs[0].clone({packs[0].inputs[0]: tile})
            lane.attributes.update(attributes)
            return insert(lane)

        codes = {source: [pack(tile) for tile in _cut(source, insert)] for source in sources}
        cut, lanes = [op for op in made if is_move(op)], [lane for tiles in codes.values() for lane in tiles]
        made.clear()
        values = {source: _joined(tiles, source.type.get_shape(), insert) for source, tiles in codes.items()}
        for op in moves:
            values[op.results[0]] = insert(_on_codes(op, values))
        outputs = [values[op.inputs[0]] for op in packs]
        region = [op for op in made if is_move(op)]
        # The trace numbers the codes by the PACKs in the order of their first use. So these have to be all the PACKs in
        # their own order, and each has to take the next tile.
        reads, body = computation(region, outputs)
        if (reads != lanes or not _in_order([lane.owner.inputs[0] for lane in lanes], sources, cut)
                or not np.array_equal(before, trace(body.block))):
            raise ValueError("the moves of the codes differ from the moves of the values that they pack")
        mark(region, outputs, regions, "gather")
        for op, value in zip(packs, outputs, strict=True):
            op.results[0].replace_all_uses_with(value)
            Rewriter.erase_op(op)
        for op in reversed(moves):
            if not any(value.uses for value in op.results):
                Rewriter.erase_op(op)
        regions += 1
    if regions:
        module.verify()
    return regions
