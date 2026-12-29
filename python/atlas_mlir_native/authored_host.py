"""Lower the host regions of an Atlas application."""

from dataclasses import replace

import numpy as np
from m2m.ir.text import module_to_text, parse_module
from merlin.compiler.frontend import ir
from merlin.compiler.ir.certificates import ir_text
from merlin.infra.mlir import tensor_to_llvm
from merlin.infra.processes import run
from merlin.runtime.abi import POINTER_LIST_ABI, signature
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_phase import compile_host, list_pointers, outline_host, place_host_temporaries
from xdsl.dialects.arith import (AddfOp, ConstantOp, FastMathFlag, FastMathFlagsAttr, IntegerOverflowAttr, SIToFPOp,
                                 UIToFPOp)
from xdsl.dialects.builtin import BoolAttr, FloatAttr, f32, f64
from xdsl.dialects.func import FuncOp
from xdsl.dialects.linalg.ops import CopyOp as LinalgCopyOp, GenericOp, TransposeOp
from xdsl.dialects.memref import CopyOp, MemRef
from xdsl.dialects.tensor import CollapseShapeOp, ConcatOp, EmptyOp, ExpandShapeOp, ExtractSliceOp, InsertSliceOp, SplatOp
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import InsertPoint, Rewriter
from xdsl.utils.exceptions import VerifyException


def without_zero_rows(text, launched, dropped=()):
    """Return a host region TEXT whose LAUNCHED results end with their last live row, and the live rows of each result.

    The text has no result whose number is in DROPPED.
    A tile of a padded tensor is an insert of its live rows into zeros. Only a launch reads a LAUNCHED result, and it can
    clear the other rows in the port itself.
    """
    module = ir.parse(text)
    function = ir.entry_function(module)
    returned, rows, places = function.body.block.last_op, [], _places(function.body.block)
    for index, value in enumerate(returned.arguments):
        shape, op = value.type.get_shape(), value.owner
        rows.append(shape[0] if shape else 1)
        if index not in launched or len(shape) != 2 or not isinstance(op, InsertSliceOp):
            continue
        zeros, live = places.get(op.dest), op.source.type.get_shape()
        if (zeros is not None and (zeros == -1).all() and not (op.offsets or op.sizes or op.strides)
                and len(live) == 2 and live[1] == shape[1] and live == op.static_sizes.get_values()
                and set(op.static_offsets.get_values()) == {0} and set(op.static_strides.get_values()) == {1}):
            returned.operands[index] = op.source
            rows[-1] = live[0]
    returned.operands = [value for index, value in enumerate(returned.arguments) if index not in dropped]
    function.update_function_type()
    return module_to_text(module), rows


def source_rows(text, launched, rows):
    """Return the pieces of each LAUNCHED tile of ROWS rows, or None for a result that the host makes.

    A piece is (argument, first byte, bytes from row to row, rows). Its rows stand in the argument whole, and one row that
    repeats has 0 bytes from row to row. The rows after the last piece are zero. An argument may be the result of an earlier
    launch. Each launch waits and copies its results before it returns, so every piece is in memory when a later one reads it.
    """
    block = ir.entry_function(ir.parse(text)).body.block
    found, places = [], _places(block)
    for index, value in enumerate(block.last_op.arguments):
        shape = value.type.get_shape()
        tile = places.get(value) if index in launched and len(shape) == 2 and shape[0] == rows else None
        found.append(None if tile is None else _row_pieces(tile, value.type.element_type.size))
    return found


def constant_results(text, launched, constants):
    """Return {number: places} of the LAUNCHED results that hold only fills and elements of the arguments whose numbers are
    in CONSTANTS. The program knows such a tile before it runs."""
    block = ir.entry_function(ir.parse(text)).body.block
    found = _places(block)
    tiles = {i: found.get(value) for i, value in enumerate(block.last_op.arguments) if i in launched}
    return {i: places for i, places in tiles.items()
            if places is not None and constants.issuperset(np.unique(places[places >= 0] >> _ARGUMENT))}


def constant_values(places, arguments, dtype):
    """Return the tile of DTYPE with these PLACES, from the arrays that a region has as its ARGUMENTS."""
    tile = np.where(places < 0, -1 - places, 0).astype(f"u{dtype.itemsize}").view(dtype)
    for number in np.unique(places[places >= 0] >> _ARGUMENT):
        at = places >> _ARGUMENT == number
        tile[at] = arguments[number].reshape(-1)[places[at] & (1 << _ARGUMENT) - 1]
    return tile


def joined_rows(text):
    """Return (first byte, bytes from row to row, rows, bytes of a row) in the result of a host region for each argument.

    This is None if the region does more than join the first rows and columns of tiles into its only result.
    """
    block = ir.entry_function(ir.parse(text)).body.block
    result = block.last_op.arguments[0]
    places = _places(block).get(result)
    if len(block.last_op.arguments) > 1 or places is None or places.min() < 0:
        return None
    # The places in the result, in the order of the elements that stand there, are a tile again.
    order, size, found = np.argsort(places, axis=None), result.type.element_type.size, []
    ends = np.searchsorted(places.ravel()[order], [i << _ARGUMENT for i in range(len(block.args) + 1)])
    for tile, start, end in zip(block.args, ends, ends[1:]):
        shape, given = tile.type.get_shape(), places.ravel()[order[start:end]] - (tile.index << _ARGUMENT)
        if len(shape) != 2 or start == end:
            return None
        rows, columns = (int(last) + 1 for last in divmod(given[-1], shape[1]))
        if not np.array_equal(given, (shape[1] * np.arange(rows)[:, None] + np.arange(columns)).ravel()):
            return None
        steps = _row_steps(order[start:end].reshape(rows, columns), size)
        if steps is None:
            return None
        found.append((*steps[1:], columns * size))
    return found


def turned_rows(text):
    """Return how the columns of its arguments stand in the only result of a host region that joins, permutes, and crops.

    The result is a stack of planes, and each column of a tile goes to one of them. This gives the elements of a plane, and
    for each run of rows (argument, first row, rows, first plane, columns, first place in the plane, step from row to row),
    in the order of the places. It is None if the region does anything else, or if its planes are not whole tiles side by
    side, from the first column of each. A crop can cut a tile before the next one, and such a region stays as it is.
    """
    block = ir.entry_function(ir.parse(text)).body.block
    result = block.last_op.arguments[0]
    places, shape = _places(block).get(result), result.type.get_shape()
    if (len(block.last_op.arguments) > 1 or places is None or places.min() < 0 or result.type.element_type.size != 2
            or any(len(arg.type.get_shape()) != 2 for arg in block.args)):
        return None
    widths = np.array([arg.type.get_shape()[1] for arg in block.args])
    for split in range(1, len(shape)):
        planes = places.reshape(np.prod(shape[:split], dtype=int), -1)
        if runs := _turned_runs(widths, planes):
            return planes.shape[1], runs
    return None


def _turned_runs(widths, planes):
    """The runs of `turned_rows` for PLANES, or None if they are not the columns of tiles with WIDTHS columns in their order.

    Each step takes as many planes as the narrowest tile that stands in them has columns, or the planes that are left.
    """
    runs, plane = [], 0
    while plane < len(planes):
        first = planes[plane]
        tiles, elements = first >> _ARGUMENT, first & (1 << _ARGUMENT) - 1
        columns = min(int(widths[tiles].min()), len(planes) - plane)
        if ((elements % widths[tiles]).any()
                or (planes[plane:plane + columns] != first + np.arange(columns)[:, None]).any()):
            return None
        ends, found = {}, []  # the run that each next row of a tile can join
        for place, (tile, row) in enumerate(zip(tiles.tolist(), (elements // widths[tiles]).tolist(), strict=True)):
            run = ends.pop((tile, row), None)
            if run and run[2] == 1:
                run[6] = place - run[5]
            elif run is None or place != run[5] + run[2] * run[6]:
                found.append(run := [tile, row, 0, plane, columns, place, 1])
            run[2] += 1
            ends[tile, row + 1] = run
        runs += found
        plane += columns
    return runs


_ARGUMENT = 40  # The bits of a place above the number of the element have the number of the argument.


def _places(block):
    """Return for each value that only cuts, joins, reshapes, permutes, and repeats arguments which of their elements stand in it.

    A zero is -1, and so is an element that nothing wrote. Another fill is as far below -1 as its word says.
    """
    places = {arg: (arg.index << _ARGUMENT) + np.arange(np.prod(arg.type.get_shape(), dtype=np.int64)).reshape(arg.type.get_shape())
              for arg in block.args}
    for op in block.ops:
        if isinstance(op, EmptyOp | SplatOp) and (word := _fill(op)) is not None:
            places[op.results[0]] = np.full(op.results[0].type.get_shape(), -1 - word)
        elif isinstance(op, CollapseShapeOp | ExpandShapeOp) and op.src in places:
            places[op.result] = places[op.src].reshape(op.result.type.get_shape())
        elif ir.op_name(op) == "bufferization.materialize_in_destination" and op.results and op.operands[0] in places:
            places[op.results[0]] = places[op.operands[0]]  # Merlin returns a reshaped join in the memory of the result.
        elif isinstance(op, TransposeOp) and op.inputs[0] in places:
            places[op.results[0]] = places[op.inputs[0]].transpose(op.permutation.get_values())
        elif isinstance(op, GenericOp) and _repeats(op) and op.operands[0] in places:
            shape = op.results[0].type.get_shape()
            at = op.indexing_maps.data[0].data.eval(np.ogrid[tuple(map(slice, shape))], ())
            places[op.results[0]] = np.broadcast_to(places[op.operands[0]][at], shape)
        elif isinstance(op, ConcatOp) and all(part in places for part in op.inputs):
            places[op.result] = np.concatenate([places[part] for part in op.inputs], op.dim.value.data)
        elif (isinstance(op, ExtractSliceOp | InsertSliceOp) and not (op.offsets or op.sizes or op.strides)
              and all(tensor in places for tensor in op.operands)):
            cut = tuple(slice(at, at + (n - 1) * step + 1, step) for at, n, step in zip(
                *(p.get_values() for p in (op.static_offsets, op.static_sizes, op.static_strides)), strict=True))
            if isinstance(op, ExtractSliceOp):
                places[op.result] = places[op.source][cut].reshape(op.result.type.get_shape())
            else:
                # A chain of inserts goes on in one array, since nothing else reads the joins between them.
                alone = isinstance(op.dest.owner, InsertSliceOp) and op.dest.has_one_use()
                places[op.result] = whole = places.pop(op.dest) if alone else places[op.dest].copy()
                whole[cut] = places[op.source].reshape(whole[cut].shape)
    return places


def _repeats(op):
    """Say whether each element of the result of OP is an element of its first operand."""
    whole, body = AffineMap.identity(len(op.iterator_types)), op.body.block
    return op.indexing_maps.data[-1].data == whole and list(body.last_op.operands) == [body.args[0]]


def _row_steps(places, size):
    """Return the only piece of a tile, or None."""
    pieces = _row_pieces(places, size)
    return pieces[0] if pieces and len(pieces) == 1 else None


def _row_pieces(places, size):
    """Return (argument, first byte, bytes from row to row, rows) for each run of live rows, or None if a row is not whole."""
    live, columns = int(np.count_nonzero(places[:, 0] >= 0)), places.shape[1]
    starts, pieces = places[:live, :1], []
    if not live or (places[live:] != -1).any() or (places[:live] != starts + np.arange(columns)).any():
        return None
    for start in starts[:, 0].tolist():
        argument, at = divmod(start, 1 << _ARGUMENT)
        if pieces and pieces[-1][0] == argument:
            _, first, step, rows = pieces[-1]
            ahead = at - first - (rows - 1) * step
            if ahead == step or rows == 1 and (ahead == 0 or ahead > columns):
                pieces[-1] = argument, first, ahead, rows + 1
                continue
        pieces.append((argument, at, columns, 1))
    return [(argument, first * size, step * size, rows) for argument, first, step, rows in pieces]


def _fill(op):
    """Return the word in each element of an empty tensor or a splat, or None if it is not known or has more than 32 bits."""
    if isinstance(op, EmptyOp):
        return 0
    if not isinstance(op.input.owner, ConstantOp):
        return None
    value = op.input.owner.value
    word = int.from_bytes(value.type.pack((value.value.data,)), "little")
    return word if not word or getattr(value.type, "bitwidth", 64) in (8, 16, 32) else None


# mlir-opt writes these properties, and xDSL does not define all of them. static_host_ir refuses every other value and drops
# those that xDSL does not define. The emulation of BF16 marks its casts contract, with which a later fold would skip the BF16
# rounding between two operations. The values of the other two promise nothing.
CONTRACT = FastMathFlagsAttr([FastMathFlag.ALLOW_CONTRACT])
UNDEFINED_PROPERTIES = {"arith.extf": ("fastmath", CONTRACT), "arith.truncf": ("fastmath", CONTRACT),
                        "arith.trunci": ("overflowFlags", IntegerOverflowAttr("none")),
                        "memref.load": ("invariant", BoolAttr.from_bool(False))}


def keep_roundings(text):
    """Return the host region TEXT with 0.0 added to each integer that it converts to f32 or f64.

    Canonicalization folds such a conversion and a truncf behind it into one conversion. That rounds once in place of
    twice, and LLVM lowers a conversion to BF16 to a call. A converted integer is never -0.0, so the sum is exact.
    Canonicalization folds the sum of a constant integer at once, which keeps the rounding. The LLVM optimizer removes
    the other sums later.
    """
    module = ir.parse(text)
    conversions = [op for op in module.walk() if isinstance(op, (SIToFPOp, UIToFPOp)) and op.result.type in (f32, f64)]
    for op in conversions:
        zero = ConstantOp(FloatAttr(0.0, op.result.type))
        value = AddfOp(op.result, zero)
        Rewriter.insert_op([zero, value], InsertPoint.after(op))
        op.result.replace_uses_with_if(value.result, lambda use: use.operation is not value)
    return ir_text(module) if conversions else text


def static_host_ir(ir, profile):
    """Bufferize a synchronous host phase for the allocator-free RV64 leaf ABI."""
    pipeline = tensor_to_llvm(bare_pointers=True, join_in_place=profile.join_in_place).split(",buffer-deallocation-pipeline,", 1)[0]
    # The common LLVM lowering expands the resulting BF16 casts.
    pipeline += ",func.func(arith-emulate-unsupported-floats{source-types=bf16 target-type=f32}))"
    path = ir.with_name("host.buffers.mlir")
    run([llvm_tool("mlir-opt"), ir, f"--pass-pipeline={pipeline}", "--mlir-print-op-generic", "-o", path],
        timeout=120, log=ir.with_name("bufferize.log"))
    # Keep upstream dense initializers byte-for-byte. xDSL's dense BF16 parser
    # reads a hex infinity splat as an integer magnitude.
    lines = path.read_text().splitlines()
    globals_ = [line for line in lines if line.startswith('  "memref.global"()')]
    mod = parse_module("\n".join(line for line in lines if line not in globals_), dialects=(MemRef,))
    function, = (op for op in mod.body.block.ops if isinstance(op, FuncOp) and op.body.blocks)
    list_pointers(function)
    temporary_bytes = place_host_temporaries(function)
    for op in list(mod.walk()):
        if isinstance(op, CopyOp):
            Rewriter.replace_op(op, LinalgCopyOp([op.source], [op.destination], res=[]))
        elif op.name in UNDEFINED_PROPERTIES:
            name, value = UNDEFINED_PROPERTIES[op.name]
            if op.properties.get(name, value) != value:
                raise VerifyException(f"{op.name} must have the default {name}")
            if name not in op.get_irdl_definition().properties:
                op.properties.pop(name, None)
    mod.verify()
    header, body = module_to_text(mod).split("\n", 1)
    path.write_text("\n".join([header, *globals_, body]))
    return path, temporary_bytes


def compile_region(directory, reads, writes, operations, profile):
    """Use Merlin to outline, lower, and assemble one Atlas host region."""
    directory.mkdir(parents=True)
    source = directory / "source.mlir"
    text = outline_host(reads, writes, operations, join_in_place=profile.join_in_place)
    source.write_text(text)
    return compile_static_host(source, directory, profile)


def compile_static_host(source, directory, profile, timeout=120):
    text = source.read_text()
    kept = source.with_name("host.conversions.mlir")
    kept.write_text(keep_roundings(text))
    profile = replace(profile, object_flags=(*profile.object_flags, "-stack-size-section"))
    buffered, temporary_bytes = static_host_ir(kept, profile)
    artifact = compile_host(buffered, directory, 2 + bool(temporary_bytes), timeout, profile=profile, abi=POINTER_LIST_ABI)
    return artifact, signature(text), temporary_bytes
