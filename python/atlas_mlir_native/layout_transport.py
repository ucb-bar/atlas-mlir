"""Plan and lower dense layout transfers without the Merlin native frontend."""
from math import gcd, prod


def _strides(shape, width=1):
    return tuple(prod(shape[i + 1:]) * width for i in range(len(shape)))


def _segment(index, shape, source_strides, output_strides, source_offset, output_offset, width):
    # Collapse the common dense suffix into aligned DMA runs. The remainder is
    # a small counted affine iteration space, independent of tensor names.
    # A unit dimension never advances either pointer. Its arbitrary stride must
    # not block dense-suffix collapse or impose an unused DMA alignment check.
    dimensions = [(count, source, output) for count, source, output in
                  zip(shape, source_strides, output_strides, strict=True) if count != 1]
    shape = [count for count, _, _ in dimensions]
    ss = [source for _, source, _ in dimensions]
    ds = [output for _, _, output in dimensions]
    block = width
    while shape and ss[-1] == ds[-1] == block:
        block *= shape.pop()
        ss.pop()
        ds.pop()
    if block % 32 == 0 and source_offset % 32 == output_offset % 32 == 0 and all(s % 32 == 0 for s in (*ss, *ds)):
        # The emitter bounds long spans with a counted full-tile loop and one
        # final aligned transfer. No divisibility requirement fragments a run.
        mode = "dma"
    else:
        # Scalar fallback traverses bytes in dense output order, with one
        # zero-initialized 32-byte output window and aligned source windows.
        # It is needed for small ragged inner transposes such as 64 by 5.
        mode = "scalar"
        shape, ss, ds = list(shape), list(ss), list(ds)
        if block != 1:
            shape.append(block)
            ss.append(1)
            ds.append(1)
        block = 1
    return dict(input=index, mode=mode, counts=shape, source_strides=ss, output_strides=ds,
                source_offset=source_offset, output_offset=output_offset, block_bytes=block,
                source_row_bytes=0, output_row_bytes=0)


def _permutation_strides(input_shape, output_shape, axes, width):
    rank = len(input_shape)
    if (not rank or any(type(axis) is not int for axis in axes) or sorted(axes) != list(range(rank))
            or any(type(n) is not int or n <= 0 for n in input_shape)):
        raise ValueError("device transpose needs static positive extents and a complete dimension permutation")
    if (any(type(n) is not int for n in output_shape)
            or tuple(input_shape[axis] for axis in axes) != output_shape):
        raise ValueError("device transpose needs a complete dimension permutation matching the result shape")
    input_strides = _strides(input_shape, width)
    return tuple(input_strides[axis] for axis in axes)


def aligned_permutation_segment(input_shape, output_shape, axes):
    """Prove a materialized permutation between two dense BF16 tensors."""
    source_strides = _permutation_strides(input_shape, output_shape, axes, 2)
    output_strides = _strides(output_shape, 2)
    if all(size == 1 or src == dst for size, src, dst in zip(output_shape, source_strides, output_strides, strict=True)):
        raise ValueError("device transpose requires a change in dense byte order")
    segment = _segment(0, output_shape, source_strides, output_strides, 0, 0, 2)
    if segment["mode"] != "dma":
        raise ValueError("device transpose needs whole aligned DMA runs")
    return segment


def repeat_reshape_segment(input_shape, expanded_shape, output_shape, *, permutation=None):
    """Repeat a dense BF16 span and merge its repeat axis into the preceding axis."""
    if (len(input_shape) != len(expanded_shape)
            or any(type(n) is not int or n <= 0 for shape in
                   (input_shape, expanded_shape, output_shape) for n in shape)):
        raise ValueError("repeated reshape needs static positive extents")
    changed = [i for i, (a, b) in enumerate(zip(input_shape, expanded_shape)) if a != b]
    if len(changed) != 1 or changed[0] == 0 or input_shape[changed[0]] != 1:
        raise ValueError("repeated reshape needs one broadcast axis after a dense axis")
    axis, = changed
    repeat = expanded_shape[axis]
    prefix, tail = input_shape[:axis], input_shape[axis + 1:]
    if output_shape != (*prefix[:-1], prefix[-1] * repeat, *tail):
        raise ValueError("repeated reshape must merge the adjacent axes in logical order")
    block = 2 * prod(tail)
    if block % 32:
        raise ValueError("repeated reshape needs whole aligned DMA runs")
    if permutation is None:
        segment = _segment(0, (prod(prefix),), (block,), (repeat * block,), 0, 0, block)
    else:
        producer_shape, axes = permutation
        dense = (*prefix, *tail)
        source_strides = _permutation_strides(producer_shape, dense, axes, 2)
        destination = _strides(dense, 2)
        output_strides = tuple(stride * repeat if i < axis else stride for i, stride in enumerate(destination))
        segment = _segment(0, dense, source_strides, output_strides, 0, 0, 2)
    if segment["mode"] != "dma":
        raise ValueError("repeated reshape needs whole aligned DMA runs")
    return dict(segment, repeat=repeat, repeat_stride=block)


def repeat_reshape_source(input_shape, expanded_shape, output_shape, expand_sizes, reshape_sizes):
    """Authenticate the shape literals before planning a fixed repeat map."""
    if not all(isinstance(shape, (tuple, list)) and all(type(n) is int for n in shape)
               for shape in (expand_sizes, reshape_sizes)):
        raise ValueError("repeated reshape needs literal shape arguments")
    if (len(input_shape) != len(expand_sizes)
            or tuple(n if n != -1 else dim for n, dim in zip(expand_sizes, input_shape)) != expanded_shape
            or len(reshape_sizes) != len(output_shape) or reshape_sizes.count(-1) > 1
            or any(n not in (-1, dim) for n, dim in zip(reshape_sizes, output_shape))):
        raise ValueError("repeated reshape differs from its source shape arguments")
    return repeat_reshape_segment(input_shape, expanded_shape, output_shape)


def xlu_segment(shape, strides):
    """Tile a dense last-axis byte swap whose two matrix extents align."""
    rows, columns = shape[-2:]
    return dict(input=0, mode="xlu", counts=[*shape[:-2], rows // 32, columns // 32],
                source_strides=[*strides[:-2], strides[-2] * 32, strides[-1] * 32],
                output_strides=[*_strides(shape)[:-2], columns * 32, 32],
                source_offset=0, output_offset=0, block_bytes=1024,
                source_row_bytes=rows, output_row_bytes=columns)


def _inner_swap_shape(input_shape, output_shape, axes, width):
    strides = _permutation_strides(input_shape, output_shape, axes, width)
    strides = tuple(stride for extent, stride in zip(output_shape, strides, strict=True) if extent != 1)
    shape = tuple(extent for extent in output_shape if extent != 1)
    if len(shape) < 2:
        raise ValueError("device inner transpose needs two non-singleton axes")
    rows, columns = shape[-2:]
    source = _strides((*shape[:-2], columns, rows), width)
    if strides != (*source[:-2], source[-1], source[-2]):
        raise ValueError("device inner transpose needs an unchanged dense prefix and exactly one inner swap")
    return shape


def byte_swap_segment(input_shape, output_shape, axes):
    """Plan a byte transpose with aligned source rows and a dense destination."""
    shape = _inner_swap_shape(input_shape, output_shape, axes, 1)
    rows, columns = shape[-2:]
    if rows % 32:
        raise ValueError("device byte transpose needs 32-aligned source rows")
    matrix_bytes = rows * columns
    # Every prefix matrix owns the same disjoint dense span in both buffers.
    matrices = prod(shape[:-2])
    if columns % 32 == 0:
        return xlu_segment((matrices, rows, columns), (matrix_bytes, 1, rows))
    # Each slab publishes 32 dense result rows. The indexed scratch accesses
    # use signed 12-bit offsets within a group of four result rows.
    last_word = (3 * columns + min(columns, 32) - 1) // 4 * 4
    if last_word > 2047:
        raise ValueError("ragged XLU layout exceeds indexed slot encoding")
    return dict(input=0, mode="ragged_xlu", counts=[matrices, rows // 32],
                source_strides=[matrix_bytes, 32], output_strides=[matrix_bytes, columns * 32],
                source_offset=0, output_offset=0, block_bytes=columns * 32,
                source_row_bytes=rows, output_row_bytes=columns)


def bf16_permutation_segment(input_shape, output_shape, axes):
    """Prefer aligned runs, or gather intact BF16 words in 16 by 16 tiles."""
    try:
        return aligned_permutation_segment(input_shape, output_shape, axes)
    except ValueError:
        shape = _inner_swap_shape(input_shape, output_shape, axes, 2)
    if len(shape) != 2 or any(extent % 16 for extent in shape):
        raise ValueError("device word transpose needs one matrix of whole 16 by 16 tiles")
    rows, columns = shape
    return dict(input=0, mode="word_gather", counts=[rows // 16, columns // 16],
                source_strides=[32, rows * 32], output_strides=[columns * 32, 32],
                source_offset=0, output_offset=0, block_bytes=512,
                source_row_bytes=rows * 2, output_row_bytes=columns * 2,
                input_span_bytes=rows * columns * 2)


def _xlu_load_windows(row_bytes, rows):
    rows_per_window = max(1, (1024 - 32) // row_bytes + 1)
    for first in range(0, rows, rows_per_window):
        count = min(rows_per_window, rows - first)
        yield first, count, (count - 1) * row_bytes + 32


def _strided_row_windows(segment):
    """Aligned DMA windows containing each logical halfword row."""
    start = segment["source_offset"] % 32
    for row in range(segment["rows"]):
        offset = start + row * segment["source_row_bytes"]
        beat, residue = divmod(offset, 32)
        yield beat * 32, residue, (residue + segment["row_bytes"] + 31) // 32 * 32


def transfer_dma_bytes(segments):
    """Return total DRAM load and store traffic for a layout image."""
    load, store = 0, 0
    for segment in segments:
        count = prod(segment["counts"])
        size = segment["block_bytes"]
        store += count * size * segment.get("repeat", 1)
        if segment["mode"] == "xlu":
            size = sum(span for _, _, span in _xlu_load_windows(segment["source_row_bytes"], 32))
        elif segment["mode"] == "ragged_xlu":
            full_tiles, tail = divmod(segment["output_row_bytes"], 32)
            row_bytes = segment["source_row_bytes"]
            size = full_tiles * sum(span for _, _, span in _xlu_load_windows(row_bytes, 32))
            size += sum(span for _, _, span in _xlu_load_windows(row_bytes, tail))
        elif segment["mode"] == "strided_rows":
            store += count * (-size % 32)
            size = sum(span for _, _, span in _strided_row_windows(segment))
        load += count * size
    return load + store


def concat_segments(input_shapes, output_shape, axis, width):
    """Plan each dense input's ordered slice of a dense concat result."""
    rank = len(output_shape)
    if (type(axis) is not int or not 0 <= axis < rank or len(input_shapes) < 2
            or any(type(n) is not int or n <= 0 for n in output_shape)
            or any(len(shape) != rank or any(type(n) is not int or n <= 0 for n in shape)
                   or any(n != output_shape[i] for i, n in enumerate(shape) if i != axis)
                   for shape in input_shapes)
            or sum(shape[axis] for shape in input_shapes) != output_shape[axis]):
        raise ValueError("device concat needs static positive extents matching the source axis")
    output_strides = _strides(output_shape, width)
    segments, offset = [], 0
    for index, shape in enumerate(input_shapes):
        segments.append(_segment(index, shape, _strides(shape, width), output_strides, 0, offset, width))
        offset += shape[axis] * output_strides[axis]
    return tuple(segments)


def aligned_concat_segments(input_shapes, output_shape, axis, width):
    segments = concat_segments(input_shapes, output_shape, axis, width)
    if any(segment["mode"] != "dma" for segment in segments):
        raise ValueError("device concat needs whole aligned DMA runs")
    return segments


def _ragged_transpose_words(rows, columns=32):
    """Pack the requested output rows from cached, padded 32x32 XLU tiles.

    Each part names a cached tile and an aligned little-endian source word,
    followed by its signed bit shift and destination mask. No padding byte
    contributes to a logical output word, including words crossing rows.
    """
    for destination in range(0, columns * rows, 4):
        parts = {}
        for byte in range(4):
            column, row = divmod(destination + byte, rows)
            tile, lane = divmod(row, 32)
            offset = column * 32 + lane
            key = (tile, offset // 4 * 4, (byte - offset % 4) * 8)
            parts[key] = parts.get(key, 0) | (255 << (byte * 8))
        yield destination, tuple((*key, mask) for key, mask in parts.items())


def _ragged_transpose_tile_words(rows, tile_rows):
    """Splice four columns of one transposed tile into a dense slab."""
    for column in range(4):
        first, end = column * rows, column * rows + tile_rows
        for destination in range(first // 4 * 4, (end + 3) // 4 * 4, 4):
            parts, written = {}, 0
            for byte in range(4):
                row = destination + byte - first
                if not 0 <= row < tile_rows:
                    continue
                offset = column * 32 + row
                key = (offset // 4 * 4, (byte - offset % 4) * 8)
                mask = 255 << (byte * 8)
                parts[key] = parts.get(key, 0) | mask
                written |= mask
            yield destination, tuple((*key, mask) for key, mask in parts.items()), written


def virtual_transfers(segments, *, input_addresses, output_address, output_bytes,
                      io_memory_base, size_limit=None):
    """Build byte transport from typed virtual DMA, slots, XLU and counted CFG.

    The caller supplies checked affine transfer segments and physical buffers.
    Allocation, instruction timing, DMA waits and all six source contracts are
    produced by the common compiler. Scratch locations remain virtual.
    """
    import itertools

    state, tile, spill = "!atlas.virtual_state", "!atlas.virtual_fp8", "!atlas.virtual_spill"
    signed = lambda n: n if n < 2**31 else n - 2**32
    budget = f"atlas.program_size_limit_bytes = {size_limit} : i64, " if size_limit is not None else ""
    lines = ["module {", f" func.func @layout() -> {state} attributes {{{budget}atlas.input_dram_base = {io_memory_base} : i64, atlas.output_dram_base = {output_address} : i64, atlas.output_dram_bytes = {output_bytes} : i64}} {{",
             f'  %s0 = "atlas.virtual_start"() : () -> {state}']
    current = "%s0"
    serial = 0

    def fresh(prefix):
        nonlocal serial
        serial += 1
        return f"%{prefix}{serial}"

    def constant(n):
        v = fresh("c")
        lines.append(f"  {v} = arith.constant {signed(n)} : i32")
        return v

    def add(base, n):
        if not n:
            return base
        rhs, value = constant(n), fresh("p")
        lines.append(f"  {value} = arith.addi {base}, {rhs} : i32")
        return value

    def slot(kind="fp8", words=256):
        value = fresh("slot")
        lines.append(f'  {value} = "atlas.virtual_slot"() {{kind = "{kind}", words = {words} : i32, slot_word = -1 : i32, purpose = "scratch"}} : () -> {spill}')
        return value

    # Slots are declared in the entry block and receive addresses from spilling.
    source_slot, output_slot, transpose_slot = slot(), slot(), slot()
    ragged_rows = max((segment["output_row_bytes"] for segment in segments
                       if segment["mode"] == "ragged_xlu"), default=0)
    slab_words = (8 * ragged_rows + 255) // 256 * 256
    slab_slot = slot("raw", slab_words) if ragged_rows else None
    row_beats = max(((segment["block_bytes"] + 31) // 32 for segment in segments
                     if segment["mode"] == "strided_rows"), default=0)
    row_slot = slot("raw", (8 * row_beats + 255) // 256 * 256) if row_beats else None

    def load(address, size=32):
        nonlocal current
        n, token, value = constant(size), fresh("s"), fresh("tile")
        lines.append(f'  {token}, {value} = "atlas.virtual_dma_load_fp8"({current}, {address}, {n}) : ({state}, i32, i32) -> ({state}, {tile})')
        current = token
        return value

    def store(value, address, size=32):
        nonlocal current
        n, token = constant(size), fresh("s")
        lines.append(f'  {token} = "atlas.virtual_dma_store_fp8"({current}, {value}, {address}, {n}) : ({state}, {tile}, i32, i32) -> {state}')
        current = token

    def save(value, memory):
        nonlocal current
        token = fresh("s")
        lines.append(f'  {token} = "atlas.virtual_save"({current}, {memory}, {value}) : ({state}, {spill}, {tile}) -> {state}')
        current = token

    def restore(memory):
        nonlocal current
        token, value = fresh("s"), fresh("tile")
        lines.append(f'  {token}, {value} = "atlas.virtual_restore"({current}, {memory}) : ({state}, {spill}) -> ({state}, {tile})')
        current = token
        return value

    def scalar_copy(source_memory, source_offset, target_memory, target_offset, width=1,
                    source_index=None, target_index=None):
        nonlocal current
        token, value = fresh("s"), fresh("byte")
        kind = {1: "lbu", 2: "lhu", 4: "lw"}[width]
        index, index_type = (f", {source_index}", ", i32") if source_index is not None else ("", "")
        lines.append(f'  {token}, {value} = "atlas.virtual_slot_load"({current}, {source_memory}{index}) {{kind = "{kind}", byte_offset = {source_offset} : i32}} : ({state}, {spill}{index_type}) -> ({state}, i32)')
        current = token
        token = fresh("s")
        kind = {1: "sb", 2: "sh", 4: "sw"}[width]
        index, index_type = (f", {target_index}", ", i32") if target_index is not None else ("", "")
        lines.append(f'  {token} = "atlas.virtual_slot_store"({current}, {target_memory}, {value}{index}) {{kind = "{kind}", byte_offset = {target_offset} : i32}} : ({state}, {spill}, i32{index_type}) -> {state}')
        current = token

    def scalar_word(memory, offset, index=None, width=4):
        nonlocal current
        token, value = fresh("s"), fresh("word")
        operand, index_type = (f", {index}", ", i32") if index is not None else ("", "")
        kind = {1: "lbu", 2: "lhu", 4: "lw"}[width]
        lines.append(f'  {token}, {value} = "atlas.virtual_slot_load"({current}, {memory}{operand}) {{kind = "{kind}", byte_offset = {offset} : i32}} : ({state}, {spill}{index_type}) -> ({state}, i32)')
        current = token
        return value

    def put_word(value, offset, memory=None, index=None):
        nonlocal current
        token = fresh("s")
        memory = output_slot if memory is None else memory
        operand, index_type = (f", {index}", ", i32") if index is not None else ("", "")
        lines.append(f'  {token} = "atlas.virtual_slot_store"({current}, {memory}, {value}{operand}) {{kind = "sw", byte_offset = {offset} : i32}} : ({state}, {spill}, i32{index_type}) -> {state}')
        current = token

    def binary(kind, left, right):
        result = fresh("word")
        lines.append(f"  {result} = arith.{kind} {left}, {right} : i32")
        return result

    def xlu_tile(sp, source_row_bytes, rows=32):
        # Partial source rows never read outside the complete source matrix.
        # The existing strided assembly serves both aligned and ragged paths.
        if rows == 32 and source_row_bytes == 32:
            value = load(sp, 1024)
            save(value, output_slot)
        else:
            for first_row, count, size in _xlu_load_windows(source_row_bytes, rows):
                loaded = load(add(sp, first_row * source_row_bytes), size)
                save(loaded, source_slot)
                if first_row == 0:
                    save(loaded, output_slot)
                    save(loaded, transpose_slot)
                for row in range(first_row, first_row + count):
                    for word in range(8):
                        scalar_copy(source_slot, (row - first_row) * source_row_bytes + word * 4,
                                    transpose_slot, row * 32 + word * 4, 4)
            value = restore(transpose_slot)
        transposed = fresh("tile")
        lines.append(f'  {transposed} = "atlas.virtual_xlu_transpose"({value}) : ({tile}) -> {tile}')
        return transposed

    def ragged_transport(sp, dp, segment):
        rows = segment["output_row_bytes"]

        def tile_transport(source, destination_index, tile_rows):
            value = xlu_tile(source, segment["source_row_bytes"], tile_rows)
            save(value, transpose_slot)

            def pack_rows(source_index, target_index):
                tail_bytes = tile_rows % 4
                byte_index = binary("shli", source_index, constant(2)) if tail_bytes & 1 else None
                half_index = binary("shli", source_index, constant(1)) if tail_bytes >= 2 else None
                cached_words = {}
                for destination, parts, written in _ragged_transpose_tile_words(rows, tile_rows):
                    packed = None
                    for offset, shift, mask in parts:
                        if offset not in cached_words:
                            # The gather names only live bytes. Narrow the last
                            # load so even its scratch read omits XLU padding.
                            live = min(4, tile_rows - offset % 32)
                            width = 2 if live == 3 else live
                            index = {1: byte_index, 2: half_index, 4: source_index}[width]
                            word = scalar_word(transpose_slot, offset, index, width)
                            if live == 3:
                                last = scalar_word(transpose_slot, offset + 2, byte_index, 1)
                                word = binary("ori", word, binary("shli", last, constant(16)))
                            cached_words[offset] = word
                        word = cached_words[offset]
                        if shift:
                            word = binary("shli" if shift > 0 else "shrui", word, constant(abs(shift)))
                        shifted_mask = ((0xffffffff << shift) & 0xffffffff) if shift >= 0 else (0xffffffff >> -shift)
                        if shifted_mask != mask:
                            word = binary("andi", word, constant(mask))
                        packed = word if packed is None else binary("ori", packed, word)
                    # With at least three rows remaining, a full tile's
                    # trailing word cannot reach the next column. Its upper
                    # bytes are supplied by a later tile of the same column.
                    preserve = written != 0xffffffff and (
                        tile_rows != 32 or rows % 32 < 3 or not written & 1)
                    if preserve:
                        previous = scalar_word(slab_slot, destination, target_index)
                        previous = binary("andi", previous, constant(0xffffffff ^ written))
                        packed = binary("ori", previous, packed)
                    put_word(packed, destination, slab_slot, target_index)
            # Four columns occupy R words; their tile rows advance by 32 words
            # in the transposed cache. Tile iterations advance eight slab words.
            repeat(8, constant(0), destination_index, 32, rows, pack_rows)

        full_tiles, tail = divmod(rows, 32)
        if full_tiles:
            repeat(full_tiles, sp, constant(0), 32 * segment["source_row_bytes"], 8,
                   lambda source, destination: tile_transport(source, destination, 32))
        if tail:
            tile_transport(add(sp, full_tiles * 32 * segment["source_row_bytes"]),
                           constant(full_tiles * 8), tail)

        def publish(source_index, destination):
            for word in range(8):
                scalar_copy(slab_slot, word * 4, output_slot, word * 4, 4,
                            source_index=source_index)
            store(restore(output_slot), destination)
        repeat(rows, constant(0), dp, 8, 32, publish)

    def word_gather(sp, dp, segment):
        # One beat from each input row supplies sixteen intact words. Fill
        # all sixteen rows in scratch before publishing any output beat.
        for row in range(16):
            value = load(add(sp, row * segment["source_row_bytes"]))
            save(value, source_slot)
            if row == 0:
                save(value, transpose_slot)
                save(value, output_slot)
            for column in range(16):
                scalar_copy(source_slot, column * 2, transpose_slot, column * 32 + row * 2, 2)
        for row in range(16):
            for word in range(8):
                scalar_copy(transpose_slot, row * 32 + word * 4, output_slot, word * 4, 4)
            store(restore(output_slot), add(dp, row * segment["output_row_bytes"]))

    def strided_rows(sp, dp, segment):
        elements = segment["row_bytes"] // 2
        for row, (offset, residue, size) in enumerate(_strided_row_windows(segment)):
            value = load(add(sp, offset), size)
            save(value, source_slot)
            if row == 0:
                save(value, output_slot)
            repeat(elements, constant(0), constant(row * elements), 1, 1,
                   lambda src, dst: scalar_copy(source_slot, residue, row_slot, 0, 2,
                                                source_index=src, target_index=dst))

        def publish(index, destination):
            for word in range(8):
                scalar_copy(row_slot, word * 4, output_slot, word * 4, 4, source_index=index)
            store(restore(output_slot), destination)

        repeat((segment["block_bytes"] + 31) // 32, constant(0), dp, 8, 32, publish)

    def repeat(count, source, destination, source_stride, destination_stride, body):
        nonlocal current
        if count == 1:
            body(source, destination)
            return
        label = fresh("loop")[1:]
        zero = constant(0)
        lines.append(f"  cf.br ^{label}({current}, {zero}, {source}, {destination} : {state}, i32, i32, i32)")
        token, index, sp, dp = fresh("s"), fresh("i"), fresh("p"), fresh("p")
        lines.append(f" ^{label}({token}: {state}, {index}: i32, {sp}: i32, {dp}: i32):")
        limit, more = constant(count), fresh("more")
        lines.append(f"  {more} = arith.cmpi ult, {index}, {limit} : i32")
        lines.append(f"  cf.cond_br {more}, ^{label}_body({token} : {state}), ^{label}_done({token} : {state})")
        before = fresh("s")
        lines.append(f" ^{label}_body({before}: {state}):")
        current = before
        # A constant pointer is retained directly when its stride is zero.
        body(sp if source_stride else source, dp if destination_stride else destination)
        next_index = add(index, 1)
        next_source = add(sp, source_stride)
        next_destination = add(dp, destination_stride)
        lines.append(f"  cf.br ^{label}({current}, {next_index}, {next_source}, {next_destination} : {state}, i32, i32, i32)")
        current = fresh("s")
        lines.append(f" ^{label}_done({current}: {state}):")

    if slab_slot is not None:
        # Indexed writes preserve an initialized footprint under the buffer
        # contract. Establish it once before any counted prefix traversal.
        zero = constant(0)
        def initialize(index, unused):
            for word in range(8):
                put_word(zero, word * 4, slab_slot, index if ragged_rows > 1 else None)
        repeat(ragged_rows, zero, zero, 8, 0, initialize)

    if row_slot is not None:
        zero = constant(0)

        def initialize_rows(index, unused):
            for word in range(8):
                put_word(zero, word * 4, row_slot, index if row_beats > 1 else None)

        repeat(row_beats, zero, zero, 8, 0, initialize_rows)

    for segment in segments:
        source_base = input_addresses[segment["input"]] + segment["source_offset"]
        destination_base = output_address + segment["output_offset"]
        if segment["mode"] == "strided_rows":
            source_base -= segment["source_offset"] % 32
        if segment["mode"] == "scalar":
            # A dense output suffix repeats in a counted loop whenever both
            # pointers advance by DMA beats. Ragged rows may be grouped to
            # reach that alignment without interpreting any stored bits.
            counts = list(segment["counts"])
            ss, ds = segment["source_strides"], segment["output_strides"]
            repeat_count, source_step, output_step = 1, 0, 0
            for dimension, count in enumerate(counts):
                if count == 1:
                    continue
                if ss[dimension] >= 0:
                    group = 32 // gcd(ss[dimension], 32)
                    group = group * (32 // gcd(ds[dimension], 32)) // gcd(group, 32 // gcd(ds[dimension], 32))
                    if count % group == 0:
                        counts[dimension] = group
                        repeat_count = count // group
                        source_step, output_step = ss[dimension] * group, ds[dimension] * group
                break
            mapping = {}
            for coordinate in itertools.product(*(range(n) for n in counts)):
                source = source_base % 32 + sum(i * stride for i, stride in zip(coordinate, ss))
                destination = sum(i * stride for i, stride in zip(coordinate, ds))
                mapping[destination] = source
            # Negative affine maps remain compile-time addresses; the counted
            # address proof intentionally accepts only forward nonwrapping runs.
            source_origin = source_base // 32 * 32
            minimum = min(mapping.values()) // 32 * 32
            source_origin += minimum
            mapping = {destination: source - minimum for destination, source in mapping.items()}

            def scalar_transport(sp, dp):
                for output_start in range(0, len(mapping), 32):
                    members = [(i, mapping[i]) for i in range(output_start, min(output_start + 32, len(mapping)))]
                    windows = sorted({source // 32 * 32 for _, source in members})
                    if all(source == windows[0] + i - output_start for i, source in members):
                        store(load(add(sp, windows[0])), add(dp, output_start))
                        continue
                    for window_index, window in enumerate(windows):
                        value = load(add(sp, window))
                        save(value, source_slot)
                        if window_index == 0:
                            save(value, output_slot)
                        for i, source in members:
                            if source // 32 * 32 == window:
                                scalar_copy(source_slot, source - window, output_slot, i - output_start)
                    store(restore(output_slot), add(dp, output_start))

            repeat(repeat_count, constant(source_origin), constant(destination_base),
                   source_step, output_step, scalar_transport)
            continue

        def transport(sp, dp):
            if segment["mode"] == "dma":
                size = segment["block_bytes"]
                copies = segment.get("repeat", 1)
                copy_stride = segment.get("repeat_stride", 0)

                def copy(source, target, count):
                    value = load(source, count)
                    repeat(copies, source, target, 0, copy_stride,
                           lambda unused, destination: store(value, destination, count))

                if size <= 4096:
                    for start in range(0, size, 1024):
                        copy(add(sp, start), add(dp, start), min(1024, size - start))
                else:
                    count, tail = divmod(size, 1024)
                    repeat(count, sp, dp, 1024, 1024,
                           lambda source, target: copy(source, target, 1024))
                    if tail:
                        copy(add(sp, count * 1024), add(dp, count * 1024), tail)
                return
            if segment["mode"] == "ragged_xlu":
                ragged_transport(sp, dp, segment)
                return
            if segment["mode"] == "word_gather":
                word_gather(sp, dp, segment)
                return
            if segment["mode"] == "strided_rows":
                strided_rows(sp, dp, segment)
                return
            # Assemble and transpose the existing strided 32x32 raw tile.
            transposed = xlu_tile(sp, segment["source_row_bytes"])
            if segment["output_row_bytes"] == 32:
                store(transposed, dp, 1024)
            else:
                save(transposed, transpose_slot)
                for row in range(32):
                    for word in range(8):
                        scalar_copy(transpose_slot, row * 32 + word * 4, output_slot, word * 4, 4)
                    store(restore(output_slot), add(dp, row * segment["output_row_bytes"]))

        counts = segment["counts"]
        ss, ds = segment["source_strides"], segment["output_strides"]
        def affine_runs(dimension, sp, dp):
            if dimension == len(counts):
                transport(sp, dp)
                return
            if ss[dimension] >= 0 and ds[dimension] >= 0:
                repeat(counts[dimension], sp, dp, ss[dimension], ds[dimension],
                       lambda source, destination: affine_runs(dimension + 1, source, destination))
            else:
                for index in range(counts[dimension]):
                    affine_runs(dimension + 1, add(sp, index * ss[dimension]), add(dp, index * ds[dimension]))
        affine_runs(0, constant(source_base), constant(destination_base))
    lines.extend((f"  return {current} : {state}", " }", "}", ""))
    return "\n".join(lines)
