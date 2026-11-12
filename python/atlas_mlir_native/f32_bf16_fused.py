"""Single-pass exact f32 -> bf16 RNE conversion with buffered publication.

The selected VPU has BF16 lane arithmetic only (no integer, bitwise or lane
compaction operations), so bit-exact round-to-nearest-even over every f32
encoding stays on the scalar datapath. This route keeps the existing
arithmetic and admission bit-for-bit:

* result = (x + 0x7fff + ((x >> 16) & 1)) >> 16 for every non-NaN encoding
  (signed zeros, subnormals, infinities and finite overflow to infinity are
  ordinary encodings of that formula);
* any NaN (|x| > 0x7f800000) refuses the launch: status is nonzero and no
  output byte is written.

It removes the separate preflight pass: each input tile is loaded once and
validated and converted in the same lane loop, four elements per iteration
with one packed 32-bit store per pair. A static dispatch copies each staged
tile into its private VMEM output slot; tiles are published by DMA only after
the whole domain has been admitted, again through a counted loop with a
static restore dispatch. Lane-loop and publication code is shared by all tiles.
"""
from __future__ import annotations

from .binding import DRAM_BASE
from .float_virtual import Builder, P, S, T

ROUTE = "fused-scan-scalar-pairs"
# Per-tile output slots (2 KiB each) must fit beside the input staging and
# status slots in the 61440-word compiler frame.
MAX_TILES = 96
# Element pairs per lane-loop iteration (tile lanes are multiples of 32).
UNROLL = 2


def virtual_program(p):
    if p.op != "f32_to_bf16" or len(p.operands) != 1 or p.width != 4 or p.output_width != 2:
        raise ValueError("fused conversion route is f32_to_bf16 only")
    lanes = p.tile_lanes
    tiles = p.input_bytes // (lanes * p.width)
    if lanes % (2 * UNROLL) or not 1 <= tiles <= MAX_TILES:
        raise ValueError("fused conversion needs tile lanes divisible by four and at most 96 tiles")
    lines = ['module {',
             f'  func.func @exact_float() -> {S} attributes {{atlas.input_dram_base = {DRAM_BASE} : i64, '
             f'atlas.input_dram_bytes = {p.input_bytes} : i64, atlas.output_dram_base = {p.output_address} : i64, '
             f'atlas.output_dram_bytes = {p.output_bytes + 32} : i64}} {{',
             f'    %start = "atlas.virtual_start"() : () -> {S}']
    b = Builder(lines)
    c, op, cmp = b.constant, b.binary, b.compare
    slots = ['left', 'stage', 'status', *(f'out{t}' for t in range(tiles))]
    for slot in slots:
        b.slot(slot)
    zero = b.splat(0)
    for slot in slots:
        b.save(slot, zero)
    # Loop-carried constants stay in registers instead of being rebuilt with
    # LUI/ADDI every iteration. NaN <=> (x << 1) >u 0xff000000.
    rounding, nan_limit = c(32767), c(0xff000000)

    def convert(x, rounding):
        odd = op('and', op('shr', x, c(16)), c(1))
        return op('shr', op('add', x, op('add', odd, rounding)), c(16))

    def tile_body(tile_index, acc):
        flag, pointer, rounding, nan_limit = acc
        b.save('left', b.dma_load(pointer, lanes * p.width))

        def pairs(index, acc):
            flag, rounding, nan_limit = acc
            for u in range(UNROLL):
                pair = op('add', op('shl', index, c(UNROLL.bit_length() - 1)), c(u)) if UNROLL > 1 else index
                word = op('shl', pair, c(1))
                values = []
                for offset in (0, 4):
                    state, value = b.names(2)
                    lines.append(f'    {state}, {value} = "atlas.virtual_slot_load"({b.state},%left,{word}) '
                                 f'{{kind = "lw", byte_offset = {offset} : i32}} : ({S},{P},i32) -> ({S},i32)')
                    b.state = state
                    values.append(value)
                first, second = values
                nan = op('or', cmp('ult', nan_limit, op('shl', first, c(1))),
                         cmp('ult', nan_limit, op('shl', second, c(1))))
                flag = op('or', flag, nan)
                packed = op('or', convert(first, rounding), op('shl', convert(second, rounding), c(16)))
                b.state = b.value(f'"atlas.virtual_slot_store"({b.state},%stage,{packed},{pair}) '
                                  f'{{kind = "sw", byte_offset = 0 : i32}} : ({S},{P},i32,i32) -> {S}')
            return [flag, rounding, nan_limit]

        flag, rounding, nan_limit = b.loop('pair', lanes // (2 * UNROLL), [flag, rounding, nan_limit], pairs)
        # Static dispatch: copy the staged tile into its private output slot.
        for t in range(tiles - 1):
            test = b.value(f'arith.cmpi eq, {tile_index}, {c(t)} : i32')
            other = f'^keep_test{t + 1}' if t + 1 < tiles - 1 else f'^keep{tiles - 1}'
            lines.append(f'    cf.cond_br {test}, ^keep{t}({b.state} : {S}), {other}({b.state} : {S})')
            if t + 1 < tiles - 1:
                lines.append(f'  ^keep_test{t + 1}(%keep_test{t + 1}_state: {S}):')
                b.state = f'%keep_test{t + 1}_state'
        for t in range(tiles):
            if tiles > 1:
                lines.append(f'  ^keep{t}(%keep{t}_state: {S}):')
                b.state = f'%keep{t}_state'
            b.state = b.value(f'"atlas.virtual_slot_copy"({b.state},%stage,%out{t}) : ({S},{P},{P}) -> {S}')
            if tiles > 1:
                lines.append(f'    cf.br ^kept({b.state} : {S})')
        if tiles > 1:
            lines.append(f'  ^kept(%kept_state: {S}):')
            b.state = '%kept_state'
        return [flag, op('add', pointer, c(lanes * p.width)), rounding, nan_limit]

    bad, _, _, _ = b.loop('tile', tiles, [c(0), c(DRAM_BASE), rounding, nan_limit], tile_body)
    accepted = b.value(f'arith.cmpi eq, {bad}, {c(0)} : i32')
    lines.append(f'    cf.cond_br {accepted}, ^publish({b.state} : {S}), ^done({b.state},{bad} : {S},i32)')
    lines.append(f'  ^publish(%publish_state: {S}):')
    b.state = '%publish_state'
    def publish(tile_index, acc):
        pointer, = acc
        if tiles == 1:
            tile = b.restore('out0')
        else:
            for t in range(tiles - 1):
                test = b.value(f'arith.cmpi eq, {tile_index}, {c(t)} : i32')
                other = f'^send_test{t + 1}' if t + 1 < tiles - 1 else f'^send{tiles - 1}'
                lines.append(f'    cf.cond_br {test}, ^send{t}({b.state} : {S}), {other}({b.state} : {S})')
                if t + 1 < tiles - 1:
                    lines.append(f'  ^send_test{t + 1}(%send_test{t + 1}_state: {S}):')
                    b.state = f'%send_test{t + 1}_state'
            for t in range(tiles):
                lines.append(f'  ^send{t}(%send{t}_state: {S}):')
                b.state = f'%send{t}_state'
                value = b.restore(f'out{t}')
                lines.append(f'    cf.br ^sent({b.state},{value} : {S},{T})')
            lines.append(f'  ^sent(%sent_state: {S}, %sent_tile: {T}):')
            b.state, tile = '%sent_state', '%sent_tile'
        b.dma_store(pointer, tile, lanes * p.output_width)
        return [op('add', pointer, c(lanes * p.output_width))]

    b.loop('publish_tile', tiles, [c(p.output_address)], publish)
    lines.append(f'    cf.br ^done({b.state},{bad} : {S},i32)')
    lines.append(f'  ^done(%done_state: {S},%status_code: i32):')
    b.state = '%done_state'
    b.store('status', c(0), '%status_code', 4)
    b.dma_store(c(p.status_address), b.restore('status'), 32)
    lines.extend((f'    return {b.state} : {S}', '  }', '}'))
    return '\n'.join(lines) + '\n'


PAIRED_ROUTE = "two-pass-scalar-pairs"


def virtual_program_two_pass(p):
    """Same admission and arithmetic as the scalar route with constant code size.

    Pass one scans every tile for NaNs; only an admitted domain reaches pass
    two, which converts and stores each tile directly (no output write on
    refusal). Both lane loops handle four elements per iteration, the
    conversion stores one packed word per pair, and the large constants are
    loop-carried registers.
    """
    if p.op != "f32_to_bf16" or len(p.operands) != 1 or p.width != 4 or p.output_width != 2:
        raise ValueError("paired conversion route is f32_to_bf16 only")
    lanes = p.tile_lanes
    tiles = p.input_bytes // (lanes * p.width)
    if lanes % (2 * UNROLL) or tiles < 1:
        raise ValueError("paired conversion needs tile lanes divisible by four")
    lines = ['module {',
             f'  func.func @exact_float() -> {S} attributes {{atlas.input_dram_base = {DRAM_BASE} : i64, '
             f'atlas.input_dram_bytes = {p.input_bytes} : i64, atlas.output_dram_base = {p.output_address} : i64, '
             f'atlas.output_dram_bytes = {p.output_bytes + 32} : i64}} {{',
             f'    %start = "atlas.virtual_start"() : () -> {S}']
    b = Builder(lines)
    c, op, cmp = b.constant, b.binary, b.compare
    for slot in ('left', 'result', 'status'):
        b.slot(slot)
    zero = b.splat(0)
    for slot in ('left', 'result', 'status'):
        b.save(slot, zero)

    def lane_pairs(index, u):
        pair = op('add', op('shl', index, c(UNROLL.bit_length() - 1)), c(u)) if UNROLL > 1 else index
        word = op('shl', pair, c(1))
        values = []
        for offset in (0, 4):
            state, value = b.names(2)
            lines.append(f'    {state}, {value} = "atlas.virtual_slot_load"({b.state},%left,{word}) '
                         f'{{kind = "lw", byte_offset = {offset} : i32}} : ({S},{P},i32) -> ({S},i32)')
            b.state = state
            values.append(value)
        return pair, values

    def scan_tile(tile_index, acc):
        flag, pointer, nan_limit = acc
        b.save('left', b.dma_load(pointer, lanes * p.width))

        def scan(index, acc):
            flag, nan_limit = acc
            for u in range(UNROLL):
                _, (first, second) = lane_pairs(index, u)
                flag = op('or', flag, op('or', cmp('ult', nan_limit, op('shl', first, c(1))),
                                         cmp('ult', nan_limit, op('shl', second, c(1)))))
            return [flag, nan_limit]

        flag, nan_limit = b.loop('scan_lane', lanes // (2 * UNROLL), [flag, nan_limit], scan)
        return [flag, op('add', pointer, c(lanes * p.width)), nan_limit]

    bad, _, _ = b.loop('scan_tile', tiles, [c(0), c(DRAM_BASE), c(0xff000000)], scan_tile)
    accepted = b.value(f'arith.cmpi eq, {bad}, {c(0)} : i32')
    lines.append(f'    cf.cond_br {accepted}, ^convert({b.state} : {S}), ^done({b.state},{bad} : {S},i32)')
    lines.append(f'  ^convert(%convert_state: {S}):')
    b.state = '%convert_state'

    def convert_tile(tile_index, acc):
        source, target, rounding = acc
        b.save('left', b.dma_load(source, lanes * p.width))

        def convert(index, acc):
            rounding, = acc
            for u in range(UNROLL):
                pair, (first, second) = lane_pairs(index, u)
                def rne(x):
                    odd = op('and', op('shr', x, c(16)), c(1))
                    return op('shr', op('add', x, op('add', odd, rounding)), c(16))
                packed = op('or', rne(first), op('shl', rne(second), c(16)))
                b.state = b.value(f'"atlas.virtual_slot_store"({b.state},%result,{packed},{pair}) '
                                  f'{{kind = "sw", byte_offset = 0 : i32}} : ({S},{P},i32,i32) -> {S}')
            return [rounding]

        rounding, = b.loop('convert_lane', lanes // (2 * UNROLL), [rounding], convert)
        b.dma_store(target, b.restore('result'), lanes * p.output_width)
        return [op('add', source, c(lanes * p.width)), op('add', target, c(lanes * p.output_width)), rounding]

    b.loop('convert_tile', tiles, [c(DRAM_BASE), c(p.output_address), c(32767)], convert_tile)
    lines.append(f'    cf.br ^done({b.state},{bad} : {S},i32)')
    lines.append(f'  ^done(%done_state: {S},%status_code: i32):')
    b.state = '%done_state'
    b.store('status', c(0), '%status_code', 4)
    b.dma_store(c(p.status_address), b.restore('status'), 32)
    lines.extend((f'    return {b.state} : {S}', '  }', '}'))
    return '\n'.join(lines) + '\n'
