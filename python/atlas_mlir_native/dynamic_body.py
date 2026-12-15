from .virtual_quantizer import BF16, FP8, SLOT, STATE, Builder, exponent
from .vpu_image import TILE, TileReduction


def program(plan, row, *, phase=None):
    inputs, outputs = plan.ports()
    output_base = outputs[0]["address"]
    extent = sum(port["bytes"] for port in outputs)
    b = Builder()
    reduction = TileReduction(b, row)
    state = b.op("virtual_start", [], [], [STATE])
    scratch = b.slot("bf16", 512)
    exponent_slot = b.slot("fp8", 256)
    zero = b.splat(0)
    state = b.clear_exponents(state, exponent_slot, zero)
    if phase != "pack":
        state, min_mask = b.load_bf16(state, b.constant(inputs[1]["address"]), 32)
        state, max_mask = b.load_bf16(state, b.constant(inputs[2]["address"]), 32)
    width = plan.group_elements
    tiles, tail = divmod(plan.padded, TILE)
    single = tiles + int(bool(tail)) == 1
    base = b.constant(plan.base)
    output = b.constant(output_base)

    def tile_at(address, words, byte_width):
        return b.binary("add", address, b.constant(words * byte_width))

    def reduce_group(state, src):
        def reductions(state, src, lanes, minimum, maximum):
            state, tile = b.load_bf16(state, src, lanes)
            return state, *reduction.combine((minimum, maximum), tile)

        if single:
            state, tile = b.load_bf16(state, src, plan.padded)
            minimum, maximum = reduction.tile(tile)
        else:
            def reduce_tile(state, unused, pointer, minimum, maximum):
                state, minimum, maximum = reductions(state, pointer, TILE, minimum, maximum)
                return state, [tile_at(pointer, TILE, 2), minimum, maximum]

            state, (_, minimum, maximum) = b.loop("reduce", state, tiles,
                                                        [(src, "i32"), (zero, BF16), (zero, BF16)], reduce_tile)
            if tail:
                state, minimum, maximum = reductions(state, tile_at(src, tiles * TILE, 2), tail, minimum, maximum)

        state, absolute = reduction.handoff(state, scratch, (minimum, maximum), (min_mask, max_mask))
        exceptional = b.cmp("uge", absolute, b.constant(0x7f80))
        b.emit(f"cf.cond_br {exceptional}, ^scan({state} : {STATE}), ^exponent({state}, {absolute} : {STATE}, i32)")
        b.emit(f"^scan(%scan_state: {STATE}):")
        if single:
            state, finite = b.scan("scan_lane", "%scan_state", scratch, tile, width, b.constant(0))
        else:
            def scan_tile(state, unused, pointer, finite):
                state, original = b.load_bf16(state, pointer, TILE)
                state, finite = b.scan("full_lane", state, scratch, original, TILE, finite)
                return state, [tile_at(pointer, TILE, 2), finite]

            state, (_, finite) = b.loop("scan_tile", "%scan_state", tiles,
                                              [(src, "i32"), (b.constant(0), "i32")], scan_tile)
            if tail:
                state, original = b.load_bf16(state, tile_at(src, tiles * TILE, 2), tail)
                state, finite = b.scan("tail_lane", state, scratch, original, width - tiles * TILE, finite)
        b.emit(f"cf.br ^exponent({state}, {finite} : {STATE}, i32)")
        b.emit(f"^exponent(%es: {STATE}, %amax: i32):")
        return "%es", "%amax", tile if single else None

    def group(state, index, src, dst):
        if phase == "pack":
            # Each first-pass DMA record is 32 bytes. Read the adjacent pair
            # as raw words and derive the exponent only after merging them.
            offset = b.binary("shl", index, b.constant(6))
            partials = b.binary("add", b.constant(inputs[1]["address"]), offset)
            state, tile = b.load_bf16(state, partials, 32)
            state = b.save(state, scratch, tile, BF16)
            maxima = []
            for offset in (0, 32):
                state, maximum = b.op("virtual_slot_load", [state, scratch], [STATE, SLOT], [STATE, "i32"],
                                      f'kind = "lw", byte_offset = {offset} : i32')
                maxima.append(maximum)
            left, right = maxima
            maximum = b.select(right, left, b.compare("ult", left, right))
        else:
            state, maximum, tile = reduce_group(state, src)
        if phase == "maximum":
            result = maximum
        else:
            result, clamped = exponent(b, maximum, "ref")
            scale = b.binary("add", clamped, b.constant(127))
        state = b.op("virtual_slot_store", [state, exponent_slot, result, index], [STATE, SLOT, "i32", "i32"],
                     [STATE], 'kind = "sw", byte_offset = 0 : i32')

        if phase == "maximum":
            return state, [tile_at(src, plan.padded, 2), tile_at(dst, plan.padded, 1)]
        if single:
            state = b.pack(state, tile, dst, plan.padded, scale)
        else:
            def pack_tile(state, unused, src, dst):
                state, tile = b.load_bf16(state, src, TILE)
                state = b.pack(state, tile, dst, TILE, scale)
                return state, [tile_at(src, TILE, 2), tile_at(dst, TILE, 1)]

            state, _ = b.loop("pack", state, tiles, [(src, "i32"), (dst, "i32")], pack_tile)
            if tail:
                state, tile = b.load_bf16(state, tile_at(src, tiles * TILE, 2), tail)
                state = b.pack(state, tile, tile_at(dst, tiles * TILE, 1), tail, scale)
        return state, [tile_at(src, plan.padded, 2), tile_at(dst, plan.padded, 1)]

    state, _ = b.loop("group", state, plan.groups, [(base, "i32"), (output, "i32")], group)
    state, exponent_tile = b.op("virtual_restore", [state, exponent_slot], [STATE, SLOT], [STATE, FP8])
    side_output = outputs[-1]
    state = b.op("virtual_dma_store_fp8",
                 [state, exponent_tile, b.constant(side_output["address"]), b.constant(side_output["bytes"])],
                 [STATE, FP8, "i32", "i32"], [STATE])
    b.emit(f"return {state} : {STATE}")
    attrs = (f"atlas.input_dram_base = {plan.base} : i64, atlas.output_dram_base = {output_base} : i64, "
             f"atlas.output_dram_bytes = {extent} : i64")
    return f"module {{\n  func.func @activation_quantizer() -> {STATE} attributes {{{attrs}}} {{\n" + "\n".join(b.lines) + "\n  }\n}\n"
