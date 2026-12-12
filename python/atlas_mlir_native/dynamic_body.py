from .virtual_quantizer import BF16, FP8, SLOT, STATE, Builder, exponent
from .vpu_image import TILE, TileReduction


def program(plan, row):
    inputs, (codes, exponents) = plan.ports()
    extent = codes["bytes"] + exponents["bytes"]
    b = Builder()
    reduction = TileReduction(b, row)
    state = b.op("virtual_start", [], [], [STATE])
    scratch = b.slot("bf16", 512)
    exponent_slot = b.slot("fp8", 256)
    zero = b.splat(0)
    state = b.clear_exponents(state, exponent_slot, zero)
    state, min_mask = b.load_bf16(state, b.constant(inputs[1]["address"]), 32)
    state, max_mask = b.load_bf16(state, b.constant(inputs[2]["address"]), 32)
    width = plan.group_elements
    tiles, tail = divmod(plan.padded, TILE)
    single = tiles + int(bool(tail)) == 1
    base = b.constant(plan.base)
    output = b.constant(codes["address"])

    def group(state, index, src, dst):
        def addresses(src, dst):
            return [(src, "i32"), (dst, "i32")]

        def next_tile(src, dst):
            return [b.binary("add", src, b.constant(2 * TILE)), b.binary("add", dst, b.constant(TILE))]

        def tile_at(address, words, byte_width):
            return b.binary("add", address, b.constant(words * byte_width))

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
        power, clamped = exponent(b, "%amax", "ref")
        scale = b.binary("add", clamped, b.constant(127))
        state = b.op("virtual_slot_store", ["%es", exponent_slot, power, index], [STATE, SLOT, "i32", "i32"],
                     [STATE], 'kind = "sw", byte_offset = 0 : i32')

        if single:
            state = b.pack(state, tile, dst, plan.padded, scale)
        else:
            def pack_tile(state, unused, src, dst):
                state, tile = b.load_bf16(state, src, TILE)
                return b.pack(state, tile, dst, TILE, scale), next_tile(src, dst)

            state, _ = b.loop("pack", state, tiles, addresses(src, dst), pack_tile)
            if tail:
                state, tile = b.load_bf16(state, tile_at(src, tiles * TILE, 2), tail)
                state = b.pack(state, tile, tile_at(dst, tiles * TILE, 1), tail, scale)
        return state, [tile_at(src, plan.padded, 2), tile_at(dst, plan.padded, 1)]

    state, _ = b.loop("group", state, plan.groups, [(base, "i32"), (output, "i32")], group)
    state, exponent_tile = b.op("virtual_restore", [state, exponent_slot], [STATE, SLOT], [STATE, FP8])
    state = b.op("virtual_dma_store_fp8",
                 [state, exponent_tile, b.constant(exponents["address"]), b.constant(exponents["bytes"])],
                 [STATE, FP8, "i32", "i32"], [STATE])
    b.emit(f"return {state} : {STATE}")
    attrs = (f"atlas.input_dram_base = {plan.base} : i64, atlas.output_dram_base = {codes['address']} : i64, "
             f"atlas.output_dram_bytes = {extent} : i64")
    return f"module {{\n  func.func @activation_quantizer() -> {STATE} attributes {{{attrs}}} {{\n" + "\n".join(b.lines) + "\n  }\n}\n"
