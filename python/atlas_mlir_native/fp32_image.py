"""IEEE FP32 pointwise images using Atlas scalar integer instructions."""

from . import vpu_image
from .device_image import prove_instruction_budget
from .float_virtual import Builder, S, narrow_bf16, signed_integer_to_f32, widen_bf16

SIGN = 0x80000000
MAGNITUDE = 0x7FFFFFFF
INFINITY = 0x7F800000
HIDDEN = 0x00800000


def add(builder, left, right):
    """Return an FP32 sum and an invalid-input bit.

    The aligned significands have three low bits for guard, round and sticky.
    Cancellation requiring more than one left shift only occurs with exponent
    gaps zero or one, for which the alignment retained every input bit.
    """
    op, cmp, choose, c = builder.binary, builder.compare, builder.select, builder.constant

    def imm(kind, value, bits):
        return op(kind, value, c(bits))

    left_abs = imm("and", left, MAGNITUDE)
    right_abs = imm("and", right, MAGNITUDE)
    swap = cmp("ult", left_abs, right_abs)
    large = choose(right_abs, left_abs, swap)
    small = choose(left_abs, right_abs, swap)
    sign = imm("and", choose(right, left, swap), SIGN)
    opposite = imm("shr", op("xor", left, right), 31)
    inf = c(INFINITY)
    large_inf = cmp("eq", large, inf)
    bad = op("or", cmp("ult", inf, large),
             op("and", opposite, op("and", large_inf, cmp("eq", small, inf))))

    large_exp = imm("shr", large, 23)
    small_exp = imm("shr", small, 23)
    exponent = op("add", large_exp, cmp("eq", large_exp, c(0)))
    other_exp = op("add", small_exp, cmp("eq", small_exp, c(0)))
    gap = op("sub", exponent, other_exp)
    gap = choose(gap, c(27), cmp("ult", gap, c(27)))
    large = imm("shl", op("or", imm("and", large, HIDDEN - 1),
                          imm("shl", cmp("ne", large_exp, c(0)), 23)), 3)
    small = imm("shl", op("or", imm("and", small, HIDDEN - 1),
                          imm("shl", cmp("ne", small_exp, c(0)), 23)), 3)
    shifted = op("shr", small, gap)
    sticky = cmp("ne", op("shl", shifted, gap), small)
    small = op("or", shifted, sticky)
    value = choose(op("sub", large, small), op("add", large, small), opposite)
    carry = imm("shr", value, 27)
    value = choose(op("or", imm("shr", value, 1), imm("and", value, 1)), value, carry)
    exponent = op("add", exponent, carry)
    sign = choose(op("and", left, right), sign, cmp("eq", value, c(0)))
    sign = imm("and", sign, SIGN)
    # Count leading zeros with five bounded steps. The exponent stops at one
    # so subnormals retain their original spacing through rounding.
    for bits in (16, 8, 4, 2, 1):
        shift = op("and", cmp("ult", value, c((HIDDEN << 3) >> (bits - 1))),
                   cmp("ult", c(bits), exponent))
        delta = imm("shl", shift, bits.bit_length() - 1) if bits > 1 else shift
        value = op("shl", value, delta)
        exponent = op("sub", exponent, delta)
    result = round_pack(builder, value, exponent)
    return op("or", choose(inf, result, large_inf), sign), bad


def multiply(builder, left, right):
    """Multiply full significands into two words before one FP32 rounding."""
    op, cmp, choose, c = builder.binary, builder.compare, builder.select, builder.constant

    def imm(kind, value, bits):
        return op(kind, value, c(bits))

    def unpack(word):
        exponent = imm("shr", word, 23)
        normal = cmp("ne", exponent, c(0))
        exponent = op("add", exponent, op("xor", normal, c(1)))
        significand = op("or", imm("and", word, HIDDEN - 1), imm("shl", normal, 23))
        for bits in (16, 8, 4, 2, 1):
            room = cmp("ult", significand, c(HIDDEN >> (bits - 1)))
            delta = imm("shl", room, bits.bit_length() - 1) if bits > 1 else room
            significand = op("shl", significand, delta)
            exponent = op("sub", exponent, delta)
        return significand, exponent

    sign = imm("and", op("xor", left, right), SIGN)
    left = imm("and", left, MAGNITUDE)
    right = imm("and", right, MAGNITUDE)
    inf = c(INFINITY)
    any_zero = op("or", cmp("eq", left, c(0)), cmp("eq", right, c(0)))
    any_inf = op("or", cmp("eq", left, inf), cmp("eq", right, inf))
    bad = op("or", op("or", cmp("ult", inf, left), cmp("ult", inf, right)),
             op("and", any_inf, any_zero))
    a, x = unpack(left)
    b, y = unpack(right)

    def step(index, words):
        high, low, multiplier = words
        high = op("or", imm("shl", high, 1), imm("shr", low, 31))
        low = imm("shl", low, 1)
        selected = op("sub", c(0), imm("shr", multiplier, 31))
        total = op("add", low, op("and", a, selected))
        return [op("add", high, cmp("ult", total, low)), total, imm("shl", multiplier, 1)]

    high, low, _ = builder.loop("significand_product", 24, [c(0), c(0), imm("shl", b, 8)], step)
    carry = imm("and", imm("shr", high, 15), 1)
    shift = op("or", c(20), carry)
    shifted_low = op("shr", low, shift)
    value = op("or", op("shl", high, imm("and", op("sub", c(32), shift), 31)), shifted_low)
    value = op("or", value, cmp("ne", op("shl", shifted_low, shift), low))
    # Bias the temporary exponent by an extra 256 to compare it unsigned.
    biased = op("add", op("add", x, y), op("add", c(256 - 127), carry))
    tiny = cmp("ult", biased, c(257))
    shift = choose(op("sub", c(257), biased), c(0), tiny)
    shift = imm("and", choose(shift, c(27), cmp("ult", shift, c(27))), 31)
    shifted = op("shr", value, shift)
    value = op("or", shifted, cmp("ne", op("shl", shifted, shift), value))
    exponent = choose(c(1), op("sub", biased, c(256)), tiny)
    packed = round_pack(builder, value, exponent)
    packed = choose(c(0), packed, any_zero)
    return op("or", choose(inf, packed, any_inf), sign), bad


def round_pack(builder, value, exponent):
    """Round an extended significand once, ties to even, and encode its exponent."""
    op, cmp, choose, c = builder.binary, builder.compare, builder.select, builder.constant
    # Adding three plus the retained low bit implements ties to even.
    significand = op("shr", value, c(3))
    increment = op("add", c(3), op("and", significand, c(1)))
    significand = op("shr", op("add", value, increment), c(3))
    encoded = op("add", op("shl", op("sub", exponent, c(1)), c(23)), significand)
    encoded = choose(significand, encoded, cmp("ult", significand, c(HIDDEN)))
    return choose(c(INFINITY), encoded, cmp("ule", c(INFINITY), encoded))


def tile_lanes(geometry, widths):
    return geometry.result_bytes // max(4, *widths)


def ports(geometry, tiles, widths, *, narrow=False):
    lanes = tile_lanes(geometry, widths)
    base = geometry.input_base
    inputs = []
    for index, width in enumerate(widths):
        size = tiles * lanes * width
        inputs.append(dict(index=index, address=base, bytes=size,
                           dtype={2: "bf16", 4: "f32", 8: "i64"}[width], layout="dense"))
        base += size
    size = tiles * lanes * (2 if narrow else 4)
    outputs = [dict(index=0, address=base, bytes=size, dtype="bf16" if narrow else "f32", layout="dense"),
               dict(index=1, address=base + size, bytes=32, dtype="i32", layout="status")]
    return inputs, outputs


def virtual_program(row, geometry, tiles, widths, inputs, outputs, *, narrow=False):
    lanes = tile_lanes(geometry, widths)
    output_width = 2 if narrow else 4
    lines = [
        "module {",
        f'  func.func @fp32_binary() -> {S} attributes '
        f'{{atlas.input_dram_base = {inputs[0]["address"]} : i64, '
        f'atlas.input_dram_bytes = {sum(port["bytes"] for port in inputs)} : i64, '
        f'atlas.output_dram_base = {outputs[0]["address"]} : i64, '
        f'atlas.output_dram_bytes = {sum(port["bytes"] for port in outputs)} : i64}} {{',
        f'    %start = "atlas.virtual_start"() : () -> {S}',
    ]
    builder = Builder(lines)
    c, op = builder.constant, builder.binary
    zero = builder.splat(0)
    operand_slots = ("left", "right")[:len(widths)]
    for slot in (*operand_slots, "result", "status"):
        builder.slot(slot)
        builder.save(slot, zero)

    def tile_body(index, values):
        bad, *addresses = values
        for slot, address, width in zip(operand_slots, addresses[:-1], widths, strict=True):
            builder.save(slot, builder.dma_load(address, lanes * width))

        def lane_body(lane, flags):
            words = []
            for slot, width in zip(operand_slots, widths, strict=True):
                if width == 8:
                    base = op("shl", lane, c(1))
                    low = builder.load(slot, base, 4)
                    high = builder.load(slot, (base, 1), 4)
                    words.append(signed_integer_to_f32(builder, low, high))
                else:
                    value = builder.load(slot, lane, width)
                    words.append(widen_bf16(builder, value) if width == 2 else value)
            if row.fp32_binary == "sub":
                words[1] = op("xor", words[1], c(SIGN))
            if row.fp32_binary == "rotary":
                first_half = builder.compare("eq", op("and", lane, c(32)), c(0))
                words[1] = op("xor", words[1], op("shl", first_half, c(31)))
            if row.fp32_binary == "mul_one":
                # Multiplication by positive one preserves all bits except
                # the quiet bit of a signaling NaN.
                word, = words
                nan = builder.compare("ult", c(INFINITY), op("and", word, c(MAGNITUDE)))
                result = op("or", word, op("shl", nan, c(22)))
                invalid = c(0)
            elif row.fp32_binary == "integral_exp2":
                # The significand of 2**exponent is exactly one. Biased
                # exponents 1..254 give normal FP32 words with zero fraction.
                exponent, = words
                biased = op("add", exponent, c(127))
                result = op("shl", biased, c(23))
                invalid = builder.compare("ule", c(254), op("sub", biased, c(1)))
            else:
                arithmetic = multiply if row.fp32_binary == "mul" else add
                result, invalid = arithmetic(builder, *words)
            if narrow:
                result = narrow_bf16(builder, result, canonical_nan=True)
            builder.store("result", lane, result, output_width)
            return [op("or", flags[0], invalid)]

        bad, = builder.loop("lane", lanes, [bad], lane_body)
        builder.dma_store(addresses[-1], builder.restore("result"), lanes * output_width)
        return [bad, *(op("add", address, c(lanes * width))
                       for address, width in zip(addresses, (*widths, output_width), strict=True))]

    initial = [c(0), *(c(port["address"]) for port in (*inputs, outputs[0]))]
    bad, *_ = builder.loop("tile", tiles, initial, tile_body)
    builder.store("status", 0, bad, 4)
    builder.dma_store(c(outputs[1]["address"]), builder.restore("status"), 32)
    lines.extend((f"    return {builder.state} : {S}", "  }", "}"))
    return "\n".join(lines) + "\n"


def lower_image(row, geometry, tiles, widths, design, binaries, out, *, narrow=False):
    inputs, outputs = ports(geometry, tiles, widths, narrow=narrow)
    source = virtual_program(row, geometry, tiles, widths, inputs, outputs, narrow=narrow)
    image, _, _ = vpu_image.compile_virtual(source, design, geometry, binaries, out)
    return image, (inputs, outputs)


def compile_image(row, geometry, tiles, widths, design, binaries, out, *, narrow=False):
    image = lower_image(row, geometry, tiles, widths, design, binaries, out, narrow=narrow)
    prove_instruction_budget(out, binaries)
    return image
