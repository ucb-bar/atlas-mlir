"""Gather aligned NCHW rows into a bounded band of dense BF16 outputs."""

from math import prod

from .float_virtual import Builder, P, S
from .limits import functional_instruction_limit


def band_sizes(claim):
    height, width = claim["output"]
    # Initial estimate only. Every band must pass the lowered image proof.
    taps = prod(claim["kernel"])
    cost = 44 if claim["pool"] else 16 * claim["image"][1]
    band = min(height, max(1, functional_instruction_limit() // (cost * taps * width)))
    while band:
        yield band
        band //= 2


def _maximum(b, old, pixel):
    op, c = b.binary, b.constant
    nan = b.compare("ult", c(0x7f80), op("and", pixel, c(0x7fff)))
    pixel = b.select(c(0x7fc0), pixel, nan)
    # Reverse unsigned order if either word is negative, preserving the first signed zero.
    both = op("or", old, pixel)
    greater = op("xor", b.compare("ult", old, pixel), op("shr", both, c(15)))
    return b.select(pixel, old, op("and", greater, b.compare("ne", both, c(0x8000))))


def _range(size, pitch, start, extent):
    return max(0, -(start // pitch)), min(size, (extent - 1 - start) // pitch + 1)


def window_image(base, result, length, *, channels, height, width, rows, columns,
                 kernel, stride, dilation, top, left, pool):
    kh, kw = kernel
    sh, sw = stride
    dh, dw = dilation
    depth = 1 if pool else channels * kh * kw
    # A row can start fifteen halfwords into its first aligned beat.
    load_bytes = (width + 30) // 16 * 32
    if max(sh*width, sw, dh, dw) >= 1 << 32 or load_bytes > 2048 or length > 128 * 1024 or kh * kw > 256:
        raise ValueError("window exceeds one row tile or band")
    lines = ["module {", f"  func.func @windows() -> {S} attributes {{atlas.input_dram_base = {base} : i64, "
             f"atlas.input_dram_bytes = {result-base} : i64, atlas.output_dram_base = {result} : i64, "
             f"atlas.output_dram_bytes = {length} : i64}} {{",
             f'    %start = "atlas.virtual_start"() : () -> {S}']
    b = Builder(lines)
    c, op = b.constant, b.binary
    b.slot("row")
    b.slot("tile")
    words = (length + 1023) // 1024 * 256
    lines.append(f'    %band = "atlas.virtual_slot"() {{kind = "raw", words = {words} : i32, '
                 f'slot_word = -1 : i32, purpose = "scratch"}} : () -> {P}')
    b.save("tile", b.splat(0))

    def add(value, offset):
        return op("add", value, c(offset)) if offset else value

    def initialize(_, args):
        pointer, = args
        fill = c(0xff80ff80 if pool else 0)
        for i in range(16):
            b.store("band", (pointer, i), fill, 4)
        return [add(pointer, 16)]

    b.loop("init", words // 16, [c(0)], initialize)
    taps = [_range(columns, sw, k*dw-left, width) for k in range(kw)]
    breaks = sorted({x for lo, hi in taps if lo < hi for x in (lo, hi)})
    loaded = 0

    def plane(_, pointers):
        nonlocal loaded
        src, dst = pointers
        for ky in range(kh):
            offset = ky*dh - top
            lo, hi = _range(rows, sh, offset, height)
            if lo >= hi:
                continue
            loaded += (hi-lo) * channels * load_bytes

            def row(_, addresses):
                first, target = addresses
                aligned = op("shl", op("shr", first, c(4)), c(5))
                b.save("row", b.dma_load(add(aligned, base), load_bytes))
                residue = op("and", first, c(15))
                for start, stop in zip(breaks, breaks[1:]):
                    valid = [i for i, (low, high) in enumerate(taps) if low <= start < high]
                    if not valid:
                        continue
                    x = start*sw + valid[0]*dw - left

                    def column(_, offsets):
                        pixel, dest = offsets
                        if pool:
                            best = b.load("band", dest, 2)
                        for kx in valid:
                            word = b.load("row", (pixel, (kx-valid[0])*dw), 2)
                            if pool:
                                best = _maximum(b, best, word)
                            else:
                                b.store("band", (dest, ky*kw+kx), word, 2)
                        if pool:
                            b.store("band", dest, best, 2)
                        return [add(pixel, sw), add(dest, depth)]

                    seeds = [add(residue, x), add(target, start*depth)]
                    if stop-start == 1:
                        column(None, seeds)
                    else:
                        b.loop(f"cols{ky}_{start}", stop-start, seeds, column)
                return [add(first, sh*width), add(target, columns*depth)]

            b.loop(f"rows{ky}", hi-lo, [add(src, (lo*sh+offset)*width), add(dst, lo*columns*depth)], row)
        return [add(src, height*width), add(dst, rows*columns if pool else kh*kw)]

    b.loop("planes", channels, [c(0), c(0)], plane)

    def publish(_, args):
        pointer, address = args
        for i in range(32):
            b.store("tile", i, b.load("band", (pointer, i), 4), 4)
        b.dma_store(address, b.restore("tile"), 128)
        return [add(pointer, 32), add(address, 128)]

    b.loop("publish", length // 128, [c(0), c(result)], publish)
    lines.extend((f"    return {b.state} : {S}", "  }", "}", ""))
    return "\n".join(lines), loaded


def window_phase(tiles, claim, entry, band):
    from .vpu_image import compile_virtual

    selection = tiles.selection
    base = selection.geometry.input_base
    n, channels, height, width = claim["image"]
    oh, ow = claim["output"]
    kh, kw = claim["kernel"]
    pool = claim["pool"]
    groups = n * channels if pool else n
    planes = 1 if pool else channels
    row_bytes = 2 * ow * (1 if pool else planes * kh * kw)
    size = 2 * planes * height * width
    full = size // 32 * 32
    result = base + full + 64
    calls, launches, dma = [], [], 0
    for first in range(0, oh, band):
        rows = min(band, oh - first)
        length = (rows * row_bytes + 127) // 128 * 128
        options = dict(channels=planes, height=height, width=width, rows=rows, columns=ow,
                       kernel=tuple(claim["kernel"]), stride=tuple(claim["stride"]),
                       dilation=tuple(claim["dilation"]), top=claim["padding"][2] - first*claim["stride"][0],
                       left=claim["padding"][0], pool=pool)
        virtual, loaded = window_image(base, result, length, **options)

        def build(work):
            image, _, _ = compile_virtual(virtual, selection.design, selection.geometry, selection.binaries, work)
            frame = ([dict(address=base, bytes=result-base)], dict(address=result, bytes=length))
            return image, frame, True, None, work

        index, *_ = tiles.image(("windows", *options.values()), build)
        dma += loaded + length
        launches.append(index)
        calls.append(f"""
    status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
    if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, 2u);
    if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
    if (status) return status;
    if (ctx->io.read(ctx->io.context, {result}u, dst + {first*row_bytes}u, {rows*row_bytes}u)) return -2;""")
    source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  for (size_t i = 0; i < {groups}u; ++i) {{
    const uint8_t *src = (const uint8_t *)inputs[0] + i * {size}u;
    uint8_t *dst = (uint8_t *)outputs[0] + i * {oh*row_bytes}u;
    uint8_t tail[64] = {{0}};
    memcpy(tail, src + {full}u, {size-full}u);
    if (({full}u && ctx->io.write(ctx->io.context, {base}u, src, {full}u)) ||
        ctx->io.write(ctx->io.context, {base+full}u, tail, sizeof(tail))) return -2;
    int status;
{''.join(calls)}
  }}
  return 0;
}}
"""
    return source, launches * groups, dma * groups
