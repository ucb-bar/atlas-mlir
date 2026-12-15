from dataclasses import dataclass, replace
import json
from math import prod

from . import dynamic_body, vpu_image
from .device_image import prove_instruction_budget
from .families import family
from .limits import functional_instruction_limit
from .scalar_ssa import round_f32_to_bf16
from .virtual_quantizer import BF16, FP8, SLOT, STATE, Builder


def align_dma(size):
    return (size + 31) // 32 * 32


def plan_for(op, literals, base=0):
    shape = op.input.type.get_shape()
    dtype = str(op.input.type.element_type)
    if dtype not in ("bf16", "f32") or any(size <= 0 for size in shape):
        return None
    mode, scope, exponent = (literals.get(key) for key in ("mode", "reduce", "static_exp"))
    if mode == "static" and scope == "tensor" and type(exponent) is int and -127 <= exponent <= 127:
        return QuantizerImage(prod(shape), exponent, base, dtype=dtype)
    if dtype == "bf16" and mode == "dynamic" and scope == "head" and exponent is None:
        row = family("atlas.quantize_act")
        try:
            outer, width = row.group_shape(shape)
        except ValueError:
            return None
        groups = prod(outer)
        return QuantizerImage(width * groups, None, base, groups, row.axes)
    return None


@dataclass(frozen=True)
class QuantizerImage:
    elements: int
    exponent: int | None
    base: int
    groups: int = 1
    axes: str = "all"
    dtype: str = "bf16"
    phase = None

    @property
    def input_width(self):
        return 4 if self.dtype == "f32" else 2

    @property
    def tile_elements(self):
        return 2 * vpu_image.TILE // self.input_width

    @property
    def group_elements(self):
        return self.elements // self.groups

    @property
    def padded(self):
        return align_dma(self.group_elements)

    @property
    def tiles(self):
        return -(-self.padded // self.tile_elements)

    @property
    def dynamic_group_instructions(self):
        return 256 + 256 * self.tiles + 30 * self.group_elements

    def batches(self):
        limit = functional_instruction_limit()
        if self.exponent is not None:
            # Fixed-scale PACK carries only the DMA pointers and tile index.
            # Allow 64 words per iteration plus setup, tail and exit.
            # The shared image gate proves the lowered control flow.
            if self.dtype == "bf16":
                return (self,) if 512 + 64 * self.tiles <= limit else ()
            # Each FP32 lane adds one indexed load, rounding, NaN handling,
            # and an indexed store. Chunk at full tile boundaries.
            capacity = (limit - 512) // (64 + 48 * self.tile_elements)
            if capacity < 1:
                return ()
            width = capacity * self.tile_elements
            full, tail = divmod(self.elements, width)
            batches = (replace(self, elements=width),) * full
            return batches + ((replace(self, elements=tail),) if tail else ())
        # Charge setup once and reserve room for every tile and every lane of
        # the exceptional branch. Each emitted launch also needs a CFG proof.
        capacity = min(256, (limit - 512) // self.dynamic_group_instructions)
        if capacity < 1:
            return ()
        launches = -(-self.groups // capacity)
        batch_size = -(-self.groups // launches)
        full, tail = divmod(self.groups, batch_size)
        batches = (replace(self, groups=batch_size, elements=batch_size * self.group_elements),) * full
        if tail:
            batches += (replace(self, groups=tail, elements=tail * self.group_elements),)
        return batches

    def split(self):
        # Two equal full-tile halves keep the worst-case finite scan bounded
        # and let the pack image read each pair in one aligned transfer.
        if self.exponent is not None or self.dtype != "bf16" or self.group_elements % (2 * vpu_image.TILE):
            return ()
        partial = MaximumImage(self.group_elements // 2, None, self.base)
        pack = HeadPackImage(self.elements, None, self.base, self.groups, self.axes)
        limit = functional_instruction_limit()
        if (512 + partial.dynamic_group_instructions > limit or self.groups > 256
                or 512 + self.groups * (256 + 64 * self.tiles) > limit):
            return ()
        return partial, pack

    def ports(self):
        input_bytes = self.input_width * self.padded * self.groups
        inputs = [dict(index=0, address=self.base, bytes=input_bytes, dtype=self.dtype, layout="flat")]
        codes = self.base + input_bytes
        if self.exponent is None:
            for index in range(2):
                inputs.append(dict(index=index + 1, address=codes, bytes=64, dtype="bf16", layout="flat"))
                codes += 64
        code_bytes = self.padded * self.groups
        return inputs, (dict(index=0, address=codes, bytes=code_bytes, dtype="fp8_e4m3fn", layout="flat"),
                        dict(index=1, address=codes + code_bytes, bytes=align_dma(self.groups * 4),
                             dtype="i32", layout="flat"))

    def traffic(self):
        inputs, outputs = self.ports()
        reread = self.exponent is None and self.tiles > 1
        group_bytes = inputs[0]["bytes"] // self.groups
        return dict(load_bytes=inputs[0]["bytes"] * (1 + reread) + sum(p["bytes"] for p in inputs[1:]),
                    store_bytes=sum(p["bytes"] for p in outputs),
                    exceptional_group_load_bytes=group_bytes if reread else 0,
                    load_commands=self.tiles * self.groups * (1 + reread) + len(inputs) - 1,
                    store_commands=self.tiles * self.groups + 1,
                    exceptional_group_load_commands=self.tiles if reread else 0)


class MaximumImage(QuantizerImage):
    phase = "maximum"

    def ports(self):
        inputs, (codes, _) = super().ports()
        return inputs, (dict(codes, bytes=32, dtype="i32"),)

    def traffic(self):
        inputs, (maximum,) = self.ports()
        payload = inputs[0]["bytes"]
        return dict(load_bytes=payload + sum(p["bytes"] for p in inputs[1:]), store_bytes=maximum["bytes"],
                    load_commands=self.tiles + 2, store_commands=1,
                    exceptional_group_load_bytes=payload, exceptional_group_load_commands=self.tiles)


class HeadPackImage(QuantizerImage):
    phase = "pack"

    def ports(self):
        inputs, outputs = super().ports()
        partials = dict(inputs[1], bytes=64 * self.groups, dtype="i32")
        change = partials["bytes"] - 128
        return [inputs[0], partials], tuple(dict(p, address=p["address"] + change) for p in outputs)

    def traffic(self):
        inputs, outputs = self.ports()
        return dict(load_bytes=sum(p["bytes"] for p in inputs), store_bytes=sum(p["bytes"] for p in outputs),
                    load_commands=(self.tiles + 1) * self.groups, store_commands=self.tiles * self.groups + 1,
                    exceptional_group_load_bytes=0, exceptional_group_load_commands=0)


def virtual_program(plan):
    inputs, (codes, exponent) = plan.ports()
    src, dst = inputs[0]["address"], codes["address"]
    lanes, width = plan.tile_elements, plan.input_width
    tiles, tail = divmod(plan.padded, lanes)
    b = Builder()
    state = b.op("virtual_start", [], [], [STATE])
    scale = b.constant(plan.exponent + 127)
    slot = b.slot("fp8", 256)
    state = b.clear_exponents(state, slot, b.splat(0))
    state = b.op("virtual_slot_store", [state, slot, b.constant(plan.exponent)], [STATE, SLOT, "i32"],
                 [STATE], 'kind = "sw", byte_offset = 0 : i32')
    if plan.dtype == "f32":
        raw_slot = b.slot("bf16", 512)
        rounded_slot = b.slot("bf16", 512)
        state = b.save(state, rounded_slot, b.splat(0), BF16)

    def load(state, src, count, label):
        state, tile = b.load_bf16(state, src, width * count // 2)
        if plan.dtype == "f32":
            state = b.save(state, raw_slot, tile, BF16)

            def convert(state, index):
                state, word = b.op("virtual_slot_load", [state, raw_slot, index], [STATE, SLOT, "i32"],
                                   [STATE, "i32"], 'kind = "lw", byte_offset = 0 : i32')
                magnitude = b.binary("and", word, b.constant(0x7fffffff))
                nan = b.compare("ult", b.constant(0x7f800000), magnitude)
                rounded = b.select(b.constant(0x7fc0), round_f32_to_bf16(b, word), nan)
                state = b.op("virtual_slot_store", [state, rounded_slot, rounded, index],
                             [STATE, SLOT, "i32", "i32"], [STATE], 'kind = "sh", byte_offset = 0 : i32')
                return state, []

            state, _ = b.loop(label, state, count, [], convert)
            state, tile = b.op("virtual_restore", [state, rounded_slot], [STATE, SLOT], [STATE, BF16])
        return state, tile

    def pack_tile(state, index, src, dst):
        state, tile = load(state, src, lanes, "convert")
        next_src = b.binary("add", src, b.constant(width * lanes))
        next_dst = b.binary("add", dst, b.constant(lanes))
        return b.pack(state, tile, dst, lanes, scale), [next_src, next_dst]

    state, _ = b.loop("tiles", state, tiles, [(b.constant(src), "i32"), (b.constant(dst), "i32")],
                                        pack_tile)
    if not tiles:
        b.emit(f"cf.br ^finish({state} : {STATE})")
        b.emit(f"^finish(%finish: {STATE}):")
        state = "%finish"
    if tail:
        state, tile = load(state, b.constant(src + width * tiles * lanes), tail, "convert_tail")
        state = b.pack(state, tile, b.constant(dst + tiles * lanes), tail, scale)
    state, result = b.op("virtual_restore", [state, slot], [STATE, SLOT], [STATE, FP8])
    state = b.op("virtual_dma_store_fp8", [state, result, b.constant(exponent["address"]), b.constant(exponent["bytes"])],
                 [STATE, FP8, "i32", "i32"], [STATE])
    b.emit(f"return {state} : {STATE}")
    attrs = (f"atlas.input_dram_base = {src} : i64, atlas.output_dram_base = {dst} : i64, "
             f"atlas.output_dram_bytes = {codes['bytes'] + exponent['bytes']} : i64")
    return f"module {{\n  func.func @activation_quantizer() -> {STATE} attributes {{{attrs}}} {{\n" + "\n".join(b.lines) + "\n  }\n}\n"


def compile_image(plan, design, geometry, binaries, out):
    image, ports = lower_image(plan, design, geometry, binaries, out)
    prove_instruction_budget(out, binaries)
    return image, ports


def lower_image(plan, design, geometry, binaries, out):
    if plan.exponent is None:
        if not 1 <= plan.groups <= 256:
            raise ValueError("activation quantizer can store at most 256 exponents per launch")
        source = dynamic_body.program(plan, family("atlas.quantize_act"), phase=plan.phase)
    else:
        source = virtual_program(plan)
    image, _, _ = vpu_image.compile_virtual(source, design, geometry, binaries, out)
    inputs, outputs = plan.ports()
    (out / "quantizer.json").write_text(json.dumps(dict(inputs=inputs, outputs=outputs, elements=plan.elements,
                                                      exponent=plan.exponent, groups=plan.groups, axes=plan.axes,
                                                      dma=plan.traffic()), indent=2) + "\n")
    return image, (inputs, outputs)


def view_run(shape, strides):
    """Length of the contiguous suffix in a flat, logical upload."""
    span = 1
    for size, stride in reversed(tuple(zip(shape, strides, strict=True))):
        if size > 1 and stride != span:
            break
        span *= size
    return span


def _write_input(address, count, start, mapping, indent):
    """Stage a forwarded BF16 view in whole contiguous runs of its logical order."""
    shape, strides = mapping
    run = view_run(shape, strides)
    if count % run:
        raise ValueError("quantizer input does not consist of whole contiguous runs")
    offset = " + ".join(
        f"(flat / {prod(shape[axis + 1:])}u % {size}u) * {stride}u"
        for axis, (size, stride) in enumerate(zip(shape, strides, strict=True))
        if size > 1 and stride
    ) or "0"
    return f"""{indent}for (size_t i = 0; i < {count}u; i += {run}u) {{
{indent}  const size_t flat = ({start}) + i;
{indent}  (void)flat;
{indent}  if (ctx->io.write(ctx->io.context, {address} + i * 2u,
{indent}                    (const uint8_t *)(source + {offset}), {run * 2}u)) return -2;
{indent}}}"""


def source(plan, index, entry, outputs, mapping=None, first=0):
    if plan.exponent is None:
        return _dynamic_source(plan, index, entry, outputs, mapping, first)
    input_port, = plan.ports()[0]
    codes, exponent = plan.ports()[1]
    live_bytes = plan.elements * plan.input_width
    padding = input_port["bytes"] - live_bytes
    if mapping is None:
        write = (f"  if (ctx->io.write(ctx->io.context, {input_port['address']}u, inputs[0], {live_bytes}u)) "
                 "return -2;")
    else:
        write = "  const uint16_t *source = inputs[0];\n" + _write_input(
            f"{input_port['address']}u", plan.elements, f"{first}u", mapping, "  ")
    pad_write = ""
    if padding:
        pad_write = f"""
  static const uint8_t pad[{padding}] = {{0}};
  if (ctx->io.write(ctx->io.context, {input_port['address'] + live_bytes}u, pad, sizeof(pad))) return -2;"""
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
{write}{pad_write}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, 3u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {codes['address']}u, outputs[{outputs[0]}], {plan.elements}u)) return -2;
  return ctx->io.read(ctx->io.context, {exponent['address']}u, outputs[{outputs[1]}], 4u) ? -2 : 0;
}}
"""


def batch_source(plan, entry, outputs, helpers, dispatches, mapped=False):
    calls = []
    for helper, start in dispatches:
        exponent_start = start // plan.group_elements if plan.exponent is None else 0
        input_offset = 0 if mapped else start * plan.input_width
        calls.append(f"""
  status = {helper}(context, (const void *[]){{source + {input_offset}u}},
                    (void *[]){{[{outputs[0]}] = codes + {start}u,
                                [{outputs[1]}] = exponents + {exponent_start}u}});
  if (status) return status;""")
    return f"""
{''.join(helpers.values())}
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  const uint8_t *source = inputs[0];
  uint8_t *codes = outputs[{outputs[0]}];
  int32_t *exponents = outputs[{outputs[1]}];
  int status;
{''.join(calls)}
  return 0;
}}
"""


def split_source(partial, pack, indices, entry, outputs):
    reduction_inputs, (maximum,) = partial.ports()
    inputs, (codes, exponent) = pack.ports()
    source_port, partials = inputs
    first, second = indices
    masks = _mask_writes(reduction_inputs[1:])
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *source = inputs[0];
  uint8_t maximum[{maximum['bytes']}];
{masks}
  for (size_t chunk = 0; chunk < {2 * pack.groups}u; ++chunk) {{
    if (ctx->io.write(ctx->io.context, {reduction_inputs[0]['address']}u,
                      source + chunk * {reduction_inputs[0]['bytes']}u, {reduction_inputs[0]['bytes']}u)) return -2;
    int status = atlas_host_ensure_loaded(ctx->host, tile_image_{first}, sizeof(tile_image_{first}) / sizeof(uint32_t));
    if (!status) status = atlas_host_start(ctx->host, tile_buffers_{first}, {len(reduction_inputs) + 1}u);
    if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
    if (status) return status;
    if (ctx->io.read(ctx->io.context, {maximum['address']}u, maximum, sizeof(maximum)) ||
        ctx->io.write(ctx->io.context, {partials['address']}u + chunk * sizeof(maximum), maximum, sizeof(maximum))) return -2;
  }}
  if (ctx->io.write(ctx->io.context, {source_port['address']}u, source, {source_port['bytes']}u)) return -2;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{second}, sizeof(tile_image_{second}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{second}, {len(inputs) + 2}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {codes['address']}u, outputs[{outputs[0]}], {codes['bytes']}u)) return -2;
  return ctx->io.read(ctx->io.context, {exponent['address']}u, outputs[{outputs[1]}], {pack.groups * 4}u) ? -2 : 0;
}}
"""


def _mask_writes(ports):
    masks = []
    for mask, (words, port) in enumerate(zip(vpu_image.handoff_masks(), ports, strict=True)):
        values = ", ".join(f"0x{word:04x}" for word in words)
        masks.append(f"""  static const uint16_t mask_{mask}[] = {{{values}}};
  if (ctx->io.write(ctx->io.context, {port['address']}u, (const uint8_t *)mask_{mask}, sizeof(mask_{mask}))) return -2;""")
    return "\n".join(masks)


def _dynamic_source(plan, index, entry, outputs, mapping, first):
    inputs, (codes, exponent) = plan.ports()
    groups, live, stride = plan.groups, plan.group_elements, plan.padded
    if mapping is None:
        write = (f"    if (ctx->io.write(ctx->io.context, address, (const uint8_t *)(source + group * {live}u), "
                 f"{live * 2}u)) return -2;")
    else:
        write = _write_input("address", live, f"{first}u + group * {live}u", mapping, "    ")
    padding = 2 * (stride - live)
    pad_write = ""
    if padding:
        pad_write = f"""
    static const uint8_t pad[{padding}] = {{0}};
    if (ctx->io.write(ctx->io.context, address + {2 * live}u, pad, sizeof(pad))) return -2;"""
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint16_t *source = inputs[0];
  uint8_t *codes = outputs[{outputs[0]}];
  for (size_t group = 0; group < {groups}u; ++group) {{
    const uintptr_t address = {inputs[0]['address']}u + group * {2 * stride}u;
{write}{pad_write}
  }}
{_mask_writes(inputs[1:])}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + 2}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  for (size_t group = 0; group < {groups}u; ++group)
    if (ctx->io.read(ctx->io.context, {codes['address']}u + group * {stride}u, codes + group * {live}u, {live}u)) return -2;
  return ctx->io.read(ctx->io.context, {exponent['address']}u, outputs[{outputs[1]}], {groups * 4}u) ? -2 : 0;
}}
"""
