from dataclasses import dataclass, replace
import json
from math import prod
from pathlib import Path
import subprocess

from . import dynamic_body, vpu_image
from .families import family
from .limits import functional_instruction_limit
from .restoration_budget import instruction_bound
from .virtual_quantizer import FP8, SLOT, STATE, Builder


def align_dma(size):
    return (size + 31) // 32 * 32


def plan_for(op, literals, base=0):
    shape = op.input.type.get_shape()
    if str(op.input.type.element_type) != "bf16" or any(size <= 0 for size in shape):
        return None
    mode, scope, exponent = (literals.get(key) for key in ("mode", "reduce", "static_exp"))
    if mode == "static" and scope == "tensor" and type(exponent) is int and -127 <= exponent <= 127:
        return QuantizerImage(prod(shape), exponent, base)
    if mode == "dynamic" and scope == "head" and exponent is None:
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

    @property
    def group_elements(self):
        return self.elements // self.groups

    @property
    def padded(self):
        return align_dma(self.group_elements)

    @property
    def tiles(self):
        return -(-self.padded // vpu_image.TILE)

    @property
    def dynamic_group_instructions(self):
        return 256 + 256 * self.tiles + 30 * self.group_elements

    def batches(self):
        limit = functional_instruction_limit()
        if self.exponent is not None:
            return (self,) if 512 + 256 * self.tiles <= limit else ()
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

    def ports(self):
        input_bytes = 2 * self.padded * self.groups
        inputs = [dict(index=0, address=self.base, bytes=input_bytes, dtype="bf16", layout="flat")]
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


def virtual_program(plan):
    inputs, (codes, exponent) = plan.ports()
    src, dst = inputs[0]["address"], codes["address"]
    tiles, tail = divmod(plan.padded, vpu_image.TILE)
    b = Builder()
    state = b.op("virtual_start", [], [], [STATE])
    scale = b.constant(plan.exponent + 127)
    slot = b.slot("fp8", 256)
    state = b.clear_exponents(state, slot, b.splat(0))
    state = b.op("virtual_slot_store", [state, slot, b.constant(plan.exponent)], [STATE, SLOT, "i32"],
                 [STATE], 'kind = "sw", byte_offset = 0 : i32')

    def pack_tile(state, index, src, dst):
        state, tile = b.load_bf16(state, src, vpu_image.TILE)
        next_src = b.binary("add", src, b.constant(2 * vpu_image.TILE))
        next_dst = b.binary("add", dst, b.constant(vpu_image.TILE))
        return b.pack(state, tile, dst, vpu_image.TILE, scale), [next_src, next_dst]

    state, _ = b.loop("tiles", state, tiles, [(b.constant(src), "i32"), (b.constant(dst), "i32")],
                                        pack_tile)
    if not tiles:
        b.emit(f"cf.br ^finish({state} : {STATE})")
        b.emit(f"^finish(%finish: {STATE}):")
        state = "%finish"
    if tail:
        state, tile = b.load_bf16(state, b.constant(src + 2 * tiles * vpu_image.TILE), tail)
        state = b.pack(state, tile, b.constant(dst + tiles * vpu_image.TILE), tail, scale)
    state, result = b.op("virtual_restore", [state, slot], [STATE, SLOT], [STATE, FP8])
    state = b.op("virtual_dma_store_fp8", [state, result, b.constant(exponent["address"]), b.constant(exponent["bytes"])],
                 [STATE, FP8, "i32", "i32"], [STATE])
    b.emit(f"return {state} : {STATE}")
    attrs = (f"atlas.input_dram_base = {src} : i64, atlas.output_dram_base = {dst} : i64, "
             f"atlas.output_dram_bytes = {codes['bytes'] + exponent['bytes']} : i64")
    return f"module {{\n  func.func @activation_quantizer() -> {STATE} attributes {{{attrs}}} {{\n" + "\n".join(b.lines) + "\n  }\n}\n"


def compile_image(plan, design, geometry, binaries, out):
    if plan.exponent is None:
        if not 1 <= plan.groups <= 256:
            raise ValueError("activation quantizer can store at most 256 exponents per launch")
        source = dynamic_body.program(plan, family("atlas.quantize_act"))
    else:
        source = virtual_program(plan)
    image, _, _ = vpu_image.compile_virtual(source, design, geometry, binaries, out)
    opt, emit = (Path(binaries).resolve() / name for name in ("atlas-opt", "atlas-emit"))
    subprocess.run([opt, "--verify-atlas-timing", "machine.mlir", "-o", "/dev/null"], cwd=out, check=True)
    physical = json.loads(subprocess.check_output([emit, "--program-json", "machine.mlir"], cwd=out, text=True))
    bound = instruction_bound(source, (out / "machine.mlir").read_text(), physical)
    (out / "instruction_bound.json").write_text(json.dumps(bound, indent=2) + "\n")
    if not bound["admitted"]:
        raise ValueError("quantizer exceeds its functional instruction budget")
    inputs, outputs = plan.ports()
    (out / "quantizer.json").write_text(json.dumps(dict(inputs=inputs, outputs=outputs, elements=plan.elements,
                                                      exponent=plan.exponent, groups=plan.groups, axes=plan.axes,
                                                      dma=plan.traffic()), indent=2) + "\n")
    return image, (inputs, outputs)


def source(plan, index, entry, outputs):
    if plan.exponent is None:
        return _dynamic_source(plan, index, entry, outputs)
    input_port, = plan.ports()[0]
    codes, exponent = plan.ports()[1]
    padding = input_port["bytes"] - plan.elements * 2
    pad_write = ""
    if padding:
        pad_write = f"""
  static const uint8_t pad[{padding}] = {{0}};
  if (ctx->io.write(ctx->io.context, {input_port['address'] + plan.elements * 2}u, pad, sizeof(pad))) return -2;"""
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  if (ctx->io.write(ctx->io.context, {input_port['address']}u, inputs[0], {plan.elements * 2}u)) return -2;{pad_write}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, 3u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {codes['address']}u, outputs[{outputs[0]}], {plan.elements}u)) return -2;
  return ctx->io.read(ctx->io.context, {exponent['address']}u, outputs[{outputs[1]}], 4u) ? -2 : 0;
}}
"""


def batch_source(plan, entry, outputs, helpers, dispatches):
    calls = []
    for helper, start in dispatches:
        calls.append(f"""
  status = {helper}(context, (const void *[]){{source + {start * plan.group_elements}u}},
                    (void *[]){{[{outputs[0]}] = codes + {start * plan.group_elements}u,
                                [{outputs[1]}] = exponents + {start}u}});
  if (status) return status;""")
    return f"""
{''.join(helpers.values())}
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  const uint16_t *source = inputs[0];
  uint8_t *codes = outputs[{outputs[0]}];
  int32_t *exponents = outputs[{outputs[1]}];
  int status;
{''.join(calls)}
  return 0;
}}
"""


def _dynamic_source(plan, index, entry, outputs):
    inputs, (codes, exponent) = plan.ports()
    groups, live, stride = plan.groups, plan.group_elements, plan.padded
    padding = 2 * (stride - live)
    pad_write = ""
    if padding:
        pad_write = f"""
    static const uint8_t pad[{padding}] = {{0}};
    if (ctx->io.write(ctx->io.context, address + {2 * live}u, pad, sizeof(pad))) return -2;"""
    masks = []
    for mask, (words, port) in enumerate(zip(vpu_image.handoff_masks(), inputs[1:], strict=True)):
        values = ", ".join(f"0x{word:04x}" for word in words)
        masks.append(f"""  static const uint16_t mask_{mask}[] = {{{values}}};
  if (ctx->io.write(ctx->io.context, {port['address']}u, (const uint8_t *)mask_{mask}, sizeof(mask_{mask}))) return -2;""")
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint16_t *source = inputs[0];
  uint8_t *codes = outputs[{outputs[0]}];
  for (size_t group = 0; group < {groups}u; ++group) {{
    const uintptr_t address = {inputs[0]['address']}u + group * {2 * stride}u;
    if (ctx->io.write(ctx->io.context, address, (const uint8_t *)(source + group * {live}u), {live * 2}u)) return -2;{pad_write}
  }}
{chr(10).join(masks)}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + 2}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  for (size_t group = 0; group < {groups}u; ++group)
    if (ctx->io.read(ctx->io.context, {codes['address']}u + group * {stride}u, codes + group * {live}u, {live}u)) return -2;
  return ctx->io.read(ctx->io.context, {exponent['address']}u, outputs[{outputs[1]}], {groups * 4}u) ? -2 : 0;
}}
"""
