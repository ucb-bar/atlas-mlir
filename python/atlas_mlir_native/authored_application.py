from dataclasses import asdict
from hashlib import sha256
from struct import iter_unpack
import json
import os
import shlex
import subprocess
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from merlin.contracts import isa
from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
from merlin.compiler.semantic.target_binding import NativeCompilationError
from merlin.runtime.abi import Param
from merlin.runtime.artifact import llvm_tool, link_input
from merlin.runtime.host_phase import HostProfile
from merlin.runtime.native import rename_phase
from merlin.runtime.static import static_driver
from xdsl.dialects.math import FmaOp

from atlas_mlir.toolchain import data_root

from .authored_host import compile_region
from .authored_readout import EXPONENT_MAX, EXPONENT_MIN, check_bias, check_exponents
from .native_support import TARGET_IDENTITY
from .c_runtime import IMAGE_SECTION, program_array, runtime_headers
from .families import bind_vpu_literal, family, vpu_family
from .imem_residency import choose
from .deployment_platform import DDR_ALIGNMENT, PARAMETER_SECTION, WINDOW_SECTION
from .mixed import MixedProgram, _describe, digest
from .mixed_authored import _literals, vpu_match, vpu_operand_maps
from .soc import HOST_STACK_BYTES, SOC, deployment_ddr
from .source_ops import QConv2DOp, QuantizeActOp
from .static_quantize import emit_pack
from . import authored_quantize, exact_float_application, exact_float_device, vpu_image


def _native_object_flags(triple, ops):
    flags = ("-relocation-model=pic",)
    if not any(isinstance(child, FmaOp) for op in ops for child in op.walk()):
        return flags
    try:
        cpu_flags = [line.partition(":")[2].split()
                     for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.partition(":")[0].strip() == "flags"]
    except OSError:
        cpu_flags = []
    if not triple.startswith("x86_64-") or not cpu_flags or not all(
            {"avx", "fma"}.issubset(features) for features in cpu_flags):
        raise ValueError("native authored FMA requires verified x86-64 AVX and FMA support")
    return (*flags, "-mattr=+fma")


def _write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, bytes):
        value = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    from merlin.common.cache import write_artifact

    write_artifact(path, value)
    return digest(path)


def _dtype(value):
    typ = value.type
    return str(typ.element_type), list(typ.get_shape())


def _quantizer_contract(op):
    attrs = _literals(op)
    mode, reduction, rule, code = (attrs.get(key) for key in ("mode", "reduce", "rule", "code_dtype"))
    dtype, shape = _dtype(op.input)
    exponent = attrs.get("static_exp")
    if (rule, code) != ("ref", "uint8") or dtype not in ("bf16", "f32") or any(size <= 0 for size in shape):
        raise ValueError("the Atlas pack requires nonempty BF16 or FP32 reference FP8 operands")
    if mode == "static" and reduction == "tensor" and type(exponent) is int and -127 <= exponent <= 127:
        exponent_shape, groups = [], 1
    elif dtype == "bf16" and mode == "dynamic" and exponent is None and reduction in ("tensor", "head"):
        if reduction == "head" and len(shape) < 2:
            raise ValueError("head-wise quantization requires matrix dimensions")
        exponent_shape = shape[:-2] + [1, 1] if reduction == "head" else []
        groups = prod(exponent_shape)
    else:
        raise ValueError("unsupported Atlas host quantization granularity")
    if _dtype(op.exponent) != ("i32", exponent_shape):
        raise ValueError("quantizer exponent shape disagrees with its reduction")
    return exponent, groups


def _linear_contract(adapter, quantizer, linear):
    q, l = _literals(quantizer), _literals(linear)
    fixed, _ = _quantizer_contract(quantizer)
    if q["reduce"] != "tensor":
        raise ValueError("the bound linear requires one tensor exponent")
    shape = linear.lhs_codes.type.get_shape()
    n, k = linear.rhs_codes.type.get_shape()
    if min(*shape, n) <= 0:
        raise ValueError("the bound contraction requires positive static extents")
    spatial = None
    result = [*shape[:-1], n]
    if isinstance(linear, QConv2DOp):
        batch, height, width = (l.pop(key) for key in ("batch", "out_h", "out_w"))
        spatial = height * width
        result = [batch, n, height, width]
    if l.get("bias") is None:
        l.pop("bias", None)
    result_dtype = "bf16" if l.get("out_dtype") == "bfloat16" else "f32"
    out_dtype = "float32" if result_dtype == "f32" else "bfloat16"
    if (tuple(linear.operands[:2]) != tuple(quantizer.results)
            or _dtype(linear.result) != (result_dtype, result)
            or result_dtype == "f32" and (spatial is not None or linear.bias is not None)
            or _dtype(linear.lhs_exp) != ("i32", [])
            or _dtype(linear.rhs_exp) not in (("i32", []), ("i32", [1]), ("i32", [n, 1]))
            or linear.bias is not None and _dtype(linear.bias) != ("bf16", [n])
            or l != {"out_dtype": out_dtype, "weight_format": "atlas_e4m3"}):
        raise ValueError("the bound linear requires an authored readout and K-invariant exponents")
    by_value = {value: key for key, value in adapter.slots.items()}
    if not all(by_value[value] in adapter.constants for value in linear.operands[2:]):
        raise ValueError("the bound linear requires immutable codes, exponents and bias")
    weight = adapter.constants[by_value[linear.rhs_codes]]
    if ((weight != 0) & ((weight & 0x7f) < 8)).any() or ((weight & 0x7f) == 127).any():
        raise ValueError("the authored weights contain unsupported FP8 codes")
    if fixed is not None:
        check_exponents(fixed + adapter.constants[by_value[linear.rhs_exp]].astype(np.int64))
    if linear.bias is not None:
        check_bias(adapter.constants[by_value[linear.bias]].view(np.uint16))
    return prod(shape[:-1]), n, k, spatial


def _tile_ports(abi, geometry, panels, seeded, readout, load_sides=0):
    inputs, outputs = abi["inputs"], abi["outputs"]
    fp8 = ("fp8_e4m3fn", "row_major", geometry.register_bytes)
    bf16 = ("bf16", "bf16_column_halves", geometry.result_bytes)
    sides = {"partial": 0, "scale": 1, "bias": 2}[readout]
    expected_inputs = [fp8] * (2 * panels) + [bf16] * int(seeded)
    slots = [slot for slot in range(2) if load_sides & (1 << slot)]
    expected_inputs += [("bf16", "channels", geometry.tile_n * 2)] * len(slots)
    base = geometry.input_base
    input_rows = []
    for i, port in enumerate(expected_inputs):
        input_rows.append((i, base, *port))
        base += port[2]
    output_rows = [(0, base, *bf16)]
    if (abi.get("schema") != "atlas.oot.tile-abi.v1" or abi.get("entry") != "forward"
            or abi.get("geometry") != asdict(geometry)
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in inputs]
            != input_rows
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in outputs] != output_rows):
        raise ValueError("Atlas tile image lacks its ordered operand or continuation ABI")
    residency = abi.get("resident_vmem")
    frame = 2 * geometry.result_bytes
    loads = [dict(slot=slot, address=port[1]) for slot, port in zip(
        slots, input_rows[2 * panels + int(seeded):], strict=True)]
    if residency != dict(address=SOC.memory_region("atlas_data").base - frame,
                         bytes=frame, reads=sides, loads=loads):
        raise ValueError("Atlas tile image lacks its resident side ABI")
    return (inputs, outputs[0]), residency


def _tiles(tiles, k, *, bias, first_masks):
    from .model_executor import _compile

    selection = tiles.selection
    geometry = selection.geometry

    def image(panels, seeded, readout, mask):
        key = panels, seeded, readout, mask

        def build(job):
            _compile(selection.design, geometry, panels, seeded, job, root=data_root(), onchip=selection.onchip,
                     readout=readout, load_sides=mask)
            root = job / "compiled"
            abi = json.loads((root / "abi.json").read_text())
            raw = (root / "program.bin").read_bytes()
            ports, residency = _tile_ports(abi, geometry, panels, seeded, readout, mask)
            return raw, ports, False, residency, root

        return tiles.image(key, build)[0]

    segments = list(geometry.segments(k))
    return [
        (panels, {mask: image(panels, seeded, readout, mask) for mask in masks})
        for (panels, seeded), readout, masks in zip(
            segments, ["partial"] * (len(segments) - 1) + ["bias" if bias else "scale"],
            [first_masks] + [(0,)] * (len(segments) - 1), strict=True)
    ]


def _align(size, alignment=64):
    return -(-size // alignment) * alignment


def _imem_policy(design, images, payloads, sequences, capacity):
    digests = [row["sha256"] for row in images]
    words = {digest: [word for word, in iter_unpack("<I", raw)]
             for digest, raw in zip(digests, payloads, strict=True)}
    order = [digests[index] for launches in sequences for index in launches]
    relocatable = {digest: all(isa.decode(design.isa["instructions"], word)[0] not in {"JALR", "AUIPC"}
                               for word in words[digest]) for digest in set(order)}
    policy = choose(order, words, set(), relocatable, capacity)
    if policy:
        policy["copy_words"] = max(entry + len(words[image])
                                   for image, (_, entry) in zip(order, policy["starts"], strict=True))
        policy["calls"] = [[i, [images[index]["path"] for index in launches]]
                           for i, launches in enumerate(sequences) if launches]
    return policy


class DeviceWindowOverflow(ValueError):
    pass


def _layout(adapter, types, images, ports, residency, *, design, sequences, clock, workspace_bytes, calls,
            onchip, target_memory=None):
    base = ports[0][0][0]["address"]
    if onchip and target_memory is not None:
        raise ValueError("external DDR profiles require a board deployment")
    memory = SOC.memory_region("atlas_data") if onchip else deployment_ddr({"target_memory": target_memory})[0]
    if base % DDR_ALIGNMENT or (base != memory.base if onchip else not memory.base < base < memory.end):
        raise ValueError("OOT tile ABI lies outside its selected device window")
    scratch = SOC.memory_region("host_scratch")
    host_address = scratch.base if onchip else memory.base
    host_bytes = scratch.capacity_bytes if onchip else base - memory.base
    imem = SOC.memory_region("atlas_imem")
    host = dict(address=host_address, bytes=host_bytes, usable_bytes=host_bytes,
                measurement="measured_sections", declared_reservations=[
                    dict(name="stack", bytes=HOST_STACK_BYTES), dict(name="heap", bytes=0)])
    host_map = dict(imem_address=imem.base, imem_bytes=imem.capacity_bytes,
                    csr_address=SOC.resource("atlas.csr").address)
    window = dict(address=base, bytes=memory.end - base)
    extent, reservations, image_rows, plans = 0, [], [], []

    for index, ((inputs, outputs), raw, sides) in enumerate(zip(ports, images, residency, strict=True)):
        outputs = (outputs,) if isinstance(outputs, dict) else outputs
        output_end = max(p["address"] + p["bytes"] for p in outputs)
        folder = f"tiles/{index}"
        extent = max(extent, output_end - base)
        reservations.extend(dict(name=f"{folder}/{i}", address=p["address"], bytes=p["bytes"])
                            for i, p in enumerate([*inputs, *outputs]))
        image_rows.append(dict(path=f"{folder}/program.bin", bytes=len(raw), sha256=sha256(raw).hexdigest(),
                               capacity_bytes=imem.capacity_bytes, imem_offset_bytes=0,
                               upload_convention="counted_ensure_loaded"))
        plans.append(dict(schema="atlas.oot.tile-abi.v1", input_addresses=[p["address"] for p in inputs],
                          input_payload_bytes=[p["bytes"] for p in inputs],
                          output_addresses=[outputs[0]["address"]], output_bytes=output_end - outputs[0]["address"]))
        if sides is not None:
            plans[-1]["resident_vmem"] = sides
    cursor, allocations = _align(extent), []

    def allocate(name, count, role):
        nonlocal cursor
        row = dict(name=name, bytes=count, address=base + cursor, alignment=64, role=role)
        allocations.append(row)
        cursor = _align(cursor + count)
        return row

    def public(slot, index, role):
        dtype, shape = _dtype(adapter.slots[slot])
        dtype = "bool" if dtype == "i1" else dtype
        row = allocate(f"{role}:{slot}", types[slot].nbytes, f"public_{role}")
        return dict(**row, id=slot, index=index, layout="dense", endianness="little", ownership="caller",
                    type=dict(dtype=dtype, shape=shape, numerical_policy="raw-bit-pattern"))

    workspace = allocate("workspace", workspace_bytes, "application_workspace")
    inputs = [dict(**public(slot, i, "input"), path=f"inputs/input_{i:03d}.bin")
              for i, slot in enumerate(adapter.inputs)]
    outputs = [public(slot, i, "output") for i, slot in enumerate(adapter.returns)]
    params, offsets = bytearray(), {}
    for slot, value in adapter.constants.items():
        offsets[slot] = len(params)
        params.extend(value.tobytes(order="C"))
        params.extend(bytes(_align(len(params)) - len(params)))
    parameters = dict(**allocate("parameters", len(params), "immutable_parameters"), path="handoff/parameters.bin",
                      sha256=sha256(params).hexdigest())
    image_bytes = sum(_align(row["bytes"], 16) for row in image_rows)
    if cursor + image_bytes > window["bytes"]:
        target = "device scratchpad" if onchip else "DDR window"
        raise DeviceWindowOverflow(f"OOT application and instruction images exceed the {target}")
    provider = dict(window=window, host_allocation=host, host_map=host_map, allocation_alignment=64,
                    window_section=WINDOW_SECTION, parameter_section=PARAMETER_SECTION, image_section=IMAGE_SECTION,
                    sys_clk_freq_hz=clock, images=image_rows, reservations=reservations)
    imem_policy = _imem_policy(design, image_rows, images, sequences, imem.capacity_bytes // 4)
    if imem_policy:
        provider["imem_residency"] = imem_policy
    deployment = dict(schema="merlin.onchip_deployment.v1", placement="onchip" if onchip else "oot_fixed_window",
                      host_linker_abi="symbolic_reservations_v1", host_allocation=host, host_map=host_map,
                      inputs=inputs, outputs=outputs, hash_ranges=outputs, allocations=allocations,
                      provider=provider, window=window, parameters=parameters, max_polls=10_000_000,
                      calls=calls,
                      window_required_bytes=cursor, window_image_reserve_bytes=image_bytes)
    if target_memory is not None:
        deployment["target_memory"] = target_memory
    return deployment, plans, workspace, bytes(params), offsets


_SIDE_NAMES = ("tile_scale", "tile_bias")


def _tile_source(geometry, images, ports, vpu, residency, keys):
    rows, cols, width = geometry.tile_m, geometry.tile_n, geometry.tile_k
    parts = [f"""
typedef struct {{
  atlas_host *host;
  atlas_tile_memory_io io;
  size_t polls;
  uint8_t operand[{geometry.register_bytes}];
  uint16_t result[{rows * cols}];
}} atlas_authored_context;
static void atlas_panel(uint8_t *dst, const uint8_t *src, size_t stride, size_t offset,
                        size_t active_rows, size_t tile_rows) {{
  const size_t width = {width}u;
  const size_t valid = stride - offset < width ? stride - offset : width;
  if (active_rows < tile_rows || valid < width) memset(dst, 0, tile_rows * width);
  for (size_t row = 0; row < active_rows; ++row)
    memcpy(dst + row * width, src + row * stride + offset, valid);
}}
static inline float atlas_float(uint32_t bits) {{
  float result;
  memcpy(&result, &bits, sizeof result);
  return result;
}}
static inline int atlas_scale_admitted(int64_t exponent) {{
  return exponent >= {EXPONENT_MIN} && exponent <= {EXPONENT_MAX};
}}
static inline uint16_t atlas_scale_word(int64_t exponent) {{
  if (exponent >= -126) return (uint16_t)((exponent + 127) << 7);
  return (uint16_t)(1u << (exponent - ({EXPONENT_MIN})));
}}
static inline int atlas_readout_admitted(uint16_t result, uint16_t bias) {{
  const uint16_t magnitude = result & 0x7fffu;
  return magnitude < 0x7f80u &&
         (magnitude < 0x7f7fu || (bias & 0x7fffu) < 0x7b00u || ((result ^ bias) & 0x8000u));
}}
"""]
    for index, ((inputs, outputs), image, standalone, resident, key) in enumerate(
            zip(ports, images, vpu, residency, keys, strict=True)):
        outputs = (outputs,) if isinstance(outputs, dict) else outputs
        symbol = f"tile_image_{index}"
        parts.append(program_array(symbol, image))
        access = [f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_READ}}" for p in inputs]
        access.extend(f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_WRITE}}" for p in outputs)
        parts.append(f"static const atlas_host_buffer tile_buffers_{index}[] = {{{', '.join(access)}}};")
        if standalone:
            if key[0] == "cast":
                parts.append(_cast_launch(index, inputs[0], *outputs))
            continue
        output, = outputs
        panels, seeded, _, _ = key
        calls = []
        for position, port in enumerate(inputs[:2 * panels]):
            operand, count = ("activation", rows) if position % 2 == 0 else ("weight", cols)
            offset = position // 2 * width
            calls.append(f"""  atlas_panel(ctx->operand, {operand}, stride, offset + {offset}u, {operand}_rows, {count}u);
  if (ctx->io.write(ctx->io.context, {port['address']}u, ctx->operand, {port['bytes']}u)) return -2;""")
        if seeded:
            seed = inputs[2 * panels]
            calls.append(f"  if (ctx->io.write(ctx->io.context, {seed['address']}u, (const uint8_t *)ctx->result, {seed['bytes']}u)) return -2;")
        side_args = ""
        for load in resident["loads"]:
            name = _SIDE_NAMES[load["slot"]]
            side_args += f", const uint16_t *{name}"
            calls.append(f"  if (ctx->io.write(ctx->io.context, {load['address']}u, (const uint8_t *){name}, {cols * 2}u)) return -2;")
        parts.append(f"""
static int atlas_tile_{index}(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
                             size_t stride, size_t offset, size_t activation_rows, size_t weight_rows{side_args}) {{
{chr(10).join(calls)}
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(access)}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, {output['address']}u, (uint8_t *)ctx->result, {output['bytes']}u) ? -2 : 0;
}}
""")
    return "\n".join(parts)


def _tile_calls(geometry, k, selected, side_mask):
    calls, offset = [], 0
    for panels, images in selected:
        variants = []
        for mask, index in images.items():
            sides = "".join(f", {name}" for slot, name in enumerate(_SIDE_NAMES) if mask & (1 << slot))
            variants.append((mask, f"atlas_tile_{index}(ctx, activation + row * {k}u, weight + col * {k}u, "
                                   f"{k}u, {offset}u, mr, nr{sides})"))
        if len(variants) > 1:
            calls.append(f"      const unsigned side_mask = {side_mask};")
        for mask, call in variants[:-1]:
            prefix = "if" if (mask, call) == variants[0] else "else if"
            calls.append(f"      {prefix} (side_mask == {mask}u) status = {call};")
        prefix = "else " if len(variants) > 1 else ""
        calls.append(f"      {prefix}status = {variants[-1][1]};\n      if (status) return status;")
        offset += panels * geometry.tile_k
    return "\n".join(calls)


def _linear(geometry, shape, linear, selected, per_channel, entry, *, widen=False):
    m, n, k, spatial = shape
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    bias = linear.bias is not None
    result_word = "uint32_t" if widen else "uint16_t"
    result_value = "(uint32_t)word << 16" if widen else "word"
    scale_mask = "1u" if per_channel else "(col == 0)"
    calls = _tile_calls(geometry, k, selected, f"row ? 0u : {scale_mask} + {2 if bias else 0}u")
    bias_input = (f"const uint16_t *bias = inputs[4];\n  uint16_t tile_bias[{cols}];"
                  if bias else "")
    bias_copy = "tile_bias[j] = j < nr ? bias[col + j] : 0;" if bias else ""
    bias_guard = "if ((tile_bias[j] & 0x7fffu) >= 0x7f80u) return -3;" if bias else ""
    bias_word = "tile_bias[j]" if bias else "0"
    scale_index = "col + j" if per_channel else "0"
    slot = (f"((pixel / {spatial}u) * {n}u + channel) * {spatial}u + pixel % {spatial}u"
            if spatial is not None else f"pixel * {n}u + channel")
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *activation = inputs[0], *weight = inputs[2];
  int32_t sx = *(const int32_t *)inputs[1];
  const int32_t *sw = inputs[3];
  {bias_input}
  {result_word} *result = outputs[0];
  int status;
  for (size_t col = 0; col < {n}u; col += {cols}u) {{
    const size_t nr = {n}u - col < {cols}u ? {n}u - col : {cols}u;
    uint16_t tile_scale[{cols}];
    for (size_t j = 0; j < {cols}u; ++j) {{
      const int64_t exponent = j < nr ? (int64_t)sx + sw[{scale_index}] : 0;
      if (!atlas_scale_admitted(exponent)) return -3;
      tile_scale[j] = atlas_scale_word(exponent);
      {bias_copy}
      {bias_guard}
    }}
    for (size_t row = 0; row < {m}u; row += {rows}u) {{
      const size_t mr = {m}u - row < {rows}u ? {m}u - row : {rows}u;
{calls}
      for (size_t j = 0; j < nr; ++j) {{
        const size_t channel = col + j;
        for (size_t i = 0; i < mr; ++i) {{
          const size_t pixel = row + i;
          const size_t physical = (j / {group}u) * {rows * group}u + i * {group}u + j % {group}u;
          const uint16_t word = ctx->result[physical];
          if (!atlas_readout_admitted(word, {bias_word})) return -3;
          result[{slot}] = {result_value};
        }}
      }}
    }}
  }}
  return 0;
}}
"""


def _vpu_write(position, operands, shape, axes, identity):
    slot = f"slots[j * {operands}u + {position}u]"
    if axes == identity:
        return f"""      if (live && ctx->io.write(ctx->io.context, {slot},
                                (const uint8_t *)(operand_{position} + start), live * 2u)) return -2;"""
    offset = " + ".join(
        f"(flat / {prod(shape[axis + 1:])}u % {shape[axis]}u) * "
        f"{prod(shape[later] for later in axes[index + 1:] if later is not None)}u"
        for index, axis in enumerate(axes) if axis is not None
    )
    return f"""      for (size_t i = 0; i < live; ++i) {{
        const size_t flat = start + i;
        tile[i] = operand_{position}[{offset}];
      }}
      if (live && ctx->io.write(ctx->io.context, {slot}, (const uint8_t *)tile, live * 2u)) return -2;"""


def _vpu(geometry, index, ports, shape, width, maps, entry):
    """Stream the live BF16 operands through a VPU image of width tiles per launch."""
    inputs, output = ports
    tile = geometry.result_bytes // 2
    count, operands = prod(shape), len(maps)
    slots = ", ".join(f"{port['address']}u" for port in sorted(inputs, key=lambda port: port["index"]))
    identity = tuple(range(len(shape)))
    writes = "\n".join(_vpu_write(i, operands, shape, axes, identity) for i, axes in enumerate(maps))
    scratch = f"\n  uint16_t tile[{tile}];" if any(axes != identity for axes in maps) else ""
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  {' '.join(f'const uint16_t *operand_{i} = inputs[{i}];' for i in range(operands))}
  uint16_t *result = outputs[0];{scratch}
  static const uint64_t slots[] = {{{slots}}};  /* vpu_image.ports: input slot j * operands + i */
  for (size_t base = 0; base < {count}u; base += {width * tile}u) {{
    for (size_t j = 0; j < {width}u; ++j) {{
      const size_t start = base + j * {tile}u;
      const size_t live = start >= {count}u ? 0 : {count}u - start < {tile}u ? {count}u - start : {tile}u;
{writes}
    }}
    int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
    if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + 1}u);
    if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
    if (status) return status;
    const size_t live = {count}u - base < {width * tile}u ? {count}u - base : {width * tile}u;
    if (ctx->io.read(ctx->io.context, {output['address']}u, (uint8_t *)(result + base), live * 2u)) return -2;
  }}
  return 0;
}}
"""


def _vpu_phase(tiles, row, op, entry, *, operand_maps, literal=None):
    selection = tiles.selection
    geometry = selection.geometry
    shape = op.results[0].type.get_shape()
    if literal is not None:
        row = bind_vpu_literal(row, literal)
        operand_maps = (operand_maps[1 - literal["operand"]],)
    count = prod(shape)
    needed = -(-count // (geometry.result_bytes // 2))
    limit = vpu_image.max_tiles(row, geometry)
    if not needed or not limit:
        raise ValueError("pointwise tiles do not fit the TileABI windows")
    launches = -(-needed // limit)
    width = -(-needed // launches)
    key = row.name, width, row.sequence

    def build(work):
        image, (inputs, outputs) = vpu_image.compile_image(row, width, selection.design, geometry,
                                                         selection.binaries, work)
        frame = (inputs, dict(outputs[0], bytes=width * geometry.result_bytes))
        return image, frame, True, None, work

    index, _, ports, _, _ = tiles.image(key, build)
    operands = len(row.inputs)
    dma_bytes = launches * (operands + 1) * width * geometry.result_bytes
    return _vpu(geometry, index, ports, shape, width, operand_maps, entry), [index] * launches, dma_bytes


def _cast_launch(index, source, result, status):
    """Stage and read a leaf at the authored application's normal tile ABI."""
    return f"""
static int atlas_cast_{index}(atlas_authored_context *ctx, const uint8_t *input, uint8_t *output,
                              size_t input_bytes, size_t output_bytes) {{
  static const uint8_t zeros[2048] = {{0}};
  uint32_t status_word;
  const size_t pad = {source['bytes']}u - input_bytes;
  if (ctx->io.write(ctx->io.context, {source['address']}u, input, input_bytes)) return -2;
  if (pad && ctx->io.write(ctx->io.context, {source['address']}u + input_bytes, zeros, pad)) return -2;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, 3u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {status['address']}u, (uint8_t *)&status_word, sizeof status_word)) return -2;
  if (status_word) return -1;
  return ctx->io.read(ctx->io.context, {result['address']}u, output, output_bytes) ? -2 : 0;
}}
"""


def _cast_phase(tiles, row, shape, entry):
    """Run the exact-float slice schedule through the shared image selection."""
    selection = tiles.selection
    geometry = selection.geometry
    input_dtype, output_dtype, policy = row.cast
    # The matcher has already proved identical dense logical maps. Flattening
    # permits one image per slice length, independent of the original rank.
    shape = (prod(shape),)
    arg = SemanticNode("x", "input", (), TensorType(shape, input_dtype, "raw-bit-pattern"), effect="input")
    cast = SemanticNode("y", row.name, ("x",), TensorType(shape, output_dtype, "raw-bit-pattern"),
                        (("numeric_semantics", policy),), index_maps=pointwise_identity_maps(1, 1))
    request = KernelRequest((arg, cast), ("y",), ("external",), (("x", "external"),), TARGET_IDENTITY,
                            lowering_policy="diagnostic")
    schedule = exact_float_application.prepare_plan(request, io_memory_base=geometry.input_base)
    indices, dma = [], []
    for body in schedule.bodies:
        plan = exact_float_device.prepare_plan(body, io_memory_base=geometry.input_base)
        key = "cast", row.name, plan.count

        def build(work):
            try:
                image = exact_float_device.lower_authored_leaf(plan, selection.binaries, work)
            except NativeCompilationError as error:
                raise ValueError(str(error)) from error
            ports = ([dict(address=plan.input_addresses[0], bytes=plan.input_bytes)],
                     (dict(address=plan.output_address, bytes=plan.output_bytes),
                      dict(address=plan.status_address, bytes=32)))
            return image, ports, True, None, work

        index, *_ = tiles.image(key, build)
        indices.append(index)
        dma.append((plan.input_bytes * (1 + plan.requires_preflight), plan.output_bytes + 32))
    launches = [indices[call["body_index"]] for call in schedule.launches]
    loops = []
    for body_index in range(len(schedule.bodies)):
        # A uniform schedule uses at most one full body and one shorter tail.
        calls = [call for call in schedule.launches if call["body_index"] == body_index]
        call = calls[0]
        in_bytes, out_bytes = call["input_bytes"], call["output_bytes"]
        loops.append(f"""
  for (size_t slice = 0; slice < {len(calls)}u; ++slice) {{
    int status = atlas_cast_{indices[body_index]}(context,
        input + {call['input_offset_bytes']}u + slice * {in_bytes}u,
        output + {call['output_offset_bytes']}u + slice * {out_bytes}u, {in_bytes}u, {out_bytes}u);
    if (status) return status;
  }}""")
    source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  const uint8_t *input = inputs[0];
  uint8_t *output = outputs[0];
{''.join(loops)}
  return 0;
}}
"""
    traffic = [dma[call["body_index"]] for call in schedule.launches]
    return source, launches, tuple(map(sum, zip(*traffic)))


def _staged_source(index, entry, ports, rows, width, stride, operands, output_dtype):
    inputs, outputs = ports
    parts = -(-width // vpu_image.TILE)
    tile_rows = vpu_image.LANES if width <= vpu_image.LANES else 1
    tile_width = vpu_image.TILE // tile_rows
    count = len(outputs)
    mask_writes = []
    for mask in inputs[count * len(operands):]:
        physical = np.frombuffer(bytes.fromhex(mask["bf16_row_major"]), "<u2").reshape(32, 2, 16)
        words = ", ".join(f"0x{word:04x}" for word in physical.transpose(1, 0, 2).flat)
        name = f"mask_{mask['index']}"
        mask_writes.append(f"""  static const uint16_t {name}[] = {{{words}}};
  if (ctx->io.write(ctx->io.context, {mask['address']}u, (const uint8_t *){name}, sizeof {name})) return -2;""")

    pointers, writes = [], []
    for position, (name, value) in enumerate(operands):
        dtype, _ = _dtype(value)
        pointers.append(f"  const uint{16 if dtype == 'bf16' else 32}_t *{name} = inputs[{position}];")
        source = f"{name}[offset]" if name == "x" else f"{name}[c]"
        live = f"r < {rows}u && c < {width}u" if name == "x" else f"c < {width}u"
        word = f"bits = {source};" if dtype == "bf16" else f"""uint32_t raw = {source};
          if ((raw & 0x7fffffffu) > 0x7f800000u) return -2;
          bits = (uint16_t)((raw + 0x7fffu + ((raw >> 16) & 1u)) >> 16);"""
        offset = (f"          size_t offset = ((r / {stride}u) * {width}u + c) * {stride}u + r % {stride}u;\n"
                  if name == "x" else "")
        position_base = inputs[position]["address"]
        row_coordinate = f"        size_t r = row_base + i / {tile_width}u;\n" if name == "x" else ""
        writes.append(f"""      for (size_t i = 0; i < 1024u; ++i) {{
        size_t c = col_base + i % {tile_width}u;
{row_coordinate}        uint16_t bits = 0;
        if ({live}) {{
{offset}          {word}
        }}
        tile[(i % 32u) / 16u * 512u + (i / 32u) * 16u + i % 16u] = bits;
      }}
      if (ctx->io.write(ctx->io.context, {position_base}u + t * {len(operands)}u * sizeof tile,
                        (const uint8_t *)tile, sizeof tile)) return -2;""")
    store = "bits" if output_dtype == "bf16" else "(uint32_t)bits << 16"
    coordinates = f"""      size_t row_base = base + (t / {parts}u) * {tile_rows}u;
      size_t col_base = (t % {parts}u) * 1024u;"""
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
{chr(10).join(pointers)}
  uint{16 if output_dtype == "bf16" else 32}_t *result = outputs[0];
  uint16_t tile[1024];
{chr(10).join(mask_writes)}
  for (size_t base = 0; base < {rows}u; base += {count // parts * tile_rows}u) {{
    for (size_t t = 0; t < {count}u; ++t) {{
{coordinates}
{chr(10).join(writes)}
    }}
    int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
    if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + count}u);
    if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
    if (status) return status;
    for (size_t t = 0; t < {count}u; ++t) {{
{coordinates}
      if (ctx->io.read(ctx->io.context, {outputs[0]['address']}u + t * sizeof tile,
                       (uint8_t *)tile, sizeof tile)) return -2;
      for (size_t i = 0; i < 1024u; ++i) {{
        size_t r = row_base + i / {tile_width}u, c = col_base + i % {tile_width}u;
        if (r < {rows}u && c < {width}u) {{
          size_t offset = ((r / {stride}u) * {width}u + c) * {stride}u + r % {stride}u;
          uint16_t bits = tile[(i % 32u) / 16u * 512u + (i / 32u) * 16u + i % 16u];
          result[offset] = {store};
        }}
      }}
    }}
  }}
  return 0;
}}
"""


def _staged_phase(tiles, match, op, entry):
    selection = tiles.selection
    geometry = selection.geometry
    row, _, operands, width, stride = match
    _, shape = _dtype(operands[0])
    output_dtype, _ = _dtype(op.results[0])
    rows = prod(shape) // width
    tile_rows = vpu_image.LANES if width <= vpu_image.LANES else 1
    groups = -(-rows // tile_rows)
    parts = -(-width // vpu_image.TILE)
    limit = vpu_image.staged_tile_limit(row, width, geometry) // parts
    if limit < 1:
        raise ValueError("a staged reduction group does not fit the TileABI windows")
    launches = -(-groups // limit)
    count = -(-groups // launches) * parts
    key = row, width, count
    def build(work):
        image, ports = vpu_image.compile_staged_image(
            row, count, selection.design, geometry, selection.binaries, work, group_width=width)
        return image, ports, True, None, work

    index, _, ports, _, _ = tiles.image(key, build)
    source = _staged_source(index, entry, ports, rows, width, stride,
                            tuple(zip(row.inputs, operands, strict=True)), output_dtype)
    dma_bytes = launches * sum(port["bytes"] for port in (*ports[0], *ports[1]))
    return source, [index] * launches, dma_bytes


def _attention_contract(op):
    _, lhs = _dtype(op.lhs_codes)
    _, rhs = _dtype(op.rhs_codes)
    if len(lhs) < 2 or len(rhs) < 2 or any(size <= 0 for size in lhs + rhs):
        raise ValueError("attention requires nonempty static operands")
    batch, m, k = lhs[:-2], *lhs[-2:]
    n = rhs[-2]
    exponents = (_dtype(op.lhs_exp), _dtype(op.rhs_exp))
    if (rhs[:-2] != batch or rhs[-1] != k or _dtype(op.result) != ("f32", batch + [m, n])
            or any(dtype != "i32" or shape not in ([], batch + [1, 1]) for dtype, shape in exponents)):
        raise ValueError("attention requires matching batches and a scalar or per-matrix exponent")
    literals = _literals(op)
    shift = literals.get("pop_shift", 0)
    if type(shift) is not int or shift != 0:
        raise ValueError("unsupported attention readout shift")
    return prod(batch), m, n, k, tuple(not shape for _, shape in exponents)


def _attention(geometry, shape, selected, entry):
    batch, m, n, k, shared = shape
    lhs_index, rhs_index = ("0" if whole else "matrix" for whole in shared)
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    first_matrix = " && !matrix" if all(shared) else ""
    calls = _tile_calls(geometry, k, selected, f"!row && !col{first_matrix}")
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *lhs = inputs[0], *rhs = inputs[2];
  const int32_t *lhs_exp = inputs[1], *rhs_exp = inputs[3];
  float *result = outputs[0];
  for (size_t matrix = 0; matrix < {batch}u; ++matrix) {{
    const uint8_t *activation = lhs + matrix * {m * k}u;
    const uint8_t *weight = rhs + matrix * {n * k}u;
    const int64_t exponent = (int64_t)lhs_exp[{lhs_index}] + rhs_exp[{rhs_index}];
    if (!atlas_scale_admitted(exponent)) return -3;
    const uint16_t scale = atlas_scale_word(exponent);
    uint16_t tile_scale[{cols}];
    for (size_t j = 0; j < {cols}u; ++j) tile_scale[j] = scale;
    for (size_t row = 0; row < {m}u; row += {rows}u) {{
      const size_t mr = {m}u - row < {rows}u ? {m}u - row : {rows}u;
      for (size_t col = 0; col < {n}u; col += {cols}u) {{
        const size_t nr = {n}u - col < {cols}u ? {n}u - col : {cols}u;
        int status;
{calls}
        for (size_t i = 0; i < mr; ++i) {{
          for (size_t j = 0; j < nr; ++j) {{
            const size_t physical = (j / {group}u) * {rows * group}u + i * {group}u + j % {group}u;
            const uint16_t word = ctx->result[physical];
            if (!atlas_readout_admitted(word, 0)) return -3;
            result[(matrix * {m}u + row + i) * {n}u + col + j] = atlas_float((uint32_t)word << 16);
          }}
        }}
      }}
    }}
  }}
  return 0;
}}
"""


def _address(address):
    return f"(void *)(uintptr_t)UINT64_C({address})"


def _driver(deployment, workspace, sources):
    outputs = deployment["outputs"]
    host_map = deployment["host_map"]
    adapter = f"""#pragma once
#include "capsule_combined.h"
#define MERLIN_DEPLOYMENT_IMEM_BASE UINT64_C({host_map['imem_address']})
#define MERLIN_DEPLOYMENT_CSR_BASE UINT64_C({host_map['csr_address']})
#define MERLIN_DEPLOYMENT_IMEM_BYTES {host_map['imem_bytes']}u
#define MERLIN_DEPLOYMENT_MAX_POLLS {deployment['max_polls']}u
int merlin_deployment_bind(atlas_host *, atlas_tile_memory_io, size_t);
int merlin_deployment_run(void);
typedef struct {{ uintptr_t address; size_t bytes; const char *name; const char *role; }} atlas_authored_hash_range;
extern const atlas_authored_hash_range merlin_deployment_hash_ranges[];
extern const size_t merlin_deployment_hash_count;
"""
    hashes = ",\n  ".join(f"{{{row['address']}u, {row['bytes']}u, \"{row['id']}\", \"{row['role']}\"}}" for row in outputs)
    policy = deployment["provider"].get("imem_residency")
    if policy:
        storage = (f"static uint32_t imem_copy[{policy['copy_words']}];\n"
                   f"static atlas_host_image_slot image_slots[{policy['slots']}];\n")
        keep = f"imem_copy, {policy['copy_words']}u, image_slots, {policy['slots']}u"
    else:
        storage, keep = "", "NULL, 0, NULL, 0"
    return adapter, f"""
{storage}static atlas_authored_context driver;
const atlas_authored_hash_range merlin_deployment_hash_ranges[] = {{
  {hashes}
}};
const size_t merlin_deployment_hash_count = {len(outputs)}u;
int merlin_deployment_bind(atlas_host *host, atlas_tile_memory_io io, size_t polls) {{
  if (!host || !io.write || !io.read || !polls) return -1;
  int status = atlas_host_keep_images(host, {keep});
  if (status) return status;
  driver.host = host;
  driver.io = io;
  driver.polls = polls;
  return 0;
}}
int merlin_deployment_run(void) {{
  if (!driver.host || driver.host->active) return -1;
  const void *inputs[] = {{{', '.join(_address(addr) for addr in sources)}}};
  void *outputs[] = {{{', '.join(_address(row['address']) for row in outputs)}}};
  return merlin_forward(&driver, inputs, outputs, {_address(workspace['address'])}, {workspace['bytes']}u);
}}
"""


def _quantize_phase(entry, quantizer, writes):
    fixed, groups = _quantizer_contract(quantizer)
    return emit_pack(entry, count=prod(quantizer.input.type.get_shape()),
                     fixed=fixed, groups=groups, dtype=_dtype(quantizer.input)[0],
                     code_index=writes.index(quantizer.results[0]),
                     exponent_index=writes.index(quantizer.results[1]))


def _device_quantize_phase(tiles, op, entry, writes):
    selection = tiles.selection
    geometry = selection.geometry
    _quantizer_contract(op)
    plan = authored_quantize.plan_for(op, _literals(op), geometry.input_base)
    if plan is None:
        raise ValueError("activation quantizer has no device plan")
    outputs = [writes.index(result) for result in op.results]

    def materialize(image_plan):
        key = ("quantizer", image_plan)

        def build(work):
            image, ports = authored_quantize.lower_image(image_plan, selection.design, geometry,
                                                         selection.binaries, work)
            return image, ports, True, None, work

        index, _, _, _, _ = tiles.image(key, build)
        return index

    batches = plan.batches()
    if not batches:
        split = plan.split()
        if not split:
            raise ValueError("activation quantizer has no device batches")
        partial, pack = split
        first, second = materialize(partial), materialize(pack)
        source = authored_quantize.split_source(partial, pack, (first, second), entry, outputs)
        return source, ([dict(image=first, groups=1, **partial.traffic())] * (2 * pack.groups)
                        + [dict(image=second, groups=pack.groups, **pack.traffic())])

    helpers, launches, dispatches = {}, [], []
    start = 0
    for batch in batches:
        index = materialize(batch)
        helper = f"{entry}_batch_{index}"
        helpers[helper] = authored_quantize.source(batch, index, helper, outputs)
        dispatches.append((helper, start))
        launches.append(dict(image=index, groups=batch.groups, **batch.traffic()))
        start += batch.elements
    if len(batches) == 1:
        source = authored_quantize.source(plan, launches[0]["image"], entry, outputs)
    else:
        source = authored_quantize.batch_source(plan, entry, outputs, helpers, dispatches)
    return source, launches


def _attention_phase(tiles, adapter, operation, entry):
    geometry = tiles.selection.geometry
    shape = _attention_contract(operation)
    batch, m, n, k = shape[:4]
    reuse = m > geometry.tile_m or n > geometry.tile_n or (batch > 1 and all(shape[4]))
    selected = _tiles(tiles, k, bias=False, first_masks=(1, 0) if reuse else (1,))
    launches = [images[int(row == col == 0 and (matrix == 0 or not all(shape[4])))] if len(images) > 1
                else next(iter(images.values()))
                for matrix in range(batch) for row in range(0, m, geometry.tile_m)
                for col in range(0, n, geometry.tile_n) for _, images in selected]
    return _attention(geometry, shape, selected, entry), launches


def _linear_phase(tiles, adapter, operation, entry):
    geometry = tiles.selection.geometry
    quantizer = operation.lhs_codes.owner
    if not isinstance(quantizer, QuantizeActOp):
        raise ValueError("authored linear requires a typed activation quantizer")
    shape = _linear_contract(adapter, quantizer, operation)
    m, n, k, _ = shape
    per_channel = _dtype(operation.rhs_exp)[1] == [n, 1]
    bias = operation.bias is not None
    bias_mask = 2 if bias else 0
    masks = [1 + bias_mask]
    if not per_channel and n > geometry.tile_n:
        masks.append(bias_mask)
    if m > geometry.tile_m and 0 not in masks:
        masks.append(0)
    selected = _tiles(tiles, k, bias=bias, first_masks=masks)
    launches = [images[0 if row else int(per_channel or col == 0) + bias_mask] if len(images) > 1
                else next(iter(images.values()))
                for col in range(0, n, geometry.tile_n) for row in range(0, m, geometry.tile_m)
                for _, images in selected]
    return _linear(geometry, shape, operation, selected, per_channel, entry,
                   widen=_dtype(operation.result)[0] == "f32"), launches


_HOST_BUILDERS = {"quantize_act": _quantize_phase}
_DEVICE_BUILDERS = {"qlinear": _linear_phase, "qconv2d": _linear_phase,
                    "qk_matmul": _attention_phase, "pv_matmul": _attention_phase}


def _host_phase(directory, entry, reads, writes, ops, profile, members):
    rv64, params, temporary_bytes = compile_region(directory, entry, reads, writes, ops, profile)
    objcopy = llvm_tool("llvm-objcopy")
    rv64 = rename_phase(rv64, directory, entry, objcopy)

    native_dir = directory / "native"
    native_dir.mkdir()
    (native_dir / "host.llvm.mlir").write_bytes((directory / "host.llvm.mlir").read_bytes())
    record = json.loads((directory / "compile.json").read_text())
    compiler = shlex.split(os.environ.get("ATLAS_AUTHORED_HOST_CC", "cc"))
    triple = subprocess.check_output([*compiler, "-dumpmachine"], text=True).strip()
    native = link_input(native_dir, record, parameter_count=len(params) + bool(temporary_bytes),
                        target_triple=triple, object_flags=_native_object_flags(triple, ops))
    native = rename_phase(native, native_dir, entry, objcopy)
    phase = dict(entry=entry, rv64=f"{entry}.rv64.o", native=f"{entry}.native.o")
    members[f"handoff/{phase['rv64']}"] = rv64.read_bytes()
    members[f"handoff/{phase['native']}"] = native.read_bytes()
    return phase, params, temporary_bytes


def qualify_onchip(adapter):
    """Size the full linked layout while optional device sites can still fall back."""
    selection = adapter.image_selection
    with TemporaryDirectory(prefix="atlas-onchip-layout-") as directory:
        attempt = 0
        while True:
            tiles = selection.publication(selection.design, selection.binaries, onchip=True, target_memory=None)
            mixed = MixedProgram(adapter, _describe(adapter), "")
            try:
                _publish_application(mixed, Path(directory) / str(attempt) / "application", clock=1,
                                     runtime=data_root() / "runtime", tiles=tiles, window_only=True)
            except DeviceWindowOverflow:
                if not selection.exclude_largest(tiles):
                    raise
                adapter.staged.clear()
                adapter._place()
                attempt += 1
            else:
                return


def publish_application(mixed, design, out, *, clock, binaries, runtime, onchip=False, target_memory=None):
    selection = mixed.adapter.image_selection
    if selection is None:
        raise ValueError("application placement requires an image selection target")
    tiles = selection.publication(design, binaries, onchip=onchip, target_memory=target_memory)
    _publish_application(mixed, out, clock=clock, runtime=runtime, tiles=tiles)


def _publish_application(mixed, out, *, clock, runtime, tiles, window_only=False):
    adapter, manifest = mixed.adapter, mixed.manifest
    selection = tiles.selection
    geometry = selection.geometry
    inputs = (*adapter.inputs, *adapter.constants)
    types = {slot: Param(slot, str(value.type.element_type), value.type.get_shape())
             for slot, value in adapter.slots.items() if hasattr(value.type, "get_shape")}
    phases, entries, sources, members, sequences = [], [], [], {}, []
    host_temporaries = {}
    calls = [dict(placement="accelerator" if step.target == "device" else "host",
                  context_index=i, launches_per_invocation=0) for i, step in enumerate(mixed.graph.steps)]
    for index, (region, step) in enumerate(zip(manifest["regions"], mixed.graph.steps, strict=True)):
        launches = []
        ops = [adapter.nodes[key] for key in region["operations"]]
        entry = f"atlas_phase_{index}"
        reads = [adapter.slots[key] for key in step.inputs]
        writes = [adapter.slots[key] for key in step.outputs]
        implementation = adapter.intrinsics.get(region["operations"][0], ("",))[0] if len(ops) == 1 else ""
        row = family(implementation) or vpu_family(implementation)
        if step.target == "host" and row is not None and row.name in _HOST_BUILDERS:
            sources.append(_HOST_BUILDERS[row.name](entry, ops[0], writes))
            entries.append((entry, None))
        elif step.target == "device" and row is not None and isinstance(ops[0], QuantizeActOp):
            if len(ops) != 1 or reads != list(ops[0].operands) or set(writes) != set(ops[0].results):
                raise ValueError("activation quantizer must publish its source operand and both results")
            source, quantizer_launches = _device_quantize_phase(tiles, ops[0], entry, writes)
            launches = [batch["image"] for batch in quantizer_launches]
            sources.append(source)
            finite = sum(batch["load_bytes"] + batch["store_bytes"] for batch in quantizer_launches)
            extra = sum(batch["groups"] * batch["exceptional_group_load_bytes"] for batch in quantizer_launches)
            source_site, = ops[0].attributes["prov.original_sites"]
            reference_site = adapter.quantizer_reference_sites[source_site.data]
            calls[index].update(family=row.name, launches_per_invocation=len(launches),
                                dma_bytes_per_invocation=finite, dma_max_bytes_per_invocation=finite + extra,
                                quantizer_launches=quantizer_launches, source_sites=[source_site.data],
                                reference_sites=[reference_site])
            entries.append((entry, None))
        elif step.target == "device" and row is not None and row.cast:
            op, = ops
            match = vpu_match(op)
            if match is None or match[0] != row or reads != list(op.inputs) or writes != list(op.results):
                raise ValueError("authored cast differs from the placed typed source")
            source, launches, (load_bytes, store_bytes) = _cast_phase(
                tiles, row, op.results[0].type.get_shape(), entry)
            sources.append(source)
            calls[index].update(family=row.name, launches_per_invocation=len(launches),
                                dma_bytes_per_invocation=load_bytes + store_bytes,
                                dma_load_bytes_per_invocation=load_bytes, dma_store_bytes_per_invocation=store_bytes,
                                source_sites=[site.data for site in op.attributes["prov.original_sites"]])
            entries.append((entry, None))
        elif step.target == "device" and row is not None and row.sequence:
            if row.plan == "staged_row":
                match = adapter.staged[ops[0]]
                if reads != match[2]:
                    raise ValueError("a VPU phase differs from its source operand order")
                source, launches, dma_bytes = _staged_phase(tiles, match, ops[0], entry)
            else:
                literal = adapter.vpu_literal(ops[0])
                _, chain = vpu_match(ops[0], literal)
                operands = list(chain[0].inputs)
                if literal is not None:
                    operands.pop(literal["operand"])
                if reads != operands:
                    raise ValueError("a VPU phase differs from its source operand order")
                maps = vpu_operand_maps(row, chain[0])
                shape = ops[0].results[0].type.get_shape()
                if maps != (tuple(range(len(shape))),) * len(maps):
                    calls[index]["source_operand_maps"] = maps
                if literal is not None:
                    calls[index]["source_literal"] = literal
                source, launches, dma_bytes = _vpu_phase(tiles, row, ops[0], entry, operand_maps=maps, literal=literal)
            sources.append(source)
            calls[index].update(family=row.name, launches_per_invocation=len(launches),
                                dma_bytes_per_invocation=dma_bytes,
                                source_sites=[site.data for site in ops[0].attributes["prov.original_sites"]])
            entries.append((entry, None))
        elif step.target == "device":
            if len(ops) != 1 or reads != list(ops[0].operands):
                raise ValueError("authored contraction differs from placed operand order")
            if row is None or row.placement != "device":
                raise ValueError("the Atlas device phase requires one typed contraction")
            source, launches = _DEVICE_BUILDERS[row.name](tiles, adapter, ops[0], entry)
            sources.append(source)
            calls[index]["launches_per_invocation"] = len(launches)
            entries.append((entry, None))
        else:
            phase, params, temporary_bytes = _host_phase(out.parent / f"host-{index}", entry, reads, writes,
                                                          ops, HostProfile.load(runtime.parent), members)
            phases.append(phase)
            entries.append((entry, params))
            if temporary_bytes:
                host_temporaries[entry] = temporary_bytes
        sequences.append(launches)
    if not tiles:
        raise ValueError("the authored deployment needs an Atlas device contraction")
    _, images, ports, vpu, residency = zip(*tiles.values(), strict=True)
    driver = static_driver(mixed.graph, inputs=inputs, returns=adapter.returns, types=types, entries=entries,
                           host_temporaries=host_temporaries)
    placement, plans, workspace, params, offsets = _layout(adapter, types, images, ports, residency,
                                                         design=selection.design,
                                                         sequences=sequences, clock=clock,
                                                         workspace_bytes=driver.workspace_bytes, calls=calls,
                                                         onchip=selection.onchip, target_memory=selection.target_memory)
    if window_only:
        return
    mapped = {row["id"]: row["address"] for row in placement["inputs"]}
    mapped.update({key: placement["parameters"]["address"] + offset for key, offset in offsets.items()})
    header, binding = _driver(placement, workspace, [mapped[key] for key in inputs])
    headers = runtime_headers(runtime)
    combined_h = (headers["atlas_host_layout.h"] + headers["atlas_host.h"].replace('#include "atlas_host_layout.h"', ""))
    source = '#include "deployment_adapter.h"\n' + (runtime / "atlas_host.c").read_text().replace('#include "atlas_host.h"', "")
    source += driver.source + _tile_source(geometry, images, ports, vpu, residency, tiles) + "\n".join(sources) + binding
    members.update({
        "deployment.json": placement, "application-c.json": {},
        "handoff/abi.json": {"source": "capsule_combined.c", "header": "capsule_combined.h", "host_phases": phases},
        "handoff/capsule_combined.c": source.encode(), "handoff/capsule_combined.h": combined_h.encode(),
        "handoff/deployment_adapter.h": header.encode(), "handoff/parameters.bin": params,
    })
    for index, (image, plan) in enumerate(zip(images, plans, strict=True)):
        members[f"tiles/{index}/program.bin"] = image
        members[f"tiles/{index}/execution_plan.json"] = plan
    inventory = {name: _write(out, name, value) for name, value in members.items()}
    _write(out, "manifest.json", {"schema": "atlas.oot.application.v1", "mixed_sha256": mixed.program_sha256,
                                  "stage_artifacts": inventory})
