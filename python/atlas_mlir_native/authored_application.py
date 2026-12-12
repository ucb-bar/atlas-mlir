from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
import shlex
import subprocess
from math import prod
from pathlib import Path

import numpy as np

from merlin.runtime.abi import Param
from merlin.runtime.artifact import llvm_tool, link_input
from merlin.runtime.host_phase import HostProfile
from merlin.runtime.native import rename_phase
from merlin.runtime.static import static_driver
from xdsl.dialects.math import FmaOp

from atlas_mlir.toolchain import data_root

from .authored_host import compile_region
from .c_runtime import IMAGE_SECTION, program_array, runtime_headers
from .families import arity, family, source_family
from .deployment_platform import DDR_ALIGNMENT, PARAMETER_SECTION, WINDOW_SECTION
from .mixed import digest
from .mixed_authored import _literals, vpu_match
from .soc import HOST_STACK_BYTES, SOC, deployment_ddr
from .source_ops import PVMatmulOp, QConv2DOp, QuantizeActOp
from .tile_abi import TileABI
from .static_quantize import emit_pack
from . import vpu_image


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
    if (rule, code) != ("ref", "uint8") or dtype != "bf16" or any(size <= 0 for size in shape):
        raise ValueError("the Atlas host pack requires nonempty BF16 reference FP8 operands")
    if mode == "static" and reduction == "tensor" and type(exponent) is int and -127 <= exponent <= 127:
        exponent_shape, groups = [], 1
    elif mode == "dynamic" and exponent is None and reduction in ("tensor", "head"):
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
    if (tuple(linear.operands[:2]) != tuple(quantizer.results)
            or _dtype(linear.result) != ("bf16", result)
            or _dtype(linear.lhs_exp) != ("i32", [])
            or _dtype(linear.rhs_exp) not in (("i32", []), ("i32", [1]), ("i32", [n, 1]))
            or linear.bias is not None and _dtype(linear.bias) != ("bf16", [n])
            or l != {"out_dtype": "bfloat16", "weight_format": "atlas_e4m3"}):
        raise ValueError("the bound linear requires the authored BF16 epilogue and K-invariant exponents")
    by_value = {value: key for key, value in adapter.slots.items()}
    if not all(by_value[value] in adapter.constants for value in linear.operands[2:]):
        raise ValueError("the bound linear requires immutable codes, exponents and bias")
    weight = adapter.constants[by_value[linear.rhs_codes]]
    scales = adapter.constants[by_value[linear.rhs_exp]].astype(np.int64) + (fixed or 0)
    if ((weight != 0) & ((weight & 0x7f) < 8)).any() or ((weight & 0x7f) == 127).any():
        raise ValueError("the authored weights contain unsupported FP8 codes")
    if fixed is not None and ((scales < -126) | (scales > 127)).any():
        raise ValueError("the bound readout requires a normal binary32 power-of-two scale")
    return prod(shape[:-1]), n, k, spatial


def _tile_ports(abi, geometry, panels, seeded):
    inputs, outputs = abi["inputs"], abi["outputs"]
    fp8 = ("fp8_e4m3fn", "row_major", geometry.register_bytes)
    bf16 = ("bf16", "bf16_column_halves", geometry.result_bytes)
    expected_inputs = [fp8] * (2 * panels) + ([bf16] if seeded else [])
    stride = geometry.result_bytes
    base = geometry.input_base
    input_rows = [(i, base + i * stride, *port) for i, port in enumerate(expected_inputs)]
    output_rows = [(0, base + len(input_rows) * stride, *bf16)]
    if (abi.get("schema") != "atlas.oot.tile-abi.v1" or abi.get("entry") != "forward"
            or abi.get("geometry") != asdict(geometry)
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in inputs]
            != input_rows
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in outputs] != output_rows):
        raise ValueError("Atlas tile image lacks its ordered operand or continuation ABI")
    return inputs, outputs[0]


def _tiles(design, geometry, k, out, tiles, *, onchip):
    from .model_executor import _compile

    selected = []
    for panels, seeded in geometry.segments(k):
        key = panels, seeded
        if key not in tiles:
            index = len(tiles)
            job = out / f"tile-{index}"
            _compile(design, geometry, panels, seeded, job, root=data_root(), onchip=onchip)
            root = job / "compiled"
            abi = json.loads((root / "abi.json").read_text())
            raw = (root / "program.bin").read_bytes()
            tiles[key] = index, raw, _tile_ports(abi, geometry, panels, seeded), False
        selected.append(tiles[key][0])
    return selected


def _align(size, alignment=64):
    return -(-size // alignment) * alignment


def _layout(adapter, types, images, ports, *, clock, workspace_bytes, calls, onchip, target_memory=None):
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

    for index, ((inputs, output), raw) in enumerate(zip(ports, images, strict=True)):
        folder = f"tiles/{index}"
        extent = max(extent, output["address"] + output["bytes"] - base)
        reservations.extend(dict(name=f"{folder}/{i}", address=p["address"], bytes=p["bytes"])
                            for i, p in enumerate([*inputs, output]))
        image_rows.append(dict(path=f"{folder}/program.bin", bytes=len(raw), sha256=sha256(raw).hexdigest(),
                               capacity_bytes=imem.capacity_bytes, imem_offset_bytes=0,
                               upload_convention="counted_ensure_loaded"))
        plans.append(dict(schema="atlas.oot.tile-abi.v1", input_addresses=[p["address"] for p in inputs],
                          input_payload_bytes=[p["bytes"] for p in inputs],
                          output_addresses=[output["address"]], output_bytes=output["bytes"]))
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
        raise ValueError(f"OOT application and instruction images exceed the {target}")
    provider = dict(window=window, host_allocation=host, host_map=host_map, allocation_alignment=64,
                    window_section=WINDOW_SECTION, parameter_section=PARAMETER_SECTION, image_section=IMAGE_SECTION,
                    sys_clk_freq_hz=clock, images=image_rows, reservations=reservations)
    deployment = dict(schema="merlin.onchip_deployment.v1", placement="onchip" if onchip else "oot_fixed_window",
                      host_linker_abi="symbolic_reservations_v1", host_allocation=host, host_map=host_map,
                      inputs=inputs, outputs=outputs, hash_ranges=outputs, allocations=allocations,
                      provider=provider, window=window, parameters=parameters, max_polls=10_000_000,
                      calls=calls,
                      window_required_bytes=cursor, window_image_reserve_bytes=image_bytes)
    if target_memory is not None:
        deployment["target_memory"] = target_memory
    return deployment, plans, workspace, bytes(params), offsets


def _tile_source(geometry, images, ports, vpu):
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
static inline uint16_t atlas_bf16(float value) {{
  uint32_t bits;
  memcpy(&bits, &value, sizeof bits);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}}
"""]
    for index, ((inputs, output), image, standalone) in enumerate(zip(ports, images, vpu, strict=True)):
        symbol = f"tile_image_{index}"
        parts.append(program_array(symbol, image))
        access = [f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_READ}}" for p in inputs]
        access.append(f"{{{output['address']}u, {output['bytes']}u, ATLAS_HOST_DEVICE_WRITE}}")
        parts.append(f"static const atlas_host_buffer tile_buffers_{index}[] = {{{', '.join(access)}}};")
        if standalone:
            continue
        calls = []
        for position, port in enumerate(inputs[:len(inputs) // 2 * 2]):
            operand, count = ("activation", rows) if position % 2 == 0 else ("weight", cols)
            offset = position // 2 * width
            calls.append(f"""  atlas_panel(ctx->operand, {operand}, stride, offset + {offset}u, {operand}_rows, {count}u);
  if (ctx->io.write(ctx->io.context, {port['address']}u, ctx->operand, {port['bytes']}u)) return -2;""")
        if len(inputs) % 2:
            seed = inputs[-1]
            calls.append(f"  if (ctx->io.write(ctx->io.context, {seed['address']}u, (const uint8_t *)ctx->result, {seed['bytes']}u)) return -2;")
        parts.append(f"""
static int atlas_tile_{index}(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
                             size_t stride, size_t offset, size_t activation_rows, size_t weight_rows) {{
{chr(10).join(calls)}
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs)+1}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, {output['address']}u, (uint8_t *)ctx->result, {output['bytes']}u) ? -2 : 0;
}}
""")
    return "\n".join(parts)


def _tile_calls(geometry, k, selected, panels):
    calls, offset = [], 0
    for index in selected:
        calls.append(f"""      status = atlas_tile_{index}(ctx, activation + row * {k}u, weight + col * {k}u,
                            {k}u, {offset}u, mr, nr);
      if (status) return status;""")
        offset += panels[index] * geometry.tile_k
    return "\n".join(calls)


def _linear(geometry, shape, linear, selected, panels, entry):
    m, n, k, spatial = shape
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    calls = _tile_calls(geometry, k, selected, panels)
    bias = linear.bias is not None
    scale_index = "channel" if _dtype(linear.rhs_exp)[1] == [n, 1] else "0"
    slot = (f"((pixel / {spatial}u) * {n}u + channel) * {spatial}u + pixel % {spatial}u"
            if spatial is not None else f"pixel * {n}u + channel")
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *activation = inputs[0], *weight = inputs[2];
  int32_t sx = *(const int32_t *)inputs[1];
  const int32_t *sw = inputs[3];
  const uint16_t *bias = {'inputs[4]' if bias else 'NULL'};
  uint16_t *result = outputs[0];
  int status;
  for (size_t row = 0; row < {m}u; row += {rows}u) {{
    const size_t mr = {m}u - row < {rows}u ? {m}u - row : {rows}u;
    for (size_t col = 0; col < {n}u; col += {cols}u) {{
      const size_t nr = {n}u - col < {cols}u ? {n}u - col : {cols}u;
{calls}
      for (size_t j = 0; j < nr; ++j) {{
        const size_t channel = col + j;
        const int64_t exponent = (int64_t)sx + sw[{scale_index}];
        if (exponent < -126 || exponent > 127) return -3;
        const float scale = atlas_float((uint32_t)(exponent + 127) << 23);
        const float addend = bias ? atlas_float((uint32_t)bias[channel] << 16) : 0.0f;
        for (size_t i = 0; i < mr; ++i) {{
          const size_t pixel = row + i;
          const size_t physical = (j / {group}u) * {rows * group}u + i * {group}u + j % {group}u;
          const float accumulator = atlas_float((uint32_t)ctx->result[physical] << 16);
          const uint16_t scaled = atlas_bf16(accumulator * scale);
          result[{slot}] = bias ? atlas_bf16(atlas_float((uint32_t)scaled << 16) + addend) : scaled;
        }}
      }}
    }}
  }}
  return 0;
}}
"""


def _vpu(geometry, index, ports, count, width, operands, entry):
    """Stream COUNT BF16 elements of each operand through a VPU image of WIDTH tiles per launch."""
    inputs, output = ports
    tile = geometry.result_bytes // 2
    slots = ", ".join(f"{port['address']}u" for port in sorted(inputs, key=lambda port: port["index"]))
    writes = "\n".join(
        f"""      if (live && ctx->io.write(ctx->io.context, slots[j * {operands}u + {i}u],
                                (const uint8_t *)(operand_{i} + start), live * 2u)) return -2;"""
        for i in range(operands))
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  {' '.join(f'const uint16_t *operand_{i} = inputs[{i}];' for i in range(operands))}
  uint16_t *result = outputs[0];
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


def _vpu_phase(design, geometry, binaries, row, op, out, tiles, entry):
    count = prod(op.results[0].type.get_shape())
    needed = -(-count // (geometry.result_bytes // 2))
    launches = -(-needed // vpu_image.max_tiles(row.sequence, geometry))
    width = -(-needed // launches)
    key = row.name, width
    if key not in tiles:
        index = len(tiles)
        image, (inputs, outputs) = vpu_image.compile_image(row.sequence, width, design, geometry, binaries,
                                                              out / f"vpu-{index}")
        tiles[key] = index, image, (inputs, dict(outputs[0], bytes=width * geometry.result_bytes)), True
    index, _, ports, _ = tiles[key]
    operands = arity(row.sequence)
    dma_bytes = launches * (operands + 1) * width * geometry.result_bytes
    return _vpu(geometry, index, ports, count, width, operands, entry), launches, dma_bytes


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
    if type(shift) is not int or not -127 <= shift <= 127 or (shift and not isinstance(op, PVMatmulOp)):
        raise ValueError("unsupported attention readout shift")
    return prod(batch), m, n, k, shift, tuple(not shape for _, shape in exponents)


def _attention(geometry, shape, selected, panels, entry):
    batch, m, n, k, shift, shared = shape
    lhs_index, rhs_index = ("0" if whole else "matrix" for whole in shared)
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    calls = _tile_calls(geometry, k, selected, panels)
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *lhs = inputs[0], *rhs = inputs[2];
  const int32_t *lhs_exp = inputs[1], *rhs_exp = inputs[3];
  float *result = outputs[0];
  for (size_t matrix = 0; matrix < {batch}u; ++matrix) {{
    const uint8_t *activation = lhs + matrix * {m * k}u;
    const uint8_t *weight = rhs + matrix * {n * k}u;
    const int64_t exponent = (int64_t)lhs_exp[{lhs_index}] + rhs_exp[{rhs_index}] + ({shift});
    if (exponent < -126 || exponent > 127) return -3;
    const float scale = atlas_float((uint32_t)(exponent + 127) << 23);
    for (size_t row = 0; row < {m}u; row += {rows}u) {{
      const size_t mr = {m}u - row < {rows}u ? {m}u - row : {rows}u;
      for (size_t col = 0; col < {n}u; col += {cols}u) {{
        const size_t nr = {n}u - col < {cols}u ? {n}u - col : {cols}u;
        int status;
{calls}
        for (size_t i = 0; i < mr; ++i) {{
          for (size_t j = 0; j < nr; ++j) {{
            const size_t physical = (j / {group}u) * {rows * group}u + i * {group}u + j % {group}u;
            const float accumulator = atlas_float((uint32_t)ctx->result[physical] << 16);
            result[(matrix * {m}u + row + i) * {n}u + col + j] = accumulator * scale;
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
    return adapter, f"""
static atlas_authored_context driver;
const atlas_authored_hash_range merlin_deployment_hash_ranges[] = {{
  {hashes}
}};
const size_t merlin_deployment_hash_count = {len(outputs)}u;
int merlin_deployment_bind(atlas_host *host, atlas_tile_memory_io io, size_t polls) {{
  if (!host || !io.write || !io.read || !polls) return -1;
  int status = atlas_host_keep_images(host, NULL, 0, NULL, 0);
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
                     fixed=fixed, groups=groups, dtype="bf16",
                     code_index=writes.index(quantizer.results[0]),
                     exponent_index=writes.index(quantizer.results[1]))


def _attention_phase(design, geometry, adapter, operation, oot, tiles, onchip, entry):
    shape = _attention_contract(operation)
    batch, m, n, k = shape[:4]
    selected = _tiles(design, geometry, k, oot, tiles, onchip=onchip)
    return _attention(geometry, shape, selected, [key[0] for key in tiles], entry), (batch, m, n, len(selected))


def _linear_phase(design, geometry, adapter, operation, oot, tiles, onchip, entry):
    quantizer = operation.lhs_codes.owner
    if not isinstance(quantizer, QuantizeActOp):
        raise ValueError("authored linear requires a typed activation quantizer")
    shape = _linear_contract(adapter, quantizer, operation)
    m, n, k, _ = shape
    selected = _tiles(design, geometry, k, oot, tiles, onchip=onchip)
    return _linear(geometry, shape, operation, selected, [key[0] for key in tiles], entry), (1, m, n, len(selected))


_HOST_BUILDERS = {"quantize_act": _quantize_phase}
_DEVICE_BUILDERS = {"qlinear": _linear_phase, "qconv2d": _linear_phase,
                    "qk_matmul": _attention_phase, "pv_matmul": _attention_phase}


def publish_application(mixed, design, out, *, clock, binaries, runtime, onchip=False, target_memory=None):
    adapter, manifest = mixed.adapter, mixed.manifest
    geometry = TileABI.selected(design, binaries)
    if onchip:
        geometry = replace(geometry, input_base=SOC.memory_region("atlas_data").base)
    inputs = (*adapter.inputs, *adapter.constants)
    types = {slot: Param(slot, str(value.type.element_type), value.type.get_shape())
             for slot, value in adapter.slots.items() if hasattr(value.type, "get_shape")}
    phases, entries, sources, members, tiles = [], [], [], {}, {}
    host_temporaries = {}
    calls = [dict(placement="accelerator" if step.target == "device" else "host") for step in mixed.graph.steps]
    for index, (region, step) in enumerate(zip(manifest["regions"], mixed.graph.steps, strict=True)):
        ops = [adapter.nodes[key] for key in region["operations"]]
        entry = f"atlas_phase_{index}"
        reads = [adapter.slots[key] for key in step.inputs]
        writes = [adapter.slots[key] for key in step.outputs]
        implementation = adapter.intrinsics.get(region["operations"][0], ("",))[0] if len(ops) == 1 else ""
        row = family(implementation) or source_family(implementation)
        if row is not None and row.placement == "host":
            sources.append(_HOST_BUILDERS[row.name](entry, ops[0], writes))
            entries.append((entry, None))
        elif step.target == "device" and row is not None and row.sequence:
            if reads != list(vpu_match(ops[0])[1][0].inputs):
                raise ValueError("a VPU phase differs from its source operand order")
            source, launches, dma_bytes = _vpu_phase(design, geometry, binaries, row, ops[0], out.parent / "oot",
                                                     tiles, entry)
            sources.append(source)
            calls[index].update(family=row.name, launches_per_invocation=launches,
                                dma_bytes_per_invocation=dma_bytes,
                                source_sites=[site.data for site in ops[0].attributes["prov.original_sites"]])
            entries.append((entry, None))
        elif step.target == "device":
            if len(ops) != 1 or reads != list(ops[0].operands):
                raise ValueError("authored contraction differs from placed operand order")
            if row is None or row.placement != "device":
                raise ValueError("the Atlas device phase requires one typed contraction")
            source, (batch, m, n, segments) = _DEVICE_BUILDERS[row.name](
                design, geometry, adapter, ops[0], out.parent / "oot", tiles, onchip, entry)
            sources.append(source)
            calls[index]["launches_per_invocation"] = (batch * -(-m // geometry.tile_m)
                                                       * -(-n // geometry.tile_n) * segments)
            entries.append((entry, None))
        else:
            directory = out.parent / f"host-{index}"
            rv64, params, temporary_bytes = compile_region(
                directory, entry, reads, writes, ops, HostProfile.load(runtime.parent))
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
            phases.append(phase)
            members[f"handoff/{phase['rv64']}"] = rv64.read_bytes()
            members[f"handoff/{phase['native']}"] = native.read_bytes()
            entries.append((entry, params))
            if temporary_bytes:
                host_temporaries[entry] = temporary_bytes
    if not tiles:
        raise ValueError("the authored deployment needs an Atlas device contraction")
    _, images, ports, vpu = zip(*tiles.values(), strict=True)
    driver = static_driver(mixed.graph, inputs=inputs, returns=adapter.returns, types=types, entries=entries,
                           host_temporaries=host_temporaries)
    placement, plans, workspace, params, offsets = _layout(adapter, types, images, ports, clock=clock,
                                                         workspace_bytes=driver.workspace_bytes, calls=calls, onchip=onchip,
                                                         target_memory=target_memory)
    mapped = {row["id"]: row["address"] for row in placement["inputs"]}
    mapped.update({key: placement["parameters"]["address"] + offset for key, offset in offsets.items()})
    header, binding = _driver(placement, workspace, [mapped[key] for key in inputs])
    headers = runtime_headers(runtime)
    combined_h = (headers["atlas_host_layout.h"] + headers["atlas_host.h"].replace('#include "atlas_host_layout.h"', ""))
    source = '#include "deployment_adapter.h"\n' + (runtime / "atlas_host.c").read_text().replace('#include "atlas_host.h"', "")
    source += driver.source + _tile_source(geometry, images, ports, vpu) + "\n".join(sources) + binding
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
