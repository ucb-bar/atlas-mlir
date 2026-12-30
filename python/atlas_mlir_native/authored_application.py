from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
import shlex
import subprocess
import sys
from math import prod
from pathlib import Path

import numpy as np

from merlin.runtime.abi import POINTER_LIST_ABI, Param
from merlin.runtime.artifact import llvm_tool, link_input
from merlin.runtime.host_phase import HostProfile
from merlin.runtime.native import rename_phase
from merlin.runtime.static import static_driver
from xdsl.dialects.math import FmaOp
from xdsl.dialects.tensor import ExtractSliceOp, InsertSliceOp

from atlas_mlir.deploy_placed import direct_ports, panel_grid
from atlas_mlir.toolchain import data_root

from .authored_host import compile_region, constant_results, constant_values
from .c_runtime import IMAGE_SECTION, program_array, runtime_headers
from .deployment_platform import DDR_ALIGNMENT, PARAMETER_SECTION, RESIDENT_SECTION, WINDOW_SECTION
from .launch_link import (
    KEPT, SLOT_BYTES, ConstantSlots, in_place, launch_groups, link_launch, only_launched, place_launches, symbol)
from .memory_windows import dma_span_in_window
from .mixed import digest
from .mixed_authored import _literals
from .soc import HOST_STACK_BYTES, SOC, deployment_ddr
from .source_ops import PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp
from .tile_abi import TileABI
from .static_quantize import emit_pack

# A poll takes about 240 host cycles, so the host waits some 24 s for a launch at 500 MHz. IMAGE_MAX_CYCLES
# bounds a launch in Penguin.
MAX_POLLS = 50_000_000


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
            tiles[key] = index, raw, _tile_ports(abi, geometry, panels, seeded)
        selected.append(tiles[key][0])
    return selected


def _align(size, alignment=64):
    return -(-size // alignment) * alignment


def _covers_rows(rows, base, size):
    return size == 64 * len(rows) and all(at == base + 64 * i for i, at in enumerate(sorted(rows)))


class _LayoutOverflow(ValueError):
    """The application does not fit with shared input slots or direct stores."""


def _layout(public_inputs, returns, constants, types, images, ports, *, clock, workspace_bytes, calls, onchip, target_memory=None,
            arena=b""):
    # Every image has its frame at one base, which is its lowest port. A looped image keeps its bias rows there, and
    # in a joined launch any port can come first.
    base = min(port.get("staging", port["address"]) for image in ports for side in image for port in side)
    overflow = ValueError
    if any("source_rows" in port for inputs, _ in ports for port in inputs):
        overflow = _LayoutOverflow
        # Packing the first port elsewhere can leave the next one partway into the first page.
        base -= base % DDR_ALIGNMENT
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
    # The read-only constants of the images end the DDR, and the window ends where they start.
    end = memory.end - len(arena)
    window = dict(address=base, bytes=end - base)
    extent, reservations, image_rows, plans, written = 0, [], [], [], []

    for index, ((inputs, outputs), raw) in enumerate(zip(ports, images, strict=True)):
        folder = f"tiles/{index}"
        held = {i: (p["staging"], 2048) if "staging" in p else (p["address"], p["bytes"])
                for i, p in enumerate([*inputs, *outputs]) if i >= len(inputs) or p["address"] < end and "step" not in p}
        if (any(at + size > end for at, size in held.values())
                or any(p["address"] + p["bytes"] > memory.end for p in [*inputs, *outputs])):
            raise overflow(f"a port of {folder} leaves the device window")
        extent = max([extent, *(at + size - base for at, size in held.values())])
        reservations.extend(dict(name=f"{folder}/{i}", address=at, bytes=size) for i, (at, size) in held.items())
        image_rows.append(dict(path=f"{folder}/program.bin", bytes=len(raw), sha256=sha256(raw).hexdigest(),
                               capacity_bytes=imem.capacity_bytes, imem_offset_bytes=0,
                               upload_convention="counted_ensure_loaded"))
        ranges = [(p["address"] + offset, 64) for p in outputs if "staging" in p
                  for offset in range(0, p["bytes"], p["step"])]
        written.extend(at for at, _ in ranges)
        ranges.extend((p["address"], p["bytes"]) for p in outputs if "staging" not in p)
        sizes = [size for _, size in ranges]
        footprint = dict(output_bytes=sizes[0]) if len(set(sizes)) == 1 else dict(output_payload_bytes=sizes)
        plans.append(dict(schema="atlas.oot.tile-abi.v1", input_addresses=[p["address"] for p in inputs],
                          input_payload_bytes=[p["bytes"] for p in inputs],
                          output_addresses=[at for at, _ in ranges], **footprint))
        if packed := [i for i, port in enumerate(inputs) if port.get("packed") or "source_rows" in port]:
            plans[-1]["packed_inputs"] = packed
    cursor, allocations = _align(extent), []

    def allocate(name, count, role):
        nonlocal cursor
        row = dict(name=name, bytes=count, address=base + cursor, alignment=64, role=role)
        allocations.append(row)
        cursor = _align(cursor + count)
        return row

    def public(slot, index, role):
        dtype, shape = types[slot].element, list(types[slot].shape)
        dtype = "bool" if dtype == "i1" else dtype
        row = allocate(f"{role}:{slot}", types[slot].nbytes, f"public_{role}")
        return dict(**row, id=slot, index=index, layout="dense", endianness="little", ownership="caller",
                    type=dict(dtype=dtype, shape=shape, numerical_policy="raw-bit-pattern"))

    # The inputs follow the ports, so their places are known before the launches are linked.
    inputs = [dict(**public(slot, i, "input"), path=f"inputs/input_{i:03d}.bin")
              for i, slot in enumerate(public_inputs)]
    if written:
        overflow = _LayoutOverflow
        cursor = _align(cursor, SLOT_BYTES)  # A loop can name its output with one LUI.
    else:
        workspace = allocate("workspace", workspace_bytes, "application_workspace")
    outputs = [public(slot, i, "output") for i, slot in enumerate(returns)]
    if written:
        workspace = allocate("workspace", workspace_bytes, "application_workspace")
        output, = outputs
        if not _covers_rows(written, output["address"], output["bytes"]):
            raise ValueError("direct stores do not cover the public output")
    params, offsets = bytearray(), {}
    for slot, value in constants.items():
        offsets[slot] = len(params)
        params.extend(value.tobytes(order="C"))
        params.extend(bytes(_align(len(params)) - len(params)))
    params = params or bytes(64)  # The loader expects one read-only parameter load.
    parameters = dict(**allocate("parameters", len(params), "immutable_parameters"), path="handoff/parameters.bin",
                      sha256=sha256(params).hexdigest())
    image_bytes = sum(_align(row["bytes"], 16) for row in image_rows)
    if cursor + image_bytes > window["bytes"]:
        target = "device scratchpad" if onchip else "DDR window"
        raise overflow(f"OOT application and instruction images exceed the {target}")
    provider = dict(window=window, host_allocation=host, host_map=host_map, allocation_alignment=64,
                    window_section=WINDOW_SECTION, parameter_section=PARAMETER_SECTION, image_section=IMAGE_SECTION,
                    sys_clk_freq_hz=clock, images=image_rows, reservations=reservations)
    deployment = dict(schema="merlin.onchip_deployment.v1", placement="onchip" if onchip else "oot_fixed_window",
                      host_linker_abi="symbolic_reservations_v1", host_allocation=host, host_map=host_map,
                      inputs=inputs, outputs=outputs, hash_ranges=outputs, allocations=allocations,
                      provider=provider, window=window, parameters=parameters, max_polls=MAX_POLLS,
                      calls=calls,
                      window_required_bytes=cursor, window_image_reserve_bytes=image_bytes)
    if target_memory is not None:
        deployment["target_memory"] = target_memory
    if arena:
        provider["resident_section"] = RESIDENT_SECTION
        row = dict(address=end, bytes=len(arena), sha256=sha256(arena).hexdigest())
        deployment["resident"] = dict(row, path="handoff/resident.bin", loads=[dict(row, name="constants")])
    return deployment, plans, workspace, bytes(params), offsets


def _tile_source(geometry, images, ports):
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
    for index, ((inputs, output), image) in enumerate(zip(ports, images, strict=True)):
        symbol = f"tile_image_{index}"
        parts.append(program_array(symbol, image))
        access = [f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_READ}}" for p in inputs]
        access.append(f"{{{output['address']}u, {output['bytes']}u, ATLAS_HOST_DEVICE_WRITE}}")
        parts.append(f"static const atlas_host_buffer tile_buffers_{index}[] = {{{', '.join(access)}}};")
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
  uint64_t begin = atlas_host_now(ctx->host);
{chr(10).join(calls)}
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs)+1}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  if (ctx->io.read(ctx->io.context, {output['address']}u, (uint8_t *)ctx->result, {output['bytes']}u)) return -2;
  ctx->host->timings.call_ticks += atlas_host_now(ctx->host) - begin;
  return 0;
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
    refusals = "".join(f"  for (size_t i = 0; i < {row['bytes'] // 8}u; ++i)  /* no sine was measured for another step */\n"
                       f"    if (((const uint64_t *){_address(row['address'])})[i] > {row['last_step']}u) return -4;\n"
                       for row in deployment["inputs"] if "last_step" in row)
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
{refusals}  static const void *const inputs[] = {{{', '.join(_address(addr) for addr in sources)}}};
  static void *const outputs[] = {{{', '.join(_address(row['address']) for row in outputs)}}};
  return merlin_forward(&driver, inputs, outputs, {_address(workspace['address'])}, {workspace['bytes']}u);
}}
"""


def _host_objects(directory, rv64, entry, phases, members, *, temporary_bytes=0, ops=()):
    objcopy = llvm_tool("llvm-objcopy")
    rv64 = rename_phase(rv64, directory, entry, objcopy)

    native_dir = directory / "native"
    native_dir.mkdir()
    (native_dir / "host.llvm.mlir").write_bytes((directory / "host.llvm.mlir").read_bytes())
    record = json.loads((directory / "compile.json").read_text())
    compiler = shlex.split(os.environ.get("ATLAS_AUTHORED_HOST_CC", "cc"))
    triple = subprocess.check_output([*compiler, "-dumpmachine"], text=True).strip()
    native = link_input(native_dir, record, parameter_count=2 + bool(temporary_bytes), abi=POINTER_LIST_ABI,
                        target_triple=triple, object_flags=_native_object_flags(triple, ops))
    native = rename_phase(native, native_dir, entry, objcopy)
    phase = dict(entry=entry, rv64=f"{entry}.rv64.o", native=f"{entry}.native.o")
    phases.append(phase)
    members[f"handoff/{phase['rv64']}"] = rv64.read_bytes()
    members[f"handoff/{phase['native']}"] = native.read_bytes()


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
        if len(ops) == 1 and isinstance(ops[0], QuantizeActOp):
            quantizer = ops[0]
            fixed, groups = _quantizer_contract(quantizer)
            sources.append(emit_pack(entry, count=prod(quantizer.input.type.get_shape()),
                                     fixed=fixed, groups=groups, dtype="bf16",
                                     code_index=writes.index(quantizer.results[0]),
                                     exponent_index=writes.index(quantizer.results[1])))
            entries.append((entry, None))
        elif step.target == "device":
            if len(ops) != 1 or reads != list(ops[0].operands):
                raise ValueError("authored contraction differs from placed operand order")
            operation = ops[0]
            if isinstance(operation, (QKMatmulOp, PVMatmulOp)):
                shape = _attention_contract(operation)
                batch, m, n, k = shape[:4]
                selected = _tiles(design, geometry, k, out.parent / "oot", tiles, onchip=onchip)
                sources.append(_attention(geometry, shape, selected, [key[0] for key in tiles], entry))
            elif isinstance(operation, (QLinearOp, QConv2DOp)):
                quantizer = operation.lhs_codes.owner
                if not isinstance(quantizer, QuantizeActOp):
                    raise ValueError("authored linear requires a typed activation quantizer")
                shape = _linear_contract(adapter, quantizer, operation)
                m, n, k, _ = shape
                batch = 1
                selected = _tiles(design, geometry, k, out.parent / "oot", tiles, onchip=onchip)
                sources.append(_linear(geometry, shape, operation, selected, [key[0] for key in tiles], entry))
            else:
                raise ValueError("the Atlas device phase requires one typed contraction")
            calls[index]["launches_per_invocation"] = (batch * -(-m // geometry.tile_m)
                                                       * -(-n // geometry.tile_n) * len(selected))
            entries.append((entry, None))
        else:
            directory = out.parent / f"host-{index}"
            rv64, params, temporary_bytes = compile_region(
                directory, reads, writes, ops, HostProfile.load(runtime.parent))
            _host_objects(directory, rv64, entry, phases, members, temporary_bytes=temporary_bytes, ops=ops)
            entries.append((entry, params))
            if temporary_bytes:
                host_temporaries[entry] = temporary_bytes
    if not tiles:
        raise ValueError("the authored deployment needs an Atlas device contraction")
    _, images, ports = zip(*tiles.values(), strict=True)
    driver = static_driver(mixed.graph, inputs=inputs, returns=adapter.returns, types=types, entries=entries,
                           host_temporaries=host_temporaries, pointer_lists=True, results_in_place=True)
    _publish(out, runtime, adapter.inputs, adapter.returns, adapter.constants, types, inputs, driver, images,
             [(args, [result]) for args, result in ports], clock=clock, onchip=onchip, target_memory=target_memory,
             calls=calls, phases=phases, members=members,
             implementation=_tile_source(geometry, images, ports) + "\n".join(sources),
             identity={"mixed_sha256": mixed.program_sha256})


def _publish(out, runtime, public, returns, constants, types, inputs, driver, images, ports, *,
             clock, onchip, target_memory, calls, phases, members, implementation, identity, arena=b"", last_steps={}, objects=()):
    placement, plans, workspace, params, offsets = _layout(public, returns, constants, types, images, ports, clock=clock,
                                                         workspace_bytes=driver.workspace_bytes, calls=calls, onchip=onchip,
                                                         target_memory=target_memory, arena=arena)
    for directory, rv64, entry, size in objects:
        _host_objects(directory, rv64, entry, phases, members, temporary_bytes=size)
    for row in placement["inputs"]:
        if row["id"] in last_steps:
            row["last_step"] = last_steps[row["id"]]
    mapped = {row["id"]: row["address"] for row in placement["inputs"]}
    mapped.update({key: placement["parameters"]["address"] + offset for key, offset in offsets.items()})
    header, binding = _driver(placement, workspace, [mapped[key] for key in inputs])
    headers = runtime_headers(runtime)
    combined_h = (headers["atlas_host_layout.h"] + headers["atlas_host.h"].replace('#include "atlas_host_layout.h"', ""))
    source = '#include "deployment_adapter.h"\n' + (runtime / "atlas_host.c").read_text().replace('#include "atlas_host.h"', "")
    source += driver.source + implementation + binding
    members.update({
        "deployment.json": placement, "application-c.json": {},
        "handoff/abi.json": {"source": "capsule_combined.c", "header": "capsule_combined.h", "host_phases": phases},
        "handoff/capsule_combined.c": source.encode(), "handoff/capsule_combined.h": combined_h.encode(),
        "handoff/deployment_adapter.h": header.encode(), "handoff/parameters.bin": params,
        **({"handoff/resident.bin": arena} if arena else {}),
    })
    for index, (image, plan) in enumerate(zip(images, plans, strict=True)):
        members[f"tiles/{index}/program.bin"] = image
        members[f"tiles/{index}/execution_plan.json"] = plan
    inventory = {name: _write(out, name, value) for name, value in members.items()}
    _write(out, "manifest.json", {"schema": "atlas.oot.application.v1", **identity,
                                  "stage_artifacts": inventory})


# A panel has rows of 64 bytes, and a BF16 tile has two halves in each. The port of such a tile has all first halves, then
# all second halves. With the runtime's direct callbacks a port is plain memory, so a panel goes to and from it with no
# buffer or fence of its own. The fence that atlas_host_start makes before the start write and the one that
# atlas_host_poll makes after the halt order these copies. Other callbacks get the same halves from a buffer.
_TRANSFER = """
#ifndef ATLAS_FILL_UNREAD
#define ATLAS_FILL_UNREAD 0
#endif
typedef struct { atlas_host *host; atlas_tile_memory_io io; size_t polls; } atlas_authored_context;
typedef uint64_t __attribute__((may_alias)) atlas_tile_word;
/* The steps are the bytes from a row to the next and from a first half to its second. The two spans may not overlap, and
   the layout keeps ports and panels apart. Two whole rows are read before they are written, so that the host waits for
   their two cache lines together. More rows at a time are slower where rows are 4 KiB apart, since they share one set of
   the data cache and throw each other out. That order is for speed only, and any other gives the same bytes. */
static void copy_rows(uint8_t *to, size_t to_row, size_t to_half, const uint8_t *from, size_t from_row, size_t from_half,
                      size_t rows, size_t half_bytes) {
  enum { WORD = sizeof(atlas_tile_word) };
  /* The host traps on a word that is not aligned, and a row of a public tensor may have any size. */
  int words = half_bytes == 4 * WORD && !(((uintptr_t)to | (uintptr_t)from | to_row | from_row) & (WORD - 1));
  for (; words && rows >= 2; rows -= 2, to += 2 * to_row, from += 2 * from_row) {
    const atlas_tile_word *in = (const void *)from, *in_half = (const void *)(from + from_half);
    const atlas_tile_word *next = (const void *)(from + from_row), *next_half = (const void *)(from + from_row + from_half);
    atlas_tile_word a = in[0], b = in[1], c = in[2], d = in[3];
    atlas_tile_word e = in_half[0], f = in_half[1], g = in_half[2], h = in_half[3];
    atlas_tile_word i = next[0], j = next[1], k = next[2], l = next[3];
    atlas_tile_word m = next_half[0], n = next_half[1], o = next_half[2], p = next_half[3];
    atlas_tile_word *out = (void *)to, *out_half = (void *)(to + to_half);
    out[0] = a, out[1] = b, out[2] = c, out[3] = d;
    out_half[0] = e, out_half[1] = f, out_half[2] = g, out_half[3] = h;
    out = (void *)(to + to_row), out_half = (void *)(to + to_row + to_half);
    out[0] = i, out[1] = j, out[2] = k, out[3] = l;
    out_half[0] = m, out_half[1] = n, out_half[2] = o, out_half[3] = p;
  }
  /* Different word offsets make the board memcpy copy one byte at a time. BF16 panels still allow halfwords. */
  if (!words && half_bytes == 32 && !(((uintptr_t)to | (uintptr_t)from | to_row | from_row | to_half | from_half) & 1)) {
    typedef uint16_t __attribute__((may_alias)) element;
    for (; rows; --rows, to += to_row, from += from_row) {
      const element *a = (const void *)from, *b = (const void *)(from + from_half);
      element *x = (void *)to, *y = (void *)(to + to_half);
      #pragma GCC unroll 16
      for (size_t i = 0; i < 16; ++i) {
        x[i] = a[i];
        y[i] = b[i];
      }
    }
    return;
  }
  for (; rows; --rows, to += to_row, from += from_row) {
    memcpy(to, from, half_bytes);
    memcpy(to + to_half, from + from_half, half_bytes);
  }
}
static void copy_panel(uint8_t *to, const uint8_t *from, size_t bytes) {
  size_t whole = bytes / 64 * 64;
  copy_rows(to, 64, 32, from, 64, 32, bytes / 64, 32);
  memcpy(to + whole, from + whole, bytes - whole);
}
/* Without ROWS a panel has the same bytes in its port. With them, BYTES is half a row, and STEP is the bytes from a row of
   the host's memory to the next. The port has whole rows if WHOLE, and else all first halves before the second ones. Only the
   first USED rows, or bytes without ROWS, move. A write clears the rest of the port. A tile may come in pieces of rows. This
   one then starts at row START, and the last one, without MORE, clears and sends the port. */
static int transfer(atlas_authored_context *ctx, uintptr_t base, uint8_t *tile, int write, size_t rows, size_t bytes,
                    size_t used, size_t step, int whole, size_t start, int more) {
  static _Alignas(atlas_tile_word) uint8_t staged[%d];
  int direct = ctx->io.write == atlas_host_direct_memory_write && ctx->io.read == atlas_host_direct_memory_read;
  uint8_t *port = direct ? (uint8_t *)base : staged;
  size_t half = rows * bytes, row = whole ? 2 * bytes : bytes, apart = whole ? bytes : half;
  if (!rows && direct) {
    copy_panel(write ? port : tile, write ? tile : port, used);
    if (write) memset(port + used, 0, bytes - used);
    return 0;
  }
  if (!rows && write && used < bytes) {
    memcpy(staged, tile, used);
    memset(staged + used, 0, bytes - used);
    return ctx->io.write(ctx->io.context, base, staged, bytes) ? -2 : 0;
  }
  if (!rows) return (write ? ctx->io.write(ctx->io.context, base, tile, used)
                           : ctx->io.read(ctx->io.context, base, tile, used)) ? -2 : 0;
  if (write) {
    copy_rows(port + start * row, row, apart, tile, step, bytes, used, bytes);
    if (more) return 0;
    for (size_t at = 0; at < 2 * half; at += whole ? 2 * half : half)
      memset(port + at + (start + used) * row, 0, (rows - start - used) * row);
    return !direct && ctx->io.write(ctx->io.context, base, staged, 2 * half) ? -2 : 0;
  }
  size_t part = whole || used == rows ? 2 * half : half;
  for (size_t at = 0; !direct && at < 2 * half; at += part)
    if (ctx->io.read(ctx->io.context, base + at, staged + at, used == rows ? part : used * row)) return -2;
  copy_rows(tile, step, bytes, port, row, apart, used, bytes);
  return 0;
}
"""


# The output is joined from the ports of the last launch, and a launch does not copy these tiles.
_JOIN = """
typedef struct { uint32_t port, whole, row, all, first, step, rows, bytes; } atlas_joined;
static void join(uint8_t *out, void *const *tiles, const atlas_joined *part, size_t count) {
  for (size_t i = 0; i < count; ++i, ++part) {
    const uint8_t *from = tiles[i];
    size_t row = part->row, half = row / 2, apart = half;
    if (part->port) from = (const uint8_t *)(uintptr_t)part->port;
    if (part->port && !part->whole) row = half, apart = part->all * half;
    if (part->bytes == 2 * half) copy_rows(out + part->first, part->step, half, from, row, apart, part->rows, half);
    else for (size_t at = 0, left = part->bytes < half ? part->bytes : half; at < part->rows; ++at) {
      memcpy(out + part->first + at * part->step, from + at * row, left);
      memcpy(out + part->first + at * part->step + left, from + at * row + apart, part->bytes - left);
    }
  }
}
"""


# As join, for tiles whose columns are planes of the output. Each run of rows goes to its places in the planes.
_TURN = """
typedef struct { uint32_t port, whole, row, all; } atlas_turned_tile;
typedef struct { uint32_t tile, row, rows, plane, columns, place, step; } atlas_turned;
/* Shuttle's four-way L1D has 64 sets of 64 bytes. Leave room for reads by keeping the 16 stores in distinct
   sets at any alignment. Two planes can share a set if their distance comes within a line of a whole way. */
static int separate_planes(size_t size) {
  enum { line = 64, way = 64 * line };
  for (size_t j = 1; j < 16; ++j) {
    size_t distance = j * size * sizeof(uint16_t) % way;
    if (distance < line || way - distance < line) return 0;
  }
  return 1;
}
static void turn(uint16_t *out, size_t size, void *const *tiles, const atlas_turned_tile *tile, const atlas_turned *run,
                 size_t count) {
  int group = separate_planes(size);
  for (; count; --count, ++run) {
    const atlas_turned_tile *t = tile + run->tile;
    const uint16_t *from = tiles[run->tile];
    size_t half = t->row / 2, row = t->row, apart = half;
    if (t->port) from = (const uint16_t *)(uintptr_t)t->port;
    if (t->port && !t->whole) row = half, apart = t->all * half;
    for (size_t column = 0; column < run->columns;) {
      const uint16_t *in = from + run->row * row + (column < half ? column : apart + column - half);
      uint16_t *to = out + (run->plane + column) * size + run->place;
      /* Read a half-row together, without crossing the gap between halves in a port. */
      if (group && half == 16 && !(column & 15) && run->columns - column >= 16) {
        for (size_t left = run->rows; left; --left, in += row, to += run->step) {
          #pragma GCC unroll 16
          for (size_t j = 0; j < 16; ++j) to[j * size] = in[j];
        }
        column += 16;
      } else {
        for (size_t left = run->rows; left; --left, in += row, to += run->step) *to = *in;
        ++column;
      }
    }
  }
}
"""


# One table and one loop for all operands of a launch. A statement for each would take the launch's function past the
# reach of a jump, 1 MiB on RV64. The model check fills the bytes that a result leaves out with 0xff.
_MOVE = """
/* As transfer has them. The first row stands FIRST bytes into the memory that pointer TILE of the launch names. Operands of
   one port that follow each other are the pieces of its tile. */
typedef struct { uint32_t port, rows, bytes, used, tile, first, step, whole; } atlas_operand;
static int move(atlas_authored_context *ctx, const atlas_host_buffer *ports, const atlas_operand *operand, size_t count,
                void *const *tiles, int write) {
  size_t start = 0;
  for (size_t i = 0; i < count; ++i, ++operand) {
    int more = i + 1 < count && operand[1].port == operand->port;
    size_t unit = operand->rows ? 2u * operand->bytes : 1u, all = operand->rows ? operand->rows : operand->bytes;
    if (ATLAS_FILL_UNREAD && !write)
      memset((uint8_t *)tiles[operand->tile] + unit * operand->used, 0xff, unit * (all - operand->used));
    if (transfer(ctx, ports[operand->port].address, (uint8_t *)tiles[operand->tile] + operand->first, write, operand->rows,
                 operand->bytes, operand->used, operand->step, (int)operand->whole, start, more)) return -2;
    start = more ? start + operand->used : 0;
  }
  return 0;
}
"""


def _used_rows(value, seen):
    """Return how many of the first rows of VALUE its users read. SEEN keeps the answer for each value.

    A slice and an insert read what their own users do, and Merlin writes each join as inserts. Any other operation reads
    every row.
    """
    if value not in seen:
        shape, used = value.type.get_shape() or (1,), 0
        for use in value.uses:
            op, need = use.operation, shape[0]
            if isinstance(op, (ExtractSliceOp, InsertSliceOp)) and not (op.offsets or op.sizes or op.strides):
                first, size, step = (p.get_values()[0] for p in (op.static_offsets, op.static_sizes, op.static_strides))
                insert, kept = isinstance(op, InsertSliceOp), _used_rows(op.result, seen)
                if insert and use.index:  # The tensor that the slice goes into.
                    need = kept
                elif step == 1 and len(op.result.type.get_shape()) == len(shape):
                    need = kept - first if insert else first + min(size, kept)
            used = max(used, min(shape[0], need))
        seen[value] = used
    return seen[value]


def _result_rows(value, group, last, joined, formals, seen, relayed=frozenset()):
    """Return how many of the first rows of a launch result the host reads. The operations of GROUP are the launch.

    LAST returns the tiles of the entry, and JOINED has the rows of each that the output keeps, or nothing if it keeps
    all. FORMALS has the arguments of each host region. Another launch gets the whole tile from the host, unless the
    (value, call) pair is in RELAYED.
    """
    rows, *_ = value.type.get_shape() or (1,)
    used = 0
    for use in value.uses:
        op = use.operation
        if op is last and joined:
            used = max(used, joined[use.index])
        elif op is not last and symbol(op) in formals:
            used = max(used, _used_rows(formals[symbol(op)][use.index], seen))
        elif op not in group and (value, op) not in relayed:
            used = rows
    return used


def _placed_source(entry, launch, rows, cleared, unread, sources=None, left=()):
    """Move the logical operands of one launch through its physical ports.

    SOURCES has the pieces of each input as (pointer, first byte, bytes from row to row, rows). The bytes from row to row are
    None for a tile of its own, which is one piece.
    The last CLEARED bytes of each input are zero and not in the host's tile. Nothing reads the last UNREAD bytes of a result.
    The results whose numbers are in LEFT stay in their ports for the join of the output.
    """
    reads, stored = [port for _, port in launch.inputs], launch.stored
    access = [f"{{{port['address']}u, {port['bytes']}u, ATLAS_HOST_DEVICE_{direction}}}" for direction, ports in
              (("READ", reads), ("WRITE", stored), ("READ", [port for _, port in launch.relayed])) for port in ports]
    # The host reads some of the stored ports, each at its own place in the table.
    place = {port["address"]: len(reads) + i for i, port in enumerate(stored)}

    def operands(ports, places, unread, sources, *, inputs=False):
        for port, i, skip, pieces in zip(ports, places, unread, sources, strict=True):
            size = port.get("logical_bytes", port["bytes"])
            halves = port["layout"] == "bf16_column_halves"
            for tile, first, step, count in pieces:
                # A row of column halves moves as a whole, and so does one that stands in a larger tensor.
                row = ((0, port["bytes"] if inputs else size, size - skip) if step is None and not halves else
                       (rows, size // (2 * rows), rows - skip // (size // rows) if step is None else count))
                yield f"{{{', '.join(map(str, (i, *row, tile, first, size // rows if step is None else step, int(not halves))))}}}"

    results, alone = [port for _, port in launch.outputs], lambda ports: [[(i, 0, None, None)] for i in range(len(ports))]
    writes = list(operands(results, [place[port["address"]] for port in results], unread, alone(results)))
    moved = list(operands(reads, range(len(reads)), cleared, sources or alone(reads), inputs=True))
    writes = [w for i, w in enumerate(writes) if i not in left]
    symbol = f"{entry}_image"
    return program_array(symbol, launch.code) + f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  static const atlas_host_buffer ports[] = {{{', '.join(access)}}};
  static const atlas_operand reads[] = {{{', '.join(moved)}}};
  static const atlas_operand writes[] = {{{', '.join(writes) or '{0}'}}};
  atlas_authored_context *ctx = context;
  uint64_t begin = atlas_host_now(ctx->host);
  if (move(ctx, ports, reads, {len(moved)}, (void *const *)inputs, 1)) return -2;
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, ports, sizeof(ports) / sizeof(ports[0]));
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  if (move(ctx, ports, writes, {len(writes)}, outputs, 0)) return -2;
  ctx->host->timings.call_ticks += atlas_host_now(ctx->host) - begin;
  return 0;
}}
"""


def _device_bytes(value, port, rows):
    """Return the bytes of a constant VALUE as the port holds them. `transfer` gives a live tile the same form."""
    data = value.tobytes(order="C")
    if len(data) != port.get("logical_bytes", port["bytes"]):
        raise ValueError(f"a constant of {len(data)} bytes does not fill its port")
    if port["layout"] == "bf16_column_halves":
        data = np.frombuffer(data, np.uint8).reshape(rows, 2, -1).transpose(1, 0, 2).tobytes()
    return data.ljust(port["bytes"], b"\0")


def _panel_places(record, panels):
    """Return the bytes of a logical row, those of a panel's row, and (top, left, rows, columns) of each panel.

    Equal panels tile the logical tensor row-major. Input tails are zero, and output tails are dropped.
    """
    rows, width, height, span = panel_grid((record,), panels)
    count = -(-width // span)
    places = [(k // count * height, k % count * span) for k in range(len(panels))]
    return width, span, [(top, left, min(height, rows - top), min(span, width - left)) for top, left in places]


def _standing_panels(record, panels):
    """Return (first byte, bytes from row to row, rows) for each panel whose rows stand whole in the logical tensor, or None."""
    width, span, places = _panel_places(record, panels)
    return [(top * width + left, width, valid) if cols == span and len(panel.shape) == 2 else None
            for panel, (top, left, valid, cols) in zip(panels, places, strict=True)]


def _input_rows(block, regions, views, public):
    """The complete tiles whose pieces all come from public inputs."""
    rows = {v: [(slot, 0, 64, 32)] for v, slot in public.items()
            if v.type.get_shape() == (32, 32) and v.type.element_type.size == 2}
    rows |= views | {v: [(public.get(op.arguments[i]), *piece) for i, *piece in pieces]
                     for op in list(block.ops)[:-1] if symbol(op) in regions
                     for v, pieces in zip(op.results, regions[symbol(op)]["source_rows"], strict=True) if pieces}
    return {v: tuple(pieces) for v, pieces in rows.items()
            if all(slot for slot, *_ in pieces) and sum(p[-1] for p in pieces) == v.type.get_shape()[0]}


def _standing(rows):
    """One transfer routine can step up to 512 KiB between aligned rows of one input."""
    return {v: (slot, first, step) for v, ((slot, first, step, _), *rest) in rows.items()
            if not rest and 0 <= step <= 1 << 19 and not (first | step) % 32}


def _split_source(record, panels, kept):
    """Copy those panels of a public tensor whose numbers are in KEPT, in their order."""
    width, span, places = _panel_places(record, panels)
    copies = []
    for k, i in enumerate(kept):
        top, left, valid, cols = places[i]
        copies.append(f"  memset(outputs[{k}], 0, {panels[i].nbytes}u);\n"
                      f"  for (size_t i = 0; i < {valid}u; ++i) memcpy((uint8_t *)outputs[{k}] + i * {span}u, "
                      f"(const uint8_t *)inputs[0] + (i + {top}u) * {width}u + {left}u, {cols}u);")
    return f"""
int split_inputs(void *context, const void *const *inputs, void *const *outputs) {{
  (void)context;
{chr(10).join(copies)}
  return 0;
}}
"""


def _held_ports(results, join):
    """Return the ports of those (value, port) RESULTS of the last launch that nothing but JOIN reads."""
    return {v: port for v, port in results if all(use.operation is join for use in v.uses)}


def _short_ports(launch, views, join, parts):
    """Restrict output stores to the last join and input loads to proven zero padding."""
    from .compact_transfers import live_lines

    def tile(value, port):
        return (value.type.get_shape() == (32, 32) and port["bytes"] == 2048
                and port.get("logical_bytes", 2048) == 2048 and "step" not in port
                and port["layout"] in ("row_major", "bf16_column_halves"))

    for value, port in launch.inputs:
        if tile(value, port) and value in views and "source_rows" not in port:
            # The host transfer zeroes the suffix after the last piece.
            rows = sum(piece[-1] for piece in views[value])
            if 0 < rows < 32:
                yield False, port["address"], 2048, live_lines(rows, 64, port["layout"] == "bf16_column_halves")
    if join is None:
        return
    held = _held_ports(launch.outputs, join)
    masks = {}
    for value, (_, _, rows, width) in zip(join.arguments, parts, strict=True):
        if value in held and tile(value, port := held[value]):
            mask = live_lines(rows, width, port["layout"] == "bf16_column_halves")
            masks[port["address"]] = masks.get(port["address"], 0) | mask
    for address, mask in masks.items():
        if mask.bit_count() < 64:
            yield True, address, 2048, mask


def _output_rows(join, parts, size):
    """Map exclusively returned tiles to rows that partition the output."""
    destinations, spans = {}, []
    for tile, (first, step, rows, width) in zip(join.arguments, parts, strict=True):
        if (tile in destinations or any(use.operation is not join for use in tile.uses)
                or tile.type.get_shape() != (32, 32) or str(tile.type.element_type) != "bf16"
                or rows != 32 or width != 64 or not width <= step <= 1 << 19):
            return {}
        destinations[tile] = first, step
        spans.extend(range(first, first + rows * step, step))
    return destinations if _covers_rows(spans, 0, size) else {}


def _direct_launches(groups, images, placed, fixed, relayed, design, destinations, base, capacity):
    """Rewrite the fixed launch partition, committing only if every writer can move."""
    launches, pending = {}, dict(destinations)
    for index, addresses in placed.items():
        calls, edited, places = groups[index], {}, [list(row) for row in addresses]
        for call, row in zip(calls, places, strict=True):
            name, n = symbol(call), len(call.arguments)
            steps = {i: pending[v][1] for i, v in enumerate(call.results, n) if v in pending}
            if not steps:
                continue
            if sum(symbol(op) == name for op in calls) != 1:
                return {}
            image = in_place(images[name][0], steps, design)
            for i, step in steps.items():
                port = image.abi["outputs"][i - n]
                if port.get("step") != step:
                    return {}
                port["staging"], row[i] = row[i], base + pending.pop(call.results[i - n])[0]
            edited[name] = image, images[name][1]
        if edited:
            launch = link_launch(calls, images | edited, design, fixed, places, relayed)
            if len(launch.code) > capacity:
                return {}
            launches[index] = replace(launch, outputs=tuple((v, p) for v, p in launch.outputs if "staging" not in p))
    return {} if pending else launches


def _frame_end(groups, images, placed, fixed):
    return max(at + port["bytes"] for number, places in placed.items()
               for call, row in zip(groups[number], places, strict=True) for abi in [images[symbol(call)][0].abi]
               for port, at in zip([*abi["inputs"], *abi["outputs"]], row, strict=True)
               if at < fixed.base and at not in KEPT and "step" not in port)


def _join_source(tiles, parts, skipped=()):
    """Join TILES, each a (port of the last launch or None, parameter), at PARTS as `joined_rows` returns them."""
    rows = [prod(tile.shape[:-1]) for _, tile in tiles]
    table = [(port["address"] if port else 0, int(not port or port["layout"] != "bf16_column_halves"), tile.nbytes // n, n, *part)
             for (port, tile), n, part in zip(tiles, rows, parts, strict=True)]
    # Follow the source addresses of the emitted join independently of the rectangle masks.
    if skipped:
        for port, whole, row, total, _, _, rows, width in table:
            if not port or not width:
                continue
            half = row // 2
            stride, apart = (row, half) if whole else (half, total * half)
            for i in range(rows):
                at = port + i * stride
                if at in skipped or (width > half and at + apart in skipped):
                    raise ValueError(f"shortened store omits bytes the join reads from row {i} of port {port:#x}")
    return f"""{_JOIN}
void join_outputs(void *context, void *const *list) {{
  static const atlas_joined parts[] = {{{', '.join('{' + ', '.join(map(str, part)) + '}' for part in table)}}};
  (void)context;
  join(list[{len(table)}], list, parts, {len(table)});
}}
"""


def _turn_source(tiles, size, runs):
    """As `_join_source`, for the planes of SIZE elements and the RUNS that `turned_rows` returns."""
    table = [(port["address"] if port else 0, int(not port or port["layout"] != "bf16_column_halves"), *reversed(tile.shape))
             for port, tile in tiles]
    rows = [", ".join("{" + ", ".join(map(str, part)) + "}" for part in part_table) for part_table in (table, runs)]
    return f"""{_TURN}
void join_outputs(void *context, void *const *list) {{
  static const atlas_turned_tile tiles[] = {{{rows[0]}}};
  static const atlas_turned runs[] = {{{rows[1]}}};
  (void)context;
  turn(list[{len(table)}], {size}, list, tiles, runs, {len(runs)});
}}
"""


def _with_constant_tiles(block, linked, regions, arguments, values):
    """Give the entry BLOCK an argument for each tile that a host region makes of constants alone, and one for equal tiles.

    Return the rows and the arrays of all arguments, and the bytes of each such result by region and number. The region on the
    board has no such result, so a tile that would hold a word of an input stops the link.
    """
    from merlin.verification.reference import storage_dtype

    arrays = {v: value for v, row, value in zip(block.args, arguments, values, strict=True) if row["kind"] != "input"}
    known, made, results = {}, {}, {}
    for call in list(block.ops)[:-1]:
        if not (numbers := regions.get(symbol(call), {}).get("constant_results")):
            continue
        text = (linked.parent / symbol(call) / "host.mlir").read_text()
        operands = [arrays.get(value) for value in call.arguments]
        found = constant_results(text, set(numbers), {i for i, array in enumerate(operands) if array is not None})
        if list(found) != numbers:
            raise ValueError(f"{symbol(call)} has a tile that is recorded as constant and depends on an input")
        for number, places in found.items():
            value = call.results[number]
            tile = constant_values(places, operands, np.dtype(storage_dtype(str(value.type.element_type))))
            results[symbol(call), number] = tile.tobytes()
            key = value.type, tile.tobytes()
            if key not in known:
                known[key] = block.insert_arg(value.type, len(block.args))
                made[f"constant_tile_{len(made)}"] = tile
            value.replace_all_uses_with(known[key])
    return [*arguments, *(dict(name=name, kind="constant") for name in made)], [*values, *made.values()], results


def publish_placed(out, linked, images, regions, arguments, values, case, identity, *, design, clock, onchip,
                   last_steps, direct_output=False):
    """Use the checked linked entry's SSA edges for Merlin's static board driver.

    Return its launches, and the address and bytes of the constants that the loader puts in place. The application
    refuses to start with a value outside 0 to the one that LAST_STEPS has for its input, where that is not None.

    The scratchpad window holds the ports of one image at a time, so a launch there keeps one image.
    """
    args = out, linked, images, regions, arguments, values, case, identity, design, clock, onchip, last_steps
    for direct in ((True, False) if direct_output else (False,)):
        try:
            return _placed(*args, share=True, direct_output=direct)
        except _LayoutOverflow:
            if direct:
                print("the host copies the output, direct stores do not fit", file=sys.stderr)
    return _placed(*args, share=False, direct_output=False)


def _placed(out, linked, images, regions, arguments, values, case, identity, design, clock, onchip, last_steps, *,
            share, direct_output):
    from merlin.compiler.frontend import ir
    from merlin.runtime.abi import signature
    from merlin.runtime import link_calls

    block = ir.entry_function(ir.parse(linked.read_text())).body.block
    arguments, values, constant_tiles = _with_constant_tiles(block, linked, regions, arguments, values)
    slots = {v: arg["name"] for v, arg in zip(block.args, arguments, strict=True)}
    constants = {arg["name"]: value for arg, value in zip(arguments, values, strict=True) if arg["kind"] != "input"}
    live = [arg["name"] for arg in arguments if arg["kind"] == "input"]
    types = {}
    steps, entries, calls, phases, members = [], [], [], [], {}
    staged = max((g["register_bytes"] * g["result_registers"] for g in (image.abi["geometry"] for image, _ in images.values())),
                 default=1)
    launches, ports, sources = [], [], [_TRANSFER % staged + _MOVE]
    temporaries, objects = {}, []
    members["image-graph.json"] = linked.with_name("image-graph.json").read_bytes()

    def parameter(name, value):
        types[name] = Param(name, str(value.type.element_type), value.type.get_shape())
        return name

    def split(names, values):
        """Leave each panel of a public tensor that stands there to its launches, and copy the others."""
        panels = [types[n] for n in names]
        if direct_ports(case.inputs, panels):
            return names
        record, = case.inputs
        types["input"] = Param("input", record.dtype.lower(), record.shape)
        for value, standing in zip(values, _standing_panels(record, panels), strict=True):
            if standing and only_launched(value, images):
                views[value] = [("input", *standing)]
        kept = [k for k, value in enumerate(values) if value not in views]
        if kept:
            sources.append(_split_source(record, panels, kept))
            steps.append(("split_inputs", ["input"], [names[k] for k in kept], None))
            entries.append(("split_inputs", None))
        return ["input"]

    for v, name in slots.items():
        parameter(name, v)
    # A tile in VIEWS stands in other tensors, in pieces of (slot, first byte, bytes from row to row, rows).
    views, live_rows = {}, {}
    public = split(live, [v for v, arg in zip(block.args, arguments, strict=True) if arg["kind"] == "input"])
    last, seen = block.last_op, {}
    returned = [Param("", str(v.type.element_type), v.type.get_shape()) for v in last.arguments]
    joined = [] if direct_ports(case.outputs, returned) or len(returned[0].shape) != 2 else [
        valid for _, _, valid, _ in _panel_places(*case.outputs, returned)[2]]
    formals = {name: ir.entry_function(ir.parse((linked.parent / name / "host.mlir").read_text())).body.block.args
               for name in regions}

    def cleared(value, port):
        """Count the last bytes of an input that the host region leaves to the launch."""
        rows, *_ = value.type.get_shape() or (1,)
        return port.get("logical_bytes", port["bytes"]) * (rows - live_rows.get(value, rows)) // rows

    def unread(value, port, group):
        """Count the last bytes of a result that the host never reads."""
        rows, *_ = value.type.get_shape() or (1,)
        used = _result_rows(value, group, last, joined, formals, seen, relayed)
        return port.get("logical_bytes", port["bytes"]) * (rows - used) // rows

    capacity = 0 if onchip else SOC.memory_region("atlas_imem").capacity_bytes
    moves = {}
    # The loader writes each constant of an image once, and the scratchpad has no room beside the live ports.
    fixed = None if onchip else ConstantSlots(
        [v for v, arg in zip(block.args, arguments, strict=True) if arg["kind"] != "input"], deployment_ddr({})[0].end, moves)
    if fixed:
        fixed.rows = _input_rows(block, regions, views, {v: slot for v, slot in slots.items() if slot in public})
    standing = _standing(fixed.rows) if fixed else {}
    if fixed and share:
        # A computed host tile also has one immutable value throughout the invocation. Its SSA result
        # identifies the packing, even if the driver reuses the host buffer after the first fill.
        for call in list(block.ops)[:-1]:
            if symbol(call) in regions:
                for value in call.results:
                    if not value.has_one_use():
                        fixed.rows.setdefault(value, value)
    elif fixed:
        fixed.rows.clear()
    images = images | {symbol(call): (in_place(images[symbol(call)][0], apart, design), images[symbol(call)][1])
                       for call in list(block.ops)[:-1] if symbol(call) in images
                       if (apart := {i: standing[v][2] for i, v in enumerate(call.arguments) if v in standing})}
    groups = launch_groups(list(block.ops)[:-1], images, capacity, design, moves, fixed)
    for group in groups if fixed else ():
        if symbol(group[0]) in images:
            fixed.add(group, images)
    arena = bytearray(fixed.bytes if fixed else 0)
    # The step that only joins tiles into the output, with the parts that `joined_rows` or `turned_rows` returns.
    join, join_source = None, _join_source
    if not direct_ports(case.outputs, returned):
        width, _, places = _panel_places(*case.outputs, returned)
        join, parts = last, ([(top * width + left, width, rows, cols) for top, left, rows, cols in places],)
    elif parts := regions.get(symbol(groups[-1][0]), {}).get("joined_rows"):
        join, parts = groups.pop()[0], (parts,)
    elif parts := regions.get(symbol(groups[-1][0]), {}).get("turned_rows"):
        join, join_source = groups.pop()[0], _turn_source
    elif (len(returned) == 1 and returned[0].element == "bf16" and returned[0].shape == (32, 32)
          and symbol(groups[-1][0]) in images and last.arguments[0].owner in groups[-1] and last.arguments[0].has_one_use()):
        # Join even a single tile from its port after success, without a second copy through the workspace.
        join, parts = last, ([(0, 64, 32, 64)],)
    final = max((i for i, group in enumerate(groups) if symbol(group[0]) in images), default=None)
    held = {}  # the ports of the last launch that keep a tile for the join
    placed, relayed = ({}, frozenset()) if onchip else place_launches(groups, images, moves, fixed)
    direct = {}
    if standing and placed:
        # The inputs follow the last port, see `_layout`.
        end = _frame_end(groups, images, placed, fixed)
        where = {}
        for slot in public:
            where[slot] = _align(end)
            end = where[slot] + types[slot].nbytes
        fixed.where = {v: where[slot] + first for v, (slot, first, _) in standing.items()}
        placed, relayed = place_launches(groups, images, moves, fixed)
    if (direct_output and placed and len(case.outputs) == 1 and case.outputs[0].dtype.lower() == "bf16"
            and join_source is _join_source and (join in (None, last) or tuple(join.results) == tuple(last.arguments))):
        record, = case.outputs
        rows = parts[0] if join is not None else [(0, 64, 32, 64)]
        if destinations := _output_rows(join or last, rows, record.nbytes):
            base = _align(_frame_end(groups, images, placed, fixed)
                          + sum(_align(types[slot].nbytes) for slot in public), SLOT_BYTES)
            if base + record.nbytes <= fixed.base and dma_span_in_window(base, record.nbytes):
                try:
                    direct = _direct_launches(groups, images, placed, fixed, relayed, design, destinations,
                                              base, capacity)
                except ValueError:
                    pass  # Keep the join if any writer cannot move.
    if direct_output and not direct:
        print("the host copies the output, Atlas cannot store it directly", file=sys.stderr)
    for index, group in enumerate(groups):
        op = group[0]
        name = symbol(op)
        entry = f"atlas_phase_{index}"
        output_join = join if index == len(groups) - 1 and not direct and join_source is _join_source else None
        launch = None if name in regions else direct.get(index) or link_launch(
            group, images, design, fixed, placed.get(index), relayed, compact=None if onchip else
            lambda launch: tuple(_short_ports(launch, views, output_join, parts[0] if output_join else ())))
        used, made = (op.arguments, op.results) if launch is None else (
            [v for v, _ in launch.inputs], [v for v, _ in launch.outputs])
        if launch is None:
            for v, pieces in zip(made, regions[name]["source_rows"], strict=True):
                if pieces:
                    views[v] = [(slots[used[argument]], *piece) for argument, *piece in pieces]
            made = [v for i, v in enumerate(made) if v not in views and i not in regions[name]["constant_results"]]
            if not made:
                continue
        reads = list(dict.fromkeys(slot for v in used for slot, *_ in views.get(v) or [(slots[v],)]))
        pointers = {slot: i for i, slot in enumerate(reads)}
        writes = [parameter(f"call_{index}_{i}", v) for i, v in enumerate(made)]
        slots.update(zip(made, writes, strict=True))
        steps.append((entry, reads, writes, None))
        if launch is None:
            root = linked.parent / name
            params = signature((root / "board.mlir").read_text())
            for v, kept_rows in zip(op.results, regions[name]["live_rows"], strict=True):
                if v not in made:
                    continue
                slot, live_rows[v] = slots[v], kept_rows
                if v.type.get_shape():
                    types[slot] = replace(types[slot], shape=(kept_rows, *v.type.get_shape()[1:]))
            rv64 = linked.parent / regions[name]["rv64_object"]
            temporaries[entry] = regions[name]["temporary_bytes"]
            objects.append((root / "rv64", rv64, entry, temporaries[entry]))
            entries.append((entry, params))
            calls.append(dict(placement="host"))
        else:
            if index == final and not direct:
                held = _held_ports(launch.outputs, join)
            if stores := {at for write, at, _, _ in launch.short if write}:
                from .compact_transfers import omitted
                if output_join is None or not stores <= {port["address"] for port in held.values()}:
                    raise ValueError("shortened store must have only the final join as a reader")
                parts += (omitted(launch.short, True),)
            sources.append(_placed_source(entry, launch, images[name][0].abi["geometry"]["tile_m"],
                                          [cleared(v, port) for v, port in launch.inputs],
                                          [unread(v, port, group) for v, port in launch.outputs],
                                          [[(pointers[slot], *piece) for slot, *piece in
                                            views.get(v) or [(slots[v], 0, None, None)]] for v in used],
                                          left=[i for i, (v, _) in enumerate(launch.outputs) if v in held]))
            entries.append((entry, None))
            calls.append(dict(placement="accelerator", launches_per_invocation=1))
            for i, member in enumerate(launch.symbols):
                receipt = images[member][1]
                for path in (receipt, *(receipt.with_name(f) for f in ("input.mlir", "abi.json", "program.bin"))):
                    members[f"tiles/{len(launches)}/{i}/{path.name}"] = path.read_bytes()
            for v, port in launch.constants:
                at = port["address"] - fixed.base
                arena[at:at + port["bytes"]] = _device_bytes(constants[slots[v]], port, images[name][0].abi["geometry"]["tile_m"])
            launches.append(launch)
            packed = [dict(port, packed=True) for _, port in launch.inputs]
            ports.append((packed + [port for _, port in (*launch.relayed, *launch.constants)], launch.stored))
    if join is not None or direct:
        record, = case.outputs
        types["out"] = Param("out", record.dtype.lower(), record.shape)
        returns = ["out"]
    else:
        returns = [slots[v] for v in last.arguments]
    if join is not None and not direct:
        tiles = [types[slots[v]] for v in join.arguments]
        sources.append(join_source([(held.get(v), tile) for v, tile in zip(join.arguments, tiles, strict=True)], *parts))
        steps.append(("join_outputs", [tile.name for tile in tiles], returns, None))
        entries.append(("join_outputs", (*tiles, replace(types["out"], output=True))))
    copied = {name for _, reads, *_ in steps for name in reads} | set(returns)
    constants = {name: value for name, value in constants.items() if name in copied}
    inputs = [*constants, *public]
    host_returns = [] if direct else returns
    graph = link_calls(steps, inputs=inputs, returns=host_returns)
    driver = static_driver(graph, inputs=inputs, returns=host_returns, types=types, entries=entries,
                           host_temporaries=temporaries, pointer_lists=True, results_in_place=True)
    _publish(out, data_root() / "runtime", public, returns, constants, types, inputs, driver,
             [launch.code for launch in launches], ports, clock=clock, onchip=onchip, target_memory=None,
             calls=calls, phases=phases, members=members, implementation="\n".join(sources),
             identity={"placed_compile_sha256": identity}, arena=bytes(arena), objects=objects,
             last_steps={name: last for name, last in zip(public, last_steps, strict=True) if last is not None})
    return launches, (fixed.base if fixed else 0, bytes(arena)), constant_tiles
