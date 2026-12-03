from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
import shlex
import struct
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
from .deployment_platform import DDR_ALIGNMENT, PARAMETER_SECTION, WINDOW_SECTION
from .imem_residency import choose, relocatable_tile
from .mixed import digest
from .mixed_authored import _literals
from .soc import HOST_STACK_BYTES, SOC, deployment_ddr
from .source_ops import PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp
from .tile_abi import TileABI
from .tile_groups import GroupReuseUnavailable, candidates as group_candidates, row_pairs_improve, segments as group_segments
from .static_quantize import emit_pack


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
    path.write_bytes(value)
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


def _tile_ports(abi, geometry, panels, seeded, groups=1):
    inputs, outputs = abi["inputs"], abi["outputs"]
    fp8 = ("fp8_e4m3fn", "row_major", geometry.register_bytes)
    bf16 = ("bf16", "bf16_column_halves", geometry.result_bytes)
    expected_inputs = [fp8] * ((groups + 1) * panels) + ([bf16] * groups if seeded else [])
    stride = geometry.result_bytes
    base = geometry.input_base
    input_rows = [(i, base + i * stride, *port) for i, port in enumerate(expected_inputs)]
    output_rows = [(i, base + (len(input_rows) + i) * stride, *bf16) for i in range(groups)]
    if (abi.get("schema") != "atlas.oot.tile-abi.v1" or abi.get("entry") != "forward"
            or abi.get("geometry") != asdict(geometry)
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in inputs]
            != input_rows
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in outputs] != output_rows):
        raise ValueError("Atlas tile image lacks its ordered operand or continuation ABI")
    return inputs, outputs[0] if groups == 1 else outputs


def _tiles(design, geometry, k, out, tiles, *, onchip, groups=1, row_tiles=1, cache=None):
    from .model_executor import _compile

    selected, cache = [], {} if cache is None else cache
    segments = (geometry.segments(k, row_tiles=row_tiles) if row_tiles > 1
                else group_segments(geometry, k, groups))
    output_tiles = groups * row_tiles
    for panels, seeded in segments:
        key = panels, seeded, groups, row_tiles
        if key not in tiles:
            if key not in cache:
                job = out / f"tile-{len(cache)}"
                _compile(design, geometry, panels, seeded, job, root=data_root(), onchip=onchip,
                         groups=groups, row_tiles=row_tiles)
                root = job / "compiled"
                abi = json.loads((root / "abi.json").read_text())
                raw = (root / "program.bin").read_bytes()
                record = json.loads((root / "compile.json").read_text())
                cache[key] = raw, _tile_ports(abi, geometry, panels, seeded, output_tiles), record
            raw, ports, record = cache[key]
            if output_tiles > 1 and record["immutable_fp8_loads"] != (output_tiles + 1) * panels:
                raise GroupReuseUnavailable("compiled group could not retain its shared operand panels")
            tiles[key] = len(tiles), raw, ports
        selected.append(tiles[key][0])
    return selected


def _select_tiles(design, geometry, n, k, out, tiles, *, onchip, cache, enabled):
    for plan in group_candidates(geometry, n, k, enabled=enabled):
        trial = dict(tiles)
        try:
            selected = _tiles(design, geometry, k, out, trial, onchip=onchip,
                              groups=plan.groups, cache=cache)
        except GroupReuseUnavailable:
            continue
        # Only successful, selected images enter the published application.
        # Compiler errors (including work exhaustion) are never swallowed.
        tiles.update(trial)
        return plan, selected
    raise ValueError("no legal native tile image plan")


def _can_pair_rows(operation, geometry, k):
    if not isinstance(operation, QLinearOp):
        return False
    matrix_rows = operation.lhs_codes.type.get_shape()[-2:-1]
    slots = geometry.input_slots
    return (bool(matrix_rows) and matrix_rows[0] % (2 * geometry.tile_m) == 0
            and geometry.output_slots >= 2 and slots >= 3
            and (k <= (slots // 3) * geometry.tile_k or slots >= 5))


def _outputs(port):
    return [port] if isinstance(port, dict) else port


def _align(size, alignment=64):
    return -(-size // alignment) * alignment


def _tile_residency(images, image_rows, launch_sequences, capacity_words):
    words = {row["sha256"]: [word for word, in struct.iter_unpack("<I", raw)]
             for row, raw in zip(image_rows, images, strict=True)}
    order = [image_rows[image]["sha256"] for _, sequence in launch_sequences for image in sequence]
    residency = choose(order, words, (), {digest: relocatable_tile(body) for digest, body in words.items()},
                       capacity_words)
    if not residency:
        return {}
    residency["calls"] = [[index, [image_rows[image]["path"] for image in sequence]]
                          for index, sequence in launch_sequences]
    return dict(imem_residency=residency, regions=[dict(context_index=index, launches_per_invocation=len(sequence))
                                                   for index, sequence in launch_sequences])


class _ApplicationCapacityError(ValueError):
    pass


def _layout(adapter, types, images, ports, *, clock, workspace_bytes, calls, onchip, target_memory=None,
            launch_sequences=()):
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
        outputs = _outputs(output)
        folder = f"tiles/{index}"
        extent = max(extent, *(p["address"] + p["bytes"] - base for p in outputs))
        reservations.extend(dict(name=f"{folder}/{i}", address=p["address"], bytes=p["bytes"])
                            for i, p in enumerate([*inputs, *outputs]))
        image_rows.append(dict(path=f"{folder}/program.bin", bytes=len(raw), sha256=sha256(raw).hexdigest(),
                               capacity_bytes=imem.capacity_bytes, imem_offset_bytes=0,
                               upload_convention="counted_ensure_loaded"))
        plans.append(dict(schema="atlas.oot.tile-abi.v1", input_addresses=[p["address"] for p in inputs],
                          input_payload_bytes=[p["bytes"] for p in inputs],
                          output_addresses=[p["address"] for p in outputs], output_bytes=outputs[0]["bytes"]))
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
        raise _ApplicationCapacityError(f"OOT application and instruction images exceed the {target}")
    provider = dict(window=window, host_allocation=host, host_map=host_map, allocation_alignment=64,
                    window_section=WINDOW_SECTION, parameter_section=PARAMETER_SECTION, image_section=IMAGE_SECTION,
                    sys_clk_freq_hz=clock, images=image_rows, reservations=reservations)
    if not onchip:
        provider.update(_tile_residency(images, image_rows, launch_sequences, imem.capacity_bytes // 4))
    deployment = dict(schema="merlin.onchip_deployment.v1", placement="onchip" if onchip else "oot_fixed_window",
                      host_linker_abi="symbolic_reservations_v1", host_allocation=host, host_map=host_map,
                      inputs=inputs, outputs=outputs, hash_ranges=outputs, allocations=allocations,
                      provider=provider, window=window, parameters=parameters, max_polls=10_000_000,
                      calls=calls,
                      window_required_bytes=cursor, window_image_reserve_bytes=image_bytes)
    if target_memory is not None:
        deployment["target_memory"] = target_memory
    return deployment, plans, workspace, bytes(params), offsets


def _tile_source(geometry, images, ports, *, paired_tiles=()):
    rows, cols, width = geometry.tile_m, geometry.tile_n, geometry.tile_k
    group = cols // geometry.result_registers
    max_outputs = max(len(_outputs(output)) for _, output in ports)
    parts = [f"""
typedef struct {{
  atlas_host *host;
  atlas_tile_memory_io io;
  size_t polls;
  uint8_t operand[{geometry.register_bytes}];
  uint16_t result[{max_outputs * rows * cols}];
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
        outputs = _outputs(output)
        count = len(outputs)
        paired = index in paired_tiles
        symbol = f"tile_image_{index}"
        parts.append(program_array(symbol, image))
        access = [f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_READ}}" for p in inputs]
        access.extend(f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_WRITE}}" for p in outputs)
        parts.append(f"static const atlas_host_buffer tile_buffers_{index}[] = {{{', '.join(access)}}};")
        calls = []
        remainder = len(inputs) % (count + 1)
        if remainder not in (0, count):
            raise ValueError("invalid grouped operand/continuation arity")
        seeded = remainder == count
        fp8_inputs = inputs[:-count] if seeded else inputs
        panels = len(fp8_inputs) // (count + 1)
        for position, port in enumerate(fp8_inputs):
            if paired:
                panel, tile_index = divmod(position, 3)
                operand, tile_rows = ("activation", rows) if tile_index < 2 else ("weight", cols)
                source_index = tile_index if operand == "activation" else 0
            elif count == 1:
                operand, tile_rows = ("activation", rows) if position % 2 == 0 else ("weight", cols)
                panel, source_index = position // 2, 0
            else:
                operand, tile_rows = ("activation", rows) if position < panels else ("weight", cols)
                panel = position % panels
                source_index = 0 if position < panels else (position - panels) // panels
            source = operand + (f" + {source_index * tile_rows}u * stride" if source_index else "")
            active = f"{operand}_rows"
            if count > 1 and not paired and operand == "weight":
                active = (f"(weight_rows - {source_index * cols}u < {cols}u"
                          f" ? weight_rows - {source_index * cols}u : {cols}u)")
            offset = panel * width
            calls.append(f"""  atlas_panel(ctx->operand, {source}, stride, offset + {offset}u, {active}, {tile_rows}u);
  if (ctx->io.write(ctx->io.context, {port['address']}u, ctx->operand, {port['bytes']}u)) return -2;""")
        if seeded:
            for tile_index, seed in enumerate(inputs[-count:]):
                calls.append(f"  if (ctx->io.write(ctx->io.context, {seed['address']}u, (const uint8_t *)(ctx->result + {tile_index * rows * cols}u), {seed['bytes']}u)) return -2;")
        reads = []
        for tile_index, output in enumerate(outputs):
            col_offset = 0 if paired else tile_index * cols
            reads.append(f"""  {{
    const size_t live_cols = weight_rows - {col_offset}u < {cols}u ? weight_rows - {col_offset}u : {cols}u;
    uint16_t *result = ctx->result + {tile_index * rows * cols}u;
    if (!final_segment || (activation_rows == {rows}u && live_cols > {cols - group}u)) {{
      if (ctx->io.read(ctx->io.context, {output['address']}u, (uint8_t *)result, {output['bytes']}u)) return -2;
    }} else for (size_t half = 0; half * {group}u < live_cols; ++half) {{
      const size_t byte_offset = half * {geometry.register_bytes}u;
      if (ctx->io.read(ctx->io.context, {output['address']}u + byte_offset,
                       (uint8_t *)result + byte_offset, activation_rows * {group * 2}u)) return -2;
    }}
  }}""")
        parts.append(f"""
static int atlas_tile_{index}(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
                             size_t stride, size_t offset, size_t activation_rows, size_t weight_rows,
                             int final_segment) {{
{chr(10).join(calls)}
  int status = atlas_host_ensure_loaded(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs)+count}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  /* A continuation uploads the complete result as its seed. Only the final
     segment may omit rows and column halves that the host epilogue never reads. */
{chr(10).join(reads)}
  return 0;
}}
""")
    return "\n".join(parts)


def _tile_calls(geometry, k, selected, panels, *, row_tiles=1):
    calls, offset = [], 0
    active_rows = "mr" if row_tiles == 1 else f"{geometry.tile_m}u"
    for position, index in enumerate(selected):
        calls.append(f"""      status = atlas_tile_{index}(ctx, activation + row * {k}u, weight + col * {k}u,
                            {k}u, {offset}u, {active_rows}, nr, {int(position == len(selected) - 1)});
      if (status) return status;""")
        offset += panels[index] * geometry.tile_k
    return "\n".join(calls)


def _linear(geometry, shape, linear, selected, panels, entry, *, groups=1, row_tiles=1):
    m, n, k, spatial = shape
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    height = rows * row_tiles
    calls = _tile_calls(geometry, k, selected, panels, row_tiles=row_tiles)
    physical_row = "i" if row_tiles == 1 else f"(i % {rows}u)"
    row_offset = "" if row_tiles == 1 else f" + (i / {rows}u) * {rows * cols}u"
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
  for (size_t row = 0; row < {m}u; row += {height}u) {{
    const size_t mr = {m}u - row < {height}u ? {m}u - row : {height}u;
    for (size_t col = 0; col < {n}u; col += {cols * groups}u) {{
      const size_t nr = {n}u - col < {cols * groups}u ? {n}u - col : {cols * groups}u;
{calls}
      for (size_t j = 0; j < nr; ++j) {{
        const size_t channel = col + j;
        const int64_t exponent = (int64_t)sx + sw[{scale_index}];
        if (exponent < -126 || exponent > 127) return -3;
        const float scale = atlas_float((uint32_t)(exponent + 127) << 23);
        const float addend = bias ? atlas_float((uint32_t)bias[channel] << 16) : 0.0f;
        for (size_t i = 0; i < mr; ++i) {{
          const size_t pixel = row + i;
          const size_t physical = (j / {cols}u) * {rows * cols}u + (j % {cols}u / {group}u) * {rows * group}u + {physical_row} * {group}u + j % {group}u{row_offset};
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


def _attention(geometry, shape, selected, panels, entry, *, groups=1):
    batch, m, n, k, shift, *exponents = shape
    shared, = exponents or [(False, False)]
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
      for (size_t col = 0; col < {n}u; col += {cols * groups}u) {{
        const size_t nr = {n}u - col < {cols * groups}u ? {n}u - col : {cols * groups}u;
        int status;
{calls}
        for (size_t i = 0; i < mr; ++i) {{
          for (size_t j = 0; j < nr; ++j) {{
            const size_t physical = (j / {cols}u) * {rows * cols}u + (j % {cols}u / {group}u) * {rows * group}u + i * {group}u + j % {group}u;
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
    residency = deployment["provider"].get("imem_residency")
    storage = (f"static uint32_t imem_copy[{residency['copy_words']}];\n"
               f"static atlas_host_image_slot image_slots[{residency['slots']}];\n" if residency else "")
    policy = (f"imem_copy, {residency['copy_words']}u, image_slots, {residency['slots']}u"
              if residency else "NULL, 0, NULL, 0")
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
{storage}static atlas_authored_context driver;
const atlas_authored_hash_range merlin_deployment_hash_ranges[] = {{
  {hashes}
}};
const size_t merlin_deployment_hash_count = {len(outputs)}u;
int merlin_deployment_bind(atlas_host *host, atlas_tile_memory_io io, size_t polls) {{
  if (!host || !io.write || !io.read || !polls) return -1;
  int status = atlas_host_keep_images(host, {policy});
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


def publish_application(mixed, design, out, *, clock, binaries, runtime, onchip=False, target_memory=None):
    adapter, manifest = mixed.adapter, mixed.manifest
    geometry = TileABI.selected(design, binaries)
    if onchip:
        geometry = replace(geometry, input_base=SOC.memory_region("atlas_data").base)
    inputs = (*adapter.inputs, *adapter.constants)
    types = {slot: Param(slot, str(value.type.element_type), value.type.get_shape())
             for slot, value in adapter.slots.items() if hasattr(value.type, "get_shape")}
    phases, entries, sources, members = [], [], {}, {}
    host_temporaries, tile_cache = {}, {}
    contractions = []
    grouping = os.environ.get("ATLAS_NATIVE_GROUPING", "bounded")
    if grouping not in ("bounded", "off"):
        raise ValueError("ATLAS_NATIVE_GROUPING must be bounded or off")
    calls = [dict(placement="accelerator" if step.target == "device" else "host") for step in mixed.graph.steps]
    for index, (region, step) in enumerate(zip(manifest["regions"], mixed.graph.steps, strict=True)):
        ops = [adapter.nodes[key] for key in region["operations"]]
        entry = f"atlas_phase_{index}"
        reads = [adapter.slots[key] for key in step.inputs]
        writes = [adapter.slots[key] for key in step.outputs]
        if len(ops) == 1 and isinstance(ops[0], QuantizeActOp):
            quantizer = ops[0]
            fixed, groups = _quantizer_contract(quantizer)
            sources[entry] = emit_pack(entry, count=prod(quantizer.input.type.get_shape()),
                                       fixed=fixed, groups=groups, dtype="bf16",
                                       code_index=writes.index(quantizer.results[0]),
                                       exponent_index=writes.index(quantizer.results[1]))
            entries.append((entry, None))
        elif step.target == "device":
            if len(ops) != 1 or reads != list(ops[0].operands):
                raise ValueError("authored contraction differs from placed operand order")
            operation = ops[0]
            if isinstance(operation, (QKMatmulOp, PVMatmulOp)):
                shape = _attention_contract(operation)
                batch, m, n, k = shape[:4]
            elif isinstance(operation, (QLinearOp, QConv2DOp)):
                quantizer = operation.lhs_codes.owner
                if not isinstance(quantizer, QuantizeActOp):
                    raise ValueError("authored linear requires a typed activation quantizer")
                shape = _linear_contract(adapter, quantizer, operation)
                m, n, k, _ = shape
                batch = 1
            else:
                raise ValueError("the Atlas device phase requires one typed contraction")
            pair = grouping == "bounded" and _can_pair_rows(operation, geometry, k)
            contractions.append((index, operation, shape, batch, m, n, k, entry, pair))
            if isinstance(operation, (QLinearOp, QKMatmulOp, PVMatmulOp)):
                calls[index]["source_contraction"] = dict(batch=batch, m=m, n=n, k=k,
                                                          useful_macs=dict(mxu0=0, mxu1=batch * m * n * k))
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
            compiler = shlex.split(os.environ.get("ATLAS_MODEL_CHECKER_CC", "cc"))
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
    if not contractions:
        raise ValueError("the authored deployment needs an Atlas device contraction")
    driver = static_driver(mixed.graph, inputs=inputs, returns=adapter.returns, types=types, entries=entries,
                           host_temporaries=host_temporaries)
    tile_dir = out.parent / "oot"

    paired_contractions = set()

    def place_tiles(allow_pairs, singletons=()):
        tiles, dispatches, launch_sequences = {}, [], []
        for index, operation, shape, batch, m, n, k, entry, pair in contractions:
            grouped = dict(tiles)
            plan, selected = _select_tiles(design, geometry, n, k, tile_dir, grouped, onchip=onchip,
                                           cache=tile_cache, enabled=grouping == "bounded" and index not in singletons)
            row_tiles = 1
            groups = plan.groups
            calls[index]["tile_grouping"] = plan.record()
            launches = plan.launches
            if allow_pairs and pair and row_pairs_improve(geometry, n, k, plan):
                trial = dict(tiles)
                try:
                    paired = _tiles(design, geometry, k, tile_dir, trial, onchip=onchip,
                                    row_tiles=2, cache=tile_cache)
                except GroupReuseUnavailable:
                    pass
                else:
                    grouped, selected = trial, paired
                    row_tiles, groups = 2, 1
                    paired_contractions.add(index)
                    parts = geometry.segments(k, row_tiles=2)
                    calls[index]["tile_grouping"] = dict(policy="row-pairs-v1", axis="m", groups=2,
                                                         segments=[dict(panels=p, seeded=s) for p, s in parts])
                    launches = -(-n // geometry.tile_n) * len(selected)
            tiles = grouped
            calls[index]["launches_per_invocation"] = batch * -(-m // (row_tiles * geometry.tile_m)) * launches
            if not onchip:
                repeats, remainder = divmod(calls[index]["launches_per_invocation"], len(selected))
                if remainder:
                    raise ValueError("grouped launch count disagrees with the compiled tile sequence")
                launch_sequences.append((index, selected * repeats))
            dispatches.append((operation, shape, entry, groups, row_tiles, selected))
        _, images, ports = zip(*tiles.values(), strict=True)
        layout = _layout(adapter, types, images, ports, clock=clock, workspace_bytes=driver.workspace_bytes,
                         calls=calls, onchip=onchip, target_memory=target_memory,
                         launch_sequences=launch_sequences)
        return tiles, dispatches, images, ports, layout

    try:
        tiles, dispatches, images, ports, layout = place_tiles(True)
    except _ApplicationCapacityError:
        if not paired_contractions:
            raise
        try:
            tiles, dispatches, images, ports, layout = place_tiles(False)
        except _ApplicationCapacityError:
            tiles, dispatches, images, ports, layout = place_tiles(False, paired_contractions)
    placement, plans, workspace, params, offsets = layout
    panels = [key[0] for key in tiles]
    for operation, shape, entry, groups, row_tiles, selected in dispatches:
        if isinstance(operation, (QKMatmulOp, PVMatmulOp)):
            sources[entry] = _attention(geometry, shape, selected, panels, entry, groups=groups)
        else:
            sources[entry] = _linear(geometry, shape, operation, selected, panels, entry,
                                     groups=groups, row_tiles=row_tiles)
    mapped = {row["id"]: row["address"] for row in placement["inputs"]}
    mapped.update({key: placement["parameters"]["address"] + offset for key, offset in offsets.items()})
    header, binding = _driver(placement, workspace, [mapped[key] for key in inputs])
    headers = runtime_headers(runtime)
    combined_h = (headers["atlas_host_layout.h"] + headers["atlas_host.h"].replace('#include "atlas_host_layout.h"', ""))
    source = '#include "deployment_adapter.h"\n' + (runtime / "atlas_host.c").read_text().replace('#include "atlas_host.h"', "")
    paired_tiles = {tile[0] for key, tile in tiles.items() if key[3] == 2}
    source += driver.source + _tile_source(geometry, images, ports, paired_tiles=paired_tiles)
    source += "\n".join(sources[entry] for entry, _ in entries if entry in sources) + binding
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
