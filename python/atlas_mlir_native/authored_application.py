from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
import shlex
import subprocess
from math import prod
from pathlib import Path
from xdsl.dialects.math import FmaOp

import numpy as np

from merlin.compiler.schedule.operand_reuse import OperandReuse, can_forward_private_ports, shared_rhs_heads
from merlin.runtime.abi import Param
from merlin.runtime.artifact import llvm_tool, link_input
from merlin.runtime.host_phase import HostProfile
from merlin.runtime.native import rename_phase
from merlin.runtime.static import static_driver

from atlas_mlir.toolchain import data_root

from .authored_host import compile_region
from .authored_quantizers import _quantizer_contract, _shared_kv_repeat, deployment_quantizers, private_rhs_consumer
from .c_runtime import IMAGE_SECTION, program_array, runtime_headers
from .deployment_platform import DDR_ALIGNMENT, PARAMETER_SECTION, WINDOW_SECTION
from .mixed import digest
from .mixed_authored import _literals
from .soc import HOST_STACK_BYTES, SOC, deployment_ddr, development_ddr
from .source_ops import PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp
from .tile_abi import TileABI
from .tile_groups import GroupReuseUnavailable, candidates as group_candidates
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


def _tile_ports(abi, geometry, panels, seeded, groups=1, activation_rows=None, compact_results=False, packed_inputs=False, matrices=1, shared_weights=False, pack_activation_rows=False, reset_output_offset=0, continuation_frame=None):
    inputs, outputs = abi["inputs"], abi["outputs"]
    fp8 = ("fp8_e4m3fn", "row_major", geometry.register_bytes)
    bf16 = ("bf16", "bf16_column_halves", geometry.result_bytes)
    activation_panels = matrices * panels
    weight_tiles = groups // matrices if shared_weights else groups
    expected_inputs = [fp8] * (weight_tiles * panels + activation_panels) + ([bf16] * groups if seeded else [])
    if activation_rows is not None:
        if groups == 1 or not 0 < activation_rows < geometry.tile_m:
            raise ValueError("invalid grouped activation prefix")
        expected_inputs[:activation_panels] = [(fp8[0], fp8[1], activation_rows * geometry.tile_k)] * activation_panels
    result_format = bf16
    if compact_results:
        if activation_rows is None:
            raise ValueError("compact results require live activation rows")
        seed_bytes, output_bytes = geometry.compact_result_sizes(activation_rows)
        if seeded:
            expected_inputs[-groups:] = [(bf16[0], bf16[1], seed_bytes)] * groups
        result_format = (bf16[0], "bf16_compact_column_halves", output_bytes)
    for index, port in enumerate(inputs):
        omitted = geometry.tile_m - activation_rows if activation_rows is not None and index < activation_panels else None
        if port.get("zero_padded_rows") != omitted:
            raise ValueError("tile ABI differs from the selected activation prefix")
    stride = geometry.result_bytes
    frame_bytes = geometry.input_slots * geometry.result_bytes
    base = geometry.input_base + (continuation_frame or 0) * frame_bytes
    input_rows = []
    address = base
    if pack_activation_rows and (not packed_inputs or activation_rows is None):
        raise ValueError("packed activation rows require short packed FP8 inputs")
    for i, port in enumerate(expected_inputs):
        port_address = base + i * port[2] if pack_activation_rows and i < activation_panels else address
        input_rows.append((i, port_address, *port))
        address += geometry.register_bytes if packed_inputs and port[0] == fp8[0] else stride
    if reset_output_offset:
        if seeded or not packed_inputs or base + reset_output_offset < address:
            raise ValueError("forwarded reset slots overlap an operand")
        address = base + reset_output_offset
    if continuation_frame is not None:
        if not seeded or not packed_inputs or activation_rows is not None or matrices != 1:
            raise ValueError("invalid private full-row continuation ABI")
        seed_offset = input_rows[-groups][1] - base
        address = geometry.input_base + (1 - continuation_frame) * frame_bytes + seed_offset
    output_rows = [(i, address + i * stride, *result_format) for i in range(groups)]
    if (abi.get("schema") != "atlas.oot.tile-abi.v1" or abi.get("entry") != "forward"
            or abi.get("geometry") != asdict(geometry)
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in inputs]
            != input_rows
            or [(p["index"], p["address"], p["dtype"], p["layout"], p["bytes"]) for p in outputs] != output_rows):
        raise ValueError("Atlas tile image lacks its ordered operand or continuation ABI")
    return inputs, outputs[0] if groups == 1 else outputs


def _tiles(design, geometry, segments, out, tiles, *, onchip, groups=1, cache=None, activation_rows=None,
           compact_results=False, packed_inputs=False, matrices=1, relative_literals=False, shared_weights=False, banked_staging=False, trim_prefills=False, pack_activation_rows=False, forward_seeds=False, forward_chain=False):
    from .model_executor import _compile

    selected, cache = [], {} if cache is None else cache
    can_forward_reset = (forward_seeds and groups > 1 and matrices == 1 and packed_inputs
                         and activation_rows is None and len(segments) > 1 and segments[0][0] <= segments[1][0])
    chain = (forward_chain and can_forward_reset and not onchip and len(segments) >= 3
             and all(part == (segments[1][0], True) for part in segments[1:]))
    for position, (panels, seeded) in enumerate(segments):
        # The next image already reserves a full BF16 tile per seed after its FP8 operands.
        # Only a reset whose own inputs end before that span can produce directly into it.
        reset_output_offset = 0
        if can_forward_reset and not seeded:
            reset_output_offset = (groups + 1) * segments[1][0] * geometry.register_bytes
        key = panels, seeded, groups, matrices
        continuation_frame = (position - 1) % 2 if chain and seeded else None
        if continuation_frame is not None:
            key += ("continuation-frame", continuation_frame)
        if reset_output_offset:
            key += ("reset-output-offset", reset_output_offset)
        if activation_rows is not None:
            key += (activation_rows, compact_results)
        if packed_inputs:
            key += ("packed-fp8",)
        if pack_activation_rows:
            key += ("packed-activation-rows",)
        if banked_staging:
            key += ("banked-staging",)
        if trim_prefills:
            key += ("trim-dma-prefills",)
        if shared_weights:
            key += ("shared-weights",)
        if relative_literals:
            key += ("relative-literals",)
        if key not in tiles:
            if key not in cache:
                job = out / f"tile-{len(cache)}"
                _compile(design, geometry, panels, seeded, job, root=data_root(), onchip=onchip, groups=groups,
                         activation_rows=activation_rows, compact_results=compact_results, packed_inputs=packed_inputs, matrices=matrices,
                         relative_literals=relative_literals, shared_weights=shared_weights, banked_staging=banked_staging, trim_prefills=trim_prefills,
                         pack_activation_rows=pack_activation_rows, reset_output_offset=reset_output_offset,
                         continuation_frame=continuation_frame)
                root = job / "compiled"
                abi = json.loads((root / "abi.json").read_text())
                raw = (root / "program.bin").read_bytes()
                record = json.loads((root / "compile.json").read_text())
                cache[key] = raw, _tile_ports(abi, geometry, panels, seeded, groups, activation_rows, compact_results, packed_inputs, matrices, shared_weights, pack_activation_rows, reset_output_offset, continuation_frame), record
            raw, ports, record = cache[key]
            weight_tiles = groups // matrices if shared_weights else groups
            if groups > 1 and record["immutable_fp8_loads"] != (weight_tiles + matrices) * panels:
                raise GroupReuseUnavailable("compiled group could not retain its shared operand panels")
            tiles[key] = len(tiles), raw, ports
        selected.append(tiles[key][0])
    return selected


def _select_tiles(design, geometry, n, k, out, tiles, *, onchip, cache, enabled, max_groups=4,
                  uniform_continuations=False, activation_rows=None, fixed_groups=False, compact_results=False,
                  compact_priority="traffic", packed_inputs=False, extended_continuations=False, uniform_extended=False, balanced=False,
                  attention_matrices=1, relative_literals=False, kv_repeat=1, banked_staging=False, trim_prefills=False, pack_activation_rows=False, forward_seeds=False, forward_chain=False):
    choices = group_candidates(geometry, n, k, enabled=enabled, max_groups=max_groups,
                               uniform_continuations=uniform_continuations, activation_rows=activation_rows,
                               fixed_groups=fixed_groups, compact_results=compact_results, packed_inputs=packed_inputs,
                               extended_continuations=extended_continuations, uniform_extended=uniform_extended, balanced=balanced)
    if compact_results and activation_rows is not None and compact_priority == "dispatches":
        # Rank only previously admitted groups. Keep singleton as the final fallback.
        choices = (*sorted(choices[:-1], key=lambda p: p.launches), choices[-1])
    for plan in choices:
        # A batch of independent attention matrices can fill unused output
        # slots when each matrix has one complete N group and one K segment.
        copies = [1]
        if (attention_matrices > 1 and plan.groups > 1
                and n == plan.groups * geometry.tile_n and len(plan.segments) == 1):
            panels, _ = plan.segments[0]
            copies = [c for c in (4, 2) if attention_matrices % c == 0
                      and plan.groups * c <= min(max_groups, geometry.output_slots)
                      and panels <= geometry.group_panel_capacity(plan.groups * c, False, packed_inputs, c)] + copies
        # If the allocator cannot retain all common weights, try the
        # independent image at the same width before reducing parallelism.
        layouts = [(count, share) for count in copies
                   for share in ((True, False) if count > 1 and kv_repeat % count == 0 else (False,))]
        for matrices, shared in layouts:
            trial = dict(tiles)
            try:
                selected = _tiles(design, geometry, plan.segments, out, trial, onchip=onchip,
                                  groups=plan.groups * matrices, cache=cache,
                                  activation_rows=activation_rows if plan.groups > 1 else None,
                                  compact_results=compact_results and plan.groups > 1 and activation_rows is not None,
                                  packed_inputs=packed_inputs and plan.groups > 1, matrices=matrices,
                                  forward_seeds=forward_seeds, forward_chain=forward_chain,
                                  pack_activation_rows=pack_activation_rows and activation_rows is not None and plan.groups > 1,
                                  relative_literals=relative_literals and plan.groups > 1, shared_weights=shared,
                                  banked_staging=banked_staging and plan.groups > 1 and activation_rows is not None,
                                  trim_prefills=trim_prefills and plan.groups > 1 and activation_rows is not None)
            except GroupReuseUnavailable:
                continue
            tiles.update(trial)
            read_bytes = plan.read_bytes * matrices
            if shared:
                retained = OperandReuse(plan.groups * plan.segments[0][0], geometry.register_bytes, matrices)
                read_bytes -= retained.avoided_read_bytes
            return replace(plan, matrices=matrices, shared_weights=shared, read_bytes=read_bytes,
                           write_bytes=plan.write_bytes * matrices), selected
    raise ValueError("no legal native tile image plan")


def _outputs(port):
    return [port] if isinstance(port, dict) else port


def _align(size, alignment=64):
    return -(-size // alignment) * alignment


def _layout(adapter, types, images, ports, *, clock, workspace_bytes, calls, onchip, target_memory=None,
            development_memory=None):
    base = ports[0][0][0]["address"]
    if onchip and target_memory is not None:
        raise ValueError("external DDR profiles require a board deployment")
    if development_memory is not None:
        if onchip or target_memory is not None:
            raise ValueError("development memory cannot select an onchip or FireSim placement")
        memory = development_ddr(development_memory)
    else:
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
        extent = max(extent, *(p["address"] + p["bytes"] - base for p in (*inputs, *outputs)))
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
    if development_memory is not None:
        deployment["development_memory"] = dict(development_memory)
        deployment["placement"] = "development"
    return deployment, plans, workspace, bytes(params), offsets


def _write_batches(ports, limit):
    """Runs of consecutive payloads that fit in the caller's staging buffer."""
    first = 0
    for i in range(1, len(ports)):
        previous, port = ports[i - 1], ports[i]
        if (port["address"] != previous["address"] + previous["bytes"]
                or port["address"] + port["bytes"] - ports[first]["address"] > limit):
            yield first, i
            first = i
    if ports:
        yield first, len(ports)


def _tile_input_writes(geometry, inputs, count, scratch_bytes, adjacent, matrices, shared_weights, forward_seeds=False):
    rows, cols, width = geometry.tile_m, geometry.tile_n, geometry.tile_k
    weight_tiles = count // matrices if shared_weights else count
    remainder = len(inputs) % (weight_tiles + matrices)
    if remainder not in (0, count):
        raise ValueError("invalid grouped operand/continuation arity")
    seeds = inputs[-count:] if remainder else []
    fp8_inputs = inputs[:-count] if seeds else inputs
    panels = len(fp8_inputs) // (weight_tiles + matrices)
    seed_writes = []
    # Consecutive host seeds are full physical tiles apart. A compact seed
    # leaves a gap, even when the device stores its live result halves together.
    seed_limit = scratch_bytes if adjacent and all(p["bytes"] == geometry.result_bytes for p in seeds) else 0
    for first, end in _write_batches(seeds, seed_limit):
        port = seeds[first]
        size = seeds[end - 1]["address"] + seeds[end - 1]["bytes"] - port["address"]
        seed_writes.append(f"  if (ctx->io.write(ctx->io.context, {port['address']}u, (const uint8_t *)(ctx->result + {first * rows * cols}u), {size}u)) return -2;")
    # Once all seeds have been uploaded, the previous result buffer is free
    # until the device finishes. It can hold several FP8 panels at no BSS cost.
    calls = []
    if fp8_inputs and "zero_padded_rows" in fp8_inputs[0]:
        calls.append(f"  if (activation_rows != {rows - fp8_inputs[0]['zero_padded_rows']}u) return -2;")
    if forward_seeds and seed_writes:
        seed_writes = ["  if (!seed_in_dram) {", *("  " + line for line in seed_writes), "  }"]
    if adjacent:
        calls.extend(seed_writes)
    scratch = "(uint8_t *)ctx->result" if adjacent else "ctx->operand"
    for first, end in _write_batches(fp8_inputs, scratch_bytes if adjacent else 0):
        base = fp8_inputs[first]["address"]
        for position in range(first, end):
            port = fp8_inputs[position]
            if count == 1:
                operand, tile_rows = ("activation", rows) if position % 2 == 0 else ("weight", cols)
                panel, tile_index = position // 2, 0
            else:
                operand, tile_rows = ("activation", rows) if position < matrices * panels else ("weight", cols)
                panel = position % panels
                tile_index = 0 if operand == "activation" else (position - matrices * panels) // panels
            source = operand + (f" + {tile_index * cols}u * stride" if tile_index else "")
            if operand == "activation" and matrices > 1:
                source = f"activation + {position // panels}u * activation_rows * stride"
            active = f"{operand}_rows"
            if count > 1 and operand == "weight":
                active = f"(weight_rows - {tile_index * cols}u < {cols}u ? weight_rows - {tile_index * cols}u : {cols}u)"
            if "zero_padded_rows" in port:
                if operand != "activation":
                    raise ValueError("only grouped activations may use row prefixes")
                tile_rows = rows - port["zero_padded_rows"]
            offset = panel * width
            delta = port["address"] - base
            destination = f"{scratch} + {delta}u" if delta else scratch
            calls.append(f"  atlas_panel({destination}, {source}, stride, offset + {offset}u, {active}, {tile_rows}u);")
        size = fp8_inputs[end - 1]["address"] + fp8_inputs[end - 1]["bytes"] - base
        calls.append(f"  if (ctx->io.write(ctx->io.context, {base}u, {scratch}, {size}u)) return -2;")
    if not adjacent:
        calls.extend(seed_writes)
    return calls


def _tile_source(geometry, images, ports, *, adjacent_writes=False, adjacent_reads=False, matrix_counts=None, shared_weight_images=(), image_loader="atlas_host_ensure_loaded", forward_seeds=False):
    rows, cols, width = geometry.tile_m, geometry.tile_n, geometry.tile_k
    group = cols // geometry.result_registers
    max_outputs = max(len(_outputs(output)) for _, output in ports)
    operand_field = "" if adjacent_writes else f"  uint8_t operand[{geometry.register_bytes}];\n"
    parts = [f"""
typedef struct {{
  atlas_host *host;
  atlas_tile_memory_io io;
  size_t polls;
{operand_field}  uint16_t result[{max_outputs * rows * cols}];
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
    if matrix_counts is None:
        matrix_counts = [1] * len(images)
    for index, ((inputs, output), image, matrices) in enumerate(zip(ports, images, matrix_counts, strict=True)):
        outputs = _outputs(output)
        count = len(outputs)
        symbol = f"tile_image_{index}"
        parts.append(program_array(symbol, image))
        access = [f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_READ}}" for p in inputs]
        access.extend(f"{{{p['address']}u, {p['bytes']}u, ATLAS_HOST_DEVICE_WRITE}}" for p in outputs)
        parts.append(f"static const atlas_host_buffer tile_buffers_{index}[] = {{{', '.join(access)}}};")
        calls = _tile_input_writes(geometry, inputs, count, max_outputs * geometry.result_bytes, adjacent_writes, matrices,
                                   index in shared_weight_images, forward_seeds)
        reads = []
        if (adjacent_reads and count > 1 and all(
            port["bytes"] == geometry.result_bytes and port["address"] == outputs[0]["address"] + i * geometry.result_bytes
            for i, port in enumerate(outputs)
        )):
            # The final N tile may use only its first half. Short M tails can
            # have a gap in every tile and still follow the per-half path below.
            last_half_start = count * cols - group
            reads.append(f"""  if (!final_segment || activation_rows == {rows}u) {{
    size_t bytes = {count * geometry.result_bytes}u;
    if (final_segment && weight_rows <= {last_half_start}u) bytes -= {geometry.register_bytes}u;
    return ctx->io.read(ctx->io.context, {outputs[0]['address']}u, (uint8_t *)ctx->result, bytes) ? -2 : 0;
  }}""")
        for tile_index, output in enumerate(outputs):
            if output.get("layout") == "bf16_compact_column_halves":
                half_bytes = output["bytes"] // 2
                # Restore the physical column-half stride for the host epilogue and seed.
                # The seed DMA supplies zeros for the omitted tail of the second half.
                reads.append(f"""  {{
    uint8_t *result = (uint8_t *)(ctx->result + {tile_index * rows * cols}u);
    const size_t size = final_segment && weight_rows <= {tile_index * cols + group}u ? {half_bytes}u : {output['bytes']}u;
    if (ctx->io.read(ctx->io.context, {output['address']}u, result, size)) return -2;
    if (size > {half_bytes}u)
      memmove(result + {geometry.register_bytes}u, result + {half_bytes}u, {half_bytes}u);
    if (!final_segment) memset(result + {half_bytes}u, 0, {geometry.register_bytes - half_bytes}u);
  }}""")
                continue
            reads.append(f"""  {{
    const size_t live_cols = weight_rows - {tile_index * cols}u < {cols}u ? weight_rows - {tile_index * cols}u : {cols}u;
    uint16_t *result = ctx->result + {tile_index * rows * cols}u;
    if (!final_segment || (activation_rows == {rows}u && live_cols > {cols - group}u)) {{
      if (ctx->io.read(ctx->io.context, {output['address']}u, (uint8_t *)result, {output['bytes']}u)) return -2;
    }} else for (size_t half = 0; half * {group}u < live_cols; ++half) {{
      const size_t byte_offset = half * {geometry.register_bytes}u;
      if (ctx->io.read(ctx->io.context, {output['address']}u + byte_offset,
                       (uint8_t *)result + byte_offset, activation_rows * {group * 2}u)) return -2;
    }}
  }}""")
        if forward_seeds and all(port["dtype"] != "bf16" for port in inputs):
            calls.insert(0, "  (void)seed_in_dram;")
        extra_arguments = ", int seed_in_dram, int retain_result" if forward_seeds else ""
        retain = "  if (retain_result) return 0;" if forward_seeds else ""
        parts.append(f"""
static int atlas_tile_{index}(atlas_authored_context *ctx, const uint8_t *activation, const uint8_t *weight,
                             size_t stride, size_t offset, size_t activation_rows, size_t weight_rows,
                             int final_segment{extra_arguments}) {{
{chr(10).join(calls)}
  int status = {image_loader}(ctx->host, {symbol}, sizeof({symbol}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs)+count}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
{retain}
  /* Intermediate results supply the next image's seed in its declared layout. */
{chr(10).join(reads)}
  return 0;
}}
""")
    return "\n".join(parts)


def _forwarded_edges(tiles, selected):
    # Each partial is private to one synchronous K reduction. The host writes
    # only the following image's FP8 operands between completion and start.
    images = list(tiles.items())
    edges = set()
    for position, (producer, consumer) in enumerate(zip(selected, selected[1:])):
        key, (_, _, (_, result)) = images[producer]
        if "reset-output-offset" not in key and "continuation-frame" not in key:
            continue
        next_key, (_, _, (inputs, _)) = images[consumer]
        outputs = _outputs(result)
        seeds = inputs[-len(outputs):]

        def ports(items):
            return [(p["address"], p["bytes"], (p["dtype"], p["layout"])) for p in items]

        writes = [(p["address"], p["bytes"]) for p in inputs[:-len(outputs)]]
        if (not next_key[1] or any(p["layout"] != "bf16_column_halves" for p in outputs)
                or not can_forward_private_ports(ports(outputs), ports(seeds), writes)):
            raise ValueError("private result does not match the next image's live seed ports")
        edges.add(position)
    return edges


def _tile_calls(geometry, k, selected, panels, matrices=1, stacked_heads=1, forwarded=None):
    live_rows = "mr" if stacked_heads == 1 else f"mr * {stacked_heads}u"
    calls, offset = [], 0
    for position, index in enumerate(selected):
        flags = "" if forwarded is None else f", {int(position - 1 in forwarded)}, {int(position in forwarded)}"
        calls.append(f"""      status = atlas_tile_{index}(ctx, activation + row * {k}u, weight + col * {k}u,
                            {k}u, {offset}u, {live_rows}, nr * {matrices}u, {int(position == len(selected) - 1)}{flags});
      if (status) return status;""")
        offset += panels[index] * geometry.tile_k
    return "\n".join(calls)


def _linear(geometry, shape, linear, selected, panels, entry, *, groups=1, forwarded=None):
    m, n, k, spatial = shape
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    calls = _tile_calls(geometry, k, selected, panels, forwarded=forwarded)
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
          const size_t physical = (j / {cols}u) * {rows * cols}u + (j % {cols}u / {group}u) * {rows * group}u + i * {group}u + j % {group}u;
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


def _attention(geometry, shape, selected, panels, entry, *, groups=1, matrices=1, stacked_heads=1, forwarded=None,
               rhs_repeat=1):
    batch, m, n, k, shift, *exponents = shape
    shared, = exponents or [(False, False)]
    lhs_index, rhs_index = ("0" if scalar else "matrix + head" for scalar in shared)
    rows, cols = geometry.tile_m, geometry.tile_n
    group = cols // geometry.result_registers
    if matrices > 1 and (batch % matrices or m > rows or n != groups * cols or len(selected) != 1):
        raise ValueError("batched attention requires complete matrices in one N group and K segment")
    if stacked_heads > 1 and (matrices != 1 or m * stacked_heads > rows or batch % stacked_heads):
        raise ValueError("shared attention heads must fit one M tile in complete batches")
    heads = matrices * stacked_heads
    rhs_matrix = "matrix"
    if rhs_repeat > 1:
        if shared[1] or rhs_repeat % heads:
            raise ValueError("compact attention RHS must contain complete groups with per-head exponents")
        rhs_matrix = f"(matrix / {rhs_repeat}u)"
        rhs_index = f"((matrix + head) / {rhs_repeat}u)"
    calls = _tile_calls(geometry, k, selected, panels, matrices, stacked_heads, forwarded)
    output_tile = f"head * {groups}u + j / {cols}u" if stacked_heads == 1 else f"j / {cols}u"
    output_row = "i" if stacked_heads == 1 else f"head * {m}u + i"
    return f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  const uint8_t *lhs = inputs[0], *rhs = inputs[2];
  const int32_t *lhs_exp = inputs[1], *rhs_exp = inputs[3];
  float *result = outputs[0];
  for (size_t matrix = 0; matrix < {batch}u; matrix += {heads}u) {{
    const uint8_t *activation = lhs + matrix * {m * k}u;
    const uint8_t *weight = rhs + {rhs_matrix} * {n * k}u;
    float scale[{heads}];
    for (size_t head = 0; head < {heads}u; ++head) {{
      const int64_t exponent = (int64_t)lhs_exp[{lhs_index}] + rhs_exp[{rhs_index}] + ({shift});
      if (exponent < -126 || exponent > 127) return -3;
      scale[head] = atlas_float((uint32_t)(exponent + 127) << 23);
    }}
    for (size_t row = 0; row < {m}u; row += {rows}u) {{
      const size_t mr = {m}u - row < {rows}u ? {m}u - row : {rows}u;
      for (size_t col = 0; col < {n}u; col += {cols * groups}u) {{
        const size_t nr = {n}u - col < {cols * groups}u ? {n}u - col : {cols * groups}u;
        int status;
{calls}
        for (size_t head = 0; head < {heads}u; ++head) {{
          for (size_t i = 0; i < mr; ++i) {{
            for (size_t j = 0; j < nr; ++j) {{
              const size_t physical = ({output_tile}) * {rows * cols}u
                  + (j % {cols}u / {group}u) * {rows * group}u + ({output_row}) * {group}u + j % {group}u;
              const float accumulator = atlas_float((uint32_t)ctx->result[physical] << 16);
              result[((matrix + head) * {m}u + row + i) * {n}u + col + j] = accumulator * scale[head];
            }}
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
    residency = deployment['provider'].get('imem_residency')
    image_storage, image_policy = '', 'atlas_host_keep_images(host, NULL, 0, NULL, 0)'
    if residency:
        image_storage = f"""
static uint32_t driver_imem_copy[{residency['copy_words']}];
static atlas_host_image_slot driver_imem_slots[{residency['slots']}];
_Static_assert(sizeof(driver_imem_copy) == {residency['host_shadow_bytes']}u, "IMEM shadow footprint differs");
_Static_assert(sizeof(driver_imem_slots) == {residency['host_slot_bytes']}u, "IMEM slot footprint differs");
"""
        image_policy = (f"atlas_host_keep_images(host, driver_imem_copy, {residency['copy_words']}u, "
                        f"driver_imem_slots, {residency['slots']}u)")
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
{image_storage}
const atlas_authored_hash_range merlin_deployment_hash_ranges[] = {{
  {hashes}
}};
const size_t merlin_deployment_hash_count = {len(outputs)}u;
int merlin_deployment_bind(atlas_host *host, atlas_tile_memory_io io, size_t polls) {{
  if (!host || !io.write || !io.read || !polls) return -1;
  int status = {image_policy};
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


def publish_application(mixed, design, out, *, clock, binaries, runtime, onchip=False, target_memory=None,
                        development_memory=None):
    adapter, manifest = mixed.adapter, mixed.manifest
    geometry = TileABI.selected(design, binaries)
    if onchip:
        geometry = replace(geometry, input_base=SOC.memory_region("atlas_data").base)
    inputs = (*adapter.inputs, *adapter.constants)
    types = {slot: Param(slot, str(value.type.element_type), value.type.get_shape())
             for slot, value in adapter.slots.items() if hasattr(value.type, "get_shape")}
    phases, entries, sources, members, tiles = [], [], [], {}, {}
    host_temporaries, tile_cache = {}, {}
    image_schedules = {}
    grouping = os.environ.get("ATLAS_NATIVE_GROUPING", "bounded")
    if grouping not in ("bounded", "off"):
        raise ValueError("ATLAS_NATIVE_GROUPING must be bounded or off")
    group_limit = os.environ.get('ATLAS_NATIVE_OUTPUT_GROUP_LIMIT', '4')
    if group_limit not in ('4', '8'):
        raise ValueError('ATLAS_NATIVE_OUTPUT_GROUP_LIMIT must be 4 or 8')
    activation_dma = os.environ.get("ATLAS_NATIVE_ACTIVATION_DMA", "full")
    if activation_dma not in ("full", "live-rows", "live-rows-fixed-groups", "live-rows-and-results"):
        raise ValueError("ATLAS_NATIVE_ACTIVATION_DMA must be full, live-rows, live-rows-fixed-groups, or live-rows-and-results")
    input_layout = os.environ.get("ATLAS_NATIVE_INPUT_SLOTS", "bf16-stride")
    if input_layout not in ("bf16-stride", "packed-fp8", "packed-live-rows"):
        raise ValueError("ATLAS_NATIVE_INPUT_SLOTS must be bf16-stride, packed-fp8, or packed-live-rows")
    continuation_io = os.environ.get("ATLAS_NATIVE_CONTINUATION_IO", "host")
    if continuation_io not in ("host", "forward-reset", "forward-chain"):
        raise ValueError("ATLAS_NATIVE_CONTINUATION_IO must be host, forward-reset or forward-chain")
    staging_policy = os.environ.get("ATLAS_NATIVE_DMA_STAGING", "single-bank")
    if staging_policy not in ("single-bank", "banked-live-rows", "banked-live-suffix"):
        raise ValueError("ATLAS_NATIVE_DMA_STAGING must be single-bank, banked-live-rows, or banked-live-suffix")
    literal_policy = os.environ.get("ATLAS_NATIVE_SCALAR_LITERALS", "absolute")
    if literal_policy not in ("absolute", "relative"):
        raise ValueError("ATLAS_NATIVE_SCALAR_LITERALS must be absolute or relative")
    batch_policy = os.environ.get("ATLAS_NATIVE_ATTENTION_BATCHES", "separate")
    if batch_policy not in ("separate", "grouped", "shared-kv-rows", "shared-kv"):
        raise ValueError("ATLAS_NATIVE_ATTENTION_BATCHES must be separate, grouped, shared-kv-rows, or shared-kv")
    write_policy = os.environ.get("ATLAS_NATIVE_HOST_WRITES", "per-port")
    if write_policy not in ("per-port", "adjacent"):
        raise ValueError("ATLAS_NATIVE_HOST_WRITES must be per-port or adjacent")
    read_policy = os.environ.get("ATLAS_NATIVE_HOST_READS", "per-port")
    if read_policy not in ("per-port", "adjacent"):
        raise ValueError("ATLAS_NATIVE_HOST_READS must be per-port or adjacent")
    compact_priority = os.environ.get("ATLAS_NATIVE_COMPACT_GROUP_PRIORITY", "traffic")
    if compact_priority not in ("traffic", "dispatches"):
        raise ValueError("ATLAS_NATIVE_COMPACT_GROUP_PRIORITY must be traffic or dispatches")
    segment_policy = os.environ.get("ATLAS_NATIVE_K_SEGMENTS", "greedy")
    if segment_policy not in ("greedy", "uniform-continuations", "extended-continuations", "uniform-26", "balanced"):
        raise ValueError("ATLAS_NATIVE_K_SEGMENTS must be greedy, uniform-continuations, extended-continuations, uniform-26, or balanced")
    imem_policy = os.environ.get('ATLAS_NATIVE_IMEM_RESIDENCY', 'off')
    if imem_policy not in ('off', 'auto', 'compact'):
        raise ValueError('ATLAS_NATIVE_IMEM_RESIDENCY must be off, auto, or compact')
    workspace_policy = os.environ.get("ATLAS_NATIVE_WORKSPACE", "released")
    if workspace_policy not in ("released", "lifetime"):
        raise ValueError("ATLAS_NATIVE_WORKSPACE must be released or lifetime")
    host_layouts = os.environ.get("ATLAS_NATIVE_HOST_LAYOUTS", "dense")
    if host_layouts not in ("dense", "fold-extracts"):
        raise ValueError("ATLAS_NATIVE_HOST_LAYOUTS must be dense or fold-extracts")
    quantizer_policy = os.environ.get("ATLAS_NATIVE_QUANTIZER_REUSE", "off")
    if quantizer_policy not in ("off", "proven"):
        raise ValueError("ATLAS_NATIVE_QUANTIZER_REUSE must be off or proven")
    regions, graph, returns, folded = manifest["regions"], mixed.graph, adapter.returns, {}
    if quantizer_policy == "proven":
        regions, graph, returns, folded, quantizer_stats = deployment_quantizers(mixed, inputs)
    private_packs = {}
    calls = [dict(placement="accelerator" if step.target == "device" else "host") for step in graph.steps]
    for index, region in enumerate(regions):
        ops = [adapter.nodes[key] for key in region["operations"]]
        entry = f"atlas_phase_{index}"
        reads = [adapter.slots[key] for key in region["inputs"]]
        writes = [adapter.slots[key] for key in region["outputs"]]
        if len(ops) == 1 and isinstance(ops[0], QuantizeActOp):
            quantizer = ops[0]
            fixed, groups = _quantizer_contract(quantizer)
            count = prod(quantizer.input.type.get_shape())
            layout = folded.get(quantizer)
            repeat = layout.repeat if layout else 1
            transpose = quantizer.input.type.get_shape()[-2:] if layout and layout.transpose else None
            codes = adapter.slots[layout.codes_slot] if layout else quantizer.codes
            if repeat > 1:
                calls[index]["folded_head_broadcast"] = dict(repeat=repeat, logical_elements=count,
                                                           source_elements=count // repeat,
                                                           transposed_codes=transpose is not None)
            pack = dict(name=entry, count=count, group_repeat=repeat, transpose=transpose, fixed=fixed,
                        groups=groups, dtype="bf16", code_index=writes.index(codes),
                        exponent_index=writes.index(quantizer.exponent))
            if layout and (consumer := private_rhs_consumer(codes, quantizer.exponent)) is not None:
                # The selected accelerator image determines whether it shares this weight.
                private_packs[consumer] = (len(sources), index, region["outputs"], pack)
            sources.append(emit_pack(**pack))
            entries.append((entry, None))
        elif region["target"] == "device":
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
            # A single partial M tile gives every callback in this region the
            # same number of live activation rows, including K continuations.
            attention = isinstance(operation, (QKMatmulOp, PVMatmulOp))
            repeat = (_shared_kv_repeat(operation) if attention and grouping == "bounded"
                      and (batch_policy == "shared-kv" or batch_policy == "shared-kv-rows" and m < geometry.tile_m) else 1)
            stacked = shared_rhs_heads(repeat, m, geometry.tile_m)
            live_rows = m * stacked
            activation_rows = live_rows if activation_dma != "full" and live_rows < geometry.tile_m else None
            batchable = (batch_policy != "separate" and attention and m <= geometry.tile_m and stacked == 1)
            plan, selected = _select_tiles(design, geometry, n, k, out.parent / "oot", tiles,
                                          onchip=onchip, cache=tile_cache, enabled=grouping == "bounded",
                                          max_groups=int(group_limit), uniform_continuations=segment_policy != "greedy",
                                          extended_continuations=segment_policy == "extended-continuations",
                                          uniform_extended=segment_policy == "uniform-26", balanced=segment_policy == "balanced",
                                          activation_rows=activation_rows, fixed_groups=activation_dma == "live-rows-fixed-groups",
                                          compact_results=activation_dma == "live-rows-and-results", compact_priority=compact_priority,
                                          packed_inputs=input_layout != "bf16-stride", attention_matrices=batch if batchable else 1,
                                          forward_seeds=continuation_io != "host", forward_chain=continuation_io == "forward-chain",
                                          pack_activation_rows=input_layout == "packed-live-rows",
                                          relative_literals=literal_policy == "relative",
                                          kv_repeat=repeat if batch_policy == "shared-kv" else 1,
                                          banked_staging=staging_policy != "single-bank", trim_prefills=staging_policy == "banked-live-suffix")
            forwarded = _forwarded_edges(tiles, selected) if continuation_io != "host" else None
            panels = [key[0] for key in tiles]
            if isinstance(operation, (QKMatmulOp, PVMatmulOp)):
                rhs_repeat = 1
                if operation in private_packs and repeat > 1 and (plan.matrices == 1 or plan.shared_weights):
                    position, producer, slots, pack = private_packs[operation]
                    if pack["group_repeat"] != repeat or repeat % (stacked * plan.matrices):
                        raise ValueError("inconsistent private quantizer and scheduled head grouping")
                    rhs_repeat = repeat
                    sources[position] = emit_pack(**dict(pack, count=pack["count"] // repeat,
                                                        groups=pack["groups"] // repeat, group_repeat=1))
                    for slot in slots:
                        param = types[slot]
                        types[slot] = replace(param, shape=(param.size // repeat,))
                    calls[producer]["folded_head_broadcast"]["private_rhs"] = True
                sources.append(_attention(geometry, shape, selected, panels, entry, groups=plan.groups,
                                          matrices=plan.matrices, stacked_heads=stacked, forwarded=forwarded,
                                          rhs_repeat=rhs_repeat))
            else:
                sources.append(_linear(geometry, shape, operation, selected, panels, entry, groups=plan.groups, forwarded=forwarded))
            calls[index]["tile_grouping"] = plan.record()
            if forwarded:
                calls[index]["tile_grouping"]["forward_first_seed"] = True
                if continuation_io == "forward-chain":
                    calls[index]["tile_grouping"]["forwarded_seed_edges"] = sorted(forwarded)
            if stacked > 1:
                calls[index]["tile_grouping"].update(axis="batch-m+n", heads_per_m_tile=stacked)
            m_tiles = (batch // (plan.matrices * stacked)) * -(-m // geometry.tile_m)
            calls[index]["launches_per_invocation"] = m_tiles * plan.launches
            image_schedules[index] = (selected, m_tiles * -(-n // (geometry.tile_n * plan.groups)))
            if isinstance(operation, (QLinearOp, QKMatmulOp, PVMatmulOp)):
                calls[index]["source_contraction"] = dict(batch=batch, m=m, n=n, k=k,
                                                          useful_macs=dict(mxu0=0, mxu1=batch * m * n * k))
            entries.append((entry, None))
        else:
            directory = out.parent / f"host-{index}"
            rv64, params, temporary_bytes = compile_region(
                directory, entry, reads, writes, ops, HostProfile.load(runtime.parent),
                fold_operand_permutations=host_layouts == "fold-extracts")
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
    if not tiles:
        raise ValueError("the authored deployment needs an Atlas device contraction")
    _, images, ports = zip(*tiles.values(), strict=True)
    driver = static_driver(graph, inputs=inputs, returns=returns, types=types, entries=entries,
                           host_temporaries=host_temporaries, compact_workspace=workspace_policy == "lifetime")
    placement, plans, workspace, params, offsets = _layout(adapter, types, images, ports, clock=clock,
                                                         workspace_bytes=driver.workspace_bytes, calls=calls, onchip=onchip,
                                                         target_memory=target_memory, development_memory=development_memory)
    from .authored_imem import select as select_imem
    residency = select_imem(placement, images, image_schedules, enabled=imem_policy != 'off',
                            compact=imem_policy == 'compact')
    placement['native_optimization_policy'] = dict(grouping=grouping, max_output_groups=int(group_limit),
                                                  instruction_residency=imem_policy)
    if workspace_policy == "lifetime":
        placement["native_optimization_policy"]["workspace"] = workspace_policy
    if host_layouts == "fold-extracts":
        placement["native_optimization_policy"]["host_layouts"] = host_layouts
    if quantizer_policy == "proven":
        placement["native_optimization_policy"]["quantizer_reuse"] = quantizer_policy
        placement["quantizer_reuse"] = quantizer_stats
    if continuation_io != "host":
        placement["native_optimization_policy"]["continuation_io"] = continuation_io
    if staging_policy != "single-bank":
        placement["native_optimization_policy"]["dma_staging"] = staging_policy
    if literal_policy == "relative":
        placement["native_optimization_policy"]["scalar_literals"] = literal_policy
    if batch_policy != "separate":
        placement["native_optimization_policy"]["attention_batches"] = batch_policy
    if write_policy == "adjacent":
        placement["native_optimization_policy"]["host_writes"] = write_policy
    if read_policy == "adjacent":
        placement["native_optimization_policy"]["host_reads"] = read_policy
    if input_layout != "bf16-stride":
        placement["native_optimization_policy"]["input_slots"] = input_layout
    if activation_dma != "full":
        placement["native_optimization_policy"]["activation_dma"] = activation_dma
    if activation_dma == "live-rows-and-results" and compact_priority != "traffic":
        placement["native_optimization_policy"]["compact_group_priority"] = compact_priority
    if segment_policy != "greedy":
        placement['native_optimization_policy']['k_segments'] = segment_policy
    mapped = {row["id"]: row["address"] for row in placement["inputs"]}
    mapped.update({key: placement["parameters"]["address"] + offset for key, offset in offsets.items()})
    header, binding = _driver(placement, workspace, [mapped[key] for key in inputs])
    headers = runtime_headers(runtime)
    combined_h = (headers["atlas_host_layout.h"] + headers["atlas_host.h"].replace('#include "atlas_host_layout.h"', ""))
    source = '#include "deployment_adapter.h"\n' + (runtime / "atlas_host.c").read_text().replace('#include "atlas_host.h"', "")
    callbacks = _tile_source(geometry, images, ports, adjacent_writes=write_policy == "adjacent",
                             adjacent_reads=read_policy == "adjacent", matrix_counts=[key[3] for key in tiles],
                             shared_weight_images={i for i, key in enumerate(tiles) if "shared-weights" in key},
                             image_loader=residency["runtime"] if residency and imem_policy == "compact" else "atlas_host_ensure_loaded",
                             forward_seeds=continuation_io != "host")
    source += driver.source + callbacks + "\n".join(sources) + binding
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
