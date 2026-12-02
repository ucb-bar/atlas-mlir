"""Bind checked affine pointwise loops to the existing Atlas C launch interface."""

from __future__ import annotations

import hashlib
import json
import os
from math import prod
from pathlib import Path

from merlin.compile.c_conversions import render_bf16_codes_c, render_f32_array_c
from merlin.compile.c_pointwise import render_pointwise_c
from merlin.semantic_compiler.target_binding import verify_native_publication

from .binding import (
    DRAM_BASE,
    NATIVE_CHECKS,
    NATIVE_PIPELINES,
    RTL_REVISION,
    TILE_BYTES,
    _run,
    check_io_memory_manifest,
    dram_slots,
)
from .pointwise import (
    prepare_execution_plan,
    prepare_source,
    selected_body_descriptor,
    virtual_program,
)
from .tile_io_c import render_tile_io_package


def prepare_c_package(
    source,
    compiled,
    name,
    *,
    target_source,
    runtime_linkage="separate",
    allow_math=False,
    bf16_policy=None,
    rne_add_policy=None,
    exp_policy=None,
    raw_inputs=frozenset(),
    raw_output=False,
    resident_inputs=None,
    resident_output=None,
):
    precision = prepare_source(source, allow_math=allow_math, bf16_policy=bf16_policy,
                               rne_add_policy=rne_add_policy, exp_policy=exp_policy)
    return prepare_precision_c_package(precision, compiled, name, target_source=target_source,
                                       runtime_linkage=runtime_linkage, raw_inputs=raw_inputs,
                                       raw_output=raw_output, resident_inputs=resident_inputs or {},
                                       resident_output=resident_output)


def resident_boundaries(precision, resident_inputs, resident_output, execution):
    """Per-call-site boundary configurations of a pointwise region's resident ports.

    Returns ``(directory, configuration, operand)`` rows; ``operand`` is the
    operand index of an admission or ``None`` for the published result.
    """
    from .device_representation import publish_status_address
    from .resident_boundary import configuration, finite_ranges

    full_plan, _, streaming = prepare_execution_plan(precision.request)
    if (resident_inputs or resident_output) and streaming:
        raise ValueError("streamed pointwise regions have no device-resident ports")
    rows, uses = [], {}
    for operand, (key, spec) in enumerate(zip(precision.record()["inputs"], precision.operand_specs, strict=True)):
        if key in resident_inputs:
            address, height, width, status = resident_inputs[key]
            # Each admitting operand owns one status page of its consumer's block.
            status += 2048 * uses.get(key, 0)
            uses[key] = uses.get(key, 0) + 1
            if (height, width) != full_plan.shape:
                raise ValueError("resident input geometry differs from the pointwise iteration space")
            rows.append((f"boundary_admit_{operand}", configuration(
                role="admit", source=address, destination=execution["input_addresses"][operand],
                status=status, rows=height, cols=width, ranges=finite_ranges(spec),
                pad=int.from_bytes(full_plan.input_pad(operand), "little"),
                target_identity=precision.request.target_identity), operand))
    if resident_output is not None:
        address, height, width = resident_output
        if (height, width) != full_plan.shape:
            raise ValueError("resident output geometry differs from the pointwise iteration space")
        rows.append(("boundary_publish", configuration(
            role="publish", source=execution["output_addresses"][0], destination=address,
            status=publish_status_address(), rows=height, cols=width,
            target_identity=precision.request.target_identity), None))
    return rows


def render_tile_gather_c(plan, prefix):
    """Dense logical BF16 codes of a full ``plan.shape`` view held as device pair tiles."""
    m, n = plan.shape
    columns = plan.tile_counts[1]
    return f"""static void {prefix}(uint8_t *dense,const uint8_t *tiles) {{
  for (size_t row=0;row<{m}u;++row) for (size_t col=0;col<{n}u;++col) {{
    size_t r=row%32u,c=col%32u;
    size_t at=((row/32u)*{columns}u+col/32u)*2048u+(c/16u)*1024u+(r*16u+c%16u)*2u;
    __builtin_memcpy(dense+(row*{n}u+col)*2u,tiles+at,2u);
  }}
}}
"""


def prepare_precision_c_package(precision, compiled, name, *, target_source, runtime_linkage="separate",
                                raw_inputs=frozenset(), raw_output=False, resident_inputs=None,
                                resident_output=None):
    """Replay a precision-owned target and render its explicit source operands.

    ``raw_inputs`` (source input IDs) and ``raw_output`` select ports carried as
    device BF16 pair tiles. A raw input is gathered and admitted by the raw
    BF16 code check of its operand's spec, which ``bf16_passthrough`` proves
    equal to the f32 encode of the exactly widened codes.
    """
    source = precision.source
    request = precision.request
    arity = len(request.nodes) - 1
    full_plan, plan, streaming = prepare_execution_plan(request)
    manifest = json.loads((compiled / "manifest.json").read_text())
    check_io_memory_manifest(manifest)
    verify_native_publication(
        compiled,
        manifest,
        engine="merlin_native",
        request_digest=request.digest(),
        target_identity=request.target_identity,
    )
    body_manifest = json.loads((compiled / "body/manifest.json").read_text())
    inventory_sha = hashlib.sha256((target_source / "docs/selected-variant-inventory.json").read_bytes()).hexdigest()
    if body_manifest.get("target_inventory_sha256") != inventory_sha:
        raise ValueError("pointwise runtime differs from the compiled target inventory")
    verify_native_publication(
        compiled / "body",
        body_manifest,
        engine="merlin_native",
        request_digest=plan.body_request().digest(),
        target_identity=request.target_identity,
    )
    if manifest.get("schema") != "atlas.native_pointwise_compilation.v1" or manifest.get(
        "body_check_fingerprint"
    ) != body_manifest.get("native_check_fingerprint"):
        raise ValueError("pointwise body differs from its native publication")
    descriptor = selected_body_descriptor(plan, compiled / "body")
    if manifest.get("selected_body_descriptor") != descriptor:
        raise ValueError("pointwise loop differs from its native selected tile")
    execution = json.loads((compiled / "execution_plan.json").read_text())
    addresses, outputs = (
        execution.get("input_addresses"),
        execution.get("output_addresses"),
    )
    if not isinstance(addresses, list) or len(addresses) != arity or not isinstance(outputs, list) or len(outputs) != 1:
        raise ValueError("pointwise image needs every input range and one output range")
    output = outputs[0]
    ranges = []
    sizes = (*plan.input_packed_bytes, plan.packed_bytes)
    for address, size in zip([*addresses, output], sizes, strict=True):
        if (
            type(address) is not int
            or address < DRAM_BASE
            or (address - DRAM_BASE) % TILE_BYTES
            or address + size > DRAM_BASE + dram_slots() * TILE_BYTES
        ):
            raise ValueError("pointwise byte address is unaligned or outside the selected window")
        ranges.append((address, address + size))
    if any(a < d and c < b for i, (a, b) in enumerate(ranges) for c, d in ranges[i + 1 :]):
        raise ValueError("pointwise input/output ranges overlap")
    expected = {
        "schema": "atlas.pointwise_execution_plan.v1",
        "shape": list(plan.shape),
        "input_addresses": addresses,
        "input_buffer_bytes": list(plan.input_packed_bytes),
        "output_addresses": [output],
        "output_bytes": plan.packed_bytes,
        "output_physical_layouts": ["mn_tiles_bf16_pair_halves"],
        "tiling": plan.record(),
        **({"streaming": streaming, "source_tiling": full_plan.record()} if streaming else {}),
    }
    if execution != expected or (compiled / "atlas-virtual.mlir").read_text() != virtual_program(
        plan, addresses, output, descriptor
    ):
        raise ValueError("pointwise program or ABI differs from source replay")
    binary = (compiled / "program.bin").read_bytes()
    physical = json.loads((compiled / "physical-program.json").read_text())
    if physical.get("selected_rtl_revision") != RTL_REVISION or binary != b"".join(
        row["word_u32"].to_bytes(4, "little") for row in physical["instructions"]
    ):
        raise ValueError("pointwise binary differs from its selected physical words")
    # Hashes detect changed files. Replay also binds a consistently rehashed
    # machine program to this source operation, placement and pass pipeline.
    pipeline = manifest.get("lowering_pipeline")
    if pipeline not in NATIVE_PIPELINES:
        raise ValueError("pointwise compilation has an unknown lowering pipeline")
    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", target_source / "build/bin"))
    machine = _run(
        [str(tools / "atlas-opt"), *NATIVE_PIPELINES[pipeline], "-"],
        input_text=virtual_program(plan, addresses, output, descriptor),
    )
    _run(
        [str(tools / "atlas-opt"), *NATIVE_CHECKS, "--verify-atlas-timing", "-"],
        input_text=machine,
    )
    replayed = json.loads(_run([str(tools / "atlas-emit"), "--program-json", "-"], input_text=machine))
    if binary != b"".join(row["word_u32"].to_bytes(4, "little") for row in replayed["instructions"]):
        raise ValueError("pointwise encoded program differs from source lowering")
    elements = [prod(node.type.shape) for node in request.nodes]
    output_dtype = source.nodes[-1].type.dtype
    source_dtype = getattr(precision, "input_dtype", output_dtype)
    encode = render_bf16_codes_c if source_dtype == "bf16" else render_f32_array_c
    source_inputs = tuple(node.id for node in source.nodes if node.effect in {"input", "constant"})
    operand_sources = precision.record()["inputs"]
    raw_operands = frozenset(i for i, key in enumerate(operand_sources) if key in raw_inputs)
    from .resident_boundary import load_boundary

    resident_inputs = resident_inputs or {}
    if set(raw_inputs) & set(resident_inputs) or (raw_output and resident_output is not None):
        raise ValueError("a port is either host tiles or device resident")
    resident = {}
    for directory, config, operand in resident_boundaries(precision, resident_inputs, resident_output, execution):
        binary_words, footprint = load_boundary(compiled.parent / f"{compiled.name}_{directory}", config,
                                                target_source=target_source)
        resident["output" if operand is None else operand] = (directory, binary_words, footprint)
    if source_dtype != "f32" and resident:
        raise ValueError("device-resident pointwise ports need f32 source values")
    if (not set(raw_inputs) <= set(operand_sources) or (raw_operands or raw_output) and source_dtype != "f32"
            or (raw_operands or raw_output) and full_plan.tile_shape != (32, 32)):
        raise ValueError("pointwise raw tile ports need f32 source values in 32x32 BF16 tiles")
    from merlin.semantic_compiler.model import pointwise_identity_maps

    identity = pointwise_identity_maps(len(full_plan.logical_shape), 1)[0]
    for i in raw_operands:
        if (full_plan.input_shape(i) != full_plan.shape or request.nodes[i].type.shape != full_plan.logical_shape
                or full_plan.input_map(i) != identity):
            raise ValueError("a raw tile input needs an identity view of the full iteration space")
    helpers = (
        render_pointwise_c(full_plan, name)
        + "\n"
        + "\n".join(
            (render_bf16_codes_c(spec, count, name + f"_encode_{i}")
             + render_tile_gather_c(full_plan, name + f"_gather_{i}")) if i in raw_operands
            else encode(spec, count, name + f"_encode_{i}")
            for i, (count, spec) in enumerate(zip(elements[:-1], precision.operand_specs, strict=True))
        )
    )
    io_record, files = render_tile_io_package(
        request,
        binary,
        execution,
        name,
        target_source=target_source,
        runtime_linkage=runtime_linkage,
        packed_sizes=(*full_plan.input_packed_bytes, full_plan.packed_bytes),
        streaming=streaming,
        tile_bytes=plan.tile_bytes,
        helpers=helpers,
        source_dtype=source_dtype,
        output_dtype=output_dtype,
        source_input_indices=tuple(source_inputs.index(key) for key in precision.record()["inputs"]),
        raw_operands=raw_operands,
        raw_output=raw_output,
        resident={key: value[1:] for key, value in resident.items()},
    )
    return {
        **io_record,
        **({"resident_programs": [value[0] for value in resident.values()]} if resident else {}),
        "precision_plan": precision.record(),
        **({"streaming": streaming} if streaming else {}),
        "input_node_ids": list(source_inputs),
        "output_node_ids": list(source.outputs),
        "native_manifest_sha256": hashlib.sha256((compiled / "manifest.json").read_bytes()).hexdigest(),
    }, files
