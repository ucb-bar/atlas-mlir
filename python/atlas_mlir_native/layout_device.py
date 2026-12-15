"""Exact affine layouts expressed as typed virtual DMA, slot and XLU operations.

Only raw bytes cross the host boundary. The common compiler allocates and times
these operations and verifies its six ordinary source contracts.
"""
from __future__ import annotations

from .native_support import io_memory_base as selected_io_base
from dataclasses import dataclass, replace
from hashlib import sha256
from math import prod
from pathlib import Path
import json
import os

from merlin.compiler.semantic.model import IndexMap, pointwise_identity_maps
from merlin.compiler.semantic.target_binding import NativeCompilationError, verify_native_publication
from .layout_transport import _segment, _strides, concat_segments, virtual_transfers, xlu_segment
from .memory_windows import dma_span_in_window
from .native_support import DRAM_BASE, TARGET_IDENTITY, TILE_BYTES, RTL_REVISION, NATIVE_CHECKS, _native_pipeline, _scheduled_virtual_pipeline, _run, dram_slots


def _aligned(n):
    return (n + 31) // 32 * 32


def _flatten(mapping, shape, width):
    strides = _strides(shape, width)
    return (sum(a * b for a, b in zip(mapping.offsets, strides, strict=True)),
            tuple(sum(row[j] * stride for row, stride in zip(mapping.coefficients, strides, strict=True))
                  for j in range(mapping.loop_rank)))


@dataclass(frozen=True)
class LayoutPlan:
    source: object
    operands: tuple
    output: object
    width: int
    segments: tuple
    io_memory_base: int = DRAM_BASE
    resident_bindings: tuple = ()

    @property
    def input_bytes(self):
        return tuple(prod(node.type.shape) * self.width for node in self.operands)

    @property
    def input_addresses(self):
        sizes = self.input_bytes
        resident = {entry['node_id']: entry['address'] for entry in self.resident_bindings}
        return tuple(resident.get(node.id, self.io_memory_base + sum(_aligned(n) for n in sizes[:i]))
                     for i, node in enumerate(self.operands))

    @property
    def output_bytes(self):
        return prod(self.output.type.shape) * self.width

    @property
    def output_address(self):
        return self.io_memory_base + sum(_aligned(n) for n in self.input_bytes)

    @property
    def physical_bytes(self):
        return _aligned(self.output_bytes)

    @property
    def workspace_bytes(self):
        return self.output_address - self.io_memory_base + self.physical_bytes

    def record(self):
        return dict(schema="atlas.layout_device.v1", source_request_digest=self.source.digest(),
                    **(dict(resident_bindings=list(self.resident_bindings)) if self.resident_bindings else {}),
                    input_addresses=list(self.input_addresses), input_payload_bytes=[_aligned(n) for n in self.input_bytes],
                    input_logical_bytes=list(self.input_bytes), output_addresses=[self.output_address],
                    output_bytes=self.physical_bytes, logical_output_bytes=self.output_bytes,
                    workspace_bytes=self.workspace_bytes, segments=list(self.segments),
                    launches_per_invocation=1, runtime_arithmetic="none; raw-byte transport only",
                    weight_conversion="none", padding="private input tail zero-filled; output tail private")


def aligned_gather_segment(input_shape, output_shape, mapping, width):
    """Prove a raw-byte affine gather before constructing counted transfers."""
    if (mapping.loop_rank != len(output_shape) or len(mapping.coefficients) != len(input_shape)
            or any(n <= 0 for n in (*input_shape, *output_shape)) or width not in (1, 4, 8)):
        raise ValueError("invalid dense gather map or element width")
    for size, origin, row in zip(input_shape, mapping.offsets, mapping.coefficients, strict=True):
        deltas = [step * (extent - 1) for step, extent in zip(row, output_shape, strict=True)]
        if (origin + sum(min(0, d) for d in deltas) < 0
                or origin + sum(max(0, d) for d in deltas) >= size):
            raise ValueError("gather source map leaves its tensor")
    offset, strides = _flatten(mapping, input_shape, width)
    segment = _segment(0, output_shape, strides, _strides(output_shape, width), offset, 0, width)
    if segment["mode"] != "dma" or any(step < 0 for step in segment["source_strides"]):
        raise ValueError("gather needs aligned, forward counted DMA runs")
    return segment


def prepare_source(source, *, io_memory_base=None):
    """Plan byte transport in an explicitly selected device I/O window."""
    from merlin.compiler.lower.c.layout import _element_bytes, _flat_map
    from .options import current_codegen_options
    io_memory_base = selected_io_base() if io_memory_base is None else io_memory_base
    if (type(io_memory_base) is not int or io_memory_base < 0 or io_memory_base % 32
            or io_memory_base + dram_slots() * TILE_BYTES > 1 << 32):
        raise ValueError("device I/O window must be 32-byte aligned within the 32-bit buffer ABI")
    from .native_support import validate_explicit_io_base
    validate_explicit_io_base(io_memory_base)
    if (source.target_identity != TARGET_IDENTITY or source.lowering_policy != "diagnostic"
            or source.physical_extents or source.boundary_layouts or source.output_layouts
            or source.output_storages != ("external",)):
        raise ValueError("device layout needs selected target and dense external output")
    computations = [node for node in source.nodes if node.effect == "pure"]
    if len(computations) != 1:
        raise ValueError("device layout needs one pure source operation")
    output = computations[0]
    if source.outputs != (output.id,) or output.op not in {"reshape", "copy", "gather", "transpose", "concat"}:
        raise ValueError("unsupported device layout operation")
    operands = tuple(source.node(key) for key in output.inputs)
    if (not operands or len({node.id for node in operands}) != len(operands)
            or {node.id for node in source.nodes} != {output.id, *(node.id for node in operands)}
            or any(node.effect not in {"input", "constant"} or node.inputs or node.index_maps or node.attrs
                   or node.op != node.effect
                   or (node.type.dtype, node.type.numerical_policy) != (output.type.dtype, output.type.numerical_policy)
                   for node in operands)):
        raise ValueError("device layout needs complete dense operands with unchanged element types")
    if dict(source.input_storages) != {node.id: "external" for node in operands if node.effect == "input"}:
        raise ValueError("device layout input storage differs")
    width = _element_bytes(output.type.dtype)
    if width not in (1, 2, 4, 8) or any(not 0 < prod(n.type.shape) * width < 1 << 28 for n in (*operands, output)):
        raise ValueError("device layout extent or element width exceeds selected address domain")
    constants = {b.node_id: b for b in source.constants}
    if set(constants) != {node.id for node in operands if node.effect == "constant"}:
        raise ValueError("device layout constant bindings differ")
    for node in operands:
        if node.effect == "constant":
            constants[node.id].validate_type(node.type)
    shape = output.type.shape
    identity = pointwise_identity_maps(len(shape), 1)[0]
    segments = []
    if output.op in {"reshape", "copy"}:
        if (len(operands) != 1 or output.attrs or output.index_maps
                or prod(operands[0].type.shape) != prod(shape)):
            raise ValueError("device reshape/copy must preserve dense element order and count")
        # Both operands own private beat-rounded transport padding. Copy it with
        # the dense payload; only logical output bytes cross the public ABI.
        segments.append(_segment(0, (_aligned(prod(shape)*width),), (1,), (1,), 0, 0, 1))
    elif output.op in {"gather", "transpose"}:
        if len(operands) != 1 or output.attrs or len(output.index_maps) != 2 or output.index_maps[-1] != identity:
            raise ValueError("device gather needs one affine source map and identity output")
        mapping = output.index_maps[0]
        _flat_map(mapping, shape, operands[0].type.shape)
        if output.op == "transpose" and (len(mapping.coefficients) != len(shape)
                or mapping.offsets != (0,) * len(shape)
                or any(set(row) - {0, 1} or sum(row) != 1 for row in mapping.coefficients)
                or len({row.index(1) for row in mapping.coefficients}) != len(shape)
                or tuple(shape[row.index(1)] for row in mapping.coefficients) != operands[0].type.shape):
            raise ValueError("device transpose needs a complete dimension permutation")
        offset, strides = _flatten(mapping, operands[0].type.shape, width)
        # Ignore axes with one coordinate when recognizing the physical byte
        # transpose. A singleton between the matrix axes does not require a
        # scalar gather; the checked source permutation still binds the layout.
        strides = tuple(stride for count, stride in zip(shape, strides, strict=True) if count != 1)
        shape = tuple(count for count in shape if count != 1)
        rank = len(shape)
        swapped_shape = (*shape[:-2], shape[-1], shape[-2]) if rank >= 2 else ()
        swapped_strides = _strides(swapped_shape)
        swaps_last = (output.op == "transpose" and width == 1 and rank >= 2
                      and strides == (*swapped_strides[:-2], swapped_strides[-1], swapped_strides[-2]))
        if (offset == 0 and strides == _strides(shape, width)
                and prod(shape) == prod(operands[0].type.shape)):
            segments.append(_segment(0, (_aligned(prod(shape)*width),), (1,), (1,), 0, 0, 1))
        elif swaps_last and shape[-1] % 32 == shape[-2] % 32 == 0:
            segments.append(xlu_segment(shape, strides))
        elif current_codegen_options().device_kv_quantizer and swaps_last and shape[-2] % 32 == 0:
            # Reject impossible images before constructing their source. Every
            # assembled row needs eight word loads and stores; the retained
            # four-column pack needs at least one load and store per word.
            # A dense 32-byte source row bypasses assembly for complete tiles.
            # These are necessary bounds only: admission still requires the
            # completed image and dynamic instruction proofs below.
            from .options import current_codegen_options
            from .limits import functional_instruction_limit
            rows, columns = shape[-1], shape[-2]
            assembled_rows = rows % 32 if columns == 32 else rows
            assembly_words = 16 * assembled_rows
            retained_rows = min(rows, 32) + (rows % 32 if rows > 32 else 0)
            retained_assembly = (rows % 32) if columns == 32 else retained_rows
            image_words = 16 * retained_assembly + 2 * retained_rows + 8 + 16
            image_bytes = current_codegen_options().program_size_limit_bytes
            word_limit = 32768 if image_bytes is None else image_bytes // 4
            slabs = prod(shape[:-2]) * (columns // 32)
            work = 8 * rows + slabs * (assembly_words + 32 * rows)
            if image_words > word_limit or work > functional_instruction_limit():
                raise ValueError("ragged XLU layout exceeds selected image or instruction budget")
            # Indexed scalar accesses retain their constant byte offset in a
            # signed 12-bit immediate. The four-column template reaches the
            # last word of column three in its complete or partial tile.
            max_offset = (3 * rows + min(rows, 32) - 1) // 4 * 4
            # The native spill bank has 2^16 words, after eight BF16 DMA
            # staging tiles. Reserve the three FP8 transport slots as well.
            slab_words = (8 * rows + 255) // 256 * 256
            spill_words = (1 << 16) - 8 * (TILE_BYTES // 4)
            if max_offset > (1 << (12 - 1)) - 1 or slab_words + 3 * 256 > spill_words:
                raise ValueError("ragged XLU layout exceeds indexed slot encoding or scratch extent")
            # Whole prefixes remain inside this device image. Each iteration
            # owns 32 dense output rows, hence both DMA pointer strides align.
            segments.append(dict(input=0, mode="ragged_xlu", counts=[*shape[:-2], shape[-2] // 32],
                source_strides=[*strides[:-2], 32],
                output_strides=[*_strides(shape)[:-2], shape[-1] * 32],
                source_offset=0, output_offset=0, block_bytes=shape[-1] * 32,
                source_row_bytes=shape[-2], output_row_bytes=shape[-1]))
        else:
            segments.append(_segment(0, shape, strides, _strides(shape, width), offset, 0, width))
    else:
        axis = dict(output.attrs).get("axis")
        if output.attrs != (("axis", axis),) or output.index_maps:
            raise ValueError("device concat needs only a static axis")
        segments.extend(concat_segments(tuple(node.type.shape for node in operands), shape, axis, width))
    if any(s["mode"] == "scalar" for s in segments):
        if len(segments) != 1 or segments[0]["output_offset"] or tuple(segments[0]["output_strides"]) != _strides(tuple(segments[0]["counts"])):
            raise ValueError("ragged segmented scalar scatter is outside selected layout contract")
        if prod(segments[0]["counts"]) > 16384:
            raise ValueError("ragged scalar layout exceeds default proof work budget; aligned DMA/XLU needed")
    plan = LayoutPlan(source, operands, output, width, tuple(segments), io_memory_base)
    if plan.workspace_bytes > dram_slots() * TILE_BYTES or plan.io_memory_base + plan.workspace_bytes > 1 << 32:
        raise ValueError("device layout buffers exceed selected I/O window")
    if not dma_span_in_window(plan.io_memory_base, plan.workspace_bytes):
        raise ValueError("device layout buffers leave selected DMA memory windows")
    from .quantized_resident import validated_bindings
    bindings = validated_bindings(source, _resident_inventory(plan), staging_base=io_memory_base)
    return replace(plan, resident_bindings=tuple(bindings)) if bindings else plan


def _resident_inventory(plan):
    return [dict(node_id=node.id, bytes=_aligned(size), alignment=32, kind="dense",
                 layout=dict(schema="atlas.resident_dense_bytes.v1", source_shape=list(node.type.shape),
                             source_dtype=node.type.dtype, element_bytes=plan.width,
                             logical_bytes=size, padding="zero_to_dma_beat"))
            for node, size in zip(plan.operands, plan.input_bytes, strict=True)]


def inventory_resident_inputs(source):
    """Inventory unchanged dense operands for exact affine device layouts."""
    plan = prepare_source(source)
    return _resident_inventory(plan)


def pack_resident_input(source, node_id, dense_bytes):
    """Copy exact source bits and initialize private DMA tail bytes once."""
    entry = next((entry for entry in inventory_resident_inputs(source) if entry["node_id"] == node_id), None)
    if entry is None:
        raise ValueError("input has no resident dense layout: " + str(node_id))
    raw = bytes(dense_bytes)
    if len(raw) != entry["layout"]["logical_bytes"]:
        raise ValueError("resident input byte length differs from its source tensor")
    return raw + bytes(entry["bytes"] - len(raw))


def virtual_program(plan, *, size_limit=None):
    """Lower the byte transfers of a checked source layout plan."""
    return virtual_transfers(plan.segments, input_addresses=plan.input_addresses,
        output_address=plan.output_address, output_bytes=plan.physical_bytes,
        io_memory_base=plan.io_memory_base, size_limit=size_limit)


def prove_plan(plan, *, target_source=None, limits=None):
    """Lower and prove one complete image without publishing any artifacts."""
    if target_source is None:
        from atlas_mlir.toolchain import data_root
        target_source = data_root()
    from .options import current_codegen_options
    virtual = virtual_program(plan, size_limit=current_codegen_options().program_size_limit_bytes)
    pipeline = _native_pipeline()
    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", Path(target_source) / "build/bin"))
    try:
        machine = _run([str(tools / "atlas-opt"), *_scheduled_virtual_pipeline(pipeline), "-"], input_text=virtual)
    except NativeCompilationError as error:
        import re
        if error.status == "compile_error" and re.search(
                r"\blowered program exceeds the [1-9][0-9]*-word policy limit\b", error.reason):
            raise NativeCompilationError("resource_limit", error.reason) from error
        raise
    # The mandatory pipeline ends in the private finalizer's full
    # verifyAtlasArtifact(llvmBlock=true), including all six contracts, strict
    # timing/CFG DMA, machine/LLVM checks, and the original timing metadata.
    # Its immutable result needs no duplicate postcheck. Optimized retains it.
    if pipeline != "mandatory":
        _run([str(tools / "atlas-opt"), *NATIVE_CHECKS, "--verify-atlas-timing", "-"], input_text=machine)
    emitted = _run([str(tools / "atlas-emit"), "--program-json", "-"], input_text=machine)
    try:
        program = json.loads(emitted)
    except json.JSONDecodeError as error:
        raise NativeCompilationError("compile_error", "layout emitter returned invalid program JSON: " + str(error)) from error
    if not isinstance(program, dict):
        raise NativeCompilationError("compile_error", "layout emitter returned a non-object program")
    if program.get("selected_rtl_revision") != RTL_REVISION:
        raise NativeCompilationError("unqualified_target", "layout emitter RTL differs")
    from .restoration_budget import instruction_bound
    # A failed analyzer is a compiler error, not evidence of a resource refusal.
    # Only a completed bound that exceeds the policy is host eligible.
    try:
        bound = instruction_bound(virtual, machine, program)
    except (ValueError, KeyError, IndexError) as error:
        raise NativeCompilationError("compile_error", "layout instruction bound is unproved: " + str(error)) from error
    if not bound["admitted"]:
        raise NativeCompilationError("resource_limit", "layout worst-case instruction bound exceeds 1000000: " + str(bound["instruction_bound"]))
    budget = current_codegen_options().program_size_limit_bytes
    if budget is not None and len(program["instructions"]) * 4 > budget:
        raise NativeCompilationError("resource_limit", "device layout exceeds selected program budget")
    return virtual, machine, program, bound, pipeline


def compile_source(snapshot, source, *, target_source, destination, limits, io_memory_base=None):
    io_memory_base = selected_io_base() if io_memory_base is None else io_memory_base
    plan = prepare_source(source, io_memory_base=io_memory_base)
    from . import layout_prefix_application
    schedule = layout_prefix_application.prepare_plan(plan)
    if schedule is not None:
        if plan.resident_bindings:
            raise NativeCompilationError("unsupported_semantics", "resident layouts require an admitted single device program")
        return layout_prefix_application.compile_source(snapshot, source, schedule,
            target_source=target_source, destination=destination, limits=limits)
    virtual, machine, program, bound, pipeline = prove_plan(plan, target_source=target_source, limits=limits)
    binary = b"".join(row["word_u32"].to_bytes(4, "little") for row in program["instructions"])
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for member, record in {"source-request.json": source.record(), "execution_plan.json": plan.record(), "physical-program.json": program,
                           "layout-instruction-bound.json": bound}.items():
        (destination / member).write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    for member, payload in {"program.bin": binary, "atlas-virtual.mlir": virtual.encode(), "atlas-machine.mlir": machine.encode()}.items():
        (destination / member).write_bytes(payload)
    manifest = dict(schema="atlas.native_layout_device.v1", artifact_kind="program", engine="merlin_native",
                    request_digest=source.digest(), target_identity=source.target_identity,
                    binary_sha256=sha256(binary).hexdigest(), selected_rtl_revision=RTL_REVISION, lowering_pipeline=pipeline,
                    execution_plan_sha256=sha256((destination / "execution_plan.json").read_bytes()).hexdigest(),
                    stage_artifacts={p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(destination.iterdir())})
    (destination / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def prepare_c_package(source, compiled, name, *, target_source, runtime_linkage="separate", io_memory_base=None):
    io_memory_base = selected_io_base() if io_memory_base is None else io_memory_base
    from merlin.compiler.lower.c.dispatch import c_source_pair
    from .c_runtime import program_array, runtime_headers, runtime_members
    plan = prepare_source(source, io_memory_base=io_memory_base)
    compiled, target_source = Path(compiled), Path(target_source)
    if (compiled / "layout-prefix-manifest.json").exists():
        if plan.resident_bindings:
            raise NativeCompilationError("unsupported_semantics", "resident layouts require an admitted single device program")
        from .layout_prefix_application import prepare_c_package as prepare_prefix
        return prepare_prefix(source, compiled, name, target_source=target_source, runtime_linkage=runtime_linkage,
                              io_memory_base=io_memory_base)
    manifest = json.loads((compiled / "manifest.json").read_text())
    verify_native_publication(compiled, manifest, engine="merlin_native", request_digest=source.digest(), target_identity=source.target_identity)
    from .options import current_codegen_options
    virtual = virtual_program(plan, size_limit=current_codegen_options().program_size_limit_bytes)
    if (json.loads((compiled / "source-request.json").read_text()) != source.record()
            or json.loads((compiled / "execution_plan.json").read_text()) != plan.record()
            or (compiled / "atlas-virtual.mlir").read_text() != virtual):
        raise ValueError("device layout source or execution plan differs from publication")
    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", target_source / "build/bin"))
    machine = _run([str(tools / "atlas-opt"), *_scheduled_virtual_pipeline(manifest["lowering_pipeline"]), "-"], input_text=virtual)
    if machine != (compiled / "atlas-machine.mlir").read_text():
        raise ValueError("device layout machine source differs")
    emitted = _run([str(tools / "atlas-emit"), "--program-json", "-"], input_text=machine)
    try:
        program = json.loads(emitted)
    except json.JSONDecodeError as error:
        raise NativeCompilationError("compile_error", "layout emitter returned invalid program JSON: " + str(error)) from error
    if not isinstance(program, dict):
        raise NativeCompilationError("compile_error", "layout emitter returned a non-object program")
    binary = b"".join(row["word_u32"].to_bytes(4, "little") for row in program["instructions"])
    if binary != (compiled / "program.bin").read_bytes():
        raise ValueError("device layout binary differs")
    from .restoration_budget import instruction_bound
    saved_bound = json.loads((compiled / "layout-instruction-bound.json").read_text())
    bound = instruction_bound(virtual, machine, program, schema=saved_bound["schema"])
    if not bound["admitted"] or json.loads((compiled / "layout-instruction-bound.json").read_text()) != bound:
        raise ValueError("device layout instruction bound differs or exceeds default")
    inputs = [key for key, _ in source.input_storages]
    bindings = {b.node_id: b for b in source.constants}
    buffers = [(address, _aligned(size), "ATLAS_HOST_DEVICE_READ") for address, size in zip(plan.input_addresses, plan.input_bytes)]
    buffers.append((plan.output_address, plan.physical_bytes, "ATLAS_HOST_DEVICE_WRITE"))
    constants, writes = [], []
    resident_ids = {entry["node_id"] for entry in plan.resident_bindings}
    for index, node in enumerate(plan.operands):
        if node.id in resident_ids:
            continue
        size, address = plan.input_bytes[index], plan.input_addresses[index]
        if node.effect == "constant":
            raw = bytes.fromhex(bindings[node.id].data_hex)
            constants.append(f"static const uint8_t {name}_constant_{index}[{len(raw)}]={{{','.join(map(str, raw))}}};")
            writes.append((f"{name}_constant_{index}", address, 0, size))
        else:
            writes.append((None, address, inputs.index(node.id), size))
    from .shared_dispatch_c import copy_region
    declarations, dispatch = copy_region(name, words=name + "_words", word_count=len(binary) // 4, writes=writes,
                                         buffers=buffers, output_address=plan.output_address,
                                         output_bytes=plan.output_bytes, inputs=len(inputs))
    implementation = program_array(name + "_words", binary) + "".join(row + "\n" for row in constants) + dispatch
    public = runtime_headers(target_source / "runtime")
    members, files, runtime = runtime_members(public, (target_source / "runtime/atlas_host.c").read_text(), runtime_linkage)
    rendered = c_source_pair(name, public_headers=public, private_headers={}, sources={**members, "layout.c": implementation}, declarations=declarations)
    files.update({key: value.encode() for key, value in rendered.items()})
    files["program.bin"] = binary
    record = dict(kind="layout_device", workspace_bytes=1, source_workspace_bytes=1,
                  context_type=name + "_context", source_context_type=name + "_source_context",
                  binding_function=name + "_bind", source_binding_function=name + "_source_bind",
                  source_dispatch_function=name + "_source_dispatch", dispatch_function=name + "_source_dispatch",
                  input_node_ids=inputs, output_node_ids=list(source.outputs), launches_per_invocation=1,
                  **(dict(resident_bindings=list(plan.resident_bindings)) if plan.resident_bindings else {}),
                  layout_device_plan=plan.record(), native_manifest_sha256=sha256((compiled / "manifest.json").read_bytes()).hexdigest(), **runtime)
    return record, files
