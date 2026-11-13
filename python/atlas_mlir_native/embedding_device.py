"""Runtime-index embedding row gather on Atlas: raw-byte DMA addressed by token id.

``embedding_lookup(indices: i64[N...], table: T[R, C])`` copies table row
``indices[n]`` to output row ``n``. The device program

* DMAs the index words through the region I/O window into a VMEM slot,
* reads each low word with a scalar slot load,
* forms ``table_base + id * row_bytes`` by shifts and adds. ``id`` passes through
  an exact masked select on ``id < R``, which is only the memory-safety proof of
  the DMA address. Admission has already refused every index outside
  ``[0, R)``, so the select never changes an admitted id.
* moves each row with bounded register-addressed BF16-tile DMA (byte transport,
  no interpretation of stored bits) into the dense output buffer.

The table is not in the per-launch I/O window. It lives at a fixed read-only
device address (``RESIDENT_PARAMETER_BASE``, reserved above the residency
arena) and is declared as a ``bind_resident_inputs`` entry. Until the
application binds resident parameters once at ``bind_parameters``, the region C
dispatch writes the table bytes there before every launch. Index admission
(``0 <= id < R`` for every signed i64) happens in C before any device write, so
an out-of-range id refuses the invocation without writing the output. That
matches the host contract (``failure_writes_output: false``).
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path

from merlin.semantic_compiler.target_binding import NativeCompilationError, verify_native_publication

from .binding import (DRAM_BASE, NATIVE_CHECKS, RTL_REVISION, TARGET_IDENTITY, TILE_BYTES, _native_pipeline,
                      _run, _scheduled_virtual_pipeline, dram_slots)

# Fixed read-only resident parameter range (contract with the device residency
# track): [0xF4B00000, 2**32). It is never allocated by arena liveness reuse.
RESIDENT_PARAMETER_BASE = 0xF4B00000
RESIDENT_PARAMETER_LIMIT = 1 << 32
DMA_BYTES = 2048          # one BF16 tile of raw bytes per transfer
IDS_PER_SLOT = DMA_BYTES // 8
_WIDTHS = {"f32": 4, "f64": 8, "bf16": 2, "fp8_e4m3": 1}


def _aligned(n, unit=32):
    return (n + unit - 1) // unit * unit


@dataclass(frozen=True)
class EmbeddingPlan:
    source: object
    indices: object
    table: object
    output: object
    rows: int
    row_bytes: int
    count: int

    @property
    def index_bytes(self):
        return self.count * 8

    @property
    def table_bytes(self):
        return self.rows * self.row_bytes

    @property
    def table_address(self):
        return RESIDENT_PARAMETER_BASE

    @property
    def output_bytes(self):
        return self.count * self.row_bytes

    @property
    def output_address(self):
        return DRAM_BASE + _aligned(self.index_bytes, TILE_BYTES)

    @property
    def row_chunks(self):
        return tuple((offset, min(DMA_BYTES, self.row_bytes - offset))
                     for offset in range(0, self.row_bytes, DMA_BYTES))

    def bind_resident_inputs(self):
        return [dict(node=self.table.id, address=self.table_address, bytes=self.table_bytes, encoding="dense",
                     upload="per-invocation-until-bind-hook")]

    def record(self):
        return dict(schema="atlas.embedding_device.v1", source_request_digest=self.source.digest(),
                    index_node=self.indices.id, table_node=self.table.id, rows=self.rows, row_bytes=self.row_bytes,
                    count=self.count, index_address=DRAM_BASE, index_payload_bytes=_aligned(self.index_bytes),
                    # Complete device footprint in the common plan vocabulary: ids, resident table, output.
                    input_addresses=[DRAM_BASE, self.table_address],
                    input_payload_bytes=[_aligned(self.index_bytes), self.table_bytes],
                    output_addresses=[self.output_address], output_bytes=self.output_bytes,
                    table_address=self.table_address, table_bytes=self.table_bytes,
                    bind_resident_inputs=self.bind_resident_inputs(), row_chunks=[list(c) for c in self.row_chunks],
                    index_admission="host C: every signed i64 index in [0, rows) before any device write",
                    address_proof="masked select id<rows, shift-add row offset, bounded register DMA",
                    launches_per_invocation=1, runtime_arithmetic="none; raw-byte transport only")


def prepare_source(source):
    if (source.target_identity != TARGET_IDENTITY or source.lowering_policy != "diagnostic"
            or source.physical_extents or source.boundary_layouts or source.output_layouts
            or source.output_storages != ("external",) or source.constants):
        raise ValueError("device embedding needs the selected target, dense external buffers and no constants")
    pure = [node for node in source.nodes if node.effect == "pure"]
    if len(pure) != 1 or pure[0].op != "embedding_lookup" or source.outputs != (pure[0].id,):
        raise ValueError("device embedding needs one embedding_lookup")
    output = pure[0]
    if len(output.inputs) != 2 or output.index_maps:
        raise ValueError("device embedding needs indices and a table without affine maps")
    indices, table = (source.node(key) for key in output.inputs)
    if ({node.id for node in source.nodes} != {output.id, indices.id, table.id} or indices.id == table.id
            or any(node.effect != "input" or node.op != "input" or node.inputs or node.attrs or node.index_maps
                   for node in (indices, table))
            or dict(source.input_storages) != {indices.id: "external", table.id: "external"}):
        raise ValueError("device embedding needs two complete external inputs")
    if (indices.type.dtype, indices.type.numerical_policy) != ("i64", "signed-i64") or len(table.type.shape) != 2:
        raise ValueError("device embedding needs signed i64 indices and a rank-2 table")
    rows, columns = table.type.shape
    width = _WIDTHS.get(table.type.dtype)
    if (width is None or table.type.numerical_policy != "raw-bit-pattern"
            or output.type.shape != (*indices.type.shape, columns)
            or (output.type.dtype, output.type.numerical_policy) != (table.type.dtype, "raw-bit-pattern")
            or dict(output.attrs) != {"index_domain": "nonnegative-below-table-rows",
                                      "minimum_index_bits": max(2, (rows - 1).bit_length() + 1)}):
        raise ValueError("device embedding type or index contract differs")
    row_bytes, count = columns * width, prod(indices.type.shape)
    if not rows or not count or row_bytes % 32:
        raise ValueError("device embedding rows must be whole 32-byte DMA beats")
    plan = EmbeddingPlan(source, indices, table, output, rows, row_bytes, count)
    if plan.table_address + plan.table_bytes > RESIDENT_PARAMETER_LIMIT:
        raise ValueError("device embedding table exceeds the reserved resident parameter range")
    if plan.output_address + _aligned(plan.output_bytes) > DRAM_BASE + dram_slots() * TILE_BYTES:
        raise ValueError("device embedding indices and output exceed the selected I/O window")
    return plan


def virtual_program(plan, *, size_limit=None):
    from .float_virtual import Builder, P, S, T

    budget = f"atlas.program_size_limit_bytes = {size_limit} : i64, " if size_limit is not None else ""
    lines = ["module {",
             f"  func.func @embedding() -> {S} attributes {{{budget}atlas.input_dram_base = {DRAM_BASE} : i64, "
             f"atlas.output_dram_base = {plan.output_address} : i64, atlas.output_dram_bytes = {_aligned(plan.output_bytes)} : i64}} {{",
             f'    %start = "atlas.virtual_start"() : () -> {S}']
    b = Builder(lines)
    c, op, cmp = b.constant, b.binary, b.compare
    b.slot("ids")
    shifts = [k for k in range(32) if plan.row_bytes >> k & 1]
    for group, first in enumerate(range(0, plan.count, IDS_PER_SLOT)):
        count = min(IDS_PER_SLOT, plan.count - first)
        b.save("ids", b.dma_load(c(DRAM_BASE + first * 8), _aligned(count * 8)))

        def row(index, carried):
            pointer, = carried
            identifier = b.load("ids", op("shl", index, c(1)), 4)
            safe = b.select(identifier, c(0), cmp("ult", identifier, c(plan.rows)))
            offset = None
            for shift in shifts:
                term = op("shl", safe, c(shift))
                offset = term if offset is None else op("add", offset, term)
            address = op("add", c(plan.table_address), offset)
            for chunk, size in plan.row_chunks:
                tile = b.dma_load(op("add", address, c(chunk)) if chunk else address, size)
                b.dma_store(op("add", pointer, c(chunk)) if chunk else pointer, tile, size)
            return [op("add", pointer, c(plan.row_bytes))]

        # Each group restarts from a literal pointer so its induction stays provable.
        b.loop(f"row{group}", count, [c(plan.output_address + first * plan.row_bytes)], row)
    lines.append(f"    return {b.state} : {S}")
    lines.extend(["  }", "}", ""])
    return "\n".join(lines)


def _lower(plan, tools, pipeline, size_limit):
    virtual = virtual_program(plan, size_limit=size_limit)
    machine = _run([str(tools / "atlas-opt"), *_scheduled_virtual_pipeline(pipeline), "-"], input_text=virtual)
    program = json.loads(_run([str(tools / "atlas-emit"), "--program-json", "-"], input_text=machine))
    binary = b"".join(row["word_u32"].to_bytes(4, "little") for row in program["instructions"])
    return virtual, machine, program, binary


def compile_source(snapshot, source, *, target_source, destination, limits):
    from merlin.semantic_compiler.codegen import current_codegen_options

    plan = prepare_source(source)
    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", Path(target_source) / "build/bin"))
    pipeline = _native_pipeline()
    size_limit = current_codegen_options().program_size_limit_bytes
    virtual, machine, program, binary = _lower(plan, tools, pipeline, size_limit)
    if pipeline != "mandatory":
        _run([str(tools / "atlas-opt"), *NATIVE_CHECKS, "--verify-atlas-timing", "-"], input_text=machine)
    if program.get("selected_rtl_revision") != RTL_REVISION:
        raise NativeCompilationError("unqualified_target", "embedding emitter RTL differs")
    from .restoration_budget import instruction_bound
    try:
        bound = instruction_bound(virtual, machine, program)
    except (ValueError, KeyError, IndexError) as error:
        raise NativeCompilationError("resource_limit", "embedding instruction bound is unproved: " + str(error)) from error
    if not bound["admitted"]:
        raise NativeCompilationError("resource_limit", "embedding worst-case instruction bound exceeds the default")
    if size_limit is not None and len(binary) > size_limit:
        raise NativeCompilationError("resource_limit", "embedding program exceeds the selected program budget")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for member, record in {"source-request.json": source.record(), "execution_plan.json": plan.record(),
                           "physical-program.json": program, "embedding-instruction-bound.json": bound}.items():
        (destination / member).write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    for member, payload in {"program.bin": binary, "atlas-virtual.mlir": virtual.encode(),
                            "atlas-machine.mlir": machine.encode()}.items():
        (destination / member).write_bytes(payload)
    manifest = dict(schema="atlas.native_embedding_device.v1", artifact_kind="program", engine="merlin_native",
                    request_digest=source.digest(), target_identity=source.target_identity,
                    binary_sha256=sha256(binary).hexdigest(), selected_rtl_revision=RTL_REVISION,
                    lowering_pipeline=pipeline,
                    execution_plan_sha256=sha256((destination / "execution_plan.json").read_bytes()).hexdigest(),
                    stage_artifacts={p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(destination.iterdir())})
    (destination / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def prepare_c_package(source, compiled, name, *, target_source, runtime_linkage="separate"):
    from merlin.compile.c_sources import c_source_pair
    from merlin.semantic_compiler.codegen import current_codegen_options
    from .c_runtime import program_array, runtime_headers, runtime_members

    plan = prepare_source(source)
    compiled, target_source = Path(compiled), Path(target_source)
    manifest = json.loads((compiled / "manifest.json").read_text())
    verify_native_publication(compiled, manifest, engine="merlin_native", request_digest=source.digest(),
                              target_identity=source.target_identity)
    if (json.loads((compiled / "source-request.json").read_text()) != source.record()
            or json.loads((compiled / "execution_plan.json").read_text()) != plan.record()):
        raise ValueError("device embedding source or execution plan differs from publication")
    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", target_source / "build/bin"))
    virtual, machine, _, binary = _lower(plan, tools, manifest["lowering_pipeline"],
                                         current_codegen_options().program_size_limit_bytes)
    if (virtual != (compiled / "atlas-virtual.mlir").read_text()
            or machine != (compiled / "atlas-machine.mlir").read_text()
            or binary != (compiled / "program.bin").read_bytes()):
        raise ValueError("device embedding virtual, machine or binary replay differs")
    inputs = [key for key, _ in source.input_storages]
    ids, table = inputs.index(plan.indices.id), inputs.index(plan.table.id)
    upper = name.upper()
    padded = _aligned(plan.index_bytes)
    buffers = [f"{{{DRAM_BASE}ULL,{padded}u,ATLAS_HOST_DEVICE_READ}}",
               f"{{{plan.table_address}ULL,{plan.table_bytes}u,ATLAS_HOST_DEVICE_READ}}",
               f"{{{plan.output_address}ULL,{_aligned(plan.output_bytes)}u,ATLAS_HOST_DEVICE_WRITE}}"]
    pad = padded - plan.index_bytes
    declarations = f'''
#define {upper}_WORKSPACE_BYTES 1u
#define {upper}_SOURCE_WORKSPACE_BYTES 1u
typedef enum {{ {upper}_OK=0,{upper}_INVALID,{upper}_MEMORY_ERROR,{upper}_DEVICE_ERROR }} {name}_status;
typedef struct {{ atlas_host *host; atlas_tile_memory_io io; size_t max_polls; atlas_host_buffer buffers[3]; }} {name}_context;
typedef struct {{ {name}_context *region; }} {name}_source_context;
{name}_status {name}_bind({name}_context *,atlas_host *,atlas_tile_memory_io,void *,size_t,size_t);
{name}_status {name}_source_bind({name}_source_context *,{name}_context *,void *,size_t);
int {name}_source_dispatch(void *,const void *const *,void *const *);
'''
    implementation = f'''
#include <string.h>
{program_array(name + '_words', binary)}
''' + (f"static const uint8_t {name}_zero[{pad}]={{0}};\n" if pad else "") + f'''
static int {name}_valid(const void *p,size_t n) {{ return p && (uintptr_t)p<=UINTPTR_MAX-n; }}
static int {name}_overlap(const void *a,size_t an,const void *b,size_t bn) {{
  return (uintptr_t)a<(uintptr_t)b+bn && (uintptr_t)b<(uintptr_t)a+an;
}}
{name}_status {name}_bind({name}_context *ctx,atlas_host *host,atlas_tile_memory_io io,void *scratch,size_t bytes,size_t polls) {{
  (void)scratch;(void)bytes;
  if (!ctx || !host || !host->mmio.read32 || !host->mmio.write32 || host->active || !io.write || !io.read || !polls ||
      {name}_overlap(ctx,sizeof(*ctx),host,sizeof(*host))) return {upper}_INVALID;
  *ctx=({name}_context){{host,io,polls,{{{','.join(buffers)}}}}};return {upper}_OK;
}}
{name}_status {name}_source_bind({name}_source_context *ctx,{name}_context *region,void *scratch,size_t bytes) {{
  (void)scratch;(void)bytes;
  if (!ctx || !region || !region->host || region->host->active ||
      {name}_overlap(ctx,sizeof(*ctx),region,sizeof(*region)) ||
      {name}_overlap(ctx,sizeof(*ctx),region->host,sizeof(*region->host))) return {upper}_INVALID;
  ctx->region=region;return {upper}_OK;
}}
int {name}_source_dispatch(void *opaque,const void *const *inputs,void *const *outputs) {{
  {name}_source_context *ctx=opaque;
  if (!ctx || !ctx->region || !inputs || !outputs || !{name}_valid(inputs[{ids}],{plan.index_bytes}u) ||
      !{name}_valid(inputs[{table}],{plan.table_bytes}u) || !{name}_valid(outputs[0],{plan.output_bytes}u)) return {upper}_INVALID;
  {name}_context *region=ctx->region;
  if (!region->host || region->host->active || !region->io.write || !region->io.read || !region->max_polls ||
      {name}_overlap(outputs[0],{plan.output_bytes}u,inputs[{ids}],{plan.index_bytes}u) ||
      {name}_overlap(outputs[0],{plan.output_bytes}u,inputs[{table}],{plan.table_bytes}u) ||
      {name}_overlap(outputs[0],{plan.output_bytes}u,ctx,sizeof(*ctx)) ||
      {name}_overlap(outputs[0],{plan.output_bytes}u,region,sizeof(*region)) ||
      {name}_overlap(outputs[0],{plan.output_bytes}u,region->host,sizeof(*region->host))) return {upper}_INVALID;
  /* Admission: the source contract is a signed i64 index in [0, rows). */
  for (size_t i=0;i<{plan.count}u;++i) {{
    int64_t index; memcpy(&index,(const uint8_t *)inputs[{ids}]+8u*i,8u);
    if (index<0 || (uint64_t)index>={plan.rows}ULL) return {upper}_INVALID;
  }}
  /* Resident read-only table: uploaded per invocation until the application binds it once. */
  if (region->io.write(region->io.context,{plan.table_address}ULL,inputs[{table}],{plan.table_bytes}u)) return {upper}_MEMORY_ERROR;
  if (region->io.write(region->io.context,{DRAM_BASE}ULL,inputs[{ids}],{plan.index_bytes}u)) return {upper}_MEMORY_ERROR;
''' + (f"  if (region->io.write(region->io.context,{DRAM_BASE + plan.index_bytes}ULL,{name}_zero,{pad}u)) return {upper}_MEMORY_ERROR;\n" if pad else "") + f'''  atlas_host_result status=atlas_host_ensure_loaded(region->host,{name}_words,{len(binary)//4}u);
  if (status==ATLAS_HOST_OK) status=atlas_host_start(region->host,region->buffers,3u);
  if (status==ATLAS_HOST_OK) status=atlas_host_wait(region->host,region->max_polls);
  if (status!=ATLAS_HOST_OK) return {upper}_DEVICE_ERROR;
  if (region->io.read(region->io.context,{plan.output_address}ULL,outputs[0],{plan.output_bytes}u)) return {upper}_MEMORY_ERROR;
  return {upper}_OK;
}}
'''
    public = runtime_headers(target_source / "runtime")
    members, files, runtime = runtime_members(public, (target_source / "runtime/atlas_host.c").read_text(), runtime_linkage)
    rendered = c_source_pair(name, public_headers=public, private_headers={}, sources={**members, "embedding.c": implementation},
                             declarations=declarations)
    files.update({key: value.encode() for key, value in rendered.items()})
    files["program.bin"] = binary
    record = dict(kind="embedding_device", workspace_bytes=1, source_workspace_bytes=1,
                  context_type=name + "_context", source_context_type=name + "_source_context",
                  binding_function=name + "_bind", source_binding_function=name + "_source_bind",
                  source_dispatch_function=name + "_source_dispatch", dispatch_function=name + "_source_dispatch",
                  input_node_ids=inputs, output_node_ids=list(source.outputs), launches_per_invocation=1,
                  bind_resident_inputs=plan.bind_resident_inputs(), embedding_device_plan=plan.record(),
                  native_manifest_sha256=sha256((compiled / "manifest.json").read_bytes()).hexdigest(), **runtime)
    return record, files
