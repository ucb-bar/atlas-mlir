"""Render the shared Atlas BF16 tile I/O and synchronous C launch interface."""

from __future__ import annotations

from math import prod

from merlin.compile.c_sources import c_source_pair

from .c_runtime import program_array, runtime_headers, runtime_members


def render_tile_io_package(
    request,
    binary,
    execution,
    name,
    *,
    target_source,
    runtime_linkage,
    packed_sizes,
    tile_bytes,
    helpers,
    source_dtype="f32",
    source_input_indices=None,
    output_dtype=None,
    streaming=None,
    input_guard=None,
    completion_check="",
    raw_operands=frozenset(),
    raw_output=False,
    resident=None,
):
    """Render the synchronous tile region call.

    ``raw_operands`` are operand indices whose source input already holds the
    device BF16 pair-tile bytes (``device_representation.BF16_TILES``); helpers
    must then define ``{name}_gather_{i}`` (tiles -> dense logical codes) and an
    ``{name}_encode_{i}`` that checks raw codes. Those operands are written to
    the device unchanged. ``raw_output`` returns the device result tile bytes
    unchanged instead of assembling and widening them.

    ``resident`` maps operand indices (and ``"output"``) to ``(binary,
    footprint)`` of per-call-site boundary images: an operand is loaded into
    its window slot from the device arena by its admission image before the
    region launch, and the result is published to the arena after it. Those
    ports have no host transfer, encode, pack or widening at all.
    """
    addresses = execution["input_addresses"]
    output = execution["output_addresses"][0]
    public = runtime_headers(target_source / "runtime")
    ctext = (target_source / "runtime/atlas_host.c").read_text()
    members, files, runtime = runtime_members(public, ctext, runtime_linkage)
    sizes = tuple(packed_sizes)
    t = tile_bytes
    arity = len(sizes) - 1
    indices = tuple(range(arity)) if source_input_indices is None else tuple(source_input_indices)
    if (source_dtype not in {"f32", "bf16"} or len(indices) != arity
            or any(type(index) is not int or index < 0 for index in indices)
            or set(indices) != set(range(len(set(indices))))):
        raise ValueError("tile I/O source dtype or input mapping differs")
    for i, index in enumerate(indices):
        if any(request.nodes[j].type != request.nodes[i].type for j in range(i) if indices[j] == index):
            raise ValueError("shared tile I/O source has inconsistent shapes or types")
    raw_operands = frozenset(raw_operands)
    resident = dict(resident or {})
    resident_operands = frozenset(key for key in resident if key != "output")
    if (not resident_operands <= set(range(arity)) or resident_operands & raw_operands
            or ("output" in resident and raw_output) or streaming and resident):
        raise ValueError("device-resident tile ports need distinct, unstreamed operands")
    if (type(raw_output) is not bool or not raw_operands <= set(range(arity))
            or any((i in raw_operands) != (j in raw_operands) for i in range(arity) for j in range(arity)
                   if indices[i] == indices[j])):
        raise ValueError("raw tile ports must name operands consistently per source input")
    source_width = 4 if source_dtype == "f32" else 2
    source_type = "float" if source_dtype == "f32" else "uint8_t"
    # A representation-folded producer reads F32 operands and publishes its
    # BF16-exact result directly as BF16 codes (no widening).
    output_dtype = source_dtype if output_dtype is None else output_dtype
    if output_dtype not in {"f32", "bf16"} or (output_dtype == "f32" and source_dtype != "f32"):
        raise ValueError("tile I/O output dtype differs from its source operands")
    output_width = 4 if output_dtype == "f32" else 2
    output_type = "float" if output_dtype == "f32" else "uint8_t"
    if t != 2048 or len(sizes) != len(request.nodes) or any(size <= 0 or size % t for size in sizes):
        raise ValueError("tile I/O C pair layout differs from the selected target")
    device_sizes = tuple([streaming["block_tiles"] * t] * len(sizes)) if streaming else sizes
    raw_workspace = sum(sizes) + t
    elements = [prod(node.type.shape) for node in request.nodes]
    # Raw operands also need dense scratch for their gathered admission codes.
    source_workspace = 2 * sum(elements) + 2 * sum(elements[i] for i in sorted(raw_operands))
    # Host bytes of each source port: dense source values, or device tiles.
    # Resident ports keep a tile-sized (unused) host buffer in the arena plan.
    port_bytes = [sizes[i] if i in raw_operands | resident_operands else elements[i] * source_width
                  for i in range(arity)]
    output_bytes = sizes[-1] if raw_output or "output" in resident else elements[-1] * output_width
    upper = name.upper()
    input_bytes = [port_bytes[indices.index(index)] for index in range(len(set(indices)))]
    source_sizes = "\n".join(
        f"#define {upper}_SOURCE_INPUT_{index}_BYTES {count}u"
        for index, count in enumerate(input_bytes)
    )
    buffers = ",".join(
        f"{{{addr}u,{size}u,ATLAS_HOST_DEVICE_{mode}}}"
        for addr, size, mode in zip([*addresses, output], device_sizes, (*("READ",) * arity, "WRITE"), strict=True)
    )
    declarations = f"""
#define {upper}_WORKSPACE_BYTES {raw_workspace}u
#define {upper}_SOURCE_WORKSPACE_BYTES {source_workspace}u
#define {upper}_SOURCE_INPUT_COUNT {len(input_bytes)}u
#define {upper}_SOURCE_OUTPUT_COUNT 1u
{source_sizes}
#define {upper}_SOURCE_OUTPUT_0_BYTES {output_bytes}u
typedef enum {{ {upper}_OK=0,{upper}_INVALID,{upper}_INPUT_DOMAIN,{upper}_MEMORY_ERROR,{upper}_DEVICE_ERROR }} {name}_status;
typedef struct {{ atlas_host *host; atlas_tile_memory_io io; uint8_t *workspace; size_t max_polls;
                  atlas_host_buffer buffers[{arity + 1}]; }} {name}_context;
typedef struct {{ {name}_context *region; uint8_t *workspace; }} {name}_source_context;
/* Preserve contexts and both workspaces through completion or recovery. */
{name}_status {name}_bind({name}_context *,atlas_host *,atlas_tile_memory_io,void *,size_t,size_t);
{name}_status {name}_source_bind({name}_source_context *,{name}_context *,void *,size_t);
/* Dense source {source_dtype} operands/results in their recorded logical shapes and order. */
/* BF16 source values use little-endian code bytes, with no float reinterpretation. */
{name}_status {name}_source_run({name}_source_context *,const {source_type} *const *,{output_type} *,atlas_host_result *);
int {name}_source_dispatch(void *,const void *const *,void *const *);
"""
    checks = []
    for i, size in enumerate(port_bytes):
        index = indices[i]
        checks += [
            f"!{name}_valid(inputs[{index}],{size}u)",
            f"{name}_overlap(inputs[{index}],{size}u,out,{output_bytes}u)",
            f"{name}_overlap(inputs[{index}],{size}u,ctx->workspace,{source_workspace}u)",
            f"{name}_overlap(inputs[{index}],{size}u,region->workspace,{raw_workspace}u)",
            f"{name}_overlap(inputs[{index}],{size}u,ctx,sizeof(*ctx))",
            f"{name}_overlap(inputs[{index}],{size}u,region,sizeof(*region))",
            f"{name}_overlap(inputs[{index}],{size}u,region->host,sizeof(*region->host))",
        ]
    converted = "; ".join(f"uint8_t *operand_{i}=ctx->workspace+{sum(elements[:i]) * 2}u" for i in range(arity))
    gathered = {i: 2 * sum(elements) + 2 * sum(elements[j] for j in sorted(raw_operands) if j < i)
                for i in sorted(raw_operands)}
    encoding = " || ".join(
        f"((void)operand_{i},(void){name}_encode_{i},0)" if i in resident_operands else
        f"({name}_gather_{i}(ctx->workspace+{gathered[i]}u,(const uint8_t *)inputs[{indices[i]}]),"
        f"{name}_encode_{i}(ctx->workspace+{gathered[i]}u,operand_{i}))" if i in raw_operands
        else f"{name}_encode_{i}(inputs[{indices[i]}],operand_{i})"
        for i in range(arity))
    # Shared packing helpers stay defined; a raw port only marks its packer used.
    packing = " ".join(f"(void){name}_pack_{i};" if i in raw_operands | resident_operands
                       else f"{name}_pack_{i}(region->workspace+{sum(sizes[:i])}u,operand_{i});"
                       for i in range(arity))
    writing = "\n".join(
        f"  for (size_t at=0;at<{sizes[i]}u;at+={t}u) {{\n"
        f"    if (region->io.write(region->io.context,{address}u+at,(const uint8_t *)inputs[{indices[i]}]+at,{t}u)) "
        f"return {upper}_MEMORY_ERROR;\n  }}" if i in raw_operands else
        f"  for (size_t at=0;at<{sizes[i]}u;at+={t}u) {{\n"
        f"    {name}_pair(physical,region->workspace+{sum(sizes[:i])}u+at,1);\n"
        f"    if (region->io.write(region->io.context,{address}u+at,physical,{t}u)) return {upper}_MEMORY_ERROR;\n  }}"
        for i, address in enumerate(addresses) if i not in resident_operands
    )
    boundary_arrays, admissions, publication = [], [], ""

    def boundary_launch(label, binary, footprint):
        (source,), (status, _) = footprint["input_addresses"], footprint["output_ranges"][1]
        size = footprint["input_buffer_bytes"][0]
        boundary_arrays.append(program_array(f"{name}_{label}_words", binary) + (
            f"static const atlas_host_buffer {name}_{label}_buffers[3]={{{{{source}u,{size}u,ATLAS_HOST_DEVICE_READ}},"
            f"{{{footprint['output_ranges'][0][0]}u,{size}u,ATLAS_HOST_DEVICE_WRITE}},"
            f"{{{status}u,2048u,ATLAS_HOST_DEVICE_READ_WRITE}}}};\n"))
        return (f"  status=atlas_host_ensure_loaded(region->host,{name}_{label}_words,{len(binary) // 4}u);\n"
                f"  if (status==ATLAS_HOST_OK) status=atlas_host_start(region->host,{name}_{label}_buffers,3u);\n"
                f"  if (status==ATLAS_HOST_OK) status=atlas_host_wait(region->host,region->max_polls);\n"
                f"  if (device) *device=status; if (status!=ATLAS_HOST_OK) return {upper}_DEVICE_ERROR;\n")

    for operand in sorted(resident_operands):
        admissions.append(boundary_launch(f"admit_{operand}", *resident[operand]))
    if "output" in resident:
        publication = boundary_launch("publish", *resident["output"])
    loop_begin, loop_end = "", ""
    reading = f"""  for (size_t at=0;at<{sizes[-1]}u;at+={t}u) {{
    if (region->io.read(region->io.context,{output}u+at,physical,{t}u)) return {upper}_MEMORY_ERROR;
    {name}_pair(region->workspace+{sum(sizes[:-1])}u+at,physical,0);
  }}"""
    if "output" in resident:
        reading = ""
    elif raw_output:
        reading = f"""  for (size_t at=0;at<{sizes[-1]}u;at+={t}u) {{
    if (region->io.read(region->io.context,{output}u+at,(uint8_t *)out+at,{t}u)) return {upper}_MEMORY_ERROR;
  }}"""
    if streaming:
        block, total, columns = (streaming[key] for key in ("block_tiles", "total_tiles", "output_column_tiles"))
        if (type(block) is not int or block < 1 or type(total) is not int or total % block
                or total * t != sizes[-1] or len(streaming["input_tile_strides"]) != arity):
            raise ValueError("tile I/O streaming geometry differs")
        loop_begin = f"  for (size_t first=0;first<{total}u;first+={block}u) {{"
        loop_end = "  }"
        pieces = []
        for i, address in enumerate(addresses):
            row, column = streaming["input_tile_strides"][i]
            staged = (f"(const uint8_t *)inputs[{indices[i]}]+source_tile*{t}u" if i in raw_operands
                      else "physical")
            pair = ("" if i in raw_operands else
                    f"\n    {name}_pair(physical,region->workspace+{sum(sizes[:i])}u+source_tile*{t}u,1);")
            pieces.append(f"""  for (size_t tile=0;tile<{block}u;++tile) {{
    size_t index=first+tile;
    size_t source_tile=(index/{columns}u)*{row}u+(index%{columns}u)*{column}u;{pair}
    if (region->io.write(region->io.context,{address}u+tile*{t}u,{staged},{t}u)) return {upper}_MEMORY_ERROR;
  }}""")
        writing = "\n".join(pieces)
        reading = f"""  for (size_t tile=0;tile<{block}u;++tile) {{
    if (region->io.read(region->io.context,{output}u+tile*{t}u,physical,{t}u)) return {upper}_MEMORY_ERROR;
    {name}_pair(region->workspace+{sum(sizes[:-1])}u+(first+tile)*{t}u,physical,0);
  }}"""
        if raw_output:
            reading = f"""  for (size_t tile=0;tile<{block}u;++tile) {{
    if (region->io.read(region->io.context,{output}u+tile*{t}u,(uint8_t *)out+(first+tile)*{t}u,{t}u)) return {upper}_MEMORY_ERROR;
  }}"""
    typed_inputs = ",".join(f"inputs[{i}]" for i in range(len(set(indices))))
    finish = (f"(void){name}_assemble;" if raw_output or "output" in resident
              else f"{name}_assemble(result,region->workspace+{sum(sizes[:-1])}u);")
    decode = "(void)result;" if raw_output or "output" in resident else (f"for (size_t i=0;i<{elements[-1]}u;++i) {{ "
              "uint32_t bits=((uint32_t)result[2*i]|((uint32_t)result[2*i+1]<<8))<<16; "
              "__builtin_memcpy(out+i,&bits,4u); }" if output_dtype == "f32"
              else f"__builtin_memcpy(out,result,{elements[-1] * 2}u);")
    implementation = f"""
{program_array(name + "_words", binary)}
{"".join(boundary_arrays)}
static int {name}_valid(const void *p,size_t n) {{ return p && n && (uintptr_t)p<=UINTPTR_MAX-n; }}
static int {name}_overlap(const void *a,size_t n,const void *b,size_t m) {{
  return (uintptr_t)a<(uintptr_t)b+m && (uintptr_t)b<(uintptr_t)a+n;
}}
static void {name}_pair(uint8_t *out,const uint8_t *in,int pack) {{
  for (size_t r=0;r<32u;++r) for (size_t c=0;c<32u;++c) {{
    size_t logical=(r*32u+c)*2u,physical=(c/16u)*1024u+(r*16u+c%16u)*2u;
    __builtin_memcpy(out+(pack?physical:logical),in+(pack?logical:physical),2u);
  }}
}}
{name}_status {name}_bind({name}_context *ctx,atlas_host *host,atlas_tile_memory_io io,void *scratch,size_t bytes,size_t polls) {{
  if (!ctx || !host || !host->mmio.read32 || !host->mmio.write32 || host->active || !io.write || !io.read || !polls || bytes<{raw_workspace}u ||
      !{name}_valid(scratch,{raw_workspace}u) || {name}_overlap(scratch,{raw_workspace}u,ctx,sizeof(*ctx)) ||
      {name}_overlap(scratch,{raw_workspace}u,host,sizeof(*host)) || {name}_overlap(ctx,sizeof(*ctx),host,sizeof(*host))) return {upper}_INVALID;
  *ctx=({name}_context){{host,io,scratch,polls,{{{buffers}}}}}; return {upper}_OK;
}}
{name}_status {name}_source_bind({name}_source_context *ctx,{name}_context *region,void *scratch,size_t bytes) {{
  if (!ctx || !region || !region->host || region->host->active || !region->workspace || bytes<{source_workspace}u ||
      !{name}_valid(scratch,{source_workspace}u) || {name}_overlap(scratch,{source_workspace}u,ctx,sizeof(*ctx)) ||
      {name}_overlap(scratch,{source_workspace}u,region,sizeof(*region)) ||
      {name}_overlap(scratch,{source_workspace}u,region->host,sizeof(*region->host)) ||
      {name}_overlap(scratch,{source_workspace}u,region->workspace,{raw_workspace}u) ||
      {name}_overlap(ctx,sizeof(*ctx),region,sizeof(*region)) || {name}_overlap(ctx,sizeof(*ctx),region->host,sizeof(*region->host)) ||
      {name}_overlap(ctx,sizeof(*ctx),region->workspace,{raw_workspace}u)) return {upper}_INVALID;
  *ctx=({name}_source_context){{region,scratch}}; return {upper}_OK;
}}
{name}_status {name}_source_run({name}_source_context *ctx,const {source_type} *const *inputs,{output_type} *out,atlas_host_result *device) {{
  if (device) *device=ATLAS_HOST_INVALID;
  if (!ctx || !ctx->region || !ctx->region->host || !ctx->workspace || !inputs ||
      !ctx->region->workspace || !ctx->region->io.write || !ctx->region->io.read || !ctx->region->max_polls) return {upper}_INVALID;
  {name}_context *region=ctx->region;
  if (region->host->active) {{ if(device) *device=ATLAS_HOST_BUSY; return {upper}_DEVICE_ERROR; }}
  if (!{name}_valid(out,{output_bytes}u) || {name}_overlap(out,{output_bytes}u,ctx,sizeof(*ctx)) ||
      {name}_overlap(out,{output_bytes}u,region,sizeof(*region)) ||
      {name}_overlap(out,{output_bytes}u,region->host,sizeof(*region->host)) ||
      {name}_overlap(out,{output_bytes}u,ctx->workspace,{source_workspace}u) ||
      {name}_overlap(out,{output_bytes}u,region->workspace,{raw_workspace}u) ||
      {" || ".join(checks)}) return {upper}_INVALID;
  {converted}; uint8_t *result=ctx->workspace+{sum(elements[:-1]) * 2}u;
  if ({encoding}) return {upper}_INPUT_DOMAIN;
  {f"if ({input_guard}) return {upper}_INPUT_DOMAIN;" + chr(10) + "  " if input_guard else ""}{packing}
  uint8_t *physical=region->workspace+{sum(sizes)}u;
  atlas_host_result status=ATLAS_HOST_OK;
{"".join(admissions)}  status=atlas_host_ensure_loaded(region->host,{name}_words,{len(binary) // 4}u);
  if (device) *device=status; if (status!=ATLAS_HOST_OK) return {upper}_DEVICE_ERROR;
{loop_begin}
{writing}
  status=atlas_host_start(region->host,region->buffers,{arity + 1}u);
  if (status==ATLAS_HOST_OK) status=atlas_host_wait(region->host,region->max_polls);
  if (device) *device=status; if (status!=ATLAS_HOST_OK) return {upper}_DEVICE_ERROR;
{reading}
{loop_end}
{publication}
{completion_check}
  {finish}
  {decode}
  return {upper}_OK;
}}
int {name}_source_dispatch(void *context,const void *const *inputs,void *const *outputs) {{
  if (!inputs || !outputs) return {upper}_INVALID;
  const {source_type} *typed[]={{{typed_inputs}}};
  return {name}_source_run(context,typed,outputs[0],0);
}}
"""
    rendered = c_source_pair(
        name,
        public_headers=public,
        private_headers={},
        sources={**members, "tile_io.c": helpers + implementation},
        declarations=declarations,
    )
    files.update({key: value.encode() for key, value in rendered.items()})
    files["program.bin"] = binary
    return {
        "workspace_bytes": raw_workspace,
        "source_workspace_bytes": source_workspace,
        **({"source_dtype": source_dtype, "source_input_indices": list(indices)}
           if source_dtype != "f32" or indices != tuple(range(arity)) else {}),
        **({"output_dtype": output_dtype} if output_dtype != source_dtype else {}),
        **({"tile_ports": {"layout": "atlas.bf16_pair_tiles", "operands": sorted(raw_operands),
                           "output": raw_output}} if raw_operands or raw_output else {}),
        **({"device_resident_ports": {"operands": sorted(resident_operands), "output": "output" in resident,
                                      "status_pages": [resident[i][1]["output_ranges"][1][0]
                                                       for i in sorted(resident_operands)]}}
           if resident else {}),
        **runtime,
    }, files
