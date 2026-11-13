"""Generate application context setup from each compiled region's public ABI."""

from merlin.compile.semantic_application import ApplicationCBinding


def application_binding(name, regions, interface):
    from .device_memory import memory_map

    external = interface.get("model_parameters")
    raw = max(1, *(row["description"].get("workspace_bytes", 0) for row in regions))
    converted = max(1, *(row["description"].get("source_workspace_bytes", 0) for row in regions))
    declarations, initialization, pointers = [], [], []
    for i, row in enumerate(regions):
        if row["placement"] in ("host", "view"):  # host C or a byte view: no device context
            pointers.append("0")
            continue
        data = row["description"]
        declarations += [f"  {data['context_type']} region_{i};", f"  {data['source_context_type']} source_{i};"]
        initialization += [
            f"  if ({data['binding_function']}(&ctx->region_{i},host,io,ctx->device_scratch,sizeof(ctx->device_scratch),max_polls)) return -1;",
            f"  if ({data['source_binding_function']}(&ctx->source_{i},&ctx->region_{i},ctx->conversion_scratch,sizeof(ctx->conversion_scratch))) return -1;",
        ]
        pointers.append(f"&ctx->source_{i}")
    fields = "\n".join(declarations)
    # Device-resident buffers share one admission status page. The page is
    # cleared before the first launch, read after the last, and results are
    # published from private staging only when every admission passed.
    pages = sorted(page for row in regions if "device_resident_ports" in row.get("description", {})
                   for page in row["description"]["device_resident_ports"]["status_pages"])
    if len(pages) != len(set(pages)):
        raise ValueError("device-resident admissions share a status page")
    status_page = pages[0] if pages else None
    resident = any("device_resident_ports" in row.get("description", {}) for row in regions)
    if resident and status_page is None:
        status_page = 0  # publish-only residency: no admission page to read
    staging = None
    if status_page is not None:
        # Private copy-out sizes of every published result, in output order.
        widths = {"f32": 4, "bf16": 2, "i8": 1, "i1": 1, "i32": 4, "i64": 8, "f64": 8}
        if "output_types" in interface:
            from math import prod

            staging = [{"id": key, "bytes": prod(spec["shape"]) * widths[spec["dtype"]]}
                       for key, spec in zip(interface["outputs"], interface["output_types"], strict=True)]
        else:
            staging = interface.get("output_staging")
        if not staging or [row["id"] for row in staging] != list(interface["outputs"]):
            raise ValueError("device-resident publication needs every result's size")
    result_bytes = sum(row["bytes"] for row in staging) if staging else 0
    # Region-declared dense parameter uploads (``bind_resident_inputs``): the
    # application writes each parameter's payload bytes once, at binding, to its
    # fixed device address (for example the reserved prefix embedding table).
    bind_inputs = sorted({(row["node"], row["address"], row["bytes"], row["encoding"])
                          for region in regions for row in region.get("description", {}).get("bind_resident_inputs", ())})
    if bind_inputs:
        from .device_memory import check_bind_resident_inputs

        check_bind_resident_inputs(bind_inputs, external)
    # Session inputs: invocation inputs the caller keeps unchanged for a session
    # of invocations. {name}_bind_session uploads their device encoding once per
    # session (same input array as {name}_run); {name}_run refuses until bound.
    session_uploads = ""
    for i, row in enumerate(regions):
        resident = row.get("description", {}).get("resident_parameters")
        if resident is None or resident.get("binding") != "session":
            continue
        if any(key not in interface["inputs"] for key in resident["arguments"]):
            raise ValueError("session-resident operands must be invocation inputs")
        arguments = ",".join(f"inputs[{interface['inputs'].index(key)}]" for key in resident["arguments"])
        session_uploads += (f"\n  if ({resident['function']}(&ctx->source_{i},{arguments})) "
                            f"{{ ctx->session_bound=0; return -4; }}")
    session_dense = sorted({(row["node"], row["address"], row["bytes"]) for region in regions
                            for row in region.get("description", {}).get("session_resident_inputs", ())})
    if len({node for node, _, _ in session_dense}) != len(session_dense):
        raise ValueError("a session-resident input has more than one device placement")
    for node, address, size in session_dense:
        if node not in interface["inputs"]:
            raise ValueError("session-resident operands must be invocation inputs")
        session_uploads += (f"\n  if (ctx->io.write(ctx->io.context,{address}u,inputs[{interface['inputs'].index(node)}],"
                            f"{size}u)) {{ ctx->session_bound=0; return -4; }}")
    public = f"""
/* Zero-initialize and keep this context alive through completion or recovery.
 * It contains all private region scratch; prefer static storage on bare metal.
 * Share one initialized atlas_host across applications using the same device. */
typedef struct {{
  atlas_host *host;
  {name}_driver_state state;
{f"  {name}_parameters parameters;" if external else ""}
  {name}_driver_contexts dispatch;
  void *items[{len(regions)}];
{fields}
  _Alignas(64) unsigned char device_scratch[{raw}];
  _Alignas(64) unsigned char conversion_scratch[{converted}];
  _Alignas(64) unsigned char workspace[{max(1, interface["workspace_bytes"])}];
{"  atlas_tile_memory_io io;" if status_page is not None or bind_inputs or session_dense else ""}
{f"  _Alignas(64) unsigned char result_staging[{result_bytes}];" if status_page is not None else ""}
{"  int session_bound;" if session_uploads else ""}
}} {name}_context;
int {name}_bind({name}_context *,atlas_host *,atlas_tile_memory_io,size_t max_polls);
{f"int {name}_bind_parameters({name}_context *,const void *,size_t);" if external else ""}
int {name}_run({name}_context *,const void *const *inputs,void *const *outputs);
{f"int {name}_bind_session({name}_context *,const void *const *inputs);" if session_uploads else ""}
/* After the platform has completed/reset the device, discard a failed call. */
int {name}_recover({name}_context *);
"""
    mixed = interface.get("pointer_abi") == "opaque_native_dense_buffers"
    inputs = ",".join(f"(const float *)inputs[{i}]" for i in range(len(interface["inputs"]))) or "0"
    outputs = ",".join(f"(float *)outputs[{i}]" for i in range(len(interface["outputs"])))
    typed = "" if mixed else (f"  const float *typed_inputs[]={{{inputs}}};\n  float *typed_outputs[]={{{outputs}}};\n")
    # Device-resident parameters: each region packs its immutable operands
    # once and writes them to their device arena placement. A failed upload
    # unbinds the parameters, so no invocation can run with stale weights.
    uploads = ""
    if external:
        offsets = {row["node_id"]: row["offset"] for row in external["ports"]}
        for node, address, size, _ in bind_inputs:
            uploads += (f"\n  if (ctx->io.write(ctx->io.context,{address}u,(const unsigned char *)data+{offsets[node]}u,"
                        f"{size}u)) {{ ctx->parameters=({name}_parameters){{0}}; return -4; }}")
        for i, row in enumerate(regions):
            resident = row.get("description", {}).get("resident_parameters")
            if resident is None or resident.get("binding", "parameters") != "parameters":
                continue
            arguments = ",".join(f"(const unsigned char *)data+{offsets[key]}u" for key in resident["arguments"])
            uploads += (f"\n  if ({resident['function']}(&ctx->source_{i},{arguments})) "
                        f"{{ ctx->parameters=({name}_parameters){{0}}; return -4; }}")
    elif any(row.get("description", {}).get("resident_parameters", {}).get("binding", "parameters") == "parameters"
             for row in regions if "resident_parameters" in row.get("description", {})):
        raise ValueError("device-resident parameters need bound application parameters")
    parameter_bind = f"""
int {name}_bind_parameters({name}_context *ctx,const void *data,size_t bytes) {{
  if (!ctx || !ctx->host || !data || bytes!={external['payload_bytes']}u ||
      (uintptr_t)data>UINTPTR_MAX-bytes || (uintptr_t)ctx>UINTPTR_MAX-sizeof(*ctx)) return -1;
  if (ctx->state.active || ctx->host->active) return -2;
  if ((uintptr_t)data<(uintptr_t)ctx+sizeof(*ctx) && (uintptr_t)ctx<(uintptr_t)data+bytes) return -1;
  if ((uintptr_t)data<(uintptr_t)ctx->host+sizeof(*ctx->host) &&
      (uintptr_t)ctx->host<(uintptr_t)data+bytes) return -1;
  int status={name}_parameters_bind(&ctx->parameters,data,bytes);
  if (status) return status;{uploads}
  return 0;
}}
""" if external else ""
    session_guard = "\n  if (!ctx->session_bound) return -5; /* bind this session's inputs first */" if session_uploads else ""
    session_bind = f"""
int {name}_bind_session({name}_context *ctx,const void *const *inputs) {{
  if (!ctx || !ctx->host || !inputs) return -1;
  if (ctx->state.active || ctx->host->active) return -2;
  ctx->session_bound=0;{session_uploads}
  ctx->session_bound=1;
  return 0;
}}
""" if session_uploads else ""
    if status_page is None:
        run_function = f"""int {name}_run({name}_context *ctx,const void *const *inputs,void *const *outputs) {{
  if (!ctx || !ctx->host || !outputs{" || !inputs" if interface["inputs"] else ""}) return -1;{session_guard}
{typed}  return {name}_invoke(&ctx->state,ctx->workspace,sizeof(ctx->workspace),
      {"&ctx->parameters," if external else ""}
      {"inputs,outputs" if mixed else "typed_inputs,typed_outputs"},&ctx->dispatch);
}}
"""
    else:
        starts = [sum(row["bytes"] for row in staging[:i]) for i in range(len(staging))]
        staged = ",".join(f"ctx->result_staging+{start}u" for start in starts)
        staged_typed = ",".join(f"(float *)(ctx->result_staging+{start}u)" for start in starts)
        copies = "\n".join(f"  __builtin_memcpy(outputs[{i}],ctx->result_staging+{start}u,{row['bytes']}u);"
                           for i, (start, row) in enumerate(zip(starts, staging, strict=True)))
        run_function = f"""int {name}_run({name}_context *ctx,const void *const *inputs,void *const *outputs) {{
  if (!ctx || !ctx->host || !outputs{" || !inputs" if interface["inputs"] else ""}) return -1;{session_guard}
  /* Every admission rewrites its own status page, so no clearing is needed:
   * a nonzero invoke status returns before the pages are read. */
  static const uint64_t pages[{max(1, len(pages))}]={{{",".join(f"{page}u" for page in pages) or "0"}}};
  uint8_t page[2048];
{typed}  void *staged[]={{{staged}}};
  float *staged_typed[]={{{staged_typed}}};
  (void)staged; (void)staged_typed;{"(void)typed_outputs;" if not mixed else ""}
  int status={name}_invoke(&ctx->state,ctx->workspace,sizeof(ctx->workspace),
      {"&ctx->parameters," if external else ""}
      {"inputs,staged" if mixed else "typed_inputs,staged_typed"},&ctx->dispatch);
  if (status) return status;
  /* Refuse publication if any device admission rejected a resident value. */
  for (size_t p=0;p<{len(pages)}u;++p) {{
    if (ctx->io.read(ctx->io.context,(uintptr_t)pages[p],page,2048u)) return -1;
    for (size_t i=0;i<2048u;++i) if (page[i]) return -3;
  }}
{copies}
  return 0;
}}
"""
    implementation = f"""
int {name}_bind({name}_context *ctx,atlas_host *host,atlas_tile_memory_io io,size_t max_polls) {{
  if (!ctx || !host || !max_polls) return -1;
  if (ctx->state.active || host->active) return -2;
{chr(10).join(initialization)}
  ctx->host=host;
{"  ctx->io=io;" if status_page is not None or bind_inputs or session_dense else "  (void)io;"}
  ctx->state=({name}_driver_state){{0}};
{chr(10).join(f"  ctx->items[{i}]={value};" for i, value in enumerate(pointers))}
  ctx->dispatch=({name}_driver_contexts){{ctx->items,{len(regions)}}};
  return 0;
}}
{run_function}{parameter_bind}{session_bind}
int {name}_recover({name}_context *ctx) {{
  if (!ctx || !ctx->host || ctx->host->active) return -1;
  ctx->state=({name}_driver_state){{0}};
  return 0;
}}
"""
    return ApplicationCBinding(
        public,
        implementation,
        {
            "context_type": name + "_context",
            "bind": name + "_bind",
            "invoke": name + "_run",
            "recover": name + "_recover",
            "private_region_scratch_included": True,
            "raw_scratch_bytes": raw,
            "conversion_scratch_bytes": converted,
            "completion": "synchronous",
            "host_float_abi": "lp64d",
            "device_context_ownership": "caller",
            **({"bind_parameters": name + "_bind_parameters"} if external else {}),
            **({"bind_session": name + "_bind_session",
                "session_inputs": sorted({key for row in regions
                                         for key in row.get("description", {}).get("resident_parameters", {})
                                         .get("arguments", ())
                                         if row["description"]["resident_parameters"].get("binding") == "session"}
                                        | {node for node, _, _ in session_dense})}
               if session_uploads else {}),
            **({"device_memory_map": memory_map(regions)}
               if any({"resident_parameters", "bind_resident_inputs", "session_resident_inputs"}
                      & set(row.get("description", {})) for row in regions) else {}),
        },
    )
