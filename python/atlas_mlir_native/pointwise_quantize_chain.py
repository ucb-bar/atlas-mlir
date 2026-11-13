"""Fuse a BF16-publishing pointwise producer into its static activation quantizers.

Admitted source: one pointwise computation whose result is BF16 (a BF16-policy
operation or a representation-narrowed F32 add/sub/mul) and is read only by
complete static ``atlas.quantize_act`` code/exponent pairs. Unfused, the
producer publishes those BF16 codes, the host copies them raw into each
quantizer, and each quantizer packs them with ``PACK(x, clamp(e)+127)``.

The fused route keeps the producer's selected tile loop and body unchanged
(same precision, input conversion, operand packing and VPU arithmetic) and
replaces only its BF16 result store by the quantizers' own lane-wise PACK on
the result register, storing FP8 codes once per quantizer. No intermediate
value is converted or checked: the BF16 result bits reach PACK exactly as
they would after the raw host copy. Padding lanes of partial tiles are never
published (the checked assembler drops them), so pad images need no proof.
The exponent of a static quantizer is its authored ``static_exp``, the value
the unfused device body writes.

Default off: ``ATLAS_POINTWISE_QUANTIZE_CHAIN=1`` enables the application
recognizer; ``alternatives`` exposes it to the adjacent composition adapter.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from math import prod
from pathlib import Path

from merlin.compile.semantic_regions import extract_semantic_region

KIND = "pointwise_quantize_chain"
ENABLE_ENV = "ATLAS_POINTWISE_QUANTIZE_CHAIN"
SCHEMA = "atlas.pointwise_quantize_chain.v1"
_QUANT = ("atlas.quantize_act.codes", "atlas.quantize_act.exponent")


def enabled():
    return os.environ.get(ENABLE_ENV) == "1"


@dataclass(frozen=True)
class ChainGroup:
    region: object
    producer: str
    precision: object
    plan: object
    quantizers: tuple  # (codes id, exponent id, static_exp, pack scale)
    addresses: tuple   # packed input buffers
    code_base: int
    code_bytes: int    # per quantizer (one byte per packed lane)

    @property
    def input_ids(self):
        return tuple(node.id for node in self.region.nodes if node.effect in {"input", "constant"})

    def record(self):
        return dict(schema=SCHEMA, source_request_digest=self.region.digest(), producer=self.producer,
                    precision_plan=self.precision.record(), tiling=self.plan.record(),
                    quantizers=[dict(codes=c, exponent=e, static_exp=x, pack_scale=s)
                                for c, e, x, s in self.quantizers],
                    input_addresses=list(self.addresses), input_buffer_bytes=list(self.plan.input_packed_bytes),
                    code_base=self.code_base, code_bytes=self.code_bytes,
                    code_physical_layout="mn_tiles_fp8_pair_halves",
                    proof=dict(
                        producer="unchanged selected pointwise tile loop, body, precision and operand packing",
                        boundary="BF16 result register reaches PACK bit-identically; unfused route copies the same BF16 codes raw",
                        quantizer="static PACK with scale clamp(static_exp,-127,127)+127, lane-wise, per quantizer",
                        padding="partial-tile lanes are never published",
                        exponent="authored static_exp, as written by the unfused device body"))


def candidate(source, producer_id):
    """Region keys for one admitted producer and every quantizer reading it."""
    if producer_id in source.outputs:
        raise ValueError("pointwise quantize chain producer escapes")
    node = source.node(producer_id)
    if node.effect != "pure" or node.type.dtype != "bf16":
        raise ValueError("pointwise quantize chain producer must publish BF16")
    readers = [item for item in source.nodes if producer_id in item.inputs]
    if not readers or any(item.op not in _QUANT or item.inputs != (producer_id,) for item in readers):
        raise ValueError("pointwise quantize chain result must be read only by quantizers")
    return (producer_id, *(item.id for item in readers))


def prepare(region, *, bf16_policy=None, rne_add_policy=None, exp_policy=None):
    from .binding import DRAM_BASE, TILE_BYTES, dram_slots
    from .pointwise import prepare_execution_plan, prepare_source
    from .static_quantize import prepare_source as prepare_static

    pure = [node for node in region.nodes if node.effect == "pure"]
    producer = pure[0]
    if (candidate(region, producer.id) != tuple(node.id for node in pure)
            or set(region.outputs) != {node.id for node in pure[1:]}):
        raise ValueError("pointwise quantize chain region differs from its admitted source")
    precision = prepare_source(extract_semantic_region(region, (producer.id,)), allow_math=True,
                               bf16_policy=bf16_policy, exp_policy=exp_policy,
                               rne_add_policy=rne_add_policy if producer.op in {"f32_add", "bf16_add"} else None)
    if precision.source.nodes[-1].type.dtype != "bf16":
        raise ValueError("pointwise quantize chain needs a BF16-published producer")
    _, plan, streaming = prepare_execution_plan(precision.request)
    if streaming is not None or plan.tile_shape != (32, 32) or plan.tile_bytes != TILE_BYTES:
        raise ValueError("pointwise quantize chain needs one resident 32x32 BF16 tile loop")
    codes = [node for node in pure[1:] if node.op == _QUANT[0]]
    quantizers = []
    exponents = [node for node in pure[1:] if node.op == _QUANT[1]]
    for code in codes:
        # Identical authored pairs are interchangeable; pair them in source order.
        same = [node for node in codes if node.attrs == code.attrs]
        peers = [node for node in exponents if node.attrs == code.attrs]
        if len(peers) != len(same):
            raise ValueError("pointwise quantize chain quantizer projections differ")
        x, c, e, static_exp = prepare_static(extract_semantic_region(region, (code.id, peers[same.index(code)].id)))
        if x.id != producer.id or x.type.dtype != "bf16":
            raise ValueError("pointwise quantize chain quantizer reads another value")
        quantizers.append((c.id, e.id, static_exp, max(-127, min(127, static_exp)) + 127))
    if 2 * len(quantizers) != len(pure) - 1:
        raise ValueError("pointwise quantize chain has unpaired quantizer projections")
    sizes = plan.input_packed_bytes
    addresses, at = [], DRAM_BASE
    for size in sizes:
        addresses.append(at)
        at += -(-size // TILE_BYTES) * TILE_BYTES
    code_bytes = plan.packed_bytes // 2
    if at + len(quantizers) * code_bytes > DRAM_BASE + dram_slots() * TILE_BYTES:
        raise ValueError("pointwise quantize chain exceeds the selected memory window")
    return ChainGroup(region, producer.id, precision, plan, tuple(quantizers), tuple(addresses), at, code_bytes)


def tail(group):
    """PACK each distinct scale once, then store every quantizer's FP8 codes."""
    state, bf16, fp8 = "!atlas.virtual_state", "!atlas.virtual_bf16", "!atlas.virtual_fp8"
    lines = ["    %qlanes = arith.constant 1024 : i32"]
    packed = {}
    for scale in dict.fromkeys(s for *_, s in group.quantizers):
        packed[scale] = f"%qcodes{len(packed)}"
        lines += [f"    %qscale{len(packed) - 1} = arith.constant {scale} : i32",
                  f'    {packed[scale]} = "atlas.virtual_raw_pack_fp8"(%r,%qscale{len(packed) - 1}) : ({bf16},i32) -> {fp8}']
    current = "{state}"
    for index, (*_, scale) in enumerate(group.quantizers):
        pointer = "%op"
        if index:
            lines += [f"    %qoffset{index} = arith.constant {index * group.code_bytes} : i32",
                      f"    %qp{index} = arith.addi %op, %qoffset{index} : i32"]
            pointer = f"%qp{index}"
        result = "%s3" if index == len(group.quantizers) - 1 else f"%qs{index}"
        lines.append(f'    {result} = "atlas.virtual_dma_store_fp8"({current},{packed[scale]},{pointer},%qlanes)'
                     f' : ({state},{fp8},i32,i32) -> {state}')
        current = result
    text = "\n".join(lines) + "\n"
    return text.replace("{", "{{").replace("}", "}}").replace("{{state}}", "{state}"), 1024, \
        len(group.quantizers) * group.code_bytes


def virtual_group(group, descriptor):
    from .pointwise import virtual_program

    return virtual_program(group.plan, list(group.addresses), group.code_base, descriptor, tail=tail(group))


def execution_plan(group):
    return dict(schema=SCHEMA + ".execution", launches_per_invocation=1,
                input_addresses=list(group.addresses), input_buffer_bytes=list(group.plan.input_packed_bytes),
                output_addresses=[group.code_base], output_bytes=len(group.quantizers) * group.code_bytes,
                output_physical_layouts=["mn_tiles_fp8_pair_halves"] * len(group.quantizers))


def compile_group(group, snapshot, *, target_source, destination, limits):
    from .region_composition import compile_adjacent_virtual, compile_pointwise_member

    destination, target_source = Path(destination), Path(target_source)
    destination.mkdir(parents=True, exist_ok=False)
    descriptor, member = compile_pointwise_member(group.precision, group.plan, snapshot, addresses=(), output=None,
        target_source=target_source, destination=destination / "producer", limits=limits, ordinary_abi=True)
    compile_adjacent_virtual(virtual_group(group, descriptor), destination=destination, target_source=target_source)
    record = dict(group.record(), selected_body_descriptor=descriptor, producer_member=member)
    (destination / "chain.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    (destination / "execution_plan.json").write_text(json.dumps(execution_plan(group), sort_keys=True, indent=2) + "\n")
    binary = (destination / "program.bin").read_bytes()
    manifest = dict(schema=SCHEMA + ".manifest", kind=KIND, engine="merlin_native", artifact_kind="program",
                    compile_mode="diagnostic", qualification_scope="diagnostic_only", binary_sha256=sha256(binary).hexdigest(),
                    request_digest=group.region.digest(), target_identity=group.region.target_identity,
                    execution_plan_sha256=sha256((destination / "execution_plan.json").read_bytes()).hexdigest(),
                    lowering_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    stage_artifacts={p.relative_to(destination).as_posix(): sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(destination.rglob("*")) if p.is_file()})
    (destination / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def _verify(group, compiled, target_source):
    from .binding import NATIVE_PIPELINES, _native_pipeline, _run

    compiled = Path(compiled)
    manifest = json.loads((compiled / "manifest.json").read_text())
    for path, digest in manifest["stage_artifacts"].items():
        if path != "manifest.json" and sha256((compiled / path).read_bytes()).hexdigest() != digest:
            raise ValueError("pointwise quantize chain artifact changed: " + path)
    record = json.loads((compiled / "chain.json").read_text())
    descriptor = record.pop("selected_body_descriptor")
    record.pop("producer_member")
    if (record != json.loads(json.dumps(group.record()))
            or json.loads((compiled / "execution_plan.json").read_text()) != execution_plan(group)):
        raise ValueError("pointwise quantize chain publication differs from its source")
    virtual = virtual_group(group, descriptor)
    if (compiled / "atlas-virtual.mlir").read_text() != virtual:
        raise ValueError("pointwise quantize chain program differs from source replay")
    binary = (compiled / "program.bin").read_bytes()
    if sha256(binary).hexdigest() != manifest["binary_sha256"]:
        raise ValueError("pointwise quantize chain binary differs")
    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", Path(target_source) / "build/bin"))
    if True:
        machine = _run([str(tools / "atlas-opt"), *NATIVE_PIPELINES[_native_pipeline()], "-"], input_text=virtual)
        replayed = json.loads(_run([str(tools / "atlas-emit"), "--program-json", "-"], input_text=machine))
        if binary != b"".join(row["word_u32"].to_bytes(4, "little") for row in replayed["instructions"]):
            raise ValueError("pointwise quantize chain binary differs from source lowering")
    return binary


def render_c(group, binary, name, *, target_source):
    """Encode/pack operands as the producer does; assemble each quantizer's codes."""
    from merlin.compile.c_conversions import render_bf16_codes_c, render_f32_array_c
    from merlin.compile.c_pointwise import render_pointwise_c
    from merlin.compile.c_sources import c_source_pair
    from .c_runtime import program_array, runtime_headers, runtime_members

    public = runtime_headers(target_source / "runtime")
    members, files, runtime = runtime_members(public, (target_source / "runtime/atlas_host.c").read_text(), "separate")
    precision, plan, upper = group.precision, group.plan, name.upper()
    request = precision.request
    arity = len(request.nodes) - 1
    source_dtype = getattr(precision, "input_dtype", precision.source.nodes[-1].type.dtype)
    width = 4 if source_dtype == "f32" else 2
    encode = render_f32_array_c if source_dtype == "f32" else render_bf16_codes_c
    inputs = group.input_ids
    keys = precision.record()["inputs"]
    index = tuple(inputs.index(key) for key in keys)
    elements = [prod(node.type.shape) for node in request.nodes]
    count = elements[-1]
    m, n = plan.shape
    sizes = plan.input_packed_bytes
    t, k = plan.tile_bytes, len(group.quantizers)
    codes_at = sum(sizes)
    raw = codes_at + k * group.code_bytes + t
    scratch = 2 * sum(elements[:-1])
    helpers = render_pointwise_c(plan, name) + "\n" + "\n".join(
        encode(spec, size, f"{name}_encode_{i}")
        for i, (size, spec) in enumerate(zip(elements[:-1], precision.operand_specs, strict=True)))
    outputs = list(group.region.outputs)
    buffers = ",".join(f"{{{a}u,{s}u,ATLAS_HOST_DEVICE_READ}}" for a, s in zip(group.addresses, sizes, strict=True))
    buffers += f",{{{group.code_base}u,{k * group.code_bytes}u,ATLAS_HOST_DEVICE_WRITE}}"
    checks = " || ".join(f"!{name}_valid(inputs[{i}],{elements[j] * width}u)" for j, i in enumerate(index))
    out_checks = " || ".join(
        f"!{name}_valid(outputs[{o}],{count if key in [q[0] for q in group.quantizers] else 4}u)" for o, key in enumerate(outputs))
    encoding = " || ".join(f"{name}_encode_{j}(inputs[{i}],ctx->scratch+{sum(elements[:j]) * 2}u)" for j, i in enumerate(index))
    packing = " ".join(f"{name}_pack_{j}(ctx->workspace+{sum(sizes[:j])}u,ctx->scratch+{sum(elements[:j]) * 2}u);"
                       for j in range(arity))
    writing = "\n".join(
        f"  for (size_t at=0;at<{size}u;at+={t}u) {{ {name}_pair(physical,ctx->workspace+{sum(sizes[:j])}u+at);"
        f" if (ctx->io.write(ctx->io.context,{address}u+at,physical,{t}u)) return {upper}_MEMORY_ERROR; }}"
        for j, (address, size) in enumerate(zip(group.addresses, sizes, strict=True)))
    publish = []
    for q, (codes, exponent, static_exp, _) in enumerate(group.quantizers):
        publish.append(f"  {name}_assemble_codes((uint8_t *)outputs[{outputs.index(codes)}],ctx->workspace+{codes_at + q * group.code_bytes}u);")
        publish.append(f"  {{ int32_t e={static_exp}; __builtin_memcpy(outputs[{outputs.index(exponent)}],&e,4u); }}")
    declarations = f"""
#define {upper}_WORKSPACE_BYTES {raw}u
#define {upper}_SCRATCH_BYTES {scratch}u
typedef enum {{ {upper}_OK=0,{upper}_INVALID,{upper}_INPUT_DOMAIN,{upper}_MEMORY_ERROR,{upper}_DEVICE_ERROR }} {name}_status;
typedef struct {{ atlas_host *host; atlas_tile_memory_io io; uint8_t *workspace; uint8_t *scratch; size_t max_polls;
                  atlas_host_buffer buffers[{arity + 1}]; }} {name}_context;
typedef struct {{ {name}_context *region; }} {name}_source_context;
{name}_status {name}_bind({name}_context *,atlas_host *,atlas_tile_memory_io,void *,size_t,size_t);
{name}_status {name}_source_bind({name}_source_context *,{name}_context *,void *,size_t);
/* Dense {source_dtype} operands; outputs: FP8 codes (one byte per element) and int32 exponents in source order. */
int {name}_source_dispatch(void *,const void *const *,void *const *);
"""
    implementation = f"""
{program_array(name + "_words", binary)}
static int {name}_valid(const void *p,size_t n) {{ return p && n && (uintptr_t)p<=UINTPTR_MAX-n; }}
static void {name}_pair(uint8_t *out,const uint8_t *in) {{
  for (size_t r=0;r<32u;++r) for (size_t c=0;c<32u;++c)
    __builtin_memcpy(out+(c/16u)*1024u+(r*16u+c%16u)*2u,in+(r*32u+c)*2u,2u);
}}
/* Codes keep the BF16 tile's physical lane order: one byte per pair-half lane. */
static void {name}_assemble_codes(uint8_t *out,const uint8_t *tiles) {{
  for (size_t row=0;row<{m}u;++row) for (size_t col=0;col<{n}u;++col) {{
    size_t r=row%32u,c=col%32u,tile=(row/32u)*{plan.tile_counts[1]}u+col/32u;
    out[row*{n}u+col]=tiles[tile*1024u+(c/16u)*512u+r*16u+c%16u];
  }}
}}
{name}_status {name}_bind({name}_context *ctx,atlas_host *host,atlas_tile_memory_io io,void *workspace,size_t bytes,size_t polls) {{
  if (!ctx || !host || host->active || !io.write || !io.read || !polls || bytes<{raw}u || !{name}_valid(workspace,{raw}u)) return {upper}_INVALID;
  *ctx=({name}_context){{host,io,workspace,0,polls,{{{buffers}}}}}; return {upper}_OK;
}}
{name}_status {name}_source_bind({name}_source_context *source,{name}_context *ctx,void *scratch,size_t bytes) {{
  if (!source || !ctx || bytes<{scratch}u || !{name}_valid(scratch,{scratch}u)) return {upper}_INVALID;
  ctx->scratch=scratch; source->region=ctx; return {upper}_OK;
}}
int {name}_source_dispatch(void *context,const void *const *inputs,void *const *outputs) {{
  {name}_source_context *source=context;
  (void){name}_assemble; /* shared producer helper; codes use the FP8 assembler */
  if (!source || !source->region || !inputs || !outputs) return {upper}_INVALID;
  {name}_context *ctx=source->region;
  if (!ctx->scratch || ctx->host->active || {checks} || {out_checks}) return {upper}_INVALID;
  if ({encoding}) return {upper}_INPUT_DOMAIN;
  {packing}
  uint8_t *physical=ctx->workspace+{raw - t}u;
  atlas_host_result status=atlas_host_ensure_loaded(ctx->host,{name}_words,{len(binary) // 4}u);
  if (status!=ATLAS_HOST_OK) return {upper}_DEVICE_ERROR;
{writing}
  status=atlas_host_start(ctx->host,ctx->buffers,{arity + 1}u);
  if (status==ATLAS_HOST_OK) status=atlas_host_wait(ctx->host,ctx->max_polls);
  if (status!=ATLAS_HOST_OK) return {upper}_DEVICE_ERROR;
  for (size_t at=0;at<{k * group.code_bytes}u;at+=1024u)
    if (ctx->io.read(ctx->io.context,{group.code_base}u+at,ctx->workspace+{codes_at}u+at,1024u)) return {upper}_MEMORY_ERROR;
{chr(10).join(publish)}
  return {upper}_OK;
}}
"""
    rendered = c_source_pair(name, public_headers=public, private_headers={},
                             sources={**members, "chain.c": helpers + implementation}, declarations=declarations)
    files.update({key: value.encode() for key, value in rendered.items()})
    files["program.bin"] = binary
    return dict(workspace_bytes=raw, source_workspace_bytes=scratch, **runtime), files


def export_group(group, compiled, name, *, target_source):
    from merlin.compile.semantic_application import CompiledCRegion
    from .c_runtime import RUNTIME_SHARED_FILES

    target_source = Path(target_source)
    binary = _verify(group, compiled, target_source)
    io, files = render_c(group, binary, name, target_source=target_source)
    description = dict(kind=KIND, context_type=name + "_context", source_context_type=name + "_source_context",
                       binding_function=name + "_bind", source_binding_function=name + "_source_bind",
                       dispatch_function=name + "_source_dispatch", launches_per_invocation=1,
                       input_node_ids=list(group.input_ids), output_node_ids=list(group.region.outputs),
                       chain=group.record(), runtime_arithmetic="none; operand encoding as the producer, raw code copies",
                       native_manifest_sha256=sha256((Path(compiled) / "manifest.json").read_bytes()).hexdigest(),
                       **io)
    return CompiledCRegion(name + "_source_dispatch", name + ".h", group.input_ids, tuple(group.region.outputs),
                           files, RUNTIME_SHARED_FILES, ("segments/" + name,), description)


def recognize(source, pure, claimed, policy):
    """Application hook: admitted producer -> region keys, never overlapping ``claimed``."""
    found = []
    for node in pure:
        if node.id in claimed:
            continue
        try:
            keys = candidate(source, node.id)
            if claimed.intersection(keys):
                continue
            prepare(extract_semantic_region(source, keys), **policy)
        except (KeyError, ValueError):
            continue
        found.append(keys)
        claimed = claimed | set(keys)
    return found


def alternatives(adapter, source, choices):
    """Composition-adapter alternative over an ordinary producer + quantizer selection."""
    from merlin.xdsl_dialects.lowering.global_plan import CycleInterval

    choices = list(choices)
    adapter._pointwise_quantize_chain_groups = {}
    pure = [node for node in source.nodes if node.effect == "pure"]
    position = {node.id: index for index, node in enumerate(pure)}
    rows = {row.nodes: row for row in choices}
    policy = dict(bf16_policy=adapter.bf16_pointwise, rne_add_policy=adapter.qualified_rne_add,
                  exp_policy=adapter.source_exp_policy)
    for keys in recognize(source, pure, set(), policy):
        members = tuple(sorted(position[key] for key in keys))
        producer = rows.get((position[keys[0]],))
        parts = [row for row in choices if set(row.nodes) <= set(members)]
        if producer is None or producer.placement != "accelerator" or sum(len(r.nodes) for r in parts) != len(members):
            continue
        region = extract_semantic_region(source, keys)
        group = prepare(region, **policy)
        ports = {port.buffer: port for row in parts for port in (*row.inputs, *row.outputs)}
        adapter._pointwise_quantize_chain_groups[region.digest()] = group
        choices.append(replace(producer, id="pointwise_quantize_chain_" + producer.id, nodes=members,
            implementation="source_" + KIND, inputs=tuple(ports[key] for key in group.input_ids),
            outputs=tuple(ports[key] for key in region.outputs), demands=(), occupancy=(), scratch_bytes=0,
            cycles=CycleInterval.unknown("pointwise quantize chain; no measured cost"),
            metadata=(("kind", KIND),)))
    return tuple(choices)
