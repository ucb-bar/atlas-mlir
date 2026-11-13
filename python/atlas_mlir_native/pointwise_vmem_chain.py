"""Fuse single-reader BF16 pointwise DAGs into one tile loop with on-device admission.

Admitted source: plain pointwise stages (add/sub/mul/relu with the bounded BF16
precision) where every internal result is F32 (the exact widening of its BF16
computation), is read exactly once, by a later stage, through an identity view
of the same shape. The terminal stage either publishes like an ordinary
pointwise region (BF16 or exactly widened F32) or feeds only static activation
quantizers (FP8 codes via PACK, as ``pointwise_quantize_chain``).

Every stage keeps its own precision, operand packing and selected VPU tile
operation; all plans share one 32x32 tile grid. Unfused, an internal result
crosses the host as F32 and the consumer's encoder rounds it to BF16 (the
identity on an exact widening) and admits only {+-0} U |x| in [2^-63, 2^63]
(codes 0x2000..0x5F00). Fused, the BF16 register is used directly and the same
admission is checked on the VPU: with a = max(x, 0 - x), the invocation is
rejected iff max(a) > 2^63 or max(t * (2 - t)) > 0 for t = min(a * 2^64, 2).
Internal values are products/sums of admitted operands, hence finite normals
or zeros, for which this test is exact; partial-tile padding lanes are +0 and
every admitted stage maps +0 operands to +0. Lane-wise accumulators are
reduced once after the loop; a nonzero status word makes the C wrapper return
the consumer's INPUT_DOMAIN refusal before publishing anything.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from math import prod
from pathlib import Path

from merlin.compile.semantic_regions import extract_semantic_region

from .pointwise_quantize_chain import ENABLE_ENV, _QUANT

KIND = "pointwise_vmem_chain"
SCHEMA = "atlas.pointwise_vmem_chain.v1"
MAX_STAGES = 4
_SIMPLE = {"add_bf16_rne", "sub_bf16_rne", "mul_bf16_zero", "relu"}
_ADMITTED = ((0, 0), (0x2000, 0x5F00), (0x8000, 0x8000), (0xA000, 0xDF00))
STATE, BF16, FP8, SLOT = "!atlas.virtual_state", "!atlas.virtual_bf16", "!atlas.virtual_fp8", "!atlas.virtual_spill"


def enabled():
    return os.environ.get(ENABLE_ENV) == "1"


@dataclass(frozen=True)
class VmemChain:
    region: object
    stages: tuple      # source node ids, topological
    precisions: tuple
    plans: tuple
    operands: tuple    # per stage: per request input ('view', v) or ('stage', j)
    views: tuple       # (stage, request input, source key, packed bytes)
    quantizers: tuple  # (codes, exponent, static_exp, pack scale); empty for a store terminal
    addresses: tuple   # view buffers
    status: int        # 2048-byte status page, followed by the output buffer
    output_bytes: int

    @property
    def input_ids(self):
        return tuple(node.id for node in self.region.nodes if node.effect in {"input", "constant"})

    @property
    def output_dtype(self):
        return self.region.node(self.stages[-1]).type.dtype

    def record(self):
        return dict(schema=SCHEMA, source_request_digest=self.region.digest(), stages=list(self.stages),
                    precision_plans=[p.record() for p in self.precisions], tilings=[p.record() for p in self.plans],
                    operands=[[list(o) for o in row] for row in self.operands],
                    views=[list(v) for v in self.views], addresses=list(self.addresses), status=self.status,
                    output_bytes=self.output_bytes, output_dtype=self.output_dtype,
                    quantizers=[list(q) for q in self.quantizers],
                    admission=dict(ranges=[list(r) for r in _ADMITTED],
                                   check="a=max(x,0-x); reject iff max(a)>0x5F00 or max(t*(2-t))>0, t=min(a*2^64,2)"))


def _stage_ok(source, node, reader, readers):
    shape = node.type.shape
    identity = tuple(tuple(int(i == j) for j in range(len(shape))) for i in range(len(shape)))
    if (node.effect != "pure" or node.op not in {"f32_add", "f32_sub", "f32_mul"} or node.type.dtype != "f32"
            or node.id in source.outputs or len(readers.get(node.id, ())) != 1
            or reader.inputs.count(node.id) != 1 or reader.type.shape != shape):
        return False
    mapping = reader.index_maps[reader.inputs.index(node.id)]
    return mapping.coefficients == identity and mapping.offsets == (0,) * len(shape)


def candidate(source, terminal_id, free):
    """Keys of the largest admitted DAG ending at ``terminal_id`` (>= 2 stages)."""
    readers = {}
    for node in source.nodes:
        for key in dict.fromkeys(node.inputs):
            readers.setdefault(key, []).append(node)
    terminal = source.node(terminal_id)
    if terminal_id not in free or terminal.effect != "pure" or terminal.op not in {"f32_add", "f32_sub", "f32_mul"}:
        raise ValueError("vmem chain terminal is not a free pointwise operation")
    stages, frontier = [terminal_id], [terminal]
    while frontier and len(stages) < MAX_STAGES:
        reader = frontier.pop(0)
        for key in dict.fromkeys(reader.inputs):
            node = source.node(key)
            if key in free and len(stages) < MAX_STAGES and _stage_ok(source, node, reader, readers):
                stages.append(key)
                frontier.append(node)
    if len(stages) < 2:
        raise ValueError("vmem chain needs an internal pointwise edge")
    order = {node.id: index for index, node in enumerate(source.nodes)}
    stages.sort(key=order.__getitem__)
    quant = [item.id for item in readers.get(terminal_id, ()) if item.op in _QUANT]
    if quant and (len(quant) != len(readers[terminal_id]) or terminal.type.dtype != "bf16"
                  or terminal_id in source.outputs or not set(quant) <= free):
        quant = []
    if not quant and terminal.type.dtype == "bf16" and readers.get(terminal_id) and all(
            item.op in _QUANT for item in readers[terminal_id]):
        raise ValueError("vmem chain quantizer readers are not free")
    return (*stages, *quant)


def prepare(region, *, bf16_policy=None, rne_add_policy=None, exp_policy=None):
    from .binding import DRAM_BASE, TILE_BYTES, dram_slots
    from .pointwise import prepare_execution_plan, prepare_source
    from .static_quantize import prepare_source as prepare_static

    pure = [node for node in region.nodes if node.effect == "pure"]
    stages = [node for node in pure if node.op not in _QUANT]
    quant = [node for node in pure if node.op in _QUANT]
    if not 2 <= len(stages) <= MAX_STAGES:
        raise ValueError("vmem chain stage count differs")
    position = {node.id: index for index, node in enumerate(stages)}
    precisions, plans, operands, views = [], [], [], []
    used = set()
    for index, node in enumerate(stages):
        precision = prepare_source(extract_semantic_region(region, (node.id,)), bf16_policy=bf16_policy,
                                   rne_add_policy=rne_add_policy if node.op == "f32_add" else None)
        _, plan, streaming = prepare_execution_plan(precision.request)
        if (streaming is not None or plan.compact_broadcasts or plan.tile_shape != (32, 32)
                or precision.request.nodes[-1].op not in _SIMPLE
                or (plans and plan.tile_counts != plans[0].tile_counts)):
            raise ValueError("vmem chain stage is not a plain resident tile loop on the shared grid")
        if index < len(stages) - 1 and node.type.dtype != "f32":
            raise ValueError("vmem chain internal result must be an exact F32 widening")
        row = []
        for operand, key in enumerate(precision.record()["inputs"]):
            if key in position:
                if position[key] >= index or key in used:
                    raise ValueError("vmem chain internal result is not read once by a later stage")
                spec = precision.operand_specs[operand]
                if (tuple(map(tuple, spec.admitted_code_ranges)) != _ADMITTED or spec.canonicalize_negative_zero
                        or plan.input_pad(operand) != b"\0\0" or plan.input_packed_bytes[operand] != plan.packed_bytes):
                    raise ValueError("vmem chain consumer admission differs from the checked domain")
                used.add(key)
                row.append(("stage", position[key]))
            else:
                row.append(("view", len(views)))
                views.append((index, operand, key, plan.input_packed_bytes[operand]))
        precisions.append(precision); plans.append(plan); operands.append(tuple(row))
    if used != {node.id for node in stages[:-1]}:
        raise ValueError("vmem chain has an unread internal result")
    terminal = stages[-1]
    quantizers = []
    codes = [node for node in quant if node.op == _QUANT[0]]
    exponents = [node for node in quant if node.op == _QUANT[1]]
    for code in codes:
        same = [node for node in codes if node.attrs == code.attrs]
        peers = [node for node in exponents if node.attrs == code.attrs]
        if len(peers) != len(same):
            raise ValueError("vmem chain quantizer projections differ")
        x, c, e, static_exp = prepare_static(extract_semantic_region(region, (code.id, peers[same.index(code)].id)))
        if x.id != terminal.id or x.type.dtype != "bf16":
            raise ValueError("vmem chain quantizer reads another value")
        quantizers.append((c.id, e.id, static_exp, max(-127, min(127, static_exp)) + 127))
    if 2 * len(quantizers) != len(quant):
        raise ValueError("vmem chain has unpaired quantizer projections")
    expected = {node.id for node in quant} if quant else {terminal.id}
    if set(region.outputs) != expected:
        raise ValueError("vmem chain region outputs differ from its terminal publication")
    addresses, at = [], DRAM_BASE
    for *_, size in views:
        addresses.append(at)
        at += -(-size // TILE_BYTES) * TILE_BYTES
    packed = plans[-1].packed_bytes
    output_bytes = len(quantizers) * (packed // 2) if quantizers else packed
    if at + TILE_BYTES + output_bytes > DRAM_BASE + dram_slots() * TILE_BYTES:
        raise ValueError("vmem chain exceeds the selected memory window")
    return VmemChain(region, tuple(node.id for node in stages), tuple(precisions), tuple(plans), tuple(operands),
                     tuple(views), tuple(quantizers), tuple(addresses), at, output_bytes)


def _signed(value):
    return value if value < 2**31 else value - 2**32


def virtual_group(group, kinds):
    """``kinds``: per stage ('binary', kind) or ('unary', kind) from its selected tile."""
    lines, serial = [], [0]

    def emit(text):
        lines.append("    " + text)

    def fresh(prefix):
        serial[0] += 1
        return f"%{prefix}{serial[0]}"

    def const(value):
        name = fresh("c")
        emit(f"{name} = arith.constant {_signed(value)} : i32")
        return name

    def op(name, operands, types, results, attrs=""):
        names = [fresh("v") for _ in results]
        attributes = " {" + attrs + "}" if attrs else ""
        result = results[0] if len(results) == 1 else "(" + ", ".join(results) + ")"
        emit(f'{", ".join(names)} = "atlas.{name}"({", ".join(operands)}){attributes} : ({", ".join(types)}) -> {result}')
        return names if len(names) > 1 else names[0]

    def splat(bits):
        return op("virtual_vpu_splat", [], [], [BF16], f"bits = {bits} : i32")

    def binary(kind, a, b):
        return op("virtual_vpu_binary", [a, b], [BF16, BF16], [BF16], f'kind = "{kind}"')

    checks = len(group.stages) - 1
    out = group.status + 2048
    lines += ["module {", f"  func.func @pointwise_vmem_chain() -> {STATE} attributes {{atlas.input_dram_base = "
              f"{group.addresses[0]} : i64, atlas.output_dram_base = {group.status} : i64, atlas.output_dram_bytes = "
              f"{2048 + group.output_bytes} : i64}} {{"]
    state = op("virtual_start", [], [], [STATE])
    slots = {name: op("virtual_slot", [], [], [SLOT], f'kind = "bf16", words = 512 : i32, slot_word = -1 : i32, purpose = "scratch"')
             for name in ("high", "low", "scratch", "status")}
    zero = splat(0)
    for name in ("high", "low", "status"):
        state = op("virtual_save", [state, slots[name], zero], [STATE, SLOT, BF16], [STATE])
    start = const(0)
    emit(f"cf.br ^loop({state}, {start}, {start}, {start} : {STATE}, i32, i32, i32)")
    lines.append(f"  ^loop(%ls: {STATE}, %li: i32, %lo: i32, %lq: i32):")
    count = const(prod(group.plans[-1].tile_counts))
    more = fresh("m")
    emit(f"{more} = arith.cmpi ult, %li, {count} : i32")
    emit(f"cf.cond_br {more}, ^body(%ls : {STATE}), ^done(%ls : {STATE})")
    lines.append(f"  ^body(%bs: {STATE}):")
    state, tile = "%bs", const(2048)
    loaded = []
    for address in group.addresses:
        pointer = fresh("p")
        emit(f"{pointer} = arith.addi {const(address)}, %lo : i32")
        state, value = op("virtual_dma_load_bf16", [state, pointer, tile], [STATE, "i32", "i32"], [STATE, BF16])
        loaded.append(value)
    results = []
    zero_tile, two, scale64 = splat(0), splat(0x4000), splat(0x5F80)
    for index, (row, (shape, kind)) in enumerate(zip(group.operands, kinds, strict=True)):
        values = [loaded[i] if source == "view" else results[i] for source, i in row]
        names = group.precisions[index].request.nodes
        order = [names.index(next(n for n in names if n.id == key)) for key in names[-1].inputs]
        args = [values[i] for i in order]
        result = (op("virtual_vpu_unary", args[:1], [BF16], [BF16], f'kind = "{kind}"') if shape == "unary"
                  else binary(kind, args[0], args[1]))
        results.append(result)
        if index < checks:
            magnitude = binary("max", result, binary("sub", zero_tile, result))
            state, high = op("virtual_restore", [state, slots["high"]], [STATE, SLOT], [STATE, BF16])
            state = op("virtual_save", [state, slots["high"], binary("max", high, magnitude)], [STATE, SLOT, BF16], [STATE])
            t = binary("min", binary("mul", magnitude, scale64), two)
            gap = binary("mul", t, binary("sub", two, t))
            state, low = op("virtual_restore", [state, slots["low"]], [STATE, SLOT], [STATE, BF16])
            state = op("virtual_save", [state, slots["low"], binary("max", low, gap)], [STATE, SLOT, BF16], [STATE])
    final = results[-1]
    if group.quantizers:
        codes = "%lq"
        packed = {}
        for *_, scale in group.quantizers:
            if scale not in packed:
                packed[scale] = op("virtual_raw_pack_fp8", [final, const(scale)], [BF16, "i32"], [FP8])
        per = group.output_bytes // len(group.quantizers)
        for index, (*_, scale) in enumerate(group.quantizers):
            pointer = fresh("p")
            emit(f"{pointer} = arith.addi {const(out + index * per)}, {codes} : i32")
            state = op("virtual_dma_store_fp8", [state, packed[scale], pointer, const(1024)], [STATE, FP8, "i32", "i32"], [STATE])
    else:
        pointer = fresh("p")
        emit(f"{pointer} = arith.addi {const(out)}, %lo : i32")
        state = op("virtual_dma_store_bf16", [state, final, pointer, tile], [STATE, BF16, "i32", "i32"], [STATE])
    step, nxt = const(1), fresh("n")
    emit(f"{nxt} = arith.addi %li, {step} : i32")
    offset = fresh("o")
    emit(f"{offset} = arith.addi %lo, {tile} : i32")
    code_offset = fresh("o")
    emit(f"{code_offset} = arith.addi %lq, {const(1024)} : i32")
    emit(f"cf.br ^loop({state}, {nxt}, {offset}, {code_offset} : {STATE}, i32, i32, i32)")
    lines.append(f"  ^done(%ds: {STATE}):")
    state, codes = "%ds", []
    for name in ("high", "low"):
        state, value = op("virtual_restore", [state, slots[name]], [STATE, SLOT], [STATE, BF16])
        value = op("virtual_vpu_reduce", [op("virtual_vpu_reduce", [value], [BF16], [BF16], 'kind = "row_max"')],
                   [BF16], [BF16], 'kind = "col_max"')
        state = op("virtual_save", [state, slots["scratch"], value], [STATE, SLOT, BF16], [STATE])
        state, word = op("virtual_slot_load", [state, slots["scratch"]], [STATE, SLOT], [STATE, "i32"],
                         'kind = "lhu", byte_offset = 0 : i32')
        codes.append(word)
    over, under = fresh("b"), fresh("b")
    emit(f"{over} = arith.cmpi ugt, {codes[0]}, {const(0x5F00)} : i32")
    emit(f"{under} = arith.cmpi ne, {codes[1]}, {const(0)} : i32")
    bad, flag = fresh("b"), fresh("f")
    emit(f"{bad} = arith.ori {over}, {under} : i1")
    emit(f"{flag} = arith.extui {bad} : i1 to i32")
    state = op("virtual_slot_store", [state, slots["status"], flag, const(0)], [STATE, SLOT, "i32", "i32"], [STATE],
               'kind = "sw", byte_offset = 0 : i32')
    state, page = op("virtual_restore", [state, slots["status"]], [STATE, SLOT], [STATE, BF16])
    state = op("virtual_dma_store_bf16", [state, page, const(group.status), const(2048)], [STATE, BF16, "i32", "i32"], [STATE])
    emit(f"return {state} : {STATE}")
    lines += ["  }", "}"]
    from .region_composition import rematerialize_scalar_constants
    return rematerialize_scalar_constants("\n".join(lines) + "\n")


def _kinds(descriptors):
    from .binding import BF16_BINARY_MODES
    from .pointwise import _UNARY_RULES

    kinds = []
    for descriptor in descriptors:
        if descriptor in _UNARY_RULES and _UNARY_RULES[descriptor] == "relu":
            kinds.append(("unary", "relu"))
        elif descriptor in BF16_BINARY_MODES:
            kinds.append(("binary", BF16_BINARY_MODES[descriptor]))
        else:
            raise ValueError("vmem chain stage selected an unadmitted tile body: " + str(descriptor))
    return tuple(kinds)


def execution_plan(group):
    return dict(schema=SCHEMA + ".execution", launches_per_invocation=1, input_addresses=list(group.addresses),
                input_buffer_bytes=[v[-1] for v in group.views], output_addresses=[group.status],
                output_bytes=2048 + group.output_bytes)


def compile_group(group, snapshot, *, target_source, destination, limits):
    from .region_composition import compile_adjacent_virtual, compile_pointwise_member

    destination, target_source = Path(destination), Path(target_source)
    destination.mkdir(parents=True, exist_ok=False)
    descriptors, members = [], []
    for index, (precision, plan) in enumerate(zip(group.precisions, group.plans, strict=True)):
        descriptor, member = compile_pointwise_member(precision, plan, snapshot, addresses=(), output=None,
            target_source=target_source, destination=destination / "stages" / str(index), limits=limits, ordinary_abi=True)
        descriptors.append(descriptor); members.append(member)
    compile_adjacent_virtual(virtual_group(group, _kinds(descriptors)), destination=destination, target_source=target_source)
    (destination / "chain.json").write_text(json.dumps(dict(group.record(), selected_body_descriptors=descriptors,
                                                            stage_members=members), sort_keys=True, indent=2) + "\n")
    (destination / "execution_plan.json").write_text(json.dumps(execution_plan(group), sort_keys=True, indent=2) + "\n")
    binary = (destination / "program.bin").read_bytes()
    manifest = dict(schema=SCHEMA + ".manifest", kind=KIND, engine="merlin_native", artifact_kind="program",
                    compile_mode="diagnostic", qualification_scope="diagnostic_only",
                    binary_sha256=sha256(binary).hexdigest(), request_digest=group.region.digest(),
                    target_identity=group.region.target_identity,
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
        if sha256((compiled / path).read_bytes()).hexdigest() != digest:
            raise ValueError("vmem chain artifact changed: " + path)
    record = json.loads((compiled / "chain.json").read_text())
    descriptors = record.pop("selected_body_descriptors")
    record.pop("stage_members")
    if (record != json.loads(json.dumps(group.record()))
            or json.loads((compiled / "execution_plan.json").read_text()) != execution_plan(group)):
        raise ValueError("vmem chain publication differs from its source")
    virtual = virtual_group(group, _kinds(descriptors))
    if (compiled / "atlas-virtual.mlir").read_text() != virtual:
        raise ValueError("vmem chain program differs from source replay")
    tools = Path(os.environ.get("ATLAS_OOT_BIN_DIR", Path(target_source) / "build/bin"))
    machine = _run([str(tools / "atlas-opt"), *NATIVE_PIPELINES[_native_pipeline()], "-"], input_text=virtual)
    replayed = json.loads(_run([str(tools / "atlas-emit"), "--program-json", "-"], input_text=machine))
    binary = (compiled / "program.bin").read_bytes()
    if binary != b"".join(row["word_u32"].to_bytes(4, "little") for row in replayed["instructions"]):
        raise ValueError("vmem chain binary differs from source lowering")
    return binary


def render_c(group, binary, name, *, target_source):
    from merlin.compile.c_conversions import render_bf16_codes_c, render_f32_array_c
    from merlin.compile.c_pointwise import render_pointwise_c
    from merlin.compile.c_sources import c_source_pair
    from .c_runtime import program_array, runtime_headers, runtime_members

    public = runtime_headers(target_source / "runtime")
    members, files, runtime = runtime_members(public, (target_source / "runtime/atlas_host.c").read_text(), "separate")
    upper, inputs, outputs = name.upper(), group.input_ids, list(group.region.outputs)
    helpers, used = [], []
    for index, plan in enumerate(group.plans):
        helpers.append(render_pointwise_c(plan, f"{name}_s{index}"))
        used.append(f"(void){name}_s{index}_assemble;")
    counts, scratch_at = [], []
    for view, (stage, operand, key, _) in enumerate(group.views):
        precision = group.precisions[stage]
        dtype = getattr(precision, "input_dtype", precision.source.nodes[-1].type.dtype)
        if dtype != "f32":
            raise ValueError("vmem chain admits F32 source operands")
        counts.append(prod(group.region.node(key).type.shape))
        scratch_at.append(2 * sum(counts[:-1]))
        helpers.append(render_f32_array_c(precision.operand_specs[operand], counts[-1], f"{name}_encode_{view}"))
    _ = render_bf16_codes_c
    unused = {f"{name}_s{s}_pack_{o}" for s, plan in enumerate(group.plans)
              for o in range(len(group.precisions[s].request.nodes) - 1)} - {
        f"{name}_s{s}_pack_{o}" for s, o, *_ in group.views}
    used += [f"(void){symbol};" for symbol in sorted(unused)]
    scratch = 2 * sum(counts)
    plan = group.plans[-1]
    m, n = plan.shape
    count = prod(group.region.node(group.stages[-1]).type.shape)
    views_at = [address - group.addresses[0] for address in group.addresses]
    out_at = group.status - group.addresses[0]
    raw = out_at + 2048 + group.output_bytes + 2048
    buffers = ",".join(f"{{{a}u,{v[-1]}u,ATLAS_HOST_DEVICE_READ}}" for a, v in zip(group.addresses, group.views, strict=True))
    buffers += f",{{{group.status}u,{2048 + group.output_bytes}u,ATLAS_HOST_DEVICE_WRITE}}"
    checks = " || ".join(f"!{name}_valid(inputs[{inputs.index(v[2])}],{c * 4}u)" for v, c in zip(group.views, counts, strict=True))
    if group.quantizers:
        sizes = {q[0]: count for q in group.quantizers} | {q[1]: 4 for q in group.quantizers}
    else:
        sizes = {outputs[0]: count * (2 if group.output_dtype == "bf16" else 4)}
    out_checks = " || ".join(f"!{name}_valid(outputs[{i}],{sizes[key]}u)" for i, key in enumerate(outputs))
    encoding = " || ".join(f"{name}_encode_{v}(inputs[{inputs.index(view[2])}],ctx->scratch+{scratch_at[v]}u)"
                           for v, view in enumerate(group.views))
    packing = " ".join(f"{name}_s{view[0]}_pack_{view[1]}(ctx->workspace+{views_at[v]}u,ctx->scratch+{scratch_at[v]}u);"
                       for v, view in enumerate(group.views))
    writing = "\n".join(
        f"  for (size_t at=0;at<{view[-1]}u;at+=2048u) {{ {name}_pair(physical,ctx->workspace+{views_at[v]}u+at);"
        f" if (ctx->io.write(ctx->io.context,{address}u+at,physical,2048u)) return {upper}_MEMORY_ERROR; }}"
        for v, (address, view) in enumerate(zip(group.addresses, group.views, strict=True)))
    result_at = out_at + 2048
    if group.quantizers:
        per = group.output_bytes // len(group.quantizers)
        publish = []
        for index, (codes, exponent, static_exp, _) in enumerate(group.quantizers):
            publish.append(f"  {name}_assemble_codes((uint8_t *)outputs[{outputs.index(codes)}],ctx->workspace+{result_at + index * per}u);")
            publish.append(f"  {{ int32_t e={static_exp}; __builtin_memcpy(outputs[{outputs.index(exponent)}],&e,4u); }}")
        reading = (f"  for (size_t at=0;at<{group.output_bytes}u;at+=1024u)\n"
                   f"    if (ctx->io.read(ctx->io.context,{group.status + 2048}u+at,ctx->workspace+{result_at}u+at,1024u)) return {upper}_MEMORY_ERROR;")
    else:
        reading = (f"  for (size_t at=0;at<{group.output_bytes}u;at+=2048u) {{\n"
                   f"    if (ctx->io.read(ctx->io.context,{group.status + 2048}u+at,physical,2048u)) return {upper}_MEMORY_ERROR;\n"
                   f"    {name}_unpair(ctx->workspace+{result_at}u+at,physical); }}")
        last = len(group.plans) - 1
        if group.output_dtype == "bf16":
            publish = [f"  {name}_s{last}_assemble((uint8_t *)outputs[0],ctx->workspace+{result_at}u);"]
        else:
            publish = [f"  {name}_s{last}_assemble(ctx->scratch,ctx->workspace+{result_at}u);",
                       f"  for (size_t i=0;i<{count}u;++i) {{ uint32_t bits=((uint32_t)ctx->scratch[2*i]|((uint32_t)ctx->scratch[2*i+1]<<8))<<16;"
                       f" __builtin_memcpy((uint8_t *)outputs[0]+4u*i,&bits,4u); }}"]
            scratch = max(scratch, 2 * count)
    declarations = f"""
#define {upper}_WORKSPACE_BYTES {raw}u
#define {upper}_SCRATCH_BYTES {scratch}u
typedef enum {{ {upper}_OK=0,{upper}_INVALID,{upper}_INPUT_DOMAIN,{upper}_MEMORY_ERROR,{upper}_DEVICE_ERROR }} {name}_status;
typedef struct {{ atlas_host *host; atlas_tile_memory_io io; uint8_t *workspace; uint8_t *scratch; size_t max_polls;
                  atlas_host_buffer buffers[{len(group.addresses) + 1}]; }} {name}_context;
typedef struct {{ {name}_context *region; }} {name}_source_context;
{name}_status {name}_bind({name}_context *,atlas_host *,atlas_tile_memory_io,void *,size_t,size_t);
{name}_status {name}_source_bind({name}_source_context *,{name}_context *,void *,size_t);
int {name}_source_dispatch(void *,const void *const *,void *const *);
"""
    implementation = f"""
{program_array(name + "_words", binary)}
static int {name}_valid(const void *p,size_t n) {{ return p && n && (uintptr_t)p<=UINTPTR_MAX-n; }}
static void {name}_pair(uint8_t *out,const uint8_t *in) {{
  for (size_t r=0;r<32u;++r) for (size_t c=0;c<32u;++c)
    __builtin_memcpy(out+(c/16u)*1024u+(r*16u+c%16u)*2u,in+(r*32u+c)*2u,2u);
}}
static void {name}_unpair(uint8_t *out,const uint8_t *in) {{
  for (size_t r=0;r<32u;++r) for (size_t c=0;c<32u;++c)
    __builtin_memcpy(out+(r*32u+c)*2u,in+(c/16u)*1024u+(r*16u+c%16u)*2u,2u);
}}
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
  {" ".join(used)} (void){name}_unpair; (void){name}_assemble_codes;
  if (!source || !source->region || !inputs || !outputs) return {upper}_INVALID;
  {name}_context *ctx=source->region;
  if (!ctx->scratch || ctx->host->active || {checks} || {out_checks}) return {upper}_INVALID;
  if ({encoding}) return {upper}_INPUT_DOMAIN;
  {packing}
  uint8_t *physical=ctx->workspace+{raw - 2048}u;
  atlas_host_result status=atlas_host_ensure_loaded(ctx->host,{name}_words,{len(binary) // 4}u);
  if (status!=ATLAS_HOST_OK) return {upper}_DEVICE_ERROR;
{writing}
  status=atlas_host_start(ctx->host,ctx->buffers,{len(group.addresses) + 1}u);
  if (status==ATLAS_HOST_OK) status=atlas_host_wait(ctx->host,ctx->max_polls);
  if (status!=ATLAS_HOST_OK) return {upper}_DEVICE_ERROR;
  if (ctx->io.read(ctx->io.context,{group.status}u,ctx->workspace+{out_at}u,2048u)) return {upper}_MEMORY_ERROR;
  if (ctx->workspace[{out_at}u] | ctx->workspace[{out_at + 1}u] | ctx->workspace[{out_at + 2}u] | ctx->workspace[{out_at + 3}u]) return {upper}_INPUT_DOMAIN;
{reading}
{chr(10).join(publish)}
  return {upper}_OK;
}}
"""
    rendered = c_source_pair(name, public_headers=public, private_headers={},
                             sources={**members, "chain.c": "\n".join(helpers) + implementation}, declarations=declarations)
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
                       chain=group.record(), runtime_arithmetic="none; operand encoding as each stage, raw copies",
                       native_manifest_sha256=sha256((Path(compiled) / "manifest.json").read_bytes()).hexdigest(), **io)
    return CompiledCRegion(name + "_source_dispatch", name + ".h", group.input_ids, tuple(group.region.outputs),
                           files, RUNTIME_SHARED_FILES, ("segments/" + name,), description)


def recognize(source, pure, free, policy):
    """Largest-first admitted DAGs over ``free`` nodes (singles of the unfused plan)."""
    found, taken = [], set()
    for node in reversed(pure):
        if node.id in taken:
            continue
        try:
            keys = candidate(source, node.id, free - taken)
            prepare(extract_semantic_region(source, keys), **policy)
        except (KeyError, ValueError):
            continue
        found.append(keys)
        taken |= set(keys)
    return found
