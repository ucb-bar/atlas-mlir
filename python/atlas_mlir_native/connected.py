"""Bind authored tile contracts and compile the chain selected by Merlin."""

from functools import partial

import numpy as np
from xdsl.dialects.builtin import StringAttr
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface.tiles import reference_recipe, tile_op
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts.numerics.tile_functions import readout_domain
from merlin.oot.repository.forms import supports_region

from atlas_mlir.toolchain import data_root

from .device_image import load_policy
from .mixed_authored import _site, vpu_match
from .source_ops import QLinearOp, QuantizeActOp
from .tile_abi import MAPPING
from .virtual_quantizer import BF16, FP8, SLOT, STATE, Builder

PACK, LINEAR, RELU = "vpu_quantize_static", "mxu1_scaled_bias", "vpu_relu"
PRODUCTS = {32: LINEAR, 64: "mxu1_scaled_bias_wide"}
SHAPE = (32, 32)


def _contract(adapter, op):
    from .authored_application import _linear_contract, _quantizer_contract

    if isinstance(op, QuantizeActOp):
        exponent, _ = _quantizer_contract(op)
        if (op.input.type.get_shape() == SHAPE and str(op.input.type.element_type) == "bf16"
                and exponent is not None):
            return PACK, exponent
    elif isinstance(op, QLinearOp) and op.bias is not None:
        q = op.lhs_codes.owner
        columns = op.rhs_codes.type.get_shape()[0]
        if (columns not in PRODUCTS or not isinstance(q, QuantizeActOp) or op.rhs_exp.type.get_shape() != (columns, 1)
                or op.result.type.get_shape() != (32, columns) or op.lhs_codes.type.get_shape() != SHAPE
                or _linear_contract(adapter, q, op) != (32, columns, 32, None)):
            return None
        exponent, _ = _quantizer_contract(q)
        if exponent is None:
            return None
        constants = {adapter.slots[k]: v for k, v in adapter.constants.items()}
        sums = constants[op.rhs_exp].astype(np.int64) + exponent
        mapping = PRODUCTS[columns]
        minimum, maximum, limit = readout_domain(adapter.image_selection.design, mapping)
        if (np.all((minimum <= sums) & (sums <= maximum))
                and np.all((constants[op.bias].view(np.uint16) & 0x7fff) < limit)):
            return mapping, None
    elif (match := vpu_match(op)) and match[0].name == "relu":
        result = op.results[0].type
        if (result.get_shape() == SHAPE and str(result.element_type) == "bf16"
                and op.outputs[0].has_one_use() and op.outputs[0].owner.name == "tensor.empty"):
            return RELU, None


def authored_support(manifest, design):
    return partial(supports_region, manifest, tile_operations=design.software["tile_operations"])


def schedule(adapter, commands, aliases):
    selection = adapter.image_selection
    adapter.chains = {}
    if selection.mapping != MAPPING or aliases or selection.onchip:
        return commands, {}
    design = selection.design
    if not design.software.get("tile_chains"):
        return commands, {}
    contracts = {}
    for cmd in commands:
        key = cmd["key"]
        if cmd["target"] == "device" and (binding := _contract(adapter, adapter.nodes[key])):
            contracts[key] = binding
    if not any(mapping in PRODUCTS.values() for mapping, _ in contracts.values()):
        return commands, {}
    policy = load_policy(data_root())
    module = adapter.block.parent_op().parent_op().clone()
    function = ir.entry_function(module)
    ops = list(function.body.block.ops)
    for key, (mapping, exponent) in contracts.items():
        op = ops[adapter.intrinsics[key][1]]
        operands = op.inputs if mapping == RELU else op.operands
        bound = tile_op(design, mapping, operands, exponent=exponent, source=True)
        bound.attributes["prov.region_id"] = StringAttr(key)
        bound.attributes["prov.original_sites"] = op.attributes["prov.original_sites"]
        if mapping == RELU:
            empty = op.outputs[0].owner
        Rewriter.replace_op(op, bound)
        if mapping == RELU:
            Rewriter.erase_op(empty)
    recipes = [reference_recipe(design, name) for name in dict.fromkeys(m for m, _ in contracts.values())]
    prepared = FrontendProgram.from_prepared_ir(adapter.prepared.name, ir.print_generic(module),
                                                captured=adapter.prepared)
    lowered = lower_prepared(prepared, [design], policy.plan, tile_recipe=recipes,
                             supports_region=authored_support(policy.manifest, design))
    function = ir.entry_function(ir.parse(lowered.text, dialects=adapter.dialects))
    dispatches = [op for op in function.body.block.ops if ir.op_name(op) == "merlin_iface.dispatch"]
    if not dispatches:
        return commands, {}
    selected = prove_dispatches(adapter, contracts, dispatches)
    commands = [dict(cmd, dispatch=selected[cmd["key"]]) if cmd["key"] in selected else cmd for cmd in commands]
    return commands, {"dispatch_search": lowered.dispatch_search, "interface": lowered.text}


def prove_dispatches(adapter, contracts, dispatches):
    selected, chains = {}, {}
    for dispatch in dispatches:
        keys = tuple(s.data for s in dispatch.attributes["sites"])
        if (getattr(dispatch.attributes.get("schedule"), "data", None) != "chain"
                or any(key not in contracts or key in selected for key in keys)):
            raise ValueError("chain contains an unbound source operation")
        for key, member in zip(keys, list(dispatch.regions[0].block.ops)[:-1], strict=True):
            mapping, exponent = contracts[key]
            if (member.attributes["mapping"].data != mapping
                    or member.attributes["prov.original_sites"] != adapter.nodes[key].attributes["prov.original_sites"]
                    or mapping == PACK and member.attributes["exponent"].value.data != exponent):
                raise ValueError("selected tile differs from its authenticated binding")
        chains[keys] = dispatch
        selected.update(dict.fromkeys(keys, keys[0]))
        phase(adapter.image_selection.candidates, adapter, dispatch, "proof")
    adapter.chains = chains
    return selected


def _word(b, state, slot, index, offset=0):
    return b.op("virtual_slot_load", [state, slot, index], [STATE, SLOT, "i32"], [STATE, "i32"],
                f'kind = "lw", byte_offset = {offset} : i32')


def _store(b, state, slot, index, word, offset=0):
    return b.op("virtual_slot_store", [state, slot, word, index], [STATE, SLOT, "i32", "i32"], [STATE],
                f'kind = "sw", byte_offset = {offset} : i32')


def _broadcast(b, state, label, slots, address, exponent=None):
    raw, expanded = slots
    size = 128 if exponent is not None else 64
    state, data = b.op("virtual_dma_load_fp8", [state, address, b.constant(size)],
                       [STATE, "i32", "i32"], [STATE, FP8])
    state = b.save(state, raw, data, FP8)
    state = b.save(state, expanded, b.splat(0), BF16)

    for half in range(2):
        words = []
        for col in range(half * 8, half * 8 + 8):
            if exponent is None:
                state, word = _word(b, state, raw, b.constant(col))
            else:
                channel = b.constant(col * 2)
                state, low = _word(b, state, raw, channel)
                state, high = _word(b, state, raw, channel, 4)
                bias = b.binary("add", exponent, b.constant(127))
                low = b.binary("shl", b.binary("add", bias, low), b.constant(7))
                high = b.binary("shl", b.binary("add", bias, high), b.constant(23))
                word = b.binary("or", low, high)
            words.append(word)

        def repeat(state, index):
            row = b.binary("shl", index, b.constant(5))
            for i in range(32):
                state = _store(b, state, expanded, row, words[i % 8], half * 1024 + i * 4)
            return state, []

        state, _ = b.loop(f"{label}_{half}", state, 8, [], repeat)
    return b.op("virtual_restore", [state, expanded], [STATE, SLOT], [STATE, BF16])


def _rows(b, state, label, slots, value):
    source, dest = slots
    state = b.save(state, source, value, BF16)
    state = b.save(state, dest, b.splat(0), BF16)

    def copy_row(state, index):
        read = b.binary("shl", index, b.constant(3))
        write = b.binary("shl", index, b.constant(4))
        for i in range(16):
            state, word = _word(b, state, source, read, i // 8 * 1024 + i % 8 * 4)
            state = _store(b, state, dest, write, word, i * 4)
        return state, []

    state, _ = b.loop(label, state, 32, [], copy_row)
    return b.op("virtual_restore", [state, dest], [STATE, SLOT], [STATE, BF16])


def virtual_program(dispatch, base):
    block = dispatch.regions[0].block
    *members, end = block.ops
    b = Builder()
    state = b.op("virtual_start", [], [], [STATE])
    raw, scratch, rows = b.slot("fp8", 256), b.slot("bf16", 512), b.slot("bf16", 512)
    ports = []
    cursor = base
    for arg in block.args:
        size = {"i8": 1, "i32": 4, "bf16": 2}[str(arg.type.element_type)] * int(np.prod(arg.type.get_shape()))
        ports.append(dict(address=cursor, bytes=size))
        cursor += size
    addresses = {v: b.constant(port["address"]) for v, port in zip(block.args, ports, strict=True)}
    values = {}
    for k, op in enumerate(members):
        mapping = op.attributes["mapping"].data
        if mapping == PACK:
            if k == 0:
                state, tile = b.load_bf16(state, addresses[op.operands[0]], 1024)
            else:
                state, tile = _rows(b, state, f"rows{k}", (scratch, rows), values[op.operands[0]])
            exponent = b.constant(op.attributes["exponent"].value.data)
            scale = b.binary("add", exponent, b.constant(127))
            codes = b.op("virtual_raw_pack_fp8", [tile, scale], [BF16, "i32"], [FP8])
            values[op.results[0]], values[op.results[1]] = codes, exponent
        elif mapping in PRODUCTS.values():
            x, sx, weight, sw, bias = op.operands
            if tuple(op.operands[:2]) != tuple(members[k - 1].results):
                raise ValueError("a scaled tile must consume both results of its quantizer")
            outputs = []
            for panel in range(op.results[0].type.get_shape()[1] // 32):
                def address(value, stride):
                    return b.binary("add", addresses[value], b.constant(panel * stride)) if panel else addresses[value]

                state, w = b.op("virtual_dma_load_fp8", [state, address(weight, 1024), b.constant(1024)],
                                [STATE, "i32", "i32"], [STATE, FP8])
                wt, acc = "!atlas.virtual_mxu_weight<1>", "!atlas.virtual_mxu_acc<1>"
                state, handle = b.op("virtual_mxu_load_weight", [state, w], [STATE, FP8], [STATE, wt], "unit = 1 : i32")
                state, partial = b.op("virtual_mxu_reset", [state, values[x], handle], [STATE, FP8, wt], [STATE, acc])
                state, result = b.op("virtual_mxu_readout_bf16", [state, partial], [STATE, acc], [STATE, BF16])
                state, scale = _broadcast(b, state, f"scale{k}_{panel}", (raw, scratch), address(sw, 128), values[sx])
                scaled = b.combine("mul", result, scale)
                state, offset = _broadcast(b, state, f"bias{k}_{panel}", (raw, scratch), address(bias, 64))
                outputs.append(b.combine("add", scaled, offset))
            values[op.results[0]] = outputs
        elif mapping == RELU:
            value, = values[op.operands[0]]
            values[op.results[0]] = b.op("virtual_vpu_unary", [value], [BF16], [BF16], 'kind = "relu"')
        else:
            raise ValueError("unsupported chain member")
    if members[-1].attributes["mapping"].data == PACK:
        codes, exponent = (values[v] for v in end.operands)
        outputs = [dict(address=cursor, bytes=1024), dict(address=cursor + 1024, bytes=32)]
        state = b.op("virtual_dma_store_fp8", [state, codes, b.constant(cursor), b.constant(1024)],
                     [STATE, FP8, "i32", "i32"], [STATE])
        zero = b.constant(0)
        for i in range(8):
            state = _store(b, state, raw, zero, exponent if i == 0 else zero, i * 4)
        state, page = b.op("virtual_restore", [state, raw], [STATE, SLOT], [STATE, FP8])
        state = b.op("virtual_dma_store_fp8", [state, page, b.constant(cursor + 1024), b.constant(32)],
                     [STATE, FP8, "i32", "i32"], [STATE])
    else:
        result, = (values[v] for v in end.operands)
        panels = result if isinstance(result, list) else [result]
        outputs = [dict(address=cursor, bytes=2048 * len(panels))]
        for index, value in enumerate(panels):
            state = b.op("virtual_dma_store_bf16", [state, value, b.constant(cursor + index * 2048), b.constant(2048)],
                         [STATE, BF16, "i32", "i32"], [STATE])
    b.emit(f"return {state} : {STATE}")
    attrs = (f"atlas.input_dram_base = {base} : i64, atlas.output_dram_base = {cursor} : i64, "
             f"atlas.output_dram_bytes = {sum(p['bytes'] for p in outputs)} : i64")
    source = f"module {{\n  func.func @forward() -> {STATE} attributes {{{attrs}}} {{\n" + "\n".join(b.lines) + "\n  }\n}\n"
    return source, (ports, outputs)


def phase(tiles, adapter, dispatch, entry):
    from .vpu_image import compile_virtual

    selection = tiles.selection
    source, ports = virtual_program(dispatch, selection.geometry.input_base)
    keys = [s.data for s in dispatch.attributes["sites"]]
    records = []
    for key, tile in zip(keys, list(dispatch.regions[0].block.ops)[:-1], strict=True):
        site = _site(adapter.nodes[key])
        mapping = tile.attributes["mapping"].data
        name = "qlinear" if mapping in PRODUCTS.values() else {PACK: "quantize_act", RELU: "relu"}[mapping]
        record = dict(family=name, source_sites=[site])
        if mapping == PACK:
            record["reference_sites"] = [adapter.quantizer_reference_sites[site]]
        records.append(record)

    def build(work):
        count = sum(adapter.nodes[key].results[0].type.get_shape()[1] // 32 for key, row in zip(keys, records, strict=True)
                    if row["family"] == "qlinear")
        products = {op: count for op in ("VMATPUSH_W_MXU1", "VMATMUL_MXU1", "VMATPOP_BF16_MXU1",
                                         "VMUL_BF16", "VADD_BF16")}
        products["VFP8PACK"] = sum(row["family"] == "quantize_act" for row in records)
        products["VRELU"] = sum(row["family"] == "relu" for row in records)
        image, _, _ = compile_virtual(source, selection.design, selection.geometry, selection.binaries, work,
                                      mapping=selection.mapping, products=products)
        return image, ports, True, None, work

    index, _, (inputs, outputs), _, _ = tiles.image(("chain", source), build)
    writes = [f"  if (ctx->io.write(ctx->io.context, {p['address']}u, inputs[{i}], {p['bytes']}u)) return -2;"
              for i, p in enumerate(inputs)]
    if len(outputs) == 2:
        codes, exponent = outputs
        readout = f"""
  if (ctx->io.read(ctx->io.context, {codes['address']}u, outputs[0], {codes['bytes']}u)) return -2;
  if (ctx->io.read(ctx->io.context, {exponent['address']}u, outputs[1], 4u)) return -2;"""
    else:
        result, = outputs
        columns = result["bytes"] // 64
        readout = f"""
  uint16_t *out = outputs[0];
  for (size_t c = 0; c < {columns}; c += 32) {{
    if (ctx->io.read(ctx->io.context, {result['address']}u + c * 64, (uint8_t *)ctx->result, 2048u)) return -2;
    for (size_t i = 0; i < 32; ++i)
      for (size_t j = 0; j < 32; ++j)
        out[i * {columns} + c + j] = ctx->result[j / 16 * 512 + i * 16 + j % 16];
  }}"""
    host = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
{chr(10).join(writes)}
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (!status) status = atlas_host_start(ctx->host, tile_buffers_{index}, {len(inputs) + len(outputs)}u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
{readout}
  return 0;
}}
"""
    args = dispatch.regions[0].block.args
    loads = sum(port["bytes"] for arg, port in zip(args, inputs, strict=True) for _ in arg.uses)
    return host, [index], dict(members=records, unit=selection.unit,
                               dma_bytes_per_invocation=loads + sum(p["bytes"] for p in outputs))
