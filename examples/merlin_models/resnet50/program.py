"""Lower the captured model2MLIR forward to a complete, executable host/device SSA graph."""
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np
import torch
from m2m.ir.text import module_to_text, parse_module
from merlin.compiler.frontend.ir import fp32_matmul
from merlin.verification.reference import evaluate_op, last_uses
from xdsl.dialects.builtin import StringAttr, f32
from xdsl.dialects.func import CallOp, FuncOp

BN = "aten._native_batch_norm_legit_no_training.default"
CONV = "aten.convolution.default"
LINEAR = "aten.addmm.default"
DEVICE = "atlas.model47.reference_hw"
HOST_BN = "aten.inference_batch_norm.channels_last"


def _at(op, key):
    return getattr(op.attributes.get(key), "data", None)


def _pointwise(op, scalar_op, maps):
    if op.name != "linalg.generic" or len(op.outputs) != 1 or getattr(op.outputs[0].owner, "name", None) != "tensor.empty":
        return False
    if [str(m.data) for m in op.indexing_maps] != maps or any(it.data.value != "parallel" for it in op.iterator_types):
        return False
    body = op.body.block
    steps = list(body.ops)
    return (len(steps) == 2 and steps[0].name == scalar_op and steps[1].name == "linalg.yield"
            and tuple(steps[0].operands) == tuple(body.args[:-1])
            and all(v.type == f32 for v in body.args)
            and tuple(steps[1].operands) == tuple(steps[0].results))


def normalization(ops):
    """Recover (x, mean, variance, gain, bias, eps) from the captured per-channel SSA arithmetic."""
    names = [op.name for op in ops]
    if names != (["tensor.empty", "linalg.generic", "arith.constant", "tensor.splat"]
                 + ["tensor.empty", "linalg.generic"] * 5):
        raise ValueError("unexpected source inference batch-normalization decomposition")
    sub, eps, splat, add, rsqrt, normalize, scale, bias = [ops[i] for i in (1, 2, 3, 5, 7, 9, 11, 13)]
    n = "(d0, d1, d2, d3) -> (d0, d1, d2, d3)"
    c = "(d0, d1, d2, d3) -> (d1)"
    v = "(d0) -> (d0)"
    expressions = [(sub, "arith.subf", [n,c,n]), (add, "arith.addf", [v,v,v]),
                   (rsqrt, "math.rsqrt", [v,v]), (normalize, "arith.mulf", [n,c,n]),
                   (scale, "arith.mulf", [n,c,n]), (bias, "arith.addf", [n,c,n])]
    if (not all(_pointwise(*expression) for expression in expressions) or eps.result.type != f32
            or splat.operands[0] is not eps.result or add.inputs[1] is not splat.result
            or rsqrt.inputs[0] is not add.results[0] or tuple(normalize.inputs) != (sub.results[0], rsqrt.results[0])
            or scale.inputs[0] is not normalize.results[0] or bias.inputs[0] is not scale.results[0]):
        raise ValueError("source batch-normalization math, axes or edges differ")
    return [*sub.inputs, add.inputs[0], scale.inputs[1], bias.inputs[1], eps.result]


def lower(source):
    mod = parse_module(source)
    mod.verify()
    block = mod.body.block.first_op.body.block
    source_ops = list(block.ops)
    calls = []
    declarations = {}
    for _, group in groupby(enumerate(source_ops), lambda row: _at(row[1], "prov.region_id")):
        rows = list(group)
        for index, op in rows:
            if op.name != "linalg.matmul":
                continue
            aten = _at(op, "prov.aten")
            if not fp32_matmul(op) or aten not in (CONV, LINEAR) or not _at(op, "prov.fqn"):
                raise ValueError(f"unrecognized contraction at operation {index}")
            calls.append((index, op, list(op.inputs), DEVICE, []))
        ops = [op for _, op in rows]
        if _at(ops[0], "prov.aten") == BN:
            if any(_at(op, "prov.aten") != BN for op in ops):
                raise ValueError("mixed provenance in normalization region")
            inputs = normalization(ops)
            # Keep the captured epsilon constant as a live operand of the external call.
            dead = [op for op in ops[:-1] if op is not inputs[-1].owner]
            if any(use.operation not in ops for op in dead for res in op.results for use in res.uses):
                raise ValueError("a normalization intermediate has an external reader")
            calls.append((rows[-1][0], ops[-1], inputs, HOST_BN, dead))
    replaced = {}
    for index, op, inputs, implementation, dead in calls:
        inputs = [replaced.get(v, v) for v in inputs]
        key = (implementation, _at(op, "prov.aten"), *(v.type for v in inputs), op.results[0].type)
        if key not in declarations:
            symbol = f"host_batch_norm_{len(declarations)}" if implementation == HOST_BN else f"atlas_mxu1_{len(declarations)}"
            decl = FuncOp.external(symbol, [v.type for v in inputs], [op.results[0].type])
            decl.attributes["atlas.implementation"] = StringAttr(implementation)
            decl.attributes["prov.aten"] = op.attributes["prov.aten"]
            mod.body.block.add_op(decl)
            declarations[key] = symbol
        call = CallOp(declarations[key], inputs, [op.results[0].type])
        call.attributes.update(op.attributes)
        call.attributes["atlas.source_index"] = StringAttr(str(index))
        block.insert_op_before(call, op)
        replaced[op.results[0]] = call.results[0]
        op.results[0].replace_all_uses_with(call.results[0])
        block.erase_op(op)
        for inner in reversed(dead):
            block.erase_op(inner)
    mod.verify()
    return module_to_text(mod)


def _tensor(value):
    # Safetensors and broadcast views can be read-only. Torch expects owned, writable storage.
    return torch.from_numpy(np.array(value, copy=True, order="C"))


def execute(text, arguments, device):
    from reference.ref_numerics import quantize
    module = parse_module(text)
    module.verify()
    body, = [op for op in module.body.block.ops if op.body.blocks]
    block = body.body.block
    declarations = {op.sym_name.data: op for op in module.body.block.ops if not op.body.blocks}
    env = {id(arg): value for arg, value in zip(block.args, arguments, strict=True)}
    release = defaultdict(list)
    for key, index in last_uses(block).items():
        release[index].append(key)
    trace, counts = [], Counter()
    for index, op in enumerate(block.ops):
        counts[op.name] += 1
        if op.name == "func.return":
            value, = op.operands
            return np.array(env[id(value)], copy=True), trace, dict(counts)
        if op.name == "func.call":
            symbol = op.callee.root_reference.data
            decl = declarations[symbol]
            implementation = _at(decl, "atlas.implementation")
            if _at(op, "prov.aten") != _at(decl, "prov.aten"):
                raise ValueError(f"callee source operator mismatch at {symbol}")
            site = _at(op, "prov.fqn")
            operands = [env[id(v)] for v in op.operands]
            dispatch = None
            if implementation == HOST_BN and _at(op, "prov.aten") == BN:
                x, mean, var, gain, bias = [_tensor(v) for v in operands[:-1]]
                # Native reference_hw Conv2d returns channels-last NCHW. Its CPU
                # batch-normalization kernel has a distinct floating evaluation order.
                x = x.contiguous(memory_format=torch.channels_last)
                result = torch.nn.functional.batch_norm(x, mean, var, gain, bias, False, 0., float(operands[-1]))
            elif implementation == DEVICE and _at(op, "prov.aten") in (CONV, LINEAR):
                lhs, rhs = operands
                conv = _at(op, "prov.aten") == CONV
                x, weight = (rhs.T, lhs) if conv else (lhs, rhs.T)
                xq, sx = quantize(_tensor(x))
                wq, sw = quantize(_tensor(weight))
                dispatch = len(device.calls)
                result = device.linear(xq, sx, wq, sw, torch.float32, site, "conv2d" if conv else "linear")
                if conv:
                    result = result.T
            else:
                raise ValueError(f"unsupported host/device call {symbol}")
            values = [result.numpy()]
            trace.append({"program_op": index, "source_op": int(_at(op, "atlas.source_index")), "callee": symbol,
                          "implementation": implementation, "site": site, "physical_call": dispatch})
        else:
            values = evaluate_op(op, env)
        for value, result in zip(op.results, values, strict=True):
            env[id(value)] = result
        for key in release.get(index, ()):
            env.pop(key, None)
    raise ValueError("missing forward return")
