"""Lower the captured model2MLIR forward to a complete, executable host/device SSA graph."""
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np
import torch
from m2m.ir.text import module_to_text, parse_module
from merlin.compiler.frontend.ir import fp32_matmul
from merlin.verification.reference import evaluate_op, storage_dtype
from .mixed import digest, instruction
from .mixed_product import DeviceContractions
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


def lower(source, *, quantized):
    mod = parse_module(source)
    mod.verify()
    definitions = [op for op in mod.body.block.ops if isinstance(op, FuncOp) and op.body.blocks]
    if len(definitions) != 1 or len(definitions[0].body.blocks) != 1:
        raise ValueError("a mixed phase requires one defined single-block entry point")
    block = definitions[0].body.block
    source_ops = list(block.ops)
    calls = []
    declarations = {}
    for _, group in groupby(enumerate(source_ops), lambda row: _at(row[1], "prov.region_id")):
        rows = list(group)
        for index, op in rows:
            if not quantized or op.name != "linalg.matmul":
                continue
            aten = _at(op, "prov.aten")
            if not fp32_matmul(op):
                continue
            calls.append((index, op, list(op.inputs), DEVICE, []))
        ops = [op for _, op in rows]
        if _at(ops[0], "prov.aten") == BN and quantized:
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
            if "prov.aten" in op.attributes:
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


class Runtime:
    def __init__(self, executor):
        self.device = DeviceContractions(executor)
        self.calls = []
        self.counts = Counter({"func.return": 1})

    def evidence(self):
        return {"calls": self.calls, "counts": dict(self.counts), "physical_contractions": self.device.calls}


class LinalgSource:
    """Bind typed SSA regions to host tensor operations and the OOT contraction ABI."""
    runtime = Runtime

    dialects = ()
    device_operations = (DEVICE,)

    def __init__(self, path, *, arguments=(), values=()):
        self.mlir_sha256 = digest(path)
        module = parse_module(path.read_text(), dialects=self.dialects)
        module.verify()
        functions = list(module.body.block.ops)
        body, = [func for func in functions if isinstance(func, FuncOp) and func.body.blocks]
        block = self.block = body.body.block
        self._decls = {op.sym_name.data: op for op in functions if isinstance(op, FuncOp) and not op.body.blocks}
        self.inputs = [f"arg{i}" for i in range(len(block.args))]
        self.fixture, self.bindings, self.constants = (), {}, {}
        if arguments:
            inputs, fixture = [], []
            for slot, argument, value in zip(self.inputs, arguments, values, strict=True):
                if argument.kind == "input":
                    inputs.append(slot)
                    fixture.append(value)
                else:
                    self.bindings[slot] = argument.name
                    self.constants[slot] = value
            self.inputs, self.fixture = inputs, tuple(fixture)
        self._place()

    def _place(self):
        block = self.block
        self.slots = {f"arg{i}": value for i, value in enumerate(block.args)}
        names = {value: key for key, value in self.slots.items()}
        self.commands, self.nodes, self.intrinsics = [], {}, {}
        indexed = self.bind_source(block)
        covering = {op: tuple(self.covers(op)) for _, op in indexed}
        covered = {inner for inners in covering.values() for inner in inners}
        for index, op in indexed:
            key = f"op{index}"
            if op in covered:
                continue
            bound = self.covered_inputs(op)
            reads = ([names[v] for v in bound] if bound is not None else
                     [names[v] for inner in (*covering[op], op) for v in inner.operands if v.owner not in covered])
            # Linalg regions can capture a tensor used by a nested extract.
            reads.extend(dict.fromkeys(names[v] for inner in op.walk() if inner is not op
                                       for v in inner.operands if v in names and names[v] not in reads))
            if op.name == "func.return":
                self.returns = reads
                break
            writes = [f"{key}_{i}" for i in range(len(op.results))]
            names.update(zip(op.results, writes, strict=True))
            self.slots.update(zip(writes, op.results, strict=True))
            implementation = self.implementation(op, self._decls)
            if implementation:
                self.intrinsics[key] = (implementation, index, op)
            self.nodes[key] = op
            self.commands.append(instruction(key, self.target(op, implementation),
                                            implementation or op.name, reads, writes, intrinsic=bool(implementation)))

    def target(self, op, implementation):
        return "device" if implementation in self.device_operations else "host"

    def bind_source(self, block):
        """Authenticate imported values and retain original command indices."""
        return list(enumerate(block.ops))

    def covers(self, op):
        """Earlier ops whose only use is inside this op's own command, which get no command of their own."""
        return ()

    def covered_inputs(self, op):
        return None

    def implementation(self, op, decls):
        if not isinstance(op, CallOp):
            return None
        decl = decls[op.callee.root_reference.data]
        implementation = _at(decl, "atlas.implementation")
        if implementation not in (HOST_BN, DEVICE) or _at(op, "prov.aten") != _at(decl, "prov.aten"):
            raise ValueError(f"unsupported or inconsistent external call {op.callee}")
        return implementation

    def frame(self, inputs):
        frame = {}
        arguments = self.constants | dict(zip(self.inputs, inputs, strict=True))
        for name, value in arguments.items():
            kind = self.slots[name].type
            array = np.asarray(value)
            expected_shape = kind.get_shape() if hasattr(kind, "get_shape") else ()
            element = str(getattr(kind, "element_type", kind))
            if array.shape != expected_shape or array.dtype != storage_dtype(element):
                raise ValueError(f"source ABI mismatch at {name}: expected {kind}, got {array.shape} {array.dtype}")
            frame[name] = array
        return frame

    def finish(self, frame):
        values = tuple(np.array(frame[key], copy=True) for key in self.returns)
        return values[0] if len(values) == 1 else values

    def bind(self, region):
        keys = region["operations"]
        inputs = [id(self.slots[key]) for key in region["inputs"]]
        outputs = [id(self.slots[key]) for key in region["outputs"]]
        if len(keys) == 1 and keys[0] in self.intrinsics:
            implementation, index, op = self.intrinsics[keys[0]]
            positions = [inputs.index(id(v)) for v in op.operands]
            def invoke(args, runtime):
                operands = [args[pos] for pos in positions]
                site = _at(op, "prov.fqn") or keys[0]
                if implementation == HOST_BN:
                    x, mean, var, gain, bias = [_tensor(v) for v in operands[:-1]]
                    x = x.contiguous(memory_format=torch.channels_last)
                    result = torch.nn.functional.batch_norm(x, mean, var, gain, bias, False, 0., float(operands[-1]))
                    dispatch = None
                else:
                    from reference.ref_numerics import quantize
                    a, b = operands
                    conv = _at(op, "prov.aten") == CONV
                    x, w = (b.T, a) if conv else (a, b.T)
                    xq, sx = quantize(_tensor(x))
                    wq, sw = quantize(_tensor(w))
                    dispatch = len(runtime.device.calls)
                    result = runtime.device.linear(xq, sx, wq, sw, torch.float32, site, "conv2d" if conv else "linear")
                    if conv:
                        result = result.T
                runtime.counts[op.name] += 1
                runtime.calls.append({"program_op": index, "source_op": int(_at(op, "atlas.source_index")),
                                      "callee": op.callee.root_reference.data, "implementation": implementation,
                                      "site": site, "physical_call": dispatch})
                return (result.numpy(),) if outputs else ()
            return invoke
        ops = [self.nodes[key] for key in keys]
        last_use = {id(v): i for i, root in enumerate(ops) for op in root.walk()
                    for v in (*op.operands, *op.results)}
        free = defaultdict(list)
        for value, i in last_use.items():
            if value not in outputs:
                free[i].append(value)
        counts = Counter(op.name for op in ops)
        def host(args, runtime):
            state = dict(zip(inputs, args, strict=True))
            for i, op in enumerate(ops):
                values = evaluate_op(op, state)
                state.update(zip((id(v) for v in op.results), values, strict=True))
                for v in free[i]:
                    state.pop(v, None)
            runtime.counts.update(counts)
            return tuple(state[v] for v in outputs)
        return host
