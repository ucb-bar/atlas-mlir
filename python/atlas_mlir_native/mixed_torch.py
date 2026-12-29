"""Lower exact PyTorch host regions and typed MLIR native operations to the mixed executable."""
from collections import Counter
import json
from operator import attrgetter

import torch
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import map_arg

from .mixed import digest, instruction
from .native_fx import DEVICE_OPS, NativeKernels, _tensor_type, load_phase, load_plan


class Runtime:
    def __init__(self, executor):
        self.kernels = NativeKernels(executor)
        self.device, self.host, self.native = [], Counter(), 0

    def evidence(self):
        return {"device": self.device, "host": dict(self.host), "verified_mlir_operations": self.native}


class TorchSource:
    runtime = Runtime

    def __init__(self, source, manifest):
        native = manifest["format"] == "native"
        if native:
            ep, self.fixture = load_phase(source, manifest["bundle_sha256"], manifest["policy_sha256"])
            plan, self.mlir_sha256 = load_plan(source, source_nodes=True)
        else:
            from m2m.ir.text import parse_module
            path = source / "model.mlir"
            self.mlir_sha256 = digest(path)
            receipt = json.loads((source / "receipt.json").read_text())
            if receipt["pt2_sha256"] != digest(source / "model.pt2") or receipt["mlir_sha256"] != self.mlir_sha256:
                raise ValueError("host phase inputs differ from their source receipt")
            module = parse_module(path.read_text())
            module.verify()
            if any(op.name.startswith("atlas.") for op in module.walk()):
                raise ValueError("unbound target operation in host-only source")
            ep, self.fixture, plan = torch.export.load(source / "model.pt2"), (), []
        self.module = ep.module()
        self.nodes = {node.name: node for node in self.module.graph.nodes}
        self.inputs, self.bindings, self.commands = [], {}, []
        self.plan = {row["node"]: row for row in plan}
        native_nodes = []
        for node in self.nodes.values():
            if node.op == "placeholder":
                self.inputs.append(node.name)
            elif node.op == "get_attr":
                self.bindings[node.name] = node.target
            elif node.op == "call_module":
                from torch.export._unlift import GuardsFn
                guard = self.module.get_submodule(str(node.target))
                if not isinstance(guard, GuardsFn):
                    raise ValueError(f"unsupported nested source module at {node.name}")
                self.commands.append(instruction(node.name, "host", "torch.export.input_guards",
                                     [arg.name for arg in node.all_input_nodes], [node.name]))
            elif node.op == "call_function":
                operation = str(node.target)
                is_native = operation.startswith("atlas.")
                if is_native:
                    if node.name not in self.plan or self.plan[node.name]["operator"] != operation:
                        raise ValueError(f"missing typed source identity at {node.name}")
                    native_nodes.append(node.name)
                    if operation not in DEVICE_OPS and operation != "atlas.quantize_act.default":
                        raise ValueError(f"unsupported native operation {operation}")
                target = "device" if is_native and operation in DEVICE_OPS else "host"
                self.commands.append(instruction(node.name, target, operation,
                                     [arg.name for arg in node.all_input_nodes], [node.name], intrinsic=is_native))
            elif node.op == "output":
                self.return_tree = node.args[0]
                self.returns = [a.name for a in node.all_input_nodes]
            else:
                raise ValueError(f"unsupported source call convention {node.op} at {node.name}")
        if native_nodes != list(self.plan):
            raise ValueError("native MLIR operation order differs from its source")
        self.constants = {key: attrgetter(path)(self.module) for key, path in self.bindings.items()}

    def frame(self, inputs):
        values = self.module.graph.process_inputs(*inputs)
        return self.constants | dict(zip(self.inputs, values, strict=True))

    def finish(self, frame):
        tree = map_arg(self.return_tree, lambda node: frame[node.name])
        return self.module.graph.process_outputs(tree)

    def bind(self, region):
        nodes = [self.nodes[key] for key in region["operations"]]
        ins = [self.nodes[key] for key in region["inputs"]]
        if len(nodes) == 1 and nodes[0].name in self.plan:
            return self._native_call(nodes[0], ins, bool(region["outputs"]), region["target"])
        graph = Graph()
        env = {node: graph.placeholder(node.name) for node in ins}
        for node in nodes:
            env[node] = graph.node_copy(node, lambda value: env[value])
        graph.output(tuple(env[self.nodes[key]] for key in region["outputs"]))
        execute = GraphModule(self.module, graph)
        ops = Counter(str(node.target) for node in nodes)

        def host(args, runtime):
            runtime.host.update(ops)
            return execute(*args)
        return host

    def _native_call(self, node, inputs, live, target):
        spec = self.plan[node.name]
        formals = node.target._schema.arguments
        values = list(node.args)
        for arg in formals[len(values):]:
            values.append(node.kwargs[arg.name] if arg.name in node.kwargs else arg.default_value)
        tensor_positions = [i for i, value in enumerate(values) if isinstance(value, Node)]
        slots = [inputs.index(values[i]) for i in tensor_positions]
        literals = {arg.name: value for arg, value in zip(formals, values, strict=True) if not isinstance(value, Node)}
        if literals != spec['literals']:
            raise ValueError(f"native literals differ from linked MLIR at {node.name}")
        operation = spec["operator"]
        methods = {'atlas.qlinear.default': '_linear', 'atlas.qconv2d.default': '_convolution',
                   'atlas.qk_matmul.default': '_attention', 'atlas.pv_matmul.default': '_attention'}
        device_method = methods[operation] if target == "device" else None

        def invoke(args, runtime):
            actual = list(values)
            tensors = [args[i] for i in slots]
            if [_tensor_type(t) for t in tensors] != spec["operands"]:
                raise ValueError(f"native operand types differ from MLIR at {node.name}")
            for i, t in zip(tensor_positions, tensors, strict=True):
                actual[i] = t
            if device_method:
                result = getattr(runtime.kernels, device_method)(*actual)
                runtime.device.append({'node': node.name, 'operation': operation, 'lhs': list(actual[0].shape),
                                       'rhs_physical': list(actual[2].shape), 'result': list(result.shape)})
            else:
                result = node.target(*actual)
                runtime.host[operation] += 1
            returns = result if isinstance(result, tuple) else (result,)
            if [_tensor_type(v) for v in returns] != spec["results"]:
                raise ValueError(f"native result types differ from MLIR at {node.name}")
            runtime.native += 1
            return (result,) if live else ()
        return invoke
