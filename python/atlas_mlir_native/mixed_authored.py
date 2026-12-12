"""Bind the typed source operations of an authenticated Atlas capture."""

import json
from math import prod

from xdsl.dialects.builtin import TensorType
from xdsl.ir import Block, BlockArgument

from .authored_quantize import plan_for
from .families import DEVICE_OPS, VPU_SOURCES, bind_norm, family, source_family
from .mixed_linalg import LinalgSource, _at
from .source_ops import Atlas


def _literals(op):
    return {key.removeprefix("m2m.literal."): json.loads(value.data)
            for key, value in op.attributes.items() if key.startswith("m2m.literal.")}


def _stage(op, body, site, shape):
    """One parallel linalg.generic over identity maps on a fresh tensor.empty, tagged SITE, with BODY ops."""
    if (op.name != "linalg.generic" or len(op.outputs) != 1 or len(op.results) != 1
            or not isinstance(op.results[0].type, TensorType)):
        return False
    block = op.body.block
    ops = tuple(block.ops)
    if tuple(inner.name for inner in ops) != body:
        return False
    if len(op.inputs) == 2:
        if len(ops) != 2:
            return False
        compute, terminator = ops
        if (tuple(compute.operands) != tuple(block.args[:2])
                or len(compute.results) != 1
                or tuple(terminator.operands) != tuple(compute.results)):
            return False
    dims = "(" + ", ".join(f"d{i}" for i in range(len(shape))) + ")"
    return (getattr(op.outputs[0].owner, "name", None) == "tensor.empty" and op.outputs[0].has_one_use()
            and op.attributes.get("prov.original_sites") == site
            and op.results[0].type.get_shape() == shape
            and {str(m.data) for m in op.indexing_maps} == {f"{dims} -> {dims}"}
            and all(it.data.value == "parallel" for it in op.iterator_types))


def vpu_match(op):
    """(row, chain) for a standalone BF16 element-wise source op ending at OP (docs/design.md, Who decides what), or None."""
    row = source_family(_at(op, "prov.aten"))
    site = op.attributes.get("prov.original_sites")
    if row is None or not row.lowered or op.name != "linalg.generic" or site is None or len(site) != 1:
        return None
    chain = [op]
    while len(chain) < len(row.lowered):
        producer = chain[0].inputs[0].owner if len(chain[0].inputs) == 1 else None
        if getattr(producer, "name", None) != "linalg.generic" or not producer.results[0].has_one_use():
            return None
        chain.insert(0, producer)
    result = op.results[0].type
    if not isinstance(result, TensorType) or str(result.element_type) != "bf16":
        return None
    shape = result.get_shape()
    inputs = chain[0].inputs
    if (len(set(inputs)) != len(inputs)
            or len(inputs) != len(row.inputs) or any(v.type != result for v in inputs)
            or any(_at(generic, "prov.aten") != row.source or not _stage(generic, body, site, shape)
                   for generic, body in zip(chain, row.lowered, strict=True))):
        return None
    for value in inputs:
        producer = family(getattr(value.owner, "name", None))
        if ((producer is not None and producer.placement == "device")
                or getattr(value.owner, "attributes", {}).get("prov.original_sites") == site):
            return None
    return row, chain


def vpu_row(op):
    match = vpu_match(op)
    return match and match[0]


def _staged_bounds(row, members, root, literal):
    from m2m.ir.cpu_reduction import default_x86_bf16_layer_norm
    from m2m.ir.decompositions import build_layer_norm_body
    from .softmax_source import softmax_templates
    from .authored_rmsnorm import rms_norm_body

    shape = root[0].type.get_shape()
    if not shape or any(size <= 0 for size in shape):
        return None
    args = Block(arg_types=[value.type for value in root]).args
    if row.name == "softmax":
        marked = [member for member in members if _at(member, "prov.atlas_precision") == "chip_bf16"]
        if len(marked) != 1 or len(args) != 1:
            return None
        axis = int(_at(marked[0], "prov.atlas_axis") or "-1")
        if not 0 <= axis < len(shape) or shape[axis] > 1024:
            return None
        templates = softmax_templates(args[0], axis)
        return row, args, templates, shape[axis], prod(shape[axis + 1:])
    if not literal or not literal["primary_only"]:
        return None
    suffix = tuple(literal["shape"])
    limit = 2048 if row.name == "rms_norm" else 1024
    if not suffix or shape[-len(suffix):] != suffix or prod(suffix) > limit:
        return None
    names = ("x", *({"weight": "w", "bias": "b"}[name] for name in literal["affine"]))
    if len(args) != len(names) or any(value.type.get_shape() != suffix for value in root[1:]):
        return None
    epsilon = literal["epsilon"]
    try:
        row = bind_norm(row, epsilon, literal["affine"])
    except ValueError:
        return None
    if row.inputs != names:
        return None
    operands = dict(zip(names, args, strict=True))
    x, w, b = operands["x"], operands.get("w"), operands.get("b")
    if row.name == "rms_norm":
        templates = [rms_norm_body(x, w, suffix, epsilon)]
        if len(suffix) == 1 and suffix[0] >= 8:
            templates.append(rms_norm_body(x, w, suffix, epsilon, inner_sum=True))
    else:
        templates = [build_layer_norm_body(x, w, b, eps=epsilon, k=len(suffix))]
        if len(suffix) == 1 and str(x.type.element_type) == "bf16":
            templates.append(default_x86_bf16_layer_norm(x, w, b, epsilon))
    return row, args, templates, prod(suffix), 1


def staged_match(op, precision, literals):
    from .authored_capture import _matches_computation

    if precision != "chip_bf16":
        return None
    site = op.attributes.get("prov.original_sites")
    if site is None or len(site) != 1 or len(op.results) != 1:
        return None
    literal = literals.get(site.data[0].data)
    fused_rms = literal and literal["target"] == "aten.rms_norm.default"
    target = literal["target"] if fused_rms else _at(op, "prov.aten")
    row = source_family(target)
    if row is None or row.plan != "staged_row":
        return None
    if op.next_op is not None and op.next_op.attributes.get("prov.original_sites") == site:
        return None
    members = [op]
    previous = op.prev_op
    while (previous is not None and previous.attributes.get("prov.original_sites") == site
           and (fused_rms or _at(previous, "prov.aten") == target)):
        members.append(previous)
        previous = previous.prev_op
    members.reverse()
    internal = {nested for member in members for nested in member.walk()}
    if any(use.operation not in internal for member in members[:-1]
           for result in member.results for use in result.uses):
        return None
    root = list(dict.fromkeys(value for member in members for nested in member.walk()
                              for value in nested.operands if isinstance(value.type, TensorType)
                              and value.owner not in internal))
    if not root or any(str(value.type.element_type) not in {"bf16", "f32"} for value in root):
        return None
    bounds = _staged_bounds(row, members, root, literal)
    if bounds is None:
        return None
    row, args, templates, width, stride = bounds
    for template in templates:
        if (template is not None and template[1].type == op.results[0].type
                and _matches_computation(members, template[0], root, args)):
            return row, members, root, width, stride
    return None


class TypedSource(LinalgSource):
    dialects = (Atlas,)
    device_operations = (*DEVICE_OPS, *VPU_SOURCES)

    def target(self, op, implementation):
        row = family(implementation)
        if row is not None and row.kwargs:
            literals = _literals(op)
            if any(literals.get(name, default) != expected for name, expected, default in row.kwargs):
                return "host"
            if row.name == "quantize_act":
                plan = plan_for(op, literals)
                if plan is None or not plan.batches():
                    return "host"
        return super().target(op, implementation)

    def covers(self, op):
        match = vpu_match(op)
        if match is None:
            return ()
        chain = match[1]
        return (*chain[:-1], *(generic.outputs[0].owner for generic in chain))

    def implementation(self, op, decls):
        if family(op.name) is not None:
            return op.name
        if op.name.startswith("atlas."):
            raise ValueError(f"unsupported authored mixed operation {op.name}")
        if (row := vpu_row(op)) is not None:
            return row.source
        return super().implementation(op, decls)


class AuthoredSource(TypedSource):
    """Check prepared typed operations against the authenticated export binding."""

    def __init__(self, path, *, arguments, values, receipt):
        self.reduction_precision = receipt["atlas"].get("reduction_precision")
        self.norm_literals = receipt["atlas"].get("norm_literals", {})
        self.staged = {}
        super().__init__(path, arguments=arguments, values=values)
        self.quantizer_reference_sites = receipt["atlas"].get("quantizer_reference_sites", {})
        calls = receipt["atlas"]["calls"]
        typed = [entry for entry in self.intrinsics.values() if family(entry[0]) is not None]
        if len(calls) != len(typed):
            raise ValueError("typed Atlas operation count differs from authenticated source")
        producers = {}
        block = self.block
        for op, results in [(block.parent_op(), block.args),
                            *((op, op.results) for op in self.nodes.values())]:
            for binding in op.attributes.get("prov.source_results", ()):
                fields = binding.data
                key = (fields["site"].data, fields["index"].value.data)
                position = fields["position"].value.data
                if key in producers or not 0 <= position < len(results):
                    raise ValueError("ambiguous or invalid imported source result")
                producers[key] = results[position]
        for (_, _, op), call in zip(typed, calls, strict=True):
            if (f"{op.name}.default" != call["target"]
                    or op.attributes["m2m.schema"].data != call["schema"]
                    or [site.data for site in op.attributes["prov.original_sites"]] != [call["node_id"]]
                    or _literals(op) != call["literals"]):
                raise ValueError("typed Atlas operation differs from authenticated source")
            for value, operand in zip(op.operands, call["operands"], strict=True):
                if operand["input_index"] is not None:
                    # Capture can reorder lifted state. Verify the admitted
                    # argument identity instead of its index in the saved FX.
                    if not isinstance(value, BlockArgument):
                        raise ValueError("Atlas operand must be an authenticated argument")
                    argument = arguments[value.index]
                    if argument.name != operand["node_id"] or argument.target != operand["buffer"]:
                        raise ValueError("Atlas operand differs from its authenticated argument")
                else:
                    node, result = operand["node_id"], operand["result_index"]
                    expected = producers.get((node, result))
                    if value is not expected:
                        raise ValueError("Atlas operand differs from its authenticated producer result")
            producers.update({(call["node_id"], i): value for i, value in enumerate(op.results)})

    def covers(self, op):
        if (match := staged_match(op, self.reduction_precision, self.norm_literals)) is not None:
            self.staged[op] = match
            return match[1][:-1]
        return super().covers(op)

    def covered_inputs(self, op):
        return self.staged[op][2] if op in self.staged else None

    def implementation(self, op, decls):
        return self.staged[op][0].source if op in self.staged else super().implementation(op, decls)

    def bind(self, region):
        return self._require_deployment

    @staticmethod
    def _require_deployment(args, runtime):
        raise ValueError("execute authored Atlas tile programs through the deployment runtime")
