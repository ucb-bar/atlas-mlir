"""Bind the typed source operations of an authenticated Atlas capture."""

import json

from xdsl.dialects.builtin import TensorType
from xdsl.ir import BlockArgument

from .families import DEVICE_OPS, VPU_SOURCES, arity, family, source_family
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
            or len(inputs) != arity(row.sequence) or any(v.type != result for v in inputs)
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


class TypedSource(LinalgSource):
    dialects = (Atlas,)
    device_operations = (*DEVICE_OPS, *VPU_SOURCES)

    def covers(self, op):
        match = vpu_match(op)
        return () if match is None else (*match[1][:-1], *(generic.outputs[0].owner for generic in match[1]))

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
        super().__init__(path, arguments=arguments, values=values)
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

    def bind(self, region):
        return self._require_deployment

    @staticmethod
    def _require_deployment(args, runtime):
        raise ValueError("execute authored Atlas tile programs through the deployment runtime")
