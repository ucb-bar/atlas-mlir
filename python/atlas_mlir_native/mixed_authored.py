"""Bind the typed source operations of an authenticated Atlas capture."""

import json

from xdsl.ir import BlockArgument

from .mixed_linalg import LinalgSource
from .source_ops import Atlas, PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp


def _literals(op):
    return {key.removeprefix("m2m.literal."): json.loads(value.data)
            for key, value in op.attributes.items() if key.startswith("m2m.literal.")}


class TypedSource(LinalgSource):
    dialects = (Atlas,)
    device_operations = (QLinearOp.name, QConv2DOp.name, QKMatmulOp.name, PVMatmulOp.name)

    def implementation(self, op, decls):
        if isinstance(op, (QLinearOp, QConv2DOp, QKMatmulOp, PVMatmulOp, QuantizeActOp)):
            return op.name
        if op.name.startswith("atlas."):
            raise ValueError(f"unsupported authored mixed operation {op.name}")
        return super().implementation(op, decls)


class AuthoredSource(TypedSource):
    """Check prepared typed operations against the authenticated export binding."""

    def __init__(self, path, *, arguments, values, receipt):
        super().__init__(path, arguments=arguments, values=values)
        calls = receipt["atlas"]["calls"]
        if len(calls) != len(self.intrinsics):
            raise ValueError("typed Atlas operation count differs from authenticated source")
        # A decomposed host site can emit several operations. Its last result
        # is the captured tensor presented to the authored quantizer.
        host_results = {sites.data[0].data: op.results[0] for op in self.nodes.values()
                        if not op.name.startswith("atlas.") and len(op.results) == 1
                        and (sites := op.attributes.get("prov.original_sites")) is not None
                        and len(sites) == 1}
        producers = {}
        for (_, _, op), call in zip(self.intrinsics.values(), calls, strict=True):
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
                    if expected is None and isinstance(op, QuantizeActOp) and result == 0:
                        expected = host_results.get(node)
                    if value is not expected:
                        raise ValueError("Atlas operand differs from its authenticated producer result")
            producers.update({(call["node_id"], i): value for i, value in enumerate(op.results)})

    def bind(self, region):
        return self._require_deployment

    @staticmethod
    def _require_deployment(args, runtime):
        raise ValueError("execute authored Atlas tile programs through the deployment runtime")
