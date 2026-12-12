"""Bind same-order tensor views to the original bare-pointer storage."""

from dataclasses import replace
from math import prod

from xdsl.dialects.builtin import NoneAttr, TensorType
from xdsl.dialects.tensor import CollapseShapeOp, ExpandShapeOp, ExtractSliceOp


IMPLEMENTATION = "atlas.dense_alias"


def _axis(axis, rank):
    if type(axis) is not int or not -rank <= axis < rank:
        raise ValueError("view axis is outside its static rank")
    return axis % rank


def saved_sites(saved, nodes):
    from torch import Tensor, bfloat16, float32, int64
    from torch.fx import Node

    inputs = {spec.arg.name for spec in saved.graph_signature.input_specs
              if spec.kind.name in ("USER_INPUT", "PARAMETER", "BUFFER", "CONSTANT_TENSOR")}
    sites = {}
    for node in nodes:
        target = str(node.target)
        if node.op != "call_function" or target not in (
                "aten.unsqueeze.default", "aten.slice.Tensor", "aten.flatten.using_ints"):
            continue
        source, *args = node.args
        data, result = source.meta.get("val"), node.meta.get("val")
        if (not isinstance(data, Tensor) or not isinstance(result, Tensor)
                or data.dtype not in (bfloat16, float32, int64) or data.dtype != result.dtype
                or data.device.type != "cpu" or result.device.type != "cpu"
                or not data.is_contiguous() or not result.is_contiguous()):
            continue
        before, after = tuple(data.shape), tuple(result.shape)
        if (not before or not after or any(type(size) is not int or size <= 0 for size in (*before, *after))
                or prod(before) != prod(after)):
            continue
        captured = source.name in inputs
        schema = getattr(source.target, "_schema", None)
        materialized = (source.op == "call_function" and schema is not None and len(schema.returns) == 1
                        and schema.returns[0].alias_info is None and not schema.is_mutable)
        if (str(source.target) in ("aten.to.dtype", "aten._to_copy.default")
                and source.args and isinstance(source.args[0], Node)):
            original = source.args[0].meta.get("val")
            materialized = isinstance(original, Tensor) and source.args[0].name in inputs
        try:
            if target == "aten.unsqueeze.default":
                if node.kwargs or len(args) != 1 or not (captured or materialized and data.dtype != int64):
                    continue
                axis = _axis(args[0], len(before) + 1)
                expected = (*before[:axis], 1, *before[axis:])
            elif target == "aten.slice.Tensor":
                if not captured or node.kwargs or not 1 <= len(args) <= 4:
                    continue
                defaults = (0, None, None, 1)
                axis, start, end, step = (*args, *defaults[len(args):])
                axis = _axis(axis, len(before))
                if step != 1 or slice(start, end, step).indices(before[axis]) != (0, before[axis], 1):
                    continue
                expected = before
            else:
                if not (captured or materialized) or node.kwargs or len(args) > 2:
                    continue
                first = _axis(args[0] if args else 0, len(before))
                last = _axis(args[1] if len(args) > 1 else -1, len(before))
                if first >= last:
                    continue
                expected = (*before[:first], prod(before[first:last + 1]), *before[last + 1:])
        except (TypeError, ValueError):
            continue
        if after == expected:
            sites[node.name] = dict(target=target, operand=source.name, before=before, after=after,
                                    dtype=str(data.dtype).removeprefix("torch."))
    return sites


def _ordered_reshape(op):
    before, after = (value.type.get_shape() for value in (*op.operands, *op.results))
    large, small = (after, before) if isinstance(op, ExpandShapeOp) else (before, after)
    groups = tuple(tuple(index.value.data for index in group) for group in op.reassociation)
    return (len(groups) == len(small)
            and tuple(index for group in groups for index in group) == tuple(range(len(large)))
            and all(group and prod(large[index] for index in group) == size
                    for group, size in zip(groups, small, strict=True))
            and (not isinstance(op, ExpandShapeOp) or tuple(op.static_output_shape.get_values()) == after))


def match(op, site, binding, source_results):
    if not isinstance(op, (CollapseShapeOp, ExpandShapeOp, ExtractSliceOp)) or len(op.operands) != 1:
        return None
    live = op.results[0]
    if live is not source_results.get((site, 0)):
        return None
    source = op.operands[0]
    covered = ()
    values = [source, live]
    if isinstance(op, ExpandShapeOp) and isinstance(source.owner, CollapseShapeOp):
        collapse = source.owner
        if (source.has_one_use() and len(collapse.operands) == 1
                and collapse.attributes.get("prov.original_sites") == op.attributes.get("prov.original_sites")):
            source = collapse.operands[0]
            covered = (collapse,)
            values.append(source)
    if source is not source_results.get((binding["operand"], 0)):
        return None
    ty = {"bfloat16": "bf16", "float32": "f32", "int64": "i64"}[binding["dtype"]]
    if any(not isinstance(v.type, TensorType) or not isinstance(v.type.encoding, NoneAttr)
           or str(v.type.element_type) != ty for v in values):
        return None
    before, after = source.type.get_shape(), live.type.get_shape()
    if before != tuple(binding["before"]) or after != tuple(binding["after"]) or prod(before) != prod(after):
        return None
    if isinstance(op, ExtractSliceOp):
        if (before != after or tuple(op.static_offsets.get_values()) != (0,) * len(before)
                or tuple(op.static_sizes.get_values()) != before
                or tuple(op.static_strides.get_values()) != (1,) * len(before)):
            return None
    elif not all(_ordered_reshape(reshape) for reshape in (*covered, op)):
        return None
    return source, covered


def bind_driver(graph, returns, inputs, types, entries, aliases):
    """Project view edges onto their source before Merlin computes scratch lifetimes."""
    from merlin.runtime import link_regions

    if not aliases:
        return graph, returns, entries

    def storage(slot):
        while slot in aliases:
            slot = aliases[slot]
        return slot

    regions, physical_entries = [], []
    for step, (entry, native) in zip(graph.steps, entries, strict=True):
        if any(slot in aliases for slot in step.outputs):
            if len(step.outputs) != 1 or len(step.inputs) != 1 or aliases[step.outputs[0]] != step.inputs[0]:
                raise ValueError("dense view must have a single ordered source and result")
            continue
        reads = tuple(storage(slot) for slot in step.inputs)
        if native is not None and reads != step.inputs:
            pairs = zip((*step.inputs, *step.outputs), (*reads, *step.outputs), native, strict=True)
            signature = []
            for index, (logical, physical, param) in enumerate(pairs):
                src, dst = types[logical], types[physical]
                if ((param.element, param.shape, param.output) !=
                        (src.element, src.shape, index >= len(reads))
                        or (src.element, src.nbytes) != (dst.element, dst.nbytes)):
                    raise ValueError("dense view differs from the native reader's bare-pointer ABI")
                signature.append(replace(param, shape=dst.shape))
            native = tuple(signature)
        regions.append(dict(target=step.target, operations=[entry], inputs=reads, outputs=step.outputs))
        physical_entries.append((entry, native))
    bound_returns = tuple(storage(slot) for slot in returns)
    existing = getattr(graph, "aliases", {})
    return link_regions(regions, bound_returns, lambda _: None, inputs=inputs,
                        **({"aliases": existing} if existing else {})), bound_returns, physical_entries
