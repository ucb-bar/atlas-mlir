"""Host quantizer reuse on the authenticated SSA graph.

Uses Merlin provenance-aware CSE (177c520dc), private quantizer-input layout
folding (Atlas 19467b7), and a bounded dense repetition proof (Merlin 719dbbd04).
"""
from dataclasses import dataclass
from math import prod

from merlin.compiler.normalize.cse import common_pure_operations
from merlin.compiler.schedule.dense_reads import repeated_dense_read_period
from merlin.runtime import assemble_regions, link_regions
from xdsl.dialects.builtin import NoneAttr
from xdsl.ir.affine import AffineMap

from .mixed_authored import _literals
from .source_ops import PVMatmulOp, QKMatmulOp, QuantizeActOp


def _quantizer_contract(op):
    attrs = _literals(op)
    mode, reduction, rule, code = (attrs.get(key) for key in ("mode", "reduce", "rule", "code_dtype"))
    dtype, shape = str(op.input.type.element_type), list(op.input.type.get_shape())
    exponent = attrs.get("static_exp")
    if (rule, code) != ("ref", "uint8") or dtype != "bf16" or any(size <= 0 for size in shape):
        raise ValueError("the Atlas host pack requires nonempty BF16 reference FP8 operands")
    if mode == "static" and reduction == "tensor" and type(exponent) is int and -127 <= exponent <= 127:
        exponent_shape, groups = [], 1
    elif mode == "dynamic" and exponent is None and reduction in ("tensor", "head"):
        if reduction == "head" and len(shape) < 2:
            raise ValueError("head-wise quantization requires matrix dimensions")
        exponent_shape = shape[:-2] + [1, 1] if reduction == "head" else []
        groups = prod(exponent_shape)
    else:
        raise ValueError("unsupported Atlas host quantization granularity")
    if str(op.exponent.type.element_type) != "i32" or list(op.exponent.type.get_shape()) != exponent_shape:
        raise ValueError("quantizer exponent shape disagrees with its reduction")
    return exponent, groups


def _shared_kv_repeat(op):
    """Prove consecutive RHS matrices are identical from the typed broadcast."""
    value = op.rhs_codes
    owner = value.owner
    if getattr(owner, "name", None) == "linalg.transpose":
        if tuple(owner.permutation.get_values()) != (0, 1, 3, 2) or not _yields_first_input(owner):
            return 1
        value = owner.inputs[0]
    quantizer = value.owner
    if (not isinstance(quantizer, QuantizeActOp) or value is not quantizer.codes
            or op.rhs_exp is not quantizer.exponent):
        return 1
    match = _repeated_heads(quantizer)
    return match[0] if match else 1


def _repeated_heads(quantizer):
    if _literals(quantizer).get("reduce") != "head":
        return None
    # The host reference quantizer is deterministic and reduces each head independently.
    _quantizer_contract(quantizer)
    expand = quantizer.input.owner
    if getattr(expand, "name", None) != "tensor.expand_shape":
        return None
    collapse = expand.src.owner
    if getattr(collapse, "name", None) != "tensor.collapse_shape" or len(expand.src.type.get_shape()) != 1:
        return None
    broadcast = collapse.src.owner
    if getattr(broadcast, "name", None) != "linalg.generic" or not _yields_first_input(broadcast):
        return None
    shape = collapse.src.type.get_shape()
    if len(shape) != 5:
        return None
    batch, kv_heads, repeat, rows, cols = shape
    operand = broadcast.inputs[0].type
    if (expand.result.type.get_shape() != (batch, kv_heads * repeat, rows, cols)
            or not all(isinstance(v.type.encoding, NoneAttr) for v in
                       (broadcast.inputs[0], collapse.src, collapse.result, expand.result, quantizer.codes, quantizer.exponent))
            or any(it.data.value != "parallel" for it in broadcast.iterator_types)):
        return None
    maps = tuple(a.data for a in broadcast.indexing_maps)
    if len(maps) != 2 or maps[1] != AffineMap.identity(5):
        return None
    # Each (batch, KV head) must contain complete identical matrices, including
    # the common export form that omits a unit repeat dimension in the input.
    period = repeated_dense_read_period(operand.get_shape(), shape, maps[0], group_rank=2)
    if period != rows * cols:
        return None
    return repeat, broadcast, collapse, expand


def _yields_first_input(op):
    block = op.body.block
    return (len(op.inputs) == len(op.outputs) == len(op.results) == 1
            and len(block.ops) == 1 and block.last_op.name == "linalg.yield"
            and tuple(block.last_op.operands) == (block.args[0],))


@dataclass(frozen=True)
class FoldedHeads:
    repeat: int
    source_slot: str
    codes_slot: str
    transpose: bool


def _private_code_transpose(quantizer):
    if quantizer.codes.has_one_use():
        user = next(iter(quantizer.codes.uses)).operation
        if (user.name == "linalg.transpose" and _yields_first_input(user)
                and user.inputs[0] is quantizer.codes and tuple(user.permutation.get_values()) == (0, 1, 3, 2)
                and isinstance(user.results[0].type.encoding, NoneAttr)):
            return user
    return None


def private_rhs_consumer(codes, exponent):
    """Both physical slots must be private to the same attention RHS."""
    if not codes.has_one_use() or not exponent.has_one_use():
        return None
    user = next(iter(codes.uses)).operation
    if isinstance(user, (QKMatmulOp, PVMatmulOp)) and user.rhs_codes is codes and user.rhs_exp is exponent:
        return user
    return None


def deployment_quantizers(mixed, inputs):
    """Select physical slots while keeping source regions and public outputs typed."""
    adapter = mixed.adapter
    quantizers = [op for op in adapter.nodes.values() if isinstance(op, QuantizeActOp)]
    duplicates = dict(common_pure_operations(quantizers, location_attributes=("m2m.fx_node", "m2m.source_fx_node")))
    names = {value: key for key, value in adapter.slots.items()}
    aliases = {names[result]: names[first] for op, kept in duplicates.items()
               for result, first in zip(op.results, kept.results, strict=True)}

    folded, omit = {}, set()
    for op in quantizers:
        match = _repeated_heads(op)
        if not match:
            continue
        repeat, broadcast, collapse, expand = match
        if not all(value.has_one_use() for value in (broadcast.results[0], collapse.result, expand.result)):
            continue
        transpose = _private_code_transpose(op)
        code = transpose.results[0] if transpose else op.codes
        folded[op] = FoldedHeads(repeat, names[broadcast.inputs[0]], names[code], transpose is not None)
        omit.update((broadcast, collapse, expand))
        for layout in (broadcast, transpose):
            if layout is None:
                continue
            omit.add(layout)
            destination = layout.outputs[0]
            if getattr(destination.owner, "name", None) == "tensor.empty" and destination.has_one_use():
                omit.add(destination.owner)

    commands = []
    for command in adapter.commands:
        op = adapter.nodes[command["key"]]
        if op in omit:
            continue
        if op in folded:
            layout = folded[op]
            command = dict(command, reads=[layout.source_slot], writes=[layout.codes_slot, names[op.exponent]])
        commands.append(command)
    logical = assemble_regions(commands, adapter.returns, inputs=inputs)
    regions, physical = [], []
    for region in logical:
        keys = region["operations"]
        if len(keys) == 1 and adapter.nodes[keys[0]] in duplicates:
            continue
        if len(keys) == 1 and isinstance(op := adapter.nodes[keys[0]], QuantizeActOp):
            # The callback produces both projections even if a consumer reads only one.
            codes = folded[op].codes_slot if op in folded else names[op.codes]
            region = dict(region, outputs=[codes, names[op.exponent]])
        regions.append(region)
        physical.append(dict(region, inputs=[aliases.get(slot, slot) for slot in region["inputs"]]))
    returns = [aliases.get(slot, slot) for slot in adapter.returns]
    graph = link_regions(physical, returns, lambda _: None, inputs=inputs)
    stats = dict(source_quantizers=len(quantizers), reused_calls=len(duplicates),
                 reused_elements=sum(prod(op.input.type.get_shape()) for op in duplicates))
    return regions, graph, returns, folded, stats
