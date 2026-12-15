"""Bind the typed source operations of an authenticated Atlas capture."""

from hashlib import sha256
import json
from functools import cached_property
from math import prod
import struct

import numpy as np
from xdsl.dialects.arith import ConstantOp, FastMathFlagsAttr
from xdsl.dialects.builtin import FloatAttr, NoneAttr, TensorType, bf16, f32, i64
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.dialects.tensor import CollapseShapeOp, EmptyOp, ExpandShapeOp, SplatOp
from xdsl.ir import Block, BlockArgument
from xdsl.ir.affine import AffineExpr, AffineMap

from .authored_gather import gather_phase, match_gather
from .authored_quantize import plan_for
from .authored_rotary import match_rotary, match_split
from . import dense_alias
from .exact_float_device import MAX_SOURCE_ELEMENTS
from .families import (
    DEVICE_OPS, FP32_INTEGRAL_EXP2, FP32_MUL_ONE, FP32_ROTARY, INTEGER_CASTS, LAYOUT_SOURCES, QK_SCALE, VPU_SOURCES, bf16_literal_word, bind_norm, family, source_families, source_family, standalone_operand_maps,
    vpu_implementation,
)
from .mixed_linalg import LinalgSource, _at
from .source_ops import Atlas, QKMatmulOp


def _literals(op):
    return {key.removeprefix("m2m.literal."): json.loads(value.data)
            for key, value in op.attributes.items() if key.startswith("m2m.literal.")}


def _flat_reshape(op):
    if not isinstance(op, ExpandShapeOp) or len(op.operands) != 1:
        return None
    flat = op.operands[0]
    collapse = flat.owner
    if (not isinstance(collapse, CollapseShapeOp) or not flat.has_one_use()
            or collapse.attributes.get("prov.original_sites") != op.attributes.get("prov.original_sites")):
        return None
    source, result = collapse.operands[0], op.results[0]
    if any(not isinstance(v.type, TensorType) or v.type.element_type != bf16
           or not isinstance(v.type.encoding, NoneAttr) for v in (source, flat, result)):
        return None
    before, after = source.type.get_shape(), result.type.get_shape()
    if (flat.type.get_shape() != (prod(before),) or prod(before) != prod(after)
            or tuple(op.static_output_shape.get_values()) != after):
        return None
    for reshape, shape in ((collapse, before), (op, after)):
        groups = tuple(tuple(i.value.data for i in group) for group in reshape.reassociation)
        if groups != (tuple(range(len(shape))),):
            return None
    return source, collapse


def _unary_body(generic):
    block = generic.body.block
    *computes, terminator = block.ops
    live = set(terminator.operands)
    for inner in reversed(computes):
        if len(inner.results) != 1 or inner.results[0] not in live:
            return False
        live.remove(inner.results[0])
        live.update(inner.operands)
    return live == {block.args[0]}


def vpu_operand_maps(row, op):
    """Derive the allowed source operand maps for the first stage of a VPU row."""
    return standalone_operand_maps(row, op.results[0].type.get_shape(),
                                   tuple(value.type.get_shape() for value in op.inputs))


def _stage(op, body, site, shape, operand_maps, *, direct_binary=True):
    """Check one parallel generic with the admitted operand maps and a fresh output."""
    if (op.name != "linalg.generic" or len(op.outputs) != 1 or len(op.results) != 1
            or not isinstance(op.results[0].type, TensorType)):
        return False
    block = op.body.block
    ops = tuple(block.ops)
    if tuple(inner.name for inner in ops) != body:
        return False
    if direct_binary and len(op.inputs) == 2:
        if len(ops) != 2:
            return False
        compute, terminator = ops
        if (tuple(compute.operands) != tuple(block.args[:2])
                or len(compute.results) != 1
                or tuple(terminator.operands) != tuple(compute.results)):
            return False
    rank = len(shape)
    maps = tuple(AffineMap(rank, 0, tuple(AffineExpr.constant(0) if axis is None else AffineExpr.dimension(axis)
                                         for axis in axes)) for axes in operand_maps)
    return (getattr(op.outputs[0].owner, "name", None) == "tensor.empty" and op.outputs[0].has_one_use()
            and op.attributes.get("prov.original_sites") == site
            and op.results[0].type == op.outputs[0].type and op.results[0].type.get_shape() == shape
            and len(op.inputs) == len(maps)
            and tuple(m.data for m in op.indexing_maps) == (*maps, AffineMap.identity(rank))
            and len(op.iterator_types) == rank
            and all(it.data.value == "parallel" for it in op.iterator_types))


def _literal_splat(value, result, site, literal):
    splat = value.owner
    if (not isinstance(splat, SplatOp) or value.type != result or splat.dynamicSizes
            or not value.has_one_use() or splat.attributes.get("prov.original_sites") != site):
        return False
    scalar = splat.input
    constant = scalar.owner
    return (isinstance(constant, ConstantOp) and scalar.type == bf16 and scalar.has_one_use()
            and constant.attributes.get("prov.original_sites") == site
            and isinstance(constant.value, FloatAttr)
            and constant.value.type == bf16 and literal["dtype"] == "bf16" and type(literal["bits"]) is int
            and literal["bits"] == bf16_literal_word(constant.value.value.data))


def _match(op, row, site, literal):
    if not row.lowered or row.literals and _literals(op) != dict(row.literals):
        return None
    chain = [op]
    while len(chain) < len(row.lowered):
        producer = chain[0].inputs[0].owner if len(chain[0].inputs) == 1 else None
        if getattr(producer, "name", None) != "linalg.generic" or not producer.results[0].has_one_use():
            return None
        chain.insert(0, producer)
    result = op.results[0].type
    # Saved FX distinguishes uint8 and bool; the lowered element types are signless.
    storage_type = {"u8": "i8", "bool": "i1"}
    input_dtype, result_dtype = (tuple(storage_type.get(dtype, dtype) for dtype in row.cast[:2])
                                 if row.cast else ("bf16", "bf16"))
    if not isinstance(result, TensorType) or str(result.element_type) != result_dtype:
        return None
    inputs = chain[0].inputs
    if (len(set(inputs)) != len(inputs) or any(not isinstance(v.type, TensorType)
            or str(v.type.element_type) != input_dtype or v.type.encoding != result.encoding for v in inputs)):
        return None
    maps = vpu_operand_maps(row, chain[0])
    shape = result.get_shape()
    identity = (tuple(range(len(shape))),)
    if maps is None or any(
        _at(generic, "prov.aten") != _at(op, "prov.aten")
        or not _stage(generic, body, site, shape, maps if index == 0 else identity)
        for index, (generic, body) in enumerate(zip(chain, row.lowered, strict=True))
    ):
        return None
    if row.cast and prod(shape) >= MAX_SOURCE_ELEMENTS:
        return None
    if (row.arithmetic_sha256 or row.cast) and any(not _unary_body(generic) for generic in chain):
        return None
    if row.cast:
        block = op.body.block
        *prefix, cast, yielded = block.ops
        if (op.library_call is not None or len(block.args) != 2
                or str(block.args[0].type) != input_dtype or str(block.args[1].type) != result_dtype
                or str(cast.results[0].type) != result_dtype or tuple(yielded.operands) != tuple(cast.results)):
            return None
        if row.name == "f32_to_bool":
            zero, = prefix
            if (not isinstance(zero.value, FloatAttr) or zero.value.type != f32
                    or zero.value.value.data != 0 or cast.predicate.value.data != 13
                    or cast.fastmath != FastMathFlagsAttr("none")
                    or tuple(cast.operands) != (block.args[0], zero.results[0])):
                return None
    if literal is not None:
        position = literal["operand"]
        if (not row.standalone_broadcast or type(position) is not int or position not in (0, 1)
                or inputs[1 - position].type != result
                or not _literal_splat(inputs[position], result, site, literal)):
            return None
        inputs = (inputs[1 - position],)
    if row.literals and chain[0].body.block.last_op.prev_op.name == "math.powf":
        compute = chain[0].body.block.last_op.prev_op
        base, exponent = compute.operands
        constant = exponent.owner
        if (base is not chain[0].body.block.args[0] or not isinstance(constant, ConstantOp)
                or not isinstance(constant.value, FloatAttr)
                or constant.value.value.data != dict(row.literals)["exponent"]):
            return None
    for value in inputs:
        producer = family(getattr(value.owner, "name", None))
        if ((producer is not None and producer.placement == "device"
             and producer.name not in row.standalone_device_producers)
                or getattr(value.owner, "attributes", {}).get("prov.original_sites") == site):
            return None
    return row, chain


def vpu_match(op, literal=None):
    """(row, chain) for a standalone elementwise source op ending at OP, or None."""
    site = op.attributes.get("prov.original_sites")
    if op.name != "linalg.generic" or site is None or len(site) != 1 or len(op.results) != 1:
        return None
    for row in source_families(_at(op, "prov.aten")):
        if (match := _match(op, row, site, literal)) is not None:
            return match
    return None


def _site(op):
    sites = op.attributes.get("prov.original_sites", ())
    return sites.data[0].data if len(sites) == 1 else None


def _static_slice(op, operand, axis, start, size, step):
    if op.name != "tensor.extract_slice" or tuple(op.operands) != (operand,):
        return False
    shape = operand.type.get_shape()
    sizes = (*shape[:axis], size, *shape[axis + 1:])
    return (tuple(op.static_offsets.iter_values()) == tuple(start if i == axis else 0 for i in range(len(shape)))
            and tuple(op.static_sizes.iter_values()) == sizes
            and tuple(op.static_strides.iter_values()) == tuple(step if i == axis else 1 for i in range(len(shape)))
            and op.results[0].type == TensorType(operand.type.element_type, sizes))


def _fp32_binary_match(op, sites, producers, *, narrow=False):
    if (op.name != "linalg.generic" or op.library_call is not None
            or len(op.inputs) != 2 or len(set(op.inputs)) != 2 or len(op.results) != 1):
        return None
    site = op.attributes.get("prov.original_sites", ())
    if len(site) != 1 or (binding := sites.get(site.data[0].data)) is None:
        return None
    if narrow != binding.get("narrow", False):
        return None
    result = op.results[0].type
    operands = binding["operands"]
    if len(operands) != (1 if "literal" in binding else 2):
        return None
    if (not isinstance(result, TensorType) or result.element_type not in ((f32, bf16) if narrow else (f32,))
            or any(not isinstance(value.type, TensorType) or value.type.element_type not in (f32, bf16, i64)
                   or value.type.encoding != result.encoding for value in op.inputs)
            or any(value is not producers.get((name, 0))
                   for value, name in zip(op.inputs, operands))):
        return None
    types = tuple(value.type.element_type for value in op.inputs)
    if list(map(str, types)) != binding["types"]:
        return None
    row = next((row for row in source_families(_at(op, "prov.aten"))
                if row.fp32_binary and row.name == binding["family"]), None)
    if row is None:
        return None
    shape = result.get_shape()
    maps = vpu_operand_maps(row, op)
    logical = tuple(tuple(axes) for axes in binding["maps"])
    literal = binding.get("literal")
    if literal is not None:
        splat = op.inputs[1].owner
        if not isinstance(splat, SplatOp) or splat.dynamicSizes or not op.inputs[1].has_one_use():
            return None
        scalar = splat.input
        constant = scalar.owner
        if (not isinstance(constant, ConstantOp) or not scalar.has_one_use() or scalar.type != f32
                or not isinstance(constant.value, FloatAttr)
                or struct.unpack("<I", struct.pack("<f", constant.value.value.data))[0] != literal
                or any(member.attributes.get("prov.original_sites") != site for member in (constant, splat))):
            return None
    actual_maps = (logical[0], tuple(range(len(shape)))) if literal is not None else logical
    arithmetic_type = result.element_type
    promote = {bf16: "arith.extf", i64: "arith.sitofp"}
    indices = [index for index, dtype in enumerate(types) if dtype != arithmetic_type]
    if any(types[index] not in promote for index in indices):
        return None
    body = tuple(promote[types[index]] for index in indices) + (f"arith.{row.fp32_binary}f", "linalg.yield")
    if (maps != actual_maps
            or not _stage(op, body, site, shape, maps, direct_binary=False)):
        return None
    block = op.body.block
    operands = list(block.args[:2])
    *promotions, compute, terminator = block.ops
    for cast, index in zip(promotions, indices, strict=True):
        if tuple(cast.operands) != (operands[index],) or cast.results[0].type != arithmetic_type:
            return None
        operands[index] = cast.results[0]
    if (tuple(arg.type for arg in block.args) != (*types, arithmetic_type)
            or tuple(compute.operands) != tuple(operands) or compute.results[0].type != arithmetic_type
            or tuple(terminator.operands) != tuple(compute.results)
            or compute.fastmath != FastMathFlagsAttr("none")):
        return None
    return row, logical


def _fp32_literal_match(op, row, source_sites, producers=None):
    if (not source_sites or op.name != "linalg.generic" or op.library_call is not None
            or _at(op, "prov.aten") != row.source or len(op.inputs) != 2):
        return None
    site = op.attributes.get("prov.original_sites", ())
    if len(site) != 1 or (producer_site := source_sites.get(site.data[0].data)) is None:
        return None
    scores, literal = op.inputs
    producer, splat = scores.owner, literal.owner
    if row is QK_SCALE:
        if (not isinstance(producer, QKMatmulOp) or not scores.has_one_use()
                or [name.data for name in producer.attributes.get("prov.original_sites", ())] != [producer_site]):
            return None
    elif scores is not producers.get((producer_site, 0)):
        return None
    if not isinstance(splat, SplatOp) or splat.dynamicSizes or not literal.has_one_use():
        return None
    scalar, = splat.operands
    constant = scalar.owner
    if (not isinstance(constant, ConstantOp) or not scalar.has_one_use()
            or not isinstance(constant.value, FloatAttr) or constant.value.type != f32 or scalar.type != f32
            or constant.value.value.data != row.literals[0][1]):
        return None
    result = scores.type
    if (not isinstance(result, TensorType) or result.element_type != f32 or literal.type != result
            or any(member.attributes.get("prov.original_sites") != site for member in (constant, splat))):
        return None
    shape = result.get_shape()
    identity = tuple(range(len(shape)))
    if (not _stage(op, ("arith.mulf", "linalg.yield"), site, shape, (identity, identity))
            or op.results[0].type != result):
        return None
    product = op.body.block.first_op
    if (tuple(arg.type for arg in op.body.block.args) != (f32, f32, f32)
            or product.results[0].type != f32 or product.fastmath != FastMathFlagsAttr("none")):
        return None
    return producer, constant, splat, op.outputs[0].owner


def _qk_scale_match(op, source_sites):
    return _fp32_literal_match(op, QK_SCALE, source_sites)


def _staged_bounds(row, members, root, literal):
    from m2m.ir.cpu_reduction import default_x86_bf16_layer_norm
    from m2m.ir.decompositions import build_layer_norm_body
    from .softmax_source import softmax_templates
    from .authored_rmsnorm import rms_norm_body

    shape = root[0].type.get_shape()
    if not shape or any(size <= 0 for size in shape):
        return None
    args = Block(arg_types=[value.type for value in root]).args
    bound = literal and "binding" in literal
    if row.name == "softmax":
        marked = [member for member in members if _at(member, "prov.atlas_precision") == "chip_bf16"]
        if len(marked) != 1 or len(args) != 1:
            return None
        axis = int(_at(marked[0], "prov.atlas_axis") or "-1")
        if not 0 <= axis < len(shape) or (not bound and shape[axis] > 1024):
            return None
        if literal and len(literal.get("cover", ())) > 1:
            from m2m.ir.decompositions import _cast_tensor

            if axis != len(shape) - 1:
                return None
            prefix, x = _cast_tensor(args[0], shape, f32) if args[0].type.element_type == bf16 else ([], args[0])
            templates = []
            for ops, value in softmax_templates(x, axis):
                suffix, result = _cast_tensor(value, shape, bf16)
                templates.append(([*prefix, *ops, *suffix], result))
        else:
            templates = softmax_templates(args[0], axis)
        return row, args, templates, shape[axis], prod(shape[axis + 1:])
    if not literal or not literal["primary_only"]:
        return None
    suffix = tuple(literal["shape"])
    limit = 2048 if row.name == "rms_norm" else 1024
    if not suffix or shape[-len(suffix):] != suffix or (not bound and prod(suffix) > limit):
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


def staged_match(op, precision, literals, source_sites):
    from .authored_capture import _external_tensors, _matches_computation

    if precision != "chip_bf16":
        return None
    site = op.attributes.get("prov.original_sites")
    if site is None or len(site) != 1 or len(op.results) != 1:
        return None
    result_type = op.results[0].type
    if not isinstance(result_type, TensorType) or result_type.element_type != bf16:
        return None
    name = site.data[0].data
    literal = literals.get(name)
    composite = literal and ("cover" in literal or literal["target"] == "aten.rms_norm.default")
    cover = set(literal.get("cover", (name,))) if composite else {name}
    target = literal["target"] if composite else _at(op, "prov.aten")
    row = source_family(target)
    if row is None or row.plan != "staged_row" or source_sites.get(name) != row.name:
        return None
    if op.next_op is not None and op.next_op.attributes.get("prov.original_sites") == site:
        return None
    members = [op]
    previous = op.prev_op
    while previous is not None and (
            _site(previous) in cover and (composite or _at(previous, "prov.aten") == target)
            or len(cover) > 1 and isinstance(previous, EmptyOp) and "prov.original_sites" not in previous.attributes):
        members.append(previous)
        previous = previous.prev_op
    members.reverse()
    if {_site(member) for member in members} - {None} != cover:
        return None
    internal = {nested for member in members for nested in member.walk()}
    if any(use.operation not in internal for member in members[:-1]
           for result in member.results for use in result.uses):
        return None
    root = list(_external_tensors(members))
    if literal and "cover" in literal and row.name == "softmax":
        if len(root) != 1 or root[0].type.element_type not in (bf16, f32):
            return None
    elif not root or any(value.type.element_type != bf16 for value in root):
        return None
    bounds = _staged_bounds(row, members, root, literal)
    if bounds is None:
        return None
    row, args, templates, width, stride = bounds
    for template in templates:
        if (template is not None and template[1].type == result_type
                and _matches_computation(members, template[0], root, args)):
            return row, members, root, width, stride
    return None


class TypedSource(LinalgSource):
    dialects = (Atlas,)
    device_operations = (*DEVICE_OPS, *VPU_SOURCES)
    vpu_literals = {}

    def __init__(self, path, *, arguments, values, image_selection=None):
        self.image_selection = image_selection
        self.unproved_contraction = False
        self.vpu_matches = {}
        super().__init__(path, arguments=arguments, values=values)

    def vpu_literal(self, op):
        sites = op.attributes.get("prov.original_sites", ())
        if self.vpu_literals and len(sites) == 1:
            site, = sites
            return self.vpu_literals.get(site.data)

    def target(self, op, implementation):
        from .authored_application import _DEVICE_BUILDERS

        row = family(implementation)
        if row is not None and row.kwargs:
            literals = _literals(op)
            if any(literals.get(name, default) != expected for name, expected, default in row.kwargs):
                return "host"
            if row.name == "quantize_act":
                plan = plan_for(op, literals)
                if plan is None or not (plan.batches() or plan.split()):
                    return "host"
        target = super().target(op, implementation)
        if self.image_selection is not None and target == "device" and row is not None and row.name in _DEVICE_BUILDERS:
            # Application publication still requires proved image bytes.
            if not self.image_selection.allows(_DEVICE_BUILDERS[row.name], self, op, "proof"):
                self.unproved_contraction = True
        return target

    def covers(self, op):
        literal = self.vpu_literal(op)
        match = self._vpu_match(op, literal)
        if match is None:
            return ()
        chain = match[1]
        covered = (*chain[:-1], *(generic.outputs[0].owner for generic in chain))
        if literal is not None:
            splat = chain[0].inputs[literal["operand"]].owner
            covered += (splat.input.owner, splat)
        return covered

    def _vpu_match(self, op, literal):
        from .authored_application import _cast_phase, _vpu_phase

        selection = self.image_selection
        if selection is not None and op in selection.excluded:
            return None
        if op not in self.vpu_matches:
            match = vpu_match(op, literal)
            if match is not None:
                row, chain = match
                if row.name in INTEGER_CASTS and not self._authenticated_integer_cast(op, row):
                    match = None
                elif row.cast:
                    shape = op.results[0].type.get_shape()
                    if selection is None or not selection.allows(_cast_phase, row, shape, "proof", operation=op):
                        match = None
                elif selection is not None and not selection.allows(
                        _vpu_phase, row, op, "proof", operation=op,
                        operand_maps=vpu_operand_maps(row, chain[0]), literal=literal):
                    match = None
            self.vpu_matches[op] = match
        return self.vpu_matches[op]

    def _authenticated_integer_cast(self, op, row):
        return False

    def implementation(self, op, decls):
        if family(op.name) is not None:
            return op.name
        if op.name.startswith("atlas."):
            raise ValueError(f"unsupported authored mixed operation {op.name}")
        if (match := self._vpu_match(op, self.vpu_literal(op))) is not None:
            return vpu_implementation(match[0])
        return super().implementation(op, decls)


class AuthoredSource(TypedSource):
    """Check prepared typed operations against the authenticated export binding."""

    device_operations = (*TypedSource.device_operations, *LAYOUT_SOURCES, dense_alias.IMPLEMENTATION)

    def __init__(self, path, *, arguments, values, receipt, image_selection, views=False, prepared=None):
        self.prepared = prepared
        self.chains = {}
        self.reduction_precision = receipt["atlas"].get("reduction_precision")
        self.norm_literals = receipt["atlas"].get("norm_literals", {})
        self.staged_source_sites = receipt["atlas"].get("staged_source_sites", {})
        self.vpu_literals = receipt["atlas"].get("vpu_literals", {})
        self.qk_scale_sites = receipt["atlas"].get("qk_scale_sites", {})
        self.gathers = {}
        self.gather_sites = receipt["atlas"].get("static_gathers", {})
        self.staged = {}
        self.reductions = {}
        self.reduction_members = set()
        self.permutation_sites = receipt["atlas"].get("permutation_sites", {})
        self.concat_sites = receipt["atlas"].get("concat_sites", {})
        self.affine_view_sites = receipt["atlas"].get("affine_view_sites", {})
        self.repeat_reshape_sites = receipt["atlas"].get("repeat_reshape_sites", {})
        self.window_sites = receipt["atlas"].get("windows", {})
        self.layouts = {}
        self.layout_inputs = {}
        self.dense_alias_sites = receipt["atlas"].get("dense_alias_sites", {})
        self.dense_aliases = {}
        self.vpu_matches = {}
        self.qk_scales = {}
        self.fp32_binaries = {}
        self.fp32_rotaries = {}
        self.fp32_split_offsets = {}
        self.fp32_split_sites = {}
        self._rotary_cover = {}
        self._rotary_members = set()
        self.fp32_mul_one_sites = receipt["atlas"].get("fp32_mul_one_sites", {})
        self.fp32_binary_sites = receipt["atlas"].get("fp32_binary_sites", {})
        self.integral_exp2_sites = receipt["atlas"].get("integral_exp2_sites", {})
        self.fp32_casts = {}
        self.fp32_cast_producers = {}
        self.fp32_cast_sites = receipt["atlas"].get("fp32_cast_sites", {})
        self._fp32_cast_cover = {}
        self._fp32_cast_inputs = {}
        self._fp32_cast_members = set()
        self._fp32_literals = {}
        self.source_results = {}
        self.views = views
        super().__init__(path, arguments=arguments, values=values, image_selection=image_selection)
        self.folded_constants = receipt["atlas"].get("folded_constants", {})
        if self.folded_constants:
            self._check_constant_bindings(arguments)
        self.quantizer_reference_sites = receipt["atlas"].get("quantizer_reference_sites", {})
        calls = receipt["atlas"]["calls"]
        typed = [op for op in self.block.ops if family(op.name) is not None]
        if len(calls) != len(typed):
            raise ValueError("typed Atlas operation count differs from authenticated source")
        producers = self.source_results
        for op, call in zip(typed, calls, strict=True):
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

        # Sizing the full window requires the contraction images that publication will use.
        if self.image_selection.onchip and self.image_selection.optional and not self.unproved_contraction:
            from .authored_application import qualify_onchip

            qualify_onchip(self)

    @cached_property
    def _live_results(self):
        # Prepared authored tensors use SSA. Trace real consumers, including
        # region captures, independently of the retained source bindings.
        live = set()
        for op in reversed(self.block.ops):
            if not op.results or any(value in live for value in op.results):
                live.update(value for inner in op.walk() for value in inner.operands)
        return live

    def _permutation_match(self, op):
        if (getattr(op, "name", None) != "linalg.transpose" or (len(op.inputs), len(op.outputs), len(op.results)) != (1, 1, 1)
                or not op.results[0].uses):
            return None
        sites = op.attributes.get("prov.original_sites", ())
        if len(sites) != 1:
            return None
        site = sites.data[0].data
        binding = self.permutation_sites.get(site)
        if binding is None or op.results[0] not in self._live_results:
            return None
        row = source_family(binding["target"])
        operand, init, result = op.inputs[0], op.outputs[0], op.results[0]
        dtype = binding.get("dtype", "bf16")
        elements = {"bf16": ("bf16",), "u8": ("i8", "ui8")}.get(dtype, ())
        if (row is None or row.transport != "aligned_dma"
                or source_family(_at(op, "prov.aten")) != row
                or self.source_results.get((binding["operand"], 0)) is not operand
                or self.source_results.get((site, 0)) is not result
                or getattr(init.owner, "name", None) != "tensor.empty" or init.owner.operands
                or init.type != result.type or not init.has_one_use()
                or any(not isinstance(typ, TensorType) or str(typ.element_type) not in elements
                       or not isinstance(typ.encoding, NoneAttr) for typ in (operand.type, result.type))):
            return None
        block = op.body.block
        body = tuple(block.ops)
        if (len(block.args) != 2 or len(body) != 1 or body[0].name != "linalg.yield"
                or tuple(body[0].operands) != (block.args[0],)):
            return None
        axes = tuple(op.permutation.iter_values())
        input_shape, output_shape = operand.type.get_shape(), result.type.get_shape()
        if (list(axes) != binding["axes"] or list(input_shape) != binding["input_shape"]
                or list(output_shape) != binding["output_shape"]):
            return None
        from .layout_transport import bf16_permutation_segment, byte_swap_segment

        try:
            planner = byte_swap_segment if dtype == "u8" else bf16_permutation_segment
            segment = planner(input_shape, output_shape, axes)
        except ValueError:
            return None
        return row, {"permutation": list(axes)}, (segment,)

    def _concat_match(self, op):
        if op.name != "tensor.concat" or len(op.results) != 1 or not op.results[0].uses:
            return None
        sites = op.attributes.get("prov.original_sites", ())
        if len(sites) != 1:
            return None
        site = sites.data[0].data
        binding = self.concat_sites.get(site)
        row = source_family(_at(op, "prov.aten"))
        if binding is None or row is None or row.name != "concat" or op.results[0] not in self._live_results:
            return None
        result = op.results[0]
        operands = tuple(op.operands)
        width = binding["width"]
        dtype = {2: bf16, 4: f32}.get(width)
        if (dtype is None
                or self.source_results.get((site, 0)) is not result
                or tuple(self.source_results.get((name, 0)) for name in binding["operands"]) != operands
                or any(not isinstance(value.type, TensorType) or value.type.element_type != dtype
                       or not isinstance(value.type.encoding, NoneAttr) for value in (*operands, result))):
            return None
        axis = op.dim.value.data
        input_shapes = tuple(value.type.get_shape() for value in operands)
        output_shape = result.type.get_shape()
        if (axis != binding["axis"] or [list(shape) for shape in input_shapes] != binding["input_shapes"]
                or list(output_shape) != binding["output_shape"]):
            return None
        from .layout_transport import aligned_concat_segments

        try:
            segments = aligned_concat_segments(input_shapes, output_shape, axis, width)
        except ValueError:
            return None
        ports = {value: index for index, value in enumerate(dict.fromkeys(operands))}
        return row, {"concat_axis": axis}, tuple(
            dict(segment, input=ports[value]) for value, segment in zip(operands, segments, strict=True))

    def _affine_view_match(self, op):
        from .affine_layout import view_segments

        site = _site(op)
        binding = self.affine_view_sites.get(site)
        if binding is None or len(op.results) != 1:
            return None
        target = binding["target"]
        result = op.results[0]
        operand = self.source_results.get((binding["operand"], 0))
        before, after = tuple(binding["input_shape"]), tuple(binding["output_shape"])
        dtype = f32 if target == "aten.expand_as.default" else bf16
        if (operand is None or self.source_results.get((site, 0)) is not result or result not in self._live_results
                or operand.type != TensorType(dtype, before) or result.type != TensorType(dtype, after)):
            return None
        geometry = tuple(binding["geometry"])
        axis, *params = geometry
        claim = {"affine_views": {site: list(geometry)}}
        covered = ()
        if target == "aten.slice.Tensor":
            if _at(op, "prov.aten") != target or not _static_slice(op, operand, axis, *params):
                return None
        elif target == "aten.expand_as.default":
            maps = (tuple(None if i == axis else i for i in range(len(before))),)
            if (not isinstance(op, GenericOp) or _at(op, "prov.aten") != "aten.expand.default"
                    or tuple(op.inputs) != (operand,) or op.library_call is not None
                    or not _stage(op, ("linalg.yield",), op.attributes["prov.original_sites"], after, maps)
                    or tuple(op.body.block.last_op.operands) != (op.body.block.args[0],)):
                return None
            covered = (op.outputs[0].owner,)
        else:
            flattened = _flat_reshape(op)
            if flattened is None or _at(op, "prov.aten") != target:
                return None
            inner, collapse = flattened
            if target == "aten.select.int":
                if (not inner.has_one_use() or _site(inner.owner) != site
                        or not _static_slice(inner.owner, operand, axis, params[0], 1, 1)):
                    return None
                covered = (inner.owner, collapse)
            else:
                if (inner is not operand or not inner.has_one_use()
                        or after != (*before[:axis], 1, *before[axis:])):
                    return None
                sliced = self._affine_view_match(inner.owner)
                if sliced is None or sliced[0][0].name != "materialize_slice":
                    return None
                (slice_row, slice_claim, segments), inputs, _ = sliced
                claim["affine_views"].update(slice_claim["affine_views"])
                claim["source_families"] = {_site(inner.owner): slice_row.name}
                return (source_family(target), claim, segments), inputs, (inner.owner, collapse)
        try:
            segments = view_segments(target, before, after, geometry, 4 if dtype == f32 else 2)
        except ValueError:
            return None
        return (source_family(target), claim, segments), (operand,), covered

    def _repeat_reshape_match(self, op):
        flattened = _flat_reshape(op)
        if flattened is None:
            return None
        expanded, collapse = flattened
        sites = op.attributes.get("prov.original_sites", ())
        if len(sites) != 1:
            return None
        site = sites.data[0].data
        binding = self.repeat_reshape_sites.get(site)
        result = op.results[0]
        if (binding is None or result not in self._live_results
                or self.source_results.get((site, 0)) is not result):
            return None

        expand = expanded.owner
        if (not isinstance(expand, GenericOp) or not expanded.has_one_use()
                or _at(expand, "prov.aten") != "aten.expand.default"
                or self.source_results.get((binding["expand"], 0)) is not expanded
                or (len(expand.inputs), len(expand.outputs), len(expand.results)) != (1, 1, 1)
                or expand.library_call is not None):
            return None
        operand, init = expand.inputs[0], expand.outputs[0]
        if (self.source_results.get((binding["operand"], 0)) is not operand
                or not isinstance(init.owner, EmptyOp) or init.owner.operands
                or init.type != expanded.type or not init.has_one_use()
                or not isinstance(operand.type, TensorType) or operand.type.element_type != bf16
                or not isinstance(operand.type.encoding, NoneAttr)):
            return None
        input_shape, expanded_shape, output_shape = (value.type.get_shape() for value in (operand, expanded, result))
        if [list(shape) for shape in (input_shape, expanded_shape, output_shape)] != binding["shapes"]:
            return None
        from .layout_transport import repeat_reshape_segment

        try:
            segment = repeat_reshape_segment(input_shape, expanded_shape, output_shape)
        except ValueError:
            return None
        rank = len(expanded_shape)
        source = AffineMap(rank, 0, tuple(AffineExpr.constant(0) if before != after else AffineExpr.dimension(i)
                                          for i, (before, after) in enumerate(zip(input_shape, expanded_shape))))
        body = expand.body.block
        if (tuple(m.data for m in expand.indexing_maps) != (source, AffineMap.identity(rank))
                or len(expand.iterator_types) != rank
                or any(it.data.value != "parallel" for it in expand.iterator_types)
                or len(body.args) != 2 or body.first_op is None or body.first_op is not body.last_op
                or body.first_op.name != "linalg.yield" or tuple(body.first_op.operands) != (body.args[0],)):
            return None
        match = source_family("aten.reshape.default"), {"repeat_input_shape": list(input_shape)}, (segment,)
        return match, (operand,), (init.owner, expand, collapse)

    def _fold_repeat_permutation(self, op, repeat):
        from .layout_transport import repeat_reshape_segment

        match, (operand,), covered = repeat
        singleton = operand.owner
        if not operand.has_one_use() or (flattened := _flat_reshape(singleton)) is None:
            return None
        permuted, flatten = flattened
        permutation = permuted.owner
        if not permuted.has_one_use() or (producer := self._permutation_match(permutation)) is None:
            return None
        row, claim, _ = match
        input_shape = operand.type.get_shape()
        expanded_shape = covered[1].results[0].type.get_shape()
        original = permutation.inputs[0]
        axes = producer[1]["permutation"]
        try:
            segment = repeat_reshape_segment(input_shape, expanded_shape, op.results[0].type.get_shape(),
                                             permutation=(original.type.get_shape(), tuple(axes)))
        except ValueError:
            return None
        (site,) = permutation.attributes["prov.original_sites"]
        fused = row, dict(claim, repeated_permutation=dict(site=site.data, axes=axes)), (segment,)
        return fused, (original,), (*covered, singleton, flatten, permutation, permutation.outputs[0].owner)

    def _check_constant_bindings(self, arguments):
        by_target = {argument.target: (self.slots[key].type, self.constants[key])
                     for i, argument in enumerate(arguments) if (key := f"arg{i}") in self.constants}
        storage_types = {"bool": "i1", "i64": "i64", "f32": "f32", "bf16": "bf16"}
        for site, claim in self.folded_constants.items():
            if "binding" not in claim:
                continue
            typ, value = by_target.get(claim["binding"], (None, None))
            if (not isinstance(typ, TensorType) or str(typ.element_type) != storage_types.get(claim["dtype"])
                    or list(value.shape) != claim["shape"]
                    or sha256(value.tobytes(order="C")).hexdigest() != claim["sha256"]):
                raise ValueError(f"imported constant differs from the authenticated source at {site}")

    def bind_source(self, block):
        self.layouts.clear()
        self.layout_inputs.clear()
        self.gathers.clear()
        self.qk_scales.clear()
        self.fp32_binaries.clear()
        self.fp32_rotaries.clear()
        self.fp32_split_offsets.clear()
        self.fp32_split_sites.clear()
        self._rotary_cover.clear()
        self._rotary_members.clear()
        self.fp32_casts.clear()
        self.fp32_cast_producers.clear()
        self._fp32_cast_cover.clear()
        self._fp32_cast_inputs.clear()
        self._fp32_cast_members.clear()
        self._fp32_literals.clear()
        self.source_results.clear()
        self.dense_aliases.clear()
        self.vpu_matches.clear()
        self.image_selection.optional.clear()
        producers = self.source_results
        for op, results in [(block.parent_op(), block.args), *((op, op.results) for op in block.ops)]:
            for binding in op.attributes.get("prov.source_results", ()):
                fields = binding.data
                key = (fields["site"].data, fields["index"].value.data)
                position = fields["position"].value.data
                if key in producers or not 0 <= position < len(results):
                    raise ValueError("ambiguous or invalid imported source result")
                producers[key] = results[position]
            if family(op.name) is not None:
                site, = op.attributes["prov.original_sites"]
                for index, value in enumerate(results):
                    producers[(site.data, index)] = value
        self._bind_fp32_opmath(block)
        self._bind_rotaries(block)
        self._bind_fp32_casts(block)
        self._bind_integral_exp2(block)
        self._bind_reductions()
        self.cover_search = None
        if not self.window_sites:
            return super().bind_source(block)

        from merlin.compiler.placement.automatic import apply_patterns
        from .authored_windows import window_regions
        from atlas_mlir.toolchain import data_root

        ops = list(block.ops)
        regions = window_regions(ops, self.window_sites, producers, self.image_selection)
        plan = json.loads((data_root() / "global-opt/plan.json").read_text())
        fusion = plan["placement"]["automatic"].get("fusion", {})
        indexed, placement = apply_patterns(block, self.image_selection.design, regions, fusion)
        self.cover_search = placement.search
        for _, region, _ in placement.regions:
            op = ops[region["ops"][-1]]
            params = region["parameters"]
            claim = params["window"]
            self.layouts[op] = ((source_family(region["mapping"]), {"window": claim}, ()), params["band"])
            self.layout_inputs[op] = (producers[claim["source"], 0],)
        return indexed

    def _bind_reductions(self):
        from .authored_application import _staged_phase
        from .reduction_mapping import select

        self.reductions.clear()
        self.reduction_members.clear()
        for name, item in self.norm_literals.items():
            if "cover" not in item:
                continue
            op = self.source_results[(name, 0)].owner
            match = staged_match(op, self.reduction_precision, self.norm_literals, self.staged_source_sites)
            claimed = (self._fp32_cast_cover, self._fp32_cast_members, self._rotary_cover, self._rotary_members,
                       self.reduction_members)
            if (match is None or match[2] != [self.source_results[(item["operand"], 0)]]
                    or any(m in group for m in match[1] for group in claimed)):
                raise ValueError(f"captured reduction differs from its source at {name}")
            match, interface = select(self.image_selection.design, item["binding"], match, op, item["cover"])
            mapping = item["binding"]["recipe"]["mapping"]
            if not self.image_selection.allows(_staged_phase, match, op, "proof", mapping=mapping):
                raise ValueError(f"selected reduction has no proved image at {name}")
            self.reductions[op] = mapping, interface
            self.staged[op] = match
            self.reduction_members.update(match[1])

    def _bind_integral_exp2(self, block):
        if not self.integral_exp2_sites:
            return
        for op in block.ops:
            site = _site(op)
            binding = self.integral_exp2_sites.get(site)
            if (binding is None or not isinstance(op, GenericOp) or op.library_call is not None
                    or _at(op, "prov.aten") != FP32_INTEGRAL_EXP2.source
                    or len(op.inputs) != 1 or len(op.results) != 1
                    or op.results[0] is not self.source_results.get((site, 0))
                    or not isinstance(op.results[0].type, TensorType)
                    or op.results[0].type.element_type != f32 or op.inputs[0].type != op.results[0].type
                    or not op.inputs[0].has_one_use()):
                continue
            shape = op.results[0].type.get_shape()
            maps = (tuple(range(len(shape))),)
            if (not _stage(op, ("math.exp2", "linalg.yield"), op.attributes["prov.original_sites"], shape, maps)
                    or not _unary_body(op) or op.body.block.first_op.fastmath != FastMathFlagsAttr("none")):
                continue
            cast = op.inputs[0].owner
            if (_site(cast) != binding["cast"] or self._checked_cast(cast, "i32_to_f32") is None
                    or cast.inputs[0] is not self.source_results.get((binding["operand"], 0))):
                continue
            table = self.source_results.get((binding["table"], 0))
            stored = self.constants.get(f"arg{table.index}") if isinstance(table, BlockArgument) else None
            if (stored is None or stored.dtype != np.int32 or not stored.size
                    or binding["bounds"] != [int(stored.min()), int(stored.max())]
                    or not -126 <= binding["bounds"][0] <= binding["bounds"][1] <= 127):
                continue
            match = FP32_INTEGRAL_EXP2, maps
            inputs = tuple(cast.inputs)
            if not self._allows_fp32(match, op, inputs=inputs):
                continue
            covered = (cast, cast.outputs[0].owner, op.outputs[0].owner)
            self.fp32_binaries[op] = match
            self.fp32_casts[op] = (cast,)
            self._fp32_cast_cover[op] = covered
            self._fp32_cast_inputs[op] = inputs
            self._fp32_cast_members.update(covered)

    def _bind_fp32_opmath(self, block):
        for op in block.ops:
            site = _site(op)
            binding = self.fp32_binary_sites.get(site, {})
            literal = binding.get("literal")
            narrow = binding.get("narrow", False)
            if (op.name != "linalg.generic" or len(op.results) != 1 or len(op.outputs) != 1
                    or not isinstance(op.results[0].type, TensorType) or not (narrow or literal is not None)):
                continue
            arithmetic = op
            members = [op.outputs[0].owner]
            if narrow:
                if self.source_results.get((site, 0)) is not op.results[0]:
                    continue
                if op.results[0].type.element_type != bf16:
                    continue
                if len(op.inputs) == 1:
                    shape = op.results[0].type.get_shape()
                    if (op.library_call is not None or not op.inputs[0].has_one_use()
                            or not _stage(op, ("arith.truncf", "linalg.yield"), op.attributes["prov.original_sites"],
                                          shape, (tuple(range(len(shape))),)) or not _unary_body(op)):
                        continue
                    arithmetic = op.inputs[0].owner
                    if arithmetic.name != "linalg.generic" or len(arithmetic.outputs) != 1:
                        continue
                    members.extend((arithmetic, arithmetic.outputs[0].owner))
            match = _fp32_binary_match(arithmetic, self.fp32_binary_sites, self.source_results, narrow=narrow)
            if match is None:
                continue
            if narrow and match[0].fp32_binary == "add" and not arithmetic.inputs[0].has_one_use():
                continue
            inputs = tuple(arithmetic.inputs[:len(binding["operands"])])
            if literal is not None:
                splat = arithmetic.inputs[1].owner
                members.extend((splat, splat.input.owner))
            if not self._allows_fp32(match, op, inputs=inputs, literal=literal):
                continue
            self.fp32_binaries[op] = match
            self._fp32_cast_cover[op] = tuple(members)
            self._fp32_cast_inputs[op] = inputs
            self._fp32_cast_members.update(members)
            self._fp32_literals[op] = literal

    def _bind_rotaries(self, block):
        from functools import partial

        binary = partial(_fp32_binary_match, sites=self.fp32_binary_sites, producers=self.source_results)
        match = FP32_ROTARY, ((0, 1, 2, 3),) * 2
        for op in block.ops:
            checked = match_rotary(op, binary, _stage)
            if checked is None:
                continue
            arithmetic, members = checked
            if not self._allows_fp32(match, op, rotary=arithmetic):
                continue
            self.fp32_rotaries[op] = arithmetic
            self.fp32_binaries[op] = match
            self._rotary_cover[op] = members
            self._rotary_members.update(members)
            split = match_split(arithmetic, binary)
            if split is None:
                continue
            views, bindings = split
            if not all(self._allows_fp32(binary(product), product, split_offsets=offsets)
                       for product, offsets in bindings.items()):
                continue
            first = next(product for product in block.ops if product in bindings)
            self.fp32_split_offsets.update(bindings)
            self.fp32_split_sites[first] = views
            self._rotary_members.update(views)

    def _fp32_candidate(self, op):
        if op in self._fp32_cast_members or op in self._fp32_cast_cover:
            return None
        if op in self.fp32_rotaries:
            return self.fp32_binaries[op], self._rotary_cover[op]
        if op in self._rotary_members:
            return None
        match = _fp32_binary_match(op, self.fp32_binary_sites, self.source_results)
        if match is not None and "literal" not in self.fp32_binary_sites[_site(op)]:
            return match, (op.outputs[0].owner, *self.fp32_split_sites.get(op, ()))
        literal = _fp32_literal_match(op, FP32_MUL_ONE, self.fp32_mul_one_sites, self.source_results)
        if literal is not None:
            identity = tuple(range(len(op.results[0].type.get_shape())))
            return (FP32_MUL_ONE, (identity,)), literal[1:]
        return None

    def _checked_cast(self, op, kind):
        if getattr(op, "name", None) != "linalg.generic" or op.library_call is not None:
            return None
        site = _site(op)
        binding = self.fp32_cast_sites.get(site)
        if (binding is None or binding["family"] != kind
                or (match := vpu_match(op)) is None or match[0].name != kind
                or op.results[0] is not self.source_results.get((site, 0))
                or tuple(binding["shape"]) != op.results[0].type.get_shape()):
            return None
        return binding

    def _authenticated_integer_cast(self, op, row):
        binding = self._checked_cast(op, row.name)
        return binding is not None and op.inputs[0] is self.source_results.get((binding["operand"], 0))

    def _bind_fp32_casts(self, block):
        if not self.fp32_cast_sites:
            return
        for op in block.ops:
            if (candidate := self._fp32_candidate(op)) is None:
                continue
            match, members = candidate
            rotary = self.fp32_rotaries.get(op, ())
            offsets = self.fp32_split_offsets.get(op, ())
            values = (tuple(value for arithmetic in rotary for value in arithmetic.inputs)
                      if rotary else tuple(op.inputs[:len(match[1])]))
            inputs, widened = list(values), []
            readers = tuple(arithmetic for arithmetic in rotary for _ in arithmetic.inputs) if rotary else (op,) * len(values)
            for index, (value, reader) in enumerate(zip(values, readers, strict=True)):
                cast = value.owner
                binding = self._checked_cast(cast, "bf16_to_f32")
                if (binding is not None and value.has_one_use() and binding["sole_reader"] == _site(reader)
                        and cast.inputs[0] is self.source_results.get((binding["operand"], 0))):
                    inputs[index] = cast.inputs[0]
                    widened.append(cast)
                elif offsets and offsets[index] is not None:
                    inputs[index] = cast.operands[0]
            # The paired rotary packer alternates between identically typed halves.
            if rotary and any(left.type != right.type for left, right in zip(inputs[:2], inputs[2:], strict=True)):
                inputs, widened = list(values), []
            uses = tuple(op.results[0].uses)
            consumer = uses[0].operation if len(uses) == 1 else None
            binding = self._checked_cast(consumer, "f32_to_bf16")
            narrowed = binding is not None and consumer.inputs[0] is op.results[0] and (
                (rotary and binding["operand"] == _site(members[0]))
                or (binding["operand_single_use"] and self.source_results.get((binding["operand"], 0)) is op.results[0]))
            if not widened and not narrowed:
                continue
            root = consumer if narrowed else op
            if not self._allows_fp32(match, root, rotary=rotary, split_offsets=offsets, inputs=tuple(inputs)):
                continue
            covered = (*members, *widened, *(cast.outputs[0].owner for cast in widened))
            if narrowed:
                covered += (op, root.outputs[0].owner)
            self.fp32_binaries[root] = match
            self.fp32_casts[root] = (*widened, *((root,) if narrowed else ()))
            self.fp32_cast_producers[root] = op
            self._fp32_cast_cover[root] = covered
            self._fp32_cast_inputs[root] = tuple(inputs)
            self._fp32_cast_members.update(covered)

    def _allows_qk_scale(self, op, producer):
        from .authored_application import _attention_phase

        selection = self.image_selection
        return selection is not None and selection.allows(_attention_phase, self, producer, "proof", operation=op, score_scale=True)

    def _allows_fp32(self, match, op, **layout):
        from .authored_application import _fp32_phase

        selection = self.image_selection
        return selection is not None and selection.allows(_fp32_phase, match, op, "proof", operation=op, **layout)

    def covers(self, op):
        if op in self.reductions:
            return self.staged[op][1][:-1]
        if op in self.reduction_members:
            return ()
        from .authored_application import _layout_parts, _layout_phase

        if op in self.layouts:
            return ()

        if (repeat := self._repeat_reshape_match(op)) is not None:
            for candidate in (self._fold_repeat_permutation(op, repeat), repeat):
                if candidate is None:
                    continue
                layout, operands, covered = candidate
                if self.image_selection.allows(_layout_phase, layout, op, "proof", operation=op):
                    self.layouts[op] = (layout, 1)
                    self.layout_inputs[op] = operands
                    return covered

        if (view := self._affine_view_match(op)) is not None:
            layout, operands, covered = view
            if self.image_selection.allows(_layout_phase, layout, op, "proof", operation=op):
                self.layouts[op] = (layout, 1)
                self.layout_inputs[op] = operands
                return covered

        layout = self._permutation_match(op) or self._concat_match(op)
        if layout is not None:
            for parts in _layout_parts(layout[2]):
                if self.image_selection.allows(_layout_phase, layout, op, "proof", parts=parts, operation=op):
                    self.layouts[op] = (layout, parts)
                    self.layout_inputs[op] = tuple(dict.fromkeys(op.inputs))
                    return (op.outputs[0].owner,) if op.name == "linalg.transpose" else ()


        if (claim := self.gather_sites.get(_site(op))) is not None:
            match = match_gather(op, claim, self.source_results, self.constants)
            if match is not None and self.image_selection.allows(gather_phase, match[2], "proof", operation=op):
                self.gathers[op] = match
                return (match[1],)
        site = _site(op)
        binding = self.dense_alias_sites.get(site)
        if (binding is not None and (_at(op, "prov.aten") == binding["target"]
                                     or binding["target"] == "aten.flatten.using_ints"
                                     and _at(op, "prov.aten") == "aten.view.default")
                and len(op.results) == 1 and op.results[0] in self._live_results):
            alias = dense_alias.match(op, site, binding, self.source_results)
            if alias is not None:
                source, members = alias
                if self._host_storage(source.owner):
                    self.dense_aliases[op] = source
                    return members

        if op in self._fp32_cast_cover:
            return self._fp32_cast_cover[op]
        if op in self._fp32_cast_members:
            return ()
        if op in self._rotary_cover:
            return self._rotary_cover[op]
        if op in self._rotary_members:
            return ()
        if (match := _qk_scale_match(op, self.qk_scale_sites)) is not None and self._allows_qk_scale(op, match[0]):
            self.qk_scales[op] = match[0]
            return match
        candidate = self._fp32_candidate(op)
        if candidate is not None:
            match, members = candidate
            if self._allows_fp32(match, op):
                self.fp32_binaries[op] = match
                return members
        match = staged_match(op, self.reduction_precision, self.norm_literals, self.staged_source_sites)
        if match is not None:
            from .authored_application import _staged_phase

            if self.image_selection is not None and self.image_selection.allows(_staged_phase, match, op, "proof", operation=op):
                self.staged[op] = match
                return match[1][:-1]
        return super().covers(op)

    def _host_storage(self, producer):
        """Dense views forward only public or host-produced storage."""
        return isinstance(producer, Block) or (
            producer not in self.gathers
            and self.implementation(producer, self._decls) not in self.device_operations)

    def covered_inputs(self, op):
        if op in self.gathers:
            return self.gathers[op][0]
        if op in self.dense_aliases:
            return (self.dense_aliases[op],)
        if op in self._fp32_cast_inputs:
            return self._fp32_cast_inputs[op]
        if op in self.qk_scales:
            return self.qk_scales[op].operands
        if op in self.layout_inputs:
            return self.layout_inputs[op]
        if op in self.fp32_rotaries:
            return tuple(value for arithmetic in self.fp32_rotaries[op] for value in arithmetic.inputs)
        if op in self.fp32_split_offsets:
            return tuple(value if offset is None else value.owner.operands[0]
                         for value, offset in zip(op.inputs, self.fp32_split_offsets[op], strict=True))
        if (match := self.fp32_binaries.get(op)) is not None:
            return list(op.inputs[:len(match[1])])
        return self.staged[op][2] if op in self.staged else None

    def fp32_layout(self, op):
        producer = self.fp32_cast_producers.get(op, op)
        return dict(rotary=self.fp32_rotaries.get(producer, ()),
                    split_offsets=self.fp32_split_offsets.get(producer, ()),
                    inputs=self._fp32_cast_inputs.get(op), literal=self._fp32_literals.get(op))

    def implementation(self, op, decls):
        if op in self.dense_aliases:
            return dense_alias.IMPLEMENTATION
        if op in self.layouts:
            match, _ = self.layouts[op]
            return match[0].source
        if op in self.qk_scales:
            return vpu_implementation(QK_SCALE)
        if op in self.fp32_binaries:
            return vpu_implementation(self.fp32_binaries[op][0])
        return self.staged[op][0].source if op in self.staged else super().implementation(op, decls)

    def target(self, op, implementation):
        if op in self.gathers:
            return "device"
        from .authored_application import _device_quantize_phase

        target = super().target(op, implementation)
        row = family(implementation)
        if target == "device" and row is not None and row.name == "quantize_act":
            if not self.image_selection.allows(_device_quantize_phase, op, "proof", list(op.results), operation=op):
                return "host"
        return target

    def forward_affine_views(self):
        from merlin.runtime.dense_views import forward_affine_views

        return forward_affine_views(self.commands, self.returns, self.slots, self.nodes, self._accept_view)

    def _accept_view(self, reader, slot, base, offset, index_shape, strides):
        from merlin.runtime.abi import Param
        from merlin.runtime.static import ALIGNMENT
        from merlin.runtime.view_map import dense_strides

        from .authored_quantize import view_run
        from .source_ops import QuantizeActOp

        if self.slots[base].owner in self.dense_aliases:
            return False
        typ = self.slots[slot].type
        shape = typ.get_shape()
        if strides == dense_strides(index_shape):
            width = Param(slot, str(typ.element_type), ()).nbytes
            return offset * width % ALIGNMENT == 0
        op = self.nodes[reader["key"]]
        if isinstance(op, QuantizeActOp) and self.slots[slot] is op.input:
            plan = plan_for(op, _literals(op))
            run = view_run(index_shape, strides)
            return (plan is not None and plan.dtype == "bf16" and bool(plan.batches())
                    and run >= 16 and plan.group_elements % run == 0)
        # Only the standalone BF16 VPU rows stage mapped operands. Other device
        # phases read dense spans and keep their materialized operands.
        if any(op in claims for claims in (self.staged, self.layouts, self.gathers, self.qk_scales,
                                           self.fp32_binaries, self.fp32_casts, self._fp32_cast_members)):
            return False
        match = self.vpu_matches.get(op)
        return (index_shape == shape and match is not None and not getattr(match[0], "cast", None)
                and self.slots[slot] in match[1][0].inputs)

    def bind(self, region):
        return self._require_deployment

    @staticmethod
    def _require_deployment(args, runtime):
        raise ValueError("execute authored Atlas tile programs through the deployment runtime")
