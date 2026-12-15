"""Capture an authenticated native Atlas export as a model2MLIR bundle."""

from copy import deepcopy
from dataclasses import dataclass
import json
from math import copysign, isfinite, prod
import operator
from pathlib import Path
import struct
import tempfile
import tomllib
from types import SimpleNamespace

from m2m.ir import cpu_reduction
from m2m.ir.cpu_reduction import avx512_bf16_matvec, default_x86_inner_sum, default_x86_softmax
from m2m.ir.decompositions import (
    _bin_build, _elementwise, _keepdim_reshape, _reduce, _splat_scalar, decompose_matmul,
)
from m2m.workload import Program, Workload
from xdsl.dialects.arith import AddfOp, ConstantOp, DivfOp
from xdsl.dialects.builtin import FloatAttr, StringAttr, TensorType, bf16, f32
from xdsl.dialects.linalg.attrs import IteratorType
from xdsl.dialects.linalg.ops import GenericOp, MatmulOp, ReduceOp
from xdsl.dialects.tensor import ExtractOp
from xdsl.ir import Block

from atlas_mlir.export_intake import load_saved_program
from atlas_m2m_adapter import atlas_fp8_adapter
from .authored_constants import fold_constants, prove_constants
from .authored_gather import gather_sites
from .authored_windows import window_sites
from .authored_rmsnorm import rms_norm_body
from .export_loader import ExportBundle, load_export
from .families import FP32_MUL_ONE, QK_SCALE, bf16_literal_word, source_families, source_family
from .mixed import digest
from .model_import import decompositions
from .reference_eval.evaluator import (
    _dtype, check_cast_source, check_fp32_binary_source, check_fp32_mul_one_source, check_qk_scale_source, check_staged_source,
    concat_axis, permutation_axes,
)
from .reference_eval.export_io import quantizer_sites
from .reference_eval.source_io import (
    AVX512_BF16_MATVEC, CAPTURED_BF16_LAYER_NORM, CAPTURED_F32_MATMUL, CAPTURED_F32_MEAN,
    DEFAULT_X86_F32_MEAN, DEFAULT_X86_F32_SOFTMAX, LAYER_NORM_TARGETS, MEAN_TARGETS, SOFTMAX_TARGETS,
)
from .source_ops import Atlas


_CPU_REDUCTION_SHA256 = frozenset({
    "2b09038b913449dcafd0ef68c710f74f5288ece1b3c4588cdbaad4ab4f6be222",
    "dc24c93230a3417ebe1adcbe08234e23397fe07cd16508d5ccd9bb52ddddab31",
})


@dataclass(frozen=True)
class _SavedWorkload(Workload):
    programs: tuple[Program, ...] = ()

    def build(self, *, seed=None):
        return list(self.programs)


def _matches_computation(ops, expected, inputs, args):
    mapping = dict(zip(inputs, args, strict=True))
    if len(ops) != len(expected):
        return False
    for actual, wanted in zip(ops, expected):
        attrs = {name: value for name, value in actual.attributes.items() if not name.startswith("prov.")}
        wanted_attrs = {name: value for name, value in wanted.attributes.items() if not name.startswith("prov.")}
        if (actual.name != wanted.name or attrs != wanted_attrs or actual.properties != wanted.properties
                or actual.result_types != wanted.result_types
                or tuple(mapping.get(value) for value in actual.operands) != tuple(wanted.operands)
                or len(actual.regions) != len(wanted.regions)):
            return False
        if isinstance(wanted, ConstantOp) and isinstance(wanted.value, FloatAttr):
            if copysign(1, actual.value.value.data) != copysign(1, wanted.value.value.data):
                return False
        for actual_region, wanted_region in zip(actual.regions, wanted.regions):
            if (not actual_region.is_structurally_equivalent(wanted_region, mapping)
                    or any(a.result_types != w.result_types for a, w in
                           zip(actual_region.walk(), wanted_region.walk()))):
                return False
        mapping.update(zip(actual.results, wanted.results))
    return True


def _matches_mean(ops, reduction, order, result_type):
    if order:
        source, = {child.tensor for child in reduction.body.walk() if isinstance(child, ExtractOp)}
    elif isinstance(reduction, ReduceOp):
        source = reduction.input
    else:
        return False
    if not isinstance(source.type, TensorType) or source.type.element_type != f32:
        return False
    shape = source.type.get_shape()
    dims = (len(shape) - 1,) if order else reduction.dimensions.get_values()
    if any(d < 0 for d in shape) or tuple(sorted(set(dims))) != dims or any(d < 0 or d >= len(shape) for d in dims):
        return False
    count = prod(shape[d] for d in dims)
    if count == 0:
        return False
    args = Block(arg_types=[source.type]).args
    if order:
        reduced_shape = shape[:-1]
        prefix, total = _elementwise([], TensorType(f32, reduced_shape), default_x86_inner_sum(args[0], shape))
    else:
        prefix, total, reduced_shape = _reduce(args[0], shape, dims, 0.0, AddfOp, f32)
    reduced_type = TensorType(f32, reduced_shape)
    divisor_ops, divisor = _splat_scalar(float(count), reduced_type)
    divide_ops, result = _elementwise([total, divisor], reduced_type, _bin_build(DivfOp))
    expected = prefix + divisor_ops + divide_ops
    out_shape = result_type.get_shape()
    kept_shape = tuple(1 if i in dims else dim for i, dim in enumerate(shape))
    if out_shape == kept_shape:
        result = _keepdim_reshape(expected, result, tuple(reduced_shape), out_shape, f32)
    return (result is not None and result.type == result_type
            and _matches_computation(ops, expected, (source,), args))


def _matches_matmul(ops, result_type):
    products = [op for op in ops if isinstance(op, MatmulOp) or (
        isinstance(op, GenericOp) and len(op.inputs) == 2
        and any(iterator.data == IteratorType.REDUCTION for iterator in op.iterator_types)
    )]
    if len(products) != 1 or result_type.element_type not in (f32, bf16):
        return False
    lhs, rhs = products[0].inputs
    if result_type.element_type == bf16:
        casts = (lhs.owner, rhs.owner)
        if any(not isinstance(op, GenericOp) or len(op.inputs) != 1 for op in casts):
            return False
        lhs, rhs = (op.inputs[0] for op in casts)
    if any(not isinstance(value.type, TensorType) or value.type.element_type != result_type.element_type
           or len(value.type.get_shape()) < 2 or any(d < 0 for d in value.type.get_shape())
           for value in (lhs, rhs)):
        return False
    *lhs_batch, m, k = lhs.type.get_shape()
    *rhs_batch, rhs_k, n = rhs.type.get_shape()
    out_shape = result_type.get_shape()
    if rhs_k != k or (rhs_batch and rhs_batch != lhs_batch) or out_shape != (*lhs_batch, m, n):
        return False
    args = Block(arg_types=[lhs.type, rhs.type]).args
    if lhs is rhs:
        args = (args[0], args[0])
    expected = decompose_matmul(list(args), {"val": SimpleNamespace(shape=out_shape)}, "matmul")
    return _matches_computation(ops, expected.ops, (lhs, rhs), args)


def _qualified_body(op, result_type, is_mean):
    captures = {child.tensor for child in op.body.walk() if isinstance(child, ExtractOp)}
    if any(not isinstance(value.type, TensorType) for value in captures):
        return None
    shape = result_type.get_shape()
    elem = result_type.element_type
    if is_mean and len(captures) == 1:
        source, = captures
        source_shape = source.type.get_shape()
        if (elem == source.type.element_type == f32 and source_shape
                and source_shape[:-1] == shape and source_shape[-1] >= 8):
            args = Block(arg_types=[source.type]).args
            expected = _elementwise([], result_type, default_x86_inner_sum(args[0], source_shape))
            if _same_host_body(op, expected, (source,), args):
                return DEFAULT_X86_F32_MEAN
    if not is_mean and len(captures) == 2 and len(shape) == 2:
        lhs, rhs = sorted(captures, key=lambda value: value.type.get_shape())
        _, n = shape
        lhs_shape, rhs_shape = lhs.type.get_shape(), rhs.type.get_shape()
        if len(lhs_shape) != 2:
            return None
        _, k = lhs_shape
        if (elem == lhs.type.element_type == rhs.type.element_type == bf16
                and shape == (1, n) and lhs_shape == (1, k) and rhs_shape == (k, n)
                and 1024 <= k <= 4096 and k % 512 == 0 and 4096 <= n <= 32768 and n % 64 == 0):
            args = Block(arg_types=[lhs.type, rhs.type]).args
            expected = _elementwise([], result_type, avx512_bf16_matvec(*args, k))
            if _same_host_body(op, expected, (lhs, rhs), args):
                return AVX512_BF16_MATVEC
    return None


def _same_host_body(op, expected, captured, args):
    if expected is None:
        return False
    template = expected[1].owner
    return (op.properties == template.properties
            and tuple(value.type for value in op.outputs) == tuple(value.type for value in template.outputs)
            and op.body.is_structurally_equivalent(template.body, dict(zip(captured, args)))
            and all(actual.result_types == wanted.result_types
                    for actual, wanted in zip(op.body.walk(), template.body.walk())))


def _host_orders(module, norms=None):
    by_site, rms_bodies = {}, {}
    for op in module.walk():
        target = op.attributes.get("prov.aten")
        sites = op.attributes.get("prov.original_sites")
        if not isinstance(target, StringAttr):
            continue
        if sites is not None and len(sites) == 1:
            name = sites.data[0].data
            if (norms or {}).get(name, {}).get("target") == "aten.rms_norm.default":
                rms_bodies.setdefault(name, []).append(op)
        if target.data not in MEAN_TARGETS | LAYER_NORM_TARGETS | SOFTMAX_TARGETS | {
                "aten.mm.default", "aten.matmul.default", "aten.bmm.default"}:
            continue
        if sites is None or len(sites) != 1:
            raise ValueError(f"ambiguous source site for captured {target.data} order")
        by_site.setdefault((target.data, sites.data[0].data), []).append(op)

    orders = {}
    for (target, site), ops in by_site.items():
        if target in SOFTMAX_TARGETS:
            if _matches_default_softmax(ops):
                orders[site] = DEFAULT_X86_F32_SOFTMAX
            continue
        if site in rms_bodies and not _matches_host_rms(rms_bodies[site], norms[site]):
            raise ValueError("unrecognized captured RMSNorm order")
        if target in LAYER_NORM_TARGETS:
            if (norms or {}).get(site) and _matches_default_layer_norm(ops, norms[site]):
                orders[site] = CAPTURED_BF16_LAYER_NORM
            continue
        is_mean = target in MEAN_TARGETS
        if len(ops[-1].results) != 1 or not isinstance(result_type := ops[-1].results[0].type, TensorType):
            raise ValueError(f"unrecognized captured order for {target}")
        special = [op for op in ops if isinstance(op, GenericOp) and not op.inputs]
        order = None
        if len(special) == 1 and len(special[0].results) == 1 and isinstance(special[0].results[0].type, TensorType):
            order = _qualified_body(special[0], special[0].results[0].type, is_mean)
        if special and (order is None or digest(Path(cpu_reduction.__file__)) not in _CPU_REDUCTION_SHA256):
            raise ValueError(f"unrecognized captured order for {target}")
        if is_mean:
            if result_type.element_type != f32:
                raise ValueError(f"unsupported captured precision for {target}")
            reduction = special or [op for op in ops if isinstance(op, ReduceOp)]
            matches = len(reduction) == 1 and _matches_mean(ops, reduction[0], order, result_type)
        else:
            matches = (len(ops) == 2 and special[0] is ops[-1]) if order else _matches_matmul(ops, result_type)
        if not matches:
            raise ValueError(f"unrecognized captured order for {target}")
        if site in orders:
            raise ValueError(f"ambiguous source site for captured {target} order")
        orders[site] = order or (CAPTURED_F32_MEAN if is_mean else CAPTURED_F32_MATMUL)
    return orders


def _external_tensors(ops):
    internal = {nested for op in ops for nested in op.walk()}
    return tuple(dict.fromkeys(value for op in ops for nested in op.walk() for value in nested.operands
                               if isinstance(value.type, TensorType) and value.owner not in internal))


def _matches_default_softmax(ops):
    if not any(isinstance(op, GenericOp) and not op.inputs for op in ops):
        return False
    root = _external_tensors(ops)
    if len(root) != 1 or root[0].type.element_type != f32:
        return False
    args = Block(arg_types=[root[0].type]).args
    template = default_x86_softmax(args[0])
    if not template or not _matches_computation(ops, template[0], root, args):
        return False
    if digest(Path(cpu_reduction.__file__)) not in _CPU_REDUCTION_SHA256:
        raise ValueError("unrecognized captured softmax order")
    return True


def _matches_host_rms(ops, literals):
    root = _external_tensors(ops)
    suffix = tuple(literals["shape"])
    if len(root) != 1 + bool(literals["affine"]) or not suffix:
        return False
    args = Block(arg_types=[value.type for value in root]).args
    if args[0].type.get_shape()[-len(suffix):] != suffix:
        return False
    weight = args[1] if literals["affine"] else None
    for inner_sum in (False, True) if len(suffix) == 1 and suffix[0] >= 8 else (False,):
        expected, _ = rms_norm_body(args[0], weight, suffix, literals["epsilon"], inner_sum=inner_sum)
        if _matches_computation(ops, expected, root, args):
            return True
    return False


def _matches_default_layer_norm(ops, literals):
    result = ops[-1]
    special = [op for op in ops if isinstance(op, GenericOp) and not op.inputs and len(op.results) == 2]
    if len(special) != 1 or not isinstance(result, GenericOp) or len(result.inputs) < 3:
        return False
    x, _, _, *affines = result.inputs
    shape = literals["shape"]
    roles = literals["affine"]
    if len(shape) != 1 or x.type.element_type != bf16 or len(roles) != len(affines):
        return False
    if digest(Path(cpu_reduction.__file__)) not in _CPU_REDUCTION_SHA256:
        raise ValueError("unrecognized captured LayerNorm order")
    operands = (x, *affines)
    args = Block(arg_types=[value.type for value in operands]).args
    params = dict(zip(roles, args[1:], strict=True))
    epsilon = literals["epsilon"]
    expected = cpu_reduction.default_x86_bf16_layer_norm(args[0], params.get("weight"), params.get("bias"), epsilon)
    if not expected or not _matches_computation(ops, expected[0], operands, args):
        raise ValueError("unrecognized captured LayerNorm order")
    return True


def _finite_softmax_sites(saved, inputs):
    """Admit known finite score inputs and the checked QK scale with a finite additive mask."""
    import torch
    from torch.fx import Node

    values = dict(zip(saved.graph_signature.user_inputs, inputs, strict=True))
    scales = _fp32_literal_sites(saved, QK_SCALE, check_qk_scale_source, single_use=True)
    casts = _cast_sites(saved)

    def finite(value):
        return (isinstance(value, torch.Tensor) and value.dtype in (torch.float32, torch.bfloat16)
                and not value.is_meta and bool(torch.isfinite(value.bfloat16()).all()))

    def allowed(node):
        if not isinstance(node, Node):
            return False
        if casts.get(node.name, {}).get("family") == "bf16_to_f32":
            node = node.args[0]
        if node.name in scales or finite(values.get(node.name)):
            return True
        if (str(node.target) != "aten.add.Tensor" or node.kwargs or len(node.args) != 2
                or not all(isinstance(arg, Node) for arg in node.args)):
            return False
        scores, mask = node.args
        bias = values.get(mask.name)
        if not finite(bias):
            return False
        if scores.name in scales:
            return True
        value = values.get(scores.name)
        return finite(value) and finite(value + bias)

    return {node.name for node in saved.graph.nodes if node.op == "call_function"
            and str(node.target) in SOFTMAX_TARGETS and node.args and allowed(node.args[0])}


def _staged_source_sites(saved, *, finite_softmax):
    """Qualify saved FX boundaries before model2MLIR can introduce casts."""
    from torch import Tensor
    from torch.fx import Node
    from torch.fx.node import map_arg
    from torch.utils._pytree import tree_leaves

    sites = {}
    for node in saved.graph.nodes:
        target = str(node.target)
        row = source_family(target) if node.op == "call_function" else None
        if row is None or row.plan != "staged_row":
            continue
        if row.name == "softmax" and node.name not in finite_softmax:
            continue
        output = node.meta.get("val")
        results = output if isinstance(output, (tuple, list)) else (output,)
        if not all(isinstance(value, Tensor) for value in results):
            continue
        source = dict(target=target, result_container=isinstance(output, list), results=[
            dict(dtype=str(value.dtype), shape=list(value.shape), device=str(value.device))
            for value in results
        ])
        data = node.args[0] if node.args else None
        data = data.meta.get("val") if isinstance(data, Node) else None
        operands = map_arg((node.args, node.kwargs), lambda arg: arg.meta.get("val"))
        try:
            check_staged_source(source, tuple(data.shape) if isinstance(data, Tensor) else None,
                                (str(value.dtype)
                                 for value in tree_leaves(operands) if isinstance(value, Tensor)))
        except ValueError:
            continue
        sites[node.name] = row.name
    return sites


def _vpu_literals(saved):
    """Record exact scalar operands at the saved source's BF16 boundary."""
    from torch import Tensor, bfloat16
    from torch.fx import Node

    literals = {}
    for node in saved.graph.nodes:
        row = source_family(str(node.target)) if node.op == "call_function" else None
        if row is None or not row.standalone_broadcast or len(node.args) != 2:
            continue
        position = 1 if isinstance(node.args[0], Node) else 0
        tensor = node.args[1 - position]
        word = bf16_literal_word(node.args[position])
        if word is None or not isinstance(tensor, Node):
            continue
        source, result = tensor.meta.get("val"), node.meta.get("val")
        if (isinstance(source, Tensor) and isinstance(result, Tensor)
                and source.dtype == result.dtype == bfloat16
                and source.device.type == result.device.type == "cpu"):
            literals[node.name] = {"operand": position, "dtype": "bf16", "bits": word}
    return literals


def _cast_sites(saved):
    from torch import Tensor
    from torch.fx import Node

    def readers(node):
        # Metadata assertions have no tensor result or payload read. The
        # lowered edge is still required to have exactly one SSA use.
        return [user for user in node.users
                if user.op != "call_function" or str(user.target) != "aten._assert_tensor_metadata.default"
                or user.users]

    sites = {}
    for node in saved.graph.nodes:
        if node.op != "call_function" or not node.args or not isinstance(node.args[0], Node):
            continue
        rows = [row for row in source_families(str(node.target)) if row.cast]
        if not rows:
            continue
        operand = node.args[0]
        data, result = operand.meta.get("val"), node.meta.get("val")
        if not all(isinstance(value, Tensor) and value.device.type == "cpu" for value in (data, result)):
            continue
        source = dict(target=str(node.target), results=[
            dict(dtype=str(result.dtype), shape=tuple(result.shape), device=str(result.device))])
        for row in rows:
            try:
                shape = check_cast_source(row, source, node.args, node.kwargs, (str(data.dtype), data.shape))
            except ValueError:
                continue
            uses = readers(node)
            sites[node.name] = dict(family=row.name, shape=shape, operand=operand.name,
                                    operand_single_use=len(readers(operand)) == 1,
                                    sole_reader=uses[0].name if len(uses) == 1 else None)
            break
    return sites


def _fp32_binary_sites(saved):
    from torch import Tensor, float32
    from torch.fx import Node

    sites = {}
    for node in saved.graph.nodes:
        if node.op != "call_function" or len(node.args) != 2 or not isinstance(node.args[0], Node):
            continue
        target = str(node.target)
        inplace = target == "aten.add_.Tensor"
        row = next((row for row in source_families("aten.add.Tensor" if inplace else target) if row.fp32_binary), None)
        if row is None:
            continue
        left, right = node.args
        if inplace and (left.op != "call_function" or str(left.target) != "atlas.qlinear.default"
                        or tuple(left.users) != (node,) or left.target._schema.returns[0].alias_info is not None):
            continue
        result = node.meta.get("val")
        literal = None
        if not isinstance(right, Node):
            if (row.fp32_binary != "mul" or type(right) is not float or not isfinite(right)
                    or abs(right) > float.fromhex("0x1.fffffep127")):
                continue
            literal = right
        inputs = [arg.meta.get("val") for arg in node.args if isinstance(arg, Node)]
        if (not all(isinstance(value, Tensor) and value.device.type == "cpu" for value in (result, *inputs))
                or any(any(type(size) is not int for size in value.shape) for value in (result, *inputs))):
            continue
        try:
            types = [_dtype(value.dtype) for value in inputs]
        except ValueError:
            continue
        exact_integer = (types[0] == "i64" and left.op == "call_function"
                         and str(left.target) == "aten.arange.default" and len(left.args) == 1
                         and type(left.args[0]) is int and 0 < left.args[0] <= 1 << 24
                         and tuple(inputs[0].shape) == (left.args[0],)
                         and left.kwargs.keys() <= {"dtype", "device", "pin_memory"}
                         and left.kwargs.get("pin_memory") in (None, False))
        if literal is not None and types[0] not in ("bf16", "i64"):
            continue
        source = dict(target=target, kwargs=dict(node.kwargs), results=[
            dict(dtype=str(result.dtype), shape=tuple(result.shape), device=str(result.device))])
        try:
            operands = [(kind, tuple(value.shape)) for kind, value in zip(types, inputs, strict=True)]
            if literal is not None:
                types.append("f32")
                operands.append(("f32", ()))
            maps = check_fp32_binary_source(
                row, source, operands, literal=literal, exact_integer=exact_integer,
                producer_targets=tuple(str(arg.target) if isinstance(arg, Node) else None for arg in node.args))
        except ValueError:
            continue
        sites[node.name] = dict(family=row.name, maps=maps, operands=[arg.name for arg in node.args if isinstance(arg, Node)],
                                types=types)
        if result.dtype != float32:
            sites[node.name]["narrow"] = True
        if literal is not None:
            sites[node.name]["literal"] = struct.unpack("<I", struct.pack("<f", literal))[0]
    return sites


def _integral_exp2_sites(saved, nodes, casts):
    """Prove that every possible lookup reads a stored exact FP32 exponent."""
    from torch import Tensor, float32, int32
    from torch.fx import Node

    buffers = {spec.arg.name: saved.state_dict.get(spec.target, saved.constants.get(spec.target))
               for spec in saved.graph_signature.input_specs if spec.kind.name == "BUFFER"}
    sites = {}
    for node in nodes:
        if node.op != "call_function" or str(node.target) != "aten.exp2.default" or len(node.args) != 1 or node.kwargs:
            continue
        cast, = node.args
        if not isinstance(cast, Node):
            continue
        binding = casts.get(cast.name)
        if binding is None or binding["family"] != "i32_to_f32" or binding["sole_reader"] != node.name:
            continue
        lookup = cast.args[0]
        if str(lookup.target) != "aten.embedding.default" or len(lookup.args) != 2 or lookup.kwargs:
            continue
        table = lookup.args[0]
        stored = buffers.get(table.name)
        result = node.meta.get("val")
        if (not isinstance(stored, Tensor) or stored.dtype != int32 or stored.device.type != "cpu" or not stored.numel()
                or not isinstance(result, Tensor) or result.dtype != float32
                or tuple(result.shape) != tuple(binding["shape"])):
            continue
        lo, hi = int(stored.min()), int(stored.max())
        if -126 <= lo <= hi <= 127:
            sites[node.name] = dict(cast=cast.name, operand=lookup.name, table=table.name, bounds=[lo, hi])
    return sites


def _fp32_literal_sites(saved, row, check, *, single_use=False):
    from torch import Tensor
    from torch.fx import Node

    sites = {}
    for node in saved.graph.nodes:
        if (node.op != "call_function" or str(node.target) != row.source
                or node.kwargs or len(node.args) != 2):
            continue
        producer, literal = node.args
        if not isinstance(producer, Node) or producer.op != "call_function" or (single_use and len(producer.users) != 1):
            continue
        data, result = producer.meta.get("val"), node.meta.get("val")
        if not isinstance(data, Tensor) or not isinstance(result, Tensor) or data.device.type != "cpu":
            continue
        source = dict(target=str(node.target), results=[
            dict(dtype=str(result.dtype), shape=tuple(result.shape), device=str(result.device))])
        try:
            check(source, (str(data.dtype), tuple(data.shape)), literal, str(producer.target))
        except ValueError:
            continue
        sites[node.name] = producer.name
    return sites


def _norm_literals(saved):
    result = {}
    for node in saved.graph.nodes:
        target = str(node.target)
        rms = target == "aten.rms_norm.default"
        if node.op != "call_function" or not (rms or target in LAYER_NORM_TARGETS):
            continue
        keys = (("input", "normalized_shape", "weight", "eps") if rms
                else ("input", "normalized_shape", "weight", "bias", "eps"))
        options = dict(zip(keys, node.args)) | dict(node.kwargs)
        shape = options.get("normalized_shape")
        epsilon = options.get("eps", None if rms else 1e-5)
        if rms and epsilon is None:
            if str(options["input"].meta["val"].dtype) != "torch.float32":
                continue
            epsilon = 2.0 ** -23
        if (isinstance(shape, (tuple, list)) and all(type(width) is int for width in shape)
                and type(epsilon) in (int, float)):
            primary_only = target != "aten.native_layer_norm.default" or all(
                use.op == "call_function" and use.target is operator.getitem and use.args[1] == 0
                for use in node.users)
            result[node.name] = dict(target=target, shape=list(shape), epsilon=epsilon,
                                     affine=[name for name in ("weight", "bias") if options.get(name) is not None],
                                     primary_only=primary_only)
    return result


def _reduction_candidates(saved, design=None, *, finite_softmax):
    """Closed chip-policy rows keyed by their observable BF16 terminal."""
    from torch import Tensor, bfloat16, float32, strided
    from torch.fx import Node

    from xdsl.dialects import builtin
    from atlas_mlir.deploy_authored import deployment_design
    from .reduction_mapping import mapping_for

    if design is None:
        design = deployment_design(None)
    casts = _cast_sites(saved)

    def dense(node):
        value = node.meta.get("val")
        return (isinstance(value, Tensor) and value.device.type == "cpu" and value.layout is strided
                and value.is_contiguous() and all(type(n) is int and n > 0 for n in value.shape))

    def readers(node):
        value, users = node.meta["val"], []
        actual = dict(size=tuple(value.shape), stride=value.stride(), dtype=value.dtype, device=value.device,
                      layout=value.layout)
        for user in node.users:
            if str(user.target) != "aten._assert_tensor_metadata.default":
                users.append(user)
                continue
            fields = dict(zip(("size", "stride", "dtype"), user.args[1:])) | dict(user.kwargs)
            if user.users or not 1 <= len(user.args) <= 4 or user.args[0] is not node or any(
                    expected is not None and (name not in actual or actual[name] != (
                        tuple(expected) if name in ("size", "stride") else expected))
                    for name, expected in fields.items()):
                return []
        return users

    candidates = {}
    norms = _norm_literals(saved)
    for node in saved.graph.nodes:
        literal = norms.get(node.name)
        if (literal and literal["target"] == "aten.rms_norm.default" and not literal["affine"]
                and len(literal["shape"]) == 1
                and node.args and dense(node.args[0]) and dense(node)
                and node.args[0].meta["val"].dtype == node.meta["val"].dtype == bfloat16):
            candidates[node.name] = dict(literal, operand=node.args[0].name, cover=[node.name])
    for soft in saved.graph.nodes:
        target = str(soft.target)
        if (soft.name not in finite_softmax or soft.kwargs
                or len(soft.args) not in (2, 3) or not isinstance(soft.args[0], Node)
                or len(soft.args) == 3 and soft.args[2] is not (None if target == "aten.softmax.int" else False)):
            continue
        x, axis = soft.args[:2]
        if not dense(x) or not dense(soft) or x.meta["val"].dtype != soft.meta["val"].dtype:
            continue
        shape = tuple(x.meta["val"].shape)
        if not shape or type(axis) is not int or axis not in (-1, len(shape) - 1):
            continue
        if x.meta["val"].dtype == bfloat16:
            candidates[soft.name] = dict(target=target, operand=x.name, cover=[soft.name])
            continue
        users = readers(soft)
        if x.meta["val"].dtype != float32 or len(users) != 1:
            continue
        terminal, = users
        if casts.get(terminal.name, {}).get("family") != "f32_to_bf16" or not dense(terminal):
            continue
        chain = [soft, terminal]
        if casts.get(x.name, {}).get("family") == "bf16_to_f32":
            if readers(x) != [soft] or not dense(x.args[0]):
                continue
            chain.insert(0, x)
            x = x.args[0]
        candidates[terminal.name] = dict(target=target, operand=x.name, cover=[node.name for node in chain])
    for wide in saved.graph.nodes:
        if casts.get(wide.name, {}).get("family") != "bf16_to_f32" or not dense(wide) or not dense(wide.args[0]):
            continue
        shape, chain = tuple(wide.meta["val"].shape), [wide]
        for target in ("aten.pow.Tensor_Scalar", "aten.mean.dim", "aten.add.Tensor", "aten.rsqrt.default",
                       "aten.mul.Tensor", None):
            users = readers(chain[-1])
            if len(users) != (2 if chain[-1] is wide else 1):
                break
            following = [user for user in users if target is None or str(user.target) == target and not user.kwargs]
            if len(following) != 1 or following[0].args[0] is not (wide if target == "aten.mul.Tensor" else chain[-1]):
                break
            chain.append(following[0])
        else:
            _, square, mean, shifted, inverse, normalized, terminal = chain
            axes = mean.args[1] if len(mean.args) == 3 else None
            if (shape and square.args[1:] == (2,) and type(square.args[1]) is int and axes is not None
                    and mean.args[2] is True and isinstance(axes, (list, tuple)) and len(axes) == 1
                    and type(axes[0]) is int and axes[0] in (-1, len(shape) - 1)
                    and len(shifted.args) == 2 and type(shifted.args[1]) in (int, float)
                    and inverse.args == (shifted,) and normalized.args == (wide, inverse)
                    and casts.get(terminal.name, {}).get("family") == "f32_to_bf16"
                    and casts[terminal.name]["operand"] == normalized.name and dense(terminal)):
                candidates[terminal.name] = dict(
                    target="aten.rms_norm.default", shape=[shape[-1]], operand=wide.args[0].name,
                    epsilon=float(shifted.args[1]), affine=[], primary_only=True,
                    cover=[node.name for node in chain])
    nodes = {node.name: node for node in saved.graph.nodes}
    supported = {}
    for name, item in candidates.items():
        x = nodes[item["operand"]].meta["val"]
        if not x.ndim or item.get("shape", [x.shape[-1]]) != [x.shape[-1]]:
            continue
        dtype = builtin.f32 if x.dtype == float32 else builtin.bf16
        mapping = mapping_for(design, item["target"], dtype, x.shape[-1], item.get("epsilon"))
        if mapping is not None:
            supported[name] = dict(item, mapping=mapping)
    return supported


def _live_export_nodes(saved):
    # Capture temporarily adds source bindings to the outputs. Discover dead
    # code before that can make an otherwise unused result live.
    graph = deepcopy(saved.graph)
    graph.eliminate_dead_code()
    return graph.nodes


def _permutation_sites(nodes):
    from torch import Tensor, bfloat16, uint8
    from torch.fx import Node

    from .layout_transport import bf16_permutation_segment, byte_swap_segment

    sites = {}
    for node in nodes:
        target = str(node.target)
        row = source_family(target) if node.op == "call_function" else None
        if (row is None or row.name != "permute"
                or not node.args or not isinstance(node.args[0], Node)):
            continue
        operand = node.args[0]
        data, result = operand.meta.get("val"), node.meta.get("val")
        if (not isinstance(data, Tensor) or not isinstance(result, Tensor)
                or data.dtype not in (bfloat16, uint8) or data.dtype != result.dtype
                or data.device.type != "cpu" or result.device.type != "cpu"):
            continue
        input_shape, output_shape = tuple(data.shape), tuple(result.shape)
        try:
            axes = permutation_axes(target, node.args, node.kwargs, len(input_shape))
            planner = byte_swap_segment if data.dtype == uint8 else bf16_permutation_segment
            planner(input_shape, output_shape, axes)
        except ValueError:
            continue
        sites[node.name] = dict(target=target, operand=operand.name, axes=list(axes),
                                input_shape=list(input_shape), output_shape=list(output_shape),
                                dtype="u8" if data.dtype == uint8 else "bf16")
    return sites


def _concat_sites(nodes):
    from torch import Tensor, bfloat16, float32
    from torch.fx import Node

    from .layout_transport import aligned_concat_segments

    sites = {}
    for node in nodes:
        if node.op != "call_function" or str(node.target) != "aten.cat.default" or not node.args:
            continue
        operands = node.args[0]
        if not isinstance(operands, (tuple, list)) or any(not isinstance(value, Node) for value in operands):
            continue
        result = node.meta.get("val")
        if not isinstance(result, Tensor) or result.dtype not in (bfloat16, float32) or result.device.type != "cpu":
            continue
        inputs = tuple(operand.meta.get("val") for operand in operands)
        if any(not isinstance(value, Tensor) or value.dtype != result.dtype or value.device.type != "cpu"
               for value in inputs):
            continue
        shapes = tuple(tuple(value.shape) for value in inputs)
        output_shape = tuple(result.shape)
        width = result.element_size()
        try:
            axis = concat_axis(node.args, node.kwargs, len(output_shape))
            aligned_concat_segments(shapes, output_shape, axis, width)
        except ValueError:
            continue
        sites[node.name] = dict(operands=[value.name for value in operands], axis=axis, width=width,
                                input_shapes=[list(shape) for shape in shapes], output_shape=list(output_shape))
    return sites


def _affine_view_sites(nodes, concats):
    from torch import Tensor, bfloat16, float32
    from torch.fx import Node

    from .affine_layout import VIEW_FAMILIES, view_geometry, view_segments

    sites = {}
    for node in nodes:
        target = str(node.target)
        if (node.op != "call_function" or target not in VIEW_FAMILIES or not node.args
                or not isinstance(node.args[0], Node)):
            continue
        operand, *args = node.args
        source, result = operand.meta.get("val"), node.meta.get("val")
        dtype = float32 if target == "aten.expand_as.default" else bfloat16
        if any(not isinstance(value, Tensor) or value.dtype != dtype or value.device.type != "cpu"
               for value in (source, result)):
            continue
        concat_reader = any(user.name in concats for user in node.users)
        if target == "aten.expand_as.default":
            if not concat_reader or len(args) != 1 or not isinstance(args[0], Node):
                continue
            other = args[0].meta.get("val")
            if not isinstance(other, Tensor):
                continue
            args = [tuple(other.shape)]
        elif target == "aten.select.int":
            if not any(str(user.target) == "aten.slice.Tensor" and any(
                    reader.name in concats for reader in user.users) for user in node.users):
                continue
        elif target == "aten.unsqueeze.default":
            if (str(operand.target) != "aten.slice.Tensor" or set(operand.users) != {node}
                    or operand.name not in sites):
                continue
        elif not concat_reader and not any(str(user.target) == "aten.unsqueeze.default" for user in node.users):
            continue
        shapes = tuple(source.shape), tuple(result.shape)
        try:
            geometry = view_geometry(target, *shapes, args, node.kwargs)
            if target != "aten.unsqueeze.default":
                view_segments(target, *shapes, geometry, source.element_size())
        except ValueError:
            continue
        sites[node.name] = dict(target=target, operand=operand.name, geometry=list(geometry),
                                input_shape=list(shapes[0]), output_shape=list(shapes[1]))
    return sites


def _repeat_reshape_sites(nodes):
    from torch import Tensor, bfloat16
    from torch.fx import Node

    from .layout_transport import repeat_reshape_source

    sites = {}
    for node in nodes:
        if (node.op != "call_function" or str(node.target) != "aten.reshape.default"
                or len(node.args) != 2 or node.kwargs):
            continue
        expand, reshape_sizes = node.args
        if (not isinstance(expand, Node) or str(expand.target) != "aten.expand.default"
                or len(expand.args) != 2 or set(expand.kwargs) - {"implicit"}
                or expand.kwargs.get("implicit", False) is not False):
            continue
        operand, expand_sizes = expand.args
        if not isinstance(operand, Node) or set(expand.users) != {node}:
            continue
        tensors = [value.meta.get("val") for value in (operand, expand, node)]
        if any(not isinstance(value, Tensor) or value.dtype != bfloat16 or value.device.type != "cpu"
               for value in tensors):
            continue
        shapes = tuple(tuple(value.shape) for value in tensors)
        try:
            repeat_reshape_source(*shapes, expand_sizes, reshape_sizes)
        except ValueError:
            continue
        sites[node.name] = dict(operand=operand.name, expand=expand.name,
                                shapes=[list(shape) for shape in shapes])
    return sites


def _quantizer_reference_sites(saved, archive):
    sites = quantizer_sites(archive)
    bound = {}
    for node in saved.graph.nodes:
        if node.op != "call_function" or str(node.target) != "atlas.quantize_act.default":
            continue
        results = {user.args[1]: user.name for user in node.users if user.target is operator.getitem}
        if (len(node.users) != 2 or results.keys() != {0, 1}
                or (site := sites.pop((results[0], results[1]), None)) is None):
            raise ValueError("captured quantizer differs from its serialized result binding")
        bound[node.name] = site
    if sites:
        raise ValueError("serialized quantizer is missing from the captured graph")
    return bound


def capture_authored(source, output):
    """Publish the typed capture and its source binding together in a fresh directory."""
    from m2m.capture import capture
    from m2m.ir.text import parse_module

    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not isinstance(source, ExportBundle):
        source = load_export(source)
    saved, inputs = load_saved_program(source)
    saved, receipt = atlas_fp8_adapter(
        saved, inputs, contract_bytes=(source.export_dir / "manifest.json").read_bytes(),
        policy_bytes=(source.export_dir / "policy.json").read_bytes(), authored=True,
    )
    live_nodes = _live_export_nodes(saved)
    candidates = {}
    if receipt["atlas"].get("reduction_precision") == "chip_bf16":
        from atlas_mlir.deploy_authored import deployment_design
        from .reduction_mapping import bind
        from xdsl.dialects import builtin

        live = {node.name: node for node in live_nodes}
        design = deployment_design(None)
        finite_softmax = _finite_softmax_sites(saved, inputs)
        rows = _reduction_candidates(saved, design, finite_softmax=finite_softmax)
        candidates = {name: item for name, item in rows.items() if name in live}
        sites = _staged_source_sites(saved, finite_softmax=finite_softmax)
        for name, item in candidates.items():
            sites[name] = source_family(item["target"]).name
            x = live[item["operand"]].meta["val"]
            score = str(x.dtype) == "torch.float32"
            typ = builtin.TensorType(builtin.f32 if score else builtin.bf16, tuple(x.shape))
            item["binding"] = bind(design, item.pop("mapping"), typ, item["cover"])
        receipt["atlas"]["staged_source_sites"] = sites
    receipt["atlas"]["vpu_literals"] = _vpu_literals(saved)
    if scales := _fp32_literal_sites(saved, QK_SCALE, check_qk_scale_source, single_use=True):
        receipt["atlas"]["qk_scale_sites"] = scales
    receipt["atlas"]["quantizer_reference_sites"] = _quantizer_reference_sites(saved, source.graph_path)
    calls = receipt["atlas"]["calls"]
    native_sites = {call["node_id"] for call in calls}
    source_results = {(value["node_id"], value["result_index"]) for call in calls for value in call["operands"]
                      if value["input_index"] is None and value["node_id"] not in native_sites}
    source_results.update((site, 0) for name, item in candidates.items()
                          for site in (name, item["operand"]) if site not in native_sites)
    if windows := window_sites(live_nodes):
        receipt["atlas"]["windows"] = windows
        for name, claim in windows.items():
            source_results.add((name, 0))
            if claim["source"] not in native_sites:
                source_results.add((claim["source"], 0))
    from .dense_alias import saved_sites

    if views := saved_sites(saved, live_nodes):
        receipt["atlas"]["dense_alias_sites"] = views
        for name, binding in views.items():
            source_results.update(((name, 0), (binding["operand"], 0)))
    if permutations := _permutation_sites(live_nodes):
        receipt["atlas"]["permutation_sites"] = permutations
        for name, binding in permutations.items():
            source_results.update(((name, 0), (binding["operand"], 0)))
    concats = _concat_sites(live_nodes)
    if concats:
        receipt["atlas"]["concat_sites"] = concats
        for name, binding in concats.items():
            source_results.add((name, 0))
            source_results.update((operand, 0) for operand in binding["operands"])
    if affine_views := _affine_view_sites(live_nodes, concats):
        receipt["atlas"]["affine_view_sites"] = affine_views
        for name, binding in affine_views.items():
            source_results.update(((name, 0), (binding["operand"], 0)))
    if repeats := _repeat_reshape_sites(live_nodes):
        receipt["atlas"]["repeat_reshape_sites"] = repeats
        for name, binding in repeats.items():
            source_results.update(((name, 0), (binding["expand"], 0), (binding["operand"], 0)))
    casts = _cast_sites(saved)
    if casts:
        receipt["atlas"]["fp32_cast_sites"] = casts
        source_results = sorted(set(source_results) | {(name, 0) for name in casts}
                                | {(entry["operand"], 0) for entry in casts.values() if entry["operand"] not in native_sites})
    if scales := _integral_exp2_sites(saved, live_nodes, casts):
        receipt["atlas"]["integral_exp2_sites"] = scales
        source_results = sorted(set(source_results) | {
            (name, 0) for site, entry in scales.items() for name in (site, entry["table"])})
    if binaries := _fp32_binary_sites(saved):
        receipt["atlas"]["fp32_binary_sites"] = binaries
        source_results = sorted(set(source_results) | {
            (name, 0) for entry in binaries.values() for name in entry["operands"] if name not in native_sites}
            | {(name, 0) for name, entry in binaries.items() if entry.get("narrow")})
    if products := _fp32_literal_sites(saved, FP32_MUL_ONE, check_fp32_mul_one_source):
        receipt["atlas"]["fp32_mul_one_sites"] = products
        source_results = sorted(set(source_results) | {(name, 0) for name in products.values()})
    proved = prove_constants(saved.graph, source_results)
    if gathers := gather_sites(saved.graph, proved):
        receipt["atlas"]["static_gathers"] = gathers
        source_results = sorted(set(source_results) | {
            (name, 0) for site, claim in gathers.items()
            for name in (site, claim["source"], *claim["indices"]) if name not in native_sites})
    if constants := fold_constants(saved, source_results, proved):
        receipt["atlas"]["folded_constants"] = constants
    unused_meta = [name for name, value in saved.state_dict.items() if value.is_meta]
    arguments = {spec.target for spec in saved.graph_signature.input_specs}
    if arguments.intersection(unused_meta):
        raise ValueError("authored capture cannot discard an input bound to meta state")
    for name in unused_meta:
        del saved.state_dict[name]
    saved.validate()
    config = ('schema = "m2m.workload"\nname = "atlas_authored"\n'
              'entry = "saved:forward"\n[environment]\ncpu_capability = "default"\n')
    with tempfile.TemporaryDirectory(prefix=".atlas-capture-", dir=output.parent) as temp:
        work = Path(temp)
        (work / "workload.toml").write_text(config)
        workload = _SavedWorkload("atlas_authored", work, "saved:forward", 0, {},
                                  config=tomllib.loads(config),
                                  programs=(Program("forward", saved, inputs, source_results=tuple(sorted(source_results))),))
        stage = work / "published"
        stage.mkdir()
        bundle = capture(workload, format="as_authored", out=stage / "bundle",
                         decompositions=decompositions(receipt["atlas"].get("reduction_precision")),
                         dialects=(Atlas,))
        model = bundle / "programs" / "forward" / "model.mlir"
        norms = _norm_literals(saved) | candidates
        receipt["atlas"]["norm_literals"] = norms
        orders = _host_orders(parse_module(model.read_text(), dialects=(Atlas,)), norms)
        source.verify_unchanged()
        binding = {"schema": "atlas.authored_capture.v1",
                   "bundle_sha256": digest(bundle / "bundle.json"),
                   "source_files": source.inventory, "adapter": receipt, "host_orders": orders}
        (stage / "source.json").write_text(json.dumps(binding, sort_keys=True, indent=2) + "\n")
        stage.rename(output)
    return output / "bundle"
