"""Capture an authenticated native Atlas export as a model2MLIR bundle."""

from dataclasses import dataclass
import json
from math import copysign, prod
import operator
from pathlib import Path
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
from .authored_rmsnorm import rms_norm_body
from .export_loader import ExportBundle, load_export
from .families import bf16_literal_word, source_family
from .mixed import digest
from .model_import import decompositions
from .reference_eval.evaluator import check_staged_source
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


def _staged_source_sites(saved):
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
        output = node.meta.get("val")
        results = output if isinstance(output, (tuple, list)) else (output,)
        if not all(isinstance(value, Tensor) for value in results):
            continue
        source = dict(target=target, result_container=isinstance(output, list), results=[
            dict(dtype=str(value.dtype).removeprefix("torch."), shape=list(value.shape), device=str(value.device))
            for value in results
        ])
        data = node.args[0] if node.args else None
        data = data.meta.get("val") if isinstance(data, Node) else None
        operands = map_arg((node.args, node.kwargs), lambda arg: arg.meta.get("val"))
        try:
            check_staged_source(source, tuple(data.shape) if isinstance(data, Tensor) else None,
                                (str(value.dtype).removeprefix("torch.")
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
    if receipt["atlas"].get("reduction_precision") == "chip_bf16":
        receipt["atlas"]["staged_source_sites"] = _staged_source_sites(saved)
    receipt["atlas"]["vpu_literals"] = _vpu_literals(saved)
    receipt["atlas"]["quantizer_reference_sites"] = _quantizer_reference_sites(saved, source.graph_path)
    calls = receipt["atlas"]["calls"]
    native_sites = {call["node_id"] for call in calls}
    source_results = sorted({(value["node_id"], value["result_index"])
                             for call in calls for value in call["operands"]
                             if value["input_index"] is None and value["node_id"] not in native_sites})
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
                                  programs=(Program("forward", saved, inputs, source_results=tuple(source_results)),))
        stage = work / "published"
        stage.mkdir()
        bundle = capture(workload, format="as_authored", out=stage / "bundle",
                         decompositions=decompositions(receipt["atlas"].get("reduction_precision")),
                         dialects=(Atlas,))
        model = bundle / "programs" / "forward" / "model.mlir"
        norms = _norm_literals(saved)
        receipt["atlas"]["norm_literals"] = norms
        orders = _host_orders(parse_module(model.read_text(), dialects=(Atlas,)), norms)
        source.verify_unchanged()
        binding = {"schema": "atlas.authored_capture.v1",
                   "bundle_sha256": digest(bundle / "bundle.json"),
                   "source_files": source.inventory, "adapter": receipt, "host_orders": orders}
        (stage / "source.json").write_text(json.dumps(binding, sort_keys=True, indent=2) + "\n")
        stage.rename(output)
    return output / "bundle"
