"""Capture an authenticated native Atlas export as a model2MLIR bundle."""

from dataclasses import dataclass
import json
from math import copysign, prod
from pathlib import Path
import tempfile
import tomllib
from types import SimpleNamespace

from m2m.ir import cpu_reduction
from m2m.ir.cpu_reduction import avx512_bf16_matvec, default_x86_inner_sum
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
from .export_loader import ExportBundle, load_export
from .mixed import digest
from .model_import import decompositions
from .reference_eval.source_io import (
    AVX512_BF16_MATVEC, CAPTURED_F32_MATMUL, CAPTURED_F32_MEAN, DEFAULT_X86_F32_MEAN,
    MEAN_TARGETS,
)
from .source_ops import Atlas


_CPU_REDUCTION_SHA256 = frozenset({
    "2b09038b913449dcafd0ef68c710f74f5288ece1b3c4588cdbaad4ab4f6be222",
    "dc24c93230a3417ebe1adcbe08234e23397fe07cd16508d5ccd9bb52ddddab31",
    "7017c40c39118a38bb8960e1f4bd1b0dc8abc6b4caa91f9c506e4811a5e38cf0",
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


def _host_orders(module):
    by_site = {}
    for op in module.walk():
        target = op.attributes.get("prov.aten")
        if not isinstance(target, StringAttr) or target.data not in MEAN_TARGETS | {
                "aten.mm.default", "aten.matmul.default", "aten.bmm.default"}:
            continue
        sites = op.attributes.get("prov.original_sites")
        if sites is None or len(sites) != 1:
            raise ValueError(f"ambiguous source site for captured {target.data} order")
        by_site.setdefault((target.data, sites.data[0].data), []).append(op)

    orders = {}
    for (target, site), ops in by_site.items():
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
        policy_bytes=(source.export_dir / "policy.json").read_bytes(),
    )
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
                         decompositions=decompositions(), dialects=(Atlas,))
        model = bundle / "programs" / "forward" / "model.mlir"
        orders = _host_orders(parse_module(model.read_text(), dialects=(Atlas,)))
        source.verify_unchanged()
        binding = {"schema": "atlas.authored_capture.v1",
                   "bundle_sha256": digest(bundle / "bundle.json"),
                   "source_files": source.inventory, "adapter": receipt, "host_orders": orders}
        (stage / "source.json").write_text(json.dumps(binding, sort_keys=True, indent=2) + "\n")
        stage.rename(output)
    return output / "bundle"
