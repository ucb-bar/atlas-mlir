"""Use the OOT source dialect for the pinned exporter's native operator calls."""
import json
from functools import partial

from m2m.ir.decompositions import DecompResult, decompose_softmax, decompose_pow_tensor_scalar
from xdsl.dialects.builtin import StringAttr, TensorType, bf16

from .source_ops import PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp
from .reference_eval.source_io import SOFTMAX_TARGETS


def _lower(cls, operands, meta, name):
    schema = meta["_fx_schema"]
    source = meta["_fx_args"]
    ssa = meta["_fx_ssa_args"]
    args, literals = [], {}
    for i, formal in enumerate(schema.arguments):
        if i in ssa:
            args.append(ssa[i])
            continue
        if i < len(source):
            value = source[i]
        elif formal.name in meta["_fx_kwargs"]:
            value = meta["_fx_kwargs"][formal.name]
        elif formal.has_default_value():
            value = formal.default_value
        else:
            raise ValueError(f"{name}: unresolved argument {formal.name}")
        if not isinstance(value, (int, str, float, bool, type(None))):
            raise ValueError(f"{name}: unresolved tensor or unsupported literal {formal.name}")
        literals[formal.name] = value
    if args != list(operands):
        raise ValueError(f"{name}: tensor argument order differs from the native schema")
    if len(meta["_fx_result_types"]) != (2 if cls is QuantizeActOp else 1):
        raise ValueError(f"{name}: result arity differs from the native source operator")
    attrs = {"code_dtype": "uint8", "exponent_dtype": "int32", "weight_format": "atlas_e4m3",
             "m2m.schema": str(schema), "m2m.fx_node": name}
    attrs.update({"m2m.literal." + key: json.dumps(value, sort_keys=True, separators=(",", ":"))
                  for key, value in literals.items()})
    op = cls.create(operands=args, result_types=meta["_fx_result_types"],
                    attributes={key: StringAttr(value) for key, value in attrs.items()})
    op.verify()
    return DecompResult(ops=[op], result=op.results[0], results=list(op.results), region_ids=[])


def _softmax(precision, operands, meta, name):
    args = meta["_fx_args"]
    kwargs = meta["_fx_kwargs"]
    axis = args[1] if len(args) > 1 else kwargs.get("dim", -1)
    built = decompose_softmax(operands, meta, name)
    shape = operands[0].type.get_shape()
    if (type(axis) is int and shape and -len(shape) <= axis < len(shape)
            and len(meta["_fx_result_types"]) == 1 and built.result.type == meta["_fx_result_types"][0]):
        built.result.owner.attributes["prov.atlas_precision"] = StringAttr(precision)
        built.result.owner.attributes["prov.atlas_axis"] = StringAttr(str(axis % len(shape)))
    return built


def decompositions(precision=None):
    native_ops = (QuantizeActOp, QLinearOp, QConv2DOp, QKMatmulOp, PVMatmulOp)
    rows = {cls.name + ".default": partial(_lower, cls) for cls in native_ops}
    rows["aten.pow.Tensor_Scalar"] = _lower_pow
    if precision == "chip_bf16":
        rows.update({source: partial(_softmax, precision)
                     for source in SOFTMAX_TARGETS})
    return rows


def _lower_pow(operands, meta, name):
    args = meta["_fx_args"]
    exponent = args[1] if len(args) > 1 else meta["_fx_kwargs"].get("exponent")
    if len(args) == 1 and exponent is not None:
        meta = {**meta, "_fx_args": (*args, exponent)}
    result = decompose_pow_tensor_scalar(operands, meta, name)
    # The literal qualifies standalone BF16 rows. F32 squares also appear
    # inside the structurally matched RMSNorm decomposition.
    typ = result.result.type
    if isinstance(typ, TensorType) and typ.element_type == bf16 and type(exponent) in (int, float):
        result.result.owner.attributes["m2m.literal.exponent"] = StringAttr(json.dumps(exponent))
    return result
