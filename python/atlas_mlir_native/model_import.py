"""Use the OOT source dialect for the pinned exporter's native operator calls."""
import json
from functools import partial

from m2m.ir.decompositions import DecompResult
from xdsl.dialects.builtin import StringAttr

from .source_ops import PVMatmulOp, QConv2DOp, QKMatmulOp, QLinearOp, QuantizeActOp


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


def decompositions():
    native_ops = (QuantizeActOp, QLinearOp, QConv2DOp, QKMatmulOp, PVMatmulOp)
    return {cls.name + ".default": partial(_lower, cls) for cls in native_ops}
