"""Exact float source requests for the shared cast emitter."""
from atlas_mlir_native.exact_float_device import OPS
from atlas_mlir_native.native_support import TARGET_IDENTITY
from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps


def request(operation, count=35):
    src, dst = operation.split("_to_") if "_to_" in operation else (operation.split("_")[0],) * 2
    names = ("a", "b") if operation in ("bf16_add", "bf16_sub") else ("a",)
    operands = tuple(SemanticNode(name, "input", (), TensorType((count,), src, "raw-bit-pattern"),
                                  effect="input") for name in names)
    result = SemanticNode("out", operation, names, TensorType((count,), dst, "raw-bit-pattern"),
                          (("numeric_semantics", OPS[operation][2]),), index_maps=pointwise_identity_maps(1, len(names)))
    return KernelRequest((*operands, result), ("out",), ("external",),
                         tuple((name, "external") for name in names), TARGET_IDENTITY, lowering_policy="diagnostic")
