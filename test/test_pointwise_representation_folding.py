"""BF16-exact Atlas pointwise producers fold through movement instead of f32->bf16 conversion."""
from dataclasses import replace
import os
from pathlib import Path
import unittest

from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.layout_rules import AtlasRepresentationRules
from atlas_mlir_native.pointwise import NarrowedPrecision, narrowed_f32_twin, prepare_source
from merlin.semantic_compiler.model import IndexMap, KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
from merlin.semantic_compiler.representation_folding import fold_representations, verify_representation_folding

RAW = "raw-bit-pattern"
ROOT = Path(__file__).resolve().parents[1]


def _t(shape, dtype):
    return TensorType(shape, dtype, RAW)


def chain(op="f32_mul", extra_reader=False):
    """x*w (Atlas pointwise, BF16-computed) -> transpose -> f32_to_bf16 -> BF16 consumer."""
    x = SemanticNode("x", "input", (), _t((64, 96), "f32"), effect="input")
    w = SemanticNode("w", "input", (), _t((64, 96), "f32"), effect="input")
    p = SemanticNode("p", op, ("x", "w"), _t((64, 96), "f32"),
                     (("numeric_semantics", f"ieee754-f32-{op[4:]}-rne-v1"),), index_maps=pointwise_identity_maps(2, 2))
    swap = IndexMap(2, ((0, 1), (1, 0)), (0, 0))
    t = SemanticNode("t", "transpose", ("p",), _t((96, 64), "f32"), index_maps=(swap, pointwise_identity_maps(2, 1)[-1]))
    n = SemanticNode("n", "f32_to_bf16", ("t",), _t((96, 64), "bf16"),
                     (("numeric_semantics", "f32-to-bf16-rne-v1"),), index_maps=pointwise_identity_maps(2, 1))
    y = SemanticNode("y", "bf16_mul", ("n", "n"), _t((96, 64), "bf16"),
                     (("numeric_semantics", "ieee754-bf16-mul-rne-v1"),), index_maps=pointwise_identity_maps(2, 2))
    nodes, outputs = [x, w, p, t, n, y], ["y"]
    if extra_reader:
        nodes.append(SemanticNode("f", "copy", ("p",), _t((64, 96), "f32"), index_maps=pointwise_identity_maps(2, 1)))
        outputs.append("f")
    return KernelRequest(tuple(nodes), tuple(outputs), ("external",) * len(outputs),
                         (("x", "external"), ("w", "external")), TARGET_IDENTITY, lowering_policy="diagnostic")


def region(op="f32_mul", dtype="bf16"):
    x = SemanticNode("x", "input", (), _t((64, 96), "f32"), effect="input")
    w = SemanticNode("w", "input", (), _t((64, 96), "f32"), effect="input")
    p = SemanticNode("p", op, ("x", "w"), _t((64, 96), dtype),
                     (("numeric_semantics", f"ieee754-f32-{op[4:]}-rne-v1"),), index_maps=pointwise_identity_maps(2, 2))
    return KernelRequest((x, w, p), ("p",), ("external",), (("x", "external"), ("w", "external")),
                         TARGET_IDENTITY, lowering_policy="diagnostic")


class PointwiseRepresentationFoldingTest(unittest.TestCase):
    def test_atlas_pointwise_producers_fold_through_movement(self):
        rules = AtlasRepresentationRules()
        for op in ("f32_mul", "f32_add", "f32_sub"):
            with self.subTest(op=op):
                source = chain(op)
                folded, receipt = fold_representations(source, rules)
                self.assertEqual([node.op for node in folded.nodes], ["input", "input", op, "transpose", "bf16_mul"])
                self.assertEqual(folded.node("p").type.dtype, "bf16")
                self.assertEqual(folded.node("t").type.dtype, "bf16")
                self.assertEqual(folded.node("y").inputs, ("t", "t"))
                self.assertEqual(verify_representation_folding(folded, receipt, rules).digest(), source.digest())

    def test_other_f32_readers_or_semantics_block_the_fold(self):
        rules = AtlasRepresentationRules()
        source = chain(extra_reader=True)
        self.assertEqual(fold_representations(source, rules)[0].digest(), source.digest())
        odd = replace(source, nodes=tuple(replace(node, attrs=(("numeric_semantics", "other"),)) if node.id == "p" else node
                                          for node in source.nodes))
        self.assertFalse(rules.bf16_exact(odd.node("p")))
        self.assertEqual(fold_representations(odd, rules)[0].digest(), odd.digest())

    def test_narrowed_producer_keeps_its_f32_twin_device_request(self):
        for op in ("f32_mul", "f32_sub"):
            with self.subTest(op=op):
                narrowed = region(op)
                twin = narrowed_f32_twin(narrowed)
                self.assertEqual(twin.digest(), region(op, "f32").digest())
                precision = prepare_source(narrowed)
                base = prepare_source(twin)
                self.assertIsInstance(precision, NarrowedPrecision)
                self.assertEqual(precision.request.digest(), base.request.digest())
                self.assertEqual(precision.operand_specs, base.operand_specs)
                record = precision.record()
                self.assertTrue(record["output_conversion"].startswith("bf16-narrowed"))
                self.assertEqual(record["source_request_digest"], narrowed.digest())
                self.assertIsNone(narrowed_f32_twin(twin))


if __name__ == "__main__":
    unittest.main()
