"""Atlas declares the deterministic operations Merlin may compute once."""
import unittest

from atlas_mlir_native.layout_rules import AtlasValueRules
from merlin.semantic_compiler.model import SemanticNode, TensorType, pointwise_identity_maps


def _node(op, attrs=(), effect="pure", inputs=("x",)):
    return SemanticNode("n", op, inputs, TensorType((2, 4), "i8", "signed-i8"), attrs,
                        effect=effect, index_maps=pointwise_identity_maps(2, len(inputs)) if op == "f32_to_bf16" else ())


class AtlasValueRulesTest(unittest.TestCase):
    def test_static_quantizer_outputs_and_exact_conversion_are_mergeable(self):
        rules = AtlasValueRules()
        self.assertTrue(rules.mergeable(_node("atlas.quantize_act.codes", (("mode", "static"),))))
        self.assertTrue(rules.mergeable(_node("atlas.quantize_act.exponent", (("mode", "static"),))))
        self.assertTrue(rules.mergeable(_node("f32_to_bf16")))

    def test_dynamic_quantizers_and_other_operations_are_not(self):
        rules = AtlasValueRules()
        self.assertFalse(rules.mergeable(_node("atlas.quantize_act.codes", (("mode", "dynamic"),))))
        self.assertFalse(rules.mergeable(_node("transpose")))
        self.assertFalse(rules.mergeable(_node("f32_to_bf16", inputs=("x", "y"))))


if __name__ == "__main__":
    unittest.main()
