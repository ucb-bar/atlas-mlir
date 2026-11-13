"""Single-reader pointwise DAGs fuse into one tile loop with on-device admission."""
import unittest

from atlas_mlir_native import pointwise_vmem_chain as vmem
from atlas_mlir_native.binding import TARGET_IDENTITY
from merlin.compile.semantic_regions import extract_semantic_region
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps

from test_pointwise_quantize_chain import _quant

RAW = "raw-bit-pattern"
SHAPE = (50, 720)


def _op(name, op, inputs, dtype="f32"):
    return SemanticNode(name, op, inputs, TensorType(SHAPE, dtype, RAW),
                        (("numeric_semantics", f"ieee754-f32-{op[4:]}-rne-v1"),), index_maps=pointwise_identity_maps(2, 2))


def source(*, quantized=True, extra_reader=False):
    ins = [SemanticNode(k, "input", (), TensorType(SHAPE, "f32", RAW), effect="input") for k in ("x", "y", "w")]
    nodes = [*ins, _op("a", "f32_mul", ("x", "y")), _op("b", "f32_mul", ("a", "w"), "bf16" if quantized else "f32")]
    outputs = ["b"]
    if quantized:
        nodes += _quant("q", "b", SHAPE, -6)
        outputs = ["qc", "qe"]
    if extra_reader:
        nodes.append(SemanticNode("f", "copy", ("a",), TensorType(SHAPE, "f32", RAW), index_maps=pointwise_identity_maps(2, 1)))
        outputs.append("f")
    return KernelRequest(tuple(nodes), tuple(outputs), ("external",) * len(outputs),
                         tuple((k, "external") for k in ("x", "y", "w")), TARGET_IDENTITY, lowering_policy="diagnostic")


class PointwiseVmemChainTest(unittest.TestCase):
    def prepare(self, s):
        free = {node.id for node in s.nodes if node.effect == "pure"}
        keys = vmem.candidate(s, "b", free)
        with codegen_options(CodegenOptions(io_memory_bytes=1 << 26)):
            return keys, vmem.prepare(extract_semantic_region(s, keys))

    def test_quantized_terminal_checks_the_internal_edge(self):
        keys, group = self.prepare(source())
        self.assertEqual(keys, ("a", "b", "qc", "qe"))
        self.assertEqual(group.operands, ((("view", 0), ("view", 1)), (("stage", 0), ("view", 2))))
        program = vmem.virtual_group(group, (("binary", "mul"), ("binary", "mul")))
        for text in ('kind = "row_max"', 'kind = "min"', "bits = 24448", '"atlas.virtual_dma_store_fp8"'):
            self.assertIn(text, program)
        self.assertNotIn('"atlas.virtual_dma_store_bf16"(%', program.split("^done")[0])

    def test_store_terminal_and_refusals(self):
        _, group = self.prepare(source(quantized=False))
        self.assertEqual(group.output_bytes, group.plans[-1].packed_bytes)
        with self.assertRaises(ValueError):
            vmem.candidate(source(extra_reader=True), "b", {"a", "b"})
        with self.assertRaises(ValueError):
            vmem.candidate(source(), "b", {"b", "qc", "qe"})  # producer not free


if __name__ == "__main__":
    unittest.main()
