"""A BF16-publishing pointwise producer fuses into its static activation quantizers."""
import unittest

from atlas_mlir_native import pointwise_quantize_chain as chain
from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.pointwise import BF16_BINARY_MODES, prepare_execution_plan, prepare_source, virtual_program
from merlin.compile.semantic_regions import extract_semantic_region
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps

RAW = "raw-bit-pattern"


def _quant(name, x, shape, static_exp):
    attrs = (("code_dtype", "uint8"), ("dequantization", "e4m3(code)*2^exponent"), ("exponent_dtype", "int32"),
             ("mode", "static"), ("reduce", "tensor"), ("rows", 1), ("rule", "ref"),
             ("semantic_kind", "static_activation_quantizer"), ("static_exp", static_exp), ("tag", ""),
             ("weight_format", "atlas_e4m3"))
    return (SemanticNode(name + "c", "atlas.quantize_act.codes", (x,), TensorType(shape, "i8", "signed-i8"), attrs),
            SemanticNode(name + "e", "atlas.quantize_act.exponent", (x,), TensorType((), "i32", "i32-wrap-k-ascending"), attrs))


def source(*, exps=(-6,), dtype="bf16", extra_reader=False, shape=(50, 720)):
    x = SemanticNode("x", "input", (), TensorType(shape, "f32", RAW), effect="input")
    w = SemanticNode("w", "input", (), TensorType(shape, "f32", RAW), effect="input")
    p = SemanticNode("p", "f32_mul", ("x", "w"), TensorType(shape, dtype, RAW),
                     (("numeric_semantics", "ieee754-f32-mul-rne-v1"),), index_maps=pointwise_identity_maps(2, 2))
    nodes, outputs = [x, w, p], []
    for index, exp in enumerate(exps):
        pair = _quant(f"q{index}", "p", shape, exp)
        nodes += pair
        outputs += [node.id for node in pair]
    if extra_reader:
        nodes.append(SemanticNode("f", "copy", ("p",), TensorType(shape, dtype, RAW), index_maps=pointwise_identity_maps(2, 1)))
        outputs.append("f")
    return KernelRequest(tuple(nodes), tuple(outputs), ("external",) * len(outputs),
                         (("x", "external"), ("w", "external")), TARGET_IDENTITY, lowering_policy="diagnostic")


class PointwiseQuantizeChainTest(unittest.TestCase):
    def group(self, **kwargs):
        s = source(**kwargs)
        with codegen_options(CodegenOptions(io_memory_bytes=1 << 26)):  # the flow's I/O window
            return chain.prepare(extract_semantic_region(s, chain.candidate(s, "p")))

    def test_admits_narrowed_producer_with_every_quantizer(self):
        group = self.group(exps=(-6, -6, 200))
        self.assertEqual([q[3] for q in group.quantizers], [121, 121, 254])
        self.assertEqual(group.code_bytes, group.plan.packed_bytes // 2)
        program = chain.virtual_group(group, next(iter(BF16_BINARY_MODES)))
        self.assertEqual(program.count('"atlas.virtual_raw_pack_fp8"'), 2)  # one PACK per distinct scale
        self.assertEqual(program.count('"atlas.virtual_dma_store_fp8"'), 3)
        self.assertNotIn("virtual_dma_store_bf16", program)

    def test_refuses_other_readers_and_widened_results(self):
        with self.assertRaises(ValueError):
            chain.candidate(source(extra_reader=True), "p")
        with self.assertRaises(ValueError):
            chain.candidate(source(dtype="f32"), "p")

    def test_default_loop_is_unchanged_without_tail(self):
        s = source()
        precision = prepare_source(extract_semantic_region(s, ("p",)))
        _, plan, _ = prepare_execution_plan(precision.request)
        descriptor = next(iter(BF16_BINARY_MODES))
        text = virtual_program(plan, [0x80000000, 0x80100000], 0x80200000, descriptor)
        self.assertIn('"atlas.virtual_dma_store_bf16"(%s2,%r,%op,%bytes)', text)
        self.assertIn("%on = arith.addi %op, %bytes : i32", text)
        self.assertNotIn("%ostep", text)


if __name__ == "__main__":
    unittest.main()
