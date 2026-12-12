"""Independent integer RNE oracle versus the selected primitive expression DAG."""

from dataclasses import replace
import json
import os
from pathlib import Path
import random
import tempfile
import unittest

from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.qualified_rne_add import input_spec, prepare_plan, prepare_source
from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
from merlin.compiler.semantic.reference import TensorValue, evaluate_graph


def source_request(dtype="bf16", shape=(32, 32), *, repeated=False):
    tensor = TensorType(shape, dtype, "raw-bit-pattern")
    inputs = (SemanticNode("a", "input", (), tensor, effect="input"),)
    if not repeated:
        inputs += (SemanticNode("b", "input", (), tensor, effect="input"),)
    result = SemanticNode("sum", dtype + "_add", ("a", "a" if repeated else "b"), tensor,
                          (("numeric_semantics", f"ieee754-{dtype}-add-rne-v1"),),
                          index_maps=pointwise_identity_maps(len(shape), 2))
    return KernelRequest((*inputs, result), (result.id,), ("external",),
                         tuple((node.id, "external") for node in inputs), TARGET_IDENTITY, "diagnostic")


def integer_rne_add(left, right):
    """Exact integer-aligned BF16 sum, then one independent ties-even rounding."""
    def component(code):
        magnitude = code & 0x7FFF
        return ((128 + (magnitude & 127)) * (-1 if code & 0x8000 else 1),
                (magnitude >> 7) - 134) if magnitude else (0, -133)

    a, ae = component(left)
    b, be = component(right)
    exponent = min(ae, be)
    total = (a << (ae - exponent)) + (b << (be - exponent))
    if not total:
        return 0x8000 if left == right == 0x8000 else 0
    sign = 0x8000 if total < 0 else 0
    magnitude = abs(total)
    shift = magnitude.bit_length() - 8
    if shift > 0:
        significand, remainder = divmod(magnitude, 1 << shift)
        half = 1 << (shift - 1)
        significand += remainder > half or remainder == half and bool(significand & 1)
    else:
        significand = magnitude << -shift
    if significand == 256:
        significand = 128
        shift += 1
    return sign | ((exponent + shift + 134) << 7) | (significand - 128)


def evaluate_body(body, pairs):
    """Interpret selected primitive nodes only; no composite RNE callback exists."""
    from atlas_mlir_native.reference import (
        evaluate_bf16_binary_rne, evaluate_bf16_binary_zero, evaluate_bf16_max,
        evaluate_bf16_recip, evaluate_bf16_tanh,
    )

    callbacks = {
        (op, "raw-bit-pattern"): callback for ops, callback in (
            (("add_bf16_rne", "sub_bf16_rne"), evaluate_bf16_binary_rne),
            (("mul_bf16_zero",), evaluate_bf16_binary_zero),
            (("max_bf16",), evaluate_bf16_max),
            (("recip_bf16_bounded",), evaluate_bf16_recip),
            (("tanh_bf16",), evaluate_bf16_tanh),
        ) for op in ops
    }
    expected_inputs = [node for node in body.nodes if node.effect == "input"]
    tensor = body.nodes[-1].type
    padded = tuple(pairs) + ((0, 0),) * (1024 - len(pairs))
    inputs = {node.id: TensorValue(tensor, tuple(pair[i] for pair in padded))
              for i, node in enumerate(expected_inputs)}
    constants = {
        binding.node_id: TensorValue(tensor, tuple(int.from_bytes(bytes.fromhex(binding.data_hex)[i:i + 2], "little")
                                                  for i in range(0, len(binding.data_hex) // 2, 2)))
        for binding in body.constants
    }
    return evaluate_graph(body, inputs, constants=constants, primitives=callbacks)[0].elements[:len(pairs)]


class RneAddTest(unittest.TestCase):
    def test_source_precision_is_explicit_and_domain_is_bounded(self):
        import numpy as np

        for dtype in ("f32", "bf16"):
            precision = prepare_source(source_request(dtype, (3, 7)))
            self.assertEqual(precision.record()["arithmetic"], "ieee754-bf16-add-rne-v1")
            self.assertEqual(prepare_plan(precision.request).tile_shape, (32, 32))
            self.assertTrue(precision.record()["qualification"].startswith(
                "conditional_source_equivalence" if dtype == "bf16" else "diagnostic_precision_change"))
        input_spec().encode(np.array([0, -0.0, 2.0**-32, -(2.0**32)], dtype=np.float32))
        for value in (2.0**-33, 2.0**33, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                input_spec().encode(np.array([value], dtype=np.float32))
        source = source_request()
        for node in (replace(source.nodes[-1], op="bf16_sub"),
                     replace(source.nodes[-1], attrs=(("numeric_semantics", "chop"),))):
            with self.assertRaises(ValueError):
                prepare_source(replace(source, nodes=(*source.nodes[:-1], node)))
        repeated = prepare_source(source_request(repeated=True))
        self.assertEqual(len(repeated.operand_specs), 1)
        self.assertEqual(len([node for node in prepare_plan(repeated.request).body_request().nodes
                              if node.effect == "input"]), 1)

    def test_body_uses_only_existing_provider_admitted_primitives(self):
        from atlas_mlir_native.binding import _bf16_tile_request

        body = prepare_plan(prepare_source(source_request()).request).body_request()
        self.assertTrue(_bf16_tile_request(body))
        self.assertNotIn("rne_add_bf16", {node.op for node in body.nodes})
        self.assertEqual({node.op for node in body.nodes if node.effect == "pure"},
                         {"add_bf16_rne", "sub_bf16_rne", "mul_bf16_zero", "max_bf16",
                          "recip_bf16_bounded", "tanh_bf16"})

    def test_pointwise_requires_explicit_add_policy_and_preserves_streaming(self):
        from atlas_mlir_native.pointwise import (
            is_pointwise_request, prepare_execution_plan, prepare_source as pointwise_source,
        )
        from atlas_mlir_native.qualified_rne_add import RNE_ADD_POLICY

        for dtype in ("f32", "bf16"):
            source = source_request(dtype, (128, 2048))
            precision = pointwise_source(source, rne_add_policy=RNE_ADD_POLICY)
            self.assertTrue(is_pointwise_request(precision.request))
            full, device, streaming = prepare_execution_plan(precision.request)
            self.assertIsNotNone(streaming)
            self.assertEqual(full.body_request().digest(), device.body_request().digest())
            with self.assertRaisesRegex(ValueError, "RNE add precision policy"):
                pointwise_source(source, rne_add_policy="chop")
        self.assertEqual(pointwise_source(source_request("f32")).request.nodes[-1].op,
                         "add_bf16_rne")

    def test_edge_cases_ties_cancellation_and_signed_zero(self):
        pairs = [(a, b) for a in (0, 0x8000) for b in (0, 0x8000)]
        for exponent in (-32, -1, 0, 1, 31):
            base = (exponent + 127) << 7
            half_ulp = (exponent - 8 + 127) << 7
            for fraction in (0, 1, 2, 63, 64, 126, 127):
                code = base | fraction
                pairs += [(code, half_ulp), (code, half_ulp - 1), (code, half_ulp + 1),
                          (code | 0x8000, half_ulp | 0x8000),
                          (code, code | 0x8000), (code, (code - 1) | 0x8000),
                          (code | 0x8000, code - 1), (code, 0), (0x8000, code)]
        # Tiny tie operands below the stated input floor are excluded.
        pairs = [(a, b) for a, b in pairs if all(
            not code & 0x7FFF or 0x2F80 <= code & 0x7FFF <= 0x4F80 for code in (a, b))]
        body = prepare_plan(prepare_source(source_request()).request).body_request()
        actual = evaluate_body(body, pairs)
        self.assertEqual(actual, tuple(integer_rne_add(a, b) for a, b in pairs))
        self.assertEqual(actual[:4], (0, 0, 0, 0x8000))

    def test_random_bounded_pairs_and_exponent_gap_extremes(self):
        rng = random.Random(812749)
        codes = [0, 0x8000, *(sign | code for sign in (0, 0x8000)
                            for code in range(0x2F80, 0x4F81))]
        pairs = [(rng.choice(codes), rng.choice(codes)) for _ in range(4096)]
        pairs += [(a, b) for a in (0x2F80, 0x2FFF, 0x4F00, 0x4F80, 0xAF80, 0xCFFF, 0xCF80)
                  for b in (0x2F80, 0x2FFF, 0x4F00, 0x4F80, 0xAF80, 0xCFFF, 0xCF80)]
        body = prepare_plan(prepare_source(source_request()).request).body_request()
        for offset in range(0, len(pairs), 1024):
            chunk = pairs[offset:offset + 1024]
            with self.subTest(offset=offset):
                actual = evaluate_body(body, chunk)
                for i, ((a, b), code) in enumerate(zip(chunk, actual, strict=True)):
                    self.assertEqual(code, integer_rne_add(a, b), (offset + i, hex(a), hex(b), hex(code)))

    def test_every_significand_at_and_around_midpoint(self):
        pairs = []
        for exponent in (-24, -1, 0, 24, 31):
            for fraction in range(128):
                code = ((exponent + 127) << 7) | fraction
                half = (exponent - 8 + 127) << 7
                for delta in (-1, 0, 1):
                    smaller = half + delta
                    if smaller < 0x2F80:
                        continue
                    for left_sign in (0, 0x8000):
                        for right_sign in (0, 0x8000):
                            pairs.append((code | left_sign, smaller | right_sign))
        body = prepare_plan(prepare_source(source_request()).request).body_request()
        for offset in range(0, len(pairs), 1024):
            chunk = pairs[offset:offset + 1024]
            actual = evaluate_body(body, chunk)
            for (a, b), code in zip(chunk, actual, strict=True):
                self.assertEqual(code, integer_rne_add(a, b), (hex(a), hex(b), hex(code)))

    def test_opposite_sign_residual_above_half_must_not_become_an_even_tie(self):
        # Real prefill residual pairs: the exact positive residual has nine
        # significand bits and chopping it incorrectly manufactured a tie.
        pairs = []
        for a, b in ((0xB8FF, 0x3D09), (0x387F, 0xBCC9)):
            pairs.extend(((a, b), (b, a), (a ^ 0x8000, b ^ 0x8000), (b ^ 0x8000, a ^ 0x8000)))
        body = prepare_plan(prepare_source(source_request()).request).body_request()
        actual = evaluate_body(body, pairs)
        for (a, b), observed in zip(pairs, actual, strict=True):
            self.assertEqual(observed, integer_rne_add(a, b), (hex(a), hex(b), hex(observed)))

    @unittest.skipUnless(os.environ.get("ATLAS_RNE_ADD_COMPILE") == "1", "select targeted native RNE add compile")
    def test_native_compilation_and_source_c_package(self):
        from atlas_mlir_native.binding import AtlasNativeBinding
        from atlas_mlir_native.pointwise import plan_abi, prepare_source as pointwise_source
        from atlas_mlir_native.pointwise_c import prepare_c_package
        from atlas_mlir_native.qualified_rne_add import RNE_ADD_POLICY
        from merlin.compiler.semantic.search.exploration import SearchLimits
        from test_looped_mnk import ROOT, build_snapshot

        def check(root):
            root.mkdir(parents=True, exist_ok=True)
            snapshot = build_snapshot(root)
            source = source_request()
            precision = pointwise_source(source, rne_add_policy=RNE_ADD_POLICY)
            abi = plan_abi(precision.request)
            compiled = root / "compiled"
            manifest = AtlasNativeBinding.compile(
                snapshot, precision.request, fixed_inputs=abi["fixed_inputs"],
                fixed_outputs=tuple(abi["fixed_outputs"]), target_source=ROOT,
                destination=compiled,
                limits=SearchLimits(candidate_nodes=256, candidates=64, orders_per_candidate=4,
                                    wall_timeout_s=180),
            )
            self.assertEqual(manifest["engine"], "merlin_native")
            pure = [node for node in prepare_plan(precision.request).body_request().nodes if node.effect == "pure"]
            self.assertEqual(len(manifest["selected_body_descriptor"]), len(pure))
            record, files = prepare_c_package(source, compiled, "pointwise", target_source=ROOT,
                                               runtime_linkage="embedded", rne_add_policy=RNE_ADD_POLICY)
            self.assertEqual(record["input_node_ids"], ["a", "b"])
            self.assertEqual(record["precision_plan"]["output_conversion"], "bf16-bit-preserving")
            package = root / "package"
            package.mkdir()
            for name, data in files.items():
                path = package / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (root / "source-c-package.json").write_text(json.dumps(record, indent=2) + "\n")

        selected = os.environ.get("ATLAS_RNE_ADD_ARTIFACT_ROOT")
        if selected:
            check(Path(selected))
        else:
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as directory:
                check(Path(directory))


if __name__ == "__main__":
    unittest.main()
