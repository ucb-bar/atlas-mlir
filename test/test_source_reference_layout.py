"""Source layout operations in the independent reference keep their bits wherever the plan places them.

torch is the oracle here only for the expected bits; the evaluator under test never imports it.
"""

from unittest import TestCase, main

import numpy as np
import pytest
import torch

from atlas_mlir_native.reference_eval import EvaluationError, evaluate, host
from atlas_mlir_native.reference_eval.evaluator import Tensor
from atlas_mlir_native.reference_eval.decisions import SelectedDecisions


def _value(node, index=0):
    return {"node_id": node, "value_id": f"{node}:v{index}"}


def _input(name, dtype, shape):
    return {"id": name, "op": "placeholder", "target": name, "input_kind": "USER_INPUT",
            "results": [{"id": f"{name}:v0", "dtype": dtype, "shape": list(shape), "device": "cpu"}]}


def _call(name, target, args, dtype, shape):
    return {"id": name, "op": "call_function", "target": target, "args": args, "kwargs": {},
            "results": [{"id": f"{name}:v0", "dtype": dtype, "shape": list(shape), "device": "cpu"}]}


def _output(name):
    return {"id": "out", "op": "output", "target": "output", "args": [_value(name)], "kwargs": {}, "results": []}


def _layout_only(placement):
    """Selected decisions whose only row for node e is a layout in a region with the given placement."""
    decisions = SelectedDecisions.__new__(SelectedDecisions)
    decisions._by_node = {"e": [{"id": "r0", "implementation": "source_layout", "placement": placement}]}
    decisions._bindings = {}
    decisions.record = {"applied": {}}
    return decisions


@pytest.mark.parametrize(("target", "literals"), [
    ("aten.permute.default", [[1, 0, 2]]),
    ("aten.transpose.int", [-3, -2]),
])
def test_authored_permutation_claim_binds_the_source_axes(target, literals):
    shape = (2, 2, 16)
    words = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) * 0x111
    words[0, 1, :4] = [0x8000, 0x7f81, 0x0001, 0xff80]
    graph = [_input("x", "bfloat16", shape),
             _call("p", target, [_value("x"), *literals], "bfloat16", shape), _output("p")]
    rules = {"device_source_sites": {"p:v0": "permute"}, "device_permutations": {"p:v0": [1, 0, 2]}}
    result = evaluate(graph, {}, {"x": words}, rules)
    np.testing.assert_array_equal(result.outputs.raw, words.transpose((1, 0, 2)))

    for axes in ([0, 1, 2], [True, 0, 2], None):
        rules["device_permutations"]["p:v0"] = axes
        with pytest.raises(EvaluationError, match="claimed device permutation differs"):
            evaluate(graph, {}, {"x": words}, rules)


def test_authored_permutation_requires_whole_aligned_byte_runs():
    from atlas_mlir_native.layout_transport import aligned_permutation_segment

    plan = aligned_permutation_segment((2, 3, 1, 16), (3, 2, 1, 16), (1, 0, 2, 3))
    assert plan["mode"] == "dma" and plan["block_bytes"] == 32
    assert plan["source_strides"] == [32, 96] and plan["output_strides"] == [64, 32]
    with pytest.raises(ValueError, match="whole aligned DMA runs"):
        aligned_permutation_segment((2, 3, 15), (3, 2, 15), (1, 0, 2))
    with pytest.raises(ValueError, match="complete dimension permutation"):
        aligned_permutation_segment((2, 3, 16), (2, 3, 16), (1, 0, 2))


@pytest.mark.parametrize("extra_reader", [None, "p", "u", "e"])
def test_authored_repeat_fold_binds_the_exclusive_source_permutation(extra_reader):
    x = np.arange(2 * 3 * 16, dtype=np.uint16).reshape(2, 3, 16) * 109
    y = x ^ 0x8080
    graph = [_input("x", "bfloat16", x.shape), _input("y", "bfloat16", y.shape),
             _call("p", "aten.transpose.int", [_value("x"), 0, 1], "bfloat16", (3, 2, 16)),
             _call("q", "aten.transpose.int", [_value("y"), 0, 1], "bfloat16", (3, 2, 16)),
             _call("u", "aten.unsqueeze.default", [_value("p"), 1], "bfloat16", (3, 1, 2, 16)),
             _call("e", "aten.expand.default", [_value("u"), [3, 4, 2, 16]], "bfloat16", (3, 4, 2, 16)),
             _call("r", "aten.reshape.default", [_value("e"), [12, 2, 16]], "bfloat16", (12, 2, 16)),
             _output("r")]
    rules = {"device_source_sites": {"p:v0": "permute", "r:v0": "repeat_reshape"},
             "device_permutations": {"p:v0": [1, 0, 2]},
             "device_repeat_reshape_inputs": {"r:v0": [3, 1, 2, 16]},
             "device_repeat_reshape_permutations": {"r:v0": "p:v0"}}
    inputs = {"x": x, "y": y}
    if extra_reader is not None:
        graph[-1]["args"] = [[_value("r"), _value(extra_reader)]]
        with pytest.raises(EvaluationError, match="exclusive"):
            evaluate(graph, {}, inputs, rules)
        return

    result = evaluate(graph, {}, inputs, rules)
    np.testing.assert_array_equal(result.outputs.raw, np.repeat(x.transpose(1, 0, 2), 4, axis=0))

    rules["device_source_sites"] = {"q:v0": "permute", "r:v0": "repeat_reshape"}
    rules["device_permutations"] = {"q:v0": [1, 0, 2]}
    rules["device_repeat_reshape_permutations"] = {"r:v0": "q:v0"}
    with pytest.raises(EvaluationError, match="needs the claimed permutation as its exclusive source"):
        evaluate(graph, {}, inputs, rules)


def test_authored_concat_claim_binds_axis_and_whole_dma_runs():
    x = (np.arange(32, dtype=np.uint16) * 0x111).reshape(2, 16)
    y = (np.arange(64, dtype=np.uint16) * 0x551).reshape(2, 32)
    x[1, :4] = [0x8000, 0x7f81, 0x0001, 0xff80]
    graph = [_input("x", "bfloat16", x.shape), _input("y", "bfloat16", y.shape),
             _call("c", "aten.cat.default", [[_value("x"), _value("y")], -1], "bfloat16", (2, 48)),
             _output("c")]
    rules = {"device_source_sites": {"c:v0": "concat"}, "device_concat_axes": {"c:v0": 1}}
    result = evaluate(graph, {}, {"x": x, "y": y}, rules)
    np.testing.assert_array_equal(result.outputs.raw, np.concatenate([x, y], axis=1))
    for axis in (0, True, None):
        rules["device_concat_axes"]["c:v0"] = axis
        with pytest.raises(EvaluationError, match="claimed device concat differs"):
            evaluate(graph, {}, {"x": x, "y": y}, rules)
    rules["device_concat_axes"]["c:v0"] = 1
    graph[0]["results"][0]["shape"] = [2, 15]
    graph[2]["results"][0]["shape"] = [2, 47]
    with pytest.raises(EvaluationError, match="whole aligned DMA runs"):
        evaluate(graph, {}, {"x": x[:, :15], "y": y}, rules)


def test_authored_affine_claim_binds_the_normalized_slice_bounds():
    raw = np.arange(64, dtype=np.uint16).reshape(2, 32)
    graph = [_input("x", "bfloat16", raw.shape),
             _call("s", "aten.slice.Tensor", [_value("x"), -1, -16, 100], "bfloat16", (2, 16)),
             _output("s")]
    rules = {"device_source_sites": {"s:v0": "materialize_slice"},
             "device_affine_views": {"s:v0": [1, 16, 16, 1]}}
    np.testing.assert_array_equal(evaluate(graph, {}, {"x": raw}, rules).outputs.raw, raw[:, 16:])
    rules["device_affine_views"]["s:v0"][1] = 0
    with pytest.raises(EvaluationError, match="claimed materialized affine geometry differs"):
        evaluate(graph, {}, {"x": raw}, rules)


def test_authored_byte_swap_checks_the_complete_map():
    shape = (2, 64, 1, 32)
    output_shape = (2, 32, 1, 64)
    data = (np.arange(np.prod(shape), dtype=np.uint16) * 33).astype(np.uint8).reshape(shape)
    graph = [_input("x", "uint8", shape),
             _call("p", "aten.permute.default", [_value("x"), [0, 3, 2, 1]], "uint8", output_shape),
             _output("p")]
    rules = {"device_source_sites": {"p:v0": "permute"}, "device_permutations": {"p:v0": [0, 3, 2, 1]}}
    result = evaluate(graph, {}, {"x": data}, rules)
    np.testing.assert_array_equal(result.outputs.raw, data.transpose((0, 3, 2, 1)))

    graph[0]["results"][0]["shape"] = [2, 63, 1, 32]
    graph[1]["results"][0]["shape"] = [2, 32, 1, 63]
    tail = data[:, :63]
    result = evaluate(graph, {}, {"x": tail}, rules)
    np.testing.assert_array_equal(result.outputs.raw, tail.transpose((0, 3, 2, 1)))

    graph[0]["results"][0]["shape"] = [2, 63, 1, 31]
    graph[1]["results"][0]["shape"] = [2, 31, 1, 63]
    with pytest.raises(EvaluationError, match="32-aligned source rows"):
        evaluate(graph, {}, {"x": tail[..., :31]}, rules)

    graph[0]["results"][0].update(dtype="bfloat16", shape=list(shape))
    graph[1]["results"][0].update(dtype="bfloat16", shape=list(output_shape))
    with pytest.raises(EvaluationError, match="one matrix of whole 16 by 16 tiles"):
        evaluate(graph, {}, {"x": data.astype(np.uint16)}, rules)


def test_authored_word_gather_preserves_bf16_bits():
    shape = (1, 32, 16)
    words = (np.arange(np.prod(shape), dtype=np.uint16) * 0x111).reshape(shape)
    words[0, 1, :4] = [0x8000, 0x7f81, 0x0001, 0xff80]
    graph = [_input("x", "bfloat16", shape),
             _call("p", "aten.transpose.int", [_value("x"), -2, -1], "bfloat16", (1, 16, 32)),
             _output("p")]
    rules = {"device_source_sites": {"p:v0": "permute"}, "device_permutations": {"p:v0": [0, 2, 1]}}
    result = evaluate(graph, {}, {"x": words}, rules)
    np.testing.assert_array_equal(result.outputs.raw, words.swapaxes(-1, -2))


class SourceExpandAsTest(TestCase):
    def check(self, x, other, placement):
        dtype = {torch.bfloat16: "bfloat16", torch.float32: "float32", torch.int64: "int64"}[x.dtype]
        expected = torch.ops.aten.expand_as.default(x, other)
        graph = [_input("x", dtype, x.shape), _input("y", "float32", other.shape),
                 _call("e", "aten.expand_as.default", [_value("x"), _value("y")], dtype, expected.shape), _output("e")]
        bits = (lambda t: t.view(torch.int16).numpy().view(np.uint16)) if x.dtype == torch.bfloat16 else (
            (lambda t: t.view(torch.int32).numpy().view(np.uint32)) if x.dtype == torch.float32 else (lambda t: t.numpy()))
        self.assertTrue(np.all(bits(x) != 0))
        result = evaluate(graph, {}, {"x": bits(x), "y": other.view(torch.int32).numpy().view(np.uint32)}, {},
                          decisions=_layout_only(placement))
        self.assertEqual(result.outputs.dtype, {"bfloat16": "bf16", "float32": "f32", "int64": "i64"}[dtype])
        np.testing.assert_array_equal(result.outputs.raw, bits(expected.contiguous()))

    def test_broadcast_placed_on_device_or_host_keeps_source_bits(self):
        g = torch.Generator().manual_seed(3)
        other = torch.randn(2, 5, 3, generator=g)
        for placement in ("accelerator", "host"):
            for x in (torch.randn(1, 1, 3, generator=g).add(4).to(torch.bfloat16),
                      torch.randn(5, 1, generator=g).add(4),
                      torch.tensor([[7], [-9], [11], [13], [-2]], dtype=torch.int64)):
                with self.subTest(placement=placement, dtype=x.dtype, shape=tuple(x.shape)):
                    self.check(x, other, placement)

    def test_refuses_shape_that_does_not_broadcast(self):
        graph = [_input("x", "bfloat16", (2, 4)), _input("y", "float32", (3, 4)),
                 _call("e", "aten.expand_as.default", [_value("x"), _value("y")], "bfloat16", (3, 4)), _output("e")]
        with self.assertRaises(EvaluationError):
            evaluate(graph, {}, {"x": np.full((2, 4), 0x3f80, np.uint16), "y": np.ones((3, 4), np.uint32)}, {},
                     decisions=_layout_only("accelerator"))


class SourceSplitTest(TestCase):
    def test_chunks_placed_on_device_or_host_keep_source_bits(self):
        x = torch.randn(1, 4, 2, 10, generator=torch.Generator().manual_seed(4)).add(5)
        chunks = torch.ops.aten.split.Tensor(x, 4, -1)
        self.assertEqual([c.shape[-1] for c in chunks], [4, 4, 2])
        self.check(x, "aten.split.Tensor", 4, chunks)

    def test_chunk_cardinality_and_raw_bits(self):
        for size, count in ((12, 6), (13, 6), (3, 6), (0, 6)):
            with self.subTest(size=size, count=count):
                x = torch.arange(2 * size, dtype=torch.float32).reshape(2, size).to(torch.bfloat16)
                chunks = torch.ops.aten.chunk.default(x, count, -1)
                self.check(x, "aten.chunk.default", count, chunks)

    def test_chunk_refuses_invalid_count(self):
        source = Tensor(np.array([1], np.uint16), "bf16")
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "positive integer"):
                host.call("aten.chunk.default", [source, count], {})

    def check(self, x, target, count, chunks):
        bf16 = x.dtype == torch.bfloat16
        dtype = "bfloat16" if bf16 else "float32"
        split = _call("e", target, [_value("x"), count, -1], dtype, ())
        split["results"] = [{"id": f"e:v{i}", "dtype": dtype, "shape": list(c.shape), "device": "cpu"}
                            for i, c in enumerate(chunks)]
        graph = [_input("x", dtype, x.shape), split]
        for i, c in enumerate(chunks):
            graph.append(_call(f"g{i}", "<built-in function getitem>", [{"node_id": "e"}, i], dtype, c.shape))
        graph.append({"id": "out", "op": "output", "target": "output", "kwargs": {}, "results": [],
                      "args": [[_value(f"g{i}") for i in range(len(chunks))]]})
        torch_int, numpy_uint = (torch.int16, np.uint16) if bf16 else (torch.int32, np.uint32)
        bits = lambda t: t.contiguous().view(torch_int).numpy().view(numpy_uint)
        for placement in ("accelerator", "host"):
            with self.subTest(placement=placement):
                result = evaluate(graph, {}, {"x": bits(x)}, {}, decisions=_layout_only(placement))
                for value, chunk in zip(result.outputs, chunks, strict=True):
                    np.testing.assert_array_equal(value.raw, bits(chunk))


class SourceSequenceLayoutTest(TestCase):
    def evaluate_sequence(self, target, shape, args, kwargs, values=None):
        node = _call("e", target, [[_value("x"), _value("y")], *args], "float32", shape)
        node["kwargs"] = kwargs
        if values is None:
            values = {"x": np.array([0x8000, 0x3F80], np.uint16),
                      "y": np.array([0x3F800001, 0xBF800002], np.uint32)}
        graph = [_input("x", "bfloat16", values["x"].shape), _input("y", "float32", values["y"].shape),
                 node, _output("e")]
        return evaluate(graph, {}, values).outputs

    def test_cat_promotes_bf16_and_keeps_f32_bits(self):
        output = self.evaluate_sequence("aten.cat.default", (4,), [-1], {})
        self.assertEqual(output.dtype, "f32")
        np.testing.assert_array_equal(output.raw, [0x80000000, 0x3F800000, 0x3F800001, 0xBF800002])

    def test_cat_skips_one_dimensional_empties_without_losing_promotion(self):
        bf16 = np.array([[0x8000, 0x3F80], [0x4000, 0x4040]], np.uint16)
        f32 = np.array([[0x80000000, 0x3F800001], [0xBF800002, 0x40400000]], np.uint32)
        empty_bf16 = np.empty(0, np.uint16)
        empty_f32 = np.empty(0, np.uint32)
        for x, y, axis, expected in (
            (empty_bf16, f32, 1, f32),
            (bf16, empty_f32, -1, bf16.astype(np.uint32) << 16),
            (empty_bf16, empty_f32, 1, empty_f32),
        ):
            with self.subTest(x=x.shape, y=y.shape):
                output = self.evaluate_sequence("aten.cat.default", expected.shape, [axis], {}, {"x": x, "y": y})
                self.assertEqual(output.dtype, "f32")
                np.testing.assert_array_equal(output.raw, expected)

    def test_stack_inserts_axis_and_keeps_promoted_bits(self):
        for args, kwargs in (([-1], {}), ([], {"dim": -1})):
            output = self.evaluate_sequence("aten.stack.default", (2, 2), args, kwargs)
            np.testing.assert_array_equal(output.raw, [[0x80000000, 0x3F800001], [0x3F800000, 0xBF800002]])

    def test_sequence_refuses_duplicate_dimension(self):
        with self.assertRaisesRegex(EvaluationError, "duplicate tensor sequence dimension"):
            self.evaluate_sequence("aten.cat.default", (4,), [-1], {"dim": -1})

    def test_repeat_preserves_logical_bits(self):
        source = Tensor(np.array([[0x8000, 0x3F80]], np.uint16), "bf16")
        output = host.call("aten.repeat.default", [source, [2, 3]], {})
        self.assertEqual(output.dtype, source.dtype)
        np.testing.assert_array_equal(output.raw, [[0x8000, 0x3F80] * 3] * 2)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            host.call("aten.repeat.default", [source, [1, -1]], {})

    def test_scalar_repeat_interleave_flattens_or_repeats_an_axis(self):
        source = Tensor(np.array([[1, 2], [3, 4]], np.int64), "i64")
        flattened = host.call("aten.repeat_interleave.self_int", [source, 2], {"output_size": 8})
        np.testing.assert_array_equal(flattened.raw, [1, 1, 2, 2, 3, 3, 4, 4])
        along_axis = host.call("aten.repeat_interleave.self_int", [source, 2, -1], {})
        np.testing.assert_array_equal(along_axis.raw, [[1, 1, 2, 2], [3, 3, 4, 4]])
        with self.assertRaisesRegex(ValueError, "output size"):
            host.call("aten.repeat_interleave.self_int", [source, 2, 0], {"output_size": 3})


def test_i64_to_i32_preserves_low_bits():
    values = np.array([2**31, -2**31 - 1, 2**32 + 1, -1], dtype=np.int64)
    cast = _call("e", "aten.to.device", [_value("x"), "cpu", "int32"], "int32", values.shape)
    graph = [_input("x", "int64", values.shape), cast, _output("e")]
    result = evaluate(graph, {}, {"x": values}, {})
    np.testing.assert_array_equal(result.outputs.raw, [-2**31, 2**31 - 1, 1, -1])


@pytest.mark.parametrize("keepdims", [False, True])
def test_signed_i32_argmax_returns_first_tie(keepdims):
    values = np.array([[-2**31] * 4, [-12, 5, 5, -2]], dtype=np.int32)
    shape = (2, 1) if keepdims else (2,)
    argmax = _call("e", "aten.argmax.default", [_value("x"), -1, keepdims], "int64", shape)
    graph = [_input("x", "int32", values.shape), argmax, _output("e")]
    result = evaluate(graph, {}, {"x": values}, {})
    np.testing.assert_array_equal(result.outputs.raw, np.array([0, 1], dtype=np.int64).reshape(shape))


def test_integer_index_has_layout_only_placement():
    values = np.array([[[0x8000, 0x7fc1], [0x3f80, 0x4000]]], dtype=np.uint16)
    rows = np.array([1, 0], dtype=np.int64)
    prefixes = np.array([0, 0], dtype=np.int64)
    index = _call("e", "aten.index.Tensor", [_value("x"), [_value("prefix"), _value("row")]], "bfloat16", (2, 2))
    graph = [_input("x", "bfloat16", values.shape), _input("prefix", "int64", prefixes.shape),
             _input("row", "int64", rows.shape), index, _output("e")]
    inputs = {"x": values, "prefix": prefixes, "row": rows}
    result = evaluate(graph, {}, inputs, {}, decisions=_layout_only("host"))
    np.testing.assert_array_equal(result.outputs.raw, values[prefixes, rows])
    with pytest.raises(EvaluationError, match="outside the source dimension"):
        evaluate(graph, {}, {**inputs, "row": np.array([2, 0], dtype=np.int64)}, {}, decisions=_layout_only("host"))


if __name__ == "__main__":
    main()
