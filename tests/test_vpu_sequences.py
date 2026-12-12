"""Family rows: well-formed sequences, row-first dispatch in placed_device, and device-placed source sites."""
import numpy as np
import pytest

from atlas_mlir_native.families import FAMILIES, Family, SIGMOID_STEPS, check_sequence, source_family
from atlas_mlir_native.reference_eval import placed_device as placed
from atlas_mlir_native.reference_eval.evaluator import Tensor

ROWS = {row.name: row for row in FAMILIES}


def test_rows_are_well_formed():
    assert ROWS["silu"].sequence == (*SIGMOID_STEPS, ("y", "mul", ("x", "s")))
    assert [len(ROWS[name].inputs) for name in ("add", "mul", "silu")] == [2, 2, 1]
    assert source_family("aten.silu.default") is ROWS["silu"]
    assert source_family("aten.add.Scalar") is None
    assert Family("sigmoid", sequence=SIGMOID_STEPS).inputs == ("x",)
    with pytest.raises(ValueError, match="empty VPU sequence"):
        check_sequence(Family("invalid"))
    for bad in [(("y", "div", ("x", "w")),), (("y", "exp", ("x", "w")),), (("y", "add", ("x", "z")),),
                (("y", "add", ("x", 70000)),), (("y", "mov", ("x",)),),
                (("t", "relu", ("x",)), ("t", "exp", ("t",)))]:
        with pytest.raises(ValueError):
            Family("invalid", sequence=bad)


def test_output_is_the_last_steps_result(rtl):
    words = np.asarray([0x3f80, 0xc000, 0x4120, 0x0000], np.uint16)
    sigmoid = placed.evaluate_sequence(rtl, Family("sigmoid", sequence=SIGMOID_STEPS), [words])
    np.testing.assert_array_equal(placed.evaluate_sequence(rtl, ROWS["silu"], [words]),
                                  placed._pointwise(rtl, "mul", [words, sigmoid]))
    np.testing.assert_array_equal(placed.evaluate_sequence(rtl, Family("sigmoid_add", sequence=(*SIGMOID_STEPS, ("z", "add", ("s", 0)))), [words]),
                                  sigmoid)


@pytest.mark.parametrize("name, expected", [
    ("silu", [0x8000, 0, 0xa8fe, 0x4224, 0x4300, 0x4380, 0xbe0c, 0x403b,
              0x4248, 0x9e37, 0x42c0, 0x8000, 0x3357, 0, 0x8000]),
    ("sigmoid", [0x3f00, 0x3f00, 0x266a, 0x3f80, 0x3f80, 0x3f80, 0x3d37, 0x3f74,
                 0x3f80, 0x1b6a, 0x3f80, 0, 0x3f00, 0x3f00, 0x3f00]),
    ("gelu_tanh", [0x8000, 0, 0x8000, 0x4224, 0x4300, 0x4380, 0x8000, 0x4044,
                   0x4248, 0x8000, 0x42c0, 0x8000, 0x3357, 0, 0x8000]),
])
def test_activation_matches_chip_profile_at_signed_zeros_and_tails(penguin_rules, name, expected):
    words = np.array([0x8000, 0, 0xc20b, 0x4224, 0x4300, 0x4380, 0xc044, 0x4044,
                      0x4248, 0xc248, 0x42c0, 0xc2c0, 0x33d7, 1, 0x8001], np.uint16)
    row = ROWS[name]
    kwargs = {key: value for key, value, _ in row.kwargs}
    actual = placed.call(row.source, [Tensor(words, "bf16")], kwargs, penguin_rules)
    np.testing.assert_array_equal(actual.raw, expected)


@pytest.mark.parametrize("name, word, expected", [
    ("exp", 0xc2b0, 0x0042),
    ("sqrt", 0x7f80, 0x7f80),
    ("sin", 0x4780, 0x8000),
    ("cos", 0x4780, 0xbf80),
    ("silu", 0xc2b1, 0xff80),
    ("silu", 0x0080, 0x0040),
    ("sigmoid", 0xc2af, 0x005a),
    ("sigmoid", 0xc2b0, 0x0004),
    ("sigmoid", 0xc2b1, 0x7f80),
    ("gelu_tanh", 0x0080, 0x0040),
])
def test_previously_refused_words_run_on_device(penguin_rules, name, word, expected):
    row = ROWS[name]
    kwargs = {key: value for key, value, _ in row.kwargs}
    got = placed.call(row.source, [Tensor(np.array([word], np.uint16), "bf16")], kwargs, penguin_rules)
    np.testing.assert_array_equal(got.raw, [expected])


def test_tensor_subtraction_uses_its_family_row(penguin_rules):
    target = "aten.sub.Tensor"
    assert source_family(target) is ROWS["sub"]
    x, w = (Tensor(np.array([word], np.uint16), "bf16") for word in (0x4040, 0x3f80))
    np.testing.assert_array_equal(placed.call(target, [x, w], {}, penguin_rules).raw, [0x4000])


def test_qk_scale_claim_and_fp32_domain(penguin_rules):
    from atlas_mlir_native.reference_eval import evaluator

    node = dict(id="scale", target="aten.mul.Tensor", args=[{"value_id": "qk"}, 0.125],
                results=[dict(id="value:scale", dtype="float32", shape=[1, 4], device="cpu")])
    rules = {**penguin_rules, "device_source_sites": {"scale": "qk_scale"}}
    producers = {"qk": {"target": "atlas.qk_matmul.default"}}
    words = np.array([[0, 0x80000000, 0x02000000, 0xff7f0000]], np.uint32)
    args = [Tensor(words, "f32"), 0.125]
    selected = evaluator._device_site_rules(node, rules, args, {}, producers, {})
    np.testing.assert_array_equal(placed.call(node["target"], args, {}, selected).raw,
                                  [[0, 0x80000000, 0x00800000, 0xfdff0000]])
    for invalid in (0.12500000000000003, 0.25, {"value_id": "resolved_scalar"}):
        with pytest.raises(ValueError, match="FP32 QK source and literal"):
            evaluator._device_site_rules({**node, "args": [node["args"][0], invalid]},
                                         rules, args, {}, producers, {})
    with pytest.raises(ValueError, match="FP32 QK source and literal"):
        evaluator._device_site_rules(node, rules, args, {}, {"qk": {"target": "aten.mm.default"}}, {})
    for value in (0x02000001, 0x01ff0000, 0x00010000, 0xff800000, 0x7fa10000):
        exceptional = words.copy()
        exceptional[0, 0] = value
        with pytest.raises(ValueError, match="widened finite BF16"):
            placed.call(node["target"], [Tensor(exceptional, "f32"), 0.125], {}, selected)


def test_row_targets_leave_the_per_target_maps():
    sources = {row.source for row in FAMILIES if row.source and not row.transport}
    assert not sources & (placed._BINARY.keys() | placed._UNARY.keys())
    assert all(placed.handles(source) for source in sources)


def test_row_kwargs_admit_only_their_value(penguin_rules):
    x = Tensor(np.asarray([0x3f80, 0xc000], np.uint16), "bf16")
    w = Tensor(np.asarray([0x3f81, 0x3e00], np.uint16), "bf16")
    np.testing.assert_array_equal(placed.call("aten.add.Tensor", [x, w], {"alpha": 1}, penguin_rules).raw,
                                  placed.call("aten.add.Tensor", [x, w], {}, penguin_rules).raw)
    for target, kwargs in [("aten.add.Tensor", {"alpha": 2}), ("aten.mul.Tensor", {"alpha": 1}),
                           ("aten.silu.default", {"inplace": False}), ("aten.gelu.default", {}),
                           ("aten.gelu.default", {"approximate": "none"})]:
        with pytest.raises(ValueError):
            placed.call(target, [x, w][:len(source_family(target).inputs)], kwargs, penguin_rules)


def test_call_routes_row_targets_through_their_rows(rtl, penguin_rules):
    x = Tensor(np.asarray([0x3f80, 0xc000, 0x4120, 0x0000], np.uint16), "bf16")
    w = Tensor(np.asarray([0x3f81, 0x3e00, 0xc0a0, 0x3f80], np.uint16), "bf16")
    for target, args, row in [("aten.add.Tensor", [x, w], ROWS["add"]),
                                   ("aten.mul.Tensor", [x, w], ROWS["mul"]),
                                   ("aten.silu.default", [x], ROWS["silu"]),
                                   ("aten.relu.default", [x], ROWS["relu"])]:
        result = placed.call(target, args, {}, penguin_rules)
        expected = placed.evaluate_sequence(rtl, row, [arg.raw for arg in args])
        np.testing.assert_array_equal(result.raw, expected)
        assert result.dtype == "bf16"


def test_device_sites_take_their_row_and_check_its_source(penguin_rules):
    from atlas_mlir_native.reference_eval import evaluator

    sites = {**penguin_rules, "execution": "host", "device_source_sites": {"relu": "relu"}}
    source = {"id": "x", "results": [{"id": "value:x"}]}
    relu = {"target": "aten.relu.default", "args": [{"value_id": "value:x"}],
            "results": [{"id": "value:relu", "dtype": "bf16", "shape": [1]}]}
    args = [Tensor(np.array([0x3f80], np.uint16), "bf16")]
    producers = {"value:x": source}
    assert evaluator._device_site_rules(relu, sites, args, {}, producers, {})["execution"] == "device"
    assert evaluator._device_site_rules(source, sites, args, {}, producers, {}) is None
    with pytest.raises(ValueError, match="operand comes from an Atlas device operation"):
        evaluator._device_site_rules(relu, sites, args, {}, {"value:x": {**source, "target": "atlas.qk_matmul.default"}}, {})
    with pytest.raises(ValueError, match="differs from family row"):
        evaluator._device_site_rules({**relu, "target": "aten.add.Tensor"}, sites, args, {}, producers, {})
    with pytest.raises(ValueError, match="not in the source graph"):
        evaluator.evaluate([{"id": "x", "op": "placeholder"}], {}, {}, sites)


@pytest.mark.parametrize("source_dtype, result_dtype, reason", [
    ("f32", "f32", "BF16 source result"),
    ("bf16", "f32", "BF16 source result"),
    ("f32", "bf16", "BF16 source dtype"),
])
def test_staged_softmax_claim_refuses_non_bf16_boundaries(monkeypatch, source_dtype, result_dtype, reason):
    from atlas_mlir_native.reference_eval import evaluator

    shape = (2, 4, 16)
    dtype = np.uint16 if source_dtype == "bf16" else np.uint32
    nodes = [
        {"id": "x", "op": "placeholder", "input_kind": "USER_INPUT"},
        {"id": "softmax", "op": "call_function", "target": "aten.softmax.int",
         "args": [{"node_id": "x"}, -1],
         "results": [{"id": "value:softmax", "dtype": result_dtype, "shape": shape}]},
        {"id": "out", "op": "output", "args": [{"value_id": "value:softmax"}]},
    ]

    def unexpected_call(*args):
        pytest.fail("a staged claim reached device arithmetic")

    monkeypatch.setattr(placed, "call", unexpected_call)
    with pytest.raises(evaluator.EvaluationError, match=reason):
        evaluator.evaluate(nodes, {}, {"x": Tensor(np.zeros(shape, dtype), source_dtype)},
                           {"execution": "host", "device_source_sites": {"softmax": "softmax"}})


@pytest.mark.parametrize("producer", ["atlas.qlinear.default", "atlas.qconv2d.default"])
@pytest.mark.parametrize(("name", "words", "expected"), [
    ("add", (0x3f80, 0x4000), 0x4040),
    ("mul", (0x3fc0, 0x4000), 0x4040),
    ("relu", (0x8000,), 0x0000),
])
def test_contraction_fed_standalone_source_requires_admitted_bf16_operands(penguin_rules, producer, name, words, expected):
    from atlas_mlir_native.reference_eval import evaluator

    target = ROWS[name].source
    sources = [f"value:operand_{index}" for index in range(len(words))]
    producers = {ref: {"target": producer, "results": [{"id": ref}]} for ref in sources}
    rules = {**penguin_rules, "execution": "host", "device_source_sites": {"math": name}}
    result = {"id": "value:math", "dtype": "bf16", "shape": [1]}
    node = {"target": target, "args": [{"value_id": ref} for ref in sources], "results": [result]}
    args = [Tensor(np.array([word], np.uint16), "bf16") for word in words]
    selected = evaluator._device_site_rules(node, rules, args, node.get("kwargs", {}), producers, {})
    np.testing.assert_array_equal(evaluator._call(target, args, {}, selected).raw, [expected])

    f32 = Tensor(np.zeros(1, np.uint32), "f32")
    with pytest.raises(ValueError, match="operands must have the BF16 result's dtype"):
        evaluator._device_site_rules(node, rules, [f32, *args[1:]], {}, producers, {})
    wrong_shape = Tensor(np.zeros((1, 1), np.uint16), "bf16")
    with pytest.raises(ValueError, match="operand maps differ from the admitted source shapes"):
        evaluator._device_site_rules(node, rules, [wrong_shape, *args[1:]], {}, producers, {})
    with pytest.raises(ValueError, match="requires BF16 tensors"):
        evaluator._call(target, [f32, *args[1:]], {}, selected)
    node["results"] = [{**result, "dtype": "f32"}]
    with pytest.raises(ValueError, match="requires one CPU BF16 source result"):
        evaluator._device_site_rules(node, rules, args, node.get("kwargs", {}), producers, {})


@pytest.mark.parametrize("name, shape, side_shape, projection", [
    ("mul", (2, 3, 4, 5), (2, 1, 4, 5), [0, None, 2, 3]),
    ("mul", (2, 3, 4), (2, 1, 4), [0, None, 2]),
    ("add", (2, 3, 4), (4,), [2]),
    ("add", (2, 3, 4, 5), (1, 3, 1, 1), [None, 1, None, None]),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_standalone_projection_claims_check_source_order_and_shapes(
        penguin_rules, name, shape, side_shape, projection, reverse):
    from atlas_mlir_native.reference_eval import evaluator

    target = ROWS[name].source
    refs = ["value:x", "value:w"]
    producers = {ref: {"results": [{"id": ref}]} for ref in refs}
    node = {"target": target, "args": [{"value_id": ref} for ref in refs],
            "results": [{"id": "value:math", "dtype": "bf16", "shape": shape}]}
    side = np.arange(np.prod(side_shape), dtype=np.uint16).reshape(side_shape) + 0x3f80
    args = [Tensor(np.full(shape, 0 if name == "add" else 0x3f80, np.uint16), "bf16"), Tensor(side, "bf16")]
    maps = [list(range(len(shape))), projection]
    if reverse:
        args.reverse()
        maps.reverse()
    rules = {**penguin_rules, "execution": "host", "device_source_sites": {"math": name}}
    selected = evaluator._device_site_rules(
        node, {**rules, "device_source_operand_maps": {"math": maps}}, args, {}, producers, {})
    np.testing.assert_array_equal(evaluator._call(target, args, {}, selected).raw, np.broadcast_to(side, shape))
    for invalid in ({}, {"math": maps[::-1]}, {"math": None}):
        with pytest.raises(ValueError, match="operand maps differ from the admitted source shapes"):
            evaluator._device_site_rules(node, {**rules, "device_source_operand_maps": invalid}, args, {}, producers, {})
    args[0 if reverse else 1] = Tensor(np.ones((*shape[:-1], 1), np.uint16), "bf16")
    with pytest.raises(ValueError, match="operand maps differ from the admitted source shapes"):
        evaluator._device_site_rules(
            node, {**rules, "device_source_operand_maps": {"math": maps}}, args, {}, producers, {})


@pytest.mark.parametrize("maps", [
    [[False, True], [False, True]],
    [[0.0, 1.0], [0.0, 1.0]],
])
def test_standalone_projection_claims_require_integer_axes(maps):
    from atlas_mlir_native.reference_eval import evaluator

    refs = ["value:x", "value:w"]
    producers = {ref: {"results": [{"id": ref}]} for ref in refs}
    node = {"target": "aten.add.Tensor", "args": [{"value_id": ref} for ref in refs],
            "results": [{"id": "value:math", "dtype": "bf16", "shape": [2, 3]}]}
    args = [Tensor(np.zeros((2, 3), np.uint16), "bf16") for _ in refs]
    rules = {"device_source_sites": {"math": "add"}, "device_source_operand_maps": {"math": maps}}
    with pytest.raises(ValueError, match="operand maps differ from the admitted source shapes"):
        evaluator._device_site_rules(node, rules, args, {}, producers, {})


def test_standalone_literal_claim_checks_bf16_source_and_runs_selected_row(penguin_rules):
    from atlas_mlir_native.reference_eval import evaluator

    target = "aten.add.Tensor"
    lhs = Tensor(np.array([0x4000], np.uint16), "bf16")
    producers = {"value:x": {"results": [{"id": "value:x"}]}}
    result = {"id": "value:math", "dtype": "bf16", "shape": [1]}
    refs = {"value_id": "value:x"}
    node = {"target": target, "args": [refs, 1.5], "results": [result]}
    literal = {"operand": 1, "dtype": "bf16", "bits": 0x3fc0}
    rules = {**penguin_rules, "device_source_sites": {"math": "add"}}
    declared = {**rules, "device_source_literals": {"math": literal}}
    selected = evaluator._device_site_rules(node, declared, [lhs, 1.5], {}, producers, {})
    np.testing.assert_array_equal(evaluator._call(target, [lhs, 1.5], {}, selected).raw, [0x4060])
    with pytest.raises(ValueError, match="literal claims require device-placed source sites"):
        evaluator.evaluate([], {}, {}, {"source_literal": literal})

    for changed in ({**literal, "bits": 0x3f80}, {**literal, "dtype": "f32"}, None):
        with pytest.raises(ValueError, match="BF16 source value or dtype"):
            evaluator._device_site_rules(
                node, {**rules, "device_source_literals": {"math": changed}}, [lhs, 1.5], {}, producers, {})
    for rhs in (1.702, refs):
        with pytest.raises(ValueError, match="BF16 source value or dtype"):
            evaluator._device_site_rules({**node, "args": [refs, rhs]}, declared, [lhs, rhs], {}, producers, {})
    with pytest.raises(ValueError, match="operands must have the BF16 result's dtype"):
        evaluator._device_site_rules(node, declared, [Tensor(np.zeros(1, np.uint32), "f32"), 1.5], {}, producers, {})
    with pytest.raises(ValueError, match="requires one CPU BF16 source result"):
        evaluator._device_site_rules(
            {**node, "results": [{**result, "dtype": "f32"}]}, declared, [lhs, 1.5], {}, producers, {})


def test_standalone_literal_claim_refuses_scalar_mul_with_fp32_opmath():
    from atlas_mlir_native.reference_eval import evaluator

    ref = "value:x"
    producers = {ref: {"results": [{"id": ref}]}}
    node = {"target": "aten.mul.Tensor", "args": [{"value_id": ref}, 1.5],
            "results": [{"id": "value:math", "dtype": "bf16", "shape": [1]}]}
    args = [Tensor(np.array([0x4000], np.uint16), "bf16"), 1.5]
    rules = {"device_source_sites": {"math": "mul"},
             "device_source_literals": {"math": {"operand": 1, "dtype": "bf16", "bits": 0x3fc0}}}
    with pytest.raises(ValueError, match="requires BF16 scalar computation"):
        evaluator._device_site_rules(node, rules, args, {}, producers, {})


@pytest.mark.parametrize(("name", "producer_target", "literals", "kwargs", "word", "expected"), [
    ("gelu_none", None, (), {}, 0x3f80, 0x3f57),
    ("pow3", None, (3,), {}, 0x4000, 0x4100),
    ("pow2", None, (2,), {}, 0x4000, 0x4080),
    ("silu", "atlas.qlinear.default", (), {}, 0x0080, 0x0040),
    ("gelu_tanh", "atlas.qlinear.default", (), {"approximate": "tanh"}, 0x4000, 0x3ffa),
])
def test_standalone_device_site_admits_selected_source_row(penguin_rules, name, producer_target,
                                                         literals, kwargs, word, expected):
    from atlas_mlir_native.reference_eval import evaluator

    target = ROWS[name].source
    rules = {**penguin_rules, "execution": "host", "device_source_sites": {"math": name}}
    node = {"target": target, "args": [{"value_id": "value:x"}, *literals], "kwargs": kwargs,
            "results": [{"id": "value:math", "dtype": "bf16", "shape": [1]}]}
    producers = {"value:x": {"id": "x", "target": producer_target, "results": [{"id": "value:x"}]}}
    x = Tensor(np.array([word], np.uint16), "bf16")
    args = [x, *literals]
    selected = evaluator._device_site_rules(node, rules, args, node.get("kwargs", {}), producers, {})
    assert selected["source_family"] == name
    np.testing.assert_array_equal(evaluator._call(target, args, kwargs, selected).raw, [expected])


@pytest.mark.parametrize("name, expected", [("exp2", 0x4000), ("log2", 0x0000)])
def test_math_requires_host_supplier_or_selected_site(penguin_rules, name, expected):
    from atlas_mlir_native.reference_eval import evaluator

    source = ROWS[name].source
    nodes = [
        {"id": "x", "op": "placeholder", "input_kind": "USER_INPUT"},
        {"id": "math", "op": "call_function", "target": source, "args": [{"node_id": "x"}],
         "results": [{"id": "value:math", "dtype": "bf16", "shape": [1]}]},
        {"id": "out", "op": "output", "args": [{"value_id": "value:math"}]},
    ]
    inputs = {"x": Tensor(np.array([0x3f80], np.uint16), "bf16")}
    rules = {**penguin_rules, "execution": "host"}
    refusal = "powf requires.*host_math" if name == "exp2" else "no independent source handler"
    with pytest.raises(evaluator.EvaluationError, match=refusal):
        evaluator.evaluate(nodes, {}, inputs, rules)
    selected = {**rules, "device_source_sites": {"math": name}}
    result = evaluator.evaluate(nodes, {}, inputs, selected)
    np.testing.assert_array_equal(result.outputs.raw, [expected])
