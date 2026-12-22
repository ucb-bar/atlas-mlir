import numpy as np
import pytest
import torch

from atlas_mlir_native.reference_eval import EvaluationError, evaluate
from test_source_reference_layout import _call, _input, _output, _value


@pytest.mark.parametrize("overload", ["vec", "default"])
def test_f32_antialias_resize_replays_pinned_cpu_bits(overload):
    source = torch.randn(2, 3, 16, 24, generator=torch.Generator().manual_seed(23))
    source[..., 0, :2] = -0.0
    dimensions = [8, 12]
    wanted = torch.ops.aten._upsample_bilinear2d_aa.default(source, dimensions, False)
    target = f"aten._upsample_bilinear2d_aa.{overload}"
    scales = [None] if overload == "vec" else [None, None]
    resize = _call("e", target, [_value("x"), dimensions, False, *scales], "float32", wanted.shape)
    graph = [_input("x", "float32", source.shape), resize, _output("e")]
    inputs = {"x": source.numpy().view(np.uint32)}
    rules = {"source_cpu_capability": torch.backends.cpu.get_cpu_capability().lower()}
    resize["source_cpu_capability"] = rules["source_cpu_capability"]
    actual = evaluate(graph, {}, inputs, rules)
    np.testing.assert_array_equal(actual.outputs.raw, wanted.numpy().view(np.uint32))
    capability = resize.pop("source_cpu_capability")
    with pytest.raises(EvaluationError, match="source_cpu_capability"):
        evaluate(graph, {}, inputs)
    resize["source_cpu_capability"] = capability

    resize["args"][3] = [0.5, 0.5] if overload == "vec" else 0.5
    op = getattr(torch.ops.aten._upsample_bilinear2d_aa, overload)
    if overload == "vec":
        message = "exactly one of output_size and scale_factors"
        with pytest.raises(RuntimeError, match=message):
            op(source, *resize["args"][1:])
        with pytest.raises(EvaluationError, match=message):
            evaluate(graph, {}, inputs, rules)
        resize["args"][1] = None
    expected = op(source, *resize["args"][1:])
    np.testing.assert_array_equal(evaluate(graph, {}, inputs, rules).outputs.raw, expected.numpy().view(np.uint32))

    resize["args"][1:4] = [[4, 12], False, None]
    with pytest.raises(EvaluationError, match="unchanged or factor-two"):
        evaluate(graph, {}, inputs, rules)


@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last])
@pytest.mark.parametrize("width,extent,refused", [(2, [4, 1], True), (1, [4, 1], True), (1, [8, 1], False)])
def test_resize_width_one_domain(memory_format, width, extent, refused):
    source = torch.arange(24 * width, dtype=torch.float32).reshape(1, 3, 8, width)
    source = source.contiguous(memory_format=memory_format)
    expected = torch.ops.aten._upsample_bilinear2d_aa.default(source, extent, False).numpy()
    resize = _call("e", "aten._upsample_bilinear2d_aa.default", [_value("x"), extent, False],
                   "float32", expected.shape)
    resize["source_cpu_capability"] = torch.backends.cpu.get_cpu_capability().lower()
    graph = [_input("x", "float32", source.shape), resize, _output("e")]
    inputs = {"x": source.numpy().view(np.uint32)}
    if refused:
        with pytest.raises(EvaluationError, match="width one"):
            evaluate(graph, {}, inputs)
    else:
        np.testing.assert_array_equal(evaluate(graph, {}, inputs).outputs.raw, expected.view(np.uint32))


def test_resize_binds_cpu_capability_to_authenticated_capture(tmp_path):
    import json
    from hashlib import sha256

    from atlas_mlir_native.reference_eval.source_io import capture_sources

    resize = _call("e", "aten._upsample_bilinear2d_aa.default", [_value("x"), [4, 3], False],
                   "float32", (1, 1, 4, 3))
    trace = {"graphs": {"quantized": {"nodes": [_input("x", "float32", (1, 1, 8, 6)), resize, _output("e")]}}}
    artifacts = {"frontend-trace.json": json.dumps(trace).encode(), "weights.safetensors": b"", "inputs.npz": b""}
    for name, data in artifacts.items():
        (tmp_path / name).write_bytes(data)
    capability = torch.backends.cpu.get_cpu_capability().lower()
    receipt = {"environment": {"cpu_capability": capability}, "artifacts": {
        name: {"bytes": len(data), "sha256": sha256(data).hexdigest()} for name, data in artifacts.items()}}
    payload = json.dumps(receipt).encode()
    (tmp_path / "capture_receipt.json").write_bytes(payload)

    _, captured, _ = capture_sources(tmp_path, receipt_sha256=sha256(payload).hexdigest())
    assert captured[1]["source_cpu_capability"] == capability
    supplied = {"x": np.zeros((1, 1, 8, 6), dtype=np.uint32)}
    with pytest.raises(EvaluationError, match="conflicts with the authenticated capture"):
        evaluate(captured, {}, supplied, {"source_cpu_capability": "avx512" if capability == "default" else "default"})
