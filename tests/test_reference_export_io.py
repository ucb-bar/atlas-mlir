"""Serialized source intake uses raw bits, never framework execution/goldens."""
import builtins
from dataclasses import replace
import hashlib
import json
import sys
from unittest.mock import patch
import zipfile

import numpy as np
import pytest

from atlas_mlir_native.export_loader import ExportBundle, FixtureCase, TensorRecord
from atlas_mlir_native.reference_eval import evaluate
from atlas_mlir_native.reference_eval import device
from atlas_mlir_native.reference_eval.export_io import dead_forward_values, export_sources


def meta(dtype=13, shape=(2,)):
    strides, stride = [], 1
    for dim in reversed(shape):
        strides.insert(0, {"as_int": stride})
        stride *= dim
    return dict(dtype=dtype, sizes=[{"as_int": d} for d in shape], strides=strides,
                storage_offset={"as_int": 0}, layout=7,
                device={"type": "cpu", "index": None}, requires_grad=False)


def tensor(name):
    return {"as_tensor": {"name": name}}


def argument(name, value, kind=1):
    return dict(name=name, arg=value, kind=kind)


def document():
    graph = dict(inputs=[tensor("p"), tensor("x")], outputs=[tensor("alias")],
                 nodes=[dict(name="alias", target="torch.ops.aten.alias.default",
                             inputs=[argument("self", tensor("x"))], outputs=[tensor("alias")])],
                 tensor_values={name: meta() for name in ("p", "x", "alias")},
                 is_single_tensor_return=False)
    signature = dict(input_specs=[{"parameter": {"arg": {"name": "p"}, "parameter_name": "weight"}},
                                  {"user_input": {"arg": tensor("x")}}],
                     output_specs=[{"user_output": {"arg": tensor("alias")}}])
    return dict(schema_version={"major": 8, "minor": 17},
                graph_module=dict(graph=graph, signature=signature))


class PoisonOutput:
    def __getattribute__(self, name):
        raise AssertionError("fixture output was accessed")


def bundle(tmp_path, doc=None, *, config=None, compression=zipfile.ZIP_STORED, duplicate=False):
    doc = doc or document()
    path = tmp_path / "model.pt2"
    record = dict(path_name="weight_0", use_pickle=False, tensor_meta=meta())
    config = config if config is not None else {"weight": record}
    with zipfile.ZipFile(path, "w", compression=compression) as archive:
        archive.writestr("model/models/model.json", json.dumps(doc))
        archive.writestr("model/byteorder", "little")
        archive.writestr("model/data/weights/model_weights_config.json", json.dumps({"config": config}))
        archive.writestr("model/data/constants/model_constants_config.json", '{"config":{}}')
        archive.writestr("model/data/weights/weight_0", bytes.fromhex("0080c17f"))
        if duplicate:
            archive.writestr("model/byteorder", "little")
    return authenticated_bundle(path)


def authenticated_bundle(path):
    fixture_path = path.with_name("fixture.raw")
    fixture_path.write_bytes(bytes.fromhex("803f0080"))
    fixture = TensorRecord("input", "BF16", (2,), fixture_path, 0, 4)
    inventory = {file.name: dict(bytes=file.stat().st_size,
                                sha256=hashlib.sha256(file.read_bytes()).hexdigest())
                 for file in (path, fixture_path)}
    return ExportBundle(path.parent, path.parent, path.parent, path, fixture_path,
                        (FixtureCase(0, (fixture,), (PoisonOutput(),)),), {}, inventory)


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_raw_source_and_fixture_bits_without_framework_or_goldens(tmp_path, compression):
    source = bundle(tmp_path, compression=compression)
    original = builtins.__import__

    def no_framework(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "tensorflow", "jax"}:
            raise AssertionError("framework import attempted")
        return original(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=no_framework):
        nodes, constants, inputs = export_sources(source)
        result = evaluate(nodes, constants, inputs)
    assert constants["weight"].raw.tolist() == [0x8000, 0x7fc1]
    assert inputs["x"].raw.tolist() == [0x3f80, 0x8000]
    assert result.outputs[0].raw.tolist() == [0x3f80, 0x8000]
    assert not constants["weight"].raw.flags.writeable
    assert not result.ordinary_framework_kernels_called


def test_read_real_torch_export(tmp_path):
    torch = pytest.importorskip("torch")
    minor = {"2.10": 15, "2.11": 17}.get(".".join(torch.__version__.split(".")[:2]))
    if minor is None:
        pytest.skip("requires a Torch release with a qualified export schema")

    class ReluWithWeight(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([-2, 3], dtype=torch.bfloat16))

        def forward(self, x):
            return torch.relu(x + self.weight), self.weight

    path = tmp_path / "model.pt2"
    example = torch.tensor([1, -0.0], dtype=torch.bfloat16)
    torch.export.save(torch.export.export(ReluWithWeight(), (example,)), path)
    with zipfile.ZipFile(path) as archive:
        model, = (name for name in archive.namelist() if name.endswith("/models/model.json"))
        assert json.loads(archive.read(model))["schema_version"] == {"major": 8, "minor": minor}

    nodes, constants, inputs = export_sources(authenticated_bundle(path))
    result = evaluate(nodes, constants, inputs)
    assert constants["weight"].raw.tolist() == [0xc000, 0x4040]
    assert inputs["x"].raw.tolist() == [0x3f80, 0x8000]
    assert [output.raw.tolist() for output in result.outputs] == [[0, 0x4040], [0xc000, 0x4040]]
    assert not result.ordinary_framework_kernels_called


def test_binding_and_multiresult_translation(tmp_path):
    doc = document()
    graph = doc["graph_module"]["graph"]
    graph["nodes"] = [dict(name="quantize", target="torch.ops.atlas.quantize_act.default",
                           inputs=[argument("x", tensor("x")),
                                   argument("dtype", {"as_scalar_type": 13}, 2)],
                           outputs=[tensor("codes"), tensor("scale")])]
    graph["tensor_values"].update(codes=meta(1), scale=meta(4, ()))
    graph["outputs"] = [tensor("codes"), tensor("scale")]
    doc["graph_module"]["signature"]["output_specs"] = [
        {"user_output": {"arg": x}} for x in graph["outputs"]]
    nodes, _, _ = export_sources(bundle(tmp_path, doc))
    node = nodes[2]
    assert node["id"] == "quantize"
    assert node["target"] == "atlas.quantize_act.default"
    assert node["args"] == [{"value_id": "value:x"}]
    assert node["kwargs"] == {"dtype": {"kind": "dtype", "value": "bfloat16"}}
    assert [(r["id"], r["dtype"], r["shape"]) for r in node["results"]] == [
        ("value:codes", "uint8", [2]), ("value:scale", "int32", [])]


@pytest.mark.parametrize("chunks", [1, 2])
def test_serialized_tensor_list_binds_each_result(tmp_path, chunks):
    doc = document()
    graph = doc["graph_module"]["graph"]
    names = [f"piece_{index}" for index in range(chunks)]
    graph["nodes"] = [dict(name="chunk", target="torch.ops.aten.chunk.default",
                           inputs=[argument("x", tensor("x")), argument("chunks", {"as_int": chunks})],
                           outputs=[{"as_tensors": [{"name": name} for name in names]}])]
    graph["tensor_values"].update({name: meta(shape=(2 // chunks,)) for name in names})
    graph["outputs"] = [tensor(name) for name in reversed(names)]
    doc["graph_module"]["signature"]["output_specs"] = [
        {"user_output": {"arg": item}} for item in graph["outputs"]]
    nodes, constants, inputs = export_sources(bundle(tmp_path, doc))
    result = evaluate(nodes, constants, inputs)
    expected = [[0x3f80, 0x8000]] if chunks == 1 else [[0x8000], [0x3f80]]
    assert [value.raw.tolist() for value in result.outputs] == expected


@pytest.mark.parametrize(("target", "args", "expected"), [
    ("detach_.default", [], [0x3f80, 0x8000]),
    ("add_.Tensor", [argument("other", tensor("x"))], [0x4000, 0x8000]),
])
def test_in_place_op_finds_serialized_source_value(tmp_path, target, args, expected):
    doc = document()
    graph = doc["graph_module"]["graph"]
    graph["nodes"] = [
        dict(name="fresh", target="torch.ops.aten.lift_fresh_copy.default",
             inputs=[argument("self", tensor("x"))], outputs=[tensor("fresh")]),
        dict(name="alias", target="torch.ops.aten." + target,
             inputs=[argument("self", tensor("fresh")), *args], outputs=[tensor("alias")]),
    ]
    graph["tensor_values"]["fresh"] = meta()
    nodes, constants, inputs = export_sources(bundle(tmp_path, doc))
    result = evaluate(nodes, constants, inputs)
    assert result.outputs[0].raw.tolist() == expected

    nodes[-1]["args"][0].append({"value_id": "value:fresh"})
    with pytest.raises(ValueError, match="in-place source op is admitted only"):
        evaluate(nodes, constants, inputs)


@pytest.mark.parametrize("reference", ["node_id", "value_id"])
def test_in_place_add_accepts_fresh_add_result(reference):
    def ref(name):
        return {reference: name if reference == "node_id" else f"value:{name}"}

    nodes = [
        dict(id="x", op="placeholder", input_kind="USER_INPUT",
             results=[dict(id="value:x", dtype="f32", shape=[2])]),
        dict(id="sum", op="call_function", target="aten.add.Tensor", args=[ref("x"), ref("x")],
             results=[dict(id="value:sum", dtype="f32", shape=[2])]),
        dict(id="updated", op="call_function", target="aten.add_.Tensor", args=[ref("sum"), ref("x")],
             results=[dict(id="value:updated", dtype="f32", shape=[2])]),
        dict(id="out", op="output", args=[[ref("updated"), ref("x")]]),
    ]
    result = evaluate(nodes, {}, {"x": np.array([1, 2], dtype=np.float32)})
    expected = np.array([[3, 6], [1, 2]], dtype=np.float32).view(np.uint32)
    np.testing.assert_array_equal([value.raw for value in result.outputs], expected)


def test_in_place_add_on_qlinear_requires_a_single_reader(monkeypatch):
    monkeypatch.setattr(device, "_rules", lambda *args, **kwargs: "mxu1")
    inputs = {
        "codes": np.array([0x38, 0x40], dtype=np.uint8),
        "exp": np.array(0, dtype=np.int32),
        "weights": np.array([[0x38, 0], [0, 0x38]], dtype=np.uint8),
        "residual": np.array([0x3f80, 0x3f80], dtype=np.uint16),
    }
    dtypes = {"codes": "u8", "exp": "i32", "weights": "u8", "residual": "bf16"}

    def ref(name):
        return {"value_id": f"value:{name}"}

    nodes = [
        dict(id=name, op="placeholder", input_kind="USER_INPUT",
             results=[dict(id=f"value:{name}", dtype=dtypes[name], shape=list(value.shape))])
        for name, value in inputs.items()
    ]
    nodes.extend([
        dict(id="qlinear", op="call_function", target="atlas.qlinear.default",
             args=[ref("codes"), ref("exp"), ref("weights"), ref("exp"), None, "bfloat16", "atlas_e4m3"],
             results=[dict(id="value:qlinear", dtype="bf16", shape=[2])]),
        dict(id="updated", op="call_function", target="aten.add_.Tensor",
             args=[ref("qlinear"), ref("residual")],
             results=[dict(id="value:updated", dtype="bf16", shape=[2])]),
        dict(id="out", op="output", args=[[ref("updated"), ref("residual")]]),
    ])
    result = evaluate(nodes, {}, inputs, target_rules={})
    assert [value.raw.tolist() for value in result.outputs] == [[0x4000, 0x4040], [0x3f80, 0x3f80]]

    nodes[-1]["args"][0].append(ref("qlinear"))
    with pytest.raises(ValueError, match="aten.add_.Tensor.*fresh storage"):
        evaluate(nodes, {}, inputs, target_rules={})


def test_in_place_op_refuses_aliased_broadcast_result(tmp_path):
    doc = document()
    graph = doc["graph_module"]["graph"]
    graph["nodes"] = [
        dict(name="broadcast", target="torch.ops.aten.broadcast_tensors.default",
             inputs=[argument("tensors", {"as_tensors": [{"name": "x"}]})],
             outputs=[{"as_tensors": [{"name": "expanded"}]}]),
        dict(name="alias", target="torch.ops.aten.add_.Tensor",
             inputs=[argument("self", tensor("expanded")), argument("other", tensor("p"))],
             outputs=[tensor("alias")]),
    ]
    graph["tensor_values"]["expanded"] = meta()
    graph["outputs"].append(tensor("x"))
    doc["graph_module"]["signature"]["output_specs"].append({"user_output": {"arg": tensor("x")}})
    nodes, constants, inputs = export_sources(bundle(tmp_path, doc))
    with pytest.raises(ValueError, match="fresh storage"):
        evaluate(nodes, constants, inputs)


def test_in_place_op_refuses_same_device_conversion_with_later_input_read(tmp_path):
    doc = document()
    graph = doc["graph_module"]["graph"]
    graph["nodes"] = [
        dict(name="converted", target="torch.ops.aten.to.device",
             inputs=[argument("self", tensor("x")),
                     argument("device", {"as_device": {"type": "cpu", "index": None}}),
                     argument("dtype", {"as_scalar_type": 13})], outputs=[tensor("converted")]),
        dict(name="alias", target="torch.ops.aten.add_.Tensor",
             inputs=[argument("self", tensor("converted")), argument("other", tensor("converted"))],
             outputs=[tensor("alias")]),
    ]
    graph["tensor_values"]["converted"] = meta()
    graph["outputs"].append(tensor("x"))
    doc["graph_module"]["signature"]["output_specs"].append({"user_output": {"arg": tensor("x")}})
    nodes, constants, inputs = export_sources(bundle(tmp_path, doc))
    with pytest.raises(ValueError, match="aten.add_.Tensor.*fresh storage"):
        evaluate(nodes, constants, inputs)


def test_in_place_op_refuses_getitem_with_later_tuple_result_read():
    target = "aten.native_layer_norm.default"
    nodes = [
        dict(id="x", op="placeholder", input_kind="USER_INPUT",
             results=[dict(id="value:x", dtype="f32", shape=[1, 2])]),
        dict(id="norm", op="call_function", target=target, args=[{"node_id": "x"}, [2]],
             results=[dict(id="value:output", dtype="f32", shape=[1, 2]),
                      dict(id="value:mean", dtype="f32", shape=[1, 1]),
                      dict(id="value:rstd", dtype="f32", shape=[1, 1])]),
        dict(id="mean", op="call_function", target="<built-in function getitem>",
             args=[{"node_id": "norm"}, 1]),
        dict(id="mutate", op="call_function", target="aten.add_.Tensor",
             args=[{"node_id": "mean"}, {"node_id": "mean"}]),
        dict(id="out", op="output", args=[[{"node_id": "mutate"}, {"value_id": "value:mean"}]]),
    ]
    with pytest.raises(ValueError, match="aten.add_.Tensor.*fresh storage"):
        evaluate(nodes, {}, {"x": np.array([[1, 2]], dtype=np.float32)},
                 {"host_order": {target: "lexicographic-f32"}})


def test_reauthenticate_before_source_storage_access(tmp_path):
    source = bundle(tmp_path)
    source.graph_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after intake"):
        export_sources(source)


@pytest.mark.parametrize("reader", [None, "output", "aten.copy_.default"])
def test_dead_forward_values_require_every_reader_to_be_discardable(reader):
    nodes = [dict(id="x", op="placeholder", results=[dict(id="value:x", shape=[2, 3], dtype="float32")]),
             dict(id="select", op="call_function", target="aten.select.int", args=[{"node_id": "x"}, 0, 1],
                  results=[dict(id="value:selected", shape=[3], dtype="float32")]),
             dict(id="norm", op="call_function", target="aten.layer_norm.default",
                  args=[{"value_id": "value:selected"}, [3]],
                  results=[dict(id="value:normalized", shape=[3], dtype="float32")])]
    if reader == "aten.copy_.default":
        nodes.append(dict(id="write", op="call_function", target=reader,
                          args=[{"node_id": "x"}, {"value_id": "value:normalized"}]))
    nodes.append(dict(id="out", op="output", args=[{"value_id": "value:normalized"}
                                                    if reader == "output" else {"node_id": "x"}]))
    expected = {} if reader else {"select": {"operator": "aten.select.int", "source_users": ["norm"]},
                                  "norm": {"operator": "aten.layer_norm.default", "source_users": []}}
    assert dead_forward_values(nodes) == expected


def test_dead_forward_refuses_out_of_bounds_select(tmp_path):
    doc = document()
    graph = doc["graph_module"]["graph"]
    graph["nodes"].insert(0, dict(name="select", target="torch.ops.aten.select.int",
                                inputs=[argument("self", tensor("x")), argument("dim", {"as_int": 0}),
                                        argument("index", {"as_int": 2})], outputs=[tensor("selected")]))
    graph["tensor_values"]["selected"] = meta(shape=())
    nodes, _, _ = export_sources(bundle(tmp_path, doc))
    with pytest.raises(ValueError, match="select index is out of bounds"):
        dead_forward_values(nodes)


def test_dead_forward_keeps_layer_norm_on_unwritten_storage(tmp_path):
    doc = document()
    graph = doc["graph_module"]["graph"]
    graph["nodes"][:0] = [
        dict(name="empty", target="torch.ops.aten.empty_like.default",
             inputs=[argument("self", tensor("x"))], outputs=[tensor("empty")]),
        dict(name="norm", target="torch.ops.aten.layer_norm.default",
             inputs=[argument("input", tensor("empty")), argument("normalized_shape", {"as_ints": [2]})],
             outputs=[tensor("norm")]),
    ]
    graph["tensor_values"].update(empty=meta(), norm=meta())
    nodes, constants, inputs = export_sources(bundle(tmp_path, doc))
    dead = dead_forward_values(nodes)
    assert not dead
    with pytest.raises(ValueError, match="empty_like buffer that no copy_ has written"):
        evaluate([node for node in nodes if node["id"] not in dead], constants, inputs)


def test_export_evaluator_refuses_conflicting_capture_capability(tmp_path, monkeypatch, capsys):
    from atlas_mlir_native.reference_eval import __main__ as cli

    source = bundle(tmp_path)
    capture_dir = tmp_path / "bundle"
    capture_dir.mkdir()
    manifest = b'{"environment":{"cpu_capability":"default"}}'
    (capture_dir / "bundle.json").write_bytes(manifest)
    binding = tmp_path / "source.json"
    binding.write_text(json.dumps(dict(schema="atlas.authored_capture.v1", source_files=source.inventory,
                                       bundle_sha256=hashlib.sha256(manifest).hexdigest(), host_orders={})))
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps({"source_cpu_capability": "avx512"}))
    monkeypatch.setattr(cli, "load_export", lambda _: source)
    monkeypatch.setattr(sys, "argv", ["reference_eval", str(tmp_path), "--evaluate-export",
                                      "--target-rules", str(rules), "--export-capture-binding", str(binding),
                                      "--receipt-sha256", hashlib.sha256(binding.read_bytes()).hexdigest()])
    assert cli.main() == 1
    assert "override conflicts with the authenticated capture" in capsys.readouterr().out


@pytest.mark.parametrize(("target", "family", "args", "kwargs", "inputs", "result", "reason"), [
    pytest.param("mul.Tensor", "mul", ("x", "p"), {}, ((7, (2, 4)), (7, (2, 4))), (7, (2, 4)),
                 "one CPU BF16 source result", id="fp32-mul"),
    pytest.param("relu.default", "relu", ("x",), {}, ((7, (2, 4)),), (13, (2, 4)),
                 "BF16 result's dtype", id="unary-operand-dtype"),
    pytest.param("mul.Tensor", "mul", ("x", "p"), {}, ((13, (2, 4)), (13, (4,))), (13, (2, 4)),
                 "operand maps differ from the admitted source shapes", id="binary-broadcast"),
    pytest.param("mul.Tensor", "mul", ("x", "x"), {}, ((13, (2, 4)),), (13, (2, 4)),
                 "distinct source operands", id="binary-repeated-value"),
    pytest.param("mul.Tensor", "mul", ("x", "forwarded"), {}, ((13, (2, 4)),), (13, (2, 4)),
                 "distinct source operands", id="binary-forwarded-value"),
    pytest.param("pow.Tensor_Scalar", "pow2", ("x", 2), {}, ((7, (2, 4)),), (7, (2, 4)),
                 "one CPU BF16 source result", id="fp32-power"),
    pytest.param("pow.Tensor_Scalar", "pow2", ("x", 3), {}, ((13, (2, 4)),), (13, (2, 4)),
                 "requires the declared source scalar literals", id="power-exponent"),
    pytest.param("mul.Tensor", "add", ("x", "p"), {}, ((13, (2, 4)), (13, (2, 4))), (13, (2, 4)),
                 "differs from family row add", id="wrong-operator"),
    pytest.param("add.Tensor", "add", ("x", "p"), {"alpha": 2}, ((13, (2, 4)), (13, (2, 4))), (13, (2, 4)),
                 "requires the declared source keyword values", id="wrong-alpha"),
])
def test_export_evaluator_checks_claimed_standalone_row(tmp_path, monkeypatch, target, family,
                                                       args, kwargs, inputs, result, reason):
    from atlas_mlir_native.reference_eval import __main__ as cli, placed_device

    target = f"aten.{target}"
    names = ("x", "p")[:len(inputs)]
    output = tensor("product")
    arguments = [argument(name, tensor(value) if isinstance(value, str) else {"as_int": value})
                 for name, value in zip(("self", "exponent" if family == "pow2" else "other"), args)]
    arguments.extend(argument(name, {"as_int": value}, kind=2) for name, value in kwargs.items())
    graph = dict(inputs=[tensor(name) for name in names], outputs=[output],
                 tensor_values={name: meta(*spec) for name, spec in zip((*names, "product"), (*inputs, result))},
                 nodes=[dict(name="arithmetic", target=f"torch.ops.{target}", outputs=[output], inputs=arguments)],
                 is_single_tensor_return=False)
    if "forwarded" in args:
        graph["tensor_values"]["forwarded"] = graph["tensor_values"]["x"]
        graph["nodes"].insert(0, dict(name="forwarded", target="torch.ops.aten.to.dtype",
                                     inputs=[argument("self", tensor("x")), argument("dtype", {"as_scalar_type": 13})],
                                     outputs=[tensor("forwarded")]))
    signature = dict(input_specs=[{"user_input": {"arg": tensor(name)}} for name in names],
                     output_specs=[{"user_output": {"arg": output}}])
    doc = dict(schema_version={"major": 8, "minor": 17}, graph_module=dict(graph=graph, signature=signature))
    source = bundle(tmp_path, doc, config={})
    inventory, tensors = dict(source.inventory), []
    for name, (dtype, shape) in zip(names, inputs, strict=True):
        raw = (np.full(shape, 1.001, dtype="<f4") if dtype == 7 else np.full(shape, 0x3f80, dtype="<u2")).tobytes()
        path = tmp_path / f"{name}.raw"
        path.write_bytes(raw)
        inventory[path.name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        tensors.append(TensorRecord(name, "F32" if dtype == 7 else "BF16", shape, path, 0, len(raw)))
    source = replace(source, inventory=inventory, fixtures=(FixtureCase(0, tuple(tensors), (PoisonOutput(),)),))
    capture = tmp_path / "bundle"
    capture.mkdir()
    manifest = b'{"environment":{"cpu_capability":"default"}}'
    (capture / "bundle.json").write_bytes(manifest)
    binding = tmp_path / "source.json"
    binding.write_text(json.dumps(dict(schema="atlas.authored_capture.v1", source_files=inventory,
                                       bundle_sha256=hashlib.sha256(manifest).hexdigest(), host_orders={})))
    rules = tmp_path / "rules.json"
    monkeypatch.setattr(cli, "load_export", lambda _: source)

    def run(name, selection):
        out = tmp_path / name
        rules.write_text(json.dumps({"execution": "host", **selection}))
        monkeypatch.setattr(sys, "argv", ["reference_eval", str(tmp_path), "--evaluate-export",
                                          "--target-rules", str(rules), "--export-capture-binding", str(binding),
                                          "--receipt-sha256", hashlib.sha256(binding.read_bytes()).hexdigest(),
                                          "--out", str(out)])
        return cli.main(), out

    if result[0] == 7:
        code, out = run("host", {})
        assert code == 0
        with np.load(out / "expected.npz") as data:
            assert data["output_0"].flat[0] == 0x3f804192
    with (patch.object(placed_device, "call", wraps=placed_device.call) as call,
          patch.object(placed_device, "_rtl", side_effect=AssertionError("device arithmetic was reached")) as rtl):
        code, out = run("claimed", {"device_source_sites": {"product": family}})
    call.assert_not_called()
    rtl.assert_not_called()
    assert code == 1
    receipt = json.loads((out / "reference.json").read_bytes())
    assert receipt["status"] == "REFUSED"
    assert reason in receipt["reason"]
    assert not (out / "expected.npz").exists()


@pytest.mark.parametrize("index", [-1, 1, True])
def test_fixture_index_must_select_authenticated_case(tmp_path, index):
    with pytest.raises(ValueError, match="fixture case index"):
        export_sources(bundle(tmp_path), index)


def test_pickle_storage_refused(tmp_path):
    config = {"weight": dict(path_name="weight_0", use_pickle=True, tensor_meta=meta())}
    with pytest.raises(ValueError, match="pickled source tensors"):
        export_sources(bundle(tmp_path, config=config))


def test_traversal_storage_member_refused_before_read(tmp_path):
    config = {"weight": dict(path_name="../absent", use_pickle=False, tensor_meta=meta())}
    with pytest.raises(ValueError, match="serialized export member"):
        export_sources(bundle(tmp_path, config=config))


@pytest.mark.parametrize("version", [None, {"major": 8, "minor": 14}, {"major": 8, "minor": 16},
                                    {"major": 8, "minor": 18}, {"major": 9, "minor": 15},
                                    {"major": 8, "minor": 15.0}, {"major": 8, "minor": 15, "extra": 0}])
def test_unqualified_schema_revision_refused(tmp_path, version):
    doc = document()
    doc["schema_version"] = version
    with pytest.raises(ValueError, match=r"expected 8\.15 or 8\.17"):
        export_sources(bundle(tmp_path, doc))


def test_source_mutations_refused(tmp_path):
    doc = document()
    doc["graph_module"]["signature"]["output_specs"] = [
        {"buffer_mutation": {"arg": {"name": "alias"}, "buffer_name": "weight"}}]
    with pytest.raises(ValueError, match="mutations"):
        export_sources(bundle(tmp_path, doc))


def test_dynamic_shape_refusal_names_source_node(tmp_path):
    doc = document()
    doc["graph_module"]["graph"]["tensor_values"]["alias"]["sizes"] = [
        {"as_expr": {"expr_str": "u0", "hint": None}}]
    with pytest.raises(ValueError, match="source node alias.*runtime shape support"):
        export_sources(bundle(tmp_path, doc))


def test_duplicate_members_and_truncated_storage_refused(tmp_path):
    with pytest.warns(UserWarning, match="Duplicate name"):
        source = bundle(tmp_path, duplicate=True)
    with pytest.raises(ValueError, match="duplicate serialized export archive member"):
        export_sources(source)
    config = {"weight": dict(path_name="weight_0", use_pickle=False, tensor_meta=meta(shape=(3,)))}
    with pytest.raises(ValueError, match="truncated or misaligned"):
        export_sources(bundle(tmp_path, config=config))
