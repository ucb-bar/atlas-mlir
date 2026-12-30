"""Check frozen convolution sites through reload, window gathering, and MXU1 placement."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from atlas_mlir.export_intake import load_saved_program
from atlas_mlir.torchao import activate
from atlas_mlir_native import export_capture as capture, window_panels
from m2m.quantize.authored import rewrite
from merlin.contracts import load_design
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.oot.repository import hooks
from xdsl.dialects.builtin import StringAttr
from atlas_mlir.deploy import deploy, verify_placed_kit
from atlas_mlir.deploy_placed import changed_calls, passes_through, region_differences, unplanned_host_calls
from atlas_mlir.image_graph import image_capacity, plan_images
from atlas_mlir_native.vector_capture import max_bf16, min_bf16, peak_exponent
from atlas_mlir_native.window_panels import check_sites, panelize
from merlin.oot.placement import PlacedProgram
from types import SimpleNamespace
from frozen_image import exact

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def design():
    return load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))


@pytest.fixture(scope="module")
def conv(tmp_path_factory):
    activate()
    from scripts.tile_flow import hw_fixtures
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    class Window(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(5, 35, 3, stride=2, padding=1)
            with torch.no_grad():
                self.conv.weight[32:].mul_(4)  # Distinct calibration for the partial output panel.

        def forward(self, x):
            return self.conv(x)

    path = tmp_path_factory.mktemp("windows") / "source"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        cases = [(torch.randn(2, 5, 8, 9, dtype=torch.bfloat16),) for _ in range(2)]
        assert export_module(lambda: Window().bfloat16(), cases, cases,
                             algo="atlas_v1_awq_tile_static", out_dir=path)["ok"]
        make_bundle_manifest(path)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        hw_fixtures.main(["--bundle", str(path), "--out", str(path / "hw"), "--units", "mxu1",
                          "--threads", "1", "--no-compile"])
    return capture.load_export(path)


@pytest.fixture(scope="module")
def captured(conv, design, tmp_path_factory):
    root = tmp_path_factory.mktemp("conv")
    assert len(conv.fixtures) == 2
    for case in conv.fixtures:
        capture.capture(ROOT, design, conv.root, root / str(case.index), fixture=case.index)
    return root


@pytest.mark.parametrize("index", [0, 1])
def test_conv_capture(conv, captured, design, index):
    path = captured / str(index)
    receipt = json.loads((path / "source.json").read_text())
    assert receipt["fixture"] == index and len(receipt["lineage"]) == 5
    assert {r["overload"] for r in receipt["reports"]} == {"atlas.quantize_act.default", "atlas.qconv2d.default"}
    binding, = receipt["bindings"].values()
    original = load_file(conv.export_dir / "model.safetensors")
    channels, depth = original[binding["codes"]].shape
    actual = load_file(path / "bundle/forward/outputs.safetensors")["out0"]
    golden = load_file(conv.root / "hw/fixtures_hw_mxu1.safetensors")[f"case_{index}.output_0"]
    assert torch.equal(actual.view(torch.int16), golden.view(torch.int16))
    panels = ((actual.numel() // channels + 31) // 32) * ((channels + 31) // 32)
    tiles = panels * ((depth + 31) // 32)
    calls = receipt["occurrences"].values()
    counts = Counter(r["target"] for r in calls)
    assert counts["aten.im2col.default"] == counts["atlas_contract.pack_fp8.default"] == 1
    assert counts["merlin_contract.tile.default"] == tiles
    assert counts["aten.mul.Tensor"] == counts["atlas_contract.bias_bf16.default"] == panels
    assert sum(len(r["operands"]) == 3 for r in calls if r["target"] == "merlin_contract.tile.default") == tiles - panels
    report = hooks.lower(ROOT, path / "bundle", [design], path / "lowered", check_level="final",
                         elements=frozenset({"bf16", "f8E4M3FN"}))
    assert report["ok"] and report["quantization"]["admitted"] and report["programs"]["forward"]["check"]
    module = ir.parse((path / "lowered/forward/interface.mlir").read_text())
    entry = ir.entry_function(module)
    assert any(op.name == "linalg.generic" and op.attributes.get("prov.aten") == StringAttr("aten.im2col.default")
               for op in entry.body.block.ops)
    # Outlined tiles have no site labels. Match the live activation, weight, and optional seed.
    manifest, = json.loads((path / "bundle/bundle.json").read_text())["programs"]
    keys = {arg: row["name"] for arg, row in zip(entry.args, manifest["arguments"], strict=True)}
    pending = {tuple(row["operands"]): name for name, row in receipt["occurrences"].items()
               if row["target"] == "merlin_contract.tile.default"}
    assert len(pending) == tiles
    for dispatch in outlined.dispatches(module):
        if dispatch.is_tile:
            assert dispatch.mapping == "mxu1_matmul"
            x, w, *seed = dispatch.call.operands
            activation, = x.owner.attributes["prov.original_sites"]
            keys[dispatch.call.results[0]] = pending.pop((activation.data, keys[w], *(keys[v] for v in seed)))
    assert not pending


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unit", "activation", "granularity", "stride",
                                   "scale_operand", "bias_operand", "codes", "scale_exp", "bias"])
def test_conv_policy(conv, design, fault):
    source, _ = load_saved_program(conv)
    bundle = replace(conv, metadata=deepcopy(conv.metadata))
    for key in ("policy", "fx_policy"):
        sites = bundle.metadata[key]["sites"]
        name, = sites
        site = sites[name]
        if fault == "missing":
            sites.clear()
        elif fault == "duplicate":
            sites["another"] = site
        elif fault == "unit":
            site["allowed_mxu"] = ["mxu0"]
        elif fault == "activation":
            site["activation"]["exp"] += 1
        elif fault == "granularity":
            site["weight"]["granularity"] = "tensor"
        elif fault == "stride":
            site["conv"]["stride"][0] += 1
        elif fault == "scale_operand":
            site["weight"]["scale_exp"] = "other.scale_exp"
        elif fault == "bias_operand":
            site["bias"]["tensor"] = "other.bias"
    if fault in ("codes", "scale_exp", "bias"):
        tensor = site["bias"]["tensor"] if fault == "bias" else site["weight"][fault]
        source.state_dict[source._atlas_export_prefix + tensor].view(torch.uint8).flatten()[0] ^= 1
    with pytest.raises(ValueError, match=name):
        rewrite(source, capture.quantizer(design, source, bundle, {}))


@pytest.mark.parametrize("word", [0x7fc0, 0xffef])
def test_conv_refuses_a_nan_bias_word(conv, design, monkeypatch, word):
    source, _ = load_saved_program(conv)
    site, = conv.metadata["policy"]["sites"].values()
    frozen = load_file(conv.export_dir / "model.safetensors")
    for bias in (source.state_dict[source._atlas_export_prefix + site["bias"]["tensor"]], frozen[site["bias"]["tensor"]]):
        bias.view(torch.int16)[0] = torch.tensor(word).short()
    monkeypatch.setattr(capture, "load_file", lambda path: frozen)
    with pytest.raises(ValueError, match="bias row holds a NaN word"):
        rewrite(source, capture.quantizer(design, source, conv, {}))


@pytest.mark.parametrize("fault", ["panel", "bias", "seed", "restore", "window", "lineage"])
def test_conv_reload(conv, captured, design, fault):
    source, _ = load_saved_program(conv)
    receipt = json.loads((captured / "0/source.json").read_text())
    program = torch.export.load(captured / "0/deployed.pt2")
    nodes = list(program.graph.nodes)
    first, second, *_ = [n for n in nodes if n.target == torch.ops.merlin_contract.tile.default]
    if fault == "panel":
        name = program.graph_signature.inputs_to_buffers[first.args[1].name]
        program.state_dict[name].view(torch.uint8)[0, 0] ^= 1
    elif fault == "bias":
        last = [n for n in nodes if n.target == torch.ops.atlas_contract.bias_bf16.default][-1]
        name = program.graph_signature.inputs_to_buffers[last.args[1].name]
        program.state_dict[name].view(torch.uint8)[-1] ^= 1
    elif fault == "seed":
        second.args = second.args[:6]
    elif fault == "restore":
        next(n for n in nodes if n.target == torch.ops.aten.mul.Tensor).update_arg(1, 1.0)
    elif fault == "window":
        next(n for n in nodes if n.target == torch.ops.aten.im2col.default).update_arg(4, [1, 1])
    else:
        first.meta.pop("custom")
    with pytest.raises(ValueError, match="changed|lineage"):
        capture.lineage(source, program, receipt["reports"], receipt["bindings"], design)


def test_conv_site_swap(conv, design, tmp_path):
    # Reuse the same module twice. Neither a contract check nor weight bytes distinguish the two calls.
    source, inputs = load_saved_program(conv)

    class Pair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = source.module()

        def forward(self, x, y):
            return self.layer(x), self.layer(y)

    args = inputs + load_saved_program(replace(conv, fixtures=conv.fixtures[1:]))[1]
    pair = torch.export.export(Pair(), args)
    pair._atlas_export_prefix = "layer." + source._atlas_export_prefix
    bindings = {}
    model, reports = rewrite(pair, capture.quantizer(design, pair, conv, bindings))
    path = tmp_path / "pair.pt2"
    capture._save(model, args, path)
    saved = torch.export.load(path)
    capture.lineage(pair, saved, reports, bindings, design)
    left, right = bindings
    a, b = [next(n for n in saved.graph.nodes if n.target == torch.ops.merlin_contract.tile.default
                 and n.meta["custom"]["m2m_lineage"] == [site]) for site in (left, right)]
    original = a.args
    a.update_arg(1, b.args[1])
    with pytest.raises(ValueError, match="changed tile codes"):
        capture.lineage(pair, saved, reports, bindings, design)
    a.args = original
    swap = {left: right, right: left}
    for node in saved.graph.nodes:
        if node.op == "call_function":
            label, = node.meta["custom"]["m2m_lineage"]
            if label in swap:
                node.meta["custom"]["m2m_lineage"] = [swap[label]]
    with pytest.raises(ValueError, match="inconsistent lineage"):
        capture.lineage(pair, saved, reports, bindings, design)


def test_window_relu_after_host_arithmetic(conv, design, tmp_path):
    source, inputs = load_saved_program(conv)

    class Window(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = source.module()

        def forward(self, x):
            y = self.layer(torch.relu(x / 2))
            return torch.relu(y / 2)

    program = torch.export.export(Window(), inputs)
    program._atlas_export_prefix = "layer." + source._atlas_export_prefix
    bindings = {}
    model, reports = rewrite(program, capture.quantizer(design, program, conv, bindings))
    split, kept, _ = capture._host_panels(model, capture._panel_paths(model), "")
    path = tmp_path / "window.pt2"
    capture._save(model, inputs, path)
    saved = torch.export.load(path)
    capture.lineage(program, saved, reports, bindings, design, split=split, kept=kept)
    relus = [n for n in saved.graph.nodes if n.target == torch.ops.atlas_contract.relu_bf16.default]
    assert len(relus) > 2 and all(n.meta["val"].shape == (32, 32) for n in relus)


def test_window_relu_and_pack_stay_together_for_panelize():
    graph = torch.fx.Graph()
    conv = graph.call_module("conv", (graph.placeholder("x"),))
    conv.meta["m2m_authored_annotation"] = {"rule": "atlas.qconv2d"}
    relu = graph.call_function(capture._relu, (conv,))
    relu.meta["val"] = torch.empty(1, 64)
    pack = graph.call_function(capture._pack, (relu, "static", "tensor", "ref", -5, "uint8"))
    pack.meta.update(custom={}, m2m_authored_annotation={"rule": "atlas.pack_fp8", "site": "pack"})
    codes = graph.call_method("__getitem__", (pack, 0))
    linear = graph.call_module("linear", (codes,))
    linear.meta["m2m_authored_annotation"] = {"rule": "atlas.qlinear"}
    graph.output((linear,))
    model = torch.fx.GraphModule({"conv": torch.nn.Identity(), "linear": torch.nn.Identity()}, graph)
    capture._host_panels(model, set(), "")
    assert pack.args[0] is relu


def test_relu_follows_each_private_bias_panel(captured):
    root = captured / "0"
    program = torch.export.load(root / "deployed.pt2")
    origins = json.loads((root / "source.json").read_text())["lineage"]
    graph = program.graph
    output = next(node for node in graph.nodes if node.op == "output")
    value, = output.args[0]
    with graph.inserting_before(output):
        shape = list(value.meta["val"].shape)
        matrix = graph.call_function(torch.ops.aten.reshape.default, (value, [-1, shape[-1]]))
        matrix.meta["val"] = value.meta["val"].reshape(-1, shape[-1])
        relu = graph.call_function(torch.ops.atlas_contract.relu_bf16.default, (matrix,))
        relu.meta = matrix.meta.copy()
        restored = graph.call_function(torch.ops.aten.reshape.default, (relu, shape))
        restored.meta = value.meta.copy()
    output.update_arg(0, (restored,))
    program.graph_signature.replace_all_uses(value.name, restored.name)
    origins["relu"] = [matrix.name, relu.name, restored.name]
    panelize(program, origins)
    assert output.args == ((value,),)
    assert program.graph_signature.user_outputs == (value.name,)
    program.validate()
    biases = [node for node in graph.nodes if node.target == torch.ops.atlas_contract.bias_bf16.default]
    assert len(biases) > 1
    assert {node.next.name for node in biases} == set(origins["relu"])
    assert all(node.next.target == relu.target and node.next.args == (node,) for node in biases)


def test_conv_output_byte(conv, design, monkeypatch, tmp_path):
    run = capture._Reference.run

    def changed(self, *inputs):
        outputs = run(self, *inputs)
        value, = torch.utils._pytree.tree_leaves(outputs)
        value.view(torch.int16)[0, 0, 0, 0] ^= 1
        return outputs

    monkeypatch.setattr(capture._Reference, "run", changed)
    with pytest.raises(ValueError, match="authored output differs from sealed reference"):
        capture.capture(ROOT, design, conv.root, tmp_path / "corrupt", fixture=1)


@pytest.mark.parametrize("word, reason", [(1, "readout"), (0x7f80, "readout"), (0x0080, "restoration")])
def test_conv_forward_guards(monkeypatch, word, reason):
    raw = torch.full((32, 32), word, dtype=torch.int16).view(torch.bfloat16)
    monkeypatch.setattr(capture, "tile", lambda *args: raw)
    layer = capture.FrozenConv2d((), torch.zeros((32, 32), dtype=torch.uint8), [-17])
    with pytest.raises(RuntimeError, match=reason):
        layer(torch.zeros((32, 32), dtype=capture.FP8), None, None, None, None,
              "bfloat16", "atlas_e4m3", 1, 4, 8)


def test_conv_bias_truncation(conv):
    words = torch.arange(65536).short().view(-1, 1).view(torch.bfloat16)
    bits = [0, 32768, 0x7fff, 0xff80, 0x7f80, 0x3f80, 0xbf80, 0x7f7f, 0x3b80]
    bias = torch.tensor(bits).short().view(torch.bfloat16)
    total = words.float() + bias.float()
    expected = torch.where(total.isnan(), 0x7fc0, total.view(torch.int32) >> 16).short()
    assert torch.equal(capture.vector_capture.bias_bf16(words, bias).view(torch.int16), expected)


def _export(tmp_path, monkeypatch, build, *shapes):
    activate()
    from scripts.tile_flow import hw_fixtures
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    source = tmp_path / "source"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        cases = [tuple(s.clone() if isinstance(s, torch.Tensor) else torch.randn(s, dtype=torch.bfloat16) for s in shapes)
                 for _ in range(2)]
        assert export_module(build, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=source)["ok"]
        make_bundle_manifest(source)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    hw_fixtures.main(["--bundle", str(source), "--out", str(source / "hw"), "--units", "mxu1",
                      "--threads", "1", "--no-compile"])
    return source


def _deploy(tmp_path, monkeypatch, build, *shapes):
    return deploy(_export(tmp_path, monkeypatch, build, *shapes), out=tmp_path / "deployment")


class _Windows(torch.nn.Module):
    """Two convolutions with a ReLU on a host value, on a private readout, and on a host sum."""

    def __init__(self):
        super().__init__()
        self.first = torch.nn.Conv2d(1, 32, 3, padding=1)
        self.second = torch.nn.Conv2d(32, 32, 3, padding=1)

    def forward(self, x):
        y = torch.relu(self.first(torch.relu(x.transpose(2, 3))))
        return torch.relu(self.second(y)[..., 1:] + y[..., 1:])  # the crop keeps the sum on tiles of its own


class _Beside(torch.nn.Module):
    """A convolution, and a linear that reads a ReLU of its own host value."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 32, 3, padding=1)
        self.linear = torch.nn.Linear(40, 32)

    def forward(self, x, y):
        return self.conv(x), torch.relu(self.linear(torch.relu(y.transpose(1, 2))))


class _ReluLast(torch.nn.Module):
    """A linear whose ReLU over two padded tiles is the result of the program."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 36)
        with torch.no_grad():
            self.linear.weight[32:].mul_(4)

    def forward(self, x):
        return torch.relu(self.linear(x))


class _Embedded(torch.nn.Module):
    """A convolution beside the activation of a live timestep's embedding."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 32, 3, padding=1)
        self.linear = torch.nn.Linear(80, 32)

    def forward(self, x, steps):
        angles = steps[:, None] * torch.exp(torch.arange(40) * -0.2)[None]
        table = torch.cat([angles.sin(), angles.cos()], -1).to(torch.bfloat16)
        return self.conv(x), torch.nn.functional.silu(self.linear(table))


def test_a_convolution_beside_a_timestep_keeps_the_exported_replay(design, tmp_path, monkeypatch):
    source = _export(tmp_path, monkeypatch, lambda: _Embedded().bfloat16(), (1, 1, 6, 6), torch.tensor([0, 25, 99]))
    capture.capture(ROOT, design, source, tmp_path / "capture", panels=True)
    assert json.loads((tmp_path / "capture/source.json").read_text())["mxu1_replay"] == "equal"
    for case in json.loads((tmp_path / "capture/goldens/seal.json").read_text())["cases"]:
        assert {"sin", "cos", "silu"} <= case["bf16_vpu_rows"].keys()
        assert case["outputs_with_exported_rounding"] != case["outputs"]


class _Clamped(torch.nn.Module):
    """A convolution beside a ReLU, whose signed zero a quotient may read."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 32, 3, padding=1)

    def forward(self, x, z, w=None):
        y = torch.relu(z)
        return self.conv(x), y if w is None else y / (torch.sigmoid(w) - 0.5)


@pytest.mark.parametrize("others", [[-0.], [-0., -88.5]])
def test_the_exported_replay_keeps_the_sign_of_a_zero(design, tmp_path, monkeypatch, others):
    source = _export(tmp_path, monkeypatch, lambda: _Clamped().bfloat16(), (1, 1, 6, 6),
                     *(torch.full((1, 32), v, dtype=torch.bfloat16) for v in others))
    capture.capture(ROOT, design, source, tmp_path / "same", panels=True)
    assert json.loads((tmp_path / "same/source.json").read_text())["mxu1_replay"] == "equal"
    path = source / "hw/fixtures_hw_mxu1.safetensors"
    tensors = load_file(path)
    tensors["case_0.output_1"].view(torch.int16).bitwise_xor_(-0x8000)
    save_file(tensors, path)
    seal = json.loads((source / "hw/fixtures_hw.json").read_text())
    seal["files"][path.name]["sha256"] = capture.sha256_file(path)
    (source / "hw/fixtures_hw.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="inconsistent MXU1 fixture replay"):
        capture.capture(ROOT, design, source, tmp_path / "changed", panels=True)


@pytest.mark.parametrize("module, shapes, relus", [
    (_Windows, [(1, 1, 6, 6)], 1 + 2 + 6), (_Beside, [(1, 1, 6, 6), (1, 40, 5)], 2 + 1),
    (_ReluLast, [(30, 64)], 2)])
def test_deploy_places_each_window_by_its_own_edges(design, tmp_path, monkeypatch, module, shapes, relus):
    out = _deploy(tmp_path, monkeypatch, lambda: module().bfloat16(), *shapes)
    program = PlacedProgram((out / "lowered/forward/interface.mlir").read_text(), design)
    assert Counter(d.mapping for d in program.dispatches)["relu"] == relus
    receipt = json.loads((out / "capture/source.json").read_text())
    accounted = [r["site"] for r in receipt["reports"]] + [op["site"] for op in receipt["host_operations"]]
    assert sorted(accounted) == sorted(receipt["lineage"]) and all(receipt["lineage"].values())
    for kit in (out / "kit", out / "fixtures/1/kit"):
        check, = exact(kit.parent)
        assert check["byte_flip"]["changed_byte_count"] == 1


class _Residual(torch.nn.Module):
    """A sum beside the ReLU of a convolution. The host crops its windows for both."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(32, 32, 3, padding=1)

    def forward(self, x):
        return torch.relu(self.conv(x)) + x


def test_a_sum_reads_the_relu_of_a_convolution(design, tmp_path, monkeypatch):
    source = _export(tmp_path, monkeypatch, lambda: _Residual().bfloat16(), (1, 32, 6, 6))
    capture.capture(ROOT, design, source, tmp_path / "capture", panels=True)  # EXACT or raises


@pytest.mark.parametrize("target", ["aten._to_copy.default", "aten.expand.default"])
def test_host_layout_exemption_follows_the_authored_site(target):
    source = {"reports": [{"site": "linear", "status": "replaced", "overload": "atlas.qlinear.default"}],
              "lineage": {"linear": ["tile", "added"], "user": ["kept"]},
              "host_operations": [{"site": "user", "target": target}],
              "occurrences": {"tile": {"site": "linear", "target": "merlin_contract.tile.default"},
                              "added": {"site": "linear", "target": target},
                              "kept": {"site": "user", "target": target}}}
    assert not unplanned_host_calls(source, {"kept", "added"}) and not unplanned_host_calls(source, {"kept"})
    assert unplanned_host_calls(source, {"added"}) == {"kept"}
    assert unplanned_host_calls(source, {"kept", "tile"}) == {"tile"}
    assert unplanned_host_calls(source, {"kept", "unknown"}) == {"unknown"}
    source["host_operations"] = []
    assert unplanned_host_calls(source, {"kept", "added"}) == {"kept"}


def test_only_the_zero_of_an_absent_exponent_stays_on_the_host():
    def call(site, target, *operands):
        return {"site": site, "target": target, "operands": list(operands)}

    overloads = {"live": "atlas.quantize_act.default", "fixed": "atlas.quantize_act.default",
                 "product": "atlas.qk_matmul.default", "linear": "atlas.qlinear.default"}
    source = {"reports": [{"site": site, "status": "replaced", "overload": o} for site, o in overloads.items()],
              "host_operations": [{"site": "select", "target": "aten.select.int"},
                                  {"site": "user", "target": "aten.add.Tensor"}],
              "lineage": {"live": ["peak", "next", "amax", "ne", "zero", "pack"], "fixed": ["full", "code", "shift"],
                          "product": ["tile", "restore", "power", "sum", "bits"], "linear": ["weights", "extra"],
                          "select": ["select"], "user": ["user"]},
              "occurrences": {
                  "peak": call("live", "atlas_contract.peak_exponent.default", "x"),
                  "next": call("live", "atlas_contract.peak_exponent.default", "y", "peak"),
                  "amax": call("live", "aten.amax.default", "next"), "ne": call("live", "aten.ne.Scalar", "next"),
                  "zero": call("live", "aten.mul.Tensor", "next", "ne"),
                  "pack": call("live", "atlas_contract.pack_scaled.default", "x", "next"),
                  "code": call("fixed", "atlas_contract.pack_fp8.default", "x"),
                  "shift": call("fixed", "aten.mul.Tensor", "full"),
                  "tile": call("product", "merlin_contract.tile.default", "pack", "code"),
                  "restore": call("product", "atlas_contract.mul_bf16.default", "tile", "power"),
                  "power": call("product", "atlas_contract.power_of_two.default", "next", "full"),
                  "sum": call("product", "aten.mul.Tensor", "zero", "full"),
                  "bits": call("product", "aten.view.dtype", "sum"),
                  "weights": call("linear", "merlin_contract.tile.default", "code", "w"),
                  "extra": call("linear", "aten.add.Tensor", "weights", "b"),
                  "select": call("select", "aten.select.int", "x"), "user": call("user", "aten.add.Tensor", "x", "y")}}
    host = {"ne", "zero", "full", "user"}
    # An absent planned call is reported. Placed execution decides whether it hands on its input.
    assert not unplanned_host_calls(source, host | {"select"}) and unplanned_host_calls(source, host) == {"select"}
    assert unplanned_host_calls(source, host - {"user"}) == {"select", "user"}
    host.add("select")
    # An add of a site with no scale, a product's restore, its scale, a lane, a seeded lane, a maximum of exponents on
    # the host, and a fixed pack's or a product's arithmetic are refused.
    for name in ("extra", "restore", "power", "sum", "bits", "pack", "peak", "next", "amax", "code", "shift", "unknown"):
        assert unplanned_host_calls(source, host | {name}) == {name}


def _region_check(graph, *inputs):
    """Run a graph, and return its engine and a check of host regions by the reads and results of each."""
    engine = torch.fx.Interpreter(torch.fx.GraphModule(torch.nn.Module(), graph), garbage_collect_values=False)
    engine.run(*inputs)

    def raw(value):
        return value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

    def differ(regions, *hosts):
        calls = [(symbol, *([raw(engine.env[v] if isinstance(v, torch.fx.Node) else v) for v in values]
                            for values in host)) for symbol, host in zip(regions, hosts, strict=True)]
        return region_differences(list(graph.nodes), engine.env, regions, calls, raw)
    return engine, differ


def test_absent_host_call_must_hand_on_its_input():
    aten = torch.ops.aten

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    wide = graph.call_function(aten.to.dtype, (x, torch.float32))
    same = graph.call_function(aten.to.dtype, (wide, torch.float32))
    lead = graph.call_function(aten.unsqueeze.default, (same, 0))
    one = graph.call_function(aten.select.int, (lead, 0, 0))
    row = graph.call_function(aten.select.int, (one, 0, 1))
    flat = graph.call_function(aten.reshape.default, (row, [1, 2]))
    dense = graph.call_function(aten.contiguous.default, (flat,))
    idle = graph.call_function(aten.relu.default, (dense,))
    graph.output(graph.call_function(aten.add.Tensor, (idle, 1)))
    engine, differ = _region_check(graph, torch.arange(4, dtype=torch.bfloat16).reshape(2, 2))
    # A cast to another type and a select of one row of two change the value. A relu computes, and no value here is
    # negative, so its bytes pass and its kind does not.
    assert torch.equal(engine.env[idle], engine.env[dense])
    for node, kept in ((wide, False), (same, True), (lead, True), (one, True), (row, False), (dense, True),
                       (idle, False)):
        assert passes_through(node, engine.env) == kept, node

    # The region holds the cast, the row select, and the reshape. The views between and after them left no operation.
    regions = {"host": {wide.name, row.name, flat.name}}
    assert differ(regions, ([x], [flat])) == []
    assert differ(regions, ([x], [one])) == ["host"]


def test_only_a_constant_or_a_view_may_leave_no_operation():
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    buffers = [graph.call_function(aten.zeros.default, ([4],), {"dtype": torch.int32}) for _ in range(2)]
    view = graph.call_function(aten.view.default, (x, [4]))
    lost = graph.call_function(aten.neg.default, (view,))
    adds = [graph.call_function(aten.add.Tensor, (value, buffer)) for value, buffer in zip((x, view), buffers)]
    graph.output((*adds, lost))
    engine = torch.fx.Interpreter(torch.fx.GraphModule(torch.nn.Module(), graph), garbage_collect_values=False)
    engine.run(torch.arange(4, dtype=torch.int32))
    nodes, regions = list(graph.nodes), {"host": {n.name for n in adds}}

    # Lowering merges the two equal buffers, so that no region names one. A call that computes is not a constant.
    folded = {n.name for n in (*buffers, view, lost)}
    assert changed_calls(nodes, engine.env, regions, folded) == [lost.name]
    # A buffer that a region names has its operation there. It cannot also have left none.
    named = {"host": regions["host"] | {buffers[0].name}}
    assert changed_calls(nodes, engine.env, named, folded) == [buffers[0].name, lost.name]

    def raw(value):
        return value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

    # A wrong value in the merged buffer is refused by the results of the region that reads it.
    value = engine.env[x]
    for wrong, differ in ((0, []), (1, ["host"])):
        hosts = [("host", [raw(value)], [raw(value + wrong)])]
        assert region_differences(nodes, engine.env, regions, hosts, raw) == differ


def test_region_check_looks_through_a_view_only_when_it_hands_on_its_bytes():
    aten = torch.ops.aten
    x, y = torch.arange(1.0, 5).reshape(2, 2), torch.arange(5.0, 9).reshape(2, 2)

    def differences(view, args, last, linked):
        """Check a region that holds two calls, or only the last one, around a call that left no operation."""
        graph = torch.fx.Graph()
        inputs = graph.placeholder("x"), graph.placeholder("y")
        first = graph.call_function(aten.neg.default, inputs[:1])
        between = graph.call_function(view, (first, *args))
        end = graph.call_function(last, (between, 0) if last is aten.mul.Scalar else (between, inputs[1]))
        graph.output(end)
        names = {end.name} if last is aten.mul.Scalar else {first.name, end.name}
        return _region_check(graph, x, y)[1]({"host": names}, linked)

    same, turned, sub = (aten.reshape.default, ([2, 2],)), (aten.transpose.int, (0, 1)), aten.sub.Tensor
    assert differences(*same, sub, ([x, y], [-x - y])) == []
    # The host function may take its reads in another order than the captured calls name them.
    assert differences(*same, sub, ([y, x], [-x - y])) == []
    # A missing read, a repeated read, a read of another value, a wrong port, a view that moves elements or changes
    # the type, and a call that is no view are refused.
    assert differences(*same, sub, ([x], [-x - y])) == ["host"]
    assert differences(*same, sub, ([x, y, y], [-x - y])) == ["host"]
    assert differences(*same, sub, ([x, -x], [-x - y])) == ["host"]
    assert differences(*same, sub, ([x, x], [-x - y])) == ["host"]
    assert differences(*turned, sub, ([x, y], [-x - y])) == ["host"]
    ints = (-x).view(torch.int32)
    assert differences(aten.view.dtype, (torch.int32,), sub, ([x, y], [ints - y])) == ["host"]
    assert differences(aten.clone.default, (), sub, ([x, y], [-x - y])) == ["host"]
    # So is a read in another element order that does not show in the result.
    assert differences(*same, aten.mul.Scalar, ([-x], [-x * 0])) == []
    assert differences(*turned, aten.mul.Scalar, ([-x], [-x * 0])) == ["host"]


def test_a_host_region_that_reads_the_value_of_another_region_is_refused():
    graph = torch.fx.Graph()
    inputs = graph.placeholder("x"), graph.placeholder("y")
    calls = [graph.call_function(torch.ops.aten.neg.default, (value,)) for value in inputs]
    graph.output(calls)
    regions = {"first": {calls[0].name}, "second": {calls[1].name}}
    _, differ = _region_check(graph, torch.ones(2), torch.zeros(2))
    assert differ(regions, (inputs[1:], calls[:1]), (inputs[:1], calls[1:])) == ["first", "second"]


def test_host_regions_can_read_the_same_empty_buffer_or_reshape_it_without_a_read():
    graph = torch.fx.Graph()
    buffer = graph.get_attr("buffer")
    first = graph.call_function(torch.ops.aten.sum.default, (buffer,))
    view = graph.call_function(torch.ops.aten.flatten.using_ints, (buffer,))
    second = graph.call_function(torch.ops.aten.sum.default, (view,))
    graph.output((first, second))
    regions = {"first": {first.name}, "second": {second.name}}

    def raw(t):
        return t.numpy().tobytes()

    def differ(value, reads, results):
        env = {buffer: value, first: value.sum(), view: value.flatten(), second: value.sum()}
        hosts = [("first", [raw(value)], [raw(env[first])]), ("second", reads, results)]
        return region_differences(list(graph.nodes), env, regions, hosts, raw)

    empty, zeros = torch.empty(2, 0), torch.zeros(2, 1)
    zero = raw(empty.sum())
    for reads in ([], [b""], [b"", b""]):
        assert differ(empty, reads, [zero]) == []
    assert differ(empty, [raw(zeros)], [zero]) == ["second"]
    assert differ(zeros, [b""], [zero]) == ["second"]
    assert differ(zeros, [raw(zeros + 1)], [zero]) == ["second"]
    assert differ(empty, [], [raw(empty.sum() + 1)]) == ["second"]
    assert differ(empty, [], [zero, b""]) == ["second"]


def test_constant_shared_by_host_regions_is_not_read():
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    fills = [graph.call_function(aten.full.default, ([], -8), {"dtype": torch.int32}) for _ in range(2)]
    adds = [graph.call_function(aten.add.Tensor, (value, fill))
            for value, fill in zip((x, graph.call_function(aten.neg.default, (x,))), fills, strict=True)]
    graph.output(adds)
    engine, differ = _region_check(graph, torch.arange(4, dtype=torch.int32))

    # Lowering merges the two equal constants, so that neither region names one, and writes the constant in both.
    regions = {"first": {adds[0].name}, "second": {adds[1].name}}
    value, minus, fill = (engine.env[n] for n in (x, adds[1].args[0], fills[0]))
    assert differ(regions, ([value], [value - 8]), ([minus], [minus - 8])) == []
    # A wrong constant shows in the result. A constant that is passed, or a missing or wrong read, is refused.
    assert differ(regions, ([value], [value - 7]), ([minus], [minus - 8])) == ["first"]
    assert differ(regions, ([value, fill], [value - 8]), ([], [minus - 8])) == ["first", "second"]
    assert differ(regions, ([minus], [value - 8]), ([minus], [minus - 8])) == ["first"]
    # A constant that one region names is returned there and read by the other region.
    regions["first"] |= {fill.name for fill in fills}
    assert differ(regions, ([value], [fill, value - 8]), ([minus, fill], [minus - 8])) == []
    assert differ(regions, ([value], [fill, value - 8]), ([minus], [minus - 8])) == ["second"]


def test_a_host_region_may_begin_a_call_that_a_later_region_finishes():
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    wide = graph.call_function(aten.expand.default, (x, [4, 2]))
    other = graph.call_function(aten.neg.default, (wide,))
    flat = graph.call_function(aten.reshape.default, (wide, [8]))
    total = graph.call_function(aten.cumsum.default, (wide, 0))
    last = graph.call_function(aten.add.Tensor, (total, other))
    graph.output([graph.call_function(aten.abs.default, (value,)) for value in (flat, last)])
    engine, differ = _region_check(graph, torch.tensor([[1., 2.]]))

    # The sum flattens its input first. Lowering merges that with the reshape, so the first region names the sum too.
    first = {n.name for n in (wide, other, flat, total)}
    regions = {"first": first, "second": {total.name, last.name}}
    made, reads = [wide, other, flat], [wide, other]
    assert differ(regions, ([x], made), (reads, [last])) == []
    # So may a region that does not stand right before the one that finishes it.
    apart = {"first": first - {other.name}, "between": {other.name}, "second": regions["second"]}
    assert differ(apart, ([x], [wide, flat]), ([wide], [other]), (reads, [last])) == []
    # A wrong result or read of the first region, one of its two values in place of the other, and a wrong result
    # of the second region are refused.
    assert differ(regions, ([x], [wide, other, engine.env[flat] + 1]), (reads, [last])) == ["first"]
    assert differ(regions, ([wide], made), (reads, [last])) == ["first"]
    assert differ(regions, ([x], made), ([other, other], [last])) == ["second"]
    assert differ(regions, ([x], made), (reads, [engine.env[wide] + engine.env[other]])) == ["second"]
    # A sum that no region finishes is refused, also when the second region reads it.
    assert differ(regions, ([x], made), ([total, other], [last])) == ["second"]
    assert differ({"first": first}, ([x], made)) == ["first"]
    assert differ({"second": {last.name}, "first": first}, ([total, other], [last]), ([x], made)) == ["first"]


def test_a_host_region_may_return_a_call_that_a_later_region_names():
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    flat = graph.call_function(aten.reshape.default, (x, [8]))
    other = graph.call_function(aten.neg.default, (flat,))
    last = graph.call_function(aten.abs.default, (other,))
    graph.output(last)
    engine, differ = _region_check(graph, torch.arange(1., 9.).reshape(2, 4))

    # The reshape is lowered to two operations, and each region has one of them.
    regions = {"first": {flat.name}, "second": {flat.name, other.name}}
    assert differ(regions, ([x], [flat]), ([flat], [other])) == []
    assert differ(regions, ([x], [engine.env[flat] + 1]), ([flat], [other])) == ["first"]
    assert differ(regions, ([other], [flat]), ([flat], [other])) == ["first"]
    assert differ(regions, ([x], [flat]), ([other], [other])) == ["second"]
    assert differ(regions, ([x], [flat]), ([flat], [flat])) == ["second"]
    # So are a region that returns the reshape and does not name it, one that returns it twice, and later regions that
    # name it and have no part of it.
    assert differ({"first": set(), "second": regions["second"]}, ([x], [flat]), ([flat], [other])) == ["first"]
    assert differ(regions, ([x], [flat, flat]), ([flat], [other])) == ["first"]
    apart = {"first": {flat.name}, "second": {flat.name, other.name}, "third": {flat.name, last.name}}
    assert differ(apart, ([x], [flat]), ([flat], [other]), ([other], [last])) == ["third"]
    assert differ({**apart, "third": {last.name}}, ([x], [flat]), ([flat], [other]), ([other], [last])) == []


@pytest.mark.parametrize("order", [1, -1])
def test_a_host_region_that_returns_one_of_two_equal_views_makes_that_one(order):
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    views = [graph.call_function(aten.reshape.default, (x, shape)) for shape in ([8], [4, 2])][::order]
    graph.output([graph.call_function(aten.abs.default, (view,)) for view in views])
    engine, differ = _region_check(graph, torch.arange(1., 9.).reshape(2, 4))
    regions = {"first": {view.name for view in views}, "second": {views[0].name}}
    assert differ(regions, ([x], views[1:]), ([x], views[:1])) == []
    assert differ(regions, ([x], [engine.env[views[1]] + 1]), ([x], views[:1])) == ["first"]
    # A region has to return the view that it alone names, and no result more than its calls give.
    assert differ(regions, ([x], []), ([x], views[:1])) == ["first"]
    assert differ(regions, ([x], [*views, views[1]]), ([x], views[:1])) == ["first"]


def test_a_host_region_may_begin_two_calls_of_which_one_reads_the_other():
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    made = graph.call_function(aten.neg.default, (x,))
    along = graph.call_function(aten.cumsum.default, (x, 1))
    down = graph.call_function(aten.cumsum.default, (along, 0))
    graph.output([graph.call_function(aten.abs.default, (value,)) for value in (made, down)])
    engine, differ = _region_check(graph, torch.arange(1., 9.).reshape(2, 4))
    regions = {"first": {made.name, along.name, down.name}, "second": {along.name, down.name}}
    assert differ(regions, ([x], [made]), ([x], [down])) == []
    # The first region may also make one of the two, or both.
    assert differ({**regions, "second": {down.name}}, ([x], [made, along]), ([along], [down])) == []
    assert differ(regions, ([x], [made, down]), ([x], [down])) == []
    assert differ(regions, ([x], [down, made]), ([x], [down])) == ["first"]
    assert differ(regions, ([x], [made]), ([x], [along])) == ["second"]
    assert differ(regions, ([x], [made, engine.env[down] + 1]), ([x], [down])) == ["first"]
    assert differ({"first": regions["first"]}, ([x], [made])) == ["first"]


def test_equal_calls_of_a_host_region_return_one_value():
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    pads = [graph.call_function(aten.pad.default, (graph.call_function(aten.to.dtype, (x, dtype)), [0, 1]))
            for dtype in (torch.float32, torch.float32, torch.float64)]
    graph.output([graph.call_function(aten.neg.default, (pad,)) for pad in pads])
    _, differ = _region_check(graph, torch.arange(4, dtype=torch.bfloat16).reshape(2, 2))
    names = [{pad.name, pad.args[0].name} for pad in pads]
    one = {"host": set().union(*names)}
    assert differ(one, ([x], [pads[0], pads[2]])) == []
    # A call with another argument, or in another region, keeps its own value.
    assert differ(one, ([x], pads)) == differ(one, ([x], [pads[0]])) == ["host"]
    assert differ({"a": names[0], "b": names[1]}, ([x], [pads[0]]), ([x], [pads[1]])) == []


def test_a_host_region_reads_equal_device_calls_once():
    graph = torch.fx.Graph()
    x, y = graph.placeholder("x"), graph.placeholder("y")
    peaks = [graph.call_function(torch.ops.atlas_contract.peak_exponent.default, (tile,), {"offset": 0})
             for tile in (x, x, y)]
    joined = graph.call_function(torch.ops.aten.cat.default, (peaks,))
    graph.output(joined)
    tile = torch.ones((32, 32), dtype=torch.bfloat16)

    def differ(other, *reads):
        return _region_check(graph, tile, other)[1]({"host": {joined.name}}, (reads, [joined]))

    one, eight = peak_exponent(tile, offset=0), peak_exponent(tile * 8, offset=0)
    assert differ(tile * 8, one, eight) == [] and differ(tile * 8, eight, one) == []
    # A stale exponent, one read for each equal call, and a missing exponent of another tile are refused, also when
    # that tile holds the same words.
    for reads in ((one + 1, eight), (one, one), (one, one, eight), (one,)):
        assert differ(tile * 8, *reads) == ["host"]
    assert differ(tile, one, one) == [] and differ(tile, one) == ["host"]


def test_equal_calls_of_a_host_region_look_through_an_absent_call():
    aten = torch.ops.aten
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    same, turned, flat = (graph.call_function(*call) for call in (
        (aten.reshape.default, (x, [2, 2])), (aten.transpose.int, (x, 0, 1)), (aten.reshape.default, (x, [1, 4]))))
    pads = [graph.call_function(aten.pad.default, (value, [0, 1])) for value in (x, same, turned, flat)]
    graph.output([graph.call_function(aten.neg.default, (pad,)) for pad in pads])
    _, check = _region_check(graph, torch.arange(4.).reshape(2, 2))

    def differ(names, reads, results):
        return check({"host": {n.name for n in names}}, (reads, results))

    # The reshape left no operation, so both pads read x and are one value. The transpose moves elements.
    assert differ(pads[:2], [x], pads[:1]) == []
    assert differ(pads[:2], [x], pads[:2]) == differ(pads[:2], [x, same], pads[:1]) == ["host"]
    assert differ(pads[:3:2], [x, turned], pads[:3:2]) == []
    assert differ(pads[:3:2], [x], pads[:1]) == ["host"]
    # The other shape hands on the bytes of x too, but its pad is another value.
    assert differ(pads[::3], [x], pads[::3]) == []
    assert differ(pads[::3], [x], pads[:1]) == ["host"]


def test_site_check_refuses_a_value_of_another_shape():
    def run(name, value):
        graph = torch.fx.Graph()
        node = graph.create_node("call_function", torch.ops.aten.reshape.default, (graph.placeholder("x"),), name=name)
        return SimpleNamespace(env={node: value})

    export, lineage = run("site", torch.zeros(5, 50, dtype=torch.bfloat16)), {"site": ["call"]}
    for shape, wrong in (((1, 5, 50), []), ((5, 49), ["site"]), ((32, 32), [])):
        assert check_sites(export, run("call", torch.zeros(shape, dtype=torch.bfloat16)), lineage, {}) == wrong
    # A site whose cast is gone holds the BF16 value that the export widens.
    export = run("site", torch.full((5, 50), 1.5))
    for number, wrong in ((1.5, []), (1.25, ["site"])):
        assert check_sites(export, run("call", torch.full((5, 50), number, dtype=torch.bfloat16)), lineage, {}) == wrong
    # Layout of codes compares by bytes, whichever way the codes are spelled.
    export = run("site", torch.full((2, 64, 64), 0x38, dtype=torch.uint8))
    for code, wrong in ((0x38, []), (0x39, ["site"])):
        codes = torch.full((2, 64, 64), code, dtype=torch.uint8).view(torch.float8_e4m3fn)
        assert check_sites(export, run("call", codes), lineage, {}) == wrong


def test_panelize_error_shows_at_its_source_site(design, tmp_path, monkeypatch):
    source = _export(tmp_path, monkeypatch, lambda: _Windows().bfloat16(), (1, 1, 6, 6))
    panelize = window_panels.panelize

    def swap(first, second, relu):
        first.args, second.args = second.args, first.args

    def crop(first, second, relu):
        first.args = (*first.args[:2], 1, 33)

    def drop(first, second, relu):
        relu.replace_all_uses_with(relu.args[0])

    for fault in (swap, crop, drop):
        def faulty(program, *args):
            joined = panelize(program, *args)
            graph = program.graph
            slices = [n for n in graph.nodes if n.target == torch.ops.aten.slice.Tensor]
            fault(*next(pair for pair in zip(slices, slices[1:]) if pair[0].args[0] is pair[1].args[0]),
                  next(n for n in graph.nodes if n.target == torch.ops.atlas_contract.relu_bf16.default))
            graph.lint()
            program.graph_module.recompile()
            return joined

        monkeypatch.setattr(window_panels, "panelize", faulty)
        with pytest.raises(ValueError, match=r"source sites \['"):
            capture.capture(ROOT, design, source, tmp_path / fault.__name__, panels=True)


@pytest.mark.parametrize("pool", [False, True])
@pytest.mark.parametrize("shape", [(1, 1, 6, 6), (2, 1, 6, 3)], ids=["gathered", "batch"])
def test_deploy_window_panels(design, tmp_path, monkeypatch, pool, shape):
    """Cross a row boundary with a partial K panel and check the device epilogue.

    Atlas gathers the 36 windows of one image. Those of two images come packed from the host.
    """
    def build():
        layers = [torch.nn.Conv2d(1, 32, 3, padding=1)]
        if pool:
            layers.append(torch.nn.MaxPool2d(3, stride=2, padding=1))  # A padded pool stays on the host.
        return torch.nn.Sequential(*layers).bfloat16()

    out, gathers = _deploy(tmp_path, monkeypatch, build, shape), shape[0] == 1
    status = json.loads((out / "deploy-status.json").read_text())
    assert status["provider"] == "placed" and status["status"] == "PACKAGED"
    receipt = json.loads((out / "capture/source.json").read_text())
    reloaded = torch.export.load(out / "capture/deployed.pt2")
    assert {name for calls in receipt["lineage"].values() for name in calls} == {
        n.name for n in reloaded.graph.nodes if n.op == "call_function"}
    kit = out / "kit"
    verify_placed_kit(kit, status)
    check, = exact(kit.parent)
    assert check["byte_flip"]["changed_byte_count"] == 1
    assert any(op["target"] == "aten.max_pool2d.default" for op in check["placed"]["host_ops"]) == pool
    assert [g["indices"] for g in check["placed"]["groups"]] == ([[0, 1], list(range(2, 8))] if gathers else [list(range(8))])
    assert bool(check["placed"]["moves_on_atlas"]) == gathers and check["positive"]["launch_count"] == 1
    images = kit / "application/tiles/0"
    if gathers:
        assert json.loads((images / "0/compile.json").read_text())["mappings"] == ["pack_fp8", "gather"]
        abi = json.loads((images / "0/abi.json").read_text())
        assert [[port["bytes"] for port in abi[side]] for side in ("inputs", "outputs")] == [[2048], [1024, 1024]]
    image = images / ("1" if gathers else "0")
    assert set(json.loads((image / "compile.json").read_text())["mappings"]) == {
        "mxu1_matmul", "scale", "bias", *([] if gathers else ["pack_fp8"])}
    abi = json.loads((image / "abi.json").read_text())
    assert [port["bytes"] for port in abi["inputs"]] == [1024 if gathers else 2048, 1024, 64, 1024 if gathers else 2048]
    assert len(abi["outputs"]) == 2
    if gathers:
        return

    program = PlacedProgram((out / "lowered/forward/interface.mlir").read_text(), design)
    capacity = image_capacity(design)
    frame = 6 * capacity["slot_bytes"] + capacity["frame_guard_bytes"]
    assert list(plan_images(program, dict(capacity, frame_bytes=frame))) == [tuple(range(8))]
    assert list(plan_images(program, dict(capacity, frame_bytes=frame - 1))) == [tuple(range(4)), tuple(range(4, 8))]


class _PoolBeforeLinear(torch.nn.Module):
    """A pool whose second panel has 16 of 32 rows and 8 of 32 channels, which the PACK of a linear reads."""

    def __init__(self):
        super().__init__()
        self.conv, self.linear = torch.nn.Conv2d(3, 40, 3, padding=1), torch.nn.Linear(40, 48)
        with torch.no_grad():
            for layer in (self.conv, self.linear):
                layer.weight[32:].mul_(4)

    def forward(self, x):
        return self.linear(torch.nn.functional.max_pool2d(self.conv(x), 2).permute(0, 2, 3, 1))


def test_deploy_runs_a_pool_on_atlas_before_a_linear(design, tmp_path, monkeypatch):
    out = _deploy(tmp_path, monkeypatch, lambda: _PoolBeforeLinear().bfloat16(), (1, 3, 8, 8))
    assert json.loads((out / "deploy-status.json").read_text())["status"] == "PACKAGED"
    check, = exact(out)
    assert check["byte_flip"]["changed_byte_count"] == 1
    assert not any(op["target"] == "aten.max_pool2d.default" for op in check["placed"]["host_ops"])
    occurrences = json.loads((out / "capture/source.json").read_text())["occurrences"]
    assert any(row["target"] == "atlas_contract.max_bf16.default" for row in occurrences.values())


class _Pooled(torch.nn.Module):
    """A convolution with a partial channel panel, and overlapping pool windows with more results than a tile."""

    def __init__(self, padding=0, shared=False, window=(3, 2)):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 35, 3, padding=1)
        self.padding, self.shared, self.window = padding, shared, window
        with torch.no_grad():
            self.conv.weight[32:].mul_(4)

    def forward(self, x):
        y = self.conv(x)
        z = torch.nn.functional.max_pool2d(y, *self.window, self.padding)
        return (z, y) if self.shared else z


@pytest.fixture(scope="module")
def pooled(design, tmp_path_factory):
    root = tmp_path_factory.mktemp("pool")
    with pytest.MonkeyPatch.context() as patch:
        source = _export(root, patch, lambda: _Pooled().bfloat16(), (2, 3, 15, 31))
    for index in (0, 1):
        capture.capture(ROOT, design, source, root / str(index), fixture=index, panels=True)
    capture.capture(ROOT, design, source, root / "whole")
    return source, root


@pytest.mark.parametrize("index", [0, 1])
def test_a_pool_takes_the_maximum_of_its_convolution_tiles(pooled, index):
    source, root = pooled
    receipt = json.loads((root / str(index) / "source.json").read_text())
    counts = Counter(row["target"] for row in receipt["occurrences"].values())
    assert counts["atlas_contract.max_bf16.default"] and not counts["aten.max_pool2d.default"]
    actual = load_file(root / str(index) / "bundle/forward/outputs.safetensors")["out0"]
    golden = load_file(source / "hw/fixtures_hw_mxu1.safetensors")[f"case_{index}.output_0"]
    assert torch.equal(actual.view(torch.int16), golden.view(torch.int16))


def test_a_pool_reads_each_tile_soon_after_it_is_made(pooled):
    nodes = list(torch.export.load(pooled[1] / "0/deployed.pt2").graph.nodes)
    place = {node: i for i, node in enumerate(nodes)}
    spans = [(place[n], max(place[user] for user in n.users)) for n in nodes
             if n.target == torch.ops.atlas_contract.bias_bf16.default]
    held = max(sum(first <= i < last for first, last in spans) for i in range(len(nodes)))
    assert 8 * held < len(spans)  # The host's cuts come first, and each tile just before its first maximum.


@pytest.mark.parametrize("fault, reason", [
    (None, None), ("operand", "changed activation panel producer"), ("window", "changed layout"),
    ("result", "changed layout"), ("padding", "changed layout"), ("swap", "changed pool window")])
def test_a_changed_pool_is_refused(pooled, design, fault, reason):
    source, root = pooled
    program, _ = load_saved_program(capture.load_export(source))
    receipt = json.loads((root / "whole/source.json").read_text())
    deployed = torch.export.load(root / "whole/deployed.pt2")
    nodes = list(deployed.graph.nodes)
    largest = [n for n in nodes if n.target == torch.ops.atlas_contract.max_bf16.default]
    cuts = [n for n in nodes if n.target == torch.ops.aten.slice.Tensor]
    pads = [n for n in nodes if n.target == torch.ops.aten.pad.default]
    if fault == "operand":
        largest[0].update_arg(1, largest[0].args[0])
    elif fault == "window":
        cut = next(n for n in cuts if len(n.args) == 5 and n.args[4] > 1)
        cut.update_arg(2, cut.args[2] + 1)
    elif fault == "result":
        order = [n for n in nodes if n.target == torch.ops.aten.permute.default][-1]
        order.update_arg(1, [0, 5, 4, 1, 3, 2])
    elif fault == "swap":
        first, _, second, *_ = [n for n in largest if not any(user in largest for user in n.users)]
        readers = [(first, second, list(first.users)), (second, first, list(second.users))]
        for old, new, users in readers:
            for user in users:
                user.replace_input_with(old, new)
    elif fault == "padding":
        pads[0].update_arg(1, [1, pads[0].args[1][1] - 1, *pads[0].args[1][2:]])
    with pytest.raises(ValueError, match=reason) if fault else nullcontext():
        capture.lineage(program, deployed, receipt["reports"], receipt["bindings"], design)


@pytest.mark.parametrize("options, reason", [
    ({"padding": 1}, "without padding"), ({"shared": True}, "nothing else reads"),
    ({"window": (1, 1)}, "more than one result"), ({"window": (1, 2)}, "more than one result"),
    ({"window": (7, 1)}, "at most twice the 2 tiles of the convolution alone, not 49")])
def test_another_pool_stays_on_the_host(design, tmp_path, monkeypatch, options, reason):
    source = _export(tmp_path, monkeypatch, lambda: _Pooled(**options).bfloat16(), (1, 3, 7, 7))
    program, _ = load_saved_program(capture.load_export(source))
    site, = [n for n in program.graph.nodes if n.target == torch.ops.aten.max_pool2d.default]
    assert reason in capture._check_pool(site)
    capture.capture(ROOT, design, source, tmp_path / "capture", panels=True)  # EXACT or raises
    hosts = json.loads((tmp_path / "capture/source.json").read_text())["host_operations"]
    assert [reason in host["reason"] for host in hosts if host["site"] == site.name] == [True]


def test_the_maximum_and_the_minimum_order_words_as_the_vpu_does():
    words = torch.tensor([0, -0x8000, 1, -0x7fff, 0x7f80, -0x80, 0x7fc0, -0x40, 0x3f80, -0x4080], dtype=torch.int16)
    x, y = (w.contiguous().view(torch.bfloat16) for w in torch.meshgrid(words, words, indexing="ij"))
    signed = [w.view(torch.int16).int() for w in (x, y)]
    keys = [torch.where(w < 0, -(w & 0x7fff) - 1, w) for w in signed]  # sign and magnitude, -0 below +0
    larger = keys[0] >= keys[1]
    assert torch.equal(max_bf16(x, y).view(torch.int16).int(), torch.where(larger, signed[0], signed[1]))
    assert torch.equal(min_bf16(x, y).view(torch.int16).int(), torch.where(larger, signed[1], signed[0]))
