"""Check real saved exports at the typed capture and placement boundaries."""

from hashlib import sha256
import json
import os
import operator
import shutil
import struct
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from atlas_m2m_adapter.adapter import _authored_operand_source
from atlas_mlir_native.authored_capture import _host_orders, capture_authored
from atlas_mlir_native.mixed import compile_mixed
from atlas_mlir_native.mixed_authored import AuthoredSource
from atlas_mlir_native.reference_eval.source_io import (
    AVX512_BF16_MATVEC, CAPTURED_F32_MATMUL, CAPTURED_F32_MEAN, DEFAULT_X86_F32_MEAN,
    digest, export_capture_rules,
)
from atlas_mlir_native.source_ops import Atlas
from merlin.contracts import load_design
from merlin.compiler.frontend import ir, open_bundle
from merlin.verification.numerical import load_arguments
from m2m import convert
from m2m.ir import cpu_reduction
from m2m.ir.text import parse_module
from xdsl.dialects.arith import AddfOp, ConstantOp, MulfOp, SubfOp
from xdsl.dialects.builtin import FloatAttr, StringAttr, f32
from xdsl.dialects.tensor import ExtractOp
from atlas_mlir.deploy import deploy, Refusal
from atlas_mlir.deploy_authored import AuthoredStages
from atlas_mlir.deploy_placed import PlacedStages
from atlas_mlir.export_intake import load_saved_program
from atlas_mlir.image_graph import pack_dense_rows
from atlas_mlir.torchao import activate
from atlas_mlir_native import export_capture
from atlas_mlir_native.export_capture import (_hardware_outputs, _Reference, _tile_identity, capture, check_recipe,
                                              FrozenLinear, quantizer, resolve_unit)
from atlas_mlir_native.export_loader import load_export
from atlas_mlir_native.launch_link import _walk
from atlas_mlir_native.pack_lane import pack_bf16_lane
from collections import Counter
from copy import deepcopy
from frozen_image import _compile, check_frozen_image, check_shared_parameters
from m2m.contract_tile import register_implementation, tile
from merlin.compiler.discovery.elementwise import computation
from merlin.compiler.interface.elementwise import recognize
from merlin.compiler.interface.tiles import reference_recipe
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import hooks
from placed_text import rewrite
from safetensors.torch import load_file


def test_bind_host_orders_from_captured_lowerings(monkeypatch, tmp_path):
    class Probes(torch.nn.Module):
        def forward(self, x, lhs, weight):
            return x.mean(), x[:7].mean(), torch.mm(lhs, weight.T)

    args = (torch.zeros(16), torch.zeros((1, 1024), dtype=torch.bfloat16),
            torch.ones((4096, 1024), dtype=torch.bfloat16))
    monkeypatch.setattr(cpu_reduction, "_default_x86_source", lambda: False)
    fallback = convert(Probes(), args).module
    assert _host_orders(fallback) == {"mean": CAPTURED_F32_MEAN, "mean_1": CAPTURED_F32_MEAN,
                                     "mm": CAPTURED_F32_MATMUL}
    for name, target, arithmetic in (
        ("linalg.reduce", "aten.mean.default", AddfOp),
        ("linalg.matmul", "aten.mm.default", MulfOp),
    ):
        module = fallback.clone()
        producer = next(op for op in module.walk()
                        if op.name == name and op.attributes.get("prov.aten") == StringAttr(target))
        original = next(op for op in producer.walk() if isinstance(op, arithmetic))
        changed = SubfOp(*original.operands)
        original.parent.insert_op_before(changed, original)
        original.results[0].replace_all_uses_with(changed.result)
        original.parent.erase_op(original)
        with pytest.raises(ValueError, match=f"unrecognized captured order for {target}"):
            _host_orders(module)
    monkeypatch.setattr(cpu_reduction, "_default_x86_source", lambda: True)
    monkeypatch.setattr(cpu_reduction, "_ONEDNN_REVISION", "MKL-DNN")
    monkeypatch.setattr(torch.cpu, "_is_avx512_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: False)
    result = convert(Probes(), args)
    module = parse_module(result.mlir_text)
    orders = _host_orders(module)
    assert orders == {"mean": DEFAULT_X86_F32_MEAN, "mean_1": CAPTURED_F32_MEAN,
                      "mm": AVX512_BF16_MATVEC}

    matvec = next(op for op in module.walk() if op.name == "linalg.generic"
                 and op.attributes.get("prov.aten") == StringAttr("aten.mm.default"))
    lhs_high, rhs_high, lhs_low, rhs_low = (op for op in matvec.walk() if isinstance(op, ExtractOp))
    high, low = lhs_high.indices[-1], lhs_low.indices[-1]
    for lhs, rhs, index in ((lhs_high, rhs_high, low), (lhs_low, rhs_low, high)):
        lhs.operands[2] = index
        rhs.operands[1] = index
    module.verify()
    with pytest.raises(ValueError, match="unrecognized captured order for aten.mm.default"):
        _host_orders(module)

    nodes = [dict(id=row["site"], target=row["overload"], op="call_function")
             for row in result.original_aten_sites]
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest = bundle / "bundle.json"
    manifest.write_text(json.dumps({"environment": {"cpu_capability": "default"}}))
    binding = tmp_path / "source.json"
    record = dict(schema="atlas.authored_capture.v1", bundle_sha256=digest(manifest),
                  source_files={}, host_orders=orders)
    binding.write_text(json.dumps(record))
    trusted = digest(binding)
    assert export_capture_rules(binding, trusted, {}, nodes) == ("default", orders)
    orders["mm"] = "unimplemented"
    binding.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="binding differs from trusted digest"):
        export_capture_rules(binding, trusted, {}, nodes)
    with pytest.raises(ValueError, match="cannot reproduce captured host order"):
        export_capture_rules(binding, digest(binding), {}, nodes)


def test_capture_refuses_negative_zero_matmul_accumulator():
    class Matmul(torch.nn.Module):
        def forward(self, a, b):
            return torch.mm(a, b)

    module = convert(Matmul(), (torch.ones(1, 1), torch.ones(1, 1))).module
    assert _host_orders(module) == {"mm": CAPTURED_F32_MATMUL}
    zero = next(op for op in module.walk() if isinstance(op, ConstantOp)
                and op.attributes.get("prov.aten") == StringAttr("aten.mm.default"))
    assert zero.value == FloatAttr(0.0, f32)
    zero.properties["value"] = FloatAttr(-0.0, f32)
    with pytest.raises(ValueError, match="unrecognized captured order for aten.mm.default"):
        _host_orders(module)


def test_capture_refuses_bf16_mean():
    class Mean(torch.nn.Module):
        def forward(self, value):
            return value.mean()

    value = torch.tensor([256, 1, -256], dtype=torch.bfloat16)
    module = convert(Mean(), (value,)).module
    with pytest.raises(ValueError, match="unsupported captured precision for aten.mean.default"):
        _host_orders(module)


def test_identity_operand_keeps_tuple_producer_and_result():
    graph = torch.fx.Graph()
    pair = graph.placeholder("pair")
    pair.meta["val"] = (torch.zeros(2), torch.ones(2))
    result = graph.call_function(operator.getitem, (pair, 1))
    cast = graph.call_function(torch.ops.aten.to.dtype, (result, torch.float32))
    alias = graph.call_function(torch.ops.aten.alias.default, (cast,))
    for node in (result, cast, alias):
        node.meta["val"] = pair.meta["val"][1]
    assert _authored_operand_source(alias) == (pair, 1)

    cast.args = (result, torch.float64)
    cast.meta["val"] = alias.meta["val"] = torch.ones(2, dtype=torch.float64)
    assert _authored_operand_source(alias) == (cast, 0)

    alias.meta["val"] = torch.ones(1, dtype=torch.float64)
    assert _authored_operand_source(alias) == (alias, 0)


def _authored_fixture(tmp_path, *, split=False):
    activate()
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(32 if split else 64, 32)
            if split:
                self.other = torch.nn.Linear(32, 32)

        def forward(self, x):
            if split:
                left, right = torch.split(x, 32, dim=-1)
                return self.linear(left) + self.other(right)
            return self.linear(x)

    path = tmp_path / "source"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        samples = [(torch.randn(32, 64, dtype=torch.bfloat16),) for _ in range(2)]
        result = export_module(lambda: Projection().bfloat16(), samples, samples,
                               algo="atlas_v1_awq_tile_static", out_dir=path)
        assert result["ok"]
        make_bundle_manifest(path)
    return path


def test_typed_capture_refuses_rebound_weight(tmp_path):
    root = capture_authored(_authored_fixture(tmp_path), tmp_path / "authored")
    binding = json.loads((root.parent / "source.json").read_text())["adapter"]
    mixed = tmp_path / "mixed"
    compile_mixed(root, mixed, design=load_design(Path(os.environ["MERLIN_OOT_DESIGN"])),
                  program="forward", authored=True, policy_sha=binding["policy_sha256"])
    program = open_bundle(root, dialects=(Atlas,)).program("forward")
    changed = [replace(arg, target="linear.weight_codes") if arg.target == "linear.bias" else arg
               for arg in program.arguments]
    with pytest.raises(ValueError, match="authenticated argument"):
        AuthoredSource(mixed / "program.mlir", arguments=changed, values=load_arguments(program), receipt=binding)


def test_mixed_compiler_binds_both_split_results(tmp_path):
    root = capture_authored(_authored_fixture(tmp_path, split=True), tmp_path / "authored")
    binding_path = root.parent / "source.json"
    binding = json.loads(binding_path.read_text())
    calls = binding["adapter"]["atlas"]["calls"]
    uses = [item for call in calls for item in call["operands"] if item["node_id"].startswith("split")]
    assert len({item["node_id"] for item in uses}) == 1
    assert [item["result_index"] for item in uses] == [0, 1]
    options = dict(design=load_design(Path(os.environ["MERLIN_OOT_DESIGN"])), program="forward",
                   authored=True, policy_sha=binding["adapter"]["policy_sha256"])
    compile_mixed(root, tmp_path / "mixed", **options)
    for i, use in enumerate(uses):
        original = use["result_index"]
        use["result_index"] = 1 - original
        binding_path.write_text(json.dumps(binding))
        with pytest.raises(ValueError, match="authenticated producer result"):
            compile_mixed(root, tmp_path / f"rebound_{i}", **options)
        use["result_index"] = original


@pytest.fixture(scope="module")
def two_mlp(tmp_path_factory):
    activate()
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    class TwoMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(32, 32)
            self.fc2 = torch.nn.Linear(32, 32)

        def forward(self, x):
            return torch.relu(self.fc2(torch.relu(self.fc1(x))))

    path = tmp_path_factory.mktemp("two_mlp") / "source"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        samples = [(torch.randn(32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
                   for seed in (41, 42)]
        assert export_module(lambda: TwoMLP().bfloat16(), samples, samples,
                             algo="atlas_v1_awq_tile_static", out_dir=path)["ok"]
        make_bundle_manifest(path)
    return load_export(path)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def frozen(two_mlp, tmp_path_factory):
    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
    root = tmp_path_factory.mktemp("capture")
    assert len(two_mlp.fixtures) == 2
    for case in two_mlp.fixtures:
        capture(ROOT, design, two_mlp.root, root / str(case.index), fixture=case.index)
    return design, root


def test_frozen_rejects_changed_output(two_mlp, frozen, tmp_path, monkeypatch):
    design, _ = frozen
    run = export_capture._Reference.run

    def corrupt(self, *inputs):
        outputs = run(self, *inputs)
        value, = torch.utils._pytree.tree_leaves(outputs)
        value.view(torch.uint8)[0, 0] ^= 1
        return outputs

    monkeypatch.setattr(export_capture._Reference, "run", corrupt)
    with pytest.raises(ValueError, match="fixture 1: authored output differs from sealed reference"):
        export_capture.capture(ROOT, design, two_mlp.root, tmp_path / "changed", fixture=1)


def test_the_hardware_replay_runs_beside_the_capture_and_stops_it_when_it_fails(two_mlp, frozen, tmp_path, monkeypatch):
    design, _ = frozen
    producer, started, save = tmp_path / "fails", tmp_path / "started", export_capture._save
    producer.write_text(f"#!/bin/sh\ntouch {started}\nexit 3\n")
    producer.chmod(0o755)
    monkeypatch.setattr(export_capture.sys, "executable", str(producer))

    def after_the_start(*args):
        end = time.monotonic() + 30
        while not started.exists():
            assert time.monotonic() < end, "the replay has not started while the capture writes its program"
            time.sleep(0.01)
        return save(*args)

    monkeypatch.setattr(export_capture, "_save", after_the_start)
    with pytest.raises(subprocess.CalledProcessError, match="exit status 3"):
        export_capture.capture(ROOT, design, two_mlp.root, tmp_path / "failed", fixture=1)
    assert not (tmp_path / "failed/source.json").exists()


def test_later_fixtures_take_the_first_seal(two_mlp, frozen, tmp_path, monkeypatch):
    design, own = frozen
    stages = PlacedStages(design, two_mlp, False)
    stages.admit(two_mlp.root, tmp_path)
    monkeypatch.setattr(export_capture, "subprocess", None)  # The second capture replays no goldens.
    stages.for_fixture(1).admit(two_mlp.root, tmp_path / "1")
    for name in ("seal.json", "goldens.safetensors"):
        shared = (tmp_path / "1/capture/goldens" / name).read_bytes()
        assert shared == (tmp_path / "capture/goldens" / name).read_bytes() == (own / "1/goldens" / name).read_bytes()


@pytest.mark.parametrize("key, value, error", [
    ("source_sha256", {"model.pt2": "0" * 64}, "another export"),
    ("producer_sha256", "0" * 64, "seal differs"),
    ("goldens_sha256", "0" * 64, "seal differs"),
    ("hardware_sources", {"mxu.accum_torch": "0" * 64}, "another reference"),
    ("torch", "0", "another reference"),
    ("units", {"other": "mxu1"}, "units differ"),
])
def test_wrong_shared_seal_is_refused(two_mlp, frozen, tmp_path, key, value, error):
    wrong = tmp_path / "wrong"
    shutil.copytree(frozen[1] / "0/goldens", wrong)
    seal = json.loads((wrong / "seal.json").read_text())
    case, units = two_mlp.fixtures[1], seal["units"]
    _hardware_outputs(two_mlp, case, tmp_path / "right", units, wrong)
    seal[key] = {**seal[key], **value} if isinstance(value, dict) else value
    (wrong / "seal.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match=error):
        _hardware_outputs(two_mlp, case, tmp_path / "refused", units, wrong)


def test_shared_seal_with_other_fixture_inputs_is_refused(two_mlp, frozen, tmp_path):
    wrong = tmp_path / "wrong"
    shutil.copytree(frozen[1] / "0/goldens", wrong)
    seal = json.loads((wrong / "seal.json").read_text())
    inputs = seal["cases"][1]["inputs"]
    inputs[next(iter(inputs))] = "0" * 64
    (wrong / "seal.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="inputs differ"):
        _hardware_outputs(two_mlp, two_mlp.fixtures[1], tmp_path / "refused", seal["units"], wrong)


def test_pack_all_bf16_words(two_mlp):
    from reference.ref_numerics import e4m3_vpack

    words = torch.arange(65536).short().view(torch.bfloat16)
    for exp in {site["activation"]["exp"] for site in two_mlp.metadata["policy"]["sites"].values()}:
        expected = e4m3_vpack(words, exp)
        assert bytes(pack_bf16_lane(i, exp + 127) for i in range(65536)) == expected.numpy().tobytes()


def _join_placed(program, receipt, arguments, weights, original):
    entry = ir.entry_function(program.module)
    block = entry.body.block
    rows = receipt["occurrences"]
    keys = {arg: row["name"] for arg, row in zip(block.args, arguments, strict=True)}
    joined = {}
    remaining = set(rows)

    def match(target, operands):
        matches = [key for key in remaining if rows[key]["target"] == target and rows[key]["operands"] == operands]
        assert len(matches) == 1, "missing or ambiguous occurrence"
        name, = matches
        remaining.remove(name)
        return name

    dispatches = {d.call: d for d in program.dispatches}
    targets = {"pack_fp8": "atlas_contract.pack_fp8.default", "relu": "atlas_contract.relu_bf16.default",
               "mxu1_matmul": "merlin_contract.tile.default", "scale": "aten.mul.Tensor",
               "bias": "atlas_contract.bias_bf16.default"}
    for op in block.ops:
        if op in dispatches:
            dispatch = dispatches[op]
            operands = [keys[v] for v in op.operands]
            key = match(targets[dispatch.mapping], operands)
            joined[key] = dict(rows[key], function=dispatch.function.sym_name.data, mapping=dispatch.mapping)
            if dispatch.is_tile:
                assert dispatch.sites == ()
                binding = receipt["bindings"][rows[key]["site"]]
                assert binding["unit"] + "_matmul" == dispatch.mapping
                assert torch.equal(weights[operands[1]].view(torch.uint8), original[binding["codes"]])
            elif dispatch.mapping == "pack_fp8":
                assert dispatch.elementwise().scale_code == 120
            elif dispatch.mapping == "scale":
                binding = receipt["bindings"][rows[key]["site"]]
                shift, = binding["shifts"]
                bits = torch.tensor(2.0 ** shift, dtype=torch.bfloat16).view(torch.uint16).item()
                assert dispatch.elementwise().immediate_bits == bits
                joined[key]["immediate_bits"] = bits
            elif dispatch.mapping == "bias":
                binding = receipt["bindings"][rows[key]["site"]]
                assert torch.equal(weights[operands[1]].view(torch.uint8), original[binding["bias"]].view(torch.uint8))
            keys[op.results[0]] = key
        else:
            assert op.name == "func.return"
    assert not remaining
    assert keys[block.last_op.operands[0]] == receipt["outputs"][0]
    return joined


@pytest.fixture(scope="module")
def placed(frozen):
    design, directory = frozen
    for root in (directory / "0", directory / "1"):
        bundle, output = root / "bundle", root / "lowered"
        report = hooks.lower(ROOT, bundle, [design], output, check_level="final",
                             elements=frozenset({"bf16", "f8E4M3FN"}))
        assert report["ok"] and report["quantization"]["admitted"] and report["programs"]["forward"]["check"]
    return frozen


def test_deploy_reports_rule_refusal_and_requires_explicit_alternative(two_mlp, tmp_path, monkeypatch):
    monkeypatch.setattr(export_capture, "_check_bf16", lambda *a, **kw: "test rule refusal")

    def retained(*args):
        raise Refusal("reached retained capture")

    monkeypatch.setattr(AuthoredStages, "admit", retained)
    for allow, message in [(False, "test rule refusal"), (True, "reached retained capture")]:
        out = tmp_path / str(allow)
        with pytest.raises(Refusal, match=message):
            deploy(two_mlp.root, out=out, allow_retained=allow)
        status = json.loads((out / "deploy-status.json").read_text())
        if allow:
            assert status["provider"] == "retained"
        else:
            assert status["status"] == "REFUSED" and status["provider"] == "refused"
            assert status["attempted_provider"] == "placed"
        assert "test rule refusal" in status["placed_refusal"]

    def drift(*args, **kwargs):
        raise ValueError("source drift")

    monkeypatch.setattr(export_capture, "capture", drift)
    with pytest.raises(ValueError, match="source drift"):
        deploy(two_mlp.root, out=tmp_path / "drift", allow_retained=True)


def test_the_retained_route_admits_an_export_without_a_selection(two_mlp, tmp_path):
    source, bundle, out = AuthoredStages(jtag=True).admit(two_mlp.root, tmp_path)
    source.verify_unchanged()
    assert json.loads((out / "capture/source.json").read_text())["source_files"] == two_mlp.inventory
    assert (bundle / "programs/forward/model.mlir").exists()


@pytest.mark.parametrize("options", [{}, {"direct_output": True}], ids=("staged", "direct"))
def test_placed_deploy_packages_gate_image(two_mlp, placed, tmp_path, options):
    from atlas_mlir.deploy import digest

    design, captures = placed
    out = deploy(two_mlp.root, out=tmp_path / "deployment", **options)
    for fixture, root in enumerate((out, out / "fixtures/1")):
        source = captures / str(fixture) / "lowered/forward/interface.mlir"
        planned = rewrite(source.read_text(), pack_dense_rows)
        program = PlacedProgram(planned, design)
        indices = tuple(range(len(program.dispatches)))
        _, slices, hosts = program.image_graph({indices: "gate"})
        assert not hosts
        sliced = tmp_path / f"gate-{fixture}.mlir"
        sliced.write_text(slices["gate"])
        gate = _compile(sliced, source.with_name("context.json"), tmp_path / str(fixture))
        status = json.loads((root / "deploy-status.json").read_text())
        check = root / "kit/qualification/check.json"
        tile = root / "kit/application/tiles/0/0"
        record = json.loads(check.read_text())
        evidence = record["placed"]
        assert status["provider"] == "placed"
        assert status["status"] == "PACKAGED" and status["placed_check_sha256"] == digest(check)
        assert status["fixture"] == evidence["fixture"] == fixture
        graph = root / "kit/application/image-graph.json"
        assert status["placed_compile_sha256"] == evidence["compile_sha256"] == digest(graph)
        linked = json.loads(graph.read_text())
        assert digest(root / "lowered/forward/interface.mlir") == digest(source)
        assert linked["source_sha256"] == sha256(planned.encode()).hexdigest()
        image, = linked["images"]
        assert digest(tile / "compile.json") == image["compile_sha256"]
        assert digest(tile / "input.mlir") == image["input_sha256"] == gate["input_sha256"]
        binary, = record["instruction_images"]
        # Only relocated address literals and the store routine's VMEM strides may change.
        alone = tmp_path / str(fixture) / "compiled"
        code, abi = (alone / "program.bin").read_bytes(), json.loads((alone / "abi.json").read_text())
        assert digest(tile / "program.bin") == sha256(code).hexdigest() == gate["device_image"]["sha256"]
        deployment = json.loads((root / "kit/application/deployment.json").read_text())
        launched, = deployment["provider"]["images"]
        packaged, arena = (root / "kit/application" / launched["path"]).read_bytes(), deployment["resident"]
        assert sha256(packaged).hexdigest() == binary["sha256"]
        before, after = _walk(code, abi, design), _walk(packaged, abi, design)
        assert len(code) == len(packaged)
        expected = [word for word, in struct.iter_unpack("<I", code)]
        placed_words = [word for word, in struct.iter_unpack("<I", packaged)]
        for ((old, _), _), ((new, address), _) in zip(before, after, strict=True):
            assert old == new
            high, *low = old
            expected[high] = expected[high] & 0xFFF | (address + 0x800) & 0xFFFFF000
            for word in low:
                expected[word] = expected[word] & 0xFFFFF | (address & 0xFFF) << 20
        if options.get("direct_output"):
            # The four VMEM advances and the offset of the second half in the store routine.
            for word, advance in ((209, 8), (213, 8), (217, 8), (221, 8), (226, 256)):
                expected[word] = expected[word] & 0xFFFFF | advance << 20
        assert placed_words == expected
        moved = {new - arena["address"] for _, new in after if new >= arena["address"]}
        assert moved and max(moved) < arena["bytes"]
        for label, checks in evidence["checks"].items():
            assert checks == [digest(root / "placed" / label / "0/verification.json")]
        for label in ("positive", "negative"):
            timing, = json.loads((root / f"placed/{label}.json").read_text())
            assert timing["cycles"] == evidence["runs"][label]["cycles"]
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
        assert record["byte_flip"]["changed_byte_count"] == 1


def test_chain_loads_each_shared_parameter_once(placed, tmp_path):
    design, directory = placed
    check_shared_parameters(design, directory / "0", tmp_path)


@pytest.mark.parametrize("fixture", [0, 1])
def test_frozen_placement(two_mlp, placed, fixture):
    design, directory = placed
    root = directory / str(fixture)
    bundle, output = root / "bundle", root / "lowered"
    receipt = json.loads((root / "source.json").read_text())
    assert receipt["fixture"] == fixture and len(receipt["lineage"]) == 6
    assert len(receipt["occurrences"]) == 10
    manifest, = json.loads((bundle / "bundle.json").read_text())["programs"]
    weights = load_file(bundle / "forward/weights.safetensors")
    original = load_file(two_mlp.export_dir / "model.safetensors")
    assert len(manifest["arguments"]) == 5
    for row in manifest["arguments"]:
        if row["kind"] == "input":
            value = load_file(bundle / "forward" / row["source"])[row["key"]]
            assert value.view(torch.uint8).numpy().tobytes() == two_mlp.fixtures[fixture].inputs[0].read_bytes()
    module = ir.parse((bundle / "forward/model.mlir").read_text())
    positions = {op: i for i, op in enumerate(ir.entry_function(module).body.block.ops)}
    restores = [recognize(computation(op, positions)[2].block) for op in positions
                if op.attributes.get("prov.aten") == StringAttr("aten.mul.Tensor") and op.name == "linalg.generic"]
    assert [(s.operation, s.immediate_bits) for s in restores] == [("multiply", (127 - 18) << 7)] * 2

    program = PlacedProgram((output / "forward/interface.mlir").read_text(), design)
    assert all(d.unit == design.name for d in program.dispatches)
    assert Counter(d.mapping for d in program.dispatches) == {"mxu1_matmul": 2, "relu": 2, "pack_fp8": 2,
                                                           "scale": 2, "bias": 2}
    joined = _join_placed(program, receipt, manifest["arguments"], weights, original)
    check_frozen_image(design, two_mlp, root, fixture, joined)
    (root / "placed.json").write_text(json.dumps(joined, indent=2))
    for mapping in ("mxu1_matmul", "bias"):
        left, right = (d.call for d in program.dispatches if d.mapping == mapping)
        left.operands[1], right.operands[1] = right.operands[1], left.operands[1]
        with pytest.raises(AssertionError, match="ambiguous occurrence"):
            _join_placed(program, receipt, manifest["arguments"], weights, original)
        left.operands[1], right.operands[1] = right.operands[1], left.operands[1]


@pytest.mark.parametrize("fault", ["pack", "relu", "tile", "all_linears", "restore", "unlabeled",
                                   "missing", "refused", "duplicate",
                                   "activation_edge", "bias_edge", "codes", "exponent", "unit", "output"])
def test_frozen_lineage_rejects_corruption(two_mlp, frozen, fault):
    from atlas_mlir_native import export_capture as capture

    design, directory = frozen
    root = directory / "0"
    original, _ = load_saved_program(two_mlp)
    deployed = torch.export.load(root / "deployed.pt2")
    receipt = json.loads((root / "source.json").read_text())
    reports, bindings = receipt["reports"], receipt["bindings"]
    calls = [n for n in deployed.graph.nodes if n.op == "call_function"]
    targets = {"pack": torch.ops.atlas_contract.pack_fp8.default, "relu": torch.ops.atlas_contract.relu_bf16.default,
               "tile": torch.ops.merlin_contract.tile.default}
    if fault == "all_linears":
        first, second = bindings
        for node in calls:
            label, = node.meta["custom"]["m2m_lineage"]
            if label in bindings:
                node.meta["custom"]["m2m_lineage"] = [second if label == first else first]
    elif fault == "restore":
        next(n for n in calls if n.target == torch.ops.aten.mul.Tensor).update_arg(1, 2.0 ** -17)
    elif fault in targets:
        a, b = (n.meta["custom"] for n in calls if n.target == targets[fault])
        a["m2m_lineage"], b["m2m_lineage"] = b["m2m_lineage"], a["m2m_lineage"]
    elif fault == "unlabeled":
        next(n for n in calls if n.target == torch.ops.aten.full.default).meta.pop("custom")
    elif fault == "missing":
        reports.pop()
    elif fault == "refused":
        reports[0]["status"] = "refused"
    elif fault == "duplicate":
        reports.append(reports[0])
    elif fault in ("activation_edge", "bias_edge"):
        target, slot = (targets["tile"], 0) if fault == "activation_edge" else (torch.ops.atlas_contract.bias_bf16.default, 1)
        a, b = (n for n in calls if n.target == target)
        b.update_arg(slot, a.args[slot])
    elif fault == "codes":
        first = next(n for n in calls if n.target == targets["tile"])
        key = deployed.graph_signature.inputs_to_buffers[first.args[1].name]
        deployed.state_dict[key].view(torch.uint8)[0, 0] ^= 1
    elif fault == "unit":
        next(iter(bindings.values()))["unit"] = "mxu0"
    elif fault == "exponent":
        key = next(iter(bindings.values()))["exponent"]
        original.state_dict[key].view(torch.uint8)[0, 0] ^= 1
    else:
        earlier = next(n for n in calls if n.target == targets["relu"])
        next(n for n in deployed.graph.nodes if n.op == "output").args = ((earlier,),)
    with pytest.raises(ValueError, match="lineage|authored site|changed|output edge"):
        capture.lineage(original, deployed, reports, bindings, design)


@pytest.mark.parametrize("fault", ["missing", "stale", "unadmitted", "other_mapping"])
def test_frozen_requires_matching_recipe(frozen, fault):
    design, _ = frozen
    recipe = reference_recipe(design, "mxu1_matmul")
    changes = {"missing": None, "stale": dict(recipe, contract_sha256="0" * 64),
               "unadmitted": dict(recipe, granularity="tensor"),
               "other_mapping": reference_recipe(design, "mxu0_matmul")}
    with pytest.raises(ValueError, match="recipe"):
        check_recipe(ROOT, design, changes[fault])


@pytest.mark.parametrize("field", ["codes", "scale_exp", "bias", "activation", "calibration",
                                   "granularity", "permission", "policy"])
def test_frozen_rule_checks_each_site(two_mlp, frozen, field):
    from m2m.quantize.authored import rewrite

    design, _ = frozen
    source, _ = load_saved_program(two_mlp)
    bundle = replace(two_mlp, metadata=deepcopy(two_mlp.metadata))
    policy = bundle.metadata["policy"]
    second = policy["sites"]["fc2"]
    if field in ("codes", "scale_exp", "bias"):
        key = second["bias"]["tensor"] if field == "bias" else second["weight"][field]
        source.state_dict[key].view(torch.uint8).reshape(-1)[0] ^= 1
    elif field == "activation":
        second["activation"]["exp"] += 1
    elif field == "calibration":
        for p in (policy, bundle.metadata["fx_policy"]):
            p["sites"]["fc2"]["activation"]["tensor"] = "fc1.input_scale_exp"
    elif field == "permission":
        for p in (policy, bundle.metadata["fx_policy"]):
            p["accumulate"]["allowed_mxu"] = ["mxu1"]
            p["sites"]["fc2"]["allowed_mxu"] = ["mxu0"]
    elif field == "granularity":
        for p in (policy, bundle.metadata["fx_policy"]):
            p["sites"]["fc2"]["weight"]["granularity"] = "tensor"
    else:
        del policy["sites"]["fc2"]
    with pytest.raises(ValueError, match="fc2"):
        rewrite(source, quantizer(design, source, bundle, {}))


def test_frozen_unit_is_local_to_site():
    policy = {"accumulate": {"mxu": "sa"}, "sites": {"a": {}, "b": {}}}
    assert resolve_unit(policy, "a") == "mxu1"
    policy["sites"]["b"]["allowed_mxu"] = ["mxu0"]
    with pytest.raises(ValueError, match="widens"):
        resolve_unit(policy, "b")
    policy["accumulate"]["allowed_mxu"] = ["mxu0", "mxu1"]
    with pytest.raises(ValueError, match="select one"):
        resolve_unit(policy, "a")
    assert resolve_unit(policy, "a", "mxu1") == "mxu1"
    assert resolve_unit(policy, "a", "mxu0") == resolve_unit(policy, "b") == "mxu0"
    with pytest.raises(ValueError, match="authorized"):
        resolve_unit(policy, "b", "mxu1")
    with pytest.raises(ValueError, match="missing policy"):
        resolve_unit(None, "a")


def _readout(lhs, rhs, seed):
    return lhs.clone()


def _readout_fake(lhs, rhs, seed):
    return torch.empty_like(lhs)


@pytest.mark.parametrize("word", [1, 0x7f80, 0x0080])
def test_frozen_restore_checks_raw_and_scaled_domain(word):
    pins = ("test", "readout", "design", "contract")
    register_implementation(*pins, _readout, fake=_readout_fake)

    class Restore(torch.nn.Module):
        def forward(self, x):
            return tile(x, x, *pins) * (2.0 ** -18), x * x

    value = torch.tensor([word], dtype=torch.uint16).view(torch.bfloat16)
    model = torch.export.export(Restore(), (value,)).module()
    with pytest.raises(ValueError, match="finite normal"):
        _Reference(model).run(value)
    # A host multiply is not a tile restore and stays unchecked.
    _Reference(torch.export.export(Restore(), (value.new_ones(1),)).module()).run(value.new_ones(1))


def test_frozen_mxu0_preserves_the_previous_k_panel():
    design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
    identity = _tile_identity(design, "mxu0")
    x = torch.ones((32, 64)).to(torch.float8_e4m3fn)
    layer = FrozenLinear(identity, x.view(torch.uint8), [0])
    args = (x, None, None, None, None, "bfloat16", "atlas_e4m3")
    program = torch.export.export(layer, args)
    first, second = [node for node in program.graph.nodes if node.target == torch.ops.merlin_contract.tile.default]
    assert first.args[3] == second.args[3] == "mxu0_matmul" and second.args[-1] is first
    assert torch.all(program.module()(*args) == 64)


@pytest.mark.parametrize("rows, columns", [(2, 3), (3, 2)])
def test_frozen_linear_chains_the_shorter_side_first(rows, columns):
    identity = _tile_identity(load_design(Path(os.environ["MERLIN_OOT_DESIGN"])), "mxu0")
    weight = torch.arange(1, columns + 1).repeat_interleave(32)[:, None].expand(-1, 32).to(torch.float8_e4m3fn)
    layer = FrozenLinear(identity, weight.contiguous().view(torch.uint8), [0] * columns)
    args = (torch.ones((32 * rows, 32)).to(torch.float8_e4m3fn), None, None, None, None, "bfloat16", "atlas_e4m3")
    program = torch.export.export(layer, args)
    buffers = program.graph_signature.inputs_to_buffers
    order = [buffers[node.args[1].name] for node in program.graph.nodes
             if node.target == torch.ops.merlin_contract.tile.default]
    # Neighbouring chains share the weights of a column, or follow the rows when there are more of them.
    one, many = (range(rows), range(columns)) if columns > rows else (range(columns), range(rows))
    assert order == [f"w_{32 * (b if columns > rows else a)}_0" for b in many for a in one]
    expected = torch.arange(1, columns + 1).repeat_interleave(32).expand(32 * rows, -1) * 32
    assert torch.equal(program.module()(*args), expected.to(torch.bfloat16))
