"""Deploy two MLP images around a host cumsum over the columns and grade the linked program on Penguin."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
import json
from multiprocessing import active_children
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import merlin
import numpy as np
import pytest
import torch
from atlas_mlir.deploy_placed import moved_exponents, moves_its_ports, PlacedStages, scaled_inputs
from merlin.compiler.frontend import ir
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository.dispatch_checks import verify_image_graph
from merlin.verification import native
from merlin.verification.numerical import load_program
from merlin.verification.reference import storage_dtype
from safetensors.torch import load_file, save_file
from xdsl.dialects import arith
from xdsl.dialects.builtin import ArrayAttr, DenseIntOrFPElementsAttr, IntegerAttr, StringAttr, SymbolRefAttr, UnitAttr
from xdsl.dialects.func import CallOp, FuncOp

from frozen_image import exact
from test_hardware_goldens import goldens
from test_image_plan import SILU, SPEC, _framed, _grid, _with_lanes, design, small, straight
from test_mixed_matrix_image import ROOT
from atlas_mlir import deploy_placed, image_graph, image_graph as graph, shared_build, toolchain
from atlas_mlir.deploy import deploy, digest, Refusal, same_program, verify_placed_kit
from atlas_mlir.exactness import penguin_model
from atlas_mlir.exactness.penguin_model import verify_runner
from atlas_mlir.export_intake import load_inputs, load_saved_program
from atlas_mlir.image_graph import (DENSE_ROWS, ROOT as DEPLOY, _ends, _launches, _loop_words, _looped, _ordered,
                                    _products, _recut, _reloads, _shared, _with_packs, CapacityError, image_capacity,
                                    native_host_binder, order_by_plan, order_by_product, pack_dense_rows, plan_images)
from atlas_mlir.toolchain import bin_dir
from atlas_mlir.torchao import activate
from atlas_mlir_native import authored_application, export_capture, export_loader, launch_link
from atlas_mlir_native.export_capture import capture, panels
from atlas_mlir_native.export_loader import load_export
from atlas_mlir_native.launch_link import launch_groups
from atlas_mlir_native.virtual_quantizer import peaks
from merlin.compiler.placement import outlined
from merlin.oot import repository
from merlin.oot.grading.probe import compile as compile_oot
from merlin.oot.repository import hooks
from merlin.runtime.device_image import image_binder, link_image_calls, link_runtime_calls, load_image
from placed_text import rewrite
from test_frozen_units import _export, _Fp32Head, _SharedAttention
from test_loop_image import image, lower
from tools.check_penguin_image import check
from transformers import LlamaConfig
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import eager_attention_forward, LlamaAttention

sys.path.insert(0, str(ROOT / "tools"))
from check_compiled_tile import validate_image  # noqa: E402
from check_delay_floors import decode_image  # noqa: E402
import check_compiled_tile  # noqa: E402
import compile as image_compiler  # noqa: E402

FLIP = 1  # The sign byte of the first activation.
CUMSUM = {"site": "cumsum", "target": "aten.cumsum.default",
          "reason": "requires a sum along the last dimension, not 0 of 2"}
link = partial(image_graph.link, design=design, design_path=SPEC)


@pytest.fixture(scope="module", autouse=True)
def exporter():
    """Any case can run alone."""
    activate()


def _source(path, **export):
    """An export with the manifest that a deploy reads."""
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    source = _export(path / "source", **export)
    make_bundle_manifest(source.root)
    return source


def _bytes(value):
    return value.contiguous().view(torch.uint8).numpy().tobytes()


def _cumsum(path, dim):
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    class MLPCumsumMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(32, 32)
            self.fc2 = torch.nn.Linear(32, 32)

        def forward(self, x):
            return torch.relu(self.fc2(torch.cumsum(torch.relu(self.fc1(x)), dim=dim)))

    def build():
        module = MLPCumsumMLP().to(torch.bfloat16)
        generator = torch.Generator().manual_seed(17)
        for linear in (module.fc1, module.fc2):
            with torch.no_grad():
                linear.weight.copy_(torch.randn(32, 32, generator=generator, dtype=torch.float64) * 32 ** -0.5)
                linear.bias.copy_(torch.randn(32, generator=generator, dtype=torch.float64) * 32 ** -0.5)
        return module

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        samples = [(torch.randn(32, 32, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
                    .to(torch.bfloat16),) for seed in (41, 42)]
        assert export_module(build, samples, samples, algo="atlas_v1_awq_tile_static", out_dir=path)["ok"]
        make_bundle_manifest(path)
    return load_export(path)


@pytest.fixture(scope="module")
def cumsum(tmp_path_factory):
    """Atlas sums only along rows, so this sum stays on the host."""
    return _cumsum(tmp_path_factory.mktemp("mlp_cumsum_mlp") / "source", 0)


def test_a_cumsum_along_the_rows_joins_both_images(tmp_path):
    out = deploy(_cumsum(tmp_path / "source", -1).root, out=tmp_path / "deployment")
    for record in exact(out, out / "fixtures/1"):
        assert not record["placed"]["host_ops"] and record["positive"]["launch_count"] == 1
        assert record["random"]["result"] == "EXACT"
        steps, = record["placed"]["launches"][0]["steps"]
        assert steps[0] == [0, 64]  # The input is one tile.


@pytest.mark.parametrize("fault", (None, "overwritten"))
def test_a_later_launch_reads_a_tensor_that_the_host_never_copies(tmp_path, monkeypatch, apart, fault):
    check, launches = PlacedStages._check_placed, []

    def checked(self, context, gate):
        first, second = self.launches
        launches.append((first, second))
        if fault:  # The host writes this place between the two launches.
            self.launches[1] = replace(second, inputs=(*second.inputs, *second.relayed))
        return check(self, context, gate)

    monkeypatch.setattr(PlacedStages, "_check_placed", checked)
    source = _cumsum(tmp_path / "source", -1).root
    if fault:
        with pytest.raises(Refusal, match="reads a place where no earlier launch stored this tensor"):
            deploy(source, out=tmp_path / "deployment")
        return
    out = deploy(source, out=tmp_path / "deployment")
    for root, (first, second) in zip((out, out / "fixtures/1"), launches, strict=True):
        assert second.relayed and not first.outputs
        stored = {port["address"] for port in first.stored}
        assert {port["address"] for _, port in second.relayed} <= stored
        assert not stored & {port["address"] for port in second.stored}
        record, = exact(root)
        assert record["positive"]["launch_count"] == 2
        verify_placed_kit(root / "kit", json.loads((root / "deploy-status.json").read_text()))


def boundary(cumsum, x):
    """Replay the sealed FX graph on hardware numerics and keep the values around the host cumsum."""
    graph = torch.export.load(cumsum.graph_path).module()
    engine = goldens.replay(goldens.hardware(), graph)
    node, = (n for n in graph.graph.nodes if n.target is torch.ops.aten.cumsum.default)
    values, step = {}, engine.run_node

    def run_node(n):
        values[n.name] = step(n)
        return values[n.name]

    engine.run_node = run_node
    x = torch.frombuffer(bytearray(x), dtype=torch.bfloat16).reshape(32, 32)
    output = engine.run(x)
    return _bytes(values[node.args[0].name]), _bytes(values[node.name]), _bytes(output)


def flipped(value):
    changed = bytearray(value)
    changed[FLIP] ^= 0x80
    return bytes(changed)


@pytest.fixture
def apart(monkeypatch, straight):
    """A frame of 5 tiles, and a launch for each image.

    Deploy starts a process for the second fixture, where these limits do not hold, so it runs in this one, after the
    first.
    """
    capacity, groups = image_graph.image_capacity, authored_application.launch_groups
    pool = SimpleNamespace(submit=lambda *args, **kwargs: SimpleNamespace(result=partial(*args, **kwargs)), shutdown=int)
    monkeypatch.setattr("atlas_mlir.deployment_link.worker_pool", lambda workers: pool)
    monkeypatch.setattr(image_graph, "image_capacity", lambda *args: _framed(capacity(*args), 5))
    monkeypatch.setattr(authored_application, "launch_groups",
                        lambda calls, images, capacity, *rest: groups(calls, images, 0, *rest))


@pytest.fixture
def copied(monkeypatch):
    """The host copies an input that is one tile too, like any tile that has no other place."""
    monkeypatch.setattr(authored_application, "_standing", lambda *_: {})


@pytest.fixture(scope="module")
def cases(cumsum, tmp_path_factory):
    cases = {}
    for case in cumsum.fixtures:
        root = tmp_path_factory.mktemp(f"cumsum_{case.index}") / "case"
        capture(ROOT, design, cumsum.root, root, fixture=case.index)
        report = hooks.lower(ROOT, root / "bundle", [design], root / "lowered", check_level="final",
                             elements=frozenset({"bf16", "f8E4M3FN"}))
        assert report["ok"] and report["programs"]["forward"]["check"]
        hosts = json.loads((root / "source.json").read_text())["host_operations"]
        assert hosts == [CUMSUM]
        source = root / "lowered/forward/interface.mlir"
        data = load_program(root / "bundle", "forward", io_only=True)
        manifest, = json.loads((root / "bundle/bundle.json").read_text())["programs"]
        live, = (r["index"] for r in manifest["arguments"] if r["kind"] == "input")
        arguments = tuple(a.tobytes() for a in data.arguments)
        key = f"case_{case.index}.output_0"
        expected = load_file(root / "goldens/goldens.safetensors")[key].view(torch.uint8).numpy().tobytes()
        seal = json.loads((root / "goldens/seal.json").read_text())
        assert sha256(expected).hexdigest() == seal["cases"][case.index]["outputs"][key]
        # Before linking, check the host region natively on independently captured boundary values.
        program = PlacedProgram(source.read_text(), design)
        selection = plan_images(program, image_capacity(design))
        source = source.with_name("planned.mlir")
        source.write_text(ir.print_generic(program.module))
        _, _, hosts = program.image_graph(selection)
        (symbol, region), = hosts.items()
        compiled = native.compile_program(region, root / "boundary", name=symbol)
        captured = {"fixture": boundary(cumsum, arguments[live]), "flipped": boundary(cumsum, flipped(arguments[live]))}
        assert captured["fixture"][2] == expected and captured["flipped"][2] != expected
        element, = compiled["arguments"]
        for relu, total, _ in captured.values():
            words = np.frombuffer(relu, dtype=np.uint16).copy()
            words[np.argmax(words & 0x7FFF)] ^= 0x8000
            for value, agrees in ((relu, True), (words.tobytes(), False)):
                (host,), _ = native.execute(compiled, [np.frombuffer(value, dtype=storage_dtype(element))
                                                       .reshape(32, 32)], repeats=1)
                assert (host.tobytes() == total) is agrees  # A wrong boundary value changes the result.
        record = link(source, root / "linked", selection=selection, context=source.with_name("context.json"))
        cases[case.index] = dict(root=root, record=record, arguments=arguments, live=live, expected=expected,
                                 captured=captured, selection=selection, source=source)
    return cases


@pytest.mark.parametrize("case", [0, 1])
def test_cumsum_graph_is_exact_and_fails_wrong_results(cases, case):
    row = cases[case]
    root, record, out = row["root"], row["record"], row["root"] / "linked"
    assert [g["indices"] for g in record["groups"]] == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    assert len(record["images"]) == 2 and record["hosts"] == ["__merlin_host_0"]
    host = record["host_regions"]["__merlin_host_0"]
    assert host["target_triple"] == "riscv64-unknown-elf"
    assert (out / host["rv64_object"]).read_bytes()[:4] == b"\x7fELF" and host["native_sha256"] != host["rv64_sha256"]
    module = ir.parse((out / "linked.mlir").read_text())
    calls = [op for op in ir.entry_function(module).body.block.ops if isinstance(op, CallOp)]
    assert [c.callee.root_reference.data for c in calls] == ["atlas_image_0", "__merlin_host_0", "atlas_image_1"]
    declarations = {op.sym_name.data: op for op in module.ops if isinstance(op, FuncOp) and not op.body.blocks}

    runner = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    runner_digest = verify_runner(runner)
    images = {s: load_image(out / f"{s}/compiled/compile.json", design) for s in ("atlas_image_0", "atlas_image_1")}
    digests = [sha256(images[s].code).hexdigest() for s in ("atlas_image_0", "atlas_image_1")]
    seen = []
    bind_native = native_host_binder(out, record)

    def bind_host(symbol, signature):
        run = bind_native(symbol, signature)
        return lambda arguments, context=None: seen.append(arguments[0]) or run(arguments, context)

    invoke = link_image_calls(out / "linked.mlir", design=design, bind=image_binder(ROOT, design=design, penguin=runner),
                              bind_host=bind_host)

    def execute(name, arguments, reference):
        timings = []
        actual, = invoke(list(arguments), timings.append)
        assert [t["image_sha256"] for t in timings] == digests
        for timing in timings:
            assert timing["halt"] == "ecall" and timing["numerics"] == "rtl"
            assert timing["executable_sha256"] == runner_digest
        outcome = {"launches": timings, "dma_bytes": sum(d["bytes"] for t in timings for d in t["dma"]),
                   "golden_sha256": [sha256(reference).hexdigest()], "output_sha256": [sha256(actual).hexdigest()]}
        (root / f"{name}.json").write_text(json.dumps(outcome, indent=2))
        return actual

    entry = list(ir.entry_function(module).body.block.args)
    assert calls[0].arguments[0] is entry[row["live"]] and calls[2].arguments[0] is calls[1].results[0]
    assert all(v in entry for c in (calls[0], calls[2]) for v in c.arguments[1:])

    def grade(name, x, relu, total, final, *, interlocked=True):
        """Grade each image call with the whole-frame grader on independently replayed boundary values."""
        results = []
        for call, first, golden in ((calls[0], x, relu), (calls[2], total, final)):
            symbol = call.callee.root_reference.data
            arguments = [first, *(row["arguments"][entry.index(v)] for v in call.arguments[1:])]
            result = check(images[symbol], arguments, (golden,), root / name / symbol, runner=runner,
                           runner_sha256=runner_digest, interlocked=interlocked, design=design,
                           signature=declarations[symbol].function_type)
            assert result["completed"] and result["model"]["numerics"] == "rtl" and result["model"]["cycles"] > 0
            assert result["passed"] == result["memory_exact"]
            results.append(result)
        return results

    arguments, expected, live = row["arguments"], row["expected"], row["live"]
    fixture, flip = row["captured"]["fixture"], row["captured"]["flipped"]
    assert execute("invoke", arguments, expected) == expected
    assert seen.pop() == fixture[0]
    exact = grade("exact", arguments[live], *fixture)
    assert all(r["passed"] for r in exact)
    assert all(r["passed"] for r in grade("strict", arguments[live], *fixture, interlocked=False))

    changed = (*arguments[:live], flipped(arguments[live]), *arguments[live + 1:])
    negative = execute("invoke-flip", changed, flip[2])
    assert negative == flip[2] and negative != expected
    assert seen.pop() == flip[0]
    assert all(a != b for a, b in zip(flip, fixture, strict=True))
    replayed = grade("replay", changed[live], *flip)
    mismatch = grade("mismatch", changed[live], fixture[0], flip[1], fixture[2])
    assert all(r["passed"] for r in replayed) and not any(r["passed"] for r in mismatch)
    assert [r["actual_memory_sha256"] for r in mismatch] == [r["expected_memory_sha256"] for r in replayed]

    wrong = bytes([expected[0] ^ 1]) + expected[1:]
    corrupt = grade("corrupt", arguments[live], *fixture[:2], wrong)
    assert corrupt[0]["passed"] and not corrupt[1]["passed"]
    assert corrupt[1]["actual_memory_sha256"] == exact[1]["expected_memory_sha256"]


@pytest.mark.parametrize("half", [False, True])
def test_deploy_refuses_a_launch_that_reads_a_place_which_nothing_wrote(cumsum, copied, tmp_path, monkeypatch, half):
    check = PlacedStages._check_placed

    def unwritten(self, context, gate):
        (value, port), *others = self.launches[0].inputs
        written = [(value, dict(port, bytes=port["bytes"] // 2))] if half else []
        self.launches[0] = replace(self.launches[0], inputs=(*written, *others))
        return check(self, context, gate)

    monkeypatch.setattr(PlacedStages, "_check_placed", unwritten)
    with pytest.raises(Refusal, match="reads a place that neither the host nor an earlier image wrote"):
        deploy(cumsum.root, out=tmp_path / "deployment")


def test_deploy_packages_linked_images_and_host(cumsum, tmp_path, monkeypatch):
    loaded, load = [], torch.export.load
    monkeypatch.setattr(torch.export, "load", lambda path, **options: loaded.append(Path(path).name) or load(path, **options))
    with _limit(300):
        out = deploy(cumsum.root, out=tmp_path / "deployment")
    monkeypatch.undo()
    assert loaded.count("deployed.pt2") == 2  # The capture reads its file back, and all checks after it share one read.
    # A copy keeps the time of its source, so the second fixture took the seal of the first.
    seals = [root / "capture/goldens/seal.json" for root in (out, out / "fixtures/1")]
    assert seals[0].stat().st_mtime_ns == seals[1].stat().st_mtime_ns
    taken = {name: digest(out / name / "build.json") for name in ("lowered", "compiled")}
    for fixture, root in enumerate((out, out / "fixtures/1")):
        status = json.loads((root / "deploy-status.json").read_text())
        assert status["status"] == "PACKAGED" and status["provider"] == "placed"
        assert status.get("shared_build") == ({"fixture": 0, **taken} if fixture else None)
        kit = root / "kit"
        record = json.loads((kit / "qualification/check.json").read_text())
        placed = record["placed"]
        graph = kit / "application/image-graph.json"
        assert digest(graph) == status["placed_compile_sha256"] == placed["compile_sha256"]
        assert placed["fixture"] == fixture and placed["launch_ceiling"] == 2
        assert placed["host_ops"] == [CUMSUM]
        assert len(placed["sites_on_atlas"]) == 6 and len(json.loads(graph.read_text())["hosts"]) == 1
        assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"
        assert record["byte_flip"]["changed_byte_count"] == 1
        for label in ("positive", "negative"):
            assert record[label]["launch_count"] == len(placed["checks"][label]) == 2
        assert list(placed["checks"]) == ["positive", "strict", "corrupt", "negative", "mismatch"]
        for label, frames in placed["checks"].items():
            assert frames == [digest(root / "placed" / label / str(i) / "verification.json") for i in range(2)]
        verify_placed_kit(kit, status)
        program = kit / "application/tiles/1/program.bin"
        words = program.read_bytes()
        program.write_bytes(words[:-4])
        with pytest.raises(Refusal, match="launch differs from its images"):
            verify_placed_kit(kit, status)
        program.write_bytes(words)
        second = kit / "application/tiles/1/0/compile.json"
        second.write_bytes(second.read_bytes() + b" ")
        with pytest.raises(Refusal, match="image changed"):
            verify_placed_kit(kit, status)


@pytest.mark.parametrize("spare", [0, 1])
def test_a_launch_needs_fewer_cycles_than_the_limit(cumsum, tmp_path, monkeypatch, spare):
    limit = penguin_model.IMAGE_MAX_CYCLES
    run_at = penguin_model.run_at

    def slow(*args, **kwargs):
        run, memory = run_at(*args, **kwargs)
        return replace(run, cycles=limit - spare), memory

    monkeypatch.setattr(penguin_model, "run_at", slow)
    # One cycle below the bound passes this check, and then differs from the cycles of the application.
    reason = ("launch took other cycles than in the application" if spare else
              rf"launch of \w+ ran for {limit} cycles, and a launch may take fewer than {limit}")
    with pytest.raises(Refusal, match=reason):
        deploy(cumsum.root, out=tmp_path / "deployment")


def test_deploy_refuses_a_launch_that_reads_a_bit_of_vmem_which_nothing_wrote(cumsum, tmp_path, monkeypatch):
    """The bit is 0 where each image runs alone and in the application's launches, so only the joined launch shows it."""
    run_at = penguin_model.run_at

    def unwritten(*args, vmem_fill=penguin_model.VMEM_FILL, **kwargs):
        run, memory = run_at(*args, vmem_fill=vmem_fill, **kwargs)
        return run, bytes([memory[0] ^ vmem_fill & 2]) + memory[1:]

    assert not penguin_model.VMEM_FILL & 2
    monkeypatch.setattr(penguin_model, "run_at", unwritten)
    with pytest.raises(Refusal, match="launch differs from its images run alone"):
        deploy(cumsum.root, out=tmp_path / "deployment")


@pytest.mark.parametrize("fault", ("layout", "reads", "writes"))
def test_deploy_refuses_a_copy_that_only_the_board_would_get_wrong(cumsum, tmp_path, monkeypatch, fault):
    """The layout is wrong with direct access alone, or the host copies the operands or the results while the device runs."""
    layout, write = "  size_t half = rows * bytes, row = whole", authored_application._placed_source
    wait = "  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);\n"

    def while_it_runs(*args, **more):
        text = write(*args, **more)
        copy, = (line for line in text.splitlines(True) if line.startswith(f"  if (move(ctx, ports, {fault}, "))
        assert text.count(wait) == 1
        return text.replace(copy, "").replace(wait, copy + wait)

    if fault == "layout":
        assert authored_application._TRANSFER.count(layout) == 1
        monkeypatch.setattr(authored_application, "_TRANSFER",
                            authored_application._TRANSFER.replace(layout, "  whole |= direct;\n" + layout))
    else:
        monkeypatch.setattr(authored_application, "_placed_source", while_it_runs)
    with pytest.raises(Refusal, match="bound model execution refused" + (" by a memory fault" if fault != "layout" else "; see")):
        deploy(cumsum.root, out=tmp_path / "deployment", direct_output=False)
    log = (tmp_path / "deployment/exact.log").read_text()
    assert fault != "layout" or "positive execution differs from frozen expected output" in log


class _Sum(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32, bias=False)

    def forward(self, x, y):
        return self.linear(x) + y


@pytest.mark.parametrize("skip", (False, True))
def test_deploy_refuses_a_host_that_leaves_out_an_operand_of_zeros(copied, tmp_path, monkeypatch, skip):
    """The zeros of the checked inputs would hide it, since the loader clears the ports."""
    copy = "    if (transfer(ctx, ports[operand->port].address,"
    assert authored_application._MOVE.count(copy) == 1
    if skip:
        monkeypatch.setattr(authored_application, "_MOVE", authored_application._MOVE.replace(copy, """
    const uint8_t *tile = (const uint8_t *)tiles[operand->tile] + operand->first;
    if (write && !tile[0] && !memcmp(tile, tile + 1, unit * operand->used - 1)) continue;
""" + copy))
    cases = [(torch.randn(32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),
              torch.zeros(32, 32, dtype=torch.bfloat16)) for seed in (41, 42)]
    if not skip:
        _deploy_first(tmp_path, module=_Sum, cases=cases)
        return
    with pytest.raises(Refusal, match="bound model execution refused"):
        _deploy_first(tmp_path, module=_Sum, cases=cases)
    assert "positive execution differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()


class _Again(torch.nn.Module):
    """Both launches give the same tile if only the last row of the input is not zero, since the sum then changes nothing.

    The output never uses the result of the first launch.
    """

    def __init__(self):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(32, 32, bias=False) for _ in range(2))
        self.second.weight.data = self.linear.weight.data.clone()

    def forward(self, x):
        return self.second(torch.cumsum(torch.cat((x, self.linear(x))), -2)[:32])


@pytest.mark.parametrize("fault", (None, "unused", "early", "late", "unwaited", "direct"))
def test_deploy_refuses_a_copy_while_a_launch_runs_even_if_its_bytes_are_right(copied, tmp_path, monkeypatch, fault):
    """A result copied before its wait, which no output uses or which equals the last one, or an equal operand after its start."""
    if fault == "early":
        # Copy through the workspace so there is a transfer to move ahead of the wait.
        monkeypatch.setattr(authored_application, "_held_ports", lambda *_: {})
    write, launches = authored_application._placed_source, []
    wait = "  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);\n"

    def last(*args, **more):
        text = write(*args, **more)
        launches.append(args[1])
        ports = "reads" if fault == "late" else "writes"
        copy, = (line for line in text.splitlines(True) if line.startswith(f"  if (move(ctx, ports, {ports}, "))
        assert text.count(wait) == 1
        if not fault or len(launches) != (1 if fault == "unused" else 2):
            return text
        if fault == "early":
            assert "writes, 1," in copy
        return text.replace(wait, "") if fault in ("unwaited", "direct") else text.replace(copy, "").replace(wait, copy + wait)

    monkeypatch.setattr(authored_application, "_placed_source", last)
    cases = [(torch.zeros(32, 32, dtype=torch.bfloat16),) for _ in range(2)]
    for seed, (x,) in enumerate(cases):
        x[31] = torch.randn(32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed))
    if fault:
        reason = "; see" if fault == "direct" else " by a memory fault"
        with pytest.raises(Refusal, match="bound model execution refused" + reason):
            _deploy_first(tmp_path, module=_Again, cases=cases, direct_output=fault == "direct")
        log = (tmp_path / "deployment/exact.log").read_text()
        assert "RUN negative" not in log
        assert fault != "direct" or "the host did not wait for the last launch" in log
    else:
        _deploy_first(tmp_path, module=_Again, cases=cases, direct_output=False)
    first, second = (launch.outputs for launch in launches)
    if fault == "direct":
        assert first and not second
    else:
        assert [port["address"] for _, port in first] == [port["address"] for _, port in second]


class _Planes(torch.nn.Module):
    """Each column of the product is a row of the output."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 64, bias=False)

    def forward(self, x):
        return self.linear(x).transpose(-1, -2)


@pytest.mark.parametrize("module, name", [(lambda: _Apart(True), "_join_source"), (_Planes, "_turn_source")])
def test_deploy_refuses_an_output_that_reads_the_port_of_another_tile(tmp_path, monkeypatch, module, name):
    source, seen = getattr(authored_application, name), []

    def exchanged(tiles, *parts):
        ports = [port for port, _ in tiles]
        seen.append(ports)
        return source([(port, tile) for port, (_, tile) in zip(ports[::-1], tiles, strict=True)], *parts)

    monkeypatch.setattr(authored_application, name, exchanged)
    with pytest.raises(Refusal, match="bound model execution refused"):
        _deploy_first(tmp_path, module=module, shapes=[(32, 32)])
    assert "positive execution differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    assert len(seen[0]) == 2 and any(seen[0])


def test_deployed_host_rounds_an_fp32_operand_that_bf16_cannot_hold(tmp_path):
    source = _source(tmp_path, module=_Fp32Head, shapes=[(1, 5, 40)], dtype=torch.float32)
    bias = torch.export.load(source.graph_path).state_dict["bias"]
    words = bias.contiguous().view(torch.int32)
    # Some words round up, so a host that truncates them fails the comparison below.
    assert (bias.bfloat16().view(torch.int16) != words >> 16).any() and (words & 0xffff).any()
    out = deploy(source.root, out=tmp_path / "deployment")
    for record in exact(out, out / "fixtures/1"):
        assert "add" in record["placed"]["sites_on_atlas"]


class _GatedSteps(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(80, 50)

    def forward(self, x, steps):
        angles = steps[:, None] * torch.exp(torch.arange(40) * -0.2)[None]
        return self.linear(torch.cat([angles.sin(), angles.cos()], -1).to(torch.bfloat16)) * x


def test_a_run_takes_step_99_and_refuses_step_100(tmp_path):
    source = _source(tmp_path, module=_GatedSteps, cases=[
        (torch.full((3, 50), 1.5, dtype=torch.bfloat16), torch.tensor([99, 1, last])) for last in (0, 100)])
    with pytest.raises(Refusal, match="bound model execution refused"):
        deploy(source.root, out=tmp_path / "deployment")
    assert "positive: generated application failed: bind=0, run=-4" in (
        tmp_path / "deployment/fixtures/1/exact.log").read_text()
    record = json.loads((tmp_path / "deployment/kit/qualification/check.json").read_text())
    assert record["positive"]["result"] == "EXACT" and record["negative"]["result"] == "MISMATCH"


class _GatedMLP(torch.nn.Module):
    """Neither the 40 rows, nor the 70 inputs, nor the 700 products of each row fill their last tile."""

    def __init__(self):
        super().__init__()
        self.linear, self.up = (torch.nn.Linear(70, 700, bias=False) for _ in range(2))
        self.down = torch.nn.Linear(700, 40, bias=False)

    def forward(self, x):
        return self.down(torch.nn.functional.silu(self.linear(x)) * self.up(x))


def test_a_loop_multiplies_the_factors_of_a_gated_layer_with_padding(tmp_path):
    source = _source(tmp_path, module=_GatedMLP, shapes=[(1, 40, 70)])
    out = deploy(source.root, out=tmp_path / "deployment")
    exact(out, out / "fixtures/1")
    # Two rows of tiles meet 22 columns of each factor, and only their products leave.
    reports = [json.loads(path.read_text()) for path in (out / "compiled").glob("atlas_image_*/compiled/abi.json")]
    assert [(abi["loop"]["held_lines"], abi["loop"]["rounds"], len(abi["outputs"]))
            for abi in reports if "loop" in abi] == [(2, 44, 44)]


class _LargeLimits(torch.nn.Module):
    """FP32 limits that xDSL prints as hex words."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32)

    def forward(self, x):
        limits = torch.arange(1234567., 1234599., dtype=torch.float32)
        return (torch.minimum(x.float() * 3, limits) * .5).to(x.dtype) + self.linear(x)


def test_large_fp32_constants_keep_their_words(tmp_path):
    # Only the second fixture reaches the limits, so only its saved outputs show a wrong one.
    cases = [(torch.randn(32, 32, generator=torch.Generator().manual_seed(41)).bfloat16(),),
             (torch.full((32, 32), 1e6, dtype=torch.bfloat16),)]
    source = _source(tmp_path, module=_LargeLimits, cases=cases)
    out = deploy(source.root, out=tmp_path / "deployment")
    exact(out, out / "fixtures/1")


class _TurnedConstants(torch.nn.Module):
    """Merlin turns the nonempty constants that the sums read. The empty view needs no stored data."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32, bias=False)
        self.whole = torch.nn.Parameter(torch.randn(32, 32))
        self.parts = torch.nn.Parameter(torch.randn(2, 16, 32))
        self.unseen = torch.nn.Parameter(torch.randn(32, 32))
        self.empty = torch.empty(2, 0, 32, dtype=torch.bfloat16)
        self.single = torch.randn(2, 16, 32, dtype=torch.bfloat16)[:1, :1, :1]

    def forward(self, x):
        parts, empty, single = (t.flatten(0, 1).transpose(0, 1) for t in (self.parts, self.empty, self.single))
        unseen = self.unseen.transpose(0, 1)
        return self.linear(x) + self.whole.transpose(0, 1) + parts + (unseen - unseen) + empty.sum(1) + single


@pytest.mark.parametrize("fault", (False, True))
def test_the_loader_writes_constants_in_the_order_that_merlin_records(tmp_path, monkeypatch, fault):
    write = export_capture.write_program

    def changed(path, *, arguments, **more):
        """Change one stored byte that only Atlas reads and that no output shows."""
        at, = (i for i, a in enumerate(arguments) if a.target == "unseen")
        value = arguments[at].value.contiguous().clone()
        value.view(torch.uint8).flatten()[4] ^= 1
        return write(path, arguments=[*arguments[:at], replace(arguments[at], value=value), *arguments[at + 1:]], **more)

    source = _source(tmp_path, module=_TurnedConstants, shapes=[(32, 32)])
    if fault:
        monkeypatch.setattr(export_capture, "write_program", changed)
        with pytest.raises(Refusal, match="the loader writes other bytes for unseen"):
            deploy(source.root, out=tmp_path / "deployment")
        return
    out = deploy(source.root, out=tmp_path / "deployment")
    exact(out, out / "fixtures/1")
    layouts = json.loads((out / "lowered/forward/lowering.json").read_text())["normalized"]["weight_layouts"]
    assert sorted((row["name"], row["permutation"]) for row in layouts) == [
        ("b_single", [1, 2, 0]), ("p_parts", [2, 0, 1]), ("p_unseen", [1, 0]), ("p_whole", [1, 0]),
    ]


class _Buffers(torch.nn.Module):
    """Two buffers of one shape, each filled slice by slice."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(40, 40, bias=False)

    def forward(self, x):
        x = self.linear(x)
        for _ in range(2):
            whole = torch.empty_like(x)
            whole[..., :8] = x[..., 32:]
            whole[..., 8:] = x[..., :32]
            x = x + whole
        return x


def test_buffers_of_one_shape_are_one_constant(tmp_path):
    source = _source(tmp_path, module=_Buffers, shapes=[(1, 5, 40)])
    out = deploy(source.root, out=tmp_path / "deployment")
    exact(out, out / "fixtures/1")


class _Turned(torch.nn.Module):
    """The host turns the columns of one product, and Atlas multiplies them again."""

    def __init__(self):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(40, 40, bias=False) for _ in range(2))

    def forward(self, x):
        x = self.linear(x)
        return self.second(torch.cat((x[..., 32:], x[..., :32]), -1))


@pytest.mark.parametrize("short", (0, 1))
def test_the_host_reads_the_rows_of_a_result_that_a_later_step_needs(tmp_path, monkeypatch, short):
    write, left = authored_application._placed_source, []

    def shorter(entry, launch, rows, cleared, unread, *sources, **more):
        left.append(unread)
        return write(entry, launch, rows, cleared, [n + 64 * short for n in unread], *sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", shorter)
    source = _source(tmp_path, module=_Turned, shapes=[(1, 5, 40)])
    if short:
        with pytest.raises(Refusal, match="bound model execution refused"):
            deploy(source.root, out=tmp_path / "deployment")
        assert "differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    else:
        out = deploy(source.root, out=tmp_path / "deployment")
        record = json.loads((out / "kit/qualification/check.json").read_text())
        assert "-DATLAS_FILL_UNREAD" in record["build"]["command"]
    # Each tile has 5 rows of the model and 27 rows of padding, and the host region and the output read only the first.
    assert left == [[27 * 64] * 2] * 2


class _TurnedAndRead(_Turned):
    """A later launch reads the product that the host turns."""

    def __init__(self):
        super().__init__()
        self.third = torch.nn.Linear(40, 40, bias=False)

    def forward(self, x):
        x = self.linear(x)
        return self.second(torch.cat((x[..., 32:], x[..., :32]), -1)) + self.third(x)


@pytest.mark.parametrize("hidden", (False, True))
def test_the_host_reads_its_rows_of_a_result_that_a_later_launch_reads_in_place(tmp_path, monkeypatch, apart, hidden):
    count, both = authored_application._result_rows, []

    def rows(value, group, last, joined, formals, seen, relayed=frozenset()):
        used = count(value, group, last, joined, formals, seen, relayed)
        if any((value, use.operation) in relayed for use in value.uses):
            both.append(used)
            return 0 if hidden else used
        return used

    monkeypatch.setattr(authored_application, "_result_rows", rows)
    source = _source(tmp_path, module=_TurnedAndRead, shapes=[(1, 5, 40)])
    if hidden:
        with pytest.raises(Refusal, match="bound model execution refused"):
            deploy(source.root, out=tmp_path / "deployment")
        assert "differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    else:
        out = deploy(source.root, out=tmp_path / "deployment")
        exact(out, out / "fixtures/1")
    assert both and set(both) == {5}


class _Products(torch.nn.Module):
    """A host region cuts the two inputs into the tiles of the products."""

    def __init__(self, width):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(width, 32, bias=False) for _ in range(2))

    def forward(self, x, y):
        return self.linear(x) + self.second(y)


@pytest.mark.parametrize("width, rows, places", [(64, 5, (0, 64)), (72, 37, (0, 64, 32 * 144, 32 * 144 + 64))])
def test_a_launch_reads_the_tiles_of_a_host_region_from_the_inputs(tmp_path, monkeypatch, width, rows, places):
    write, read = authored_application._placed_source, []

    def kept(entry, launch, rows, cleared, unread, sources, **more):
        read.extend((first, step) for pieces in sources for _, first, step, _ in pieces if step)
        return write(entry, launch, rows, cleared, unread, sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    source = _source(tmp_path, module=lambda: _Products(width), shapes=[(1, rows, width)] * 2)
    out = deploy(source.root, out=tmp_path / "deployment")
    # The last 8 columns of 72 are no whole rows of a tile, so the region still makes their tiles, and else it has no work.
    # The host copies a whole tile too if its rows are 144 bytes apart, since no DMA starts at 16 bytes.
    assert sorted(set(read)) == [(place, 2 * width) for place in places]
    driver = (out / "kit/application/handoff/capsule_combined.c").read_text()
    assert ("atlas_phase_0(" in driver) == (width == 72)


class _Repeated(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32, bias=False)

    def forward(self, x, y):
        tile = x[:, :32]
        return (self.linear(y) + tile).cumsum(-2) + tile


@pytest.mark.parametrize("early", (False, True))
def test_a_tile_rounded_by_the_host_is_packed_once(tmp_path, monkeypatch, early):
    class Rounded(_Repeated):
        def forward(self, x, y):
            tile = x[:, :32].to(torch.bfloat16)
            return (self.linear(y) + tile).cumsum(-2) + tile

    check, seen = PlacedStages._check_placed, []

    def checked(self, context, gate):
        first, last = self.launches
        (value, port), = [(v, p) for v, p in first.inputs if "source_rows" in p]
        (other, read), = last.relayed
        assert other is value and port["source_rows"] is value and read["address"] == port["address"]
        assert read["source_rows"] is value and not any(v is value for v, _ in last.inputs)
        seen.append(port["address"])
        if early:
            self.launches[0] = replace(first, inputs=(), relayed=(*first.relayed, *first.inputs))
        return check(self, context, gate)

    monkeypatch.setattr(PlacedStages, "_check_placed", checked)
    cases = [(torch.randn(32, 40, generator=torch.Generator().manual_seed(n)),
              torch.randn(32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(n + 1))) for n in (11, 12)]
    if early:
        with pytest.raises(Refusal, match="no earlier launch stored this tensor"):
            _deploy_first(tmp_path, module=Rounded, cases=cases)
    else:
        exact(_deploy_first(tmp_path, module=Rounded, cases=cases))
    assert seen


@pytest.mark.parametrize("fault", (None, "rows", "overwritten", "early", "stale", "digest"))
def test_the_host_packs_input_rows_once_per_run(tmp_path, monkeypatch, fault):
    write, check = authored_application._placed_source, PlacedStages._check_placed

    def source(entry, launch, rows, cleared, unread, pieces, **more):
        first = "source_rows" in launch.inputs[0][1]
        if first and fault == "rows":
            pieces[0][0] = (0, 2, 80, 32)
        text = write(entry, launch, rows, cleared, unread, pieces, **more)
        if first and fault == "stale":
            start = "  int status = atlas_host_ensure_loaded"
            assert start in text
            text = text.replace(start, """
  static int filled;
  static uint8_t previous[2048];
  void *slot = (void *)ports[0].address;
  if (filled) memcpy(slot, previous, sizeof(previous));
  else memcpy(previous, slot, sizeof(previous));
  filled = 1;
""" + start)
        return text

    def checked(self, context, gate):
        first, last = self.launches
        (value, port), = first.inputs
        assert port["source_rows"] == (("x", 0, 80, 32),)
        (other, read), = last.relayed
        assert other is value and read["address"] == port["address"]
        if fault == "early":
            self.launches[0] = replace(first, inputs=(), relayed=(*first.relayed, *first.inputs))
        if fault == "overwritten":
            overlap = dict(port, address=port["address"] + 32, bytes=32)
            self.launches[1] = replace(last, inputs=(*last.inputs, (value, overlap)))
        return check(self, context, gate)

    if fault == "digest":
        read = deploy_placed._read

        def corrupted(path):
            record = read(path)
            if path.name == "runtime.json" and "negative" in path.parts:
                packed = record["launches"][-1]["packed_sha256"]
                packed[next(iter(packed))] = "0" * 64
            return record

        monkeypatch.setattr(deploy_placed, "_read", corrupted)
    monkeypatch.setattr(authored_application, "_placed_source", source)
    monkeypatch.setattr(PlacedStages, "_check_placed", checked)
    case = dict(module=_Repeated, shapes=[(32, 40), (32, 32)])
    if not fault:
        exact(_deploy_first(tmp_path, **case))
        return
    if fault in ("rows", "stale"):
        with pytest.raises(Refusal, match="bound model execution refused"):
            _deploy_first(tmp_path, **case)
        reason = "positive execution differs" if fault == "rows" else "negative byte flip did not influence"
        assert reason in (tmp_path / "deployment/exact.log").read_text()
    else:
        reason = "host packed incorrectly" if fault == "digest" else "no earlier launch stored this tensor"
        with pytest.raises(Refusal, match=reason):
            _deploy_first(tmp_path, **case)


class _Joined(torch.nn.Module):
    """A product reads 20 rows of an input and after them 24 rows that a launch made."""

    def __init__(self):
        super().__init__()
        self.linear, self.second = (torch.nn.Linear(32, 32, bias=False) for _ in range(2))

    def forward(self, x, y):
        return self.second(torch.cat((x, self.linear(y)), -2))


@pytest.mark.parametrize("fault", (None, "offset", "tensor", "count"))
def test_a_launch_reads_the_rows_of_a_joined_tile_from_both_tensors(tmp_path, monkeypatch, fault):
    """The check of the kit runs the driver with its tables, so it sees each fault in a piece whose rows the output needs."""
    write, joined = authored_application._placed_source, []

    def kept(entry, launch, rows, cleared, unread, sources, **more):
        for pieces in sources:
            if len(pieces) > 1:
                joined.append([piece[1:] for piece in pieces])
                (own, *place, count), (other, first, step, rest) = pieces
                pieces[:] = dict(offset=[pieces[0], (other, first + step, step, rest)], tensor=[pieces[0], (own, first, step, rest)],
                                 count=[pieces[0], (other, first, step, rest - 1)]).get(fault, pieces)
        return write(entry, launch, rows, cleared, unread, sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    case = dict(module=_Joined, shapes=[(1, 20, 32), (1, 24, 32)])
    if fault:
        with pytest.raises(Refusal, match="bound model execution refused"):
            _deploy_first(tmp_path, **case)
        assert "differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    else:
        out = _deploy_first(tmp_path, **case)
        exact(out)
        assert not list((out / "kit/application/handoff").glob("*.rv64.o"))  # The host has no region left.
    assert joined == [[(0, 64, 20), (0, 64, 12)]]


class _Apart(torch.nn.Module):
    """The output reads one tile of the first launch, and the host needs the other one between the two launches."""

    def __init__(self, again):
        super().__init__()
        self.linear, self.second, self.third = (torch.nn.Linear(32, 32, bias=False) for _ in range(3))
        self.fourth = torch.nn.Linear(32, 32, bias=False) if again else None

    def forward(self, x):
        kept, last = self.third(x), self.second(torch.cumsum(self.linear(x), -2))
        return torch.cat((kept, last + self.fourth(kept) if self.fourth else last), -2)[None]


@pytest.mark.parametrize("again", (False, True))
def test_the_output_is_joined_only_if_a_tile_is_read_again(tmp_path, monkeypatch, again):
    """AGAIN lets the last launch also read the tile of the first one, where that launch stored it."""
    write, launches = authored_application._placed_source, []

    def kept(entry, launch, *args, left):
        launches.append((left, *([port["address"] for _, port in ports] for ports in (launch.relayed, launch.outputs))))
        return write(entry, launch, *args, left=left)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    source = _source(tmp_path, module=lambda: _Apart(again), shapes=[(32, 32)])
    out = deploy(source.root, out=tmp_path / "deployment", direct_output=True)
    driver = (out / "kit/application/handoff/capsule_combined.c").read_text()
    (first, _, made), (last, relayed, ports) = launches
    if not again:
        assert "join_outputs" not in driver
        assert (first, last, len(made), relayed, ports) == ([], [], 1, [], [])
        return
    # A later launch can write over the ports of the first one, so that one copies both of its tiles to memory.
    parts = driver.split("atlas_joined parts[] = {{")[1].split("}};")[0].split("}, {")
    assert (first, last, len(made), len(relayed)) == ([], [0], 2, again) and set(relayed) <= set(made)
    assert [int(part.split(", ")[0]) for part in parts] == [0, *ports]
    # The kit names every port of a launch, also one that the host does not write.
    named = json.loads((out / "kit/application/deployment.json").read_text())["provider"]["reservations"]
    assert set(relayed) <= {row["address"] for row in named if row["name"].startswith("tiles/1/")}


@pytest.mark.parametrize("direct", (False, True))
def test_a_failed_wait_leaves_the_callers_output_alone_by_default(tmp_path, direct):
    """Model a bad halt after the first DMA store to the launch's published destination."""
    import ctypes as ct
    from atlas_mlir.exactness.check_model import FixedWindow, build_library
    from atlas_mlir.exactness.model_runtime import MEMORY, READ, WRITE

    out = _deploy_first(tmp_path, direct_output=direct, shapes=[(32, 32)], module=lambda: torch.nn.Sequential(
        OrderedDict(linear=torch.nn.Linear(32, 64))))
    kit = out / "kit"
    layout = json.loads((kit / "application/deployment.json").read_text())
    output, = layout["outputs"]
    image, = layout["provider"]["images"]
    plan = json.loads((kit / "application" / image["path"]).with_name("execution_plan.json").read_text())
    address = plan["output_addresses"][0]
    csr = layout["host_map"]["csr_address"]
    started = []

    def write(_, at, value):
        if at == csr + 0x18 and value == 1:
            started.append(at)
            ct.memset(address, 0, 32)

    def read(_, at):
        if at == csr + 4:
            return len(started)
        return 3 if started else 5  # Bad halt after start, ECALL before it.

    library = ct.CDLL(str(build_library(kit, tmp_path)[0]))
    callbacks = READ(read), WRITE(write), MEMORY(), MEMORY()
    window = FixedWindow(layout["window"]["address"], layout["window"]["bytes"])
    try:
        assert library.model_bind(*callbacks) == 0
        marker = b"\xff" * output["bytes"]
        ct.memmove(output["address"], marker, len(marker))
        assert library.model_run() == 5  # ATLAS_HOST_BAD_HALT
        assert len(started) == 1 and ct.string_at(address, 32) == bytes(32)
        actual = ct.string_at(output["address"], len(marker))
        assert actual.count(b"\xff") == len(marker) - (32 if direct else 0)
    finally:
        window.close()


@pytest.mark.parametrize("tiles", (65, 66))
def test_a_loop_stores_its_tiles_in_the_public_output(tmp_path, tiles):
    width = tiles * 32
    out = _deploy_first(tmp_path, direct_output=True, shapes=[(32, width)], module=lambda: torch.nn.Sequential(
        OrderedDict(linear=torch.nn.Linear(width, 64))))
    record, = exact(out)
    launch, = record["placed"]["launches"]
    layout = json.loads((out / "kit/application/deployment.json").read_text())
    output, = layout["outputs"]
    assert output["address"] % launch_link.SLOT_BYTES == 0
    strides = []
    for i, steps in enumerate(launch["steps"]):
        abi = json.loads((out / f"kit/application/tiles/0/{i}/abi.json").read_text())
        if "loop" in abi:
            strides.extend(step for port, step in steps if port >= len(abi["inputs"]))
    assert strides == [128] * 2
    verify_placed_kit(out / "kit", json.loads((out / "deploy-status.json").read_text()))


class _Line(torch.nn.Module):
    """One row is added to all 40 rows of a product. It is an input, or the result of another launch beside a host made tile."""

    def __init__(self, made):
        super().__init__()
        self.linear, self.second, self.made = torch.nn.Linear(64, 32, bias=False), torch.nn.Linear(64, 32, bias=False), made

    def forward(self, x, y):
        return self.linear(x) + self.second(y)[:, 39:] + x[..., :1] if self.made else self.linear(x) + y[:, 39:, 32:]


@pytest.mark.parametrize("made", (False, True))
def test_a_launch_reads_a_row_that_a_host_region_repeats_where_it_stands(tmp_path, monkeypatch, made):
    write, read, repeated = authored_application._placed_source, [], []

    def kept(entry, launch, rows, cleared, unread, sources, **more):
        repeated.extend(port["bytes"] for _, port in launch.relayed if port.get("step") == 0)
        read.extend(piece for pieces in sources for piece in pieces)
        return write(entry, launch, rows, cleared, unread, sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    source = _source(tmp_path, module=lambda: _Line(made), shapes=[(1, 40, 64)] * 2)
    out = deploy(source.root, out=tmp_path / "deployment")
    # Atlas broadcasts the public row for the full tile. The host fills the tail and both tiles of a computed row.
    assert repeated == ([] if made else [64])
    first = 7 * 64 if made else 39 * 128 + 64
    assert [piece[1:] for piece in read if piece[2] == 0] == [(first, 0, n) for n in ((32, 8) if made else (8,))]
    assert sum(step is None for _, _, step, _ in read) >= 2 * made
    assert bool(list((out / "kit/application/handoff").glob("*.rv64.o"))) == made


class _Merged(torch.nn.Module):
    """Add one repeated row to a product in a launch, and sum it on the host, which flattens it for both."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 32, bias=False)
        self.second = torch.nn.Linear(32, 32, bias=False)

    def forward(self, x, y):
        row = y[..., 32:].expand(1, 40, 32)
        added = self.linear(x) + row
        return self.second(torch.cumsum(row, -2)) + added


def test_deploy_accepts_a_call_that_two_host_regions_share(tmp_path):
    source = _source(tmp_path, module=_Merged, shapes=[(1, 40, 32), (1, 1, 64)])
    out = deploy(source.root, out=tmp_path / "deployment")
    regions = json.loads((out / "kit/application/image-graph.json").read_text())["host_regions"].values()
    assert sum("cumsum" in region["sites"] for region in regions) == 2


class _Kept(torch.nn.Module):
    """A loop makes both columns of a product, and the lanes and the last sum read its tiles."""

    def __init__(self):
        super().__init__()
        self.linear, self.second = torch.nn.Linear(33 * 32, 64, bias=False), torch.nn.Linear(64, 32, bias=False)

    def forward(self, x):
        x = self.linear(x)
        return self.second(torch.nn.functional.silu(x) * x) + x[..., :32]


def _deploy_first(path, *, direct_output=False, **export):
    """Deploy the first fixture of an export alone."""
    source = load_export(_source(path, **export).root)
    return deploy(source.root, out=path / "deployment", direct_output=direct_output, stages=PlacedStages(
        design, replace(source, fixtures=source.fixtures[:1]), False))


@pytest.mark.parametrize("waits", ("in DDR", "in VMEM", "without a row", "where images work"))
def test_launches_read_what_a_loop_with_line_loads_stored_until_the_last_one_is_through(tmp_path, monkeypatch, waits):
    capacity, groups = image_graph.image_capacity, authored_application.launch_groups
    follow, run_at = launch_link._can_move, penguin_model.run_at
    write, launches = authored_application._placed_source, []

    def kept(entry, launch, *args, left):
        launches.append((launch, left))
        return write(entry, launch, *args, left=left)

    def follows(*args):  # It can force the tiles into the workspace of the loop, from place 528 on in bank 2.
        bare, used = follow(*args)
        return bare, {"in DDR": -1, "where images work": ~((1 << 32) - 1 << 528)}.get(waits, used)

    def loses_a_row(*args, vmem=(), dump_vmem=(), **kwargs):  # A launch writes over one row of a tile that waits meanwhile.
        run, memory = run_at(*args, vmem=vmem, dump_vmem=dump_vmem, **kwargs)
        moved = {row["addr"] - penguin_model.VMEM_BUS_BASE for row in run.dma if row["mem"] == "vmem"}
        waiting = [i for i, (at, size) in enumerate(dump_vmem) if not any(at <= place < at + size for place in moved)]
        return replace(run, vmem=[bytes(64) + tile[64:] if i in waiting[:1] else tile for i, tile in enumerate(run.vmem)]), memory

    monkeypatch.setattr(launch_link, "_can_move", follows)
    if waits == "without a row":
        monkeypatch.setattr(penguin_model, "run_at", loses_a_row)
    def split(calls, images, capacity, *rest):
        first, second, *others = groups(calls, images, 0, *rest)
        return [first + second, *others]

    # Straight code has ports for 5 tiles, and each image has a launch of its own but for the first two.
    monkeypatch.setattr(image_graph, "image_capacity", lambda *args: dict(
        capacity(*args), frame_bytes=_framed(capacity(*args), 5)["frame_bytes"]))
    monkeypatch.setattr(authored_application, "launch_groups", split)
    monkeypatch.setattr(authored_application, "_placed_source", kept)
    if waits in ("without a row", "where images work"):
        with pytest.raises(Refusal, match={
                "without a row": "reads a place where no earlier launch stored this tensor", "where images work": "bound model"}[waits]):
            _deploy_first(tmp_path, module=_Kept, shapes=[(33, 33 * 32)])
        return
    out = _deploy_first(tmp_path, module=_Kept, shapes=[(33, 33 * 32)])
    exact(out)
    loop = json.loads((out / "kit/application/tiles/0/0/abi.json").read_text())["loop"]
    assert loop["streamed_transfer_bytes"] == 32
    (first, _), *between, (last, left) = launches
    places = lambda ports: {port["address"] for port in ports}
    assert bool(first.kept) == (waits == "in VMEM")
    waiting = first.kept & last.kept or places(first.stored) & places(
        port for value, port in last.relayed if any(value in values for values in first.values))
    assert between and waiting and not any(
        waiting & places(port for abi in launch.ports for port in abi["outputs"]) for launch, _ in between)
    assert left == [0, 1]  # The output joins both tiles from the ports of the last launch.


def test_deploy_refuses_stale_padding_on_a_single_use_exponent(tmp_path, monkeypatch):
    # The device reads only the exponent, so a wrong tail leaves the output unchanged.
    transfer = authored_application._TRANSFER
    assert transfer.count("+ used, 0, bytes - used)") == 2
    monkeypatch.setattr(authored_application, "_TRANSFER", transfer.replace(
        "+ used, 0, bytes - used)", "+ used, used == 4 ? 0xa5 : 0, bytes - used)"))
    with pytest.raises(Refusal, match="host packed incorrectly"):
        _deploy_first(tmp_path, module=_Attends, shapes=[(1, 32, 32)] * 2)


class _Attends(_SharedAttention):
    """The last launch reads a tile that an earlier one stored, across two cumsums on the host and a launch between them."""

    def forward(self, x, y):
        q, k, v = (state.view(1, 32, 1, 32) for state in (self.linear(x), y, x))
        values = self.attn.eager_attention_forward(None, 1, 32, q, k, v)
        return torch.relu(self.second(values).cumsum(1)).cumsum(1) + values


@pytest.mark.parametrize("case", ("waits", "lost", "overlaps"))
def test_a_later_launch_reads_a_tile_that_waits_in_vmem(tmp_path, monkeypatch, case):
    place, run_at, sizes, last = authored_application.place_launches, penguin_model.run_at, {}, []
    keep = launch_link._keep

    def around(groups, *rest):  # A launch stores a tile around the place of one that it read before.
        kept = keep(groups, *rest)
        old, new = next((old, new) for group in groups for i, call in enumerate(group) for old in call.arguments
                        for later in group[i + 1:] for new in later.results
                        if old in kept and new in kept and old.owner not in group)
        free = max(kept.values()) // 4096 * 4096 + 8192
        return kept | {old: free, new: free - 1024}

    def placed(groups, images, *rest):
        sizes.clear(), last.clear()  # The last placement counts.
        places, reads = place(groups, images, *rest)
        for number, rows in places.items():
            for call, at in zip(groups[number], rows, strict=True):
                abi = images[launch_link.symbol(call)][0].abi
                for port, address in zip([*abi["inputs"], *abi["outputs"]], at, strict=True):
                    sizes.setdefault(address, []).append(port["bytes"])
        last.extend(address for address in places[max(places)][0] if address < penguin_model.DRAM_BASE)
        return places, reads

    def forgets(*args, **kwargs):  # The launch in between, which reads no tile in VMEM, writes over the one that waits.
        run, memory = run_at(*args, **kwargs)
        return replace(run, vmem=run.vmem if any(row["mem"] == "vmem" for row in run.dma) else
                       [bytes(len(tile)) for tile in run.vmem]), memory

    monkeypatch.setattr(authored_application, "place_launches", placed)
    if case == "lost":
        monkeypatch.setattr(penguin_model, "run_at", forgets)
        with pytest.raises(Refusal, match="reads a place where no earlier launch stored this tensor"):
            _deploy_first(tmp_path, module=_Attends, shapes=[(1, 32, 32)] * 2)
    else:
        if case == "overlaps":
            monkeypatch.setattr(launch_link, "_keep", around)
        exact(_deploy_first(tmp_path, module=_Attends, shapes=[(1, 32, 32)] * 2))
    if case != "overlaps":  # Another place has tiles of both sizes.
        (*_, stored, read), = (sizes[address] for address in last)
        assert stored == read == 2048 and any(
            {*found} == {1024, 2048} for address, found in sizes.items() if address < penguin_model.DRAM_BASE)


def test_a_launch_on_chip_keeps_nothing_in_vmem_beside_its_ports(tmp_path):
    source = load_export(_source(tmp_path).root)
    stages = PlacedStages(design, replace(source, fixtures=source.fixtures[:1]), True)
    # Deploy packages the kit after all checks, and this test has no tools for the board.
    with pytest.raises(Refusal, match="JTAG requires runner tools"):
        deploy(source.root, out=tmp_path / "deployment", jtag=True, stages=stages)


@pytest.mark.parametrize("fault, reason", [
    (None, None), ("row", "bound model execution refused"), ("address", "bound model execution refused"),
    ("replay", "launch differs from its images run alone")])
def test_a_launch_loads_tiles_from_the_rows_of_the_input(tmp_path, monkeypatch, fault, reason):
    find, place, run_at = authored_application._standing, authored_application.place_launches, penguin_model.run_at

    def lower(*args):
        found = find(*args)
        return {tile: (slot, first + 128, step) for tile, (slot, first, step) in found.items()} if fault == "row" else found

    def elsewhere(groups, images, moves, fixed):
        fixed.where = {tile: at + 64 * (fault == "address") for tile, at in fixed.where.items()}
        return place(groups, images, moves, fixed)

    def swapped(code, base, memory, **more):
        """Show the launch two rows of the input in the other order, and return them as they were."""
        application = json.loads((tmp_path / "deployment/compiled/application/deployment.json").read_text())
        at = application["inputs"][0]["address"] - base

        def swap(memory):
            return memory[:at] + memory[at + 128:at + 256] + memory[at:at + 128] + memory[at + 256:]

        run, after = run_at(code, base, swap(memory), **more)
        return run, swap(after)

    monkeypatch.setattr(authored_application, "_standing", lower)
    monkeypatch.setattr(authored_application, "place_launches", elsewhere)
    if fault == "replay":
        monkeypatch.setattr(penguin_model, "run_at", swapped)
    if fault:
        with pytest.raises(Refusal, match=reason):
            _deploy_first(tmp_path, width=64, shapes=[(64, 64)])
        return
    out = _deploy_first(tmp_path, width=64, shapes=[(64, 64)])
    exact(out)
    launch, = json.loads((out / "check.json").read_text())["placed"]["launches"]
    inputs = [len(json.loads((out / f"kit/application/tiles/0/{i}/abi.json").read_text())["inputs"])
              for i in range(len(launch["images"]))]
    assert [step for steps, count in zip(launch["steps"], inputs, strict=True) for i, step in steps if i < count] == [128] * 4
    verify_placed_kit(out / "kit", json.loads((out / "deploy-status.json").read_text()))


class _Twins(torch.nn.Module):
    """Two later launches read one product each, where an earlier launch stored it. All weights have the same bytes."""

    def __init__(self):
        super().__init__()
        self.linear, self.twin, self.second = (torch.nn.Linear(32, 32, bias=False) for _ in range(3))
        for twin in self.twin, self.second:
            twin.load_state_dict(self.linear.state_dict())

    def forward(self, z, x, y):
        x, y = self.linear(x), self.twin(y)
        z = (x * y).cumsum(0) + self.second(z)
        return x, y, (z.cumsum(0) + x).cumsum(0) * y


@pytest.mark.parametrize("kind", ("product", "weight"))
def test_a_launch_that_reads_another_tensor_with_the_same_bytes_is_refused(tmp_path, monkeypatch, kind):
    place = authored_application.place_launches

    def placed(groups, images, moves, slots):
        places, relayed = place(groups, images, moves, slots)
        reads = [(number, value, ports, i) for number, launch in places.items()
                 for call, ports in zip(groups[number], launch, strict=True) for i, value in enumerate(call.arguments)
                 if (value in slots.constants if kind == "weight" else (value, call) in relayed)]
        (one, first, ports, i), (two, second, others, k) = reads[-2:]
        assert one != two and first is not second and ports[i] != others[k]
        ports[i] = others[k]
        return places, relayed

    monkeypatch.setattr(authored_application, "place_launches", placed)
    # Equal calibration inputs keep the copied weights' GPTQ codes identical.
    inputs = [torch.randn(32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)) for seed in (0, 1)]
    with pytest.raises(Refusal, match="placed positive launch reads a tensor where another one lies"):
        _deploy_first(tmp_path, module=_Twins, cases=[(x, x.clone(), x.clone()) for x in inputs])


class _Modulate(torch.nn.Module):
    """The graph and the sizes of the modulate case of the roster."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(512, 512)

    def forward(self, x, shift, scale):
        return self.linear(x) * (scale + 1) + shift


def test_a_case_of_the_roster_loads_its_tiles_line_by_line(tmp_path):
    """A build that keeps the transfers of whole tiles or blocks is right but slower, so nothing else would show it."""
    image = _deploy_first(tmp_path, module=_Modulate, shapes=[(1, 24, 512), (1, 1, 512), (1, 1, 512)]) / "kit/application/tiles/0/0"
    record, abi = (json.loads((image / name).read_text()) for name in ("compile.json", "abi.json"))
    assert "loop_fallback" not in record and (abi["loop"]["steps"], abi["loop"]["streamed_transfer_bytes"]) == (16, 32)
    assert "transfer_calls_kept" not in record and record["transfer_calls"]["calls"]


class _Alike(torch.nn.Module):
    """The flipped byte of x reaches neither of the products of y and z, which have the same weights."""

    def __init__(self, combine):
        super().__init__()
        self.linear, self.second, self.third = (torch.nn.Linear(32, 32, bias=False) for _ in range(3))
        self.third.weight.data, self.combine = self.second.weight.data.clone(), combine

    def forward(self, x, y, z):
        return self.combine(self.linear(x), self.second(y), self.third(z))


@pytest.mark.parametrize("fault, module, inputs", [
    ("cut", partial(_Products, 64), lambda draw: [draw(1, 1, 64).expand(1, 40, 64) for _ in range(2)]),
    # Every number up to 2 is zero at the scale of these inputs.
    ("cut", partial(_Products, 64), lambda draw: [draw(1, 1, 64).expand(1, 40, 64) * 2 ** 20 for _ in range(2)]),
    ("direct", partial(_Alike, lambda *parts: torch.cat(parts)), lambda draw: [draw(32, 32), *[draw(32, 32)] * 2]),
    ("join", partial(_Alike, lambda x, y, z: torch.cat((x[:31], y, z))), lambda draw: [draw(32, 32), *[draw(32, 32)] * 2]),
    ("order", partial(_Alike, lambda x, y, z: x + (y - z)), lambda draw: [draw(32, 32), *[draw(32, 32)] * 2]),
    ("order", partial(_Alike, lambda x, y, z: x + (y - z)), lambda draw: [draw(1, 1).expand(32, 32)] * 3)],
    ids=["cut", "large scale", "direct", "join", "order", "one value"])
def test_a_fault_that_equal_numbers_hide_is_refused(tmp_path, monkeypatch, fault, module, inputs):
    """The outputs of the fixture and of its flipped byte are right, since rows, inputs, or all numbers are equal."""
    name = dict(cut="publish_placed", direct="_direct_launches", join="_join_source", order="launch_groups")[fault]
    right, planted = getattr(authored_application, name), []

    def cut(out, linked, images, regions, *args, **more):
        for region in regions.values():
            for pieces in filter(None, region["source_rows"]):
                planted.extend(at for _, at, size, _ in pieces if at >= size)
                pieces[:] = [(i, at - size if at >= size else at, size, count) for i, at, size, count in pieces]
        return right(out, linked, images, regions, *args, **more)

    def join(tiles, *parts):
        planted.append(ports := [port for port, _ in tiles])
        return right([(port, tile) for port, (_, tile) in zip((ports[0], ports[2], ports[1]), tiles, strict=True)], *parts)

    def direct(groups, images, placed, fixed, relayed, design, destinations, base, capacity):
        first, second, third = destinations
        wrong = {first: destinations[first], second: destinations[third], third: destinations[second]}
        launches = right(groups, images, placed, fixed, relayed, design, wrong, base, capacity)
        assert launches
        planted.append(wrong)
        return launches

    def order(program, *args):
        (call,) = program
        one, two = [i for i, value in enumerate(call.arguments) if value.type == call.results[0].type][1:]
        planted.append(values := list(call.arguments))
        values[one], values[two] = values[two], values[one]
        call.operands = values
        return right(program, *args)

    monkeypatch.setattr(authored_application, name, locals()[fault])
    draw = partial(torch.rand, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(41))
    cases = [tuple(value.clone() for value in inputs(draw)) for _ in range(2)]
    with pytest.raises(Refusal, match="placed random disagrees with the deployed application or independent replay"):
        _deploy_first(tmp_path, module=module, cases=cases, direct_output=fault == "direct")
    assert planted


class _CutAttention(torch.nn.Module):
    """The keys and values are 12 rows from the middle of a tile, and the rows after them hold larger numbers."""

    def __init__(self):
        super().__init__()

        self.config = LlamaConfig(hidden_size=32, num_attention_heads=1, num_key_value_heads=1, head_dim=32)
        self.config._attn_implementation, self.num_key_value_groups = "eager", 1
        self.q_proj, self.k_proj, self.v_proj = (torch.nn.Linear(32, 32, bias=False) for _ in range(3))

    def forward(self, x):
        attention = ALL_ATTENTION_FUNCTIONS.get(self.config._attn_implementation, eager_attention_forward)
        states = self.q_proj(x), self.k_proj(x)[:, 3:15], self.v_proj(x)[:, 3:15]
        return attention(self, *(state[:, None] for state in states), None, scaling=32 ** -0.5)[0]


class _Cut(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear, self.attn = torch.nn.Linear(32, 32, bias=False), _CutAttention()

    def forward(self, x):
        return self.attn(self.linear(x))


@pytest.mark.parametrize("stale", (False, True))
def test_a_called_load_clears_the_padding_of_a_partial_tile(tmp_path, monkeypatch, stale):
    from atlas_mlir_native import compact_transfers

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(128, 64, bias=False)

        def forward(self, x):
            return self.linear(x).cumsum(0)  # The host reads a full product tile before taking the sum.

    # Dirty VMEM is large enough to survive quantization at this scale.
    cases = [(torch.randn(5, 128, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(n)) * 1.e-10,)
             for n in (41, 42)]
    if stale:
        monkeypatch.setattr(compact_transfers, "_clear", lambda transfer, reg: [0x13] * 8 + [transfer.add(reg, reg, 32)])
        with pytest.raises(Refusal, match="placed positive launch differs from its images run alone"):
            _deploy_first(tmp_path, module=Block, cases=cases)
    else:
        record, = exact(_deploy_first(tmp_path, module=Block, cases=cases))
        assert any(not store for launch in record["placed"]["launches"] for store, *_ in launch["short"])


@pytest.mark.parametrize("clear", (True, False))
def test_a_launch_clears_the_rows_after_a_cut_tile_since_an_exponent_reads_them(tmp_path, monkeypatch, clear):
    write, cut = authored_application._placed_source, []

    def kept(entry, launch, rows, cleared, unread, sources, **more):
        cut.extend(piece for pieces in sources for _, *piece in pieces if piece[:2] == [3 * 64, 64])
        if not clear:  # The launch then takes 32 rows from where the tile starts, and no zeros.
            sources = [[(*place, step, step and rows) for *place, step, _ in pieces] for pieces in sources]
        return write(entry, launch, rows, cleared, unread, sources, **more)

    monkeypatch.setattr(authored_application, "_placed_source", kept)
    cases = [(torch.randn(1, 32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)
             for seed in (41, 42)]
    for x, in cases:
        x[:, 15:] *= 16
    if clear:
        out = _deploy_first(tmp_path, module=_Cut, cases=cases)
        exact(out)
    else:
        with pytest.raises(Refusal, match="bound model execution refused"):
            _deploy_first(tmp_path, module=_Cut, cases=cases)
        assert "differs from frozen expected output" in (tmp_path / "deployment/exact.log").read_text()
    # One launch takes the exponents of the keys and of the values and packs them, so it reads the 12 rows of each once,
    # where the first launch left them.
    assert cut == [[3 * 64, 64, 12]] * 2


@pytest.mark.parametrize("fault", (None, "swapped", "stale"))
def test_the_loader_puts_the_constants_of_the_images_in_place(tmp_path, monkeypatch, fault):
    publish, check = authored_application._publish, PlacedStages._check_placed

    def swapped(*args, arena, **kwargs):
        return publish(*args, arena=arena[4096:8192] + arena[:4096] + arena[8192:], **kwargs)

    def stale(self, context, gate):
        base, arena = self.constants
        arena = bytes([arena[0] ^ 1]) + arena[1:]
        self.constants, read = (base, arena), deploy_placed._read
        row = dict(address=base, bytes=len(arena), sha256=sha256(arena).hexdigest())
        monkeypatch.setattr(deploy_placed, "_read", lambda path: {**read(path), "resident": row})
        return check(self, context, gate)

    if fault == "swapped":
        monkeypatch.setattr(authored_application, "_publish", swapped)
    if fault == "stale":
        monkeypatch.setattr(PlacedStages, "_check_placed", stale)
    source = _source(tmp_path, module=_Turned, shapes=[(1, 5, 40)])
    if fault:
        with pytest.raises(Refusal, match="bound model execution refused" if fault == "swapped" else
                           "reads another constant than the loader writes"):
            deploy(source.root, out=tmp_path / "deployment")
        return
    out = deploy(source.root, out=tmp_path / "deployment")
    for root in (out, out / "fixtures/1"):
        kit = root / "kit"
        deployment = json.loads((kit / "application/deployment.json").read_text())
        arena, window = deployment["resident"], deployment["window"]
        assert arena["address"] == window["address"] + window["bytes"] and arena["bytes"] >= 8 * 4096
        # The host has no constant of its own here, so the parameters are one empty line.
        assert deployment["parameters"]["bytes"] == 64
        assert (kit / "application/handoff/resident.bin").stat().st_size == arena["bytes"]
        record, = exact(kit.parent)
        assert record["resident"] == {key: arena[key] for key in ("address", "bytes", "sha256")}
        assert record["positive"]["dma"]["window"]["store"] == window["bytes"]
        # Each launch ran with the memory up to its live ports, and with its constants apart from it.
        assert record["positive"]["dma"]["transfers_beyond_active_prefix"] > 0
        verify_placed_kit(kit, json.loads((root / "deploy-status.json").read_text()))


class _CutTable(torch.nn.Module):
    """Add a table that the host would cut and pad for each launch. Its two halves are equal, and so are their tiles."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 32, bias=False)
        self.register_buffer("table", torch.randn(1, 21, 32, generator=torch.Generator().manual_seed(5)).repeat(1, 1, 2))

    def forward(self, x):
        return self.linear(x + self.table[:, 1:])


@pytest.mark.parametrize("fault", (None, "seen", "unseen", "published"))
def test_the_loader_puts_a_tile_that_the_host_would_make_of_constants_in_place(tmp_path, monkeypatch, fault):
    values, tiles = authored_application.constant_values, []

    def seen(*args):
        tiles.append(values(*args))
        if fault in ("seen", "unseen"):
            tiles[-1].view(np.uint16)[0 if fault == "seen" else 20, 0] ^= 1 << 14
        return tiles[-1]

    monkeypatch.setattr(authored_application, "constant_values", seen)
    publish = authored_application._publish

    def published(*args, arena, **kwargs):  # The sign of a zero in row 20, which no output has.
        tile = tiles[0].view(np.uint8).reshape(32, 2, 32).transpose(1, 0, 2).tobytes()
        at = arena.index(tile) + 20 * 32 + 1
        return publish(*args, arena=arena[:at] + b"\x80" + arena[at + 1:], **kwargs)

    if fault == "published":
        monkeypatch.setattr(authored_application, "_publish", published)
    if fault == "unseen":  # No output has row 20, and the host copies the tile since no image moves.
        monkeypatch.setattr(launch_link.ConstantSlots, "pieces", lambda *_: [])
    source = _source(tmp_path, module=_CutTable, shapes=[(1, 20, 64)])
    if fault:
        message = {"seen": "bound model execution refused", "unseen": "host regions make other constants than the link",
                   "published": "did not load the placed constants"}[fault]
        with pytest.raises(Refusal, match=message):
            deploy(source.root, out=tmp_path / "deployment")
        return
    out = deploy(source.root, out=tmp_path / "deployment")
    first, second = tiles
    assert first.tobytes() == second.tobytes() and first[19].all() and not first[20:].any()
    for root in (out, out / "fixtures/1"):
        regions = json.loads((root / "compiled/image-graph.json").read_text())["host_regions"]
        assert [len(region["constant_results"]) for region in regions.values() if region["constant_results"]] == [2]
        kit = root / "kit"
        assert json.loads((kit / "application/deployment.json").read_text())["parameters"]["bytes"] == 64
        arena = (kit / "application/handoff/resident.bin").read_bytes()
        halves = first.view(np.uint8).reshape(32, 2, 32).transpose(1, 0, 2).tobytes()
        assert arena.count(first.tobytes()) + arena.count(halves) == 1
        exact(kit.parent)


def test_two_query_heads_share_one_key_and_value_head(tmp_path, monkeypatch):
    """Both heads pack the same key tile with the same exponent, so lowering keeps one call of each lane for them.

    The input is token ids, so only the other fixture moves an exponent.
    """
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            config = LlamaConfig(hidden_size=64, num_attention_heads=2, num_key_value_heads=1, head_dim=32)
            config._attn_implementation = "eager"
            self.table, self.attn = torch.nn.Embedding(256, 64), LlamaAttention(config, layer_idx=0)
            angle = torch.outer(torch.arange(32.), 10000. ** (-torch.arange(16.) / 16)).repeat(1, 2)[None]
            self.register_buffer("cos", angle.cos())
            self.register_buffer("sin", angle.sin())
            with torch.no_grad():
                self.table.weight[16:] *= 8  # the second fixture reads these rows, and so does a changed byte
                for linear in (self.attn.q_proj, self.attn.o_proj):
                    linear.weight[32:] *= 16  # a distinct exponent for the second panel

        def forward(self, tokens, mask):
            return self.attn(self.table(tokens), (self.cos, self.sin), mask)[0]

    tokens = torch.randperm(16, generator=torch.Generator().manual_seed(41)).repeat(2)[None]
    mask = torch.full((1, 1, 32, 32), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16).triu(1)
    samples = [(tokens, mask), (tokens + 16, mask.clone())]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        assert export_module(lambda: Attention().bfloat16(), samples, samples, algo="atlas_v1_awq_tile_static",
                             out_dir=tmp_path / "source")["ok"]
    make_bundle_manifest(tmp_path / "source")
    check = PlacedStages._check_placed

    def twice(self, context, gate):
        """First check wrong lane operands in a program that shows no host call, and then the program itself."""
        ports, folded, invoke = self.lane_ports, self.folded, self.invoke
        self.lane_ports = {i: [(operands[::-1], *rest) for operands, *rest in rows] for i, rows in ports.items()}
        self.folded, self.invoke = set(), lambda arguments, trace: invoke(arguments, (trace[0], []))
        with pytest.raises(Refusal, match="placed lane launches differ"):
            check(self, context, gate)
        shutil.rmtree(context["out"] / "placed")
        self.lane_ports, self.folded, self.invoke = ports, folded, invoke
        return check(self, context, gate)

    monkeypatch.setattr(PlacedStages, "_check_placed", twice)
    out = deploy(tmp_path / "source", out=tmp_path / "deployment")
    lowered = (out / "lowered/forward/interface.mlir").read_text()
    # Two of the six exponent calls repeat another, and so do the packs that read them.
    assert [lowered.count(f'mapping = "{name}"') for name in ("peak_exponent", "pack_scaled")] == [4, 4]
    for root in (out, out / "fixtures/1"):
        record, = exact(root)
        scaled = record["placed"]["scaled_input"]
        assert scaled["result"] == "EXACT" and scaled["moved"] > 0
        assert scaled["moved"] + len(scaled["unmoved"]) == scaled["lane_results"] == 4
        calls = json.loads((root / "capture/source.json").read_text())["occurrences"]
        assert all(calls[row["call"]]["site"] == row["site"] for row in scaled["unmoved"])
        names = [name for name, call in calls.items() if call["target"] == "atlas_contract.peak_exponent.default"]
        first = dict.fromkeys(names, b"7")
        with pytest.raises(Refusal, match=r"moved no exponent .* so quantize_act.* could hold a fixed one"):
            moved_exponents(first, first, calls)
        some = moved_exponents(first, {**first, names[0]: b"8"}, calls)
        assert some["moved"] == 1 and [row["call"] for row in some["unmoved"]] == names[1:]


def _fixtures(path, *cases):
    save_file({f"case_{i}.{kind}_{j}": value.clone() for i, inputs in enumerate(cases)
               for kind, values in (("input", inputs), ("output", inputs[:1])) for j, value in enumerate(values)}, path)
    return export_loader._fixtures(export_loader._tensors(path))


@pytest.mark.parametrize("source", ("tokens", "norm"))
def test_the_scaled_input_moves_exponents_that_a_scale_cannot(tmp_path, source):
    """Token ids have no scale, and a norm undoes one."""
    if source == "tokens":
        first = torch.nn.Embedding(32, 64, dtype=torch.bfloat16)
        with torch.no_grad():
            first.weight[16:] *= 8
        cases = [(torch.arange(16)[None],), (torch.arange(16, 32)[None],)]
    else:
        first, rows = torch.nn.RMSNorm(64, elementwise_affine=False), torch.ones((1, 16, 64), dtype=torch.bfloat16)
        cases = [(rows,), (torch.where(torch.arange(64) == 0, 64, rows),)]

    class Quantizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = first

        def forward(self, x):
            return torch.ops.atlas.quantize_act(self.first(x), "dynamic", "head", "ref", None, "uint8")[1]

    hw = goldens.hardware()
    engine = goldens.replay(hw, torch.export.export(Quantizer(), cases[0]).module())
    fixtures = _fixtures(tmp_path / "fixtures.safetensors", *cases)
    for i, case in enumerate(fixtures):
        exponent = engine.run(*load_inputs(case))
        assert not torch.equal(engine.run(*scaled_inputs(fixtures, i)), exponent)
        assert torch.equal(engine.run(*scaled_inputs(fixtures[i:i + 1], 0)), exponent)


def test_the_scaled_input_keeps_a_mask_finite(tmp_path):
    scores = torch.randn((32, 32), generator=torch.Generator().manual_seed(3)).bfloat16()
    mask = torch.full((32, 32), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16).triu()  # masks all of row 0
    scaled, kept = scaled_inputs(_fixtures(tmp_path / "fixtures.safetensors", (scores, mask)), 0)
    assert torch.equal(scaled, scores * 4) and torch.equal(kept, mask)
    assert (scaled + kept).softmax(-1).isfinite().all()


@contextmanager
def _limit(seconds):
    """Stop a deploy whose fixtures wait for each other for ever."""
    def stop(*_):
        for child in active_children():
            child.kill()
        raise TimeoutError(f"no end after {seconds} s")

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


@dataclass
class OneBrokenFixture(PlacedStages):
    broken: int = 0

    def build(self, out):
        if self.fixture == self.broken:
            raise ValueError(f"fixture {self.fixture} is broken")
        return super().build(out)


@pytest.mark.parametrize("broken", (0, 1))
def test_deploy_fails_with_either_fixture_and_keeps_both(cumsum, tmp_path, broken):
    out = tmp_path / "deployment"
    with _limit(300), pytest.raises(ValueError, match=f"fixture {broken} is broken"):
        deploy(cumsum.root, out=out, stages=OneBrokenFixture(design, cumsum, False, broken=broken))
    first, second = (json.loads((root / "deploy-status.json").read_text()) for root in (out, out / "fixtures/1"))
    assert first["status"] == "INCOMPLETE" and first["error"] == f"fixture {broken} is broken"
    assert ("package" in first["completed"]) == (broken == 1)
    assert second["status"] == ("PACKAGED" if broken == 0 else "INCOMPLETE")
    assert second.get("error") == (None if broken == 0 else "fixture 1 is broken")


def test_a_later_fixture_takes_the_build_of_the_first_only_if_it_is_the_same(cumsum, tmp_path, monkeypatch):
    first, admitted = tmp_path / "first", tmp_path / "admitted"
    stages = PlacedStages(design, cumsum, False)
    stages.build(stages.admit(cumsum.root, first))
    later = stages.for_fixture(1)
    later.admit(cumsum.root, admitted)
    (first / "deploy-status.json").write_text("{}")  # The first fixture has ended, so nothing is worth a wait.

    def sleep(_):
        raise AssertionError("waits for a fixture that has ended")

    monkeypatch.setattr(shared_build, "time", SimpleNamespace(sleep=sleep))

    def parts(root):
        graph = json.loads((root / "compiled/image-graph.json").read_text())
        return (graph["graph_sha256"], [(image["compile_sha256"], image["input_sha256"]) for image in graph["images"]],
                {name: region["rv64_sha256"] for name, region in graph["host_regions"].items()})

    alone = tmp_path / "alone"
    shutil.copytree(admitted, alone)
    with monkeypatch.context() as patch:
        patch.setattr(shared_build, "same_inputs", lambda *_: False)
        later.build(alone)
    # A second compile gives the same program, and a fixture that nobody takes from lists nothing.
    assert parts(alone) == parts(first) and not later.shared
    assert not [*alone.glob("*/build.json"), *alone.glob("build-inputs.json")]

    def lower(*args, **kwargs):
        raise RuntimeError("lowers again")

    monkeypatch.setattr(repository.hooks, "lower", lower)

    def build(name, change=None):
        out = tmp_path / name
        shutil.copytree(admitted, out)
        if change:
            path = out / "capture/bundle/forward" / change
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
        later.build(out)
        return out

    for name in ("weights.safetensors", "model.mlir"):
        with pytest.raises(RuntimeError, match="lowers again"):
            build(f"other {name}", name)
    with pytest.raises(Refusal, match="gives other values on this fixture"):
        build("other golden", "outputs.safetensors")
    for path in (first / "lowered/forward/interface.mlir", first / "compiled/atlas_image_0/compiled/program.bin"):
        saved = path.read_bytes()
        path.write_bytes(bytes([saved[0] ^ 1]) + saved[1:])
        with pytest.raises(Refusal, match=f"changed after it was published: .*{path.name}"):
            build(f"tampered {path.name}")
        path.write_bytes(saved)
    out = build("same")
    assert later.shared == {"fixture": 0, **{name: digest(first / name / "build.json")
                                             for name in ("lowered", "compiled")}}
    assert str(first) not in (out / "lowered/forward/context.json").read_text()


@pytest.mark.parametrize("fixtures, listed", [(1, []), (2, ["build_inputs", "announce", "publish", "publish"])])
def test_a_deploy_of_one_fixture_lists_no_build(tmp_path, monkeypatch, fixtures, listed):
    def lower(root, bundle, designs, out, **_):
        (out / "forward").mkdir(parents=True)
        (out / "forward/interface.mlir").touch()
        (out / "forward/context.json").write_text(json.dumps(dict(designs=dict(atlas=str(SPEC)), dispatches=[])))
        return dict(ok=True, quantization=dict(admitted=True), programs=dict(forward=dict(check=True)))

    def link(interface, out, **_):
        out.mkdir()
        (out / "image-graph.json").touch()
        (out / "linked.mlir").write_text("func.func @forward() { return }")
        return dict(groups=[], host_regions={})

    def bind(*_):
        raise Refusal("built")

    called = []
    for name in ("build_inputs", "announce", "publish"):
        monkeypatch.setattr(shared_build, name, lambda *_, name=name: called.append(name))
    monkeypatch.setattr(repository.hooks, "lower", lower)
    monkeypatch.setattr(image_graph, "link", link)
    monkeypatch.setattr(PlacedStages, "_bind", bind)
    (tmp_path / "capture").mkdir()
    (tmp_path / "capture/source.json").write_text(json.dumps(dict(gathers=0)))
    (tmp_path / "capture/bundle").mkdir()
    (tmp_path / "capture/bundle/bundle.json").write_text(json.dumps(dict(programs=[dict(arguments=[])])))
    stages = PlacedStages(None, SimpleNamespace(fixtures=[None] * fixtures), False)
    with pytest.raises(Refusal, match="built"):
        stages.build(tmp_path)
    assert called == listed


def test_the_key_of_a_build_holds_each_file_that_lowering_reads(cumsum, tmp_path, monkeypatch):
    root, bundle = tmp_path / "root", tmp_path / "bundle"
    for name in ("adapter", "tools", "runtime", "global-opt", "dialect"):
        shutil.copytree(ROOT / name, root / name)
    shutil.copy(ROOT / "merlin-oot.json", root)
    program = PlacedStages(design, cumsum, False).admit(cumsum.root, tmp_path / "out") / "capture/bundle"
    shutil.copytree(program, bundle)
    monkeypatch.setattr(toolchain, "data_root", lambda: root)
    # A checkout of Merlin has links to folders in its package.
    package, linked = tmp_path / "merlin", [tmp_path / "linked" / name / "policy.json" for name in ("global_opt", "target")]
    (package / "compiler").mkdir(parents=True)
    for path in linked:
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        (package / "compiler" / path.parent.name).symlink_to(path.parent)
    monkeypatch.setattr(merlin, "__file__", str(package / "__init__.py"))

    def key(jtag=False, design=design):
        return shared_build.build_inputs(bundle, design, jtag)

    same = key()
    assert key() == same and key(jtag=True) != same and key(design=SimpleNamespace(sha256="other")) != same
    policy = ("global-opt/pipeline.json", "global-opt/fusion/policy.json", "global-opt/quantization/schemes.json",
              "global-opt/heuristics/knobs.json", "dialect/transforms/pipeline.json", "merlin-oot.json")
    for path in (*linked, *(root / name for name in policy),
                 *(bundle / name for name in ("recipe.json", "forward/model.mlir"))):
        text = path.read_bytes()
        path.write_bytes(text + b" ")
        assert key() != same, path
        path.write_bytes(text)
    manifest = bundle / "bundle.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), other=1)))
    assert key() != same


def _rewrite(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1
    path.write_text(text.replace(old, new))


def _misordered(out, row, design):
    # Both images have the same type, so each binding alone is accepted.
    text = (out / "linked.mlir").read_text().replace("func.call @atlas_image_0(", "func.call @SWAP(")
    text = text.replace("func.call @atlas_image_1(", "func.call @atlas_image_0(").replace("@SWAP(", "@atlas_image_1(")
    ir.parse(text).verify()
    (out / "linked.mlir").write_text(text)


def _stale(out, row, design):
    # The image was rebuilt after the link recorded its receipt digest.
    receipt = out / "atlas_image_1/compiled/compile.json"
    receipt.write_text(receipt.read_text() + "\n")


def _edited(out, row, design):
    # A slice that returns the bias instead of the relu compiles and binds with the same type.

    sliced = out / "atlas_image_1/slice.mlir"
    _rewrite(sliced, '"func.return"(%7) : (tensor<32x32xbf16>) -> ()', '"func.return"(%6) : (tensor<32x32xbf16>) -> ()')
    shutil.rmtree(out / "atlas_image_1/compiled")
    compile_oot(DEPLOY, sliced, out / "atlas_image_1/compiled", context=row["source"].with_name("context.json"),
                design=SPEC)
    module = ir.parse((out / "linked.mlir").read_text())
    for op in module.ops:
        if isinstance(op, FuncOp) and not op.body.blocks:
            for key in ("merlin_runtime.device_image", "merlin_runtime.compile_receipt", "merlin_runtime.compile_sha256"):
                op.attributes.pop(key, None)
    link_runtime_calls(module, {s: (out / s / "slice.mlir", out / s / "compiled/compile.json")
                                for s in ("atlas_image_0", "atlas_image_1")}, out / "linked.mlir", design=design)


def _dropped(out, row, design):
    # The host cumsum reads the live input, so the first image's escaping result is dropped.
    _rewrite(out / "linked.mlir", "func.call @__merlin_host_0(%5)", "func.call @__merlin_host_0(%4)")


@pytest.mark.parametrize("fault, error", [
    (_misordered, "disagrees with the canonical"),
    (_stale, "compile receipt differs"),
    (_edited, "compiled from a different slice"),
    (_dropped, "disagrees with the canonical"),
], ids=["misordered", "stale", "edited", "dropped"])
def test_cumsum_link_refuses(cases, tmp_path, fault, error):
    row = cases[0]
    verify = lambda out: verify_image_graph((out / row["record"]["source"]).read_text(), row["selection"],
                                            out / "linked.mlir", design=design)
    assert verify(row["root"] / "linked")["graph_sha256"] == row["record"]["graph_sha256"]
    out = tmp_path / "linked"
    shutil.copytree(row["root"] / "linked", out)
    fault(out, row, design)
    with pytest.raises(ValueError, match=error):
        verify(out)


@pytest.mark.parametrize("fault, error", [("literal", "cumsum: changed host operation"),
                                          ("keyword", "cumsum: changed operand edge"),
                                          ("target", "cumsum: changed operand edge")])
def test_capture_refuses_changed_host_operation(cumsum, cases, fault, error):
    from atlas_mlir_native import export_capture as capture

    root = cases[0]["root"]
    original, _ = load_saved_program(cumsum)
    changed = torch.export.load(root / "deployed.pt2")
    receipt = json.loads((root / "source.json").read_text())
    capture.lineage(original, changed, receipt["reports"], receipt["bindings"], design)
    node, = (n for n in changed.graph.nodes if n.target is torch.ops.aten.cumsum.default)
    if fault == "literal":
        node.update_arg(1, 1)
    elif fault == "keyword":
        exported, = (n for n in original.graph.nodes if n.target is torch.ops.aten.cumsum.default)
        exported.kwargs = {"dtype": torch.bfloat16}
        with pytest.raises(ValueError, match=error):  # A dropped keyword literal.
            capture.lineage(original, changed, receipt["reports"], receipt["bindings"], design)
        node.kwargs = {"dtype": torch.bfloat16}
        capture.lineage(original, changed, receipt["reports"], receipt["bindings"], design)
        node.kwargs = {"dtype": torch.float32}
    else:
        node.target = torch.ops.aten.cumprod.default
    with pytest.raises(ValueError, match=error):
        capture.lineage(original, changed, receipt["reports"], receipt["bindings"], design)


def _host_only(row):
    """The cumsum host region alone, placed with the source program's unit table."""
    source = ir.parse(row["source"].read_text())
    module = ir.parse((row["root"] / "linked/__merlin_host_0/host.mlir").read_text())
    module.attributes.update(source.attributes)
    return ir.print_generic(module)


def _chain(row):
    """The two layers with the host cumsum removed, so ten dispatches form one connected run."""
    module = ir.parse(row["source"].read_text())
    block = ir.entry_function(module).body.block
    calls = [op for op in block.ops if isinstance(op, CallOp)]
    first, second = calls[4], calls[5]
    between, op = [], first.next_op
    while op is not second:
        between.append(op)
        op = op.next_op
    second.operands[0] = first.results[0]
    for op in reversed(between):
        block.erase_op(op)
    return ir.print_generic(module)


@pytest.fixture
def pack(cases):
    """The dispatch of a PACK."""
    return next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "pack_fp8")


@pytest.mark.parametrize("stop", (signal.SIGTERM, signal.SIGKILL))
def test_the_workers_of_a_killed_deploy_end(stop):
    deploy = """if __name__ == "__main__":
        import os, time
        from atlas_mlir.deployment_link import worker_pool
        pool = worker_pool(1)
        print(pool.submit(os.getpid).result(), flush=True)
        pool.submit(time.sleep, 600).result()"""
    with subprocess.Popen([sys.executable, "-c", deploy], stdout=subprocess.PIPE, text=True) as process:
        worker = int(process.stdout.readline())
        process.send_signal(stop)
    end = time.monotonic() + 30
    while Path(f"/proc/{worker}").exists():
        if time.monotonic() > end:
            os.kill(worker, signal.SIGKILL)
            pytest.fail("the worker outlives its deploy")
        time.sleep(0.05)


def test_link_requires_an_image_and_takes_a_checked_selection(cases, tmp_path, monkeypatch):
    capacity = image_capacity(design)
    row = cases[0]
    options = dict(context=row["source"].with_name("context.json"))
    host = tmp_path / "host.mlir"
    host.write_text(_host_only(row))
    assert plan_images(PlacedProgram(host.read_text(), design), capacity) == {}
    with pytest.raises(ValueError, match="at least one placed image"):
        link(host, tmp_path / "host", **options)
    assert not (tmp_path / "host").exists()

    chain = tmp_path / "chain.mlir"
    chain.write_text(_chain(row))
    program = PlacedProgram(chain.read_text(), design)
    assert list(plan_images(program, capacity)) == [tuple(range(10))]
    split = plan_images(program, _framed(capacity, 4))
    assert len(split) == 2 and [i for group in split for i in group] == list(range(10))
    program.image_graph(split)
    with pytest.raises(ValueError, match="placement must split"):
        plan_images(program, _framed(capacity, 1))
    # Only a BF16 row at or above the PACK scratch splits an image with a PACK. A tile above it loads through DMA.
    first, last = [i for i, v in enumerate(program.image_ports(program.dispatches)[0]) if len(v.type.get_shape()) == 1]
    assert len(plan_images(program, dict(capacity, pack_input_slots=last + 1))) == 1
    low = plan_images(program, dict(capacity, pack_input_slots=first + 1))
    assert len(low) == 2 and len(program.image_ports(program.dispatches[:len(next(iter(low)))])[0]) > first + 1
    # An image without a PACK keeps its rows in the whole input window. With a smaller window the second product is cut.
    assert [len(image) for image in split] == [6, 4]
    assert [len(image) for image in plan_images(program, dict(_framed(capacity, 4), row_input_slots=2))] == [6, 2, 2]
    with pytest.raises(ValueError, match="covering each dispatch once"):
        link(chain, tmp_path / "partial", selection={tuple(range(5)): "first"}, **options)
    assert list(split) == [tuple(range(6)), tuple(range(6, 10))]
    selection = {tuple(range(5)): "first", tuple(range(5, 10)): "second"}
    parsed, parse, bound, graph = [], ir.parse, image_graph.link_runtime_calls, program.image_graph(selection)[0]

    def bind(*args, **kwargs):
        assert parsed.count(graph) == 1  # The verifier after this step reads the graph for itself.
        return bound(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ir, "parse", lambda source, **options: parsed.append(source) or parse(source, **options))
        patch.setattr(image_graph, "link_runtime_calls", bind)
        record = link(chain, tmp_path / "chain", selection=selection, **options)
    assert [g["indices"] for g in record["groups"]] == [list(range(5)), list(range(5, 10))]
    assert [image["symbol"] for image in record["images"]] == ["first", "second"] and record["hosts"] == []


@pytest.mark.parametrize("compiler, error", (("exit 3", "clang exited with 3"), ("kill -9 $PPID", "terminated abruptly")))
def test_a_host_region_that_does_not_compile_stops_the_link(cases, tmp_path, monkeypatch, compiler, error):
    source = cases[0]["source"]
    selection = plan_images(PlacedProgram(source.read_text(), design), image_capacity(design))
    clang = tmp_path / "clang"
    clang.write_text(f"#!/bin/sh\n{compiler}\n")
    clang.chmod(0o755)
    monkeypatch.setenv("MERLIN_CLANG", str(clang))
    with pytest.raises(RuntimeError, match=error):
        link(source, tmp_path / "linked", selection=selection, context=source.with_name("context.json"))
    assert not (tmp_path / "linked/image-graph.json").exists()


def test_a_link_that_fails_starts_no_region_that_still_waits(cases, tmp_path, monkeypatch):
    # The host adds in front of each of eight scales, so the program has eight host regions.
    module = ir.parse(_with_lanes(design, _grid(design, 1, 1, 1), [("scale", place, "port") for place in range(8)]))
    block = ir.entry_function(module).body.block
    calls = [op for op in block.ops if isinstance(op, CallOp)]
    for call in calls[1:]:
        host = arith.AddfOp(call.operands[0], call.operands[0])
        block.insert_op_before(host, call)
        call.operands[0] = host.result
    source, clang = tmp_path / "interface.mlir", tmp_path / "clang"
    source.write_text(ir.print_generic(module))
    clang.write_text("#!/bin/sh\nexit 3\n")
    clang.chmod(0o755)

    def refuse(*args, **options):
        raise LookupError("the check of the link")

    monkeypatch.setenv("MERLIN_CLANG", str(clang))
    monkeypatch.setattr(image_graph, "step_workers", lambda: 1)
    monkeypatch.setattr(image_graph, "link_runtime_calls", refuse)
    with pytest.raises(LookupError, match="the check of the link"):
        link(source, tmp_path / "linked", context=cases[0]["source"].with_name("context.json"),
             selection={(i,): f"image_{i}" for i in range(len(calls))})
    # One region runs and the pool holds two more for its worker.
    assert len(calls) == 9 and len(list((tmp_path / "linked").glob("__merlin_host_*"))) <= 3


def test_the_program_in_the_kit_reads_back_as_the_one_that_was_compiled(cases, tmp_path, monkeypatch):
    source, verify = cases[0]["source"], image_graph.verify_image_graph
    selection = image_graph.plan_images(PlacedProgram(source.read_text(), design), image_graph.image_capacity(design))
    site = 'prov.original_sites = ["'
    monkeypatch.setattr(image_graph, "verify_image_graph", lambda text, *args, **options:
                        verify(text.replace(site, site + "another_", 1), *args, **options))
    with pytest.raises(ValueError, match="does not read back as the program that was compiled"):
        link(source, tmp_path / "linked", selection=selection, context=source.with_name("context.json"))
    assert not (tmp_path / "linked/image-graph.json").exists()


@pytest.mark.parametrize("planted", (False, True))
def test_equal_images_compile_once_and_keep_their_records(cases, tmp_path, monkeypatch, planted):
    row = cases[0]
    module = ir.parse(_chain(row))
    rows = outlined.dispatches(module)
    # The second layer computes the first one again under its own names and sites, with one constant planted.
    for first, second in zip(rows[:5], rows[5:], strict=True):
        body = first.function.body.clone()
        for op in body.walk():
            if sites := op.attributes.get("prov.original_sites"):
                op.attributes["prov.original_sites"] = ArrayAttr(StringAttr(f"{site.data}_again") for site in sites)
        if planted and first.mapping == "scale":
            factor = next(op for op in body.walk() if op.name == "arith.constant")
            factor.value = IntegerAttr(factor.value.value.data + 0x80, factor.value.type)  # twice the BF16 factor
        second.function.detach_region(second.function.body)
        second.function.add_region(body)
    source = tmp_path / "chain.mlir"
    source.write_text(ir.print_generic(module))

    # The host writes the tile of the first pack only, and with dense rows for it the two images would differ.
    monkeypatch.setattr(image_graph, "pack_dense_rows", lambda module: False)
    compiled, compile_oot = [], image_graph.compile_oot
    monkeypatch.setattr(image_graph, "compile_oot", lambda *a, **k: compiled.append(a[1]) or compile_oot(*a, **k))
    out = tmp_path / "linked"
    record = link(source, out, selection={tuple(range(5)): "first", tuple(range(5, 10)): "second"},
                  context=row["source"].with_name("context.json"))
    first, second = ((out / symbol / "compiled/program.bin").read_bytes() for symbol in ("first", "second"))
    assert len(compiled) == 1 + planted and (first != second) == planted
    assert [image["symbol"] for image in record["images"]] == ["first", "second"]
    assert [group["indices"] for group in record["groups"]] == [list(range(5)), list(range(5, 10))]


@pytest.mark.parametrize("slots, most, looped", (
    (None, None, True), (None, None, False), (130, None, False), (None, 130, False)))
def test_chains_over_one_image_run_as_one_loop_or_share_their_panels_across_cuts_in_k(tmp_path, monkeypatch, slots,
                                                                                    most, looped):
    capacity = image_capacity(design)
    if not looped:
        monkeypatch.setattr(image_graph, "HELD_LINES", 0)
    if slots:  # A frame that holds no whole chain with its operand tiles.
        capacity = _framed(capacity, slots)
        monkeypatch.setattr(image_graph, "image_capacity", lambda *_: capacity)
    if most:  # A compiler that refuses the whole program and takes its halves.
        compile_oot = image_graph.compile_oot

        def compiler(root, path, *args, **kwargs):
            if len(PlacedProgram(path.read_text(), design).dispatches) > most:
                raise RuntimeError("exit 1: Atlas capacity error: no room (budget=max-spills, limit=256, used=256)")
            return compile_oot(root, path, *args, **kwargs)

        monkeypatch.setattr(image_graph, "compile_oot", compiler)
    # Two columns read the same 65 activation tiles and 65 weight tiles each. Their bias rows come after those tiles, above
    # the PACK scratch, so no image holds the whole program.
    source = _export(tmp_path / "source", shapes=[(32, 2080)], module=lambda: torch.nn.Sequential(
        OrderedDict(linear=torch.nn.Linear(2080, 64))))
    bundle = capture(ROOT, design, source.root, tmp_path / "placed")
    report = hooks.lower(ROOT, bundle, [design], tmp_path / "lowered", check_level="final",
                         elements=frozenset({"bf16", "f8E4M3FN"}))
    assert report["ok"] and report["programs"]["forward"]["check"]
    interface = tmp_path / "lowered/forward/interface.mlir"
    options = dict(context=interface.with_name("context.json"))

    program = PlacedProgram(interface.read_text(), design)
    tiles = [row for row in program.dispatches if row.is_tile]
    assert (len(tiles), len({row.function for row in tiles})) == (130, 2)  # equal tiles share one body
    whole = tuple(range(len(program.dispatches)))
    entry = ir.entry_function(program.module).body.block.args
    assert len({v for row in program.dispatches for v in row.call.arguments} & set(entry)) > capacity["row_input_slots"]
    if not looped:  # A loop holds the whole program, since it puts its bias rows first.
        with pytest.raises(CapacityError, match="selected image whole exceeds image capacity"):
            link(interface, tmp_path / "whole", selection={whole: "whole"}, **options)

    out = tmp_path / "linked"
    record = link(interface, out, **options)
    # The calls move, so the record names the dispatches of the program saved beside the linked graph.
    assert [i for group in record["groups"] for i in group["indices"]] == list(whole) and not record["hosts"]
    planned = (out / record["source"]).read_text()
    assert sha256(planned.encode()).hexdigest() == record["source_sha256"]
    assert looped or planned != interface.read_text()
    program = PlacedProgram(planned, design)
    image, ports, loops = {}, [], []
    for n, group in enumerate(record["groups"]):
        rows = [program.dispatches[i] for i in group["indices"]]
        image.update((row.call, n) for row in rows)
        abi = load_image(out / group["symbol"] / "compiled/compile.json", design).abi
        ports.append(len(abi["inputs"]))
        loops.append(abi.get("loop"))
        if "loop" not in abi and any(row.mapping == "pack_fp8" for row in rows):
            assert all(port["index"] < capacity["pack_input_slots"]
                       for port in abi["inputs"] if port["layout"] == "bf16_row")
    # The tiles of one image go through DMA staging past the end of the native input window.
    assert (max(ports) > capacity["row_input_slots"]) == (slots is None)
    assert not most or max(len(group["indices"]) for group in record["groups"]) <= most
    if looped:
        # The two chains are one rectangle. Its 65 packed activations are held, and each round streams one column.
        loop = loops[0]
        assert (loop["held_lines"], loop["rounds"], loop["steps"]) == (1, 2, 65)
    calls = [op for op in ir.entry_function(ir.parse((out / "linked.mlir").read_text())).body.block.ops
             if isinstance(op, CallOp)]
    # Each matmul after the first is seeded by the partial of the one before it, and a cut hands it to a later image.
    tiles = [row.call for row in program.dispatches if row.is_tile]
    seeds = [(image[v.owner], image[call]) for call in tiles for v in call.arguments if v.owner in tiles]
    cuts = [(a, b) for a, b in seeds if a != b]
    assert len(seeds) == len(tiles) - 2 == 128 and all(a < b for a, b in cuts)
    assert all("bf16" in [v.type.element_type.name for v in calls[b].arguments if v.owner is calls[a]] for a, b in cuts)

    # Both chains cross each cut in K together, and each activation is packed and read by both in one image. A refused image
    # is cut between the chains, so the packed activations cross that cut.
    assert set(Counter(cuts).values()) == ({2} if slots else set())
    packs = [row.call for row in program.dispatches if row.mapping == "pack_fp8"]
    crossing = {call for call in packs for value in call.results for use in value.uses if image[use.operation] != image[call]}
    assert len(packs) == 65 and len(crossing) == (65 if most else 0)

    penguin = Path(os.environ["MERLIN_PENGUIN_PERFMODEL"])
    binder = image_binder(ROOT, design=design, penguin=penguin, max_cycles=2_000_000)
    invoke = link_image_calls(out / "linked.mlir", design=design, bind=binder)
    arguments = [a.tobytes() for a in load_program(bundle, "forward", io_only=True).arguments]
    manifest, = json.loads((bundle / "bundle.json").read_text())["programs"]
    live = [a["index"] for a in manifest["arguments"] if a["kind"] == "input"]
    replay = goldens.replay(goldens.hardware(), torch.export.load(source.graph_path).module())
    outputs = []
    for case in source.fixtures:
        for data in (case.inputs[0].read_bytes(), flipped(case.inputs[0].read_bytes())):
            x = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(32, 2080)
            for i, panel in zip(live, panels(x), strict=True):
                arguments[i] = _bytes(panel)
            timings = []
            actual = invoke(list(arguments), timings.append)
            assert list(actual) == [_bytes(panel) for panel in panels(replay.run(x))]
            assert len(timings) == len(record["groups"])
            assert all(t["halt"] == "ecall" and t["numerics"] == "rtl" for t in timings)
            outputs.append(tuple(actual))
    assert len(set(outputs)) == 4  # Each flipped sign changes its fixture's result.


def test_native_host_binder_checks_the_recorded_build(cases):
    row = cases[0]
    out = row["root"] / "linked"
    module = ir.parse((out / "linked.mlir").read_text())
    signature, = (op.function_type for op in module.ops if isinstance(op, FuncOp) and op.sym_name.data == "__merlin_host_0")
    record = json.loads(json.dumps(row["record"]))
    assert callable(native_host_binder(out, record)("__merlin_host_0", signature))
    record["host_regions"]["__merlin_host_0"]["native_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="native build of @__merlin_host_0 differs"):
        native_host_binder(out, record)("__merlin_host_0", signature)


def test_a_pack_reads_dense_rows_only_from_a_host_tile_that_no_other_dispatch_reads(cases):
    def marked(module):
        changed = pack_dense_rows(module)
        rows = ["atlas.dense_rows" in row.function.attributes for row in outlined.dispatches(module)
                if row.mapping == "pack_fp8"]
        assert changed == any(rows)
        return rows

    # The host writes the input of the two layers, and a lane makes the tile that the second pack reads.
    chain = ir.parse(_chain(cases[0]))
    rows = {row.mapping: row for row in outlined.dispatches(chain)}
    assert marked(chain) == [True, False]
    text = _grid(design, 1, 1, 2, pack=rows["pack_fp8"])
    assert marked(ir.parse(text)) == [True, True]
    # A second lane on the first tile keeps the column halves of that tile alone.
    module = ir.parse(text)
    block, lane = ir.entry_function(module).body.block, rows["relu"]
    tile = next(row for row in outlined.dispatches(module) if row.mapping == "pack_fp8").call.operands[0]
    function = lane.function.clone()
    function.sym_name = StringAttr("second_reader")
    module.body.block.add_op(function)
    call = CallOp("second_reader", [tile], [value.type for value in lane.call.results])
    block.insert_op_before(call, block.last_op)
    assert marked(module) == [False, True]


def test_an_input_has_dense_rows_exactly_where_only_marked_packs_read_it(cases, tmp_path):
    rows = {row.mapping: row for row in outlined.dispatches(ir.parse(_chain(cases[0])))}
    module = ir.parse(_grid(design, 1, 1, 1, pack=rows["pack_fp8"]))
    assert pack_dense_rows(module)
    # A ReLU on a tile of its own stands beside the pack.
    entry, lane = ir.entry_function(module), rows["relu"]
    block = entry.body.block
    tile = block.insert_arg(lane.call.operands[0].type, len(block.args))
    call = outlined.insert(module, [tile], lane.call.result_types, lane.function.body.clone(), lane.attributes)
    block.insert_op_before(call, block.last_op)
    block.last_op.operands = [*block.last_op.operands, *call.results]
    entry.update_function_type()
    (tmp_path / "slice.mlir").write_text(ir.print_generic(module))
    context = cases[0]["source"].with_name("context.json")
    image_compiler.compile_image(tmp_path / "slice.mlir", context, tmp_path / "image", bin_dir())
    image, signature = load_image(tmp_path / "image/compile.json", design), entry.function_type
    validate_image(image, signature, design)
    layouts = {port["index"]: port["layout"] for port in image.abi["inputs"] if port["dtype"] == "bf16"}
    dense, = image.record["dense_inputs"]
    assert layouts == {dense: "row_major", tile.index: "bf16_column_halves"}
    for index, other in ((dense, "bf16_column_halves"), (tile.index, "row_major")):
        image.abi["inputs"][index]["layout"] = other
        with pytest.raises(ValueError, match="Atlas inputs tensor and image layout disagree"):
            validate_image(image, signature, design)
        image.abi["inputs"][index]["layout"] = layouts[index]
    image.abi["inputs"][dense]["dtype"] = "i32"
    with pytest.raises(ValueError, match="unsupported Atlas buffer type"):
        validate_image(image, signature, design)


def test_products_that_share_a_launch_as_loops_are_looped(pack):
    """Each product alone needs one launch either way, and its loop holds more bytes. Two of them share a launch only as
    loops."""
    module = ir.parse(_grid(design, 2, 16, 8, pack=pack))
    block, rows = ir.entry_function(module).body.block, outlined.dispatches(module)
    ret = block.last_op
    # The run returns what the packs read, so no loop takes the packs into its image.
    ret.operands = [*ret.operands, *(row.call.operands[0] for row in rows if row.mapping == "pack_fp8")]
    values = {arg: block.insert_arg(arg.type, len(block.args)) for arg in list(block.args)}
    for n, row in enumerate(rows):
        function, call = row.function.clone(), row.call.clone(values)
        function.sym_name = StringAttr(f"again_{n}")
        call.callee = SymbolRefAttr(function.sym_name)
        module.body.block.add_op(function)
        block.insert_op_before(call, ret)
    ret.operands = [*ret.operands, *(values[value] for value in ret.operands)]
    ir.entry_function(module).update_function_type()
    program = PlacedProgram(ir.print_generic(module), design)
    # A straight-line image has room for one product, and a launch for the words of one such image.
    capacity = dict(image_capacity(design), frame_bytes=1 << 18, imem_bytes=4 * 6000)
    images = list(plan_images(program, capacity))
    assert images == [tuple(range(16)), tuple(range(16, 272)), tuple(range(272, 288)), tuple(range(288, 544))]
    assert _launches(program, images, capacity) == 1


def _two_products(design, pack, *shape, reader=None):
    """Two products of one shape, with the packs of both in front. A reader takes the first tile of the first one too."""
    module = ir.parse(_grid(design, *shape, pack=pack))
    block, rows = ir.entry_function(module).body.block, outlined.dispatches(module)
    packs, ret = shape[0] * shape[2], block.last_op
    first = rows[packs].call
    values = {arg: block.insert_arg(arg.type, len(block.args)) for arg in list(block.args)}
    if reader == "product":  # The second product reads that tile in place of its own.
        values[rows[0].call.results[0]] = rows[0].call.results[0]
    for n, row in enumerate(rows):
        if row.call.results[0] in values:
            continue
        function, call = row.function.clone(), row.call.clone(values)
        function.sym_name = StringAttr(f"again_{n}")
        call.callee = SymbolRefAttr(function.sym_name)
        module.body.block.add_op(function)
        block.insert_op_before(call, first if n < packs else ret)
    ret.operands = [*ret.operands, *(values[value] for value in ret.operands)]
    if reader == "program":
        ret.operands = [*ret.operands, rows[0].call.results[0]]
    ir.entry_function(module).update_function_type()
    return module


def _planned(module, design, **limits):
    program = PlacedProgram(ir.print_generic(module), design)
    return program, list(plan_images(program, dict(image_capacity(design), **limits)))


def _spans(images):
    """Each image as the (first, end) of each stretch of calls that stand side by side in it."""
    spans = []
    for image in images:
        ends = [n for n in range(1, len(image)) if image[n] != image[n - 1] + 1]
        spans.append([(image[a], image[b - 1] + 1) for a, b in zip([0, *ends], [*ends, len(image)])])
    return spans


@pytest.mark.parametrize("reader, images", [
    (None, [[(0, 16), (32, 288)], [(16, 32), (288, 544)]]),
    ("product", [[(0, 31)], [(31, 287)], [(287, 543)]]),
    ("program", [[(0, 16)], [(32, 288)], [(16, 32), (288, 544)]])])
def test_a_loop_makes_the_packs_that_it_alone_reads(pack, reader, images):
    """The packs of two products stand in front of both. A pack with a second reader stays there, and so do the others
    of its loop, which takes all tiles of a side from one place."""
    # A straight-line image has room for one product, and a launch for the words of one such image.
    _, planned = _planned(_two_products(design, pack, 2, 16, 8, reader=reader), design,
                          frame_bytes=1 << 18, imem_bytes=4 * 6000)
    assert _spans(planned) == images


def test_packs_stay_in_front_where_their_loops_would_need_another_launch(cases):
    """Forty lanes stand on each side of two products. The packs share a launch with the lanes before them, and with
    their loops they would not fit into the next one."""
    rows = {row.mapping: row for row in PlacedProgram(_chain(cases[0]), design).dispatches}
    module, lane = _two_products(design, rows["pack_fp8"], 3, 8, 4), rows["relu"]
    block = ir.entry_function(module).body.block
    ret, made = block.last_op, []
    for where in (outlined.dispatches(module)[0].call, ret):
        for _ in range(40):
            value = block.insert_arg(lane.call.operands[0].type, len(block.args))
            made.append(outlined.insert(module, [value], [value.type], lane.function.body.clone(), lane.attributes))
            block.insert_op_before(made[-1], where)
    ret.operands = [*ret.operands, *(call.results[0] for call in made)]
    ir.entry_function(module).update_function_type()
    limits = dict(frame_bytes=1 << 16, imem_bytes=4 * 2300)
    program, images = _planned(module, design, **limits)
    capacity = dict(image_capacity(design), **limits)
    assert _spans(images)[3:7] == [[(40, 52)], [(52, 64)], [(64, 160)], [(160, 256)]]
    assert [_launches(program, plan, capacity) for plan in (images, _with_packs(program, images, capacity))] == [3, 4]


@pytest.mark.parametrize("lanes, returned, taken, fewer", [
    (SILU, (), 6, True),
    ((*SILU, ("scale", 6, "port")), (), 7, True),  # a gate reads a tile of its own from a port
    ((*SILU, ("peak", 6)), (), 6, False),  # a loop runs no reduction, so as many bytes move, and only words are saved
    (SILU, (0,), 0, False),  # the product leaves too, and a loop stores one result for each chain
    ((*SILU, ("scale", 0, 6)), (6,), 0, False),  # so does every shorter tail
    ((*SILU, ("scale", 6, 0x3A80)), (6,), 6, True),  # the first value to leave ends the tail, the last lanes stay behind
])
def test_a_loop_runs_the_lanes_behind_its_chains(cases, tmp_path, small, lanes, returned, taken, fewer):
    from atlas_mlir.image_graph import _bytes

    source, products = tmp_path / "lanes.mlir", 2 * 9 * 13
    source.write_text(_with_lanes(design, _grid(design, 2, 9, 13), lanes, returned))
    program, capacity = PlacedProgram(source.read_text(), design), small
    plan = list(plan_images(program, capacity))
    rows = [program.dispatches[i] for i in plan[0]]
    chains = _looped(program, rows, capacity)
    assert len(rows) == products + 18 * taken and {len(chain["finish"]) for chain in chains} == {taken}
    today = [range(products), range(products, len(program.dispatches))]
    moved, before = (sum(_bytes(ports) for image in images
                         for ports in program.image_ports([program.dispatches[i] for i in image]))
                     for images in (plan, today))
    assert moved < before if fewer else moved == before
    record = link(source, tmp_path / "linked", context=cases[0]["source"].with_name("context.json"))
    # The image compiler has run the loop against a replay of its tiles.
    compiled = load_image(tmp_path / "linked" / record["groups"][0]["symbol"] / "compiled/compile.json", design)
    assert "loop" in compiled.abi and len(record["groups"]) == len(plan)


def _launched(source, design, cases):
    """The launches of a program, linked with room for all its images in one."""
    out = source.parent / "linked"
    record = link(source, out, context=cases[0]["source"].with_name("context.json"))
    images = {group["symbol"]: (load_image(out / group["symbol"] / "compiled/compile.json", design),)
              for group in record["groups"]}
    calls = list(ir.entry_function(ir.parse((out / "linked.mlir").read_text())).body.block.ops)[:-1]
    return len(launch_groups(calls, images, 4 * sum(len(image.code) for image, in images.values()), design))


@pytest.mark.parametrize("gate, taken", [("made", 17), ("read", 0)])
def test_a_gate_that_another_image_has_stays_out_of_a_loop(cases, tmp_path, small, gate, taken):
    """The gates of a loop stand in one range, where a tile that an image before it makes or reads cannot stand too."""
    products = 2 * 9 * 13
    module = ir.parse(_with_lanes(design, _grid(design, 2, 9, 13), (("scale", 0, "port"),)))
    block, lane = ir.entry_function(module).body.block, outlined.dispatches(module)[products]
    own, other = lane.call.operands[1], block.insert_arg(lane.call.operands[1].type, len(block.args))
    early = outlined.insert(module, [own, other], [own.type], lane.function.body.clone(), lane.attributes)
    block.insert_op_before(early, block.first_op)
    if gate == "made":
        lane.call.operands[1] = early.results[0]
    else:
        block.last_op.operands = [*block.last_op.operands, early.results[0]]
    ir.entry_function(module).update_function_type()
    source = tmp_path / "gate.mlir"
    source.write_text(ir.print_generic(module))
    loop = next(image for image in plan_images(PlacedProgram(source.read_text(), design), small) if 1 in image)
    assert len(loop) == products + taken and products + 1 not in loop
    assert _launched(source, design, cases) == 1


def _with_biases(design, text, own):
    """A grid whose chains add one shared tile each and then multiply by a gate of their own. An early lane that leaves the
    program makes the tile, or reads it where it is their `own` port."""
    module = ir.parse(_with_lanes(design, text, (("bias", 0, "port"), ("scale", 1, "port"))))
    block, rows = ir.entry_function(module).body.block, outlined.dispatches(module)
    chains = len(block.last_op.operands)
    first = len(rows) - 2 * chains
    lanes = [row.call for row in rows[first:first + chains]]
    port, other = lanes[0].operands[1], block.insert_arg(lanes[0].operands[1].type, len(block.args))
    early = outlined.insert(module, [port, other], [port.type], rows[first].function.body.clone(), rows[first].attributes)
    block.insert_op_before(early, block.first_op)
    for n, lane in enumerate(lanes):
        lane.operands[1] = port if own else early.results[0]
        lane.detach()
        block.insert_op_after(lane, rows[(n + 1) * first // chains - 1].call)
    block.last_op.operands = [*block.last_op.operands, early.results[0]]
    for arg in [arg for arg in block.args if not arg.uses]:
        block.erase_arg(arg)
    ir.entry_function(module).update_function_type()
    return ir.print_generic(module)


@pytest.mark.parametrize("own", [True, False])
def test_the_bias_that_another_image_has_keeps_gates_out_of_a_loop(cases, tmp_path, small, own):
    """With a gate for each chain the bias would stand in one range with them, away from its place in the launch."""
    source = tmp_path / "bias.mlir"
    source.write_text(_with_biases(design, _grid(design, 2, 9, 13), own))
    assert [*map(len, plan_images(PlacedProgram(source.read_text(), design), small))] == [1, 14 * 18, 18]
    assert _launched(source, design, cases) == 1


@pytest.mark.parametrize("shared, taken", [(1, 7), (5, 0)])
def test_the_tiles_that_every_round_loads_count_each_time(small, tmp_path, shared, taken):
    """Gates that all chains share are loaded at the end of each of nine rounds, since another gate changes there."""
    from atlas_mlir.image_graph import _bytes
    from test_loop_image import native

    first = 2 * 9 * 13
    lanes = SILU if shared == 1 else ()
    gates = tuple(("scale", len(lanes) + n, "port") for n in range(shared + (shared > 1)))
    module = ir.parse(_with_lanes(design, _grid(design, 2, 9, 13), (*lanes, *gates)))
    block = ir.entry_function(module).body.block
    calls = [op for op in block.ops if isinstance(op, CallOp)][first + 18 * len(lanes):]
    for n in range(shared):
        for call in calls[18 * n + 1:18 * (n + 1)]:
            call.operands[1] = calls[18 * n].operands[1]
    if shared == 1:  # The scale of the last chain differs, so no two rounds end alike.
        calls[-1].operands[1] = block.insert_arg(calls[0].operands[1].type, len(block.args))
    for arg in [arg for arg in block.args if not arg.uses]:
        block.erase_arg(arg)
    ir.entry_function(module).update_function_type()
    program = PlacedProgram(ir.print_generic(module), design)
    rows, everything = program.dispatches, tuple(range(len(program.dispatches)))
    assert len(next(iter(plan_images(program, small)))) == first + 18 * taken
    again = _reloads(_looped(program, rows, small), small)
    _, slices, _ = program.image_graph({everything: "atlas_image_0"})
    tiles = native.lower_placed_tiles(slices["atlas_image_0"], [])[0]
    virtual, abi = lower(tmp_path, tiles)
    timing = native.check_loop(tiles, image(tmp_path, virtual), abi)
    assert "loop" in abi and again
    assert sum(event["bytes"] for event in timing["dma"]) == again + sum(map(_bytes, program.image_ports(rows)))
    # The deploy takes these loads and no others, and each result once.
    dma, gate, result = timing["dma"], abi["inputs"][-1], abi["outputs"][-1]
    load, store = (next(event for event in dma if (event["op"], event["addr"]) == (op, port["address"]))
                   for op, port in (("load", gate), ("store", result)))
    assert moves_its_ports(abi, dma)
    for wrong in ([event for event in dma if (event["op"], event["addr"]) != ("load", gate["address"])],
                  [*dma, load | {"addr": gate["address"] + (1 << 24)}], [*dma, *[load] * 9], [*dma, store]):
        assert not moves_its_ports(abi, wrong)
    assert not moves_its_ports({key: abi[key] for key in ("inputs", "outputs")}, dma)


def test_a_refused_tail_goes_back_to_images_of_its_own(cases, tmp_path, small, monkeypatch, capsys):
    """Where the compiler refuses a loop with its tails, the products stay a loop and the lanes run behind it."""
    source, products = tmp_path / "lanes.mlir", 2 * 9 * 13
    source.write_text(_with_lanes(design, _grid(design, 2, 9, 13), SILU))
    program, compile_oot = PlacedProgram(source.read_text(), design), image_graph.compile_oot
    calls = len(program.dispatches)
    assert [*map(len, image_graph.plan_images(program, small))] == [calls]

    def compiler(root, path, *args, **kwargs):
        if len(PlacedProgram(path.read_text(), design).dispatches) == calls:
            raise RuntimeError("exit 1: Atlas capacity error: no room (budget=max-spills, limit=256, used=256)")
        return compile_oot(root, path, *args, **kwargs)

    monkeypatch.setattr(image_graph, "compile_oot", compiler)
    record = link(source, tmp_path / "linked", context=cases[0]["source"].with_name("context.json"))
    assert "atlas_image_0 is cut again, the compiler refused it" in capsys.readouterr().err
    assert [len(group["indices"]) for group in record["groups"]] == [products, calls - products]


@pytest.mark.parametrize("limits, cuts", [
    ({}, [[(0, 16)]]), ({"frame_bytes": 1 << 16}, [[(0, 8)], [(8, 16)]])])  # One image has no room for all packs.
def test_a_refused_loop_loses_its_packs_and_then_its_tails(pack, limits, cuts):
    text = _with_lanes(design, _grid(design, 2, 16, 8, pack=pack), SILU)
    program, planned = _planned(ir.parse(text), design)
    capacity, end = dict(image_capacity(design), **limits), 272 + 6 * 32
    assert _spans(planned) == [[(0, end)]]
    plan = _recut(program, dict.fromkeys(planned, "loop"), {"loop"}, capacity)
    assert _spans(plan) == [*cuts, [(16, end)]]
    *packs, loop = plan
    plan = _recut(program, {**dict.fromkeys(packs, "packs"), loop: "loop"}, {"loop"}, capacity)
    assert _spans(plan)[:len(cuts) + 1] == [*cuts, [(16, 272)]] and sorted(i for image in plan for i in image) == [*range(end)]


def _packed_between(design, pack, rows, columns, depth, lanes=()):
    """A grid in which a PACK reads each result right behind its chain, the calls of the grid, and what is packed."""
    module = ir.parse(_with_lanes(design, _grid(design, rows, columns, depth), lanes))
    block, placed, made = ir.entry_function(module).body.block, outlined.dispatches(module), []
    for value in list(block.last_op.operands):
        call = outlined.insert(module, [value], [placed[0].call.operands[0].type], pack.function.body.clone(), pack.attributes)
        block.insert_op_after(call, value.owner)
        made.append(call.results[0])
    block.last_op.operands = [*block.last_op.operands, *made]
    ir.entry_function(module).update_function_type()
    return module, [row.call for row in placed], made


@pytest.mark.parametrize("rows, columns", [(2, 16), (16, 2)])
def test_a_loop_packs_its_results_where_only_their_codes_leave(pack, tmp_path, rows, columns):
    from test_loop_image import native

    capacity, products = image_capacity(design), rows * columns * 8

    def program_of(module):
        program = PlacedProgram(ir.print_generic(module), design)
        program, _ = _ordered(program, {tuple(order_by_product(program.dispatches, capacity)): "program"}, design)
        return program, _looped(program, program.dispatches, capacity)

    module, _, made = _packed_between(design, pack, rows, columns, 8)
    assert program_of(module)[1] is None  # a loop stores one result for each chain, and here the products leave too
    ir.entry_function(module).body.block.last_op.operands = made
    ir.entry_function(module).update_function_type()
    program, chains = program_of(module)
    loop, = plan_images(program, capacity)
    _, slices, _ = program.image_graph({loop: "atlas_image_0"})
    virtual, abi = lower(tmp_path, native.lower_placed_tiles(slices["atlas_image_0"], [])[0])
    words = len(image(tmp_path, virtual)) // 4
    assert "loop" in abi and words < _loop_words(program.dispatches, chains, capacity) < words * 1.4
    # If the compiler refuses this loop, the packs get images of their own.
    assert _spans(_recut(program, {loop: "loop"}, {"loop"}, capacity))[0] == [(0, products)]


def test_a_pack_far_from_the_scale_of_its_chain_stays_outside_the_loop(pack):
    capacity = image_capacity(design)
    module, _, made = _packed_between(design, pack, 2, 16, 8, (("scale", 0, 0x3A80),))  # 2^-10, exponent code 117
    ir.entry_function(module).body.block.last_op.operands = made
    ir.entry_function(module).update_function_type()
    for code, joins in ((100, False), (101, True), (139, True), (140, False)):
        text, count = re.subn(r"dense<-?\d+> : tensor<1x1xi8>", f"dense<{(code + 128) % 256 - 128}> : tensor<1x1xi8>",
                              ir.print_generic(module))
        program = PlacedProgram(text, design)
        program, _ = _ordered(program, {tuple(order_by_product(program.dispatches, capacity)): "program"}, design)
        assert count and (_looped(program, program.dispatches, capacity) is not None) == joins, code


@pytest.mark.parametrize("lanes", [SILU, ()])
@pytest.mark.parametrize("leaves, more", [(None, 2), ("product", 1), ("gate", 0)])
def test_a_loop_multiplies_two_of_its_chains(pack, lanes, leaves, more):
    """The loop ends where one more of its values would leave, behind the packs, the products, or the lanes of each chain."""
    module, _, made = _packed_between(design, pack, 2, 16, 30, (*lanes, ("scale", 0, "gate")))
    entry = ir.entry_function(module)
    product, = made[0].owner.operands
    entry.body.block.last_op.operands = made + {None: [], "product": [product], "gate": [product.owner.operands[1]]}[leaves]
    entry.update_function_type()
    program, capacity = PlacedProgram(ir.print_generic(module), design), image_capacity(design)
    loop, *others = plan_images(program, capacity)
    chains = _looped(program, [program.dispatches[i] for i in loop], capacity)
    assert sum(chain["hands"] for chain in chains) == (16 if more else 0)
    assert sum(len(chain["tail"]) for chain in chains) == 16 * (len(lanes) + more) and bool(others) == (more < 2)


@pytest.mark.parametrize("lanes, code, groups", [
    ((("scale", 0, 0x3F80), ("scale", 1, 0x8000)), 127, [256, 96]),  # a lane that makes every code zero
    ((("scale", 0, "gate"),), 250 - 256, [256, 32]),  # a pack far above every product of two chains
])
def test_a_loop_whose_packs_no_run_can_check_gives_them_back(cases, pack, tmp_path, capsys, lanes, code, groups):
    """No operands show what such a loop packs. Its packs then get images of their own, and a selection of a caller is refused."""
    module, _, made = _packed_between(design, pack, 2, 16, 8, lanes)
    ir.entry_function(module).body.block.last_op.operands = made
    ir.entry_function(module).update_function_type()
    source, options = tmp_path / "packed.mlir", dict(context=cases[0]["source"].with_name("context.json"))
    source.write_text(re.sub(r"dense<-?\d+> : tensor<1x1xi8>", f"dense<{code}> : tensor<1x1xi8>", ir.print_generic(module)))
    record = link(source, tmp_path / "linked", **options)
    assert "is cut again, the compiler refused it: " in (err := capsys.readouterr().err) and "no operands show" in err
    assert [len(group["indices"]) for group in record["groups"]] == groups
    # The launches are filled by the cycles that this check of the loop took.
    assert json.loads((tmp_path / "linked/atlas_image_0/compiled/abi.json").read_text())["loop"]["cycles"] > 0
    with pytest.raises(RuntimeError, match=r"no operands show .*\(budget=loop-check-operand-sets, "):
        link(tmp_path / "linked/placed.mlir", tmp_path / "selected", selection={tuple(range(sum(groups))): "whole"}, **options)


def test_factors_that_wait_for_each_other_in_straight_code_are_cut_apart(cases, tmp_path, capsys):
    """The ports of this layer fit the indexed windows, so the compiler writes straight code, where 120 factors wait."""
    source = tmp_path / "gated.mlir"
    source.write_text(_with_lanes(design, _grid(design, 4, 60, 2), (("scale", 0, "gate"),)))
    record = link(source, tmp_path / "linked", context=cases[0]["source"].with_name("context.json"))
    assert "the compiler refused it: " in (err := capsys.readouterr().err) and "budget=spill-frame-words" in err
    assert [len(group["indices"]) for group in record["groups"]] == [480, 120]


def test_a_call_behind_a_chain_waits_until_a_chain_needs_it(cases, pack, tmp_path, monkeypatch):
    # A straight-line image has room for a part of the program, and a launch for the words of the loop and the packs.
    capacity = dict(image_capacity(design), frame_bytes=1 << 18, imem_bytes=4 * 8000)

    def loops(program):
        return [image for image in plan_images(program, capacity)
                if _looped(program, [program.dispatches[i] for i in image], capacity)]

    text = ir.print_generic(_packed_between(design, pack, 2, 30, 8)[0])
    program = PlacedProgram(text, design)
    order = order_by_product(program.dispatches, capacity)
    assert order == [i for i in range(540) if i % 9 != 8] + list(range(8, 540, 9))
    assert not loops(program)
    plan, parsed, parse = {tuple(order): "program"}, [], ir.parse
    expected = rewrite(text, lambda module: order_by_plan(module, plan))
    with monkeypatch.context() as patch:
        patch.setattr(ir, "parse", lambda source, **options: parsed.append(source) or parse(source, **options))
        program, _ = _ordered(program, plan, design)
    assert not parsed and ir.print_generic(program.module) == expected != text  # The calls move without a new parse.
    assert loops(program) == [tuple(range(480))]
    assert order_by_product(program.dispatches, capacity) == list(range(540))

    def stop(_, slices):
        raise LookupError(max(sliced.count('"func.call"') for sliced in slices))

    source, context = tmp_path / "interface.mlir", tmp_path / "context.json"
    source.write_text(text)
    context.write_text("{}")
    with monkeypatch.context() as patch, pytest.raises(LookupError, match="^480$"):
        patch.setattr(image_graph, "_parallel", stop)
        patch.setattr(image_graph, "image_capacity", lambda *_: capacity)
        link(source, tmp_path / "out", context=context)

    def gathered(module):
        ir.entry_function(module).update_function_type()
        return order_by_product(PlacedProgram(ir.print_generic(module), design).dispatches, capacity)

    # The fourth chain reads the first PACK, so the calls that wait run before it.
    module, calls, made = _packed_between(design, pack, 1, 4, 2)
    calls[-2].operands[1] = made[0]
    assert gathered(module) == [0, 1, 3, 4, 6, 7, 2, 5, 8, 9, 10, 11]
    # The last two chains are a product of their own, so no call of the first product waits for them.
    module, calls, _ = _packed_between(design, pack, 1, 4, 2)
    block = ir.entry_function(module).body.block
    row = [block.insert_arg(block.args[0].type, len(block.args)) for _ in range(2)]
    for k, call in enumerate(calls[4:]):
        call.operands[0] = row[k % 2]
    assert gathered(module) == [0, 1, 3, 4, 2, 5, 6, 7, 9, 10, 8, 11]
    # One chain with other calls around it keeps its order.
    alone = PlacedProgram(_chain(cases[0]), design)
    assert order_by_product(alone.dispatches, capacity) == list(range(len(alone.dispatches)))


def test_a_pack_stays_with_what_makes_its_input(cases):
    """Four packs lead a product of two rows and two columns. The input of the first two is made by a scale in front."""
    rows = {row.mapping: row for row in PlacedProgram(_chain(cases[0]), design).dispatches}
    pack, scale = rows["pack_fp8"], rows["scale"]
    module = ir.parse(_grid(design, 2, 2, 2, pack=pack))

    def cuts():
        return [(first, end) for first, end, _ in _products(PlacedProgram(ir.print_generic(module), design).dispatches)]

    assert cuts() == [(0, 12)]
    first, second, *_ = [row.call for row in outlined.dispatches(module)]
    block = first.parent
    for call in (first, second):
        made = outlined.insert(module, [call.operands[0]], [call.operands[0].type], scale.function.body.clone(),
                               scale.attributes)
        block.insert_op_before(made, first)
        call.operands[0] = made.results[0]
    # The scales and their packs are one image, and the product takes the other two packs.
    assert cuts() == [(0, 4), (4, 14)]


def test_an_image_holds_only_what_the_compiler_can_spill(cases, tmp_path, monkeypatch, straight):
    # Four chains read 100 activation tiles in each of two rows and 100 weight tiles in each of two columns. The ports fit
    # one frame, but 300 tiles wait for a later chain, more than the registers and the spill window hold. The second column
    # walks K backwards here, so the chains are no rectangle that the compiler lowers as a loop.
    source = tmp_path / "turned.mlir"
    source.write_text(_grid(design, 2, 2, 100, turned=True))
    options = dict(context=cases[0]["source"].with_name("context.json"))
    whole = {tuple(range(400)): "whole"}
    # The rule only estimates, so the compiler itself refuses the selection of a caller.
    with pytest.raises(RuntimeError, match=image_graph.TOO_LARGE):
        link(source, tmp_path / "selected", selection=whole, **options)

    # The compiler takes each planned image at once. The split in K loads each of the 400 tiles once.
    source = tmp_path / "grid.mlir"
    source.write_text(_grid(design, 2, 2, 100))
    compiled, compile_oot = [], image_graph.compile_oot
    monkeypatch.setattr(image_graph, "compile_oot", lambda *a, **k: compiled.append(a[1]) or compile_oot(*a, **k))
    record = link(source, tmp_path / "linked", **options)
    program = PlacedProgram((tmp_path / "linked/placed.mlir").read_text(), design)
    ports = [program.image_ports([program.dispatches[i] for i in group["indices"]])[0] for group in record["groups"]]
    assert len(compiled) == len(ports) == 2 and max(map(len, ports)) > image_graph.image_capacity(design)["row_input_slots"]
    assert sum(v.type.element_type.bitwidth == 8 for side in ports for v in side) == 400


@pytest.fixture
def refusing(cases, tmp_path, monkeypatch):
    """Link a chain of ten calls with a compiler that refuses each image of more than `most` calls for `reason`."""
    row = cases[0]
    chain = tmp_path / "chain.mlir"
    chain.write_text(_chain(row))
    options = dict(context=row["source"].with_name("context.json"))
    capacity, compile_oot = image_graph.image_capacity(design), image_graph.compile_oot
    monkeypatch.setattr(image_graph, "image_capacity", lambda *_: _framed(capacity, 4))

    def compiler(root, path, *args, **kwargs):
        size = len(PlacedProgram(path.read_text(), design).dispatches)  # Images of one round compile at the same time.
        state.compiled.append(size)
        state.limits.add(kwargs["timeout_s"])
        if size > state.most:
            raise RuntimeError(state.reason)
        return compile_oot(root, path, *args, **kwargs)

    monkeypatch.setattr(image_graph, "compile_oot", compiler)
    state = SimpleNamespace(
        compiled=[], limits=set(), most=4, reason=None, link=lambda name, selection=None: link(
            chain, tmp_path / name, selection=selection, **options))
    return state


def test_the_planner_gets_the_verdict_when_merlin_drops_the_native_error(monkeypatch):
    reason = "no room (budget=max-spills, limit=256, used=256)"
    excerpt = 'func.func @forward_error() attributes {label = "source: error: in string"}'
    note = "1:1: note: context for this error"

    def fail(*_):
        raise subprocess.CalledProcessError(1, ["atlas-opt", "--atlas-compile"],
                                            stderr=f"1:1: error: {reason}\n{excerpt}\n{note}\n")

    monkeypatch.setattr(image_compiler, "compile_image", fail)
    monkeypatch.setattr(sys, "argv", ["compile.py", "slice.mlir", "--context", "c", "--out", "o", "--native-bin", "b"])
    with pytest.raises(SystemExit) as failure:
        image_compiler.main()
    verdict = f"Atlas capacity error: {reason}"
    assert failure.value.code == verdict
    assert image_graph.capacity_reason(f"exit 1: {note} | {verdict}") == verdict


# The planner reads the code of a refusal and never its sentence. It cuts a planned image of several dispatches again for any
# counted budget.
REFUSALS = ("exit 1: func.func @forward_error() | Atlas capacity error: no room "
            "(budget=max-spills, limit=256, used=256, requested=1)",
            "exit 1: Atlas capacity error: a new sentence (budget=program-words, limit=32768, used=40000)")


@pytest.mark.parametrize("reason", REFUSALS)
def test_a_refused_image_is_cut_and_only_its_halves_compile_again(refusing, tmp_path, reason):
    refusing.reason, compiled = reason, refusing.compiled
    record = refusing.link("linked")
    sizes = [len(group["indices"]) for group in record["groups"]]
    # The plan is an image of six and one of four. The one of four compiles once.
    assert sorted(compiled[:2]) == [4, 6] and sizes[-1] == 4 and sum(sizes) == 10
    assert sorted(compiled[2:]) == sorted(sizes[:-1]) and len(sizes) > 2
    assert sorted(path.name for path in (tmp_path / "linked").iterdir() if path.is_dir()) == [
        group["symbol"] for group in record["groups"]]


@pytest.mark.parametrize("reason", REFUSALS)
def test_a_selection_and_one_dispatch_keep_the_reason_of_the_compiler(refusing, reason):
    refusing.reason, compiled = reason, refusing.compiled
    with pytest.raises(RuntimeError, match=re.escape(refusing.reason)):
        refusing.link("own", {tuple(range(6)): "first", tuple(range(6, 10)): "last"})
    assert len(compiled) == 2
    refusing.most = 0
    with pytest.raises(RuntimeError, match=re.escape(refusing.reason)):
        refusing.link("single")
    assert min(compiled) == 1


def test_any_other_failure_keeps_the_reason_of_the_compiler(refusing):
    refusing.most, compiled = 0, refusing.compiled
    failures = ("timed out after 600s", "died with <Signals.SIGSEGV: 11>", "the record differs from its program",
                "result 0 of the looped image differs from a replay of its placed tiles",
                "spill rewrite work limit reached", "step budget 100 exhausted at block 0",
                "exit 1: error: no room (budget=registers, limit=1, used=2)",
                "exit 1: Atlas capacity error: no room (budget=registers, limit=1, used=2) | error: invalid operand",
                "exit 1: error: invalid operand | 1:1: error: no room (budget=registers, limit=1, used=2)",
                "exit 1: 1:1: note: text contains error: no room (budget=registers, limit=1, used=2)",
                "Atlas compile error in /(budget=ci, limit=1, used=1)/slice.mlir: result 0 differs from a replay")
    for n, reason in enumerate(failures):
        compiled.clear()
        refusing.reason = reason
        with pytest.raises(RuntimeError, match=re.escape(reason)):
            refusing.link(f"other-{n}")
        assert len(compiled) <= 2
    assert refusing.limits == {3600}  # The link hands its own limit to the compiler.


def test_an_onchip_frame_ends_with_the_data_window(cases, tmp_path, monkeypatch, straight):
    # The data window starts 256 KiB before the next MiB, which no frame may cross.
    assert image_capacity(design)["frame_bytes"] == 1 << 20 and image_capacity(design, True)["frame_bytes"] == 256 << 10
    context = json.loads(cases[0]["source"].with_name("context.json").read_text())
    (tmp_path / "context.json").write_text(json.dumps(context | {"atlas_placement": "onchip"}))
    source = tmp_path / "grid.mlir"
    source.write_text(_grid(design, 2, 2, 32))
    with pytest.raises(CapacityError, match="selected image whole exceeds image capacity"):
        link(source, tmp_path / "linked", context=tmp_path / "context.json", selection={tuple(range(128)): "whole"})
    # A window that starts at such a multiple leaves room for a whole frame. An on-chip launch still holds one image.
    monkeypatch.setattr(image_graph, "SOC", SimpleNamespace(memory_region=lambda _: SimpleNamespace(base=3 << 20)))
    # Its loops keep to the frame and the spill window of straight code, since the data takes the VMEM banks above.
    capacity = image_capacity(design)
    assert image_capacity(design, True) == capacity | {
        "imem_bytes": 0, "loop_spill_bytes": capacity["spill_bytes"], "loop_frame_bytes": capacity["frame_bytes"]}
    assert capacity["loop_spill_bytes"] > capacity["spill_bytes"] and capacity["loop_frame_bytes"] > 1 << 30
    program, images = PlacedProgram(source.read_text(), design), [range(64), range(64, 128)]
    assert [_launches(program, images, image_capacity(design, onchip)) for onchip in (False, True)] == [1, 2]


@pytest.mark.parametrize("columns, changes, loops", [
    (60, None, True),       # all rounds of the loop share one end
    (90, None, True),
    (60, "row", True),      # each held line has a scale of its own, which stays from round to round
    (60, "column", True),   # the scale changes from round to round, and each round has its own end
    (60, "last", True),     # one round that differs is enough
    (40, None, False),      # the ports fit the indexed windows, so the compiler writes straight code
])
def test_the_planner_counts_the_ends_that_the_compiler_makes(cases, tmp_path, monkeypatch, columns, changes, loops):
    """Two rows meet the columns, and a scale ends each chain."""
    from test_loop_image import native

    scale = next(row for row in PlacedProgram(_chain(cases[0]), design).dispatches if row.mapping == "scale")
    module = ir.parse(_grid(design, 2, columns, 3))
    block = ir.entry_function(module).body.block
    outputs = []
    for n, value in enumerate(block.last_op.operands):
        column, row = divmod(n, 2)
        body = scale.function.body.clone()
        literal = next(op for op in body.walk() if isinstance(op, arith.ConstantOp))
        bits = 0x3A80 + {None: 0, "row": row, "column": column, "last": column == columns - 1}[changes]
        literal.properties["value"] = IntegerAttr(bits, literal.value.type)
        call = outlined.insert(module, [value], [value.type], body, scale.attributes)
        block.insert_op_after(call, value.owner)
        outputs.extend(call.results)
    block.last_op.operands = outputs
    program, capacity = PlacedProgram(ir.print_generic(module), design), image_capacity(design)
    everything = tuple(range(len(program.dispatches)))
    _, slices, _ = program.image_graph({everything: "atlas_image_0"})
    virtual, abi = lower(tmp_path, native.lower_placed_tiles(slices["atlas_image_0"], [])[0])
    words = len(image(tmp_path, virtual)) // 4
    chains = _looped(program, program.dispatches, capacity)
    assert ("loop" in abi) == loops and chains
    if loops:  # each ending stores the results of the two held lines
        ends, _ = _ends(chains, capacity)
        assert virtual.count('"atlas.virtual_dma_store_bf16"') == 2 * len(_shared(ends, chains, capacity))
    # A launch with room for four fifths of the words is too small, and one with room for 1.6 times the words is not.
    room = [dict(capacity, imem_bytes=4 * (words * part // 10)) for part in (8, 16)]
    assert [_looped(program, program.dispatches, size) is not None for size in room] == [False, True]
    monkeypatch.setattr(image_graph, "LOOP_CALLS", len(everything) - 1)
    assert _looped(program, program.dispatches, capacity) is None


@pytest.mark.parametrize("trouble", [None, "form", "name", "room", "bound", "native", "error", "mixed", "crash", "fault"])
def test_a_loop_loads_its_tiles_line_by_line_or_one_by_one(cases, tmp_path, monkeypatch, capsys, trouble):
    """The step with the loop of short loads, and the loop without loads into slots where that step or the slots cannot
    serve. A crash or a failure of the step itself stops the compile."""
    # The program with the name of the load has too few steps for loads into slots.
    program = PlacedProgram(_grid(design, *((3, 14, 11) if trouble == "name" else (2, 9, 24))), design)
    _, slices, _ = program.image_graph({tuple(range(len(program.dispatches))): "atlas_image_0"})
    source = slices["atlas_image_0"]
    if trouble == "name":
        source = source.replace('"forward"', '"atlas.virtual_dma_load_slot"')
        assert source != slices["atlas_image_0"]
    run, output, steps = subprocess.run, subprocess.check_output, []

    def lowered(command, **options):
        if Path(command[0]).name != "atlas-opt":
            return run(command, **options)
        step = command[1] if command[1] == "--load-atlas-lines" else command[-1]
        slots = "virtual_dma_load_slot\"(" in Path(options["cwd"], "optimized.mlir").read_text() if step == "machine.mlir" else False
        steps.append(step)
        if step == "--load-atlas-lines" and trouble == "fault" or slots and trouble in ("native", "error", "mixed", "crash"):
            limit = "" if trouble == "error" else " (budget=working-registers, limit=15, used=14)"
            other = "1:1: error: invalid operand\n" if trouble == "mixed" else ""
            return subprocess.CompletedProcess(command, -6 if trouble == "crash" else 1,
                                               stderr=f"{other}1:1: error: no register{limit}\n")
        result = run(command, **options)
        if step == "--load-atlas-lines" and trouble == "form":
            text = Path(options["cwd"], "machine.mlir").read_text()
            Path(options["cwd"], "lines.mlir").write_text(
                text.replace("module attributes {", 'module attributes {atlas.line_loads_kept = "another form", ', 1))
        return result

    def emitted(command, **options):
        code = output(command, **options)
        big = trouble == "room" and "--raw-le32" in command and steps[-1] == "--load-atlas-lines"
        return code.ljust((1 << 17) + 4, b"\0") if big else code

    monkeypatch.setattr(subprocess, "run", lowered)
    monkeypatch.setattr(subprocess, "check_output", emitted)
    if trouble == "bound":
        monkeypatch.setattr(image_compiler, "LINE_LOADED_BYTES", 9 * 24 * 1024 - 1)
    (tmp_path / "slice.mlir").write_text(source)
    calls = []
    for name in ("check_loop", "check_rounds"):
        def called(*args, name=name, check=getattr(image_compiler, name)):
            calls.append(name)
            return check(*args)
        monkeypatch.setattr(image_compiler, name, called)
    compiled = lambda: image_compiler.compile_image(
        tmp_path / "slice.mlir", cases[0]["source"].with_name("context.json"), tmp_path / "image", bin_dir())
    if trouble in ("error", "mixed", "crash", "fault"):
        with pytest.raises(subprocess.CalledProcessError):
            compiled()
        assert not (tmp_path / "image").exists() and "no register" in capsys.readouterr().err
        return
    compiled()
    assert "no register" not in capsys.readouterr().err  # A refusal that the next form of the loop answers is no error.
    image = load_image(tmp_path / "image/compile.json", design)
    machine = (tmp_path / "image/machine.mlir").read_text()
    assert calls == ["check_loop"] + ["check_rounds"] * (not trouble)  # each on the words that the image keeps
    why = {"form": "another form", "room": "instruction memory", "native": "slots: no register", "bound": "more passes"}
    assert why[trouble] in image.record["loop_fallback"] if trouble in why else "loop_fallback" not in image.record
    assert image.abi["loop"].get("streamed_transfer_bytes") == (None if trouble else 32) and "dma_slot_load" not in machine
    assert ("load-atlas-lines" in image.record["passes"]) == (not trouble)


def test_a_wrong_loop_behind_a_refused_one_stops_the_link(cases, tmp_path, monkeypatch):
    """The planner cuts an image again only for its last refusal, and not for one that the compiler has answered or for a
    folder with the name of a code."""
    tools, source, base = tmp_path / "bin", tmp_path / "program.mlir", 0x90000000 - (1 << 32)
    tools.mkdir()
    (tools / "atlas-emit").symlink_to(bin_dir() / "atlas-emit")
    # The loop with loads into slots finds no registers, and the plain one loads its first tile in place of the second.
    (tools / "atlas-opt").write_text(f"""#!/bin/sh
for last; do :; done
if [ "$last" = machine.mlir ]; then
  if grep -q '"atlas.virtual_dma_load_slot"(' optimized.mlir; then
    echo "1:1: error: no registers (budget=working-registers, limit=16, used=17)" >&2
    exit 1
  fi
  sed -i 's/constant {base + 1024} : i32/constant {base} : i32/' optimized.mlir
fi
exec '{bin_dir()}/atlas-opt' "$@"
""")
    (tools / "atlas-opt").chmod(0o755)
    monkeypatch.setenv("ATLAS_OOT_BIN_DIR", str(tools))
    source.write_text(_grid(design, 2, 9, 24))
    with pytest.raises(RuntimeError, match="differs from a replay of its placed tiles"):
        link(source, tmp_path / "(budget=ci, limit=1, used=1) | run", context=cases[0]["source"].with_name("context.json"))


@pytest.mark.parametrize("trouble, reason", [
    (None, None), ("loop", None), ("onchip", None), ("room", "exceed the instruction memory"),
    ("before", "the words before the calls: a refusal"), ("after", "the words with calls: a refusal"),
    ("result", "computes something else"), ("word", "another word than the program had"),
    ("run", "another word than the program had"), ("memory", r"\(budget=imem-bytes, limit=4, used=\d+\)$"),
])
def test_transfers_in_straight_code_become_calls(cases, tmp_path, monkeypatch, trouble, reason):
    """An image keeps its words where the calls do not fit, and its record says why. A refused run stops the build."""
    grid = _grid(design, *((2, 9, 24) if trouble == "loop" else (2, 2, 8)))
    program = PlacedProgram(grid, design)
    _, slices, _ = program.image_graph({tuple(range(len(program.dispatches))): "atlas_image_0"})
    context = json.loads(cases[0]["source"].with_name("context.json").read_text())
    if trouble == "onchip":
        context["atlas_placement"] = "onchip"
    (tmp_path / "context.json").write_text(json.dumps(context))
    call_blocks = image_compiler.call_blocks
    if trouble == "room":
        monkeypatch.setattr(image_compiler, "call_blocks", lambda *args: (bytes((1 << 17) + 4), *call_blocks(*args)[1:]))
    elif trouble == "word":
        monkeypatch.setattr(image_compiler, "call_blocks", lambda *args: (bytes(4) + (new := call_blocks(*args))[0][4:], *new[1:]))
    elif trouble == "run":
        call_runs = image_compiler.call_runs
        monkeypatch.setattr(image_compiler, "call_runs", lambda *args: (bytes(4) + (new := call_runs(*args))[0][4:], *new[1:]))
    elif trouble == "memory":
        monkeypatch.setattr(image_compiler.TileABI, "imem_bytes", property(lambda _: 4, lambda *_: None), raising=False)
    elif trouble in ("before", "after", "result"):
        execute, strict = check_compiled_tile._execute_penguin, []

        def run(*args, **options):
            """The strict runs are of the words without transfers, those before the calls, and those with calls."""
            strict.append(options.get("strict", False))
            if (trouble, sum(strict)) in (("before", 2), ("after", 3)):
                raise check_compiled_tile.Refused("a refusal")
            tiles, timing = execute(*args, **options)
            return ([bytes(len(tile)) for tile in tiles] if sum(strict) == 3 else tiles), timing
        monkeypatch.setattr(check_compiled_tile, "_execute_penguin", run)
    (tmp_path / "slice.mlir").write_text(slices["atlas_image_0"])
    build = partial(image_compiler.compile_image, tmp_path / "slice.mlir", tmp_path / "context.json", tmp_path / "image",
                    bin_dir())
    if trouble in ("before", "after", "result", "word", "run", "memory"):
        with pytest.raises(ValueError, match=reason):
            build()
        assert not (tmp_path / "image").exists()
        return
    build()
    image = load_image(tmp_path / "image/compile.json", design)
    record, called = image.record, image.record.get("transfer_calls")
    assert ("loop" in image.abi) == (trouble == "loop") and bool(called) == (trouble in (None, "loop"))
    assert reason in record["transfer_calls_kept"] if reason else "transfer_calls_kept" not in record
    before = subprocess.check_output([bin_dir() / "atlas-emit", "--raw-le32", tmp_path / "image/machine.mlir"])
    words = image_compiler.decode_image(design, image.code)
    names, linked = [name for name, _ in words], sum(name == "JAL" and row["rd"] > 0 for name, row in words)
    assert record["device_image"]["instruction_counts"] == {name: names.count(name) for name in sorted(set(names))}
    if called:
        assert called["words_before"] == len(before) // 4 and called["calls"] == linked - sum(
            run["calls"] for run in called["runs"]) > 0
        assert names.count("JALR") == len(called["routines"]) + len(called["runs"])
    else:
        assert image.code == before


def test_uneven_images_share_one_scale_load_per_image(cases, tmp_path):
    row = cases[0]
    module = ir.parse((row["root"] / "linked/atlas_image_0/slice.mlir").read_text())
    entry = ir.entry_function(module)
    block = entry.body.block
    chain = outlined.dispatches(module)
    ret = block.last_op
    outputs = list(ret.operands)
    # Give each chain a fresh activation and the same weight, bias, and scale.
    for _ in range(20):
        mapped = {block.args[0]: block.insert_arg(block.args[0].type, len(block.args))}
        for step in chain:
            args = [mapped.get(v, v) for v in step.call.operands]
            call = outlined.insert(module, args, step.call.result_types, step.function.body.clone(), step.attributes)
            block.insert_op_before(call, ret)
            mapped.update(zip(step.call.results, call.results, strict=True))
        outputs.append(mapped[ret.operands[0]])
    ret.operands = outputs
    entry.update_function_type()
    program = PlacedProgram(ir.print_generic(module), design)
    selection = plan_images(program, _framed(image_capacity(design), 28))
    source = tmp_path / "chains.mlir"
    source.write_text(ir.print_generic(program.module))
    assert list(map(len, selection)) == [13 * len(chain), 8 * len(chain)]
    link(source, tmp_path, selection=selection, context=row["source"].with_name("context.json"))
    for symbol, count in zip(selection.values(), (13, 8), strict=True):
        record = json.loads((tmp_path / symbol / "compiled/compile.json").read_text())
        factors = record["physical_scale_immediates"]
        assert len(factors) == count and len({v["load_word"] for v in factors.values()}) == 1
        # They name words of the image with calls.
        words = decode_image(design, (tmp_path / symbol / "compiled/program.bin").read_bytes())
        assert record["transfer_calls"]["calls"] and all(
            (words[v["word"]][0], words[v["load_word"]][0]) == ("VMUL_BF16", "VLI_ALL") for v in factors.values())
        counts = record["device_image"]["instruction_counts"]
        assert counts["VLI_ALL"] == 2  # One scale and one padding value for the shared bias.
        assert counts["VREDMAX_BF16"] == 2


def test_fixtures_must_compile_to_one_program(tmp_path):
    def kit(name, image, host, wiring="graph"):
        path = tmp_path / name / "kit/application"
        path.mkdir(parents=True)
        graph = {"graph_sha256": wiring,
                 "images": [{"symbol": "atlas_image_0", "compile_sha256": image, "input_sha256": "input"}],
                 "host_regions": {"__merlin_host_0": {"rv64_sha256": host, "native_sha256": name}}}
        (path / "image-graph.json").write_text(json.dumps(graph))
        return tmp_path / name

    same_program(kit("first", "image", "host"), kit("same", "image", "host"), 1)
    with pytest.raises(Refusal, match="fixture 1 compiles to another program than fixture 0: image atlas_image_0"):
        same_program(tmp_path / "first", kit("baked image", "other", "host"), 1)
    with pytest.raises(Refusal, match="fixture 1 .* fixture 0: host object __merlin_host_0"):
        same_program(tmp_path / "first", kit("baked host", "image", "other"), 1)
    with pytest.raises(Refusal, match="fixture 1 .* fixture 0: graph$"):
        same_program(tmp_path / "first", kit("swapped operands", "image", "host", "other"), 1)


def test_a_refused_loop_becomes_the_straight_plan(cases, tmp_path, capsys, monkeypatch):
    capacity, compile_oot = image_graph.image_capacity(design), image_graph.compile_oot
    # Two rows are held over sixteen columns. Straight code walks K outermost, so its images list the calls in another
    # order, and it moves fewer bytes than cuts between the chains.
    source = tmp_path / "loop.mlir"
    source.write_text(_grid(design, 2, 16, 32))
    program = PlacedProgram(source.read_text(), design)
    loop, = image_graph.plan_images(program, capacity)
    with monkeypatch.context() as patch:
        patch.setattr(image_graph, "HELD_LINES", 0)
        straight = list(image_graph.plan_images(program, capacity))
    assert len(straight) > 1 and [i for image in straight for i in image] != list(loop)
    assert list(image_graph._recut(program, {loop: "refused"}, {"refused"}, capacity)) == straight

    def compiler(root, path, out, **kwargs):
        if len(PlacedProgram(path.read_text(), design).dispatches) == len(loop):
            raise RuntimeError("exit 1: Atlas capacity error: no registers (budget=working-registers, limit=16, used=17)")
        record = compile_oot(root, path, out, **kwargs)
        assert "transfer_calls_kept" not in record
        (out / "compile.json").write_text(json.dumps({**record, "transfer_calls_kept": "the\nreason"}))
        return record

    monkeypatch.setattr(image_graph, "compile_oot", compiler)
    record = link(source, tmp_path / "linked", context=cases[0]["source"].with_name("context.json"))
    lines = capsys.readouterr().err.splitlines()
    assert [f"{group['symbol']} moves its blocks without calls: the reason" in lines for group in record["groups"]] == [
        True] * len(straight)
    assert [len(group["indices"]) for group in record["groups"]] == list(map(len, straight))
    assert [i for group in record["groups"] for i in group["indices"]] == list(loop)


def test_a_loop_that_the_compiler_refuses_is_cut_into_images_that_it_takes(cases, pack, tmp_path, capsys, monkeypatch):
    options = dict(context=cases[0]["source"].with_name("context.json"))
    # Nine packed rows meet eight columns. The plan is one loop that holds the columns, and a pack of column halves
    # keeps registers for its copy loop, so the compiler has too few for eight held lines.
    source = tmp_path / "packed.mlir"
    source.write_text(_grid(design, 9, 8, 30, pack=pack))
    assert len(plan_images(PlacedProgram(source.read_text(), design), image_capacity(design))) == 1
    with monkeypatch.context() as patch:
        patch.setattr(image_graph, "pack_dense_rows", lambda module: False)
        record = link(source, tmp_path / "packed", **options)
    assert "atlas_image_0 is cut again, the compiler refused it" in capsys.readouterr().err
    assert len(record["groups"]) > 1
    assert [i for group in record["groups"] for i in group["indices"]] == list(range(9 * 30 + 9 * 8 * 30))
    # Packs of dense rows have no copy loop, and the compiler takes the plan.
    assert len(link(source, tmp_path / "dense", **options)["groups"]) == 1
    assert "cut again" not in capsys.readouterr().err

    # One plain tile at the end of each packed row leaves the row without one stride, so the image is straight-line code.
    source = tmp_path / "mixed.mlir"
    source.write_text(_grid(design, 1, 2, 70, pack=pack, plain=1))
    record = link(source, tmp_path / "mixed", **options)
    assert "cut again" not in capsys.readouterr().err
    for group in record["groups"]:
        assert "loop" not in load_image(tmp_path / "mixed" / group["symbol"] / "compiled/compile.json", design).abi


@pytest.mark.parametrize("rows, columns", [(27, 2), (3, 30)])
def test_the_planner_counts_the_packs_that_the_compiler_makes(pack, tmp_path, rows, columns):
    """A loop streams 27 packed rows with one pack for each K step, and holds 3 with one for each tile."""
    from test_loop_image import native

    program, capacity = PlacedProgram(_grid(design, rows, columns, 5, pack=pack), design), image_capacity(design)
    _, slices, _ = program.image_graph({tuple(range(len(program.dispatches))): "atlas_image_0"})
    virtual, abi = lower(tmp_path, native.lower_placed_tiles(slices["atlas_image_0"], [])[0])
    words = len(image(tmp_path, virtual)) // 4
    room = [dict(capacity, imem_bytes=4 * (words * part // 10)) for part in (8, 16)]
    assert "loop" in abi
    assert [_looped(program, program.dispatches, size) is not None for size in room] == [False, True]


@pytest.mark.parametrize("chains", [(1,) * 12, (3, 20, 1), (12,) * 10, (510,), (1,) * 255])
def test_an_exponent_image_that_fills_its_frame_fits_the_instruction_memory(tmp_path, chains):
    capacity = graph.image_capacity(design)
    room = (capacity["frame_bytes"] - capacity["frame_guard_bytes"]) // capacity["slot_bytes"]
    assert room == 511  # A tile and a chain take a port each, so 255 chains of one tile have the most words.
    text, _ = peaks("forward", 0x90000000, chains, 0)
    words = len(image(tmp_path, text)) // 4
    assert 4 * words <= capacity["imem_bytes"]
    rows = [SimpleNamespace(mapping="peak_exponent", call=SimpleNamespace(operands=[None] * (1 + (tile > 0))))
            for tiles in chains for tile in range(tiles)]
    assert abs(graph._exponent_words(rows) - words) <= words // 25


def test_the_planner_streams_packed_rows_only_where_each_k_step_packs_alike(pack):
    def looped(rows, columns, change):
        """Whether a loop takes the grid when the packs of its second row are changed."""
        program = PlacedProgram(_grid(design, rows, columns, 30, pack=pack), design)
        for row in [row for row in program.dispatches if row.mapping == "pack_fp8"][30:60]:
            change(row)
        return _looped(program, program.dispatches, image_capacity(design)) is not None

    def scale(row):
        code = row.elementwise().scale_code
        literal = next(op for op in row.function.body.block.ops if isinstance(op, arith.ConstantOp))
        literal.properties["value"] = DenseIntOrFPElementsAttr.from_list(literal.value.type, [code + 1])
        assert row.elementwise().scale_code != code

    def dense(row):
        row.function.attributes[DENSE_ROWS] = UnitAttr()

    assert [looped(3, 2, change) for change in (lambda row: None, scale, dense)] == [True, False, False]
    assert looped(2, 3, scale)


def test_a_loop_whose_words_differ_from_its_tiles_ends_its_compile(cases, tmp_path, monkeypatch):
    """The words of a loop have no static proof, so the image compiler runs them against a replay of the tiles."""
    program = PlacedProgram(_grid(design, 2, 40, 4), design)
    _, slices, _ = program.image_graph({tuple(range(len(program.dispatches))): "atlas_image_0"})
    (tmp_path / "slice.mlir").write_text(slices["atlas_image_0"])
    context, replay, replays = cases[0]["source"].with_name("context.json"), image_compiler.replay_tiles, []

    def replayed(tile_ir, shift, wrong=0):
        operands, (first, *rest) = replay(tile_ir, shift)
        replays.append(wrong)
        return operands, [bytes([first[0] ^ wrong]) + first[1:], *rest]

    monkeypatch.setattr(image_compiler, "replay_tiles", replayed)
    image_compiler.compile_image(tmp_path / "slice.mlir", context, tmp_path / "right", bin_dir())
    assert replays == [0, 0, 0, 0]  # the image is a loop, and it runs on usual, large, small, and the largest operands
    monkeypatch.setattr(image_compiler, "replay_tiles", lambda tile_ir, shift: replayed(tile_ir, shift, 1))
    with pytest.raises(ValueError, match="result 0 of the looped image differs from a replay of its placed tiles"):
        image_compiler.compile_image(tmp_path / "slice.mlir", context, tmp_path / "wrong", bin_dir())
    assert replays == [0, 0, 0, 0, 1]
