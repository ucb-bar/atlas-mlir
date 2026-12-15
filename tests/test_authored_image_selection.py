"""A refused lowered proof leaves the original authored graph runnable."""

import json
import os

import pytest
import torch
from m2m import convert
from m2m.api import _convert_exported_program
from m2m.ir.text import module_to_text
from merlin.contracts import load_design
from xdsl.dialects.builtin import ArrayAttr, StringAttr, TensorType, bf16, f32, i8, i32
from xdsl.dialects.func import ReturnOp

from atlas_mlir.deploy_session import SessionStages
from atlas_mlir.toolchain import bin_dir, data_root
from atlas_mlir_native import authored_application, device_image
from atlas_mlir_native.authored_application import publish_application
from atlas_mlir_native.authored_capture import (
    _finite_softmax_sites, _permutation_sites, _repeat_reshape_sites, _staged_source_sites, _vpu_literals,
)
from atlas_mlir_native.authored_images import ImageSelection
from atlas_mlir_native.mixed import MixedProgram, _describe, digest
from atlas_mlir_native.mixed_authored import AuthoredSource, TypedSource, vpu_match
from atlas_mlir_native.model_import import decompositions
from atlas_mlir_native.options import CodegenOptions, codegen_options
from atlas_mlir_native.prepare_native import ApplicationSource, storage
from atlas_mlir_native.source_ops import QLinearOp, QuantizeActOp


def append_quantizer(imported, receipt, *, input_index=0, dynamic=False):
    fn, = list(imported.module.ops)
    block = fn.body.block
    arg = block.args[input_index]
    literals = dict(mode="static", reduce="tensor", rule="ref", code_dtype="uint8", static_exp=-8)
    if dynamic:
        literals.update(mode="dynamic", static_exp=None)
    attrs = {f"m2m.literal.{key}": StringAttr(json.dumps(value)) for key, value in literals.items()}
    site = "quantize_act"
    attrs.update({"code_dtype": StringAttr("uint8"), "exponent_dtype": StringAttr("int32"),
                  "weight_format": StringAttr("atlas_e4m3"), "m2m.schema": StringAttr("test"),
                  "prov.original_sites": ArrayAttr([StringAttr(site)])})
    op = QuantizeActOp.build(operands=[arg],
                             result_types=[TensorType(i8, arg.type.get_shape()), TensorType(i32, ())],
                             attributes=attrs)
    ret = block.last_op
    block.insert_ops_before([op, ReturnOp(*ret.operands, *op.results)], ret)
    block.erase_op(ret)
    fn.update_function_type()
    receipt["calls"] = [dict(target=op.name + ".default", schema="test", node_id=site, literals=literals,
                             operands=[dict(input_index=input_index, node_id=imported.arguments[input_index].name,
                                            buffer=None)])]
    receipt["quantizer_reference_sites"] = {site: site}
    return op


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32-host-pack", "lowered-proof"])
def test_refused_contraction_preserves_mxu1_route(tmp_path, monkeypatch, dtype):
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.full((3, 32), 0x38, dtype=torch.uint8))
            self.register_buffer("exponent", torch.zeros((), dtype=torch.int32))

        def forward(self, x, y):
            return y.relu(), x, self.weight, self.exponent

    args = (torch.ones((2, 32), dtype=dtype), torch.ones((2, 16), dtype=torch.bfloat16))
    imported = convert(torch.export.export(Probe(), args), args)
    fn, = list(imported.module.ops)
    block = fn.body.block
    by_target = {arg.target: arg for arg in imported.arguments}
    x = next(arg for arg in imported.arguments if arg.name == "x")
    receipt = {}
    host_pack = dtype == torch.float32
    pack = append_quantizer(imported, receipt, input_index=x.index, dynamic=host_pack)
    weight, exponent = (by_target[name] for name in ("weight", "exponent"))
    literals = dict(out_dtype="float32" if host_pack else "bfloat16", weight_format="atlas_e4m3")
    attrs = {f"m2m.literal.{key}": StringAttr(json.dumps(value)) for key, value in literals.items()}
    attrs.update({key: pack.attributes[key] for key in ("code_dtype", "exponent_dtype", "weight_format", "m2m.schema")})
    attrs["prov.original_sites"] = ArrayAttr([StringAttr("qlinear")])
    linear = QLinearOp.build(operands=[*pack.results, block.args[weight.index], block.args[exponent.index], None],
                             result_types=[TensorType(f32 if host_pack else bf16, (2, 3))], attributes=attrs)
    ret = block.last_op
    block.insert_ops_before([linear, ReturnOp(ret.operands[0], linear.result)], ret)
    block.erase_op(ret)
    fn.update_function_type()
    pack_operands = [dict(input_index=None, node_id="quantize_act", result_index=i) for i in range(2)]
    weight_operands = [dict(input_index=arg.index, node_id=arg.name, buffer=arg.target) for arg in (weight, exponent)]
    receipt["calls"].append(dict(target="atlas.qlinear.default", schema="test", node_id="qlinear",
                                 literals=literals, operands=[*pack_operands, *weight_operands]))

    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    proof = device_image.prove_instruction_budget
    refusals = []

    def refuse_mxu1(work, binaries):
        if (work.parent / "bundle" / "recipe.json").is_file():
            refusals.append(work)
            raise ValueError("injected MXU1 proof refusal")
        proof(work, binaries)

    if not host_pack:
        monkeypatch.setattr(device_image, "prove_instruction_budget", refuse_mxu1)
    adapter = AuthoredSource(path, arguments=imported.arguments, values=[storage(arg.value) for arg in imported.arguments],
                              receipt={"atlas": receipt}, image_selection=ImageSelection(design, binaries, onchip=True))
    manifest = _describe(adapter)
    by_op = {cmd["op"]: cmd for cmd in manifest["instructions"]}
    pack_cmd, linear_cmd = (by_op[name] for name in ("atlas.quantize_act", "atlas.qlinear"))
    assert by_op["aten.relu.default"]["target"] == linear_cmd["target"] == "device"
    assert linear_cmd["reads"][:2] == pack_cmd["writes"]
    if host_pack:
        assert pack_cmd["target"] == "host"
    else:
        assert len(refusals) == 1

    out = tmp_path / "application"
    message = "Atlas host pack requires|unsupported Atlas host quantization" if host_pack else "injected MXU1 proof refusal"
    with pytest.raises(ValueError, match=message):
        publish_application(MixedProgram(adapter, manifest, "test"), design, out, clock=1,
                            binaries=binaries, runtime=data_root() / "runtime", onchip=True)
    assert not out.exists()


@pytest.mark.parametrize("family", ["relu", "add", "literal", "softmax", "quantize_act"])
def test_refused_image_preserves_original_route(tmp_path, monkeypatch, family):
    class Probes(torch.nn.Module):
        def forward(self, x, y):
            return x.relu(), x + (1.5 if family == "literal" else y), x.softmax(-1)

    args = (torch.ones((2, 16), dtype=torch.bfloat16), torch.zeros((2, 16), dtype=torch.bfloat16))
    saved = torch.export.export(Probes(), args)
    precision = "chip_bf16"
    imported = convert(saved, args, decompositions=decompositions(precision))
    sites = _staged_source_sites(saved, finite_softmax=_finite_softmax_sites(saved, args))
    receipt = dict(calls=[], reduction_precision=precision, staged_source_sites=sites,
                   vpu_literals=_vpu_literals(saved))
    if family == "quantize_act":
        append_quantizer(imported, receipt)

    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    original_proof = device_image.prove_instruction_budget
    proved_images = []

    def record(work, binaries):
        original_proof(work, binaries)
        proved_images.append((work / "virtual.mlir").read_text())

    def bind():
        selection = ImageSelection(design, binaries, onchip=family == "quantize_act")
        return AuthoredSource(path, arguments=imported.arguments, values=args, receipt={"atlas": receipt},
                              image_selection=selection)

    monkeypatch.setattr(device_image, "prove_instruction_budget", record)
    admitted = bind()
    target_source = {"relu": "aten.relu.default", "add": "aten.add.Tensor", "literal": "aten.add.Tensor",
                     "softmax": "aten._softmax.default", "quantize_act": "atlas.quantize_act"}[family]

    def source_ops(adapter):
        return {key: op for key, op in adapter.nodes.items() if op.name == target_source
                or getattr(op.attributes.get("prov.aten"), "data", None) == target_source}

    device_keys = {cmd["key"] for cmd in admitted.commands if cmd["target"] == "device"}
    key, = device_keys & source_ops(admitted).keys()
    terminal = admitted.nodes[key]
    if family == "softmax":
        affected = set(admitted.staged[terminal][1])
    elif family == "quantize_act":
        affected = {terminal}
    else:
        literal = admitted.vpu_literal(terminal)
        _, chain = vpu_match(terminal, literal)
        affected = {*chain, *(op.outputs[0].owner for op in chain)}
        if family == "literal":
            assert literal is not None
            splat = chain[0].inputs[literal["operand"]].owner
            affected.update((splat, splat.input.owner))
    # The first three images follow source order through the coverage pass.
    source = proved_images[{"relu": 0, "add": 1, "literal": 1, "softmax": 2, "quantize_act": 3}[family]]
    refusals = []

    def refuse(work, binaries):
        if (work / "virtual.mlir").read_text() == source:
            refusals.append(work)
            raise ValueError("injected lowered image proof refusal")
        original_proof(work, binaries)

    monkeypatch.setattr(device_image, "prove_instruction_budget", refuse)
    fallback = bind()
    assert len(refusals) == 1
    targets = {cmd["key"]: cmd["target"] for cmd in fallback.commands}
    assert targets[key] == "host"
    assert {k for k, target in targets.items() if target == "device"} == device_keys - {key}
    affected_keys = {f"op{i}" for i, op in enumerate(admitted.block.ops) if op in affected}
    assert all(targets.get(key) == "host" for key in affected_keys)
    assert fallback.returns == admitted.returns
    manifest = _describe(fallback)
    mixed = MixedProgram(fallback, manifest, "test")

    def refuse_publication(*args, **kwargs):
        pytest.fail("publication must reuse selection's proved bytes")

    monkeypatch.setattr(device_image, "prove_instruction_budget", refuse_publication)
    out = tmp_path / "application"
    publish_application(mixed, design, out, clock=1, binaries=binaries, runtime=data_root() / "runtime",
                        onchip=family == "quantize_act")
    published = json.loads((out / "deployment.json").read_text())
    assert len(published["provider"]["images"]) == len(device_keys) - 1
    if family == "quantize_act":
        assert [row["type"]["dtype"] for row in published["outputs"][-2:]] == ["i8", "i32"]


def test_onchip_window_preserves_host_pack(tmp_path):
    class Probes(torch.nn.Module):
        def forward(self, x, y):
            return y.relu()

    args = (torch.ones(147456, dtype=torch.bfloat16), torch.ones((2, 16), dtype=torch.bfloat16))
    imported = convert(torch.export.export(Probes(), args), args)
    receipt = {}
    append_quantizer(imported, receipt)
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    selection = ImageSelection(design, binaries, onchip=True)
    adapter = AuthoredSource(path, arguments=imported.arguments, values=args, receipt={"atlas": receipt},
                              image_selection=selection)
    pack, = [cmd for cmd in adapter.commands if cmd["op"] == "atlas.quantize_act"]
    assert adapter.nodes[pack["key"]] in selection.excluded
    assert pack["target"] == "host"
    assert any(cmd["target"] == "device" for cmd in adapter.commands)
    out = tmp_path / "application"
    publish_application(MixedProgram(adapter, _describe(adapter), "test"), design, out, clock=1,
                        binaries=binaries, runtime=data_root() / "runtime", onchip=True)
    published = json.loads((out / "deployment.json").read_text())
    assert len(published["provider"]["images"]) == 1
    assert published["window_required_bytes"] + published["window_image_reserve_bytes"] <= published["window"]["bytes"]


@pytest.mark.parametrize("limit, image_count", [(None, 2), (37, 1)])
def test_f2_refusal_precedes_placement(tmp_path, monkeypatch, limit, image_count):
    from atlas_mlir_native import compose_native

    class Probes(torch.nn.Module):
        def forward(self, x, y):
            return x.relu(), x + y

    args = (torch.ones((2, 16), dtype=torch.bfloat16), torch.zeros((2, 16), dtype=torch.bfloat16))
    imported = convert(torch.export.export(Probes(), args), args)
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    profile = tmp_path / "platform.json"
    profile.write_text(json.dumps(dict(name="test-f2", remote={"agfi": "agfi-test"},
                                      build={"guest_dram": {"base": 0x80000000, "capacity_bytes": 16 << 30,
                                                            "evidence": "test guest memory"}})))

    def prepare_session(export, out, *, image_selection):
        adapter = ApplicationSource(path, arguments=imported.arguments, values=args,
                                    image_selection=image_selection)
        return MixedProgram(adapter, _describe(adapter), "test"), {}

    monkeypatch.setattr(compose_native, "prepare_session", prepare_session)
    stages = SessionStages(profile, load_design(os.environ["MERLIN_OOT_DESIGN"]), {str(path): digest(path)})
    with codegen_options(CodegenOptions(execution_instruction_limit=limit)):
        bundle = stages.admit(tmp_path, tmp_path)
        adapter = bundle[0].adapter
        device = [cmd["op"] for cmd in adapter.commands if cmd["target"] == "device"]
        assert len(device) == image_count
        assert "aten.relu.default" in device
        stages.build(bundle)
    published = json.loads((tmp_path / "compiled/application/deployment.json").read_text())
    assert len(published["provider"]["images"]) == image_count


def test_refused_cast_tail_preserves_host_route(tmp_path, monkeypatch):
    class CastAndRelu(torch.nn.Module):
        def forward(self, x, y):
            return x.to(torch.bfloat16), y.relu()

    args = (torch.ones(2 * 26_112 + 35), torch.ones((2, 16), dtype=torch.bfloat16))
    saved = torch.export.export(CastAndRelu(), args)
    imported = convert(saved, args)
    receipt = dict(atlas=dict(calls=[]))
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    original_proof = device_image.prove_instruction_budget
    proved = []

    def record(work, binaries):
        original_proof(work, binaries)
        proved.append((work / "virtual.mlir").read_text())

    def bind():
        return AuthoredSource(path, arguments=imported.arguments, values=args, receipt=receipt,
                              image_selection=ImageSelection(design, binaries))

    monkeypatch.setattr(device_image, "prove_instruction_budget", record)
    admitted = bind()
    cast, = (cmd["key"] for cmd in admitted.commands if cmd["target"] == "device"
             and vpu_match(admitted.nodes[cmd["key"]])[0].cast)
    cast_keys = [key for key in admitted.image_selection.candidates if key[0] == "cast"]
    assert [key[-1] for key in cast_keys] == [26_112, 35]
    assert len(proved) == len(admitted.image_selection.candidates) == 3
    tail = proved[admitted.image_selection.candidates[cast_keys[-1]][0]]
    refusals = []

    def refuse(work, binaries):
        if (work / "virtual.mlir").read_text() == tail:
            refusals.append(work)
            raise ValueError("injected cast tail proof refusal")
        original_proof(work, binaries)

    monkeypatch.setattr(device_image, "prove_instruction_budget", refuse)
    fallback = bind()
    assert len(refusals) == 1
    assert next(cmd["target"] for cmd in fallback.commands if cmd["key"] == cast) == "host"
    unproved = TypedSource(path, arguments=imported.arguments, values=args)
    assert next(cmd["target"] for cmd in unproved.commands if cmd["key"] == cast) == "host"
    assert fallback.returns == admitted.returns
    mixed = MixedProgram(fallback, _describe(fallback), "test")
    out = tmp_path / "application"
    publish_application(mixed, design, out, clock=1, binaries=binaries, runtime=data_root() / "runtime")
    published = json.loads((out / "deployment.json").read_text())
    assert len(published["provider"]["images"]) == 1


def test_standalone_repeat_charges_resident_dispatch(tmp_path, monkeypatch):
    class Repeat(torch.nn.Module):
        def forward(self, x):
            return x.expand(1, 4, 8, 64, 64).reshape(1, 32, 64, 64)

    args = (torch.ones((1, 4, 1, 64, 64), dtype=torch.bfloat16),)
    saved = torch.export.export(Repeat(), args)
    repeats = _repeat_reshape_sites(saved.graph.nodes)
    (site, binding), = repeats.items()
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions("chip_bf16"),
                                         source_results=((site, 0), (binding["expand"], 0), (binding["operand"], 0)))
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    design, binaries = load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir()
    receipt = {"atlas": {"calls": [], "repeat_reshape_sites": repeats}}
    proved = []
    original_proof = device_image.prove_instruction_budget

    def record(work, binaries):
        try:
            original_proof(work, binaries)
        finally:
            proved.append(json.loads((work / "instruction_bound.json").read_text()))

    monkeypatch.setattr(device_image, "prove_instruction_budget", record)
    for cap, admitted in ((5978, False), (5980, True)):
        with codegen_options(CodegenOptions(execution_instruction_limit=cap)):
            selection = ImageSelection(design, binaries)
            adapter = AuthoredSource(path, arguments=imported.arguments, values=args, receipt=receipt,
                                     image_selection=selection)
        assert bool(adapter.layouts) is admitted
        assert {cmd["target"] for cmd in adapter.commands} == ({"device"} if admitted else {"host"})
        bound = proved[-1]
        assert bound["instruction_bound"] == 5978
        assert bound["launch_instruction_bound"] == 5980
        assert bound["admitted"] is admitted


@pytest.mark.parametrize("family", ["repeat_reshape", "permutation"])
def test_onchip_layout_overflow_retries_on_host(tmp_path, monkeypatch, family):
    class Layout(torch.nn.Module):
        def forward(self, x):
            if family == "repeat_reshape":
                return x.expand(1, 4, 8, 4, 16).reshape(1, 32, 4, 16)
            return x.transpose(0, 1)

    shape = (1, 4, 1, 4, 16) if family == "repeat_reshape" else (2, 3, 16)
    args = (torch.ones(shape, dtype=torch.bfloat16),)
    saved = torch.export.export(Layout(), args)
    capture = _repeat_reshape_sites if family == "repeat_reshape" else _permutation_sites
    bindings = capture(saved.graph.nodes)
    (site, binding), = bindings.items()
    sources = [(site, 0), (binding["operand"], 0)]
    if family == "repeat_reshape":
        sources.append((binding["expand"], 0))
    imported = _convert_exported_program(saved, args, conv_lowering=None, decompositions=decompositions(),
                                         source_results=tuple(sources))
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(imported.module))
    selection = ImageSelection(load_design(os.environ["MERLIN_OOT_DESIGN"]), bin_dir(), onchip=True)
    attempted = []

    def size_application(mixed, _out, *, clock, runtime, tiles, window_only):
        assert window_only
        adapter = mixed.adapter
        if not attempted:
            (op, (match, parts)), = adapter.layouts.items()
            attempted.append(op)
            authored_application._layout_phase(tiles, match, op, "proof", parts=parts)
            raise authored_application.DeviceWindowOverflow("injected linked window overflow")
        assert not adapter.layouts
        attempted.append(None)

    monkeypatch.setattr(authored_application, "_publish_application", size_application)
    adapter = AuthoredSource(path, arguments=imported.arguments, values=args,
                             receipt={"atlas": {"calls": [], f"{family}_sites": bindings}},
                             image_selection=selection)
    assert len(attempted) == 2, "an optional layout must retry after window overflow"
    op, retry = attempted
    assert retry is None and op in selection.excluded
    assert op not in adapter.layout_inputs
    command, = (cmd for cmd in adapter.commands if adapter.nodes[cmd["key"]] is op)
    assert command["target"] == "host"
    assert tuple(adapter.slots[key] for key in command["reads"]) == tuple(op.operands)


def test_chain_reloads_shared_parameters_without_duplicating_ports():
    from types import SimpleNamespace
    from merlin.compiler.interface.tiles import tile_op
    from xdsl.ir import Block, Region
    from atlas_mlir_native import connected

    design = load_design(os.environ["MERLIN_OOT_DESIGN"])
    block = Block(arg_types=[TensorType(bf16, (32, 32)), TensorType(i8, (32, 32)),
                             TensorType(i32, (32, 1)), TensorType(bf16, (32,))])
    value, *parameters = block.args
    nodes = {}
    for _ in range(2):
        pack = tile_op(design, connected.PACK, [value], exponent=-1)
        product = tile_op(design, connected.LINEAR, [*pack.results, *parameters])
        relu = tile_op(design, connected.RELU, product.results)
        for op in (pack, product, relu):
            key = str(len(nodes))
            op.attributes["prov.original_sites"] = ArrayAttr([StringAttr(key)])
            nodes[key] = op
            block.add_op(op)
        value, = relu.results
    block.add_op(ReturnOp(value))
    dispatch = SimpleNamespace(regions=[Region(block)], attributes={"sites": ArrayAttr(map(StringAttr, nodes))})
    adapter = SimpleNamespace(nodes=nodes, quantizer_reference_sites={k: k for k in nodes})
    tiles = ImageSelection(design, bin_dir()).candidates
    host, _, call = connected.phase(tiles, adapter, dispatch, "shared")
    (_, source), = tiles
    assert host.count("ctx->io.write(") == 4
    assert source.count("virtual_dma_load_fp8") == 6
    assert call["dma_bytes_per_invocation"] == 2048 + 2 * (1024 + 128 + 64) + 2048
