"""Check real saved exports at the typed capture and placement boundaries."""

import json
import os
import operator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from atlas_m2m_adapter.adapter import _authored_operand_source
from atlas_mlir_native.authored_capture import (
    _affine_view_sites, _concat_sites, _host_orders, _live_export_nodes, _norm_literals, _permutation_sites,
    _finite_softmax_sites, _staged_source_sites, capture_authored,
)
from atlas_mlir_native.mixed import compile_mixed, load_mixed
from atlas_mlir_native.mixed_authored import AuthoredSource, staged_match
from atlas_mlir_native.model_import import decompositions
from atlas_mlir_native.reference_eval.source_io import (
    AVX512_BF16_MATVEC, CAPTURED_F32_MATMUL, CAPTURED_F32_MEAN, DEFAULT_X86_F32_MEAN,
    digest, export_capture_rules,
)
from atlas_mlir_native.source_ops import Atlas
from merlin.contracts import load_design
from merlin.compiler.frontend import open_bundle
from merlin.verification.numerical import load_arguments
from m2m import convert
from m2m.ir import cpu_reduction
from m2m.ir.text import parse_module
from xdsl.dialects.arith import AddfOp, ConstantOp, MulfOp, SubfOp
from xdsl.dialects.builtin import DenseArrayBase, FloatAttr, ModuleOp, StringAttr, f32, i64
from xdsl.dialects.tensor import ExtractOp


def _layout_selection(proof):
    from atlas_mlir_native.authored_application import _layout_phase

    def allows(phase, *args, **kwargs):
        return phase is not _layout_phase or proof(*args)

    return SimpleNamespace(allows=allows, onchip=False, excluded=set(), optional={})


def test_power_literal_qualifies_only_bf16_rows():
    class Powers(torch.nn.Module):
        def forward(self, wide, narrow):
            return wide.pow(2), narrow.pow(2)

    result = convert(Powers(), (torch.ones(16), torch.ones(16, dtype=torch.bfloat16)),
                     decompositions=decompositions())
    result.module.verify()
    marked, = (op for op in result.module.walk() if "m2m.literal.exponent" in op.attributes)
    assert str(marked.results[0].type.element_type) == "bf16"
    assert marked.attributes["m2m.literal.exponent"] == StringAttr("2")


@pytest.mark.parametrize(("dtype", "shape", "axes"), [
    (torch.bfloat16, (2, 2, 16), (0, 1)),
    (torch.uint8, (2, 32, 32), (1, 2)),
])
def test_authored_transpose_binds_imported_source_edges_and_axes(tmp_path, dtype, shape, axes):
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text

    class Swap(torch.nn.Module):
        def forward(self, x, other):
            return x.transpose(*(axis - len(shape) for axis in axes)), other

    inputs = (torch.ones(shape, dtype=dtype), torch.zeros(shape, dtype=dtype))
    saved = torch.export.export(Swap(), inputs)
    sites = _permutation_sites(_live_export_nodes(saved))
    site, = sites
    source_results = ((site, 0), (sites[site]["operand"], 0))
    module = _convert_exported_program(saved, inputs, conv_lowering=None, decompositions=decompositions(),
                                       source_results=source_results).module
    path = tmp_path / "program.mlir"
    receipt = {"atlas": {"calls": [], "permutation_sites": sites}}

    def placements(candidate, proof=lambda *_: True):
        path.write_text(module_to_text(candidate))
        program = AuthoredSource(path, arguments=(), values=(), receipt=receipt, image_selection=_layout_selection(proof))
        return [command["op"] for command in program.commands if command["target"] == "device"]

    assert placements(module) == ["aten.permute.default"]
    assert placements(module, proof=lambda *_: None) == []
    for edit in ("axes", "operand"):
        changed = module.clone()
        op, = (op for op in changed.walk() if op.name == "linalg.transpose")
        if edit == "axes":
            op.properties["permutation"] = DenseArrayBase.from_list(i64, [0, 1, 2])
        else:
            op.operands[0] = op.parent.args[1]
        changed.verify()
        assert placements(changed) == []


def test_authored_dead_transpose_chain_stays_out_of_placement(tmp_path):
    class DeadSwaps(torch.nn.Module):
        def forward(self, x, y):
            x.transpose(0, 1).transpose(1, 2).relu()
            return y.relu()

    inputs = (torch.ones((2, 3, 4, 16), dtype=torch.bfloat16), torch.ones(16, dtype=torch.bfloat16))
    saved = torch.export.export(DeadSwaps(), inputs)
    sites = _permutation_sites(saved.graph.nodes)
    assert len(sites) == 2
    assert _permutation_sites(_live_export_nodes(saved)) == {}
    source_results = {(name, 0) for site, binding in sites.items() for name in (site, binding["operand"])}
    _assert_dead_layouts_stay_host(tmp_path, saved, inputs, source_results, {"permutation_sites": sites})


def _assert_dead_layouts_stay_host(tmp_path, saved, inputs, source_results, sites):
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text

    # Emulate an older capture that retained the dead layout source bindings.
    module = _convert_exported_program(saved, inputs, conv_lowering=None, decompositions=decompositions(),
                                       source_results=tuple(sorted(source_results))).module
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(module))
    program = AuthoredSource(path, arguments=(), values=(), receipt={"atlas": {"calls": [], **sites}},
                             image_selection=_layout_selection(lambda *_: pytest.fail("a dead layout reached proof")))
    assert [command["op"] for command in program.commands if command["target"] == "device"] == ["aten.relu.default"]


def test_authored_concat_binds_ordered_typed_operands(tmp_path):
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text

    class Join(torch.nn.Module):
        def forward(self, x, y):
            return torch.cat((x, y), dim=-1)

    inputs = (torch.zeros((2, 16), dtype=torch.bfloat16), torch.ones((2, 16), dtype=torch.bfloat16))
    saved = torch.export.export(Join(), inputs)
    sites = _concat_sites(_live_export_nodes(saved))
    (site, binding), = sites.items()
    source_results = tuple((name, 0) for name in (site, *binding["operands"]))
    module = _convert_exported_program(saved, inputs, conv_lowering=None, decompositions=decompositions(),
                                       source_results=source_results).module
    path = tmp_path / "program.mlir"
    receipt = {"atlas": {"calls": [], "concat_sites": sites}}

    def placements(candidate):
        path.write_text(module_to_text(candidate))
        program = AuthoredSource(path, arguments=(), values=(), receipt=receipt, image_selection=_layout_selection(lambda *_: True))
        return [command["op"] for command in program.commands if command["target"] == "device"]

    assert placements(module) == ["aten.cat.default"]
    op, = (op for op in module.walk() if op.name == "tensor.concat")
    op.operands = tuple(reversed(op.operands))
    module.verify()
    assert placements(module) == []


def test_authored_dead_concat_chain_stays_out_of_placement(tmp_path):
    class DeadConcats(torch.nn.Module):
        def forward(self, x, y, z):
            torch.cat((torch.cat((x, y), dim=-1), x), dim=-1)
            return z.relu()

    inputs = tuple(torch.ones((2, 16), dtype=torch.bfloat16) for _ in range(3))
    saved = torch.export.export(DeadConcats(), inputs)
    sites = _concat_sites(saved.graph.nodes)
    assert len(sites) == 2
    assert _concat_sites(_live_export_nodes(saved)) == {}
    source_results = {(name, 0) for site, binding in sites.items() for name in (site, *binding["operands"])}
    _assert_dead_layouts_stay_host(tmp_path, saved, inputs, source_results, {"concat_sites": sites})


def test_repeated_concat_uses_one_input_port(tmp_path):
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text

    class Join(torch.nn.Module):
        def forward(self, x):
            return torch.cat((x, x), dim=-1)

    inputs = (torch.zeros((2, 8), dtype=torch.float32),)
    saved = torch.export.export(Join(), inputs)
    sites = _concat_sites(_live_export_nodes(saved))
    (site, binding), = sites.items()
    (operand,) = set(binding["operands"])
    module = _convert_exported_program(saved, inputs, conv_lowering=None, decompositions=decompositions(),
                                       source_results=((site, 0), (operand, 0))).module
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(module))
    source = AuthoredSource(path, arguments=(), values=(), receipt={"atlas": {"calls": [], "concat_sites": sites}},
                            image_selection=_layout_selection(lambda *_: True))
    (op,) = source.layouts
    assert source.layout_inputs[op] == (op.operands[0],)
    (_, _, segments), parts = source.layouts[op]
    assert parts == 1
    assert [segment["input"] for segment in segments] == [0, 0]
    assert [segment["output_offset"] for segment in segments] == [0, 32]


def test_affine_prefix_view_materializes_through_the_layout_gate(tmp_path):
    from m2m.api import _convert_exported_program
    from m2m.ir.text import module_to_text

    class Prefix(torch.nn.Module):
        def forward(self, x):
            return x[..., :177].unsqueeze(1)

    inputs = (torch.zeros((1, 50, 227), dtype=torch.bfloat16),)
    saved = torch.export.export(Prefix(), inputs)
    sites = _affine_view_sites(_live_export_nodes(saved), {})
    assert set(sites) == {"slice_1", "unsqueeze"}
    source_results = {(name, 0) for site, binding in sites.items() for name in (site, binding["operand"])}
    module = _convert_exported_program(saved, inputs, conv_lowering=None, decompositions=decompositions(),
                                       source_results=tuple(sorted(source_results))).module
    path = tmp_path / "program.mlir"
    path.write_text(module_to_text(module))

    def compile_with_gate(proved):
        return AuthoredSource(path, arguments=(), values=(), receipt={"atlas": {"calls": [], "affine_view_sites": sites}},
                              image_selection=_layout_selection(lambda *_: proved))

    refused = compile_with_gate(False)
    assert not refused.layouts
    assert all(command["target"] == "host" for command in refused.commands)

    selected = compile_with_gate(True)
    (command,) = [command for command in selected.commands if command["target"] == "device"]
    assert command["op"] == "aten.unsqueeze.default"
    (_, claim, segments), parts = selected.layouts[selected.nodes[command["key"]]]
    assert parts == 1 and claim["source_families"] == {"slice_1": "materialize_slice"}
    assert [segment["counts"] for segment in segments] == [[3], [1]]
    assert [segment["rows"] for segment in segments] == [16, 2]


@pytest.mark.parametrize("precision", [None, "chip_bf16"])
@pytest.mark.parametrize("source_dtype, result_dtype", [
    (torch.float32, torch.float32), (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.float32), (torch.bfloat16, torch.bfloat16),
])
def test_staged_softmax_requires_bf16_boundaries(tmp_path, precision, source_dtype, result_dtype):
    class Softmax(torch.nn.Module):
        def forward(self, x):
            return x.softmax(-1) if source_dtype == result_dtype else x.softmax(-1, dtype=result_dtype)

    inputs = (torch.ones((2, 4, 16), dtype=source_dtype),)
    path = tmp_path / "softmax.pt2"
    torch.export.save(torch.export.export(Softmax(), inputs), path)
    saved = torch.export.load(path)
    sites = _staged_source_sites(saved, finite_softmax=_finite_softmax_sites(saved, inputs))
    module = convert(saved, inputs, decompositions=decompositions(precision)).module
    module.verify()
    admitted = [match[0].name for op in module.walk() if (match := staged_match(op, precision, {}, sites))]
    assert admitted == (["softmax"] if precision and source_dtype == result_dtype == torch.bfloat16 else [])


def test_staged_rmsnorm_admits_bf16_boundaries_with_f32_intermediates():
    class RMSNorm(torch.nn.Module):
        def forward(self, x, weight):
            return torch.nn.functional.rms_norm(x, (16,), weight, 1e-5)

    inputs = (torch.ones((2, 4, 16), dtype=torch.bfloat16), torch.ones(16, dtype=torch.bfloat16))
    saved = torch.export.export(RMSNorm(), inputs)
    precision = "chip_bf16"
    module = convert(saved, inputs, decompositions=decompositions(precision)).module
    module.verify()
    literals = _norm_literals(saved)
    sites = _staged_source_sites(saved, finite_softmax=_finite_softmax_sites(saved, inputs))
    row, members, _, _, _ = next(match for op in module.walk() if (match := staged_match(op, precision, literals, sites)))
    assert row.name == "rms_norm"
    assert any(getattr(typ, "element_type", None) == f32 for op in members for typ in op.result_types)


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


@pytest.mark.parametrize("target", ["aten.mean.dim", "aten.mm.default", "aten.matmul.default", "aten.bmm.default"])
def test_capture_refuses_missing_source_site_for_host_order(target):
    op = ConstantOp(FloatAttr(0.0, f32))
    op.attributes["prov.aten"] = StringAttr(target)
    with pytest.raises(ValueError, match=f"ambiguous source site for captured {target} order"):
        _host_orders(ModuleOp([op]))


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


def test_capture_refuses_bf16_mean_with_bf16_accumulation():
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
    from atlas_mlir.torchao import activate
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


def test_load_capture_without_quantizer_reference_sites(tmp_path):
    root = capture_authored(_authored_fixture(tmp_path), tmp_path / "authored")
    binding_path = root.parent / "source.json"
    binding = json.loads(binding_path.read_text())
    assert binding["schema"] == "atlas.authored_capture.v1"
    assert binding["adapter"]["atlas"].pop("quantizer_reference_sites")
    binding_path.write_text(json.dumps(binding))
    mixed = tmp_path / "mixed"
    compile_mixed(root, mixed, design=load_design(Path(os.environ["MERLIN_OOT_DESIGN"])),
                  program="forward", authored=True, policy_sha=binding["adapter"]["policy_sha256"])
    assert load_mixed(root, mixed).adapter.quantizer_reference_sites == {}


def test_typed_capture_refuses_rebound_weight(tmp_path):
    root = capture_authored(_authored_fixture(tmp_path), tmp_path / "authored")
    binding = json.loads((root.parent / "source.json").read_text())["adapter"]
    mixed = tmp_path / "mixed"
    linked = compile_mixed(root, mixed, design=load_design(Path(os.environ["MERLIN_OOT_DESIGN"])),
                           program="forward", authored=True, policy_sha=binding["policy_sha256"])
    program = open_bundle(root, dialects=(Atlas,)).program("forward")
    changed = [replace(arg, target="linear.weight_codes") if arg.target == "linear.bias" else arg
               for arg in program.arguments]
    with pytest.raises(ValueError, match="authenticated argument"):
        AuthoredSource(mixed / "program.mlir", arguments=changed, values=load_arguments(program), receipt=binding,
                       image_selection=linked.adapter.image_selection)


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


@pytest.mark.parametrize("family,limit", [("softmax", 1024), ("rms_norm", 2048)])
@pytest.mark.parametrize("extra,dtype", [(0, torch.bfloat16), (1, torch.bfloat16), (0, torch.float32)])
def test_staged_reduction_boundaries(family, limit, extra, dtype):
    class Reduction(torch.nn.Module):
        def forward(self, x):
            if family == "softmax":
                return x.softmax(-1)
            return torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=1e-5)

    inputs = (torch.ones((2, limit + extra), dtype=dtype),)
    saved = torch.export.export(Reduction(), inputs)
    precision = "chip_bf16"
    module = convert(saved, inputs, decompositions=decompositions(precision)).module
    module.verify()
    literals = _norm_literals(saved)
    sites = _staged_source_sites(saved, finite_softmax=_finite_softmax_sites(saved, inputs))
    matches = [m[0].name for op in module.walk() if (m := staged_match(op, precision, literals, sites))]
    assert matches == ([family] if extra == 0 and dtype == torch.bfloat16 else [])
