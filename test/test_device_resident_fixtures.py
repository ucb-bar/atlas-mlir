"""Flow-slice fixtures execute on npu_model with a host<->device transfer census.

The staged route (every region boundary through host memory) is the bit-exact
reference for device-resident buffers: later routes must reproduce these output
digests and remove ``between_launches`` traffic.
"""

import json
import os
from pathlib import Path
from hashlib import sha256

import device_resident_fixtures as fixtures

ROOT = Path(__file__).resolve().parents[1]
import pytest

# Staged-route output SHA-256 for deterministic seed-0 inputs.
STAGED_OUTPUTS = {
    "quantized_linear": "693aff19b63be4bb8ed7e41803d0888d2daa892ee2407bb7faea2357abf64f56",
    "mlp": "5993e3a21f392c5ebf7e9a98761eb72dd2280eaec2a8bd65f4923a13a1111fb4",
    "norm": "2c726d4f59c9c3bd6399da98c220624d19b5b5e50111d85e732dda83cd80709e",
}

# Staged-route (write, read) bytes between launches for the same inputs.
STAGED_BETWEEN = {"quantized_linear": (221312, 99972), "mlp": (2796480, 702184), "norm": (496064, 205200)}

needs_model = pytest.mark.skipif(
    not (os.environ.get("ATLAS_OOT_BIN_DIR") and os.environ.get("NPU_MODEL_ROOT")
         and os.environ.get("ATLAS_RUN_NPU_MODEL") == "1"),
    reason="select native Atlas tools, NPU_MODEL_ROOT and ATLAS_RUN_NPU_MODEL=1")


@pytest.mark.parametrize("name", sorted(fixtures.FIXTURE_REGIONS))
def test_fixture_is_an_exact_flow_slice_with_its_policy(name):
    source, policy = fixtures.load(name)
    assert policy["schema"].startswith("atlas.diagnostic_application_precision.")
    assert source.outputs and all(source.node(key).effect == "pure" for key in source.outputs)
    assert {source.node(key).effect for key, _ in source.input_storages} == {"input"}


def plan_for(name, buffers=None):
    from atlas_mlir_native.application import AtlasApplicationAdapter
    from merlin.compile.application_plan import application_plan
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

    source, policy = fixtures.load(name)
    if buffers:
        policy = {**policy, "application_buffers": buffers}
    adapter = AtlasApplicationAdapter(policy, original_source_sha256=policy["source_sha256"])
    with codegen_options(CodegenOptions(io_memory_bytes=64 * 1024 * 1024)):
        return source, application_plan(source, adapter)


def tile_buffers(plan):
    from atlas_mlir_native.device_representation import tile_geometry

    return {row.buffer: tile_geometry(row.representation) for item in plan.selected
            for row in (*item.inputs, *item.outputs) if tile_geometry(row.representation)}


def test_tile_propagation_selects_only_adjacent_identity_tile_edges():
    from atlas_mlir_native.device_representation import HOST_BF16_TILES

    # bias add -> SiLU math (identity [50, 720] view on both sides).
    assert tile_buffers(plan_for("mlp", HOST_BF16_TILES)[1]) == {"op271r0": (50, 720)}
    # scale -> rsqrt math ([50, 1]) and normalized product -> weight multiply.
    # The squared input feeds a reduction (-0 canonicalization), so it stays dense.
    assert tile_buffers(plan_for("norm", HOST_BF16_TILES)[1]) == {"op348r0": (50, 1), "op352r0": (50, 720)}
    assert tile_buffers(plan_for("norm")[1]) == {}
    source, plan = plan_for("quantized_linear", HOST_BF16_TILES)
    assert tile_buffers(plan) == {} and not set(source.outputs) & set(tile_buffers(plan))


def test_unknown_application_buffer_policy_is_refused():
    from merlin.semantic_compiler.target_binding import NativeCompilationError

    with pytest.raises(NativeCompilationError, match="application buffer policy"):
        plan_for("mlp", "device-everything")


MODES = (None, "host-bf16-tiles-v1", "device-resident-v1")


def test_device_resident_plan_places_tiles_in_the_32_bit_arena():
    from atlas_mlir_native.device_representation import DEVICE_RESIDENT, arena_base, tile_ports_of
    from merlin.compile.semantic_regions import extract_semantic_region
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
    from merlin.xdsl_dialects.lowering.global_plan import DEVICE_DRAM

    source, plan = plan_for("norm", DEVICE_RESIDENT)
    resident = {row.buffer: dict(row.representation.attributes) for item in plan.selected
                for row in item.outputs if row.representation.placement == DEVICE_DRAM}
    assert set(resident) == {"op348r0", "op352r0"}
    with codegen_options(CodegenOptions(io_memory_bytes=64 * 1024 * 1024)):
        base = arena_base()
    spans = sorted((int(row["address"]), int(row["physical_bytes"])) for row in resident.values())
    # Publish page, one admission page per consumer operand, then disjoint 2048-aligned buffers.
    assert spans[0][0] == base + 3 * 2048
    assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:])) and spans[-1][0] + spans[-1][1] <= 1 << 32
    pure = [node.id for node in source.nodes if node.effect == "pure"]
    pages = []
    for item in plan.selected:
        region = extract_semantic_region(source, tuple(pure[i] for i in item.nodes))
        pages += [value[3] for value in tile_ports_of(item, region)[2].values()]
    assert sorted(pages) == [base + 2048, base + 4096]


def test_admission_ranges_never_admit_nonfinite_codes():
    from atlas_mlir_native.resident_boundary import finite_ranges
    from merlin.semantic_compiler.precision_values import FloatBoundarySpec

    assert finite_ranges(FloatBoundarySpec("any", "bf16", "encode")) == ((0, 0x7F7F), (0x8000, 0xFF7F))
    bounded = FloatBoundarySpec("b", "bf16", "encode", admitted_code_ranges=((0, 0), (8192, 24320)))
    assert finite_ranges(bounded) == ((0, 0), (8192, 24320))


@needs_model
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", sorted(fixtures.FIXTURE_REGIONS))
def test_route_executes_bit_identically_with_census(name, mode, tmp_path):
    from application_execution import compile_application, execute_application

    source, policy = fixtures.load(name)
    if mode:
        policy = {**policy, "application_buffers": mode}
    manifest = compile_application(source, policy, tmp_path / "app")
    inputs = fixtures.inputs_for(source, manifest["application_interface"])
    status, outputs, census, _ = execute_application(tmp_path / "app", source, inputs, tmp_path / "run")
    assert status == 0
    assert sha256(outputs[0].tobytes()).hexdigest() == STAGED_OUTPUTS[name]
    assert census["device_launches"] >= len([row for row in manifest["regions"] if row["placement"] == "accelerator"])
    between = census["phases"]["between_launches"]
    assert between["write_bytes"] > 0 and between["read_bytes"] > 0
    if mode == "device-resident-v1":
        # Resident tile buffers never cross host memory; only their status pages are read at the end.
        resident = sum(int(dict(row.representation.attributes)["physical_bytes"])
                       for item in plan_for(name, mode)[1].selected for row in item.outputs
                       if row.representation.placement == "device_dram")
        assert STAGED_BETWEEN[name][0] - between["write_bytes"] == resident
        assert STAGED_BETWEEN[name][1] - between["read_bytes"] == resident
    else:
        assert (between["write_bytes"], between["read_bytes"]) == STAGED_BETWEEN[name]


BYTE_VIEWS = {"byte_views": "byte-range-views-v1"}


def test_byte_view_policy_replaces_only_proven_layout_regions():
    from atlas_mlir_native.application import AtlasApplicationAdapter
    from merlin.compile.application_plan import application_plan
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
    from merlin.semantic_compiler.target_binding import NativeCompilationError

    source, policy = fixtures.load("norm")
    with pytest.raises(NativeCompilationError, match="byte view policy differs"):
        AtlasApplicationAdapter({**policy, "byte_views": "v0"}, original_source_sha256=policy["source_sha256"])
    adapter = AtlasApplicationAdapter({**policy, **BYTE_VIEWS, "application_buffers": "device-resident-v1"},
                                      original_source_sha256=policy["source_sha256"])
    assert (adapter.byte_views, adapter.application_buffers) == ("byte-range-views-v1", "device-resident-v1")
    with codegen_options(CodegenOptions(io_memory_bytes=64 * 1024 * 1024)):
        staged, viewed = plan_for("norm")[1], application_plan(source, adapter)
    changed = [(a, b) for a, b in zip(staged.selected, viewed.selected, strict=True) if a.placement != b.placement]
    assert [dict(a.metadata)["kind"] for a, _ in changed] == ["layout_device", "layout_device"]
    assert all((b.placement, dict(b.metadata)["byte_offset"]) == ("view", "0") for _, b in changed)


@needs_model
@pytest.mark.parametrize("mode", MODES)
def test_byte_views_drop_layout_launches_bit_identically(mode, tmp_path):
    from application_execution import compile_application, execute_application

    source, policy = fixtures.load("norm")
    policy = {**policy, **BYTE_VIEWS, **({"application_buffers": mode} if mode else {})}
    manifest = compile_application(source, policy, tmp_path / "app")
    views = [row for row in manifest["regions"] if row["placement"] == "view"]
    assert len(views) == 2 and not any(row["native_programs"] for row in views)
    inputs = fixtures.inputs_for(source, manifest["application_interface"])
    status, outputs, census, _ = execute_application(tmp_path / "app", source, inputs, tmp_path / "run")
    assert status == 0 and sha256(outputs[0].tobytes()).hexdigest() == STAGED_OUTPUTS["norm"]
    between = census["phases"]["between_launches"]
    staged = STAGED_BETWEEN["norm"]
    assert between["write_bytes"] < staged[0] and between["read_bytes"] < staged[1]


@needs_model
def test_raw_tile_admission_refuses_where_the_staged_route_refuses(tmp_path):
    """A linear output outside the SiLU domain is refused at the same region."""
    from application_execution import compile_application, execute_application

    results = []
    for mode in MODES:
        source, policy = fixtures.load("mlp")
        if mode:
            policy = {**policy, "application_buffers": mode}
        manifest = compile_application(source, policy, tmp_path / f"app-{mode}")
        inputs = fixtures.inputs_for(source, manifest["application_interface"], exponents={"arg802": -4})
        status, outputs, census, _ = execute_application(tmp_path / f"app-{mode}", source, inputs,
                                                         tmp_path / f"run-{mode}")
        results.append((status, census["completed_regions"], census["device_launches"]))
        # Refusal is atomic: no application result is published.
        assert status and (outputs[0] == 0xA5).all()  # the harness pre-fills 0xA5
    assert results[0] == results[1] and results[0][0] != 0
    # Host routes refuse at the SiLU math region, after the bias add that produced T.
    assert results[0][1] == 4
    # The resident route admits on device, finishes, then refuses publication.
    assert results[2][0] == results[0][0] and results[2][1] == len(manifest["regions"])


def placed_quantized_plan(declared):
    from atlas_mlir_native.application import AtlasApplicationAdapter
    from merlin.compile.application_plan import application_plan
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

    source, policy = fixtures.load("quantized_linear")
    adapter = AtlasApplicationAdapter({**policy, "device_parameters": "fp8-weights-at-bind-v1"},
                                      original_source_sha256=policy["source_sha256"])
    adapter.declare_application_parameters(declared(source))
    with codegen_options(CodegenOptions(io_memory_bytes=64 * 1024 * 1024)):
        return source, adapter, application_plan(source, adapter)


def quantized_operands(source, item):
    from atlas_mlir_native.already_quantized import prepare_source
    from merlin.compile.semantic_regions import extract_semantic_region

    pure = [node.id for node in source.nodes if node.effect == "pure"]
    plan = prepare_source(extract_semantic_region(source, tuple(pure[i] for i in item.nodes)))
    return plan.operand_ids[1], plan.exponent_ids[1]


def test_device_parameters_place_only_declared_rhs_operands_in_the_parameter_arena():
    from atlas_mlir_native.device_memory import EMBEDDING_BASE, PARAMETER_BASE, region_device_parameters

    def rhs_inputs(source):
        _, _, plan = placed_quantized_plan(lambda source: ())
        item = next(i for i in plan.selected if dict(i.metadata)["kind"] == "already_quantized")
        return quantized_operands(source, item)

    source, _, plan = placed_quantized_plan(lambda source: ())
    assert not any(region_device_parameters(item) for item in plan.selected)  # nothing declared
    source, _, plan = placed_quantized_plan(lambda source: rhs_inputs(source)[:1])
    assert not any(region_device_parameters(item) for item in plan.selected)  # exponent not a parameter
    source, _, plan = placed_quantized_plan(rhs_inputs)
    placed = [region_device_parameters(item) for item in plan.selected if region_device_parameters(item)]
    assert len(placed) == 1
    rhs, exponent = placed[0]["rhs"], placed[0]["rhs_exponent"]
    assert PARAMETER_BASE <= rhs < exponent < EMBEDDING_BASE and rhs % 2048 == exponent % 2048 == 0


@pytest.mark.skipif(not os.environ.get("ATLAS_OOT_BIN_DIR"), reason="select native Atlas tools")
def test_resident_rhs_compiles_at_its_arena_addresses_and_uploads_once(tmp_path):
    from atlas_mlir_native.device_memory import region_device_parameters
    from merlin.compile.semantic_regions import outline_semantic_regions
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
    from merlin.semantic_compiler.search import SearchLimits
    from test_looped_mnk import build_snapshot

    def rhs_inputs(source):
        _, _, plan = placed_quantized_plan(lambda source: ())
        return quantized_operands(source, next(i for i in plan.selected
                                               if dict(i.metadata)["kind"] == "already_quantized"))

    source, adapter, plan = placed_quantized_plan(rhs_inputs)
    outlined = outline_semantic_regions(source, entry="app", plan=plan)
    selected = {item.id: item for item in plan.selected}
    index, (key, region) = next((i, row) for i, row in enumerate(outlined.regions)
                                if region_device_parameters(selected[row[0]]))
    placement = region_device_parameters(selected[key])
    with codegen_options(CodegenOptions(io_memory_bytes=64 * 1024 * 1024)):
        snapshot = build_snapshot(tmp_path / "snapshot")
        adapter.compile_region(snapshot, region, selected[key], "region_000", tmp_path, ROOT, SearchLimits())
        exported = adapter.export_region(region, selected[key], "region_000", tmp_path, ROOT)
    execution = json.loads((tmp_path / "region_000" / "execution_plan.json").read_text())
    assert execution["input_addresses"][1] == placement["rhs"]
    assert execution["exponent_addresses"][1] == placement["rhs_exponent"]
    assert execution["output_addresses"][0] < placement["rhs"]  # window keeps LHS, output and status only
    resident = exported.description["resident_parameters"]
    assert resident["arguments"] == list(rhs_inputs(source))
    code = b"".join(exported.files.values()).decode(errors="replace")
    dispatch = code[code.index("int region_000_source_dispatch(void *context"):]
    upload = code[code.index("int region_000_bind_resident_parameters(void *context"):]
    for address in (placement["rhs"], placement["rhs_exponent"]):
        assert f"io.write(region->io.context,{address}u" not in dispatch
        assert f"io.write(region->io.context,{address}u" in upload
        assert f"{{{address}u," in dispatch  # still declared as a device-read buffer


def test_device_memory_map_lists_shared_placements_once_and_refuses_overlap():
    from atlas_mlir_native.device_memory import EMBEDDING_BASE, PARAMETER_BASE, memory_map

    def rows(*ranges, nodes=("w", "e")):
        return [{"description": {"resident_parameters": {"ranges": [list(r) for r in ranges],
                                                         "arguments": list(nodes)}}}]

    shared = rows((PARAMETER_BASE, 4096), (PARAMETER_BASE + 4096, 2048)) * 2
    record = memory_map(shared)
    assert record["parameter_bytes"] == 6144 and len(record["parameter_placements"]) == 2
    roles = [row["role"] for row in record["fixed_ranges"]]
    assert roles == ["region_io_window", "activation_arena", "parameter_arena", "reserved_prefix_embedding_table"]
    for bad, message in (
        (rows((PARAMETER_BASE, 8192), (PARAMETER_BASE + 4096, 2048)), "overlap"),
        (rows((PARAMETER_BASE - 2048, 2048), (PARAMETER_BASE, 2048)), "leaves the parameter arena"),
        (rows((EMBEDDING_BASE - 2048, 4096), (PARAMETER_BASE, 2048)), "leaves the parameter arena"),
        (rows((PARAMETER_BASE, 2048), (PARAMETER_BASE + 2048, 2048)) + rows(
            (PARAMETER_BASE, 2048), (PARAMETER_BASE + 2048, 2048), nodes=("x", "e")), "share one device placement"),
    ):
        with pytest.raises(ValueError, match=message):
            memory_map(bad)


def test_bind_resident_inputs_must_be_whole_dense_parameters_in_reserved_ranges():
    from atlas_mlir_native.device_memory import EMBEDDING_BASE, PARAMETER_BASE, check_bind_resident_inputs

    parameters = {"ports": [{"node_id": "arg51", "nbytes": 189_235_200}, {"node_id": "arg7", "nbytes": 4096}]}
    check_bind_resident_inputs([("arg51", EMBEDDING_BASE, 189_235_200, "dense")], parameters)
    check_bind_resident_inputs([("arg7", PARAMETER_BASE, 4096, "dense")], parameters)
    for rows in (
        [("arg51", EMBEDDING_BASE, 1024, "dense")],  # partial payload
        [("arg51", EMBEDDING_BASE, 189_235_200, "fp8")],  # re-encoded
        [("arg9", PARAMETER_BASE, 4096, "dense")],  # not a bound parameter
        [("arg7", 0x94000000, 4096, "dense")],  # activation arena
        [("arg7", EMBEDDING_BASE - 2048, 4096, "dense")],  # straddles the reservation
        [("arg7", PARAMETER_BASE, 4096, "dense"), ("arg7", PARAMETER_BASE + 4096, 4096, "dense")],  # two homes
    ):
        with pytest.raises(ValueError):
            check_bind_resident_inputs(rows, parameters)
    with pytest.raises(ValueError):
        check_bind_resident_inputs([("arg7", PARAMETER_BASE, 4096, "dense")], None)


def test_device_memory_map_admits_only_the_qualified_target_device_range():
    from atlas_mlir_native import device_memory

    record = device_memory.memory_map([])
    assert record["admission"]["device_range"] == [0x80000000, 0x80000000]
    assert record["admission"]["host_ranges"] == [[0x80000000, 0x10000000], [0x100000000, 0x80000000]]
    end = max(row["address"] + row["bytes"] for row in record["fixed_ranges"])
    assert end <= 1 << 32 and min(row["address"] for row in record["fixed_ranges"]) >= 0x90000000
    original = device_memory.EMBEDDING_BYTES
    try:
        device_memory.EMBEDDING_BYTES = (1 << 32) - device_memory.EMBEDDING_BASE + 2048  # crosses 4 GiB
        with pytest.raises(ValueError, match="admitted target DRAM"):
            device_memory.memory_map([])
    finally:
        device_memory.EMBEDDING_BYTES = original


@needs_model
def test_session_inputs_upload_quantized_rhs_once_and_stay_bit_identical(tmp_path):
    """Session RHS operands are written by bind_session, never between launches."""
    from application_execution import compile_application, execute_application

    _, _, plan = placed_quantized_plan(lambda source: ())
    source, policy = fixtures.load("quantized_linear")
    item = next(i for i in plan.selected if dict(i.metadata)["kind"] == "already_quantized")
    session = list(quantized_operands(source, item))
    policy = {**policy, "device_parameters": "fp8-weights-at-bind-v1", "session_inputs": session}
    manifest = compile_application(source, policy, tmp_path / "app")
    binding = manifest["application_interface"]["platform_binding"]
    assert binding["session_inputs"] == sorted(session) and binding["bind_session"] == "app_bind_session"
    inputs = fixtures.inputs_for(source, manifest["application_interface"])
    status, outputs, census, _ = execute_application(tmp_path / "app", source, inputs, tmp_path / "run")
    assert status == 0 and sha256(outputs[0].tobytes()).hexdigest() == STAGED_OUTPUTS["quantized_linear"]
    between = census["phases"]["between_launches"]["write_bytes"]
    placed = sum(size for _, size in next(row["description"]["resident_parameters"]["ranges"]
                                          for row in manifest["regions"]
                                          if "resident_parameters" in row["description"]))
    assert STAGED_BETWEEN["quantized_linear"][0] - between == placed
    assert census["phases"]["before_first_launch"]["write_bytes"] >= placed


def session_concat():
    """A per-step concat whose first operand is a session-invariant input (flow KV frontier shape class)."""
    from atlas_mlir_native.binding import TARGET_IDENTITY
    from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

    source, policy = fixtures.load("norm")
    f32 = next(node.type for node in source.nodes if node.effect == "input" and node.type.dtype == "f32")
    def tensor(*shape):
        return TensorType(shape, "f32", f32.numerical_policy)
    request = KernelRequest(
        (SemanticNode("frontier", "input", (), tensor(1, 113, 64), effect="input"),
         SemanticNode("suffix", "input", (), tensor(1, 50, 64), effect="input"),
         SemanticNode("kv", "concat", ("frontier", "suffix"), tensor(1, 163, 64), attrs=(("axis", 1),))),
        ("kv",), ("external",), (("frontier", "external"), ("suffix", "external")), TARGET_IDENTITY,
        lowering_policy="diagnostic")
    return request, policy


@needs_model
def test_session_layout_operand_is_read_in_place_and_bit_identical(tmp_path):
    import numpy as np
    from application_execution import compile_application, execute_application

    source, policy = session_concat()
    staged = compile_application(source, policy, tmp_path / "staged")
    assert [row["description"]["kind"] for row in staged["regions"]] == ["layout_device"]
    rng = np.random.default_rng(0)
    inputs = [rng.standard_normal((1, 113, 64), dtype=np.float32), rng.standard_normal((1, 50, 64), dtype=np.float32)]
    _, reference, base, _ = execute_application(tmp_path / "staged", source, inputs, tmp_path / "staged-run")
    resident = compile_application(source, {**policy, "device_parameters": "fp8-weights-at-bind-v1",
                                            "session_inputs": ["frontier"]}, tmp_path / "resident")
    row = resident["regions"][0]["description"]["session_resident_inputs"]
    assert [(item["node"], item["bytes"]) for item in row] == [("frontier", 113 * 64 * 4)]
    code = "".join(path.read_text() for path in (tmp_path / "resident" / "c-package" / "combined").glob("*.c"))
    address = row[0]["address"]
    assert f"region->io.write(region->io.context,{address}ULL" not in code  # never written by a launch
    assert f"ctx->io.write(ctx->io.context,{address}u,inputs[0]" in code  # once, by bind_session
    status, outputs, census, _ = execute_application(tmp_path / "resident", source, inputs, tmp_path / "run")
    assert status == 0 and outputs[0].tobytes() == reference[0].tobytes() == np.concatenate(inputs, 1).tobytes()
    moved = base["phases"]["before_first_launch"]["write_bytes"] - census["phases"]["before_first_launch"]["write_bytes"]
    # The frontier is written by bind_session (still before the first launch) and never by the launch itself.
    assert moved == 0 and census["device_launches"] == base["device_launches"] == 1
