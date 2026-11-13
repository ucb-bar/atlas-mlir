"""Flow-slice fixtures execute on npu_model with a host<->device transfer census.

The staged route (every region boundary through host memory) is the bit-exact
reference for device-resident buffers: later routes must reproduce these output
digests and remove ``between_launches`` traffic.
"""

import os
from hashlib import sha256

import device_resident_fixtures as fixtures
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
