"""Publish typed model regions and execute their real native driver on Penguin."""

import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys

import numpy as np
import pytest
from xdsl.dialects.builtin import ModuleOp, StringAttr, TensorType, bf16, f32, i8, i32
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import Block, Region

from atlas_mlir_native.authored_application import publish_application
from atlas_mlir_native.mixed import MixedProgram, _describe, digest
from atlas_mlir_native.mixed_authored import TypedSource
from atlas_mlir_native.source_ops import QKMatmulOp, QLinearOp, QuantizeActOp
from m2m.ir.text import module_to_text
from merlin.contracts import load_design
from merlin.verification.reference import storage_dtype

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "test"), str(ROOT / "tools")]
from penguin_model import execute
from profile_native_tile_reads import oracle
from rust_model import Application

pytestmark = pytest.mark.skipif(
    not all(os.environ.get(k) for k in ("ATLAS_RUST_NPU_MODEL", "ATLAS_OOT_BIN_DIR", "MERLIN_OOT_DESIGN")),
    reason="select Penguin and the native migration compiler",
)


def expected_for(values, linear):
    if linear:
        codes = np.where(values[0].astype(np.float32) == 2, 0x40, 0x38).astype(np.uint8)
        scaled = oracle(codes, values[1]) * np.exp2(values[2].reshape(-1)).astype(np.float32)
        scaled = scaled.astype(storage_dtype("bf16")).astype(np.float32)
        return (scaled + values[3].astype(np.float32)).astype(storage_dtype("bf16"))
    return np.stack([oracle(a, w) * np.exp2(s + t)
                     for a, w, s, t in zip(values[0], values[2], values[1], values[3], strict=True)]).astype(np.float32)


def fixture(path, linear, k, *, n=100, m=3, batch=2):
    metadata = {key: StringAttr(value) for key, value in
                dict(code_dtype="uint8", exponent_dtype="int32", weight_format="atlas_e4m3").items()}
    def literals(**values):
        return {**metadata, **{"m2m.literal." + key: StringAttr(json.dumps(value)) for key, value in values.items()}}

    if linear:
        types = [TensorType(bf16, (m, k)), TensorType(i8, (n, k)),
                 TensorType(i32, (n, 1)), TensorType(bf16, (n,))]
        block = Block(arg_types=types)
        q = QuantizeActOp.create(operands=[block.args[0]],
                                result_types=[TensorType(i8, (m, k)), TensorType(i32, ())],
                                attributes=literals(mode="static", reduce="tensor", rule="ref",
                                                    code_dtype="uint8", static_exp=0))
        op = QLinearOp.create(operands=[*q.results, *block.args[1:]], result_types=[TensorType(bf16, (m, n))],
                              attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
        block.add_ops([q, op])
        values = [np.ones((m, k), dtype=storage_dtype("bf16")),
                  np.full((n, k), 0x38, np.uint8),
                  (np.arange(n, dtype=np.int32) % 3 - 1).reshape(n, 1),
                  np.asarray(np.arange(n) % 2, dtype=storage_dtype("bf16"))]
        kinds = ["input", "constant", "constant", "constant"]
    else:
        types = [TensorType(i8, (batch, m, k)), TensorType(i32, (batch, 1, 1)),
                 TensorType(i8, (batch, n, k)), TensorType(i32, (batch, 1, 1))]
        block = Block(arg_types=types)
        op = QKMatmulOp.create(operands=block.args, result_types=[TensorType(f32, (batch, m, n))], attributes=metadata)
        block.add_op(op)
        values = [np.full((batch, m, k), 0x38, np.uint8), np.resize(np.array([-2, 1], np.int32), (batch, 1, 1)),
                  np.full((batch, n, k), 0xb8, np.uint8), np.resize(np.array([1, 0], np.int32), (batch, 1, 1))]
        kinds = ["input"] * 4
    if m == 31:
        # At this height the packed upper half overlaps its destination during expansion.
        values[0][..., 1::3, :] = 2 if linear else 0x40
        values[1 if linear else 2][..., 2::3, :] = 0xb8 if linear else 0x38
    block.add_op(ReturnOp(op.results[0]))
    module = ModuleOp([FuncOp.from_region("forward", types, [op.results[0].type], Region(block))])
    module.verify()
    path.write_text(module_to_text(module))
    bindings = [SimpleNamespace(name=f"x{i}", kind=kind) for i, kind in enumerate(kinds)]
    adapter = TypedSource(path, arguments=bindings, values=values)
    mixed = MixedProgram(adapter, _describe(adapter), digest(path))
    return mixed, values, expected_for(values, linear)


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("k", [33, 803])
@pytest.mark.parametrize("activation_dma,m,write_layout", [
    ("full", 3, None), ("live-rows", 3, None),
    ("live-rows-and-results", 3, None), ("live-rows-and-results", 31, None),
    ("full", 3, "packed-fp8"), ("full", 32, "packed-fp8"), ("live-rows-and-results", 31, "packed-fp8"),
    ("live-rows-and-results", 1, "packed-live-rows"), ("live-rows-and-results", 31, "packed-live-rows"),
])
def test_published_grouped_driver_preserves_outputs_parameters_and_layout(tmp_path, monkeypatch, linear, k, activation_dma, m, write_layout):
    check_publication(tmp_path, monkeypatch, linear, k, activation_dma, m, write_layout)


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("policy,forwarded", [("forward-reset", 1), ("forward-chain", 2)])
def test_private_seeds_stay_in_dram_through_the_next_start(tmp_path, monkeypatch, linear, policy, forwarded):
    monkeypatch.setenv("ATLAS_NATIVE_K_SEGMENTS", "uniform-26")
    monkeypatch.setenv("ATLAS_NATIVE_CONTINUATION_IO", policy)
    check_publication(tmp_path, monkeypatch, linear, 2048, "full", 32, "packed-fp8", forwarded=forwarded)


def check_publication(tmp_path, monkeypatch, linear, k, activation_dma, m, write_layout, forwarded=0):
    mixed, values, expected = fixture(tmp_path / "source.mlir", linear, k, m=m)
    monkeypatch.setenv("ATLAS_NATIVE_GROUPING", "bounded")
    monkeypatch.setenv("ATLAS_NATIVE_ACTIVATION_DMA", activation_dma)
    adjacent = write_layout is not None
    if adjacent:
        monkeypatch.setenv("ATLAS_NATIVE_INPUT_SLOTS", write_layout)
        monkeypatch.setenv("ATLAS_NATIVE_HOST_WRITES", "adjacent")
        monkeypatch.setenv("ATLAS_NATIVE_HOST_READS", "adjacent")
    appdir = tmp_path / "application"
    publish_application(mixed, load_design(os.environ["MERLIN_OOT_DESIGN"]), appdir,
                        clock=500_000_000, binaries=Path(os.environ["ATLAS_OOT_BIN_DIR"]), runtime=ROOT / "runtime")
    manifest = json.loads((appdir / "manifest.json").read_text())
    assert all(digest(appdir / name) == value for name, value in manifest["stage_artifacts"].items())
    deployment = json.loads((appdir / "deployment.json").read_text())
    (call,) = [c for c in deployment["calls"] if c["placement"] == "accelerator"]
    assert call["tile_grouping"]["groups"] == 4
    assert call["launches_per_invocation"] == (1 if linear else 2) * {33: 1, 803: 2, 2048: 3}[k]
    assert call["tile_grouping"].get("forward_first_seed", False) == bool(forwarded)
    if forwarded > 1:
        assert call["tile_grouping"]["forwarded_seed_edges"] == list(range(forwarded))
    plan = json.loads((appdir / "tiles/0/execution_plan.json").read_text())
    assert len(plan["output_addresses"]) == 4
    assert plan["input_payload_bytes"][0] == (1024 if activation_dma == "full" else m * 32)
    assert plan["output_bytes"] == (m * 64 if activation_dma == "live-rows-and-results" else 2048)
    from atlas_mlir.exactness.model_runtime import active_dram_prefix, output_ranges
    base = deployment["window"]["address"]
    extent = deployment["window_required_bytes"]
    assert len(output_ranges(plan, base, extent)) == 4
    active_dram_prefix(plan, base, extent)
    workspace = next(a for a in deployment["allocations"] if a["name"] == "workspace")
    assert workspace["address"] >= max(plan["output_addresses"]) + plan["output_bytes"]
    parameters = (appdir / "handoff/parameters.bin").read_bytes()
    assert deployment["parameters"]["sha256"] == sha256(parameters).hexdigest()

    # Exercise the published merlin_forward and every real region callback.
    # Supply native pointers in place of the board's fixed DDR bindings; the
    # published device ABI and program bytes are used without alteration.
    package = tmp_path / "native"
    combined = package / "combined"
    shutil.copytree(appdir / "handoff", combined)
    header = '#include "capsule_combined.h"\n'
    header += f'typedef struct {{ uint8_t workspace[{max(1, workspace["bytes"])}]; }} profile_context;\n'
    header += 'int profile_bind(profile_context *, atlas_host *, atlas_tile_memory_io, size_t);\n'
    header += 'int profile_run(profile_context *, const void *const *, void *const *);\n'
    (combined / "profile_combined.h").write_text(header)
    source = (combined / "capsule_combined.c").read_text() + '''
#include "profile_combined.h"
int profile_bind(profile_context *ctx, atlas_host *host, atlas_tile_memory_io io, size_t polls) {
  memset(ctx, 0xa5, sizeof(*ctx));
  return merlin_deployment_bind(host, io, polls);
}
int profile_run(profile_context *ctx, const void *const *inputs, void *const *outputs) {
  return merlin_forward(&driver, inputs, outputs, ctx->workspace, sizeof(ctx->workspace));
}
'''
    (combined / "profile_combined.c").write_text(source)
    memory_bytes = (extent + 4096 + 4095) // 4096 * 4096
    app = Application(package, "profile", tmp_path / "run", base=base, size=memory_bytes, executor=execute)
    args = [ctypes.create_string_buffer(v.tobytes()) for v in values]
    raw = ctypes.create_string_buffer(b"\xa5" * (expected.nbytes + 16))
    result = (ctypes.c_uint8 * expected.nbytes).from_buffer(raw, 8)
    app.invoke(args, [result])
    assert bytes(result) == expected.tobytes()
    if adjacent:
        # Four full BF16 results provide eight FP8 tiles of scratch. Compact
        # activations and seeds are individually separated by unowned bytes.
        compact = activation_dma == "live-rows-and-results"
        writes = 0
        for part in call["tile_grouping"]["segments"]:
            panels = part["panels"]
            if write_layout == "packed-live-rows":
                per_write = 8192 // (m * 32)
                writes += (panels + per_write - 1) // per_write + (4 * panels + 7) // 8
            else:
                writes += panels + (4 * panels + 7) // 8 if compact else (5 * panels + 7) // 8
            if part["seeded"]:
                writes += 4 if compact else 1
        assert app.upload_calls == (1 if linear else 2) * (writes - int(forwarded))
        assert app.upload_bytes == (1 if linear else 2) * (call["tile_grouping"]["dma_read_bytes_per_m_tile"] - 8192 * forwarded)
        if activation_dma == "full":
            segments = len(call["tile_grouping"]["segments"])
            # N=100 has three complete tiles and four columns in the final tile.
            per_matrix = segments if m == 32 else segments - 1 + 7
            assert app.download_calls == (1 if linear else 2) * (per_matrix - int(forwarded))
            assert app.download_bytes == (1 if linear else 2) * ((segments - 1 - int(forwarded)) * 8192 + 7 * m * 32)
    assert raw.raw[:8] == raw.raw[-9:-1] == b"\xa5" * 8
    assert len(app.stats) == call["launches_per_invocation"]
    if activation_dma == "live-rows-and-results":
        assert app.download_calls == call["launches_per_invocation"] * call["tile_grouping"]["groups"]
    assert sum(obs["dram_read_bytes"] for obs in app.stats) == (
        (1 if linear else 2) * call["tile_grouping"]["dma_read_bytes_per_m_tile"])
    assert (appdir / "handoff/parameters.bin").read_bytes() == parameters
    # A second call with mutated live input must recompute every group, rather
    # than reuse stale state. The unchanged expected output must fail equality.
    changed = values[0].copy()
    changed.reshape(-1, k)[0] = 2 if linear else 0x40
    args[0] = ctypes.create_string_buffer(changed.tobytes())
    app.invoke(args, [result])
    assert bytes(result) != expected.tobytes()
    wanted = expected_for([changed, *values[1:]], linear)
    assert bytes(result) == wanted.tobytes()
    assert raw.raw[:8] == raw.raw[-9:-1] == b"\xa5" * 8
    assert len(app.stats) == 2 * call["launches_per_invocation"]
