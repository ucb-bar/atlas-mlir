"""Publish typed model regions and check their generated native driver."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects.builtin import ModuleOp, StringAttr, TensorType, bf16, f32, i8, i32
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import Block, Region

from atlas_mlir_native.authored_application import publish_application
from atlas_mlir_native.mixed import MixedProgram, _describe, digest
from atlas_mlir_native.mixed_authored import TypedSource
from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane
from atlas_mlir_native.source_ops import QKMatmulOp, QLinearOp, QuantizeActOp
from m2m.ir.text import module_to_text
from merlin.contracts import load_design
from merlin.verification.reference import storage_dtype

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not all(os.environ.get(key) for key in ("ATLAS_MODEL_CHECKER_PYTHON", "ATLAS_CHECKER_QUALIFICATION",
                                           "ATLAS_NPU_MODEL_ROOT", "ATLAS_OOT_BIN_DIR", "MERLIN_OOT_DESIGN")),
    reason="requires the installed authored compiler and qualified Python model",
)


def oracle(lhs, rhs):
    def panels(matrix):
        return np.pad(matrix, ((0, 0), (0, (-matrix.shape[1]) % 32))).reshape(len(matrix), -1, 32).tolist()

    words = np.zeros((len(lhs), len(rhs)), np.uint32)
    for row, left in enumerate(panels(lhs)):
        for col, right in enumerate(panels(rhs)):
            word = 0
            for activation, weight in zip(left, right, strict=True):
                word = mxu1_cap448_lane(activation, weight, word)
            words[row, col] = word << 16
    return words.view(np.float32)


def expected_for(values, linear):
    if linear:
        activations = values[0].astype(np.float32)
        magnitudes = np.abs(activations)
        assert np.all((magnitudes == 1) | (magnitudes == 8))
        codes = np.where(magnitudes == 8, 0x50, 0x38)
        codes = (codes | np.where(activations < 0, 0x80, 0)).astype(np.uint8)
        scaled = oracle(codes, values[1]) * np.exp2(values[2].reshape(-1)).astype(np.float32)
        scaled = scaled.astype(storage_dtype("bf16")).astype(np.float32)
        return (scaled + values[3].astype(np.float32)).astype(storage_dtype("bf16"))
    return np.stack([oracle(a, w) * np.exp2(s + t)
                     for a, w, s, t in zip(values[0], values[2], values[1], values[3], strict=True)]).astype(np.float32)


def fixture(path, linear, k):
    metadata = {key: StringAttr(value) for key, value in
                dict(code_dtype="uint8", exponent_dtype="int32", weight_format="atlas_e4m3").items()}
    def literals(**values):
        return {**metadata, **{"m2m.literal." + key: StringAttr(json.dumps(value)) for key, value in values.items()}}

    m, n = 3, 100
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
        types = [TensorType(i8, (2, m, k)), TensorType(i32, (2, 1, 1)),
                 TensorType(i8, (2, n, k)), TensorType(i32, (2, 1, 1))]
        block = Block(arg_types=types)
        op = QKMatmulOp.create(operands=block.args, result_types=[TensorType(f32, (2, m, n))], attributes=metadata)
        block.add_op(op)
        values = [np.full((2, m, k), 0x38, np.uint8), np.array([-2, 1], np.int32).reshape(2, 1, 1),
                  np.full((2, n, k), 0xb8, np.uint8), np.array([1, 0], np.int32).reshape(2, 1, 1)]
        kinds = ["input"] * 4
    block.add_op(ReturnOp(op.results[0]))
    module = ModuleOp([FuncOp.from_region("forward", types, [op.results[0].type], Region(block))])
    module.verify()
    path.write_text(module_to_text(module))
    bindings = [SimpleNamespace(name=f"x{i}", kind=kind) for i, kind in enumerate(kinds)]
    # Keep the one-byte sign flip visible after BF16 rounding at long K.
    values[0].reshape(-1)[0] = 8 if linear else 0x50
    adapter = TypedSource(path, arguments=bindings, values=values)
    mixed = MixedProgram(adapter, _describe(adapter), digest(path))
    return mixed, values, expected_for(values, linear)


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("k", [33, 803])
def test_published_grouped_driver_preserves_outputs_parameters_and_layout(tmp_path, monkeypatch, linear, k):
    mixed, values, expected = fixture(tmp_path / "source.mlir", linear, k)
    monkeypatch.setenv("ATLAS_NATIVE_GROUPING", "bounded")
    bundle = tmp_path / "bundle"
    appdir = bundle / "application"
    publish_application(mixed, load_design(os.environ["MERLIN_OOT_DESIGN"]), appdir,
                        clock=500_000_000, binaries=Path(os.environ["ATLAS_OOT_BIN_DIR"]), runtime=ROOT / "runtime")
    manifest = json.loads((appdir / "manifest.json").read_text())
    assert all(digest(appdir / name) == value for name, value in manifest["stage_artifacts"].items())
    deployment = json.loads((appdir / "deployment.json").read_text())
    (call,) = [c for c in deployment["calls"] if c["placement"] == "accelerator"]
    assert call["tile_grouping"]["groups"] == 4
    assert call["launches_per_invocation"] == (1 if linear else 2) * (1 if k == 33 else 2)
    plan = json.loads((appdir / "tiles/0/execution_plan.json").read_text())
    assert len(plan["output_addresses"]) == 4
    from atlas_mlir.exactness.model_runtime import active_dram_prefix, output_ranges
    base = deployment["window"]["address"]
    extent = deployment["window_required_bytes"]
    assert len(output_ranges(plan, base, extent)) == 4
    active_dram_prefix(plan, base, extent)
    workspace = next(a for a in deployment["allocations"] if a["name"] == "workspace")
    assert workspace["address"] >= max(plan["output_addresses"]) + plan["output_bytes"]
    parameters = (appdir / "handoff/parameters.bin").read_bytes()
    assert deployment["parameters"]["sha256"] == sha256(parameters).hexdigest()

    # Materialize the fixture at its published input and parameter offsets, then
    # run the same checker and immutable-memory validation used by deployment.
    payload = bytearray(extent)
    for row, data in [*((row, values[row["index"]].tobytes()) for row in deployment["inputs"]),
                      (deployment["parameters"], parameters)]:
        offset = row["address"] - base
        assert len(data) == row["bytes"]
        payload[offset:offset + len(data)] = data
    (output,) = deployment["outputs"]
    sentinel = bytes([0xa5]) * 8
    guard_addresses = (output["address"] - len(sentinel), output["address"] + output["bytes"])
    guards = []
    for index, address in enumerate(guard_addresses, start=1):
        assert not any(address < row["address"] + row["bytes"]
                       and row["address"] < address + len(sentinel) for row in deployment["allocations"])
        offset = address - base
        payload[offset:offset + len(sentinel)] = sentinel
        guards.append(dict(id=f"guard-{index}", role="guard", index=index, address=address, bytes=len(sentinel)))
    # The test-only hash ranges observe the guard bytes without changing the driver or tile plans.
    deployment["hash_ranges"] = [output, *guards]
    (appdir / "deployment.json").write_text(json.dumps(deployment))
    (bundle / "window.bin").write_bytes(payload)
    reference = bundle / "reference"
    reference.mkdir()
    guard = np.frombuffer(sentinel, np.uint8)
    np.savez(reference / "expected.npz", output_0=expected, output_1=guard, output_2=guard)
    (reference / "reference.json").write_text(json.dumps({
        "evaluator_members": {"expected.npz": digest(reference / "expected.npz")},
    }))
    (bundle / "manifest.json").write_text(json.dumps({
        "scope": "authored grouped publication regression",
        "deployment": deployment,
        "window_sha256": sha256(payload).hexdigest(),
        "expected_hashes": [{"name": output["id"], "sha256": sha256(expected.tobytes()).hexdigest()}],
    }))
    receipt = tmp_path / "result.json"
    env = dict(os.environ, PYTHONPATH=os.environ["ATLAS_NPU_MODEL_ROOT"])
    subprocess.run([
        os.environ["ATLAS_MODEL_CHECKER_PYTHON"],
        str(ROOT / "python/atlas_mlir/exactness/check_model.py"),
        "--bundle", str(bundle), "--out", str(tmp_path / "execution"), "--receipt", str(receipt),
        "--atlas-root", str(ROOT), "--qualification", os.environ["ATLAS_CHECKER_QUALIFICATION"],
        "--flip-offset", "1" if linear else "0",
    ], env=env, check=True)
    result = json.loads(receipt.read_text())
    assert result["byte_flip"]["changed_byte_count"] == 1
    assert result["positive"]["result"] == "EXACT"
    assert np.any(expected != 0)
    assert result["negative"]["result"] == "MISMATCH"
    changed = values[0].copy()
    changed.view(np.uint8).reshape(-1)[1 if linear else 0] ^= 0x80
    wanted = expected_for([changed, *values[1:]], linear)
    assert result["negative"]["outputs"][0]["sha256"] == sha256(wanted.tobytes()).hexdigest()
    for case in ("positive", "negative"):
        assert result[case]["launch_count"] == call["launches_per_invocation"]
        assert result[case]["immutable_buffers_unchanged"]
        assert [row["sha256"] for row in result[case]["outputs"][1:]] == [sha256(sentinel).hexdigest()] * 2
    assert (appdir / "handoff/parameters.bin").read_bytes() == parameters
