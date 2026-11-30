"""Whole-operator ABI, reduction continuity and qualification on the physical instruction model."""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from atlas_mlir_native.model_executor import ModelExecutor
from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane

REQUIRED = ("MERLIN_OOT_DESIGN", "NPU_MODEL_ROOT", "NPU_PYTHON", "ATLAS_CHECKER_QUALIFICATION")
pytestmark = pytest.mark.skipif(
    not all(os.environ.get(k) for k in REQUIRED),
    reason="supply the Atlas design, functional model and numerical qualification",
)


@pytest.fixture(scope="module")
def executor(tmp_path_factory):
    runtime = ModelExecutor(os.environ["MERLIN_OOT_DESIGN"], tmp_path_factory.mktemp("images"))
    yield runtime
    runtime.close()


def expected(a, w):
    k = a.shape[1]
    pad = (-k) % 32
    left, right = [np.pad(x.numpy(), ((0, 0), (0, pad))).reshape(len(x), -1, 32).tolist() for x in (a, w)]
    words = np.empty((len(a), len(w)), np.uint16)
    for m, acts in enumerate(left):
        for n, weights in enumerate(right):
            word = 0
            for x, y in zip(acts, weights, strict=True):
                word = mxu1_cap448_lane(x, y, word)
            words[m, n] = word
    return words


@pytest.mark.parametrize(("m", "n", "k", "segments"), [(33, 35, 45, [2]), (3, 5, 2051, [64, 1])])
def test_compiled_image_matches_independent_scalar_lanes(executor, m, n, k, segments, monkeypatch):
    monkeypatch.setenv("ATLAS_MODEL_BATCH", "3")
    # Different signed FP8 values, physical W[N,K], partial M/N/K and an all-zero lane.
    codes = np.array([0, 0x20, 0x38, 0x40, 0xB0, 0xB8, 0xC0], np.uint8)
    rng = np.random.default_rng(1289)
    a, w = (torch.from_numpy(rng.choice(codes, (rows, k))) for rows in (m, n))
    a[-1].zero_()
    if len(segments) > 1:
        # The last panel contributes zero to this row. Its nonzero prior BF16 state must survive.
        a[0, 2048:].zero_()
    want = expected(a, w)
    got = executor.contract(a, w).view(torch.uint16).numpy()
    np.testing.assert_array_equal(got, want, strict=True)
    call = executor.receipt()["calls"][-1]
    assert call["operand_sha256"] == [sha256(x.numpy().tobytes()).hexdigest() for x in (a, w)]
    assert call["output_sha256"] == sha256(want.tobytes()).hexdigest()
    assert (
        call["qualification_sha256"]
        == sha256(
            (Path(os.environ["ATLAS_CHECKER_QUALIFICATION"]) / "qualification.json").read_bytes()
        ).hexdigest()
    )
    launches = ((m + 31) // 32) * ((n + 31) // 32)
    assert call["k32_instructions"] == launches * sum(segments)
    for idx, (path, record, panels) in enumerate(
        zip(call["image_directories"], call["programs"], segments, strict=True)
    ):
        path = Path(path)
        assert record["launches"] == launches
        assert record["instructions_executed"] == launches * record["words"]
        assert record["program_sha256"] == sha256((path / "program.bin").read_bytes()).hexdigest()
        assert record["abi_sha256"] == sha256((path / "abi.json").read_bytes()).hexdigest()
        ports = json.loads((path / "abi.json").read_text())["inputs"]
        assert [port["dtype"] for port in ports] == ["fp8_e4m3fn"] * (2 * panels) + (["bf16"] if idx else [])
        assert (path.parent / "bundle/export.pt2").is_file()
        assert (path.parent / "lowered/tile/interface.mlir").is_file()
    assert call["dot_build"]["library_sha256"] and call["batched_adapter_build"]["library_sha256"]


def test_invalid_codes_do_not_launch_or_create_receipts(executor):
    before = executor.receipt()["contractions"]
    for code in (0x01, 0x7F, 0x80, 0x81, 0xFF):
        invalid = torch.tensor([[code]], dtype=torch.uint8)
        valid = torch.zeros_like(invalid)
        for a, w in ((invalid, valid), (valid, invalid)):
            with pytest.raises(ValueError, match="outside the selected FP8 contract"):
                executor.contract(a, w)
    assert executor.receipt()["contractions"] == before


def test_passing_record_for_a_different_native_library_is_refused(executor, monkeypatch, tmp_path):
    record = json.loads((Path(os.environ["ATLAS_CHECKER_QUALIFICATION"]) / "qualification.json").read_text())
    record["backend_identity"]["build"]["library_sha256"] = "0" * 64
    fake = tmp_path / "different-library"
    fake.mkdir()
    (fake / "qualification.json").write_text(json.dumps(record))
    monkeypatch.setenv("ATLAS_CHECKER_QUALIFICATION", str(fake))
    before = executor.receipt()["contractions"]
    executor.close()  # The new model process must authenticate its own arithmetic implementation.
    codes = torch.tensor([[0x38]], dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="does not match adapter, library, table, or original sources"):
        executor.contract(codes, codes)
    assert executor.receipt()["contractions"] == before


def test_smaller_native_input_window_changes_compilation_and_live_continuations(tmp_path, monkeypatch):
    """Reserve part of the input bank, retaining the stock silicon and instruction encoding."""
    import subprocess
    import sys

    binaries = Path(
        os.environ.get("ATLAS_OOT_BIN_DIR", Path(__file__).resolve().parents[1] / "build/bin")
    ).resolve()
    native = json.loads(subprocess.check_output([binaries / "atlas-emit", "--tile-abi"], text=True))
    native["input_window_bytes"] = native["slot_bytes"] * 6
    bins = tmp_path / "allocator"
    bins.mkdir()
    (bins / "atlas-opt").symlink_to(binaries / "atlas-opt")
    # A fixture with a legally narrower native boundary reservation; ordinary emission is unchanged.
    emitter = bins / "atlas-emit"
    emitter.write_text(
        f"#!{sys.executable}\nimport os, sys\nif sys.argv[1:] == ['--tile-abi']:\n"
        f"    print({json.dumps(native)!r})\nelse:\n    os.execv({str(binaries / 'atlas-emit')!r}, sys.argv)\n"
    )
    emitter.chmod(0o755)
    monkeypatch.setenv("ATLAS_OOT_BIN_DIR", str(bins))
    runtime = ModelExecutor(os.environ["MERLIN_OOT_DESIGN"], tmp_path / "compiled")
    a, w = torch.full((3, 193), 0x38, dtype=torch.uint8), torch.full((5, 193), 0xA8, dtype=torch.uint8)
    try:
        np.testing.assert_array_equal(
            runtime.contract(a, w).view(torch.uint16).numpy(), expected(a, w), strict=True
        )
        (call,) = runtime.receipt()["calls"]
        assert list(runtime.geometry.segments(193)) == [(3, False), (2, True), (2, True)]
        assert [
            len(json.loads((Path(p) / "abi.json").read_text())["inputs"]) for p in call["image_directories"]
        ] == [6, 5, 5]
        for path in call["image_directories"]:
            assert json.loads((Path(path) / "abi.json").read_text())["geometry"]["input_slots"] == 6
    finally:
        runtime.close()


def test_incompatible_register_storage_and_tile_facts_are_rejected(executor):
    import copy
    import subprocess
    from atlas_mlir_native.tile_abi import TileABI

    binaries = Path(os.environ.get("ATLAS_OOT_BIN_DIR", Path(__file__).resolve().parents[1] / "build/bin"))
    native = json.loads(subprocess.check_output([binaries / "atlas-emit", "--tile-abi"], text=True))
    for key in (
        "tile_side",
        "register_count",
        "register_bytes",
        "slot_bytes",
        "vmem_bytes",
        "word_bytes",
        "imem_bytes",
    ):
        wrong = {**native, key: native[key] // 2}
        with pytest.raises(ValueError):
            TileABI.derive(executor.design, wrong)
    design = copy.deepcopy(executor.design)
    stage = next(c for c in design.isa["instructions"] if c["id"] == "VMATPOP_BF16_MXU1")
    next(f for f in stage["register_operands"] if f["register_file"] == "mreg")["span"] = 1
    with pytest.raises(ValueError, match="readout register encoding or span"):
        TileABI.derive(design, native)
