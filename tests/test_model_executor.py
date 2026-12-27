"""Whole-operator ABI and reduction continuity on penguin-perfmodel, one launch per physical image and output tile."""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from atlas_mlir_native.model_executor import ModelExecutor
from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane
from examples.merlin_models.check_results import executed, machine

REQUIRED = ("MERLIN_OOT_DESIGN", "ATLAS_PENGUIN_ROOT", "ATLAS_MODEL_CHECKER_PYTHON")
pytestmark = pytest.mark.skipif(
    not all(os.environ.get(k) for k in REQUIRED),
    reason="supply the Atlas design, penguin-perfmodel, and the checker's Python",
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
    assert (call["backend"], call["numerics"]) == ("penguin-perfmodel", "rtl")
    launches = ((m + 31) // 32) * ((n + 31) // 32)
    assert call["k32_instructions"] == launches * sum(segments)
    for idx, (path, record, panels) in enumerate(
        zip(call["image_directories"], call["programs"], segments, strict=True)
    ):
        path = Path(path)
        assert record["launches"] == launches
        # More than the image stores, since the routine that moves a tile runs in each call.
        assert record["instructions_executed"] == launches * executed(path / "program.bin") > launches * record["words"]
        assert record["program_sha256"] == sha256((path / "program.bin").read_bytes()).hexdigest()
        assert record["abi_sha256"] == sha256((path / "abi.json").read_bytes()).hexdigest()
        ports = json.loads((path / "abi.json").read_text())["inputs"]
        assert [port["dtype"] for port in ports] == ["fp8_e4m3fn"] * (2 * panels) + (["bf16"] if idx else [])
        assert (path.parent / "bundle/export.pt2").is_file()
        assert (path.parent / "lowered/tile/interface.mlir").is_file()
    assert call["reference_model_binary_sha256"] and call["model_driver_sha256"]


@pytest.mark.parametrize("fault", ["words behind the last routine", "a jump in the body"])
def test_an_image_with_words_or_jumps_that_no_call_explains_is_refused(executor, tmp_path, monkeypatch, fault):
    a = torch.full((3, 45), 0x38, dtype=torch.uint8)
    executor.contract(a, a)
    source, = map(Path, executor.receipt()["calls"][-1]["image_directories"])
    code, compiled = (source / "program.bin").read_bytes(), tmp_path / "build/compiled"
    # The jump goes on at the second word after it, behind its delay slot.
    code = code + b"\x13\0\0\0" if "behind" in fault else (0x40006F).to_bytes(4, "little") + code[4:]
    compiled.mkdir(parents=True)
    (compiled / "program.bin").write_bytes(code)
    (compiled / "abi.json").write_bytes(abi := (source / "abi.json").read_bytes())
    (tmp_path / "ready.json").write_text(json.dumps(
        {"build": "build", "image": sha256(code).hexdigest(), "abi": sha256(abi).hexdigest()}))
    monkeypatch.setattr(executor, "_image", lambda *_: compiled)
    word = len(code) // 4 - 1 if "behind" in fault else 0
    with pytest.raises(RuntimeError, match=f"word {word}: a jump of a straight-line image, or a word that no call"):
        executor.contract(a, a)


def test_the_check_of_a_whole_model_refuses_another_count_of_words(executor, tmp_path):
    executor.contract(*[torch.full((3, 45), 0x38, dtype=torch.uint8)] * 2)
    receipt = json.loads(json.dumps(executor.receipt()))
    record = receipt["calls"][-1]["programs"][0]
    assert machine(receipt, None)["physical_instructions"] > record["words"]
    for wrong in record["words"], record["instructions_executed"] + 1:
        record["instructions_executed"] = wrong
        with pytest.raises(ValueError, match="physical instruction count"):
            machine(receipt, None)
    (tmp_path / "program.bin").write_bytes(bytes(8))  # Not an instruction, so the run stops before an ECALL.
    with pytest.raises(ValueError, match="does not end at an ECALL"):
        executed(tmp_path / "program.bin")


def test_invalid_codes_do_not_launch_or_create_receipts(executor):
    before = executor.receipt()["contractions"]
    for code in (0x01, 0x7F, 0x80, 0x81, 0xFF):
        invalid = torch.tensor([[code]], dtype=torch.uint8)
        valid = torch.zeros_like(invalid)
        for a, w in ((invalid, valid), (valid, invalid)):
            with pytest.raises(ValueError, match="outside the selected FP8 contract"):
                executor.contract(a, w)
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
