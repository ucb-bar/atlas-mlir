"""Exercise the observation adapter's success, refusal, and limit behavior."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "test"))
from penguin_model import build_record, execute

RUNNER = Path(os.environ.get("ATLAS_PENGUIN_RUNNER", ROOT / "out/penguin-runner/atlas-penguin-runner"))


def test_build_receipt_refuses_a_different_binary(tmp_path):
    runner = tmp_path / "runner"
    runner.write_bytes(b"different executable")
    record = dict(schema="atlas.penguin-runner-build.v1", binary_sha256=sha256(b"original").hexdigest(),
                  hardware="atlas", numerics="rtl", interlocks="none")
    runner.with_name("build.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="build identity"):
        build_record(runner)


@pytest.mark.skipif(not RUNNER.is_file(), reason="build the Penguin observation adapter")
def test_ecall_preserves_preloaded_memory_and_counts_no_dma(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_RUST_NPU_MODEL", str(RUNNER))
    memory = bytes(range(256)) * 16
    actual, stats = execute({"instructions": [{"word_u32": 0x73}]}, memory, 0x90000000, tmp_path / "run")
    assert actual == memory
    assert stats["completed"] and stats["interlocks"] == "none"
    assert stats["dram_read_bytes"] == stats["dram_write_bytes"] == 0
    assert stats["issued_macs"] == dict(mxu0=0, mxu1=0)
    assert stats["dma_commands"] == dict(read=0, write=0)
    assert sum(stats["engine_activity"]["cycles_by_mask"]) == stats["cycles"]
    assert stats["engine_activity"]["cycles_by_mask"][0] == stats["cycles"]


@pytest.mark.skipif(not RUNNER.is_file(), reason="build the Penguin observation adapter")
def test_illegal_halt_is_not_reported_as_success(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_RUST_NPU_MODEL", str(RUNNER))
    with pytest.raises(RuntimeError, match="Penguin execution failed"):
        execute({"instructions": [{"word_u32": 0}]}, bytes(4096), 0x90000000, tmp_path / "run")
    record = json.loads((tmp_path / "run/stats.json").read_text())
    assert not record["completed"]
    assert record["stop"] == "Halt(Illegal)"


@pytest.mark.skipif(not RUNNER.is_file(), reason="build the Penguin observation adapter")
def test_cycle_limit_is_an_execution_failure(tmp_path):
    program, memory = tmp_path / "program.bin", tmp_path / "input.bin"
    program.write_bytes((0x13).to_bytes(4, "little") * 32 + (0x73).to_bytes(4, "little"))
    memory.write_bytes(bytes(4096))
    result = subprocess.run([RUNNER, program, memory, str(0x90000000), tmp_path / "output.bin",
                             tmp_path / "stats.json", "2", tmp_path / "trace.kanata"], capture_output=True)
    assert result.returncode != 0
    record = json.loads((tmp_path / "stats.json").read_text())
    assert not record["completed"] and record["stop"] == "MaxCycles"
