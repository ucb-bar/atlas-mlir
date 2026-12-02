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
from penguin_model import PersistentRunner, build_record, execute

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


@pytest.mark.skipif(not RUNNER.is_file(), reason="build the Penguin observation adapter")
@pytest.mark.parametrize('store', [False, True])
@pytest.mark.parametrize('page', [0x8ffff000, 0x90000000, 0x90001000])
def test_dma_must_stay_inside_the_returned_memory_image(tmp_path, monkeypatch, store, page):
    monkeypatch.setenv('ATLAS_RUST_NPU_MODEL', str(RUNNER))
    # x1=DRAM page, x2=32 bytes; VMEM address x0. Wait/drain before ecall.
    dma = ((1 << 25) | (1 << 7) if store else 1 << 15) | (2 << 20) | 0x7b
    words = [page | (1 << 7) | 0x37, (32 << 20) | (2 << 7) | 0x13,
             dma, (1 << 25) | 0x7f, 0x73]
    physical = {'instructions': [{'word_u32': w} for w in words]}
    memory = bytes(range(256)) * 16
    out = tmp_path / 'run'
    if page == 0x90000000:
        actual, stats = execute(physical, memory, page, out)
        assert actual == (bytes(32) + memory[32:] if store else memory)
        assert stats['dram_write_bytes' if store else 'dram_read_bytes'] == 32
    else:
        with pytest.raises(RuntimeError, match='Penguin execution failed'):
            execute(physical, memory, 0x90000000, out)
        stats = json.loads((out / 'stats.json').read_text())
        assert not stats['completed'] and 'Dram' in stats['stop']


@pytest.mark.skipif(not RUNNER.is_file(), reason="build the Penguin observation adapter")
def test_server_matches_fresh_process_and_resets_after_fault(tmp_path, monkeypatch):
    monkeypatch.setenv('ATLAS_RUST_NPU_MODEL', str(RUNNER))
    prefix = [0x900000b7, (32 << 20) | (2 << 7) | 0x13]
    wait = (1 << 25) | 0x7f
    load = (1 << 15) | (2 << 20) | 0x7b
    store = (1 << 25) | (1 << 7) | (2 << 20) | 0x7b
    memory = bytes(range(256)) * 16
    with PersistentRunner(RUNNER, tmp_path / 'server') as server:
        # Loading VMEM must not affect the following store in a fresh model.
        # The invalid instruction must not poison the subsequent ecall run.
        for index, words in enumerate(([*prefix, load, wait, 0x73],
                                       [*prefix, store, wait, 0x73], [0], [0x73])):
            physical = {'instructions': [{'word_u32': w} for w in words]}
            if words == [0]:
                with pytest.raises(RuntimeError, match='Penguin execution failed'):
                    execute(physical, memory, 0x90000000, tmp_path / f'server-{index}', launcher=server)
                continue
            expected = execute(physical, memory, 0x90000000, tmp_path / f'fresh-{index}')
            actual = execute(physical, memory, 0x90000000, tmp_path / f'server-{index}', launcher=server)
            assert actual == expected
    assert server.process.returncode == 0
