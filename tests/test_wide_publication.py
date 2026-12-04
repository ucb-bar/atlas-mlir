"""Eight-output groups through real native callbacks, with M/N/K tails."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from atlas_mlir_native.authored_application import publish_application
from merlin.contracts import load_design

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'test'))
from penguin_deployment import replay
from penguin_model import build_record
from test_grouped_publication import fixture

pytestmark = pytest.mark.skipif(
    not all(os.environ.get(k) for k in ('ATLAS_RUST_NPU_MODEL', 'ATLAS_OOT_BIN_DIR', 'MERLIN_OOT_DESIGN', 'LLVM_BIN')),
    reason='select Penguin and the native/host migration compilers',
)


@pytest.mark.parametrize('linear', [False, True])
@pytest.mark.parametrize('k', [2048, 2051])
@pytest.mark.parametrize('input_layout', ['bf16-stride', 'packed-fp8'])
def test_wide_callbacks_preserve_tail_outputs_and_reduce_launches(tmp_path, monkeypatch, linear, k, input_layout):
    monkeypatch.setenv('ATLAS_NATIVE_INPUT_SLOTS', input_layout)
    mixed, values, expected = fixture(tmp_path / 'source.mlir', linear, k, n=249)
    # Linear weights/scales/bias are immutable parameters; attention has four live inputs.
    count = 1 if linear else 4
    inputs, wanted = tmp_path / 'inputs.npz', tmp_path / 'expected.npz'
    np.savez(inputs, **{f'input_{i}': value.view(np.uint16) if str(value.dtype) == 'bfloat16' else value
                       for i, value in enumerate(values[:count])})
    expected = expected.view(np.uint16) if str(expected.dtype) == 'bfloat16' else expected
    np.savez(wanted, output_0=expected)
    monkeypatch.setenv('ATLAS_NATIVE_GROUPING', 'bounded')
    monkeypatch.setenv('ATLAS_NATIVE_IMEM_RESIDENCY', 'auto')
    model = build_record(Path(os.environ['ATLAS_RUST_NPU_MODEL']))
    memory = dict(backend='penguin-perfmodel', model_commit=model['simulator_commit'],
                  model_binary_sha256=model['binary_sha256'], capacity_bytes=2 << 30)
    results = []
    for limit in (4, 8):
        monkeypatch.setenv('ATLAS_NATIVE_OUTPUT_GROUP_LIMIT', str(limit))
        folder = tmp_path / f'group-{limit}'
        publish_application(mixed, load_design(os.environ['MERLIN_OOT_DESIGN']), folder / 'application',
                            clock=500_000_000, binaries=Path(os.environ['ATLAS_OOT_BIN_DIR']),
                            runtime=ROOT / 'runtime', development_memory=memory)
        deployment = json.loads((folder / 'application/deployment.json').read_text())
        call = next(c for c in deployment['calls'] if c['placement'] == 'accelerator')
        assert call['tile_grouping']['groups'] == limit
        assert deployment['native_optimization_policy']['max_output_groups'] == limit
        # BF16 1 -> 256 or FP8 1 -> 256, both finite and observable after long-K rounding.
        result = replay(folder / 'application', inputs, wanted, folder / 'replay',
                        mutation_byte=1 if linear else 0, mutation_mask=0x7c if linear else 0x40)
        assert result['status'] == 'PASS'
        results.append(result)
    before, after = [r['cases']['original']['execution'] for r in results]
    assert after['launches'] < before['launches']
    assert after['totals']['cycles'] < before['totals']['cycles']
    assert sum(after['totals'][k] for k in ('dram_read_bytes', 'dram_write_bytes')) <= sum(
        before['totals'][k] for k in ('dram_read_bytes', 'dram_write_bytes'))
    assert sum(after['host_transfers'][k] for k in ('read_bytes', 'write_bytes')) <= sum(
        before['host_transfers'][k] for k in ('read_bytes', 'write_bytes'))
    for case in ('original', 'mutated'):
        assert results[0]['cases'][case]['outputs'] == results[1]['cases'][case]['outputs']
