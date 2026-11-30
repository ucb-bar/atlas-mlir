"""Parallel reset launches preserve ordered timing records from K32 and K64 kits."""
import base64
from concurrent.futures import Future
import json
from hashlib import sha256
from pathlib import Path
import zlib

import pytest
from atlas_mlir import plan_timing


class SerialExecutor:
    submitted = 0

    def __init__(self, max_workers, mp_context):
        assert max_workers == 2
        assert mp_context.get_start_method() == 'spawn'

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, function, *args):
        type(self).submitted += 1
        future = Future()
        future.set_result(function(*args))
        return future


@pytest.mark.parametrize('k', [32, 64])
def test_parallel_records_equal_serial(tmp_path, monkeypatch, k):
    import concurrent.futures
    import npu_model
    fixture = json.loads((Path(__file__).parent / f'fixtures/plan_timing/k{k}.json').read_text())
    payload = zlib.decompress(base64.b64decode(fixture['window']))
    inventory = Path(__file__).parents[1] / 'docs/selected-variant-inventory.json'
    dump = tmp_path / 'dump'
    dump.mkdir()
    # Alternate two distinct emitted programs; repeat to exercise both workers,
    # duplicate launches, publication order, and multiplicity in the aggregate.
    for index in range(8):
        launch = dump / f'launch-{index:05d}'
        launch.mkdir()
        (launch / 'program.bin').write_bytes(base64.b64decode(fixture['programs'][index % 2]))
        (launch / 'input.pages').write_bytes(payload)
        (launch / 'launch.json').write_text(json.dumps(dict(
            fill=0, prefix_bytes=len(payload), runs=[[0, len(payload)]], base=fixture['base'],
            input_sha256=sha256(payload).hexdigest(), inventory=str(inventory.resolve()),
            inventory_sha256=sha256(inventory.read_bytes()).hexdigest())))
    (dump / 'application-launches.json').write_text(json.dumps(dict(
        starts=8, launches=[{}] * 8, execution_launches=[dict(instructions=100000)] * 8,
        imem_words_written=123, host_transfer_bytes=len(payload), candidate_identity={'test': k})))
    model_root = Path(npu_model.__file__).parents[1]
    args = (Path(__file__).parents[1], model_root, dump)
    timing = dict(frequencyGHz=.5, fixed_latency_cycles=16)
    SerialExecutor.submitted = 0
    with monkeypatch.context() as patch:
        patch.setattr(concurrent.futures, 'ProcessPoolExecutor', SerialExecutor)
        plan_timing.time(*args, tmp_path / 'serial', onchip=timing)
    assert SerialExecutor.submitted == 2
    plan_timing.time(*args, tmp_path / 'parallel', onchip=timing)
    assert (tmp_path / 'parallel/application-device-cost.json').read_bytes() == (
        tmp_path / 'serial/application-device-cost.json').read_bytes()

    # A corrupt snapshot must still refuse inside a spawned worker and must not
    # publish an aggregate timing record.
    (dump / 'launch-00000/input.pages').write_bytes(b'corrupt')
    with pytest.raises(SystemExit, match='rebuilt input'):
        plan_timing.time(*args, tmp_path / 'corrupt', onchip=timing)
    assert not (tmp_path / 'corrupt/application-device-cost.json').exists()
