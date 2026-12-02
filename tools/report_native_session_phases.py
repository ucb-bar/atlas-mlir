#!/usr/bin/env python3
"""Attribute qualified TinyLlama device intervals to prefill and decode."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'test'))

from atlas_mlir.deploy import check_hashes, digest
from atlas_mlir.deploy_session import session_root
from profile_native_session import phase_launch_plan
from penguin_utilization import summarize


def report(publication):
    preparation = publication / 'prepared.json'
    replay_path = publication / 'replay/replay.json'
    qualified = json.loads((publication / 'session-replay.json').read_text())
    if (qualified['status'] != 'PASS' or not qualified['mutation_rejected']
            or qualified['preparation_sha256'] != digest(preparation)
            or qualified['replay_sha256'] != digest(replay_path)):
        raise ValueError('phase reporting requires an authenticated, qualified session replay')
    replay = json.loads(replay_path.read_text())
    original = replay['cases']['original']
    mutated = replay['cases']['mutated']
    if (replay['status'] != 'PASS' or len(original['outputs']) != 90 or len(mutated['outputs']) != 90
            or not all(o['exact'] for o in original['outputs'])
            or all(o['exact'] for o in mutated['outputs'])
            or not original['immutable_buffers_unchanged'] or not mutated['immutable_buffers_unchanged']):
        raise ValueError('full original and observable mutation checks must pass')
    check_hashes(replay['sources'])
    prepared = json.loads(preparation.read_text())
    source = Path(prepared['source'])
    verified = session_root(source)
    if verified is None or verified != (source, prepared['sources']):
        raise ValueError('phase reporting requires the authenticated preparation source')
    check_hashes(prepared['artifacts'])
    deployment = json.loads((publication / 'application/deployment.json').read_text())
    calls = [c for c in deployment['calls'] if c['placement'] == 'accelerator']
    log = publication / 'replay/original/execution/launches.jsonl'
    result = dict(schema='atlas.penguin-tinyllama-phases.v1',
                  scope='MODELED device launch-to-halt intervals by source phase; observed host uploads reported separately',
                  grouping=prepared['grouping'], phases={},
                  evidence={str(p): digest(p) for p in
                            (Path(__file__), preparation, replay_path, publication / 'session-replay.json', log)})
    execution = original['execution']
    if execution['launches_sha256'] != digest(log):
        raise ValueError('phase launch log differs from the replay receipt')
    observations = {phase: [] for phase in ('prefill', 'decode')}
    host_uploads = dict.fromkeys(observations, 0)
    phase_plan = phase_launch_plan(source, calls)
    launches = 0
    with log.open() as stream:
        for phase, count, useful_macs in phase_plan:
            for _ in range(count):
                line = stream.readline()
                if not line:
                    raise ValueError('phase launch log is incomplete')
                row = json.loads(line)
                launches += 1
                if row['index'] != launches or row['phase'] != phase or not row['protected_memory_unchanged']:
                    raise ValueError('launch phase, order, or protected memory differs')
                observations[row['phase']].append(row['stats'])
                host_uploads[row['phase']] += row['host_imem_upload_bytes']
            result['phases'][phase] = summarize(observations[phase], useful_macs)
            result['phases'][phase]['host_imem_upload_bytes'] = host_uploads[phase]
        if stream.read().strip():
            raise ValueError('unattributed launch observations remain')
    if sum(host_uploads.values()) != execution['observed_imem_write_bytes']:
        raise ValueError('phase IMEM upload bytes differ from the complete session')
    if launches != execution['launches']:
        raise ValueError('phase launches differ from the complete session')
    for key, section, member in (('cycles', 'interval', 'cycles'),
                                 ('dram_read_bytes', 'dma', 'requested_read_bytes'),
                                 ('dram_write_bytes', 'dma', 'requested_write_bytes')):
        if sum(p[section][member] for p in result['phases'].values()) != execution['totals'][key]:
            raise ValueError('phase totals differ from the complete session')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('publication', type=Path)
    args = parser.parse_args()
    publication = args.publication.resolve()
    result = report(publication)
    out = publication / 'phase-metrics.json'
    with out.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
