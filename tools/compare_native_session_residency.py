#!/usr/bin/env python3
"""Compare two qualified TinyLlama sessions that differ only in IMEM residency."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'test')]

from atlas_mlir.deploy import digest
from atlas_mlir.exactness.resident_schedule import resident_schedule
from report_native_session_phases import report


def compare(before, after, *, compact=False):
    roots = [Path(before).resolve(), Path(after).resolve()]
    phases = [report(root) for root in roots]  # Refuses partial or unauthenticated replays.
    preparations = [json.loads((root / 'prepared.json').read_text()) for root in roots]
    deployments = [json.loads((root / 'application/deployment.json').read_text()) for root in roots]
    replays = [json.loads((root / 'replay/replay.json').read_text()) for root in roots]
    if (any(p['grouping'] != 'bounded' for p in preparations)
            or preparations[0]['sources'] != preparations[1]['sources']
            or any(digest(roots[0] / name) != digest(roots[1] / name) for name in ('inputs.npz', 'expected.npz'))
            or deployments[0]['calls'] != deployments[1]['calls']
            or deployments[0]['parameters']['sha256'] != deployments[1]['parameters']['sha256']
            or deployments[0]['provider']['images'] != deployments[1]['provider']['images']):
        raise ValueError('residency comparison requires identical source, inputs, parameters, images and calls')
    prior = resident_schedule(deployments[0])
    if not compact and prior is not None:
        raise ValueError('before must use the one-image policy')
    schedule = resident_schedule(deployments[1])
    if schedule is None:
        raise ValueError('after must select instruction residency')
    record = deployments[1]['provider']['imem_residency']
    before_words = record['imem_words']['one_image']
    details = {}
    if compact:
        old = deployments[0]['provider'].get('imem_residency', {})
        policies = [dict(d['native_optimization_policy']) for d in deployments]
        modes = [policy.pop('instruction_residency') for policy in policies]
        if (prior is None or prior['starts'] != schedule['starts'] or modes != ['auto', 'compact']
                or policies[0] != policies[1] or old['schema'] != 'atlas.imem_residency.v1'
                or record['schema'] != 'atlas.imem_residency.v2'
                or any(preparations[0][key] != preparations[1][key] for key in
                       ('atlas_commit', 'tracked_diff_sha256', 'compiler_inputs'))
                or replays[0]['mutation'] != replays[1]['mutation']
                or replays[0]['implementation_sha256'] != replays[1]['implementation_sha256']):
            raise ValueError('compact residency requires the same prepared source and resident entries')
        before_words = old['imem_words']['resident']
        if record['imem_words']['resident'] >= before_words or record['host_shadow_bytes'] >= old['host_shadow_bytes']:
            raise ValueError('compact residency did not reduce both uploads and host shadow')
        details = dict(compiler_commit=preparations[0]['atlas_commit'], tracked_diff_sha256=preparations[0]['tracked_diff_sha256'],
                       before_host_shadow_bytes=old['host_shadow_bytes'], resident_starts_identical=True)
    cases, evidence = {}, {}
    for label in ('original', 'mutated'):
        left, right = [replay['cases'][label] for replay in replays]
        if left['outputs'] != right['outputs']:
            raise ValueError(f'{label}: public outputs differ')
        a, b = left['execution'], right['execution']
        if (a['launches'] != b['launches'] or a['host_transfers'] != b['host_transfers']
                or any(a['runner'][key] != b['runner'][key] for key in
                       ('simulator_commit', 'hardware', 'numerics', 'interlocks', 'cargo_lock_sha256'))):
            raise ValueError(f'{label}: workload, transfers or model configuration differs')
        logs = [root / f'replay/{label}/execution/launches.jsonl' for root in roots]
        overhead, count = Counter(), 0
        totals = [Counter(), Counter()]
        with logs[0].open() as lhs, logs[1].open() as rhs:
            for count, (raw_a, raw_b) in enumerate(zip(lhs, rhs, strict=True), 1):
                if compact and raw_a != raw_b:
                    raise ValueError(f'{label} launch {count}: compact residency changed the device interval')
                row_a, row_b = json.loads(raw_a), json.loads(raw_b)
                for key in ('index', 'image_sha256', 'input_sha256', 'output_sha256', 'protected_memory_unchanged'):
                    if row_a[key] != row_b[key]:
                        raise ValueError(f'{label} launch {count}: {key} differs')
                s, t = row_a['stats'], row_b['stats']
                for stats, total in zip((s, t), totals, strict=True):
                    if (not stats['completed'] or stats['stop'] != 'Halt(Ecall)'
                            or (stats['hardware'], stats['numerics'], stats['interlocks']) != ('atlas', 'rtl', 'none')):
                        raise ValueError(f'{label} launch {count}: execution contract differs')
                    total.update({key: stats[key] for key in ('cycles', 'dram_read_bytes', 'dram_write_bytes', 'total_instructions')})
                if not row_a['protected_memory_unchanged']:
                    raise ValueError(f'{label} launch {count}: protected memory changed')
                frame = t['image_frame']
                expected_image, expected_entry = schedule['starts'][count - 1]
                if (expected_image != row_b['image_sha256'] or frame['entry_word'] != expected_entry
                        or frame['entry_instructions'] != 2 or row_a['index'] != count):
                    raise ValueError(f'{label} launch {count}: entry binding differs')
                added = Counter() if compact else Counter(jal=1, addi=1)
                expected_counts = Counter(s['instruction_counts']) + added
                if (expected_counts != Counter(t['instruction_counts'])
                        or t['total_instructions'] != s['total_instructions'] + sum(added.values())):
                    raise ValueError(f'{label} launch {count}: instructions differ beyond the entry sequence')
                for key in ('dram_read_bytes', 'dram_write_bytes', 'dma_commands', 'issued_macs'):
                    if s[key] != t[key]:
                        raise ValueError(f'{label} launch {count}: {key} differs')
                overhead[t['cycles'] - s['cycles']] += 1
        if count != a['launches'] or count != len(schedule['starts']):
            raise ValueError(f'{label}: incomplete launch observations')
        if any(dict(total) != execution['totals'] for total, execution in zip(totals, (a, b), strict=True)):
            raise ValueError(f'{label}: launch totals differ from the complete session')
        if (b['observed_imem_write_bytes'] != record['imem_words']['resident'] * 4
                or a['observed_imem_write_bytes'] != before_words * 4):
            raise ValueError(f'{label}: observed uploads differ from the compiler prediction')
        fields = lambda e: dict(launches=e['launches'], device_cycles=e['totals']['cycles'],
                                 dma_bytes=e['totals']['dram_read_bytes'] + e['totals']['dram_write_bytes'],
                                 instruction_upload_bytes=e['observed_imem_write_bytes'], host_counters=e['host_counters'])
        cases[label] = dict(before=fields(a), after=fields(b), per_launch_added_cycles=dict(sorted(overhead.items())),
                            exact_intermediate_memory=True, output_hashes=[o['sha256'] for o in left['outputs']],
                            runner_before=a['runner'], runner_after=b['runner'])
        evidence.update({str(p): digest(p) for p in logs})
    for root in roots:
        for name in ('prepared.json', 'session-replay.json', 'replay/replay.json', 'application/deployment.json'):
            evidence[str(root / name)] = digest(root / name)
    evidence[str(Path(__file__).resolve())] = digest(Path(__file__))
    schema = 'atlas.penguin-tinyllama-compact-residency.v1' if compact else 'atlas.penguin-tinyllama-residency.v1'
    return dict(schema=schema, status='PASS', **details,
                scope='Paired native-driver Penguin replay; device intervals include entry instructions but exclude host work and uploads; no F2/silicon claim',
                cases=cases, phases=dict(before=phases[0], after=phases[1]),
                residency={key: record[key] for key in ('copy_words', 'slots', 'launches', 'image_loads', 'imem_words',
                                                       'host_shadow_bytes', 'host_slot_bytes')}, evidence=evidence)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--compare-compact', action='store_true', help='verify compact and full resident shadows with identical launch logs')
    args = parser.parse_args()
    result = compare(args.before, args.after, compact=args.compare_compact)
    with args.out.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(args.out)
