#!/usr/bin/env python3
"""Compare completed baseline/grouped originals, preserving checkpoint failures.

This produces a diagnostic, never session-replay.json or a qualification receipt.
Exact A/B equality can isolate an inherited error without excusing that error.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from atlas_mlir.deploy import check_hashes, digest


def read_run(root, grouping):
    prepared = json.loads((root / 'prepared.json').read_text())
    if prepared['grouping'] != grouping:
        raise ValueError(f'expected grouping {grouping}')
    check_hashes(prepared['sources'])
    check_hashes(prepared['artifacts'])
    application = root / 'application'
    manifest = json.loads((application / 'manifest.json').read_text())
    members = {str(application / name): value for name, value in manifest['stage_artifacts'].items()}
    check_hashes(members)
    deployment = json.loads((application / 'deployment.json').read_text())
    result_path = root / 'replay/original/result.json'
    result = json.loads(result_path.read_text())
    execution = result['execution']
    planned = sum(c.get('launches_per_invocation', 0) for c in deployment['calls'])
    if (execution['errors'] or not result['immutable_buffers_unchanged']
            or execution['launches'] != planned
            or execution['host_counters']['launches'] != planned
            or len(result['outputs']) != 90 or len(deployment['outputs']) != 90):
        raise ValueError('requires a complete, fault-free original with all 90 outputs')
    payloads, references = [], []
    with np.load(root / 'expected.npz', allow_pickle=False) as archive:
        for index, (row, declared) in enumerate(zip(result['outputs'], deployment['outputs'], strict=True)):
            raw = (root / f'replay/original/output_{index}.bin').read_bytes()
            expected = archive[f'output_{index}']
            reference = expected.tobytes(order='C')
            if (row['index'] != index or declared['index'] != index
                    or expected.dtype != np.uint16 or declared['type']['dtype'] != 'bf16'
                    or list(expected.shape) != declared['type']['shape']
                    or len(raw) != len(reference) or len(raw) != declared['bytes']
                    or sha256(raw).hexdigest() != row['sha256']
                    or sha256(reference).hexdigest() != row['expected_sha256']
                    or (raw == reference) != row['exact']
                    or sum(a != b for a, b in zip(raw, reference, strict=True)) != row['mismatched_bytes']):
                raise ValueError(f'output {index} differs from its recorded comparison')
            payloads.append(raw)
            references.append(reference)
    return dict(prepared=prepared, deployment=deployment, result=result,
                payloads=payloads, references=references,
                evidence={str(p): digest(p) for p in
                          (root / 'prepared.json', result_path, application / 'manifest.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('grouped', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    baseline = read_run(args.baseline.resolve(), 'off')
    grouped = read_run(args.grouped.resolve(), 'bounded')
    for key in ('sources', 'compiler_inputs', 'checkpoint'):
        if baseline['prepared'][key] != grouped['prepared'][key]:
            raise ValueError(f'baseline and grouped use different {key}')
    if baseline['references'] != grouped['references']:
        raise ValueError('baseline and grouped have different reference outputs')
    contractions = lambda run: [c['source_contraction'] for c in run['deployment']['calls']
                                if c['placement'] == 'accelerator']
    if contractions(baseline) != contractions(grouped):
        raise ValueError('published source work differs')
    output_types = lambda run: [o['type'] for o in run['deployment']['outputs']]
    if output_types(baseline) != output_types(grouped):
        raise ValueError('published output types differ')
    rows = [dict(index=i, exact=a == b,
                 mismatched_bytes=sum(x != y for x, y in zip(a, b, strict=True)),
                 baseline_sha256=sha256(a).hexdigest(), grouped_sha256=sha256(b).hexdigest())
            for i, (a, b) in enumerate(zip(baseline['payloads'], grouped['payloads'], strict=True))]
    equivalent = all(row['exact'] for row in rows)
    metrics = {}
    for name, run in (('baseline', baseline), ('grouped', grouped)):
        execution = run['result']['execution']
        metrics[name] = dict(execution=execution,
                             checkpoint_exact_outputs=sum(o['exact'] for o in run['result']['outputs']),
                             checkpoint_mismatched_bytes=sum(o['mismatched_bytes'] for o in run['result']['outputs']),
                             original_result_sha256=run['evidence'][str(
                                 (args.baseline if name == 'baseline' else args.grouped).resolve()
                                 / 'replay/original/result.json')])
    reductions = {}
    if equivalent:
        before, after = (metrics[k]['execution'] for k in ('baseline', 'grouped'))
        values = lambda e: dict(launches=e['launches'], device_cycles=e['totals']['cycles'],
                                dma_bytes=e['totals']['dram_read_bytes'] + e['totals']['dram_write_bytes'],
                                instruction_upload_bytes=e['observed_imem_write_bytes'])
        a, b = values(before), values(after)
        reductions = {key: dict(baseline=a[key], grouped=b[key], reduction_fraction=1 - b[key] / a[key])
                      for key in a}
    report = dict(schema='atlas.penguin-session-comparison-diagnostic.v1',
                  status='DIAGNOSTIC_ONLY',
                  scope='Completed original executions; device intervals exclude CPU work, uploads, and launch gaps',
                  checkpoint_qualification_claimed=False, mutation_qualification_claimed=False,
                  hardware_qualification_claimed=False,
                  baseline_grouped_exact=equivalent, outputs=rows, observations=metrics,
                  diagnostic_reductions=reductions,
                  evidence={**baseline['evidence'], **grouped['evidence'], str(Path(__file__)): digest(Path(__file__))})
    with args.out.open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(baseline_grouped_exact=equivalent, diagnostic_reductions=reductions,
                         checkpoint_exact_outputs={k: v['checkpoint_exact_outputs'] for k, v in metrics.items()}), indent=2))


if __name__ == '__main__':
    main()
