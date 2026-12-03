#!/usr/bin/env python3
"""Attribute qualified TinyLlama device intervals to prefill and decode."""

import argparse
import json
from math import prod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'test'))

from atlas_mlir.deploy import check_hashes, digest
from atlas_mlir_native.authored_application import _attention_contract
from atlas_mlir_native.source_ops import Atlas, QLinearOp, QKMatmulOp, PVMatmulOp
from m2m.ir.text import parse_module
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
    check_hashes(prepared['sources'])
    check_hashes(prepared['artifacts'])
    source = Path(prepared['source'])
    deployment = json.loads((publication / 'application/deployment.json').read_text())
    calls = [c for c in deployment['calls'] if c['placement'] == 'accelerator']
    log = publication / 'replay/original/execution/launches.jsonl'
    result = dict(schema='atlas.penguin-tinyllama-phases.v1',
                  scope='Original device intervals by source phase; excludes CPU time, uploads, and launch gaps',
                  grouping=prepared['grouping'], phases={},
                  evidence={str(p): digest(p) for p in
                            (Path(__file__), preparation, replay_path, publication / 'session-replay.json', log)})
    offset = launches = 0
    with log.open() as stream:
        for phase in ('prefill', 'decode'):
            module = parse_module((source / phase / 'model2mlir/model.mlir').read_text(), dialects=(Atlas,))
            shapes = []
            for op in module.walk():
                if isinstance(op, QLinearOp):
                    n, k = op.rhs_codes.type.get_shape()
                    shapes.append((1, prod(op.lhs_codes.type.get_shape()[:-1]), n, k))
                elif isinstance(op, (QKMatmulOp, PVMatmulOp)):
                    shapes.append(_attention_contract(op)[:4])
            selected = calls[offset:offset + len(shapes)]
            actual = [tuple(c['source_contraction'][k] for k in ('batch', 'm', 'n', 'k')) for c in selected]
            if len(shapes) != 198 or actual != shapes:
                raise ValueError('published contraction order differs from captured phase order')
            count = sum(c['launches_per_invocation'] for c in selected)

            def observations():
                for index in range(count):
                    line = stream.readline()
                    if not line:
                        raise ValueError('phase launch log is incomplete')
                    row = json.loads(line)
                    if row['index'] != launches + index + 1 or not row['protected_memory_unchanged']:
                        raise ValueError('launch order or protected memory check differs')
                    yield row['stats']

            result['phases'][phase] = summarize(observations(), dict(mxu0=0, mxu1=sum(prod(s) for s in shapes)))
            offset += len(shapes)
            launches += count
        if stream.read().strip() or offset != len(calls):
            raise ValueError('unattributed calls or launch observations remain')
    execution = original['execution']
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
