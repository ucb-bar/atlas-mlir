#!/usr/bin/env python3
"""Compile and replay the migrated TinyLlama session on Penguin, without F2.

The source directory must contain authenticated model2MLIR inputs, native phase
captures, and checkpoint_oracle.py outputs. Both grouping policies use that same
source. This development measurement does not publish a qualified hardware kit.
"""

import argparse
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'test'), str(ROOT / 'examples/merlin_models/tiny_llama')]

from atlas_mlir.deploy import check_hashes, digest
from atlas_mlir.deploy_session import checkpoint_outputs, session_root
from atlas_mlir_native.authored_application import _attention_contract, publish_application
from atlas_mlir_native.compose_native import prepare_session
from atlas_mlir_native.model_executor import _compiler_inputs
from atlas_mlir_native.source_ops import Atlas, PVMatmulOp, QKMatmulOp, QLinearOp
from m2m.ir.text import parse_module
from merlin.contracts import load_design
from penguin_deployment import replay
from penguin_model import build_record


def phase_launch_plan(source, calls):
    offset, result = 0, []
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
        if not shapes or actual != shapes:
            raise ValueError('published contraction order differs from captured phase order')
        count = sum(c['launches_per_invocation'] for c in selected)
        result.append((phase, count, dict(mxu0=0, mxu1=sum(prod(s) for s in shapes))))
        offset += len(shapes)
    if offset != len(calls):
        raise ValueError('unattributed device calls remain')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--grouping', choices=('off', 'bounded'), required=True)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--replay-existing', action='store_true', help='replay a previously compiled directory after checking its source hashes')
    args = parser.parse_args()
    out = args.out.resolve()
    verified = session_root(args.source.resolve())
    if verified is None:
        raise ValueError('profiling requires an authenticated checkpoint session')
    source, hashes = verified
    compiler = _compiler_inputs()
    if args.replay_existing:
        prepared = json.loads((out / 'prepared.json').read_text())
        if prepared['source'] != str(source) or prepared['grouping'] != args.grouping:
            raise ValueError('prepared session source or grouping differs')
        if prepared['sources'] != hashes or prepared['compiler_inputs'] != compiler:
            raise ValueError('prepared source or compiler identity differs')
        check_hashes(prepared['artifacts'])
    else:
        out.mkdir(parents=True, exist_ok=False)
        mixed, tokens = prepare_session(source, out / 'session')
        reference, expected = checkpoint_outputs(source, tokens)
        if reference.get('layers') != 22 or reference.get('vocab') != 32000 or len(expected) != 90:
            raise ValueError('full TinyLlama replay requires all 22 layers, logits, and 44 K/V tensors per phase')
        os.environ['ATLAS_NATIVE_GROUPING'] = args.grouping
        model = build_record(Path(os.environ['ATLAS_RUST_NPU_MODEL']))
        memory = dict(backend='penguin-perfmodel', model_commit=model['simulator_commit'],
                      model_binary_sha256=model['binary_sha256'], capacity_bytes=2 << 30)
        publish_application(mixed, load_design(os.environ['MERLIN_OOT_DESIGN']), out / 'application',
                            clock=500_000_000, binaries=Path(os.environ['ATLAS_OOT_BIN_DIR']), runtime=ROOT / 'runtime',
                            development_memory=memory)
        # BF16 archives preserve raw words; no numerical conversion is permitted.
        inputs = {}
        for index, value in enumerate(mixed.adapter.fixture):
            inputs[f'input_{index}'] = value.view(np.uint16) if str(value.dtype) == 'bfloat16' else value
        np.savez(out / 'inputs.npz', **inputs)
        np.savez(out / 'expected.npz', **expected)
        check_hashes(hashes)
        if _compiler_inputs() != compiler:
            raise ValueError('compiler inputs changed during publication')
        prepared = dict(schema='atlas.penguin-session-preparation.v1', source=str(source), grouping=args.grouping,
                        sources=hashes, compiler_inputs=compiler, checkpoint=reference,
                        artifacts={str(out / name): digest(out / name) for name in
                                   ('inputs.npz', 'expected.npz', 'application/manifest.json',
                                    'application/deployment.json')},
                        atlas_commit=subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip(),
                        tracked_diff_sha256=sha256(subprocess.check_output(['git', '-C', ROOT, 'diff', 'HEAD'])).hexdigest())
        (out / 'prepared.json').write_text(json.dumps(prepared, indent=2) + '\n')
        del mixed, inputs, expected
    if args.compile_only:
        print(out / 'prepared.json')
        return
    deployment = json.loads((out / 'application/deployment.json').read_text())
    calls = [call for call in deployment['calls'] if call['placement'] == 'accelerator']
    phases = [phase for phase, count, _ in phase_launch_plan(source, calls) for _ in range(count)]
    result = replay(out / 'application', out / 'inputs.npz', out / 'expected.npz', out / 'replay',
                    launch_phases=phases)
    check_hashes(prepared['sources'])
    check_hashes(prepared['artifacts'])
    summary = dict(schema='atlas.penguin-tinyllama-session.v1', grouping=args.grouping, status=result['status'],
                   scope='Checkpoint replay and modeled device cycles; no silicon, TL100 or ELF claim',
                   original=result['cases']['original']['execution'], outputs_checked=len(result['cases']['original']['outputs']),
                   mutation_rejected=True, source_unchanged=True,
                   preparation_sha256=digest(out / 'prepared.json'), replay_sha256=digest(out / 'replay/replay.json'),
                   evaluator_sha256=digest(Path(__file__)))
    (out / 'session-replay.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
