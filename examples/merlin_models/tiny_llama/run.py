"""Run both complete native Atlas graphs against model2MLIR inputs and carry the live device cache."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from atlas_mlir_native.mixed import compile_mixed, load_mixed
from exporter import fx_export
from m2m.bundle import validate_bundle


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read_tokens(bundle, phase):
    with np.load(bundle / 'programs' / phase / 'inputs.npz') as inputs:
        return torch.from_numpy(inputs['input_ids'])


def run(args, executor):
    validate_bundle(args.bundle)
    bundle_sha = sha(args.bundle / 'bundle.json')
    policy_sha = sha(args.export / 'manifest.json')
    policy = json.loads((args.export / 'policy.json').read_text())
    manifest = json.loads((args.export / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if Path(name).name != name or sha(args.export / name) != expected['sha256']:
            raise ValueError(f'quantized export hash mismatch: {name}')
    sites = Counter(site['kind'] for site in policy['sites'].values() if site['status'] == 'quantized')
    expected_nodes = {'atlas.qlinear.default': sites['linear'], 'atlas.qk_matmul.default': sites['attention'],
                      'atlas.pv_matmul.default': sites['attention']}
    args.out.mkdir(exist_ok=False, parents=True)
    report = {'schema': 'atlas.oot.causal-inference.v1', 'status': 'running',
              'source_bundle_sha256': bundle_sha, 'source_export_sha256': policy_sha,
              'source_site_counts': dict(sites), 'phases': {}}
    cache = None
    prompt = read_tokens(args.bundle, 'prefill')
    for phase, directory in [('prefill', args.prefill), ('decode', args.decode)]:
        compiled = args.out / "mixed" / phase
        compile_mixed(directory, compiled, bundle_sha=bundle_sha, policy_sha=policy_sha, design=executor.design)
        program = load_mixed(directory, compiled)
        fixture = program.fixture
        inputs = list(fixture)
        if phase == 'prefill':
            if not torch.equal(fixture[0], prompt):
                raise ValueError("prefill fixture token IDs disagree with model2MLIR")
            cache = [t.clone() for t in fixture[4:]]
            if any(torch.count_nonzero(t).item() for t in cache):
                raise ValueError("prefill cache must be empty")
            pos = 0
            inputs = [*fixture[:4], *cache]
        else:
            pos = prompt.shape[1]
            inputs = [read_tokens(args.bundle, phase), *fixture[1:5], *cache]
        print(f'Entering {phase} graph', flush=True)
        with torch.no_grad():
            results, evidence = program.run(inputs, executor)
            logits, *updates = results
            fx_export.causal_cache_write(cache, updates, pos)
        counts = Counter(site['operation'] for site in evidence['device'])
        if counts != expected_nodes:
            raise ValueError(f"executed site inventory disagrees with declared policy: {counts} vs {expected_nodes}")
        output = {'logits': logits.contiguous(), 'cache': torch.stack(cache).contiguous()}
        result_path = args.out / f'{phase}.safetensors'
        save_file(output, str(result_path))
        expected = load_file(str(args.reference / f'{phase}.safetensors'))
        comparisons = {}
        for name, value in output.items():
            gold = expected[name]
            if value.dtype != gold.dtype or value.shape != gold.shape:
                raise ValueError(f"reference dtype/shape disagrees with {phase}/{name}")
            mismatches = int((value.view(torch.int16) != gold.view(torch.int16)).sum().item())
            comparisons[name] = {'words': value.numel(), 'bf16_words_differ': mismatches}
        report['phases'][phase] = {
            'inputs': inputs[0].tolist(), 'position': pos, 'layers': len(updates) // 2,
            'source_graph_sha256': sha(directory / 'model.pt2'), 'model2mlir_sha256': program.source_mlir_sha256,
            'mixed_program_sha256': program.program_sha256, 'region_counts': evidence['region_counts'],
            'regions_executed': evidence['regions_executed'],
            'verified_mlir_operations': evidence['verified_mlir_operations'], 'site_counts': dict(counts),
            'device_calls': evidence['device'], 'host_ops': dict(evidence['host']),
            'logits_shape': list(logits.shape), 'cache_shape': list(output['cache'].shape),
            'outputs_sha256': sha(result_path), 'reference_sha256': sha(args.reference / f'{phase}.safetensors'),
            'checks': comparisons, 'top_id': int(logits[0].argmax().item())}
        (args.out / 'progress.json').write_text(json.dumps(report, indent=2)+'\n')
        if any(row['bf16_words_differ'] for row in comparisons.values()):
            raise ValueError(f'{phase} differs from original reference_hw model47: {comparisons}')
    report['executor'] = executor.receipt()
    report['status'] = 'passed'
    (args.out / 'run.json').write_text(json.dumps(report, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser()
    for name in ('bundle', 'export', 'prefill', 'decode', 'reference', 'spec', 'cache', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    from atlas_mlir_native.model_executor import ModelExecutor
    executor = ModelExecutor(args.spec, args.cache)
    try:
        run(args, executor)
    finally:
        executor.close()


if __name__ == '__main__':
    main()
