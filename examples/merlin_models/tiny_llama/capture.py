"""Capture verified, native prefill and decode graphs on the model2MLIR workload's inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from exporter import fx_export, load_quantized
from exporter.quant_export import sha256_file


def main():
    parser = argparse.ArgumentParser()
    for name in ('checkpoint', 'export', 'bundle', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('phase', choices=('prefill', 'decode'))
    args = parser.parse_args()
    workload = json.loads((args.bundle / 'bundle.json').read_text())['workload']
    if args.checkpoint.name != workload['params']['checkpoint']['revision']:
        raise ValueError("expected the repository snapshot declared by the model2MLIR workload")
    with np.load(args.bundle / 'programs/prefill/inputs.npz') as data:
        tokens = torch.from_numpy(data['input_ids'])
    with np.load(args.bundle / 'programs/decode/inputs.npz') as data:
        capacity = data['kv_cache'].shape[-2]
    policy = json.loads((args.export / 'policy.json').read_text())
    model, _, manifest = load_quantized.load_quantized(
        str(args.checkpoint), str(args.export), 'cpu', mode='ref_conv', seqlen=capacity)
    if manifest['model']['checkpoint']['files']['model.safetensors']['sha256'] != sha256_file(args.checkpoint / 'model.safetensors'):
        raise ValueError("quantized export comes from a different checkpoint")
    geom = fx_export.causal_geometry(model, capacity, tokens.shape[1])
    boundary_type = fx_export.CausalPrefill if args.phase == 'prefill' else fx_export.CausalDecodeStep
    boundary = boundary_type(model).eval()
    prompts = torch.cat((tokens, tokens.roll(1, -1)))
    with torch.no_grad():
        cases = fx_export.causal_phase_cases(
            model, boundary, geom, workload['seed'], 'cpu', count=2, steps=(0, 0), prompts=prompts)
        provenance = {
            'model2mlir_bundle_sha256': sha256_file(args.bundle / 'bundle.json'),
            'source_export_sha256': sha256_file(args.export / 'manifest.json'),
            'phase': args.phase,
        }
        report = fx_export.capture_fx(
            boundary, cases, args.out, policy=policy, native_fp8='uint8',
            strict=True, fresh_process=False, provenance=provenance)
    print(json.dumps({'status': report['status'], 'phase': args.phase}))


if __name__ == '__main__':
    main()
