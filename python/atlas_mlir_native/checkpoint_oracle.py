"""Execute the independent, full upstream reference_hw topology with the pinned model47 IPT conversion."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM
from exporter import fx_export as fx
from mxu.accum_torch import ipt_linear_bits, decode_output_bits, OUT_BF16
from reference.ref_profile import quantize_reference
from reference.ref_attention import patch_attention

from .export_loader import SESSION_EXPORT, SESSION_SOURCES, _hash, _json, _member

class SourceIPT:
    def __init__(self):
        self.calls = 0

    def __call__(self, x, w, b=None, static=False):
        self.calls += 1
        bits = ipt_linear_bits(x, w, b, variant="model47", compile=True)
        return decode_output_bits(bits, OUT_BF16)

def read_inputs(bundle, manifest, phase):
    row, = (row for row in manifest['programs'] if row['name'] == phase)
    path = _member(bundle, f'programs/{phase}/inputs.npz')
    if row['dir'] != f'programs/{phase}' or _hash(path) != row['files']['inputs.npz']['sha256']:
        raise ValueError(f'workload input binding mismatch for {phase}')
    return np.load(path, allow_pickle=False)

def main():
    parser = argparse.ArgumentParser()
    for name in ('checkpoint', 'bundle', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    root = args.bundle.parent
    sources = {name: _hash(_member(root, name)) for name in SESSION_SOURCES}
    bundle = _json(_member(args.bundle, 'bundle.json'))
    exported = _json(_member(root, SESSION_EXPORT))
    checkpoint_sha256 = _hash(args.checkpoint / 'model.safetensors')
    if checkpoint_sha256 != exported['model']['checkpoint']['files']['model.safetensors']['sha256']:
        raise ValueError('quantized export comes from a different checkpoint')
    args.out.mkdir(exist_ok=False)
    checkpoint = AutoModelForCausalLM.from_pretrained(str(args.checkpoint), dtype=torch.bfloat16, local_files_only=True).eval()
    with read_inputs(args.bundle, bundle, 'prefill') as inputs:
        prompt = torch.from_numpy(inputs['input_ids'])
    with read_inputs(args.bundle, bundle, 'decode') as inputs:
        token = torch.from_numpy(inputs['input_ids'])
        capacity = inputs['kv_cache'].shape[-2]
    geometry = fx.causal_geometry(checkpoint, capacity, prompt.shape[1])
    source = SourceIPT()
    snapshots = {}
    torch._dynamo.config.recompile_limit = 64
    started = time.monotonic()
    with torch.no_grad():
        linear = quantize_reference(checkpoint, skip=('lm_head',), fm_factory=lambda: source)
        attention = patch_attention(checkpoint, fm_factory=lambda: source)
        cache = fx.causal_empty_cache(geometry)
        rope = fx.causal_rope_tables(checkpoint, geometry.capacity)
        for phase, boundary, arguments, pos in (
            ('prefill', fx.CausalPrefill, lambda: fx.causal_prefill_inputs(prompt, rope, cache), 0),
            ('decode', fx.CausalDecodeStep, lambda: fx.causal_step_inputs(token, prompt.shape[1], capacity, rope, cache), prompt.shape[1])):
            print('Starting',phase,flush=True)
            logits, *updates = boundary(checkpoint).eval()(*arguments())
            fx.causal_cache_write(cache, updates, pos)
            snapshot = args.out / f'{phase}.safetensors'
            save_file({'logits': logits.contiguous(), 'cache': torch.stack(cache).contiguous()}, str(snapshot))
            snapshots[phase] = _hash(snapshot)
            print(phase, source.calls, time.monotonic()-started, flush=True)
    if any(_hash(_member(root, name)) != expected for name, expected in sources.items()):
        raise ValueError('checkpoint reference sources changed during evaluation')
    report = {'oracle': 'upstream reference_hw RefQuantLinear + patched attention, ipt_linear_bits variant=model47',
              'source_linear_sites': linear['quantized'], 'source_attention_sites': len(attention),
              'reference_contractions': source.calls, 'checkpoint': str(args.checkpoint),
              'checkpoint_sha256': checkpoint_sha256, 'source_sha256': sources, 'snapshot_sha256': snapshots,
              'evaluator_sha256': _hash(Path(__file__)),
              'layers': geometry.layers, 'vocab': geometry.vocab, 'capacity': capacity,
              'input_ids': {'prefill': prompt.tolist(), 'decode': token.tolist()},
              'host_boundaries': ['CausalPrefill', 'CausalDecodeStep']}
    (args.out / 'reference.json').write_text(json.dumps(report, indent=2)+'\n')
if __name__ == '__main__':
    main()
