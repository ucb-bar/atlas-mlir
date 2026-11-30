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

class SourceIPT:
    def __init__(self):
        self.calls = 0

    def __call__(self, x, w, b=None, static=False):
        self.calls += 1
        bits = ipt_linear_bits(x, w, b, variant="model47", compile=True)
        return decode_output_bits(bits, OUT_BF16)

def read_tokens(bundle, phase):
    with np.load(bundle / 'programs' / phase / 'inputs.npz') as phase_data:
        return torch.from_numpy(phase_data['input_ids'])

def main():
    parser = argparse.ArgumentParser()
    for name in ('checkpoint', 'bundle', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    checkpoint = AutoModelForCausalLM.from_pretrained(str(args.checkpoint), dtype=torch.bfloat16, local_files_only=True).eval()
    prompt = read_tokens(args.bundle, 'prefill')
    token = read_tokens(args.bundle, 'decode')
    with np.load(args.bundle / 'programs/decode/inputs.npz') as inputs:
        capacity = inputs['kv_cache'].shape[-2]
    geometry = fx.causal_geometry(checkpoint, capacity, prompt.shape[1])
    source = SourceIPT()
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
            save_file({'logits': logits.contiguous(), 'cache': torch.stack(cache).contiguous()}, str(args.out / (phase+'.safetensors')))
            print(phase, source.calls, time.monotonic()-started, flush=True)
    report = {'oracle': 'upstream reference_hw RefQuantLinear + patched attention, ipt_linear_bits variant=model47',
              'source_linear_sites': linear['quantized'], 'source_attention_sites': len(attention),
              'reference_contractions': source.calls, 'checkpoint': str(args.checkpoint),
              'layers': geometry.layers, 'vocab': geometry.vocab, 'capacity': capacity,
              'input_ids': {'prefill': prompt.tolist(), 'decode': token.tolist()},
              'host_boundaries': ['CausalPrefill', 'CausalDecodeStep']}
    (args.out / 'reference.json').write_text(json.dumps(report, indent=2)+'\n')
if __name__ == '__main__':
    main()
