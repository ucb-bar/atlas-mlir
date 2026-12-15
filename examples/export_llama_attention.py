"""Export one Llama attention layer at reduced width for atlascc deploy.

Usage: python examples/export_llama_attention.py OUT
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention

from atlas_mlir.torchao import activate

SEQ, HEAD_DIM = 64, 64


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        config = LlamaConfig(hidden_size=128, num_attention_heads=2, num_key_value_heads=2, head_dim=HEAD_DIM,
                             attention_bias=False, max_position_embeddings=SEQ)
        config._attn_implementation = "eager"
        self.attn = LlamaAttention(config, layer_idx=0)

    def forward(self, x, cos, sin, mask):
        return self.attn(x, (cos[0, 0][None], sin[0, 0][None]), mask)[0]


def build():
    module = Attention().to(torch.bfloat16)
    generator = torch.Generator().manual_seed(7)
    for linear in (module.attn.q_proj, module.attn.k_proj, module.attn.v_proj, module.attn.o_proj):
        rows, cols = linear.weight.shape
        panel = torch.arange(rows) // 32 % 3 - 1
        scale = torch.exp2(torch.randn(rows, generator=generator, dtype=torch.float64) + panel) * cols ** -0.5
        with torch.no_grad():
            linear.weight.copy_(torch.randn(rows, cols, generator=generator, dtype=torch.float64) * scale[:, None])
    return module


def sample(seed):
    inv = 1.0 / 10000.0 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM)
    freqs = torch.outer(torch.arange(SEQ, dtype=torch.float64), inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    mask = torch.full((SEQ, SEQ), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16).triu(1)
    x = torch.randn(1, SEQ, 128, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).to(torch.bfloat16)
    return x, emb.cos()[None, None].to(torch.bfloat16), emb.sin()[None, None].to(torch.bfloat16), mask[None, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    activate()
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    torch.set_num_threads(1)
    torch.manual_seed(17)
    samples = [sample(seed) for seed in (41, 42)]
    result = export_module(build, samples, samples, algo="atlas_v1_awq_tile_static", out_dir=args.out)
    if not result["ok"]:
        raise ValueError("attention export did not verify")
    make_bundle_manifest(args.out)


if __name__ == "__main__":
    main()
