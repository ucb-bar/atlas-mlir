"""Export a small BF16 qlinear-to-activation kit for atlascc deploy.

Usage: python examples/export_qlinear_activation.py {silu,gelu_none,gelu_tanh} OUT
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from atlas_mlir.torchao import activate


class ActivationKit(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.linear = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(32, dtype=torch.bfloat16))

    def forward(self, x):
        hidden = self.linear(x)
        if self.name == "silu":
            return F.silu(hidden)
        return F.gelu(hidden, approximate=self.name.removeprefix("gelu_"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("activation", choices=("silu", "gelu_none", "gelu_tanh"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    activate()
    from scripts.tile_flow.export_module import export_module
    from scripts.tile_flow.make_bundle_manifest import main as make_bundle_manifest

    torch.set_num_threads(1)
    x = torch.linspace(1, -1, 1024, dtype=torch.bfloat16).reshape(32, 32)
    samples = [(x,), (x.flip(0),)]

    def factory():
        return ActivationKit(args.activation)

    result = export_module(factory, samples, samples, algo="atlas_v1_awq_tile_static", out_dir=args.out)
    if not result["ok"]:
        raise ValueError("activation kit export did not verify")
    make_bundle_manifest(args.out)


if __name__ == "__main__":
    main()
