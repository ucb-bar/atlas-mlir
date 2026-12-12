"""Export two FP8 MLPs, Linear(32, 32) then ReLU twice, for atlascc deploy.

Usage: python examples/export_two_mlp.py OUT
"""

import argparse
from pathlib import Path

import torch
from torch import nn

from atlas_mlir.torchao import activate


class TwoMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 32)

    def forward(self, x):
        return torch.relu(self.fc2(torch.relu(self.fc1(x))))


def build():
    return TwoMLP().to(torch.bfloat16)


def sample(seed):
    return (torch.randn(32, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed)),)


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
        raise ValueError("two-MLP export did not verify")
    make_bundle_manifest(args.out)


if __name__ == "__main__":
    main()
