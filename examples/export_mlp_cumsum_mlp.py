"""Export two FP8 MLPs with a host-only cumsum between them for atlascc deploy.

Usage: python examples/export_mlp_cumsum_mlp.py OUT
"""

import argparse
from pathlib import Path

import torch
from torch import nn

from atlas_mlir.torchao import activate


class MLPCumsumMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 32)

    def forward(self, x):
        return torch.relu(self.fc2(torch.cumsum(torch.relu(self.fc1(x)), dim=-1)))


def build():
    module = MLPCumsumMLP().to(torch.bfloat16)
    generator = torch.Generator().manual_seed(17)
    for linear in (module.fc1, module.fc2):
        with torch.no_grad():
            linear.weight.copy_(torch.randn(32, 32, generator=generator, dtype=torch.float64) * 32 ** -0.5)
            linear.bias.copy_(torch.randn(32, generator=generator, dtype=torch.float64) * 32 ** -0.5)
    return module


def sample(seed):
    return (torch.randn(32, 32, generator=torch.Generator().manual_seed(seed), dtype=torch.float64).to(torch.bfloat16),)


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
        raise ValueError("MLP cumsum MLP export did not verify")
    make_bundle_manifest(args.out)


if __name__ == "__main__":
    main()
