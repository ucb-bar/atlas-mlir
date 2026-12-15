"""Export a calibrated two-panel BF16 Linear through Merlin and TorchAO."""

import argparse
from pathlib import Path

import torch

from atlas_mlir_native.torchao_linear import export_linear


def example():
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64)).bfloat16().eval()
    with torch.no_grad():
        model[0].weight[32:].mul_(4)
    samples = [(torch.randn(32, 32, dtype=torch.bfloat16),) for _ in range(2)]
    return model, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export_linear(*example(), args.spec, args.out)
