"""Compile and reload an anonymous matrix product plus bias under two precision policies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from atlas_mlir_native.mixed import compile_mixed, load_mixed
from atlas_mlir_native.model_executor import ModelExecutor
from atlas_mlir_native.mxu1_capture import recipe
from m2m import convert


class Computation(torch.nn.Module):
    def forward(self, lhs, rhs, offset):
        return torch.mm(lhs, rhs) + offset


def main(spec, cache, out):
    out.mkdir(exist_ok=False, parents=True)
    args = (torch.tensor([[1., 2.], [2., -1.]]), torch.tensor([[3., 1.], [1., 2.]]),
            torch.tensor([1., -1.]))
    graph = Computation()
    source = out / "source.mlir"
    source.write_text(convert(graph, args).mlir_text)
    executor = ModelExecutor(spec, cache)
    try:
        for name, policy in (("host", None), ("mixed", recipe(executor.design))):
            directory = out / name
            compile_mixed(source, directory, design=executor.design, recipe=policy)
            compiled = load_mixed(source, directory)
            values, evidence = compiled.run([x.numpy() for x in args], executor)
            np.testing.assert_array_equal(values, graph(*args).numpy())
            expected = int(policy is not None)
            if evidence["region_counts"].get("device", 0) != expected or not evidence["region_counts"].get("host"):
                raise ValueError(f"unexpected compiled placement under {name}: {evidence['region_counts']}")
            check = {"program_sha256": compiled.program_sha256, "region_counts": evidence["region_counts"],
                     "result": values.tolist(), "exact": True, "execution": executor.receipt()}
            (directory / "result.json").write_text(json.dumps(check, indent=2) + "\n")
            print(f"{name} {evidence['region_counts']} {values.tolist()}")
    finally:
        executor.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    main(args.spec, args.cache, args.out)
