"""Print the full-word chip-profile digests from a pinned atlas-torchao checkout."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


ATLAS_TORCHAO = "eea3faeedf42bf48673a353e86424443fd7990f4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas_torchao", type=Path, help="clean checkout with its pi0-quant and smolVLA-quant pins")
    checkout = parser.parse_args().atlas_torchao.resolve()
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != ATLAS_TORCHAO:
        parser.error(f"atlas-torchao must be at {ATLAS_TORCHAO}, found {revision}")

    os.environ["ATEN_CPU_CAPABILITY"] = "default"
    sys.path.insert(0, str(checkout / "src"))
    import numpy as np
    import torch

    print(f"torch {torch.__version__}")
    capability = torch.backends.cpu.get_cpu_capability()
    if capability != "DEFAULT":
        parser.error(f"torch CPU capability must be DEFAULT, found {capability}")

    from chip import chip_coverage, chip_ops
    from reference import ref_loader

    if (bad := ref_loader.check_pins()):
        parser.error(f"atlas-torchao reference checkout revisions differ: {bad}")
    torch.set_num_threads(1)
    router = SimpleNamespace(vpu=chip_ops.ChipVPU(), dec=chip_coverage._decomp())
    x = chip_ops.bf16_bits_to_f32(torch.arange(65536, dtype=torch.int32))
    outputs = {
        "tanh": router.vpu.tanh(x),
        "sqrt": router.vpu.sqrt(x),
        "reciprocal": router.vpu.rcp(x),
        "rsqrt": router.dec._vpu_rsqrt(router.vpu, x),
        "exp": router.vpu.exp(x),
        "exp2": router.vpu.exp2(x),
        "log2": router.vpu.log2(x),
        "log": chip_coverage._log(router, x),
        "neg": chip_coverage._neg(router, x),
        "pow2": chip_coverage._pow(router, torch.ops.aten.pow.Tensor_Scalar, "pow", (x, 2), {}),
        "pow3": chip_coverage._pow(router, torch.ops.aten.pow.Tensor_Scalar, "pow", (x, 3), {}),
        "gelu_none": chip_coverage._gelu(router, None, "gelu", (x,), {"approximate": "none"}),
        "pow_half": chip_coverage._pow(router, torch.ops.aten.pow.Tensor_Scalar, "pow", (x, 0.5), {}),
        "pow_neg1": chip_coverage._pow(router, torch.ops.aten.pow.Tensor_Scalar, "pow", (x, -1), {}),
        "pow_neg_half": chip_coverage._pow(router, torch.ops.aten.pow.Tensor_Scalar, "pow", (x, -0.5), {}),
        "silu": chip_coverage._silu(router, None, "silu", (x,), {}),
        "sigmoid": chip_coverage._sigmoid(router, x),
        "gelu_tanh": chip_coverage._gelu(router, None, "gelu", (x,), {"approximate": "tanh"}),
    }
    for name, output in outputs.items():
        words = chip_ops.f32_to_bf16_bits(output).numpy().astype(np.dtype("<u2"))
        print(name, sha256(words.tobytes()).hexdigest())


if __name__ == "__main__":
    main()
