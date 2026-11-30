"""Capture a model47 section and verify its frontend quantization and raw instruction boundary."""

import hashlib
import importlib.util
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from .mxu1_lane import mxu1_cap448_lane
from .pack_lane import pack_bf16_lane

MAPPING = "mxu1_matmul"
POLICY = "mxu1-model47-e4m3-cap448-anchor-bf16-seeded-ordered-v1"
EXPORTER_REVISION = "6400f1258dadc7c14ce623320062adda42cd826f"
EXPORTER_FILE = "src/reference/ref_numerics.py"
EXPORTER_SHA256 = "3d9c8c4284121c6f8b71b75643619b61669796597112cd1969173223eedea470"
IPT_FILE = "src/mxu/accum_torch.py"
IPT_SHA256 = "68eebd2333ce30c6cc29d9a02308e37ee98646a7fc1941d70e88c3e015e525a9"


def _exporter_module(filename, digest):
    """Load a standalone arithmetic implementation from the pinned exporter."""
    root = os.environ.get("ATLAS_TORCHAO_ROOT")
    if root is None:
        root = Path.home() / ".cache" / "atlas-mlir" / "atlas-torchao" / EXPORTER_REVISION
    path = Path(root) / filename
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"expected {filename} from atlas-torchao {EXPORTER_REVISION} in {root}")
    spec = importlib.util.spec_from_file_location(f"atlas_exporter_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recipe(design):
    from merlin.compiler.interface.tiles import contract_digest

    return {"schema": "merlin.oot.tile_recipe.v1", "mapping": MAPPING,
            "design_sha256": design.sha256, "contract_sha256": contract_digest(design, MAPPING),
            "precision_authorization": POLICY, "quantizer": "atlas-torchao.ref_numerics.quantize",
            "granularity": "tensor", "scale_rule": "ref"}


class QuantizePair(torch.nn.Module):
    """Capture an admitted per-tensor exponent pair for replay on the logical float32 panels."""

    def __init__(self, lhs_exp, rhs_exp):
        super().__init__()
        self.lhs_scale = math.ldexp(1., -lhs_exp)
        self.rhs_scale = math.ldexp(1., -rhs_exp)

    @staticmethod
    def encode(value, scale):
        from torchao.float8.float8_utils import to_fp8_saturated

        x = value.to(torch.bfloat16).float()
        y = x * scale
        # A carry from the top half-ulp at exponent -7 can produce a normal.
        # The hardware rounds the hidden significand before testing the exponent.
        # BF16 subnormals and either sign of source zero always pack to +0.
        keep = (x.abs() >= 2.**-126) & (y.abs() >= 1.9375 * 2.**-7)
        return to_fp8_saturated(torch.where(keep, y, torch.zeros_like(y)), torch.float8_e4m3fn)

    def forward(self, lhs, rhs):
        return self.encode(lhs, self.lhs_scale), self.encode(rhs.transpose(0, 1), self.rhs_scale)


def reference_tile(lhs, rhs, seed=None):
    """Independent raw output words from PR53's ordered K32 integer oracle."""
    if any(x.dtype != torch.float8_e4m3fn or tuple(x.shape) != (32, 32) for x in (lhs, rhs)):
        raise ValueError("MXU1 expects two physical 32x32 E4M3FN panels")
    a, b = (x.contiguous().view(torch.uint8).tolist() for x in (lhs, rhs))
    if seed is None:
        seeds = [[0] * 32 for _ in range(32)]
    else:
        if seed.dtype != torch.bfloat16 or tuple(seed.shape) != (32, 32):
            raise ValueError("MXU1 continuation expects a 32x32 BF16 seed")
        seeds = seed.contiguous().view(torch.uint16).tolist()
    result = [[mxu1_cap448_lane(row, col, seeds[m][n]) for n, col in enumerate(b)] for m, row in enumerate(a)]
    return torch.tensor(result, dtype=torch.uint16).view(torch.bfloat16)


def abstract_tile(lhs, rhs, seed=None):
    return lhs.new_empty((lhs.shape[0], rhs.shape[0]), dtype=torch.bfloat16)


def register_tile(design):
    """Register the checked recipe's eager and abstract semantics, including for PT2 replay."""
    from m2m.contract_tile import register_implementation

    identity = (design.name, MAPPING, design.sha256, recipe(design)["contract_sha256"])
    register_implementation(*identity, reference_tile, fake=abstract_tile)
    return identity


def _inputs(lhs, rhs):
    values = tuple(np.asarray(x) for x in (lhs, rhs))
    if any(x.dtype != np.float32 or x.shape != (32, 32) or not np.isfinite(x).all() for x in values):
        raise ValueError("model47 section requires two finite logical float32 32x32 panels")
    args = tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in values)
    if any(not torch.isfinite(x.bfloat16()).all() for x in args):
        raise ValueError("finite input overflowed the BF16 source conversion")
    return args


def quantize_section(lhs, rhs, directory):
    """Run the selected exporter and independently compare TorchAO, model2MLIR and RTL pack."""
    from m2m import convert
    from merlin.verification.reference import evaluate, parse

    args = _inputs(lhs, rhs)
    ref = _exporter_module(EXPORTER_FILE, EXPORTER_SHA256)
    physical = (args[0], args[1].T.contiguous())
    encoded = [ref.quantize(x) for x in physical]
    exponents = [int(exp.item()) for _, exp in encoded]
    exponent_sum = sum(exponents)
    if not all(-127 <= exp <= 127 for exp in exponents) or not -133 <= exponent_sum <= 127:
        raise ValueError("operand or paired exponent outside model47 contract")
    model = QuantizePair(*exponents)
    program = torch.export.export(model, args)
    converted = convert(program, args)
    converted.module.verify()
    if any(op.name == "func.call" for op in converted.module.walk()):
        raise ValueError("unlowered operation in the quantizer")
    actual = program.module()(*args)
    ir_results = evaluate(parse(converted.mlir_text), [t.numpy() for t in args])
    for ((expected, _), operand, exp, bytes_, ir) in zip(encoded, physical, exponents, actual, ir_results, strict=True):
        source = operand.bfloat16().contiguous().view(torch.uint16).numpy()
        rtl = np.array([pack_bf16_lane(int(x), exp + 127) for x in source.flat], dtype=np.uint8).reshape(source.shape)
        for checked in (rtl, bytes_.contiguous().view(torch.uint8).numpy(), ir.view(np.uint8)):
            np.testing.assert_array_equal(checked, expected.numpy(), strict=True)
    torch.export.save(program, directory / "quantizer.pt2")
    (directory / "quantizer.mlir").write_text(converted.mlir_text)
    return actual, exponents


def _restore(raw, exponent_sum):
    """Check the admitted exponent restoration, including finite/nonzero underflow."""
    raw_words = raw.contiguous().view(torch.uint16).numpy()
    raw_exp = (raw_words >> 7) & 255
    nz = raw_words != 0
    if np.any(nz & ((raw_exp == 0) | (raw_exp == 255))):
        raise ValueError("raw MXU1 output is outside finite normal or positive zero")
    exp = raw_exp.astype(np.int32) + exponent_sum
    if np.any(nz & ((exp <= 0) | (exp >= 255))):
        raise ValueError("restoration would leave the admitted finite normal BF16 domain")
    return np.where(nz, (raw_words & 0x807f) | (exp.astype(np.uint16) << 7), 0).astype(np.uint16)


def capture(oot, design, lhs, rhs, directory):
    """Create a complete post-quantization source and independent expected words."""
    from merlin.oot.repository.hooks import admit_recipe

    body = recipe(design)
    schemes = json.loads((Path(oot) / "global-opt/quantization/schemes.json").read_text())
    reasons = admit_recipe(schemes, body)
    if reasons:
        raise ValueError("; ".join(reasons))
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
        destination = Path(staging) / "capsule"
        destination.mkdir()
        report = _capture(design, body, lhs, rhs, destination)
        destination.rename(directory)
    return report


def _capture(design, body, lhs, rhs, directory):
    from m2m import convert
    from m2m.contract_tile import tile

    args, exponents = quantize_section(lhs, rhs, directory)
    identity = register_tile(design)

    class Product(torch.nn.Module):
        def forward(self, a, w):
            return tile(a, w, *identity)

    program = torch.export.export(Product(), args)
    converted = convert(program, args)
    converted.module.verify()
    raw = program.module()(*args)
    # The current b97b2f5 RTL normalizes short sums. The exporter's default
    # "numba" IPT semantics include that correction; the historical "model47"
    # variant of accum_torch predates it and omits short-sum normalization.
    ipt = _exporter_module(IPT_FILE, IPT_SHA256)
    a, w = (op.contiguous().view(torch.uint8) for op in args)
    upstream = ipt.ipt_linear_bits(a, w, vec_len=32, variant="numba", compile=False)
    np.testing.assert_array_equal(upstream.to(torch.uint16).numpy(), raw.view(torch.uint16).numpy(), strict=True)
    restored = _restore(raw, sum(exponents))
    torch.export.save(program, directory / "program.pt2")
    (directory / "program.mlir").write_text(converted.mlir_text)
    (directory / "recipe.json").write_text(json.dumps(body, indent=2) + "\n")
    np.savez(directory / "tensors.npz", lhs=lhs, rhs=rhs,
             lhs_fp8=args[0].contiguous().view(torch.uint8).numpy(), rhs_fp8=args[1].contiguous().view(torch.uint8).numpy(),
             lhs_exponent=np.int32(exponents[0]), rhs_exponent=np.int32(exponents[1]),
             result_bf16=raw.contiguous().view(torch.uint16).numpy(), restored_bf16=restored)
    report = {"mapping": MAPPING, "contract_sha256": body["contract_sha256"],
              "atlas_torchao_revision": EXPORTER_REVISION, "exporter_file_sha256": EXPORTER_SHA256,
              "exporter_ipt_sha256": IPT_SHA256, "exporter_ipt_variant": "numba",
              "checked_exporter_ipt_words": raw.numel(), "scale_exponents": exponents, "scale_granularity": "one per section operand",
              "checked_operand_bytes": sum(x.numel() for x in args), "raw_reference_words": raw.numel(),
              "quantizer": "TorchAO export and interpreted model2MLIR agree with exporter and RTL pack",
              "model47_source": "exported and converted", "restoration": "host, after raw instruction",
              "full_model_accuracy": "unmeasured"}
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
