"""Capture a contraction section and verify its frontend quantization and raw instruction boundary."""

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
from .tile_abi import MAPPING

POLICY = "mxu1-model47-e4m3-cap448-anchor-bf16-seeded-ordered-v1"
POLICIES = {MAPPING: POLICY, "mxu0_matmul": "mxu0-systolic-e4m3-cap448-step-rne-bf16-seeded-ordered-v1"}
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


def recipe(design, mapping=MAPPING):
    from merlin.compiler.interface.tiles import contract_digest

    return {"schema": "merlin.oot.tile_recipe.v1", "mapping": mapping,
            "design_sha256": design.sha256, "contract_sha256": contract_digest(design, mapping),
            "precision_authorization": POLICIES[mapping], "quantizer": "atlas-torchao.ref_numerics.quantize",
            "granularity": "tensor", "scale_rule": "ref"}


class QuantizePair(torch.nn.Module):
    """Capture an admitted per-tensor exponent pair for replay on the logical float32 panels."""

    def __init__(self, lhs_exp, rhs_exp, padding=0):
        super().__init__()
        self.padding = padding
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
        fp8 = torch.finfo(torch.float8_e4m3fn)
        round_to_normal = fp8.smallest_normal * (1. - fp8.eps / 4.)
        keep = (x.abs() >= torch.finfo(torch.bfloat16).smallest_normal) & (y.abs() >= round_to_normal)
        return to_fp8_saturated(torch.where(keep, y, torch.zeros_like(y)), torch.float8_e4m3fn)

    def forward(self, lhs, rhs):
        w = rhs.transpose(0, 1)
        if self.padding:
            lhs = torch.ops.aten.constant_pad_nd.default(lhs, [0, self.padding], 0.)
            w = torch.ops.aten.constant_pad_nd.default(w, [0, self.padding], 0.)
        return self.encode(lhs, self.lhs_scale), self.encode(w, self.rhs_scale)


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


def register_tile(design, mapping=MAPPING):
    """Use the same eager and abstract functions for capture and workload replay."""
    from .tile_reference import register_tile as register_reference

    kind = "atlas_anchored_fp8_bf16" if mapping == MAPPING else "ordered_fp8_bf16"
    return register_reference(recipe(design, mapping), {"kind": kind, "unit": design.name})


def _inputs(lhs, rhs):
    values = tuple(np.asarray(x) for x in (lhs, rhs))
    if any(x.ndim != 2 or x.dtype != np.float32 or not np.isfinite(x).all() for x in values):
        raise ValueError("model47 expects finite rank-two logical float32 operands")
    lhs, rhs = values
    if lhs.shape[1] != rhs.shape[0] or lhs.shape[1] < 1 or lhs.shape[0] < 32 or rhs.shape[1] < 32:
        raise ValueError("incompatible input shapes for a full 32x32 output panel")
    args = tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in values)
    if any(not torch.isfinite(x.bfloat16()).all() for x in args):
        raise ValueError("finite input overflowed the BF16 source conversion")
    return args


def _observe(source, operands, scale):
    exponents = tuple(int(source.po2_scale_exp(value).item()) for value in operands)
    if (not all(scale["exponent"][0] <= exponent <= scale["exponent"][1] for exponent in exponents)
            or not scale["sum"][0] <= sum(exponents) <= scale["sum"][1]):
        raise ValueError("operand or paired exponent outside the section contract")
    return exponents


class CalibratedMatmul(torch.nn.Module):
    """An Atlas output tile with a scale observed across each complete K dimension."""

    def __init__(self, design, lhs, rhs):
        super().__init__()
        operands = _inputs(lhs, rhs)
        self.identity = register_tile(design)
        self.depth = operands[0].shape[1]
        source = _exporter_module(EXPORTER_FILE, EXPORTER_SHA256)
        self.exponents = _observe(source, operands, design.reduction_policy(MAPPING)["scale"])
        self.pack = QuantizePair(*self.exponents, -self.depth % 32)
        self.restore_scale = math.ldexp(1., sum(self.exponents))

    def forward(self, lhs, rhs):
        from m2m.contract_tile import tile

        finite = torch.isfinite(lhs.bfloat16()).all() & torch.isfinite(rhs.bfloat16()).all()
        torch._assert_async(finite, "Atlas MXU1 requires finite BF16 source operands")
        a, w = self.pack(lhs, rhs)
        operands = [(a[:, k:k + 32].contiguous(), w[:, k:k + 32].contiguous())
                    for k in range(0, self.depth, 32)]
        result = None
        for activation, weight in operands:
            result = tile(activation, weight, *self.identity, result)
        raw_normal = torch.isfinite(result) & (result.abs() >= torch.finfo(torch.bfloat16).smallest_normal)
        torch._assert_async(torch.where(result == 0, True, raw_normal).all(),
                            "Atlas MXU1 readout requires finite normal BF16 or zero")
        restored = (result.float() * self.restore_scale).bfloat16()
        normal = torch.isfinite(restored) & (restored.abs() >= torch.finfo(torch.bfloat16).smallest_normal)
        torch._assert_async(torch.where(result == 0, restored == 0, normal).all(),
                            "Atlas MXU1 restoration requires finite normal BF16 or zero")
        return restored

    def _check(self, node):
        if len(node.args) != 2 or node.kwargs:
            return "expected two positional matmul operands"
        for arg, shape in zip(node.args, ((32, self.depth), (self.depth, 32)), strict=True):
            value = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
            if (not isinstance(value, torch.Tensor) or value.shape != shape
                    or value.dtype != torch.float32 or value.device.type != "cpu"):
                return f"expected a calibrated CPU FP32 operand of shape {shape}"
        return None

    @staticmethod
    def linear_config(design, mapping, model, samples):
        from .torchao_linear import linear_config

        return linear_config(design, mapping, model, samples)

    def quantizer(self):
        from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule

        return AuthoredQuantizer([
            AuthoredRule(torch.ops.aten.matmul.default, self, self._check, "atlas.mxu1_matmul", torch.bfloat16),
        ])


def quantize_section(lhs, rhs, directory, *, full_reduction=False, scale_policy=None):
    """Observe both complete operands, then compare three paths on the chosen output window."""
    from m2m import convert
    from merlin.verification.reference import evaluate, parse

    parents = _inputs(lhs, rhs)
    if not full_reduction and any(tuple(x.shape) != (32, 32) for x in parents):
        raise ValueError("single-instruction capture requires two 32x32 panels")
    ref = _exporter_module(EXPORTER_FILE, EXPORTER_SHA256)
    # Transposition does not change scalar amax. Observe before slicing rows or K.
    exponents = list(_observe(ref, parents, scale_policy or {"exponent": [-127, 127], "sum": [-133, 127]}))
    args = parents[0][:32].contiguous(), parents[1][:, :32].contiguous()
    padding = -args[0].shape[1] % 32
    physical = [torch.nn.functional.pad(x, (0, padding)) for x in (args[0], args[1].T)]
    model = QuantizePair(*exponents, padding)
    program = torch.export.export(model, args)
    converted = convert(program, args)
    converted.module.verify()
    if any(op.name == "func.call" for op in converted.module.walk()):
        raise ValueError("unlowered operation in the quantizer")
    actual = program.module()(*args)
    ir_results = evaluate(parse(converted.mlir_text), [t.numpy() for t in args])
    for operand, exp, bytes_, ir in zip(physical, exponents, actual, ir_results, strict=True):
        expected = ref.e4m3_vpack(operand, exp)
        source = operand.bfloat16().contiguous().view(torch.uint16).numpy()
        rtl = np.array([pack_bf16_lane(int(x), exp + 127) for x in source.flat], dtype=np.uint8).reshape(source.shape)
        for checked in (rtl, bytes_.contiguous().view(torch.uint8).numpy(), ir.view(np.uint8)):
            np.testing.assert_array_equal(checked, expected.numpy(), strict=True)
    torch.export.save(program, directory / "quantizer.pt2")
    (directory / "quantizer.mlir").write_text(converted.mlir_text)
    return actual, exponents


def instruction_inputs(activation, weight):
    """Pack physical [32, padded K] FP8 arrays as alternating instruction operands."""
    if (activation.shape != weight.shape or activation.ndim != 2 or activation.shape[0] != 32
            or activation.shape[1] == 0 or activation.shape[1] % 32
            or any(x.dtype != torch.float8_e4m3fn for x in (activation, weight))):
        raise ValueError("expected a pair of zero-padded physical FP8 operand windows")
    return tuple(x[:, offset:offset + 32].contiguous() for offset in range(0, activation.shape[1], 32)
                 for x in (activation, weight))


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


def capture(oot, design, lhs, rhs, directory, *, mapping=MAPPING, full_reduction=False):
    """Create a complete post-quantization source and independent expected words."""
    from merlin.oot.repository.hooks import admit_recipe

    body = recipe(design, mapping)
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
        report = _capture(design, body, lhs, rhs, destination, full_reduction)
        destination.rename(directory)
    return report


def _capture(design, body, lhs, rhs, directory, full_reduction):
    from m2m import convert
    from m2m.contract_tile import tile

    mapping = body["mapping"]
    encoded, exponents = quantize_section(lhs, rhs, directory, full_reduction=full_reduction,
                                         scale_policy=design.reduction_policy(mapping).get("scale"))
    args = instruction_inputs(*encoded)
    identity = register_tile(design, mapping)

    class Product(torch.nn.Module):
        def forward(self, a, w, *following):
            partial = tile(a, w, *identity)
            for i in range(0, len(following), 2):
                partial = tile(following[i], following[i + 1], *identity, partial)
            return partial

    program = torch.export.export(Product(), args)
    converted = convert(program, args)
    converted.module.verify()
    if converted.opaque_calls:
        raise ValueError("unlowered operation in the contracted product")
    raw = program.module()(*args)
    # The RTL normalizes short sums. The exporter's default
    # "numba" IPT semantics include that correction; the historical "model47"
    # variant of accum_torch predates it and omits short-sum normalization.
    arithmetic = _exporter_module(IPT_FILE, IPT_SHA256)
    a, w = (op.contiguous().view(torch.uint8) for op in encoded)
    if mapping == MAPPING:
        upstream = arithmetic.ipt_linear_bits(a, w, vec_len=32, variant="numba", compile=False)
        evidence = dict(exporter_ipt_sha256=IPT_SHA256, exporter_ipt_variant="numba",
                        checked_exporter_ipt_words=raw.numel(), model47_source="exported and converted")
    else:
        upstream = arithmetic.sa_linear_bits(a, w, compile=False)
        evidence = dict(exporter_sa_sha256=IPT_SHA256, checked_exporter_sa_words=raw.numel())
    np.testing.assert_array_equal(upstream.to(torch.uint16).numpy(), raw.view(torch.uint16).numpy(), strict=True)
    restored = _restore(raw, sum(exponents))
    torch.export.save(program, directory / "program.pt2")
    (directory / "program.mlir").write_text(converted.mlir_text)
    (directory / "recipe.json").write_text(json.dumps(body, indent=2) + "\n")
    np.savez(directory / "tensors.npz", lhs=lhs[:32], rhs=rhs[:, :32],
             lhs_fp8=a.numpy(), rhs_fp8=w.numpy(),
             lhs_exponent=np.int32(exponents[0]), rhs_exponent=np.int32(exponents[1]),
             result_bf16=raw.contiguous().view(torch.uint16).numpy(), restored_bf16=restored)
    report = {"mapping": mapping, "contract_sha256": body["contract_sha256"],
              "atlas_torchao_revision": EXPORTER_REVISION, "exporter_file_sha256": EXPORTER_SHA256,
              **evidence, "scale_exponents": exponents, "scale_granularity": "one per section operand",
              "checked_operand_bytes": sum(x.numel() for x in args), "raw_reference_words": raw.numel(),
              "quantizer": "TorchAO export and interpreted model2MLIR agree with exporter and RTL pack",
              "restoration": "host, after raw instruction",
              "full_model_accuracy": "unmeasured"}
    if full_reduction:
        report.update(scale_granularity="one per full parent operand", instruction_count=len(args) // 2,
                      logical_k=lhs.shape[1], padded_k=a.shape[1],
                      scale_observations=[
                          {"role": role, "logical_shape": list(x.shape), "dtype": str(x.dtype),
                           "logical_f32le_sha256": hashlib.sha256(np.ascontiguousarray(x, dtype="<f4")).hexdigest(),
                           "amax_bf16": float(torch.from_numpy(np.ascontiguousarray(x)).bfloat16().abs().max().item()),
                           "exponent": exp}
                          for role, x, exp in zip(("activation", "weight"), (lhs, rhs), exponents, strict=True)])
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
