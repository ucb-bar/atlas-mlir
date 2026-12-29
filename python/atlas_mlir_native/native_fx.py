"""Execute native FP8 source graph contractions using the compiled OOT matrix executor."""

import hashlib
import json
import math
from pathlib import Path

import torch

from .export_loader import _json, _member


DEVICE_OPS = {'atlas.qlinear.default', 'atlas.qconv2d.default', 'atlas.qk_matmul.default', 'atlas.pv_matmul.default'}


def _file_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify_phase(path, bundle_sha, policy_sha, *, phase=None):
    record = _json(_member(path, 'fx_manifest.json'))
    provenance = record.get('provenance')
    if (record.get('schema') != 'atlas_torchao.fx_bundle.v1' or not isinstance(provenance, dict)
            or provenance.get('model2mlir_bundle_sha256') != bundle_sha
            or provenance.get('source_export_sha256') != policy_sha
            or (phase is not None and provenance.get('phase') != phase)):
        raise ValueError(f"upstream phase is unrelated to requested model data: {path}")
    files = record.get('files')
    if not isinstance(files, dict) or not {'model.pt2', 'fixtures.safetensors', 'parity.json'} <= files.keys():
        raise ValueError(f"missing upstream phase inventory: {path}")
    for name, expected in files.items():
        if Path(name).name != name or _file_hash(_member(path, name)) != expected['sha256']:
            raise ValueError(f"upstream phase hash mismatch: {name}")
    verification = _json(_member(path, 'verification.json'))
    if (verification.get('status') != 'passed'
            or verification.get('model_pt2_sha256') != files['model.pt2']['sha256']
            or record.get('native_fp8', {}).get('outputs_identical_to_decode_graph') is not True):
        raise ValueError(f"upstream verification failed: {path}")


def load_phase(path, bundle_sha, policy_sha):
    from exporter import atlas_fx_ops  # register upstream PT2 schemas
    from safetensors.torch import load_file

    verify_phase(path, bundle_sha, policy_sha)
    graph = torch.export.load(path / 'model.pt2')
    examples = load_file(str(path / 'fixtures.safetensors'))
    case = json.loads((path / 'parity.json').read_text())['cases'][0]
    return graph, tuple(examples[name] for name in case['inputs'])


def load_plan(source, *, source_nodes=False):
    """Read typed, ordered plan nodes from the whole-phase MLIR and validate their source binding."""
    from m2m.ir.text import context
    from xdsl.parser import Parser
    from .source_ops import Atlas

    directory = source / 'model2mlir'
    manifest = json.loads((directory / 'import.json').read_text())
    mlir = directory / 'model.mlir'
    if _file_hash(mlir) != manifest['mlir_sha256'] or _file_hash(source / 'model.pt2') != manifest['pt2_sha256']:
        raise ValueError("native MLIR input no longer matches the imported phase")
    ctx = context()
    ctx.load_dialect(Atlas)
    module = Parser(ctx, mlir.read_text()).parse_module()
    module.verify()
    rows = []
    literals = []
    for op in module.walk():
        if op.name.startswith('atlas.'):
            rows.append({'operator': op.name + '.default', 'node': op.attributes['m2m.fx_node'].data,
                         'operands': [str(v.type) for v in op.operands], 'results': [str(v.type) for v in op.results]})
            literals.append({key.removeprefix('m2m.literal.'): json.loads(value.data)
                             for key, value in op.attributes.items() if key.startswith('m2m.literal.')})
            if 'm2m.source_fx_node' in op.attributes:
                rows[-1]['source_node'] = op.attributes['m2m.source_fx_node'].data
    if rows != manifest['native_calls']:
        raise ValueError("native instruction inventory disagrees with the parsed MLIR")
    if source_nodes:
        for row in rows:
            row['node'] = row['source_node']
    return [{**row, 'literals': literal} for row, literal in zip(rows, literals, strict=True)], manifest['mlir_sha256']


def _tensor_type(value):
    element = {torch.uint8: 'i8', torch.int32: 'i32', torch.bfloat16: 'bf16', torch.float32: 'f32'}[value.dtype]
    return 'tensor<' + 'x'.join([*(str(d) for d in value.shape), element]) + '>'


class NativeKernels:
    """Numeric ABI adapters used by compiled device calls."""

    def __init__(self, executor):
        self.executor = executor

    def _dot(self, left, right):
        if left.dtype != torch.uint8 or right.dtype != torch.uint8:
            raise ValueError("the exported contraction must supply physical uint8 E4M3 codes")
        raw = self.executor.contract(left.contiguous(), right.contiguous())
        if raw.dtype != torch.bfloat16 or raw.shape != (left.shape[0], right.shape[0]):
            raise ValueError("the MXU1 contraction must return an M by N BF16 matrix")
        return raw

    def _linear(self, x, sx, weight, sw, bias, dtype, weight_format):
        if weight_format != 'atlas_e4m3' or sx.numel() != 1 or sw.numel() != 1:
            raise ValueError("the selected linear contract requires scalar parent exponents and atlas_e4m3 weights")
        raw = self._dot(x.reshape(-1, x.shape[-1]), weight)
        value = raw.reshape(*x.shape[:-1], weight.shape[0]).float() * torch.exp2((sx + sw).float())
        value = value.to(getattr(torch, dtype))
        return value if bias is None else value + bias

    def _convolution(self, x, sx, weight, sw, bias, dtype, weight_format, batch, out_h, out_w):
        if x.ndim != 2 or weight.ndim != 2 or x.shape[0] != batch * out_h * out_w:
            raise ValueError("unfolded convolution shape disagrees with its source geometry")
        value = self._linear(x, sx, weight, sw, None, dtype, weight_format)
        value = value.reshape(batch, out_h, out_w, weight.shape[0]).permute(0, 3, 1, 2)
        return value if bias is None else value + bias.to(value.dtype).reshape(1, -1, 1, 1)

    def _attention(self, left, sl, right, sr, shift=0):
        if left.shape[:-2] != right.shape[:-2] or left.shape[-1] != right.shape[-1]:
            raise ValueError("expected matching attention batch, heads, and reduction extent")
        batch = left.shape[:-2]
        if sl.numel() != math.prod(batch) or sr.numel() != math.prod(batch):
            raise ValueError("attention contract requires one exponent per batch and head")
        pairs = zip(left.reshape(-1, *left.shape[-2:]), right.reshape(-1, *right.shape[-2:]), strict=True)
        values = torch.stack([self._dot(a, b) for a, b in pairs]).reshape(*batch, left.shape[-2], right.shape[-2])
        return values.float() * torch.exp2((sl + sr + shift).float())
