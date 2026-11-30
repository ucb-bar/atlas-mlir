"""Execute native FP8 source graph contractions using the compiled OOT matrix executor."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.fx import Interpreter


DEVICE_OPS = {'atlas.qlinear.default', 'atlas.qconv2d.default', 'atlas.qk_matmul.default', 'atlas.pv_matmul.default'}


def _file_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def load_phase(path, bundle_sha, policy_sha):
    from exporter import atlas_fx_ops  # register upstream PT2 schemas
    from safetensors.torch import load_file

    record = json.loads((path / 'fx_manifest.json').read_text())
    provenance = record['provenance']
    if (record['schema'] != 'atlas_torchao.fx_bundle.v1' or
            provenance['model2mlir_bundle_sha256'] != bundle_sha or provenance['source_export_sha256'] != policy_sha):
        raise ValueError(f"upstream phase is unrelated to requested model data: {path}")
    for name, expected in record['files'].items():
        if Path(name).name != name or _file_hash(path / name) != expected['sha256']:
            raise ValueError(f"upstream phase hash mismatch: {name}")
    verification = json.loads((path / 'verification.json').read_text())
    if verification['status'] != 'passed' or not record['native_fp8']['outputs_identical_to_decode_graph']:
        raise ValueError(f"upstream verification failed: {path}")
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


class AtlasPhase(Interpreter):
    def __init__(self, graph_module, executor, plan):
        super().__init__(graph_module)
        self.executor = executor
        self.plan = plan
        self.visited = 0
        self.device_calls = []
        self.host_calls = Counter()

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

    def assert_complete(self):
        if self.visited != len(self.plan):
            raise ValueError(f"only {self.visited} of {len(self.plan)} imported operations executed")

    def run_node(self, node):
        name = str(node.target)
        if node.op != 'call_function':
            return super().run_node(node)
        if not name.startswith('atlas.'):
            self.host_calls[name] += 1
            return super().run_node(node)
        args, kwargs = self.fetch_args_kwargs_from_env(node)
        schema = node.target._schema
        values = list(args)
        for argument in schema.arguments[len(values):]:
            if argument.name in kwargs:
                values.append(kwargs[argument.name])
            elif argument.has_default_value():
                values.append(argument.default_value)
            else:
                raise ValueError(f"missing {argument.name} at {node.name}")
        if self.visited >= len(self.plan):
            raise ValueError(f"unexpected Atlas operation at {node.name}")
        expected = self.plan[self.visited]
        if (expected['node'], expected['operator']) != (node.name, name):
            raise ValueError(f"imported program order disagrees with executed graph at {node.name}")
        types = [_tensor_type(value) for value in values if isinstance(value, torch.Tensor)]
        literals = {argument.name: value for argument, value in zip(schema.arguments, values, strict=True)
                    if not isinstance(value, torch.Tensor)}
        if types != expected['operands'] or literals != expected['literals']:
            raise ValueError(f"native arguments disagree with MLIR at {node.name}: {types}, {literals}")
        if name == 'atlas.qlinear.default':
            result = self._linear(*values)
        elif name == 'atlas.qconv2d.default':
            result = self._convolution(*values)
        elif name in {'atlas.qk_matmul.default', 'atlas.pv_matmul.default'}:
            result = self._attention(*values)
        elif name == 'atlas.quantize_act.default':
            self.host_calls[name] += 1
            result = super().run_node(node)
        else:
            raise ValueError(f"unhandled native Atlas operator {name}")
        results = result if isinstance(result, tuple) else (result,)
        if [_tensor_type(value) for value in results] != expected['results']:
            raise ValueError(f"result types disagree with MLIR at {node.name}")
        self.visited += 1
        if name not in DEVICE_OPS:
            return result
        left, right = values[0], values[2]
        self.device_calls.append({'node': node.name, 'operation': name, 'lhs': list(left.shape),
                                  'rhs_physical': list(right.shape), 'result': list(result.shape)})
        return result
