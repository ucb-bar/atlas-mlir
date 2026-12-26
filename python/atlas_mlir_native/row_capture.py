"""Authored Atlas row calls for atlas-torchao."""

import hashlib
import json
import sys
from functools import lru_cache
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch
from m2m.ir.decompositions import DecompResult
from m2m.quantize.authored import AuthoredRule
from atlas_mlir_native.row_rules import softmax_rules
from merlin.contracts import load_design
from merlin.oot import designs
from xdsl.dialects.builtin import ArrayAttr, FloatAttr, IntegerAttr, StringAttr, f64, i64

from . import model_import
from .export_capture import _ANGLES, _check_angle, _ExportQuantizer, _require
from .source_ops import RowOp, SpanOp

_references = {}


@lru_cache
def design_rows():
    """Load the rows module from the folder of the Atlas design that Merlin finds. register_rows checks its digest."""
    path, looked = designs.find("atlas", "spec/rows.py")
    _require(path, f"no Atlas row programs at {', '.join(map(str, looked))}")
    source = spec_from_file_location("_atlas_design", path.with_name("__init__.py"),
                                     submodule_search_locations=[str(path.parent)])
    sys.modules[source.name] = package = module_from_spec(source)  # rows imports its siblings when called
    source.loader.exec_module(package)
    return import_module(f"{source.name}.rows")


def register_rows(design, reference):
    """Bind the selected Atlas spec's rows module for eager execution and PT2 replay."""
    digest = design.sha256
    _require(design.name == "atlas" and design.software.get("row_programs")
             and load_design(Path(reference.__file__).parent).sha256 == digest, "row reference design mismatch")
    _references[digest] = reference
    return digest


def _array(x):
    data = x.view(torch.uint16) if x.dtype == torch.bfloat16 else x
    return data.detach().numpy()


def _reference(program, design_sha256):
    reference = _references.get(design_sha256)
    if reference is None:
        raise ValueError(f"{program} design mismatch")
    return reference


def _run(program, x, design_sha256, epsilon=None):
    inputs = {} if epsilon is None else {"epsilon": epsilon}
    words = _reference(program, design_sha256).evaluate(program, _array(x), **inputs)
    return torch.from_numpy(words).view(torch.bfloat16).to(x.dtype)


def _spelling(program, width, design_sha256):
    """Generate a spelled row each time, so a check of a record never reads the copy that made it."""
    return _reference(program, design_sha256).span(program, width)


@lru_cache
def spelled(program, width, design_sha256):
    """The design's spelling of a row reduction over the tiles of one logical row."""
    return _spelling(program, width, design_sha256)


def _program_record(program, width, spec, design_sha256):
    """Identify a generated row program by its base design, its width, and its stages and lane tile."""
    lanes = _reference(program, design_sha256).lanes().tobytes()
    return {"program": program, "width": width, "design_sha256": design_sha256,
            "stages_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode() + lanes).hexdigest()}


def row_programs(design, deployed):
    """Generate again, from the design on disk, each row program that a saved graph calls."""
    rows = design_rows()
    pin = register_rows(design, rows)
    calls = [n.args for n in deployed.graph.nodes if n.target == torch.ops.atlas_contract.row_span.default]
    _require(all(args[-1] == pin for args in calls), "row design mismatch")
    return [_program_record(program, width, _spelling(program, width, pin), pin)
            for program, width in sorted({args[1:3] for args in calls})]


@torch.library.custom_op("atlas_contract::row_span", mutates_args=())
def row_span(tiles: list[torch.Tensor], program: str, width: int, eps: float | None, index: int,
             design_sha256: str) -> torch.Tensor:
    spec = spelled(program, width, design_sha256)
    names = [name for name in spec["inputs"] if name != "epsilon"]
    _require(len(tiles) == len(names) and all(t.dtype == torch.bfloat16 and t.shape == (32, 32) for t in tiles),
             "expected the BF16 tiles of a spelled row")
    first, *rest = (_array(t) for t in tiles)
    scalars = {} if eps is None else {"epsilon": eps}
    outputs = _reference(program, design_sha256).evaluate(spec, first, **scalars, **dict(zip(names[1:], rest)))
    words = np.ascontiguousarray(np.broadcast_to(outputs[index], (32, 32)))
    return torch.from_numpy(words).view(torch.bfloat16)


@row_span.register_fake
def _fake_span(tiles, *args):
    return torch.empty_like(tiles[0], memory_format=torch.contiguous_format)


@torch.library.custom_op("atlas_contract::softmax", mutates_args=())
def softmax(x: torch.Tensor, design_sha256: str) -> torch.Tensor:
    return _run("softmax", x, design_sha256)


@torch.library.custom_op("atlas_contract::rms_norm", mutates_args=())
def rms_norm(x: torch.Tensor, eps: float, design_sha256: str) -> torch.Tensor:
    return _run("rms_norm", x, design_sha256, eps)


@torch.library.custom_op("atlas_contract::layer_norm", mutates_args=())
def layer_norm(x: torch.Tensor, eps: float, design_sha256: str) -> torch.Tensor:
    return _run("layer_norm", x, design_sha256, eps)


@torch.library.custom_op("atlas_contract::unary", mutates_args=())
def unary(x: torch.Tensor, program: str, design_sha256: str) -> torch.Tensor:
    return _run(program, x, design_sha256)


@unary.register_fake
@softmax.register_fake
@rms_norm.register_fake
@layer_norm.register_fake
def _fake(x, *args):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _tensor(node, *dtypes):
    x = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if (isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype in dtypes
            and x.ndim and all(type(d) is int and d > 0 for d in x.shape)):
        return x


class _Unary(torch.nn.Module):
    def __init__(self, program, digest):
        super().__init__()
        self.program, self.digest = program, digest

    def forward(self, x, *, approximate="none"):
        if isinstance(x, tuple):
            return tuple(unary(panel, self.program, self.digest) for panel in x)
        return unary(x, self.program, self.digest)


def _activation(node):
    if len(node.args) != 1 or _tensor(node.args[0], torch.float32, torch.bfloat16) is None:
        return "expected static CPU FP32 or BF16 activation input"
    if node.target == torch.ops.aten.gelu.default:
        if set(node.kwargs) - {"approximate"} or node.kwargs.get("approximate", "none") not in ("none", "tanh"):
            return "expected erf or tanh GELU"
    elif node.kwargs:
        return "unexpected activation arguments"


class Spell(torch.nn.Module):
    """Spell a row reduction over the row-major padded panels of rows of one logical width."""

    def __init__(self, program, design_sha256, width):
        super().__init__()
        self.program, self.digest, self.width = program, design_sha256, width
        self.register_buffer("lanes", torch.from_numpy(_reference(program, design_sha256).lanes()).view(torch.bfloat16))

    def forward(self, tiles, eps=None):
        count = -(-self.width // 32)
        lanes = [self.lanes] if "lanes" in spelled(self.program, self.width, self.digest)["inputs"] else []
        return tuple(row_span([*tiles[i:i + count], *lanes], self.program, self.width, eps, index, self.digest)
                     for i in range(0, len(tiles), count) for index in range(count))


ACTIVATIONS = {torch.ops.aten.silu.default: "silu", torch.ops.aten.sigmoid.default: "sigmoid",
               torch.ops.aten.gelu.default: "gelu_tanh",
               torch.ops.aten.sin.default: "sin", torch.ops.aten.cos.default: "cos"}


def quantizer(design, reference, *, extra_rules=()):
    digest = register_rows(design, reference)
    activations = [AuthoredRule(target, _Unary(name, digest), _check_angle if target in _ANGLES else _activation, name)
                   for target, name in ACTIVATIONS.items()]
    return _ExportQuantizer(
        lambda x, eps: rms_norm(x, eps, digest),
        lambda x, eps: layer_norm(x, eps, digest),
        extra_rules=[*softmax_rules(lambda x: softmax(x, digest)), *activations, *extra_rules],
    )


def claim_row(site, node, digest, claim):
    """Check the saved row call against the original overload and scalar arguments."""
    aten, contract = torch.ops.aten, torch.ops.atlas_contract
    if site.target in ACTIVATIONS:
        rule = ACTIVATIONS[site.target]
    elif site.target in (aten.softmax.int, aten._softmax.default):
        rule = "softmax"
    else:
        _require(site.target in (aten.rms_norm.default, aten.layer_norm.default), "unknown authored row")
        rule = "rms_norm" if site.target == aten.rms_norm.default else "layer_norm"
    if rule in ("rms_norm", "layer_norm"):
        value, eps, pin = claim(node, getattr(contract, rule).default)
        _require(eps == _epsilon(site, rule == "rms_norm"), "changed normalization epsilon")
    elif rule == "softmax":
        value, pin = claim(node, contract.softmax.default)
    else:
        if isinstance(node, tuple):
            return site.args[0], tuple(claim_row(site, part, digest, claim)[1] for part in node)
        value, program, pin = claim(node, contract.unary.default)
        _require(program == rule, "changed activation")
    _require(pin == digest, "changed row design")
    return site.args[0], value


def _epsilon(site, rms):
    index = 3 if rms else 4
    eps = site.args[index] if len(site.args) > index else None
    if eps is None:
        return torch.finfo(torch.float32).eps if rms else 1e-5
    return eps


def expand_rows(converted, design):
    """Expand verified row calls before Merlin's ordinary elementwise discovery.

    Return the record of each generated row program.
    """
    from m2m.ir.text import module_to_text
    from merlin.compiler.interface.rows import emit_rows
    from xdsl.rewriter import Rewriter

    rows = [op for op in converted.module.walk() if isinstance(op, RowOp)]
    spans, records = {}, {}
    for op in converted.module.walk():
        if isinstance(op, SpanOp):
            _require(op.design_sha256.data == design.sha256, "row design mismatch")
            eps = () if op.epsilon is None else (torch.tensor(op.epsilon.value.data, dtype=torch.bfloat16)
                                                 .view(torch.uint16).item(),)
            spans.setdefault((op.program.data, op.width.value.data, eps, *op.tiles), []).append(op)
    for (program, width, eps, *_), group in spans.items():
        spec = spelled(program, width, design.sha256)
        records[program, width] = _program_record(program, width, spec, design.sha256)
        # Expanding an earlier row replaced its results, so read the operands now.
        stages = emit_rows(design, spec, *group[0].tiles, *eps)
        values = {name: stage.results[0] for (name, *_), stage in zip(spec["stages"], stages[1::2], strict=True)}
        # Every stage serves all output tiles of the row.
        sites = dict.fromkeys(site for op in group for site in op.attributes.get("prov.original_sites", ()))
        for stage in stages[1::2]:
            stage.attributes.update({k: v for k, v in group[0].attributes.items() if k.startswith("prov.")})
            stage.attributes["prov.original_sites"] = ArrayAttr(sites)
        for op in group:
            Rewriter.replace_op(op, stages if op is group[0] else [], [values[spec["outputs"][op.index.value.data]]])
    for op in rows:
        _require(op.design_sha256.data == design.sha256, "row design mismatch")
        inputs = list(op.operands)
        if op.epsilon is not None:
            width = op.input.type.get_shape()[-1]
            inputs.extend(torch.tensor([1 / width, op.epsilon.value.data], dtype=torch.bfloat16)
                          .view(torch.uint16).tolist())
        program = design.software["row_programs"].get(op.program.data)
        if program is None:  # a table lane is one instruction
            instruction = design.software["elementwise_mappings"][op.program.data]["instruction"]["id"]
            program = {"inputs": ["x"], "stages": [["out", instruction, "x"]]}
        stages = emit_rows(design, program, *inputs)
        for stage in stages[1::2]:
            stage.attributes.update({k: v for k, v in op.attributes.items() if k.startswith("prov.")})
        Rewriter.replace_op(op, stages)
    if rows or spans:
        converted.module.verify()
        converted.mlir_text = module_to_text(converted.module)
    return [records[key] for key in sorted(records)]


def decompositions(design):
    """Keep authored rows and the exporter's native operations typed through import."""
    def lower(operands, meta, name):
        args = meta["_fx_args"]
        program = meta["_fx_schema"].name.removeprefix("atlas_contract::")
        _require(args[-1] == design.sha256, f"{name}: row design mismatch")
        attrs = {"design_sha256": StringAttr(args[-1])}
        if program == "unary":
            program = args[1]
        elif program in ("rms_norm", "layer_norm"):
            attrs["epsilon"] = FloatAttr(args[1], f64)
        attrs["program"] = StringAttr(program)
        op = RowOp.create(operands=operands, result_types=meta["_fx_result_types"], attributes=attrs)
        return DecompResult(ops=[op], result=op.result, pattern_hint="row")

    def span(operands, meta, name):
        tiles, program, width, eps, index, digest = meta["_fx_args"]
        _require(digest == design.sha256 and len(operands) == len(tiles), f"{name}: row design mismatch")
        attrs = {"program": StringAttr(program), "design_sha256": StringAttr(digest),
                 **({} if eps is None else {"epsilon": FloatAttr(eps, f64)}),
                 "width": IntegerAttr(width, i64), "index": IntegerAttr(index, i64)}
        op = SpanOp.create(operands=operands, result_types=meta["_fx_result_types"], attributes=attrs)
        return DecompResult(ops=[op], result=op.result, pattern_hint="row")

    targets = ("unary", "softmax", "rms_norm", "layer_norm")
    return {**model_import.decompositions(), **{f"atlas_contract.{op}.default": lower for op in targets},
            "atlas_contract.row_span.default": span}
