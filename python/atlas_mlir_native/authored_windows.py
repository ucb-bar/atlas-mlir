"""Bind static NCHW windows to the importer's complete private computation."""

from math import prod
from types import SimpleNamespace

from xdsl.dialects.builtin import TensorType, bf16
from xdsl.ir import Block


def _sizes(values, count, minimum=1):
    return (isinstance(values, (tuple, list)) and len(values) == count
            and all(type(x) is int and minimum <= x < 1 << 28 for x in values))


def window_sites(nodes):
    from torch import Tensor, bfloat16
    from torch.fx import Node

    def shape(node):
        value = node.meta.get("val") if isinstance(node, Node) else None
        if isinstance(value, Tensor) and value.dtype == bfloat16 and value.device.type == "cpu":
            return tuple(value.shape)

    sites = {}
    for node in nodes:
        target = str(node.target)
        if node.op != "call_function" or node.kwargs:
            continue
        pool = target == "aten.max_pool2d.default"
        if pool and len(node.args) == 3:
            source, kernel, stride = node.args
            dilation, padding = (1, 1), (0, 0)
        elif target == "aten.im2col.default" and len(node.args) == 5:
            source, kernel, dilation, padding, stride = node.args
        else:
            continue
        if not (all(_sizes(pair, 2) for pair in (kernel, dilation, stride))
                and _sizes(padding, 2, 0) and _sizes(shape(source), 4)):
            continue
        ph, pw = padding
        pad = [pw, pw, ph, ph]
        external = None
        if (not pool and not any(pad) and str(source.target) == "aten.pad.default"
                and len(source.users) == 1 and not source.kwargs and len(source.args) == 2
                and _sizes(source.args[1], 4, 0)):
            external = source.name
            source, pad = source.args
        image = shape(source)
        if not _sizes(image, 4):
            continue
        n, c, h, w = image
        kh, kw = kernel
        left, right, top, bottom = pad
        oh = (h + top + bottom - dilation[0] * (kh - 1) - 1) // stride[0] + 1
        ow = (w + left + right - dilation[1] * (kw - 1) - 1) // stride[1] + 1
        if min(oh, ow) <= 0 or max(prod(image), n*c*kh*kw*oh*ow) >= 1 << 27:
            continue
        sites_in_order = [node.name]
        result = node
        if pool:
            if shape(node) != (n, c, oh, ow):
                continue
        else:
            if shape(node) != (n, c*kh*kw, oh*ow) or len(node.users) != 1:
                continue
            permute, = node.users
            if (str(permute.target) != "aten.permute.default" or permute.kwargs
                    or permute.args != (node, [0, 2, 1]) or len(permute.users) != 1
                    or shape(permute) != (n, oh*ow, c*kh*kw)):
                continue
            result, = permute.users
            if (str(result.target) not in {"aten.reshape.default", "aten.view.default"}
                    or result.kwargs or len(result.args) != 2 or result.args[0] is not permute
                    or shape(result) != (n*oh*ow, c*kh*kw)):
                continue
            sites_in_order.extend((permute.name, result.name))
        sites[result.name] = dict(source=source.name, sites=sites_in_order, pad_site=external,
                                  image=list(image), kernel=list(kernel), stride=list(stride),
                                  padding=list(pad), dilation=list(dilation), output=[oh, ow], pool=pool)
    return sites


def _expected(arg, claim):
    import torch
    from m2m.ir.decompositions import DECOMPOSITION_TABLE

    ops = []

    def emit(name, operands, shape, args=(), dtype=torch.bfloat16):
        meta = {"val": SimpleNamespace(shape=shape, dtype=dtype), "_fx_args": args}
        built = DECOMPOSITION_TABLE["aten." + name](list(operands), meta, name)
        ops.extend(built.ops)
        return built.result

    n, c, _, _ = claim["image"]
    kh, kw = claim["kernel"]
    oh, ow = claim["output"]
    if claim["pool"]:
        emit("max_pool2d_with_indices.default", [arg], (n, c, oh, ow),
             (None, claim["kernel"], claim["stride"]))
        return ops

    def pad(value):
        return emit("constant_pad_nd.default", [value], (), (None, claim["padding"]))

    if claim["pad_site"]:
        arg = pad(arg)

    def indices(count, pitch, shape):
        seq = emit("arange.start_step", [], (count,), (0, count*pitch, pitch), torch.int64)
        return emit("unsqueeze.default", [seq], shape, dtype=torch.int64)

    axes = []
    for k, size, step, dilation in zip((kh, kw), (oh, ow), claim["stride"], claim["dilation"], strict=True):
        start = indices(size, step, (1, size))
        delta = indices(k, dilation, (k, 1))
        axes.append(emit("add.Tensor", [start, delta], (k, size), dtype=torch.int64))
    if not claim["pad_site"]:
        arg = pad(arg)
    row = emit("unsqueeze.default", [axes[0]], (kh, oh, 1), dtype=torch.int64)
    row = emit("unsqueeze.default", [row], (kh, oh, 1, 1), dtype=torch.int64)
    cols = emit("index.Tensor", [arg, row, axes[1]], (n, c, kh, oh, kw, ow))
    cols = emit("permute.default", [cols], (n, c, kh, kw, oh, ow), (None, [0, 1, 2, 4, 3, 5]))
    cols = emit("view.default", [cols], (n, c*kh*kw, oh*ow))
    rows = emit("permute.default", [cols], (n, oh*ow, c*kh*kw), (None, [0, 2, 1]))
    emit("view.default", [rows], (n*oh*ow, c*kh*kw))
    return ops


def match_window(op, claim, results):
    from .authored_capture import _matches_computation
    from .mixed_authored import _site

    source = results.get((claim["source"], 0))
    sites = claim["sites"]
    if (source is None or source.type != TensorType(bf16, claim["image"])
            or len(op.results) != 1 or results.get((sites[-1], 0)) is not op.results[0]):
        return None
    if claim["pool"] and (any(claim["padding"]) or claim["dilation"] != [1, 1]):
        return None
    names = set(sites)
    if claim["pad_site"]:
        names.add(claim["pad_site"])
    members = [item for item in op.parent_block().ops if _site(item) in names]
    if not members or members[-1] is not op or any(not v.has_one_use() for m in members[:-1] for v in m.results):
        return None
    arg, = Block(arg_types=[source.type]).args
    if _matches_computation(members, _expected(arg, claim), [source], [arg]):
        return members


def window_regions(ops, sites, results, selection):
    from .authored_application import _layout_phase
    from .families import source_family
    from .window_image import band_sizes

    indices = {op: i for i, op in enumerate(ops)}
    for site, claim in sites.items():
        result = results.get((site, 0))
        if result is None or result.owner not in indices:
            continue
        op = result.owner
        members = match_window(op, claim, results)
        if members is None:
            continue
        row = source_family("aten.max_pool2d.default" if claim["pool"] else "aten.im2col.default")
        layout = (row, {"window": claim}, ())
        for band in band_sizes(claim):
            if selection.allows(_layout_phase, layout, op, "proof", parts=band, operation=op):
                yield dict(ops=[indices[m] for m in members], mapping=row.source,
                           parameters={row.transport: claim, "band": band})
                break
