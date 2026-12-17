"""Match authenticated leading-axis gathers and publish counted DMA images."""

from math import prod
from types import SimpleNamespace

from merlin.compiler.semantic.model import IndexMap
from xdsl.dialects.builtin import TensorType
from xdsl.ir import Block, BlockArgument

from .reference_eval.gather_rows import ELEMENT_BYTES, TARGETS, gather_map


def gather_sites(graph, proved):
    """Find dense source gathers. Fixture values never qualify."""
    from torch import Tensor
    from torch.fx import Node

    from .reference_eval.evaluator import _dtype

    sites = {}
    for node in graph.nodes:
        target = str(node.target)
        if (node.op != "call_function" or node in proved or target not in TARGETS
                or len(node.args) != 2 or node.kwargs or not isinstance(node.args[0], Node)):
            continue
        source, index = node.args
        indices = (index,) if target == "aten.embedding.default" else index
        if not isinstance(indices, (tuple, list)) or not indices or any(
                not isinstance(item, Node) for item in indices):
            continue
        data, result = source.meta.get("val"), node.meta.get("val")
        if (not isinstance(data, Tensor) or not isinstance(result, Tensor) or data.dtype != result.dtype
                or data.device.type != "cpu" or not data.is_contiguous() or not result.is_contiguous()):
            continue
        try:
            dtype = _dtype(data.dtype)
            record = dict(target=target, source=source.name, indices=[item.name for item in indices], dtype=dtype)
            if any(item not in proved for item in indices):
                continue
            mapping = gather_map(target, tuple(data.shape), dtype, [proved[item].raw for item in indices],
                                 tuple(result.shape))
            _plan(tuple(data.shape), tuple(result.shape), IndexMap.from_record(mapping), dtype)
            record["mapping"] = mapping
        except ValueError:
            continue
        sites[node.name] = record
    return sites


def _plan(source_shape, shape, mapping, dtype):
    from .layout_device import aligned_gather_segment

    width = ELEMENT_BYTES[dtype]
    source_bytes, output_bytes = prod(source_shape) * width, prod(shape) * width
    if (source_bytes % 32 or output_bytes % 32 or not 0 < source_bytes < 1 << 28
            or not 0 < output_bytes < 1 << 28):
        raise ValueError("static gather needs aligned dense byte windows")
    return source_bytes, output_bytes, aligned_gather_segment(source_shape, shape, mapping, width)


_STORAGE = {"bool": "i1", "u8": "i8", "i32": "i32", "i64": "i64", "f32": "f32"}


def match_gather(op, claim, source_results, constants):
    from m2m.ir.decompositions import DECOMPOSITION_TABLE
    from .authored_capture import _matches_computation

    target = claim["target"]
    dtype = claim["dtype"]
    if (op.name != "linalg.generic" or len(op.results) != 1 or len(op.outputs) != 1 or target not in TARGETS
            or getattr(op.attributes.get("prov.aten"), "data", None) != target):
        return None
    site, = op.attributes["prov.original_sites"]
    source = source_results.get((claim["source"], 0))
    indices = [source_results.get((name, 0)) for name in claim["indices"]]
    output = op.results[0]
    if (source is None or source_results.get((site.data, 0)) is not output or list(op.inputs) != indices
            or not all(isinstance(value.type, TensorType) and str(value.type.element_type) == _STORAGE[dtype]
                       for value in (source, output))
            or not all(isinstance(value.type, TensorType) and str(value.type.element_type) == "i64"
                       for value in indices)):
        return None
    source_shape, shape = source.type.get_shape(), output.type.get_shape()
    if any(not isinstance(value, BlockArgument) or f"arg{value.index}" not in constants for value in indices):
        return None
    try:
        mapping = gather_map(target, source_shape, dtype, [constants[f"arg{i.index}"] for i in indices], shape)
        if mapping != claim["mapping"]:
            return None
        plan = _plan(source_shape, shape, IndexMap.from_record(mapping), dtype)
    except ValueError:
        return None
    # Match the pinned importer's full body, including the captured source
    # edge, index casts, broadcast maps, and dense output coordinate order.
    given = (source, *indices)
    args = Block(arg_types=[value.type for value in given]).args
    expected = DECOMPOSITION_TABLE[target](args, {"val": SimpleNamespace(shape=shape),
                                          "_fx_args": (None, list(args[1:]))}, site.data)
    empty = op.outputs[0].owner
    if (not op.outputs[0].has_one_use()
            or not _matches_computation((empty, op), expected.ops, given, args)):
        return None
    return (source,), empty, plan


def gather_phase(tiles, plan, entry, *, parameter=None):
    from .layout_transport import virtual_transfers
    from .vpu_image import compile_virtual

    input_bytes, output_bytes, segment = plan
    selection = tiles.selection
    geometry = selection.geometry
    base = geometry.input_base
    result = base + input_bytes

    def build(work, table=base):
        virtual = virtual_transfers((segment,), input_addresses=(table,), output_address=result,
                                    output_bytes=output_bytes, io_memory_base=base)
        image, _, _ = compile_virtual(virtual, selection.design, geometry, selection.binaries, work)
        frame = ([dict(address=table, bytes=input_bytes)], dict(address=result, bytes=output_bytes))
        return image, frame, True, None, work

    index, _, _, _, _ = tiles.image(("static_gather", input_bytes, output_bytes,
                                     tuple((key, tuple(value) if isinstance(value, list) else value)
                                           for key, value in segment.items())), build, parameter=parameter)
    stage = (f"\n  if (ctx->io.write(ctx->io.context, {base}u, inputs[0], {input_bytes}u)) return -2;"
             if parameter is None else "\n  (void)inputs;")
    source = f"""
int {entry}(void *context, const void *const *inputs, void *const *outputs) {{
  atlas_authored_context *ctx = context;
  int status = atlas_host_ensure_loaded(ctx->host, tile_image_{index}, sizeof(tile_image_{index}) / sizeof(uint32_t));
  if (status) return status;{stage}
  status = atlas_host_start(ctx->host, tile_buffers_{index}, 2u);
  if (!status) status = atlas_host_wait(ctx->host, ctx->polls);
  if (status) return status;
  return ctx->io.read(ctx->io.context, {result}u, outputs[0], {output_bytes}u) ? -2 : 0;
}}
"""
    return source, [index], output_bytes
