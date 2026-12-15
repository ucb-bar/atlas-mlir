"""Authenticated source-only capture intake; never reads emitted programs or goldens."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile

import numpy as np


SOFTMAX_TARGETS = {"aten._softmax.default", "aten.softmax.int"}
RMS_NORM_TARGET = "aten.rms_norm.default"
MEAN_TARGETS = {"aten.mean.default", "aten.mean.dim"}
MATVEC_TARGETS = {"aten.mm.default", "aten.linear.default"}
MATMUL_TARGETS = MATVEC_TARGETS | {"aten.matmul.default", "aten.bmm.default"}
DEFAULT_X86_F32_SOFTMAX = "torch-default-x86-f32-softmax-v1"
DEFAULT_X86_F32_MEAN = "torch-default-x86-f32-inner-mean-v1"
AVX512_BF16_MATVEC = "onednn-avx512-bf16-matvec-v1"
CAPTURED_F32_MEAN = "captured-left-to-right-f32-mean-v1"
CAPTURED_F32_MATMUL = "captured-zero-initialized-f32-matmul-v1"
CAPTURED_BF16_LAYER_NORM = "captured-default-x86-bf16-layer-norm-v1"
LAYER_NORM_TARGETS = {"aten.layer_norm.default", "aten.native_layer_norm.default"}
HOST_ORDER_TARGETS = {
    DEFAULT_X86_F32_MEAN: MEAN_TARGETS | {RMS_NORM_TARGET},
    DEFAULT_X86_F32_SOFTMAX: SOFTMAX_TARGETS,
    AVX512_BF16_MATVEC: MATVEC_TARGETS,
    CAPTURED_F32_MEAN: MEAN_TARGETS | {RMS_NORM_TARGET},
    CAPTURED_F32_MATMUL: MATMUL_TARGETS,
    CAPTURED_BF16_LAYER_NORM: LAYER_NORM_TARGETS,
}


def checked_path(path):
    path = Path(path)
    if ".." in path.parts:
        raise ValueError("parent traversal is not permitted")
    path = path.absolute()
    # Reject links before following them, including directory components.
    for component in reversed((path, *path.parents)):
        if component.is_symlink():
            raise ValueError("symlink is not permitted")
    return path


def digest(path):
    result = sha256()
    with checked_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def export_capture_rules(path, binding_sha256, inventory, nodes, device_sites=None):
    binding = checked_path(path)
    raw = binding.read_bytes()
    if sha256(raw).hexdigest() != binding_sha256:
        raise ValueError("authored capture binding differs from trusted digest")
    record = json.loads(raw)
    if record.get("schema") != "atlas.authored_capture.v1" or record.get("source_files") != inventory:
        raise ValueError("authored capture binding differs from the authenticated export")
    bundle = checked_path(binding.parent / "bundle/bundle.json").read_bytes()
    if sha256(bundle).hexdigest() != record["bundle_sha256"]:
        raise ValueError("authored capture bundle differs from its verified binding")
    orders = record.get("host_orders")
    if not isinstance(orders, dict):
        raise ValueError("authored capture has no authenticated host orders")
    from .evaluator import _sites
    from .constant_rows import authenticate_constant_rows
    from .gather_rows import authenticate_gather_rows

    atlas = record.get("adapter", {}).get("atlas", {})
    if atlas.get("folded_constants") or atlas.get("static_gathers"):
        constants = authenticate_constant_rows(nodes, atlas.get("folded_constants", {}))
        authenticate_gather_rows(nodes, atlas.get("static_gathers", {}), constants)

    targets = {site: node["target"] for node in nodes if node["op"] == "call_function"
               for site in (node["id"], *_sites(node))}
    for site, order in orders.items():
        target = targets.get(site)
        if target not in HOST_ORDER_TARGETS.get(order, ()):
            raise ValueError(f"reference cannot reproduce captured host order {order!r} at {site} ({target})")
    _bind_reductions(nodes, device_sites or {}, atlas.get("reduction_precision"))
    return json.loads(bundle)["environment"]["cpu_capability"], orders


def _bind_reductions(nodes, device_sites, precision):
    """Reconstruct the claimed arithmetic from exported edges independently of the compiler."""
    from .evaluator import _CAST_TARGETS, _conversion_dtype, _dtype, _references, _resolve, _sites

    if not {"softmax", "rms_norm"}.intersection(device_sites.values()):
        return
    hidden = set()
    by_value = {result["id"]: node for node in nodes for result in node.get("results") or ()}

    def read(ref, targets, dtype):
        node = by_value.get(ref["value_id"]) if isinstance(ref, dict) and set(ref) == {"value_id"} else None
        if node is None or node["target"] not in targets:
            raise ValueError
        result, = node["results"]
        if _dtype(result["dtype"]) != dtype or result.get("device") != "cpu":
            raise ValueError
        if node["target"] in _CAST_TARGETS:
            args = [None, *_resolve(node["args"][1:], {}, {})]
            if _conversion_dtype(node["target"], args, _resolve(node["kwargs"], {}, {})) != dtype:
                raise ValueError
        elif node.get("kwargs"):
            raise ValueError
        return node["args"], result

    for terminal in nodes:
        if terminal.get("op") != "call_function" or terminal["target"] not in _CAST_TARGETS:
            continue
        claims = {device_sites.get(site) for site in _sites(terminal)}
        if not claims & {"rms_norm", "softmax"}:
            continue
        if precision != "chip_bf16":
            raise ValueError("a reduction claim requires the authenticated chip policy")
        try:
            (product, *_), output = read({"value_id": terminal["results"][0]["id"]}, _CAST_TARGETS, "bf16")
            if "softmax" in claims:
                args, result = read(product, SOFTMAX_TARGETS, "f32")
                x, axis, *options = args
                shape = output["shape"]
                source, = by_value[x["value_id"]]["results"]
                target = by_value[product["value_id"]]["target"]
                if (not shape or min(shape) <= 0 or source["shape"] != shape or result["shape"] != shape or _dtype(source["dtype"]) != "f32"
                        or type(axis) is not int or axis not in (-1, len(shape) - 1) or not 1 <= shape[-1] <= 1024
                        or options and (len(options) != 1 or options[0] is not (
                            None if target == "aten.softmax.int" else False))):
                    raise ValueError
                hidden.add(product["value_id"])
                terminal.update(target=target, args=[x, axis], kwargs={}, chip_score_entry=True)
                continue
            (wide, inverse), _ = read(product, {"aten.mul.Tensor"}, "f32")
            (shifted,), _ = read(inverse, {"aten.rsqrt.default"}, "f32")
            (mean, epsilon), _ = read(shifted, {"aten.add.Tensor"}, "f32")
            (square, axes, keep), _ = read(mean, {"aten.mean.dim"}, "f32")
            (base, exponent), _ = read(square, {"aten.pow.Tensor_Scalar"}, "f32")
            (x, *_), _ = read(wide, _CAST_TARGETS, "f32")
            shape = by_value[x["value_id"]]["results"][0]["shape"]
            valid = (base == wide and type(exponent) is int and exponent == 2 and keep is True
                     and axes in ([-1], [len(shape) - 1]) and type(axes[0]) is int
                     and type(epsilon) in (int, float) and epsilon == 1e-5 and output["shape"] == shape
                     and shape and min(shape) > 0 and shape[-1] <= 2048
                     and _dtype(by_value[x["value_id"]]["results"][0]["dtype"]) == "bf16")
        except (KeyError, TypeError, IndexError, ValueError):
            valid = False
        if not valid:
            raise ValueError("claimed reduction terminal differs from its source chain")
        hidden.update(ref["value_id"] for ref in (wide, square, mean, shifted, inverse, product))
        terminal.update(target=RMS_NORM_TARGET, args=[x, [shape[-1]], None, float(epsilon)], kwargs={})

    if not hidden:
        return
    internal = {by_value[value]["id"] for value in hidden}
    claimed = hidden | internal
    kept = []
    for node in nodes:
        if node["id"] in internal:
            continue
        reads = set(_references((node.get("args"), node.get("kwargs")))) & claimed
        if not reads:
            kept.append(node)
            continue
        if (node["target"] != "aten._assert_tensor_metadata.default" or node.get("results")
                or len(node["args"]) != 1 or len(reads) != 1):
            raise ValueError("claimed reduction has another reader")
        result, = by_value[node["args"][0]["value_id"]]["results"]
        actual = dict(dtype=result["dtype"], device=result["device"], layout="strided", size=result["shape"])
        if any(v is not None and actual.get(k) != v for k, v in _resolve(node["kwargs"], {}, {}).items()):
            raise ValueError("claimed reduction has inconsistent metadata")
    nodes[:] = kept


def capture_sources(path, *, receipt_sha256):
    """Authenticate only inputs, constants, and original source trace against receipt."""
    root = checked_path(path)
    receipt_path = checked_path(root / "capture_receipt.json")
    receipt_bytes = receipt_path.read_bytes()
    if sha256(receipt_bytes).hexdigest() != receipt_sha256:
        raise ValueError("capture receipt differs from trusted digest")
    receipt = json.loads(receipt_bytes)
    inventory = receipt["artifacts"]
    trace_name = "frontend-trace.json"
    trace_bytes = checked_path(root / trace_name).read_bytes()
    trace_digest = sha256(trace_bytes).hexdigest()
    trace_record = inventory[trace_name]
    if len(trace_bytes) != trace_record["bytes"] or trace_digest != trace_record["sha256"]:
        raise ValueError("capture artifact differs: " + trace_name)
    authenticated = {trace_name: trace_digest}
    for name in ("weights.safetensors", "inputs.npz"):
        record = inventory[name]
        file = checked_path(root / name)
        if file.stat().st_size != record["bytes"] or digest(file) != record["sha256"]:
            raise ValueError("capture artifact differs: " + name)
        authenticated[name] = record["sha256"]
    trace = json.loads(trace_bytes)
    nodes = trace["graphs"]["quantized"]["nodes"]
    capability = (receipt.get("environment") or {}).get("cpu_capability")
    for node in nodes:
        if (node.get("target") or "").startswith("aten._upsample_bilinear2d_aa."):
            node["source_cpu_capability"] = capability
    return root, nodes, {"receipt_sha256": receipt_sha256, "artifacts": authenticated}


def safetensor_constants(path):
    """Read raw tensor storage without framework deserialization or dtype casts."""
    path = checked_path(path)
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if size > path.stat().st_size - 8:
            raise ValueError("invalid safetensors header")
        header = json.loads(stream.read(size))
    from . import Tensor
    dtypes = {"BF16": ("<u2", "bf16"), "F32": ("<u4", "f32"),
              "I64": ("<i8", "i64"), "I32": ("<i4", "i32"),
              "U8": ("u1", "u8"), "BOOL": ("?", "bool")}
    result = {}
    end_of_file = path.stat().st_size
    intervals = []
    for name, record in header.items():
        if name == "__metadata__":
            continue
        storage, logical = dtypes[record["dtype"]]
        begin, end = record["data_offsets"]
        shape = tuple(record["shape"])
        if (any(type(d) is not int or d < 0 for d in shape)
                or type(begin) is not int or type(end) is not int):
            raise ValueError("invalid tensor dimensions or offsets")
        intervals.append((begin, end))
        expected = int(np.prod(shape, dtype=object)) * np.dtype(storage).itemsize
        if begin < 0 or end - begin != expected or 8 + size + end > end_of_file:
            raise ValueError("invalid tensor storage: " + name)
        raw = np.memmap(path, dtype=storage, mode="r", offset=8 + size + begin, shape=shape)
        result[name] = Tensor(raw, logical)
    cursor = 0
    for begin, end in sorted(intervals):
        if begin != cursor or end < begin:
            raise ValueError("overlapping or incomplete tensor storage")
        cursor = end
    if cursor != end_of_file - size - 8:
        raise ValueError("unclaimed tensor storage")
    return result


def capture_inputs(path, nodes, supplied=None):
    """The capture's user inputs, or `supplied` user inputs in their place (input_000, input_001, ... in source order)."""
    from . import Tensor
    users = [n for n in nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
    result = {}
    name = (lambda index: f"input_{index:03d}") if supplied else (lambda index: f"in{index}")
    with np.load(checked_path(supplied or Path(path) / "inputs.npz"), allow_pickle=False) as arrays:
        if supplied and set(arrays.files) != {name(index) for index in range(len(users))}:
            raise ValueError("supplied inputs must be exactly the source user inputs input_000 to input_%03d" % (len(users) - 1))
        for index, node in enumerate(users):
            raw = np.ascontiguousarray(arrays[name(index)])
            meta = node["results"][0]
            dtype = meta["dtype"]
            if dtype == "bfloat16":
                if raw.dtype == np.float32 and not np.any(raw.view(np.uint32) & 0xffff):
                    raw = (raw.view(np.uint32) >> 16).astype(np.uint16)
                if raw.dtype != np.uint16:
                    raise ValueError("BF16 input does not contain exact words")
                logical = "bf16"
            else:
                storage, logical = {"int64": (np.dtype("int64"), "i64"), "float32": (np.dtype("float32"), "f32"),
                                    "bool": (np.dtype("bool"), "bool")}[dtype]
                if raw.dtype != storage:
                    raise ValueError("input dtype differs")
                if logical == "f32":
                    raw = raw.view(np.uint32)
            if list(raw.shape) != meta["shape"]:
                raise ValueError("input shape differs")
            result[node["id"]] = Tensor(raw, logical)
    return result


def export_nodes(path):
    """Inspect serialized source graph metadata, without loading a framework program."""
    with zipfile.ZipFile(checked_path(path)) as archive:
        from .export_io import _member
        candidates = [_member(n) for n in archive.namelist()
                      if n.endswith(("/models/model.json", "serialized_exported_program.json"))]
        if len(candidates) != 1:
            raise ValueError("expected one serialized export graph")
        document = json.loads(archive.read(candidates[0]))
    nodes = document["graph_module"]["graph"]["nodes"]
    return [{"id": (n.get("name") or f"source_node_{i}"), "op": "call_function",
             "target": n["target"].removeprefix("torch.ops."),
             "args": n.get("inputs", []), "kwargs": {}} for i, n in enumerate(nodes)]
