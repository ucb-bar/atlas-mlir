"""Read authenticated PT2 source graphs and raw storage, without torch or pickle.

This adapts PyTorch's serialized export schemas 8.15 and 8.17 to the
independent evaluator's source-trace schema.
Graph outputs retain the serialized export's flat output order.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import PurePosixPath
import struct
import zipfile

import numpy as np

from .evaluator import Tensor, _arity, _references, _select_indices
from .source_io import checked_path


# In torch/_export/serde/schema.py, 8.17 adds nested tensor arguments and
# optional node names. The reader handles both additions and their absence.
_SUPPORTED_SCHEMAS = {(8, 15), (8, 17)}

# These are serialization enum values shared by both schemas.
_DTYPES = {1: ("uint8", "u1", "u8"), 4: ("int32", "<i4", "i32"),
           5: ("int64", "<i8", "i64"), 7: ("float32", "<u4", "f32"),
           12: ("bool", "?", "bool"), 13: ("bfloat16", "<u2", "bf16")}
_FIXTURE_DTYPES = {"U8": "u8", "I32": "i32", "I64": "i64",
                   "F32": "f32", "BOOL": "bool", "BF16": "bf16"}
_DISCARDABLE = frozenset({"aten.select.int", "aten.layer_norm.default"})


def _validate_discardable(node, metadata):
    def tensor_meta(ref):
        if not isinstance(ref, dict):
            raise ValueError("discarded source operation requires a tensor")
        record = metadata.get(ref.get("value_id", ref.get("node_id")), {})
        if "shape" not in record or "dtype" not in record:
            raise ValueError("discarded source operation has unverified tensor metadata")
        return record["shape"], record["dtype"]

    args, kwargs = node.get("args", ()), node.get("kwargs", {})
    if node["target"] == "aten.select.int":
        _arity(args, kwargs, 3)
        shape, dtype = tensor_meta(args[0])
        axis, _ = _select_indices(shape, args[1], args[2])
        shape = shape[:axis] + shape[axis + 1:]
    else:
        names = ("weight", "bias", "eps", "cudnn_enable")
        _arity(args, kwargs, 2, 6, names)
        options = dict(zip(names, args[2:]))
        if options.keys() & kwargs.keys():
            raise ValueError("duplicate discarded layer norm argument")
        options.update(kwargs)
        shape, dtype = tensor_meta(args[0])
        normalized = args[1]
        if (dtype not in ("float32", "bfloat16") or not isinstance(normalized, list)
                or not normalized or any(type(d) is not int or d <= 0 for d in normalized)
                or normalized != shape[-len(normalized):]
                or type(options.get("eps", 1e-5)) not in (float, int)
                or type(options.get("cudnn_enable", True)) is not bool):
            raise ValueError("discarded layer norm has invalid arguments")
        for name in ("weight", "bias"):
            affine = options.get(name)
            if affine is not None and tensor_meta(affine) != (normalized, dtype):
                raise ValueError("discarded layer norm affine tensor differs from its normalized shape or dtype")
    results = node["results"]
    if len(results) != 1 or (results[0].get("shape"), results[0].get("dtype")) != (shape, dtype):
        raise ValueError("discarded source operation differs from result metadata")


def dead_forward_values(nodes):
    users = defaultdict(set)
    available = set()
    metadata = {}
    unproven = set()
    for node in nodes:
        refs = set(_references((node.get("args", ()), node.get("kwargs", {}))))
        for ref in refs:
            if ref not in available:
                raise ValueError(f"unknown or forward source value {ref}")
            users[ref].add(node["id"])
        available.add(node["id"])
        results = node.get("results", ())
        available.update(result["id"] for result in results)
        if node.get("target") == "aten.empty_like.default" or refs & unproven:
            unproven.update([node["id"], *(result["id"] for result in results)])
        metadata.update((result["id"], result) for result in results)
        if len(results) == 1 and not node.get("result_container"):
            metadata[node["id"]] = results[0]

    dead = {}
    for node in reversed(nodes):
        if node["op"] != "call_function" or node["target"] not in _DISCARDABLE:
            continue
        if node["target"] == "aten.layer_norm.default" and node["id"] in unproven:
            continue
        references = [node["id"], *(result["id"] for result in node["results"])]
        readers = set().union(*(users[ref] for ref in references))
        if readers <= dead.keys():
            _validate_discardable(node, metadata)
            dead[node["id"]] = {"operator": node["target"], "source_users": sorted(readers)}
    return dead


def _member(name):
    if (not isinstance(name, str) or "\\" in name
            or PurePosixPath(name).is_absolute()
            or any(p in ("", ".", "..") for p in name.split("/"))):
        raise ValueError("invalid serialized export member")
    return name


def _json(archive, name):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate serialized export JSON key")
            result[key] = value
        return result
    return json.loads(archive.read(_member(name)), object_pairs_hook=unique,
                      parse_constant=lambda v: (_ for _ in ()).throw(
                          ValueError("nonfinite serialized export JSON")))


def _union(value):
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError("invalid serialized export union")
    return next(iter(value.items()))


def _dtype(value):
    if type(value) is not int or value not in _DTYPES:
        raise ValueError(f"unsupported serialized source dtype {value!r}")
    return _DTYPES[value]


def _integer(value):
    kind, number = _union(value)
    if kind != "as_int" or type(number) is not int:
        raise ValueError("symbolic tensor dimensions/strides require runtime shape support")
    return number


def _meta(meta):
    dtype, storage, logical = _dtype(meta["dtype"])
    shape = [_integer(x) for x in meta["sizes"]]
    if any(x < 0 for x in shape) or meta.get("layout") != 7:
        raise ValueError("only nonnegative strided source tensor shapes are admitted")
    device = meta["device"]
    if device != {"type": "cpu", "index": None}:
        raise ValueError("only CPU source tensor metadata is admitted")
    return dtype, storage, logical, shape


def _value_id(name):
    return "value:" + name


def _ref(name):
    if not isinstance(name, str) or not name:
        raise ValueError("invalid serialized source value name")
    return {"value_id": _value_id(name)}


def _argument(value):
    kind, value = _union(value)
    if kind == "as_tensor":
        return _ref(value["name"])
    if kind in {"as_tensors", "as_nested_tensors"}:
        def tensors(x):
            return [tensors(y) for y in x] if isinstance(x, list) else _ref(x["name"])
        return tensors(value)
    if kind == "as_none":
        return None
    if kind in {"as_int", "as_float", "as_bool", "as_string",
                "as_ints", "as_floats", "as_bools", "as_strings", "as_int_lists"}:
        return value
    if kind in {"as_sym_int", "as_sym_bool", "as_sym_float"}:
        subkind, value = _union(value)
        if subkind == "as_name":
            return _ref(value)
        if subkind in {"as_int", "as_bool", "as_float"}:
            return value
    if kind in {"as_sym_ints", "as_sym_bools", "as_sym_floats"}:
        singular = kind[:-1]
        return [_argument({singular: x}) for x in value]
    if kind == "as_scalar_type":
        return {"kind": "dtype", "value": _dtype(value)[0]}
    if kind == "as_device":
        if value != {"type": "cpu", "index": None}:
            raise ValueError("only CPU serialized device arguments are admitted")
        return {"kind": "device", "value": "cpu"}
    if kind == "as_layout" and value == 7:
        return {"kind": "layout", "value": "strided"}
    if kind == "as_memory_format" and value in {1, 4}:
        return {"kind": "memory_format", "value": {1: "contiguous_format", 4: "preserve_format"}[value]}
    raise ValueError(f"unsupported serialized source argument {kind}")


def _result(value, tensor_values):
    kind, item = _union(value)
    if kind == "as_tensor":
        name = item["name"]
        metadata = tensor_values[name]
        dtype, _, _, shape = _meta(metadata)
        return {"id": _value_id(name), "dtype": dtype, "shape": shape, "device": "cpu",
                "storage_offset": _integer(metadata["storage_offset"])}
    if kind in {"as_sym_int", "as_sym_bool", "as_sym_float"}:
        subkind, name = _union(item)
        if subkind == "as_name":
            return {"id": _value_id(name)}
    raise ValueError(f"unsupported serialized source result {kind}")


def _storage(archive, path, prefix, record):
    if record.get("use_pickle") is not False:
        raise ValueError("pickled source tensors are not admitted")
    dtype, storage, logical, shape = _meta(record["tensor_meta"])
    meta = record["tensor_meta"]
    strides = [_integer(x) for x in meta["strides"]]
    offset = _integer(meta["storage_offset"])
    if len(strides) != len(shape) or offset < 0 or any(x < 0 for x in strides):
        raise ValueError("invalid source tensor strides/storage offset")
    name = _member(prefix + "/" + _member(record["path_name"]))
    info = archive.getinfo(name)
    itemsize = np.dtype(storage).itemsize
    extent = offset + (1 + sum((d - 1) * s for d, s in zip(shape, strides))
                       if math.prod(shape) else 0)
    if info.file_size < extent * itemsize or info.file_size % itemsize:
        raise ValueError("source tensor storage is truncated or misaligned")
    if info.flag_bits & 1:
        raise ValueError("encrypted source storage is not admitted")
    if info.compress_type == zipfile.ZIP_STORED and info.file_size:
        if info.compress_size != info.file_size:
            raise ValueError("stored source member has inconsistent compressed length")
        # Keep ZipFile's filename and overlapping-member checks when mapping
        # storage directly. Opening performs these checks without reading data.
        with archive.open(info):
            pass
        # The enclosing PT2 is authenticated by ExportBundle. Map only its raw
        # storage payload; do not deserialize sample_inputs or any pickle.
        with path.open("rb") as stream:
            stream.seek(info.header_offset)
            header = stream.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise ValueError("invalid local source storage header")
        filename_size, extra_size = struct.unpack_from("<HH", header, 26)
        begin = info.header_offset + 30 + filename_size + extra_size
        if begin + info.file_size > path.stat().st_size:
            raise ValueError("source storage exceeds authenticated archive")
        raw = np.memmap(path, dtype="u1", mode="r", offset=begin, shape=info.file_size)
    else:
        raw = archive.read(name)
    words = np.ndarray(tuple(shape), dtype=storage, buffer=raw, offset=offset * itemsize,
                       strides=tuple(x * itemsize for x in strides))
    return Tensor(words, logical)


def _archive_graph(archive):
    names = archive.namelist()
    if len(set(names)) != len(names):
        raise ValueError("duplicate serialized export archive member")
    candidates = [_member(n) for n in names if n.endswith("/models/model.json")]
    if len(candidates) != 1:
        raise ValueError("expected one raw-storage PT2 source graph")
    model_path, = candidates
    document = _json(archive, model_path)
    version = document.get("schema_version")
    if (not isinstance(version, dict) or version.keys() != {"major", "minor"}
            or type(version["major"]) is not int or type(version["minor"]) is not int
            or (version["major"], version["minor"]) not in _SUPPORTED_SCHEMAS):
        raise ValueError("unsupported serialized export schema; expected 8.15 or 8.17")
    prefix = model_path.removesuffix("/models/model.json")
    if archive.read(_member(prefix + "/byteorder")) != b"little":
        raise ValueError("only little-endian raw source storage is admitted")
    return prefix, document["graph_module"]


def _node_id(source, index):
    return source.get("name") or f"source_node_{index}"


def quantizer_sites(path):
    """Bind each serialized quantizer's result names to its reference node ID."""
    with zipfile.ZipFile(checked_path(path)) as archive:
        _, module = _archive_graph(archive)
    sites = {}
    for index, node in enumerate(module["graph"]["nodes"]):
        if node["target"].removeprefix("torch.ops.") == "atlas.quantize_act.default":
            results = tuple(item["as_tensor"]["name"] for item in node["outputs"])
            if len(results) != 2 or len(set(results)) != 2 or results in sites:
                raise ValueError("ambiguous serialized quantizer results")
            sites[results] = _node_id(node, index)
    return sites


def export_sources(bundle, case_index=0):
    """Return ``(nodes, constants, inputs)`` from an authenticated ExportBundle.

    Only fixture inputs are read. Supplied fixture outputs never participate in
    generating reference values. Unsupported schemas, mutations, tensor kinds,
    and unbacked symbolic shapes fail explicitly rather than invoking torch.
    """
    if type(case_index) is not int or not 0 <= case_index < len(bundle.fixtures):
        raise ValueError("fixture case index is outside the authenticated bundle")
    bundle.verify_unchanged()
    path = checked_path(bundle.graph_path)
    with zipfile.ZipFile(path) as archive:
        prefix, module = _archive_graph(archive)
        graph, signature = module["graph"], module["signature"]
        configs = {}
        for group in ("weights", "constants"):
            base = prefix + "/data/" + group
            config = _json(archive, base + "/model_" + group + "_config.json")["config"]
            for name, record in config.items():
                if name in configs:
                    raise ValueError("duplicate serialized source tensor binding")
                configs[name] = base, record
        nodes, constants, inputs, ids, values = [], {}, {}, set(), set()

        def append(node):
            if node["id"] in ids or node["id"] in values:
                raise ValueError("duplicate serialized source node/value id")
            ids.add(node["id"])
            for result in node.get("results", []):
                if result["id"] in values or result["id"] in ids:
                    raise ValueError("duplicate serialized source result id")
                values.add(result["id"])
            nodes.append(node)

        input_specs = signature["input_specs"]
        if len(graph["inputs"]) != len(input_specs):
            raise ValueError("source graph/signature input count differs")
        fixture_inputs = iter(bundle.fixtures[case_index].inputs)
        for source_input, spec in zip(graph["inputs"], input_specs):
            kind, binding = _union(spec)
            name = _union(source_input)[1]["name"]
            argument = binding["arg"]
            binding_name = argument.get("name", argument.get("as_tensor", {}).get("name"))
            if name != binding_name:
                raise ValueError("source graph/signature input binding differs")
            result = _result(source_input, graph["tensor_values"])
            node = {"id": name, "op": "placeholder", "target": name, "results": [result]}
            if kind == "user_input":
                node["input_kind"] = "USER_INPUT"
                fixture = next(fixture_inputs, None)
                if fixture is None or fixture.dtype not in _FIXTURE_DTYPES:
                    raise ValueError("missing or unsupported source fixture input")
                value = Tensor(fixture.to_numpy(), _FIXTURE_DTYPES[fixture.dtype])
                inputs[name] = value
            elif kind in {"parameter", "buffer", "tensor_constant"}:
                target = binding[kind + "_name"]
                node["input_kind"] = {"parameter": "PARAMETER", "buffer": "BUFFER",
                                      "tensor_constant": "CONSTANT_TENSOR"}[kind]
                node["input_target"] = target
                if target not in configs:
                    raise ValueError("source tensor has no raw serialized binding: " + target)
                base, record = configs[target]
                value = _storage(archive, path, base, record)
                constants[target] = value
            else:
                raise ValueError("unsupported source input signature kind: " + kind)
            if value.dtype != _dtype(graph["tensor_values"][name]["dtype"])[2] or list(value.raw.shape) != result["shape"]:
                raise ValueError("source input storage differs from graph metadata: " + name)
            append(node)
        if next(fixture_inputs, None) is not None:
            raise ValueError("fixture has more inputs than source signature")
        for index, source in enumerate(graph["nodes"]):
            name = _node_id(source, index)
            try:
                args, kwargs = [], {}
                for item in source["inputs"]:
                    value = _argument(item["arg"])
                    if item.get("kind") == 1:
                        if kwargs:
                            raise ValueError("positional source argument follows a keyword")
                        args.append(value)
                    elif item.get("kind") == 2 and item["name"] not in kwargs:
                        kwargs[item["name"]] = value
                    else:
                        raise ValueError("invalid serialized source argument kind/name")
                outputs = source["outputs"]
                node = {"id": name, "op": "call_function", "target": source["target"].removeprefix("torch.ops."),
                        "args": args, "kwargs": kwargs}
                if len(outputs) == 1 and "as_tensors" in outputs[0]:
                    _, items = _union(outputs[0])
                    if not isinstance(items, list):
                        raise ValueError("invalid serialized source tensor list")
                    outputs = [{"as_tensor": item} for item in items]
                    node["result_container"] = True
                node["results"] = [_result(x, graph["tensor_values"]) for x in outputs]
                append(node)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"serialized source node {name} ({source['target']}): {exc}") from exc
        outputs = signature["output_specs"]
        if len(outputs) != len(graph["outputs"]):
            raise ValueError("source graph/signature output count differs")
        for value, spec in zip(graph["outputs"], outputs):
            kind, record = _union(spec)
            if kind != "user_output" or record["arg"] != value:
                raise ValueError("source mutations or non-user outputs are not admitted")
        output = [_argument(x) for x in graph["outputs"]]
        if graph["is_single_tensor_return"]:
            if len(output) != 1:
                raise ValueError("single source output has inconsistent arity")
            output = output[0]
        append({"id": "__source_output__", "op": "output", "target": "output", "args": [output]})
    return nodes, constants, inputs
