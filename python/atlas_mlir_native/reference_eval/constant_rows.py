"""Exact source rules for closed integer and mask expressions."""

from hashlib import sha256
from math import prod

import numpy as np

from .evaluator import Tensor, _bind, _call, _dtype, _references, _resolve, _sites

# Views and Boolean conversions let a proof follow the operands of a mask row.
# Placeholders and lifted state are deliberately absent from this vocabulary.
CONSTANT_ROWS = frozenset({
    "aten.arange.default", "aten.arange.start", "aten.arange.start_step",
    "aten.ones.default", "aten.new_ones.default", "aten.zeros.default",
    "aten.add.Tensor", "aten.sub.Tensor", "aten.diff.default", "aten.cumsum.default",
    "aten.eq.Tensor", "aten.le.Tensor", "aten.ge.Scalar", "aten.ne.Scalar",
    "aten.__and__.Tensor", "aten.where.ScalarOther", "aten.index.Tensor",
})
CONSTANT_EDGES = frozenset({
    "aten.unsqueeze.default", "aten.slice.Tensor", "aten.view.default", "aten.reshape.default",
    "aten.expand.default", "aten.to.dtype", "aten.to.device", "aten.to.dtype_layout",
    "aten._to_copy.default",
})
ALIAS_EDGES = CONSTANT_EDGES - {"aten._to_copy.default"}
_POINTWISE = {
    "aten.eq.Tensor": ("i64", "i64"), "aten.le.Tensor": ("i64", "i64"),
    "aten.ge.Scalar": ("i64", 0), "aten.ne.Scalar": ("i64", 1),
    "aten.__and__.Tensor": ("bool", "bool"),
}
_MAX_ELEMENTS = 1 << 20
_FRESH = CONSTANT_ROWS | {"aten._to_copy.default", "aten.clone.default", "aten.lift_fresh_copy.default"}
_ATEN_WRITERS = frozenset({
    "_batch_norm_with_update", "_native_batch_norm_legit", "rrelu_with_noise",
    "fused_moving_avg_obs_fake_quant", "_fused_moving_avg_obs_fq_helper",
    "_cummax_helper", "_cummin_helper", "set_data",
})


def written_storage(nodes):
    """Find potential source writes without trusting claims or loading Torch schemas."""
    origins, written = {}, set()
    for node in nodes:
        refs = set(_references((node.get("args", ()), node.get("kwargs", {}))))
        parents = set().union(*(origins.get(ref, {ref}) for ref in refs))
        target = node["target"]
        if node["op"] == "call_function":
            parts = target.split(".")
            if len(parts) == 3 and parts[0] == "aten":
                _, name, overload = parts
                if name == "copy_" and node["args"]:
                    for ref in _references(node["args"][0]):
                        written.update(origins.get(ref, {ref}))
                elif (name in _ATEN_WRITERS or overload == "out" or overload.endswith("_out")
                        or "out" in node["kwargs"]
                        or name.endswith("_") and (not name.endswith("__") or name.startswith("__i"))):
                    written.update(parents)
                elif target not in _FRESH:
                    # Named out parameters may use the result's name rather
                    # than "out" (for example sort.values). Without a schema,
                    # a tensor keyword can be a destination.
                    for ref in _references(node["kwargs"]):
                        written.update(origins.get(ref, {ref}))
            elif target not in {"atlas.quantize_act.default", "atlas.qlinear.default", "atlas.qconv2d.default",
                                 "atlas.qk_matmul.default", "atlas.pv_matmul.default", "_operator.getitem",
                                 "<built-in function getitem>"}:
                written.update(parents)
        for result in node.get("results", ()):
            key = result["id"]
            origins[key] = {key} if target in _FRESH else parents | {key}
    return {key for key, roots in origins.items() if roots & written}


def check_constant_row(target, args, kwargs, result):
    """Evaluate a row from proved operands. No input, state or fixture values are accepted by the caller."""
    dtype = _dtype(result["dtype"])
    shape = tuple(result["shape"])
    if (target not in CONSTANT_ROWS | CONSTANT_EDGES or result.get("device") != "cpu"
            or any(type(n) is not int or n < 0 for n in shape) or prod(shape) > _MAX_ELEMENTS):
        raise ValueError("source is outside the bounded constant rows")

    def tensor(value, expected):
        if not isinstance(value, Tensor) or value.dtype != expected:
            raise ValueError("constant operand dtype differs from the source row")

    if target.startswith("aten.arange."):
        if (dtype != "i64" or not 1 <= len(args) <= 3 or any(type(a) is not int for a in args)
                or any(not -(1 << 63) <= a < 1 << 63 for a in args)):
            raise ValueError("constant arange needs signed INT64 literals")
        start, end, step = (0, args[0], 1) if len(args) == 1 else (*args, 1) if len(args) == 2 else args
        if step == 0 or abs(end - start) > abs(step) * _MAX_ELEMENTS:
            raise ValueError("constant arange exceeds its capture bound")
    elif target in {"aten.ones.default", "aten.new_ones.default", "aten.zeros.default"}:
        if dtype not in {"bf16", "f32", "bool"}:
            raise ValueError("constant fill dtype is outside the source rows")
        sizes = args[1] if target == "aten.new_ones.default" else args[0]
        if (not isinstance(sizes, (list, tuple)) or tuple(sizes) != shape
                or any(type(n) is not int for n in sizes)):
            raise ValueError("constant fill shape differs from the source row")
    elif target in {"aten.add.Tensor", "aten.sub.Tensor"}:
        tensor(args[0], "i64")
        literal = 0 if target == "aten.add.Tensor" else 1
        if len(args) != 2 or type(args[1]) is not int or args[1] != literal or kwargs.get("alpha", 1) != 1:
            raise ValueError("constant integer map needs its exact literal")
    elif target == "aten.diff.default":
        tensor(args[0], "i64")
    elif target == "aten.cumsum.default":
        tensor(args[0], "bool")
        if dtype != "i64":
            raise ValueError("constant mask scan must accumulate to INT64")
    elif target in _POINTWISE:
        left, right = _POINTWISE[target]
        tensor(args[0], left)
        if isinstance(right, str):
            tensor(args[1], right)
        elif type(args[1]) is not int or args[1] != right:
            raise ValueError("constant comparison needs its exact integer literal")
    elif target == "aten.where.ScalarOther":
        tensor(args[0], "bool")
        tensor(args[1], "bf16")
        if args[1].raw.ndim or type(args[2]) not in (int, float) or not np.isfinite(args[2]):
            raise ValueError("constant mask select needs BF16 scalar alternatives")
    elif target == "aten.index.Tensor":
        if args[0].dtype not in {"i64", "bool"} or not args[1]:
            raise ValueError("constant advanced index needs an integer or Boolean source")
        for index in args[1]:
            tensor(index, "i64")
    elif target.startswith(("aten.to.", "aten._to_copy.")) and dtype != "bool":
        raise ValueError("constant conversion only supports Boolean mask edges")

    value = _call(target, args, kwargs)
    if not isinstance(value, Tensor) or (value.dtype, value.raw.shape) != (dtype, shape):
        raise ValueError("constant result differs from its source type")
    return value


def authenticate_constant_rows(nodes, claims):
    """Recompute the captured constants from the serialized source, without fixture values."""
    if not claims:
        return {}
    env, owners, matched, storage = {}, {}, set(), {}
    written = written_storage(nodes)
    for node in nodes:
        if node["op"] != "call_function":
            continue
        sites = [site for site in _sites(node) if site in claims]
        if not sites:
            continue
        site, = sites
        claim = claims[site]
        result, = node["results"]
        if result["id"] in written:
            raise ValueError(f"constant source storage can be written at {site}")
        refs = [ref.removeprefix("value:") for ref in dict.fromkeys(
            _references((node["args"], node["kwargs"])))]
        if claim["target"] != node["target"] or claim["operands"] != refs:
            raise ValueError(f"constant ancestry differs from the authenticated source at {site}")
        value = check_constant_row(node["target"], _resolve(node["args"], env, owners),
                                   _resolve(node["kwargs"], env, owners), result)
        size = value.raw.nbytes
        offset = result.get("storage_offset", 0)
        # The only possible aliases in the closed vocabulary are edge
        # operations. Same-dtype edges can retain their input backing extent.
        if node["target"] in ALIAS_EDGES and refs:
            parent = "value:" + refs[0]
            if env[parent].dtype == value.dtype and not node["kwargs"].get("copy", False):
                size = max(size, storage[parent])
        if "binding" in claim and (offset or size != value.raw.nbytes):
            raise ValueError(f"constant binding loses source storage geometry at {site}")
        storage[result["id"]] = size
        if (claim["dtype"] != value.dtype or claim["shape"] != list(value.raw.shape)
                or claim["sha256"] != sha256(value.raw.tobytes(order="C")).hexdigest()):
            raise ValueError(f"constant bytes differ from the authenticated source at {site}")
        _bind(node, value, env, owners)
        matched.add(site)
    if matched != claims.keys():
        raise ValueError("constant claim is absent from the authenticated source graph")
    return env
