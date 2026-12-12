"""Lift proved source constants without using example inputs or lifted state."""

from hashlib import sha256
import operator

import numpy as np
import torch
from torch.export.graph_signature import InputKind, InputSpec, TensorArgument
from torch.fx import Node, map_arg

from .reference_eval.constant_rows import ALIAS_EDGES, CONSTANT_EDGES, CONSTANT_ROWS, _FRESH, check_constant_row


def _possibly_written(graph):
    """Conservatively follow alias returns and mark storage passed to a writer."""
    origins, written = {}, set()

    def sources(value):
        roots = set()
        map_arg(value, lambda node: roots.update(origins[node]))
        return roots

    for node in graph.nodes:
        origins[node] = {node}
        if node.op != "call_function":
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is None:
            roots = sources((node.args, node.kwargs))
            if node.target is not operator.getitem:
                written.update(roots)
            origins[node].update(roots)
            continue
        # PT2 reload can lose storage identity, and schemas omit some aliases.
        if str(node.target) not in _FRESH:
            origins[node].update(sources((node.args, node.kwargs)))
        for i, argument in enumerate(schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                value = node.args[i] if i < len(node.args) else node.kwargs.get(argument.name)
                written.update(sources(value))
    return {node for node, roots in origins.items() if roots & written}


def prove_constants(graph, retained=()):
    """Evaluate only operations with a bounded, immutable constructor ancestry."""
    mutable = _possibly_written(graph)
    proved, backing = {}, {}

    def resolve(value):
        if isinstance(value, Node):
            return proved[value]
        if isinstance(value, (tuple, list)):
            return [resolve(item) for item in value]
        if isinstance(value, (torch.dtype, torch.device)):
            return str(value)
        if isinstance(value, (torch.layout, torch.memory_format)):
            return str(value).removeprefix("torch.")
        if type(value) in (int, float, str, bool, type(None)):
            return value
        raise ValueError("constant argument is not a literal or proved source result")

    for node in graph.nodes:
        target = str(node.target)
        if (node.op != "call_function" or target not in CONSTANT_ROWS | CONSTANT_EDGES or node in mutable
                or any(operand not in proved for operand in node.all_input_nodes)):
            continue
        meta = node.meta.get("val")
        if not isinstance(meta, torch.Tensor) or not meta.is_contiguous():
            continue
        try:
            proved[node] = check_constant_row(target, resolve(node.args),
                {key: resolve(value) for key, value in node.kwargs.items()},
                dict(dtype=str(meta.dtype), shape=tuple(meta.shape), device=str(meta.device)))
        except (ValueError, OverflowError, IndexError):
            # Keep the original computation when its source proof refuses it.
            continue
        size = meta.untyped_storage().nbytes()
        if target in ALIAS_EDGES and node.all_input_nodes:
            parent = node.all_input_nodes[0]
            if proved[parent].dtype == proved[node].dtype and not node.kwargs.get("copy", False):
                size = max(size, backing[parent])
        backing[node] = size
    # A new dense allocation can only replace an exposed view when its
    # complete storage geometry survives. Internal views may still fold.
    retained = {site for site, _ in retained}
    geometry_changes = {
        node for node in proved if (meta := node.meta["val"]).storage_offset() != 0
        or backing[node] != meta.numel() * meta.element_size()
    }
    while exposed := {node for node in geometry_changes if node in proved
                      and (node.name in retained or any(user not in proved for user in node.users))}:
        for node in tuple(proved):
            if node in exposed or any(operand not in proved for operand in node.all_input_nodes):
                del proved[node]
    return proved


def fold_constants(saved, retained, proved):
    """Turn observable endpoints of closed source computations into immutable bindings."""
    graph = saved.graph
    if not proved:
        return {}
    retained = {site for site, _ in retained}
    specs = saved.graph_signature.input_specs
    first_user = next((i for i, spec in enumerate(specs) if spec.kind == InputKind.USER_INPUT), len(specs))
    boundary = next(node for node in graph.nodes
                    if node.op != "placeholder" or first_user < len(specs) and node.name == specs[first_user].arg.name)
    receipt = {}
    for node, value in proved.items():
        site = node.name
        raw = value.raw.tobytes(order="C")
        receipt[site] = dict(target=str(node.target), operands=[arg.name for arg in node.all_input_nodes],
                             dtype=value.dtype, shape=list(value.raw.shape), sha256=sha256(raw).hexdigest())
        if site not in retained and all(user in proved for user in node.users):
            continue
        target = f"_atlas_constant_{site}"
        if target in saved.constants or target in saved.state_dict:
            raise ValueError("constant binding name collides with original state")
        meta = node.meta["val"]
        storage = torch.from_numpy(np.array(value.raw, copy=True, order="C")).view(meta.dtype)
        constant = torch.empty_strided(tuple(meta.shape), tuple(meta.stride()), dtype=meta.dtype)
        constant.copy_(storage)
        original_users = tuple(node.users)
        with graph.inserting_before(boundary):
            binding = graph.placeholder(target)
        binding.meta["val"] = meta
        old_name = node.name
        node.name = f"{binding.name}_folded"
        binding.name = old_name
        specs.insert(first_user, InputSpec(InputKind.CONSTANT_TENSOR, TensorArgument(binding.name), target))
        first_user += 1
        saved.constants[target] = constant
        receipt[site]["binding"] = target
        for user in original_users:
            user.replace_input_with(node, binding)
    for node in reversed(proved):
        if node.users:
            raise ValueError("constant cone retains an unbound user")
        graph.erase_node(node)
    graph.lint()
    saved.graph_module.recompile()
    return receipt
