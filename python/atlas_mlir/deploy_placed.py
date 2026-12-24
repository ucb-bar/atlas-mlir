"""Deploy a frozen, placed image graph through the stages of an authored deployment."""
from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import runpy

from . import deployment_gate, deployment_kit, deployment_link, shared_build
from .deploy import Refusal, check_hashes, digest
from .toolchain import data_root

BF16_HALF_ROW_BYTES = 64 // 2


def direct_ports(tensors, ports):
    """Each port carries its fixture tensor unchanged. Otherwise the ports are panels of one logical tensor."""
    return len(ports) == len(tensors) and all(
        (t.dtype.lower(), tuple(t.shape), t.nbytes) == (p.element, tuple(p.shape), p.nbytes)
        for t, p in zip(tensors, ports))


def panel_grid(tensors, ports):
    """Check that equal ports tile one logical (..., N) tensor row-major, the last row and column zero-padded."""
    if len(tensors) != 1:
        raise Refusal('fixture and placed interface disagree')
    tensor, = tensors
    rows, width = prod(tensor.shape[:-1]), tensor.shape[-1]
    height, span = prod(ports[0].shape[:-1]), ports[0].shape[-1]
    if (any(p.element != tensor.dtype.lower() or p.shape != ports[0].shape for p in ports)
            or len(ports) != -(-rows // height) * -(-width // span)):
        raise Refusal('placed panels do not cover the fixture')
    size = tensor.nbytes // (rows * width)
    return rows, width * size, height, span * size


def _panels(buffers, tensors, ports):
    """Map logical fixture bytes to the ordered arguments or returns of the checked entry."""
    import numpy as np

    if direct_ports(tensors, ports):
        return buffers
    rows, width, height, span = panel_grid(tensors, ports)
    data, = buffers
    matrix = np.pad(np.frombuffer(data, dtype=np.uint8).reshape(rows, width), ((0, -rows % height), (0, -width % span)))
    return tuple(matrix[i:i + height, j:j + span].tobytes()
                 for i in range(0, matrix.shape[0], height) for j in range(0, matrix.shape[1], span))


def _join(buffers, tensors, ports):
    """Crop the returned panels back to the logical results. Padded tails are layout, not results."""
    import numpy as np

    if direct_ports(tensors, ports):
        return tuple(buffers)
    rows, width, height, span = panel_grid(tensors, ports)
    parts = [np.frombuffer(b, dtype=np.uint8).reshape(height, span) for b in buffers]
    count = -(-width // span)
    matrix = np.block([parts[i:i + count] for i in range(0, len(parts), count)])
    return (matrix[:rows, :width].tobytes(),)


_LAYOUT = ('aten._to_copy.default', 'aten.cat.default', 'aten.expand.default', 'aten.pad.default',
           'aten.permute.default', 'aten.reshape.default', 'aten.slice.Tensor')


# The integer exponent arithmetic that a site with a scale computed at run time leaves on the host.
_PACK_SCALE = ('aten.clamp.default', 'aten.mul.Tensor', 'aten.ne.Scalar', 'aten.sub.Tensor')
_PRODUCT_SCALE = ('aten.add.Tensor', 'aten.clamp.default', 'aten.__rshift__.Scalar', 'aten.sub.Tensor', 'aten.mul.Tensor',
                  'aten.view.dtype')
_SCALE = {'atlas.quantize_act.default': _PACK_SCALE, 'atlas.qk_matmul.default': _PRODUCT_SCALE,
          'atlas.pv_matmul.default': _PRODUCT_SCALE}


def unplanned_host_calls(source, host):
    """Return the calls whose host placement differs from the capture receipt.

    The host runs every call of a host operation. Of an authored site it may
    also run the panel layout and casts that capture added, the exponent
    constant, and, for a site whose scale is computed at run time, the integer
    arithmetic on that scale.
    """
    calls, lineage = source['occurrences'], source['lineage']
    planned = {name: op['target'] for op in source['host_operations'] for name in lineage[op['site']]}
    authored = {r['site']: r['overload'] for r in source['reports'] if r['status'] == 'replaced'}
    live = {call['site'] for call in calls.values() if call['target'] == 'atlas_contract.pack_scaled.default'}
    constants = {name for site in authored for name in lineage[site] if name not in calls}

    def stays(name):
        call = calls.get(name)
        if call is None or call['site'] not in authored:
            return name in constants
        overload = authored[call['site']]
        if call['target'] in _LAYOUT:
            return True
        scale = _SCALE.get(overload, ()) if overload != 'atlas.quantize_act.default' or call['site'] in live else ()
        # A product restores each tile on the device, so only its exponent arithmetic stays.
        return call['target'] in scale

    return {name for name in host if name not in planned and not stays(name)} | (planned.keys() - host)


def passes_through(node, env):
    """Whether a host call that left no operation is a view or cast that hands on its input's type and bytes."""
    import torch

    # An operation that computes may leave its input unchanged on one run. Only a view by its schema can be absent.
    if not getattr(node.target, 'is_view', False):
        return False
    value, result = env[node.args[0]], env[node]
    return (isinstance(result, torch.Tensor) and result.dtype == value.dtype and result.numel() == value.numel()
            and torch.equal(*(v.contiguous().reshape(-1).view(torch.uint8) for v in (result, value))))


def unnamed_constants(nodes, regions):
    """Return the constants that no host region names.

    Lowering merges equal constants, and writes a constant inside each region that uses it. The results of those
    regions show its value on the inputs that are run.
    """
    named = set().union(*regions.values())
    return {n for n in nodes if n.op == 'call_function' and not n.all_input_nodes and n.name not in named}


def changed_calls(nodes, env, regions, folded):
    """Return the calls that left no operation, and are neither an unnamed constant nor hand on their input."""
    constants = unnamed_constants(nodes, regions)
    return [n.name for n in nodes if n.name in folded and n not in constants and not passes_through(n, env)]


def _lowered_values(nodes, env, regions):
    """Return the calls that left no operation, and a function that gives the call which a value comes from.

    It looks through a call that no region holds only when that call hands on its input's bytes, because such a
    call left no operation. Lowering keeps one of the equal calls of a region or of the device, which read the
    same value in the same shape.
    """
    from torch.fx.node import map_arg

    owners, first, kept = {}, {}, {}
    for symbol, names in regions.items():
        for name in names:
            owners.setdefault(name, []).append(symbol)
    folded = {n.name for n in nodes if n.op == 'call_function' and n.name not in owners and passes_through(n, env)}

    def source(node):
        while node.name in folded:
            node = node.args[0]
        return first.get(node, node)

    for node in nodes:
        if node.op == 'call_function' and node.name not in folded:
            args = map_arg((node.args, node.kwargs), lambda arg: (source(arg), getattr(env[arg], 'shape', None)))
            call = tuple(owners.get(node.name, ())), node.target, repr(args)
            first[node] = kept.setdefault(call, node)
    return folded, source


def region_differences(nodes, env, regions, hosts, raw):
    """Return the host regions whose reads or results differ from the captured program.

    A region reads the values it first uses and returns those used outside it, as captured. Its host function may
    take the reads in another order, so they are compared as a multiset, and the results in order. A constant that no
    region names is not read, because lowering writes it inside each region that uses it. A wrong one shows only where
    it changes a result on the inputs that are run.

    Lowering may merge the first operation of a call with an equal one of an earlier region, which then names the call
    too. So a region has to match without the calls that a later region names, or with those of them that it returns.
    """
    import torch

    folded, source = _lowered_values(nodes, env, regions)
    constants = unnamed_constants(nodes, regions)

    def readers(node):
        for user in node.users:
            yield from readers(user) if user.name in folded else (user,)

    def read_outside(node, names):
        return any(u.name not in names for u in readers(node))

    differ, later = [], set()
    for symbol, args, results in reversed(hosts):
        region, results = regions[symbol], list(results)
        begun = {n.name for n in nodes if n.name in region & later and read_outside(n, region)
                 and not (isinstance(env[n], torch.Tensor) and raw(env[n]) in results)}
        for names in (region - later, region - begun):
            inside = [n for n in nodes if n.name in names]
            reads = dict.fromkeys(a for n in inside for a in map(source, n.all_input_nodes)
                                  if a.name not in names and a not in constants)
            returned = {source(n) for n in inside if read_outside(n, names)}
            if (Counter(raw(env[n]) for n in reads) == Counter(args)
                    and [raw(env[n]) for n in inside if n in returned] == results):
                break
        else:
            differ.insert(0, symbol)
        later |= region
    return differ


def captured_lanes(engine, raw, regions):
    """Return the operands and the result of each captured call of a lane with an integer port that a launch shows."""
    import torch

    nodes = list(engine.module.graph.nodes)
    _, source = _lowered_values(nodes, engine.env, regions)
    captured, chains = {}, {}
    for node in nodes:
        if node.op == 'call_function' and getattr(node.target, 'namespace', None) == 'atlas_contract':
            operands = [v for v in node.args if isinstance(v, torch.fx.Node)]
            if any(engine.env[v].dtype == torch.int32 for v in (*operands, node)):
                # A seed is the result of the same lane on the tile before. It stays on the device, so a
                # launch shows the tiles of the whole chain and the result of its last call.
                seeded = [v for v in operands[1:] if v.target is node.target]
                chains[node] = (*(tile for v in seeded for tile in chains[v]),
                                *(raw(engine.env[v]) for v in operands if v not in seeded))
                if any(user.target is not node.target or node not in user.args[1:] for user in node.users):
                    captured[source(node)] = chains[node], raw(engine.env[node])
    return captured


def lanes_match(launched, engine, raw, regions):
    """Compare each launched call of a lane with an integer port against the captured calls on the same input.

    The captured program computes every live exponent again, so a stale or shifted exponent differs
    from it even when the packed codes agree with their scale.
    """
    return Counter(launched) == Counter(captured_lanes(engine, raw, regions).values())
