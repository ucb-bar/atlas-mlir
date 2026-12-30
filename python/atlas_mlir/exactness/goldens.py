"""Seal MXU hardware fixtures from a native FP8 FX export, independently of compilation."""
import argparse
import hashlib
import importlib.util
import json
import operator
import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch._inductor import config as inductor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._pytree import tree_leaves


CPUINFO = Path('/proc/cpuinfo')
# atlas-torchao eea3fae. The replay imports the FX registrations and integer accumulator by name.
SOURCES = {
    'scripts.tile_flow.hw_fixtures': '5ae486e98b682eeeffaa9bd35c8485096a3218615a3a1dc70963e78195b8ea8f',
    'mxu.accum_torch': '68eebd2333ce30c6cc29d9a02308e37ee98646a7fc1941d70e88c3e015e525a9',
    'exporter.atlas_fx_ops': 'eddfb125ab67fc327f72c061e7a576bf8566cefe597f04c2a22dcc6186ba4f2c',
    'reference.ref_numerics': '3d9c8c4284121c6f8b71b75643619b61669796597112cd1969173223eedea470',
    'algos.granularity': '02ba6e6a4bd85116ea16a2d441c70ea69555222a28034044efe075a04d1f2c11',
}
VARIANT = 'numba'
UNITS = ('mxu0', 'mxu1')
# The departure that is approved for each row program. A row without one takes RULE.
SOFTMAX = 'BF16 softmax with an FP32 entry cast'
TABLES = 'SiLU, sigmoid, and GELU on the Atlas tables, with erf GELU in tanh form'
DECIDED = {torch.ops.aten.rms_norm.default: 'BF16 RMSNorm with an FP32 entry cast',
           torch.ops.aten.layer_norm.default: 'BF16 LayerNorm on the Atlas tables',
           torch.ops.aten.softmax.int: SOFTMAX, torch.ops.aten._softmax.default: SOFTMAX,
           torch.ops.aten.gelu.default: TABLES, torch.ops.aten.silu.default: TABLES,
           torch.ops.aten.sigmoid.default: TABLES}
RULE = 'not approved, it runs on Atlas and its difference is measured'
ENTRY = f'FP32 activation input rounded once to BF16, {RULE}'
NAMED = 'BF16 adds truncate, approved for bias and residual adds'
LANES = {torch.ops.aten.add.Tensor: 'add', torch.ops.aten.sub.Tensor: 'sub',
         torch.ops.aten.mul.Tensor: 'mul', torch.ops.aten.neg.default: 'mul'}
RULED = f'BF16 adds truncate, here another add or a rounded constant, {RULE}'
SUBTRACTED = f'BF16 differences truncate as the sums do, and a constant is rounded to BF16 first, {RULE}'
WIDE = ('FP32 operands of a sum, difference, or product rounded once to BF16, '
        f'{RULE}, here and in outputs_against_export')
CUMULATED = f'BF16 cumulative sums add each row prefix pairwise in FP32 and round once, and a NaN fills its row, {RULE}'
STEP = 'timestep on VMUL, VSIN, and VCOS with BF16 angles'
LAST_STEP, HIGHEST_FREQUENCY = 99, 1  # the ends of the range that was measured
EQUAL = 'none, the Penguin and FX products are equal on every pair of BF16 words except in the bytes of a NaN'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def hardware():
    src = Path(os.environ['ATLAS_TORCHAO_ROOT']).resolve() / 'src'
    paths = {name: src.joinpath(*name.split('.')).with_suffix('.py') for name in SOURCES}
    for name, path in paths.items():
        if digest(path) != SOURCES[name]:
            raise ValueError(f'{path} differs from the pinned hardware reference')
    spec = importlib.util.spec_from_file_location('hw_fixtures', paths.pop('scripts.tile_flow.hw_fixtures'))
    hw = importlib.util.module_from_spec(spec)
    original = sys.path[:]
    try:
        spec.loader.exec_module(hw)
    finally:
        sys.path[:] = original
    for name, path in paths.items():
        if Path(sys.modules[name].__file__).resolve() != path:
            raise ImportError(f'{name} was loaded from outside {src}')
    return hw


def authorized(policy, site):
    """A site's own allowed_mxu narrows the export's list, which defaults to MXU1 alone."""
    allowed = policy['accumulate'].get('allowed_mxu', ['mxu1'])
    units = policy['sites'][site].get('allowed_mxu', allowed)
    for choices in (allowed, units):
        if (not isinstance(choices, list) or not choices or len(set(choices)) != len(choices)
                or not set(choices) <= set(UNITS)):
            raise ValueError(f'{site}: invalid allowed_mxu')
    if not set(units) <= set(allowed):
        raise ValueError(f'{site}: allowed_mxu widens the export')
    return units


def resolve_unit(policy, site, selected=None):
    if not policy or site not in policy.get('sites', {}) or not isinstance(policy.get('accumulate'), dict):
        raise ValueError(f'{site}: missing policy')
    choices = authorized(policy, site)
    unit = selected if selected is not None else choices[0] if len(choices) == 1 else None
    if unit is None:
        raise ValueError(f'{site}: select one of {choices}')
    if unit not in choices:
        raise ValueError(f'{site}: {unit} is not authorized')
    return unit


def product_site(node, turns=(torch.ops.aten.transpose.int,)):
    """Return the policy site that both packs of an attention product name, or None when neither names one.

    The exporter tags each pack "<site>:<operand>" and matches by the tag. The module path is no name there,
    because a module called through its forward carries the path of its caller.
    """
    atlas, tags = torch.ops.atlas, []
    roles = {atlas.qk_matmul.default: 'qk', atlas.pv_matmul.default: 'pv'}.get(node.target, '')
    for codes, role in zip((node.args[0], node.args[2]), roles):
        if codes.target in turns:
            codes = codes.args[0]
        tag = (codes.args[0] if codes.target == operator.getitem else codes).args[6:7]
        tags.append(tag[0].rpartition(':')[::2] if tag and tag[0] else (None, role))
    if len({site for site, _ in tags}) > 1 or [role for _, role in tags] != list(roles):
        raise ValueError(f'{node.name}: operands do not name one attention site: {tags}')
    return tags[0][0] if tags else None


def select_units(hw, graph, policy, selected=None):
    """Bind each contraction to its export site and the unit selected for that site."""
    selected = dict(selected or {})
    if not set(selected) <= set(policy['sites']):
        raise ValueError('selected units name unknown sites')
    units, names, sites = {}, {}, {}
    for node in graph.graph.nodes:
        if node.op == 'call_function' and node.target in hw.CONTRACTIONS:
            sites[node] = product_site(node)
            if sites[node] is not None:
                continue
            stack = node.meta.get('nn_module_stack')
            if not stack:
                raise ValueError(f'{node.name} has no export site')
            names[node] = list(stack.values())[-1][0]
    # The export may wrap the model whose modules the policy names.
    first = next(iter(names.values()), '')
    prefixes = {first.removesuffix(site) for site in policy['sites'] if first.endswith(site)} if names else {''}
    prefixes = [p for p in prefixes if p[-1:] in ('', '.') and all(
        name.startswith(p) and name.removeprefix(p) in policy['sites'] for name in names.values())]
    if len(prefixes) != 1:
        raise ValueError(f'FX native sites do not determine one export wrapper prefix: {sorted(prefixes)}')
    prefix, = prefixes
    for node, site in sites.items():
        site = names[node].removeprefix(prefix) if site is None else site
        codes = (policy['sites'].get(site, {}).get('weight') or {}).get('codes')
        if codes is not None and (node.args[2].op, node.args[2].target) != ('get_attr', prefix + codes):
            raise ValueError(f'{node.name} does not read the weight codes of site {site}')
        unit = resolve_unit(policy, site, selected.get(site))
        units[node.name] = (site, unit)
    if not units:
        raise ValueError('no hardware contractions to replay')
    return units


def named_adds(graph):
    """Name the adds whose truncation is approved.

    One adds a linear's bias. The other is a residual, which adds a contraction to a value that the
    contraction was computed from, so that value skips the operations between.
    """
    aten, atlas = torch.ops.aten, torch.ops.atlas
    sites = {}
    for node in graph.nodes:
        if node.target != aten.add.Tensor or node.kwargs or any(
                not isinstance(arg, torch.fx.Node) or arg.meta['val'].dtype != torch.bfloat16 for arg in node.args):
            continue
        for layer, other in (node.args, node.args[::-1]):
            if layer.target not in (atlas.qlinear.default, atlas.qconv2d.default):
                continue
            shape, operand = layer.meta['val'].shape, other.meta['val'].shape
            above, pending = set(), [layer]
            while pending:
                pending += (new := set(pending.pop().all_input_nodes) - above)
                above |= new
            if other.op == 'get_attr':
                if layer.target == atlas.qlinear.default and layer.args[4] is None and operand == shape[-1:]:
                    sites[node.name] = 'bias'
            elif operand == shape and other in above:
                sites[node.name] = 'residual_add'
    return sites


def _same_shape(left, right):
    a, b = left.meta['val'].shape, right.meta['val'].shape
    return len(a) == len(b) and all(statically_known_true(x == y) for x, y in zip(a, b, strict=True))


def timestep(node, fixed=()):
    """Return the input whose steps a product scales by frequencies that no input reaches, for sines and cosines alone.

    fixed names the placeholders that hold weights and buffers. The steps are the integers of the input themselves, so
    that a run can check them before it starts. For any other product the result is None.
    """
    aten = torch.ops.aten
    if (node.target != aten.mul.Tensor or node.meta['val'].ndim < 2 or node.meta['val'].shape[-1] < 2 or any(
            user.target not in (aten.sin.default, aten.cos.default) for user in node.users)):
        return None
    operands = {arg.meta['val'].dtype: arg for arg in node.args if isinstance(arg, torch.fx.Node)}
    if operands.keys() != {torch.int64, torch.float32}:
        return None
    steps, above, pending = operands[torch.int64], {operands[torch.float32]}, [operands[torch.float32]]
    while (steps.target in (aten.unsqueeze.default, aten.view.default, aten.reshape.default, aten.expand.default)
           or steps.target in (aten.slice.Tensor, aten.repeat_interleave.self_int)
           and _same_shape(steps, steps.args[0])):
        steps = steps.args[0]
    while pending:
        pending += (new := set(pending.pop().all_input_nodes) - above)
        above |= new
    live = [n.op == 'placeholder' and n.name not in fixed for n in (steps, *above)]
    return steps if live[0] and not any(live[1:]) else None


def last_steps(values):
    """Return the last step that keeps every angle in the measured range, by the name of each input with steps.

    values holds the words of each node of a run.
    """
    last = {}
    for node in values:
        if node.op == 'call_function' and (steps := timestep(node)):
            frequencies, = (values[arg] for arg in node.args if arg.meta['val'].dtype == torch.float32)
            end = LAST_STEP // max(HIGHEST_FREQUENCY, float(frequencies.abs().max()))
            last[steps.name] = min(int(end), last.get(steps.name, LAST_STEP))
    return last


def cumulative(node, fixed=()):
    """Say why a cumulative sum stays on the host, or None. Atlas carries no FP32 sum to another tile."""
    x, dim = node.args[0].meta['val'], node.args[1]
    if node.kwargs or len(node.args) != 2:
        return 'requires a sum without an explicit dtype'
    if x.dtype != torch.bfloat16 or x.ndim < 2 or not x.numel():
        return f'requires nonempty BF16 of rank two or more, not {x.dtype} {tuple(x.shape)}'
    if dim % x.ndim != x.ndim - 1:
        return f'requires a sum along the last dimension, not {dim} of {x.ndim}'
    if x.shape[-1] > 32:
        return f'requires rows of at most 32 lanes, not {x.shape[-1]}'


def _step_row(steps, frequencies):
    """Give the seal's basis for a timestep. Only these steps and frequencies are approved."""
    covered = bool(0 <= steps.min() and steps.max() <= LAST_STEP
                   and 0 < frequencies.min() and frequencies.max() <= HIGHEST_FREQUENCY)
    domain = (f'approved for steps 0 to {LAST_STEP} and frequencies above 0 and at most {HIGHEST_FREQUENCY}, '
              'the range that was measured')
    return {'approved_departure': covered,
            'departure': f'{STEP}, {domain}' if covered else f'{STEP}, {RULE}, outside what was {domain}'}


def _lane(node):
    """Return a sum's, difference's, or product's Penguin operation and the basis for its departure from FX, or None.

    VADD_BF16 and VSUB_BF16 truncate, and a constant, an FP32 operand, or a timestep is rounded to BF16 first. A
    negation multiplies by -1.
    """
    program = LANES.get(node.target)
    if program is None or node.kwargs or node.meta['val'].ndim < 2:
        return None
    if timestep(node):
        return 'mul', STEP
    tensors = [arg for arg in node.args if isinstance(arg, torch.fx.Node)]
    if any(arg.meta['val'].dtype not in (torch.bfloat16, torch.float32) for arg in tensors):
        return None
    wide = any(arg.meta['val'].dtype == torch.float32 for arg in tensors)
    return program, (WIDE if wide else SUBTRACTED if program == 'sub' else
                     RULED if program == 'add' or len(tensors) < len(node.args) else EQUAL)


def difference(value, exported):
    """Measure BF16 words against FX. Steps and the relative RMS error cover words finite on both sides.

    A word that crosses zero counts every step between, so read the steps beside the relative error.
    An FP32 value is rounded to BF16 first. A word that is finite on one side only, before that rounding, is changed.
    """
    lost = value.isfinite() != exported.isfinite()
    value, exported = (v.to(torch.bfloat16) for v in (value, exported))
    words = [v.contiguous().view(torch.int16).int() for v in (value, exported)]
    finite = value.isfinite() & exported.isfinite()
    new, old = (torch.where(w < 0, -(w & 0x7fff), w)[finite] for w in words)
    steps = (new - old).abs()
    new, old = (v[finite].double() for v in (value, exported))
    size = float(old.square().sum())
    return {'words': value.numel(), 'words_changed': int((lost | (words[0] != words[1])).sum()),
            'largest_bf16_steps': int(steps.max()) if len(steps) else 0,
            'finiteness_changed': int(lost.sum()),
            'mean_bf16_steps': float(steps.double().mean()) if len(steps) else 0.,
            'relative_rms_error': (float((new - old).square().sum()) / size) ** .5 if size else None}


def _penguin():
    """This directory's Penguin pin and RTL arithmetic, refused if loaded from elsewhere."""
    directory = str(Path(__file__).resolve().parent)
    sys.path.insert(0, directory)
    try:
        import penguin_model
        import penguin_numerics
    finally:
        sys.path.remove(directory)
    for module in (penguin_model, penguin_numerics):
        if str(Path(module.__file__).resolve().parent) != directory:
            raise ImportError(f'{module.__name__} was loaded from outside {directory}')
    return penguin_model, penguin_numerics


def _floats(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def _row(target, args, kwargs):
    """Independent chip sequences using the pinned Penguin RTL arithmetic."""
    _, rtl = _penguin()
    aten = torch.ops.aten
    binary, unary = rtl.binary, rtl.unary
    if target in LANES:
        x, y = (v if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32).bfloat16()
                for v in (*args, -1)[:2])
        words = binary(LANES[target], *(v.view(torch.uint16).numpy() for v in (x, y)))
        return torch.from_numpy(words).view(torch.bfloat16)
    value = args[0]
    if target in (aten.softmax.int, aten._softmax.default) and value.dtype == torch.float32:
        # An FP32 softmax runs on BF16 between casts. A NaN keeps the canonical quiet word.
        if args[2:] not in ((), (None,), (False,), (value.dtype,)):
            raise ValueError("expected last-axis softmax without a dtype change")
        x = np.where(np.isnan(value.numpy()), np.uint16(0x7fc0), value.to(torch.bfloat16).view(torch.uint16).numpy())
        return _row(target, (torch.from_numpy(x).view(torch.bfloat16), args[1]), kwargs).to(value.dtype)
    if value.dtype != torch.bfloat16 or value.ndim < 2:
        raise ValueError("row replay requires BF16 rows")
    if kwargs and (target != aten.gelu.default or set(kwargs) != {"approximate"}
                   or kwargs["approximate"] not in ("none", "tanh")):
        raise ValueError("unexpected row parameters")
    x = value.view(torch.uint16).numpy()
    if target in (aten.sin.default, aten.cos.default):
        result = unary("sin" if target == aten.sin.default else "cos", x)
    elif target == aten.gelu.default:
        cube = binary("mul", binary("mul", x, x), x)
        inner = binary("add", x, binary("mul", cube, 0x3d37))
        gate = unary("tanh", binary("mul", inner, 0x3f4c))
        result = binary("mul", x, binary("mul", binary("add", gate, 0x3f80), 0x3f00))
    elif target in (aten.silu.default, aten.sigmoid.default):
        negative = binary("max", binary("sub", 0, x), 0xc300)
        gate = unary("rcp", binary("add", 0x3f80, unary("exp", negative)))
        result = binary("mul", x, gate) if target == aten.silu.default else gate
    elif target == aten.cumsum.default:
        rows, lanes = x.reshape(-1, 1, x.shape[-1]), np.arange(x.shape[-1])
        prefixes = np.where(lanes <= lanes[:, None], rows, 0).reshape(-1, len(lanes))
        sums = rtl.row_sum(np.pad(prefixes, ((0, 0), (0, 32 - len(lanes))))).reshape(-1, len(lanes))
        sums = binary("add", sums, 0)  # The export starts from +0, so no sum is -0.
        # The maximum that puts each sum in its lane keeps a NaN in every lane.
        result = np.where(np.isnan(_floats(sums)).any(1, keepdims=True), np.uint16(0x7fc0), sums).reshape(x.shape)
    else:
        x = x.reshape(-1, x.shape[-1])

        def total(data):
            # Reduce 32-lane chunks padded with +0, then the chunk sums, until one column remains.
            while data.shape[1] > 1:
                padded = np.pad(data, ((0, 0), (0, -data.shape[1] % 32)))
                data = rtl.row_sum(padded.reshape(-1, 32)).reshape(len(data), -1)
            return data

        def word(number):
            return torch.tensor(number, dtype=torch.bfloat16).view(torch.uint16).item()

        if target in (aten.softmax.int, aten._softmax.default):
            if args[1] not in (-1, value.ndim - 1) or (len(args) > 2 and args[2] not in (None, False, value.dtype)):
                raise ValueError("expected last-axis softmax without a dtype change")
            peak = x[:, :1]
            for column in range(1, x.shape[1]):
                peak = binary("max", peak, x[:, column:column + 1])
            x = unary("exp", binary("max", binary("sub", x, peak), 0xc300))
            scale = unary("rcp", total(x))
        else:
            layer = target == aten.layer_norm.default
            index = 4 if layer else 3
            if list(args[1]) != [x.shape[1]] or any(v is not None for v in args[2:index]):
                raise ValueError("expected unweighted last-axis normalization")
            eps = args[index] if len(args) > index else None
            if eps is None:
                eps = 1e-5 if layer else torch.finfo(torch.float32).eps
            inv = word(1 / x.shape[1])
            if layer:
                x = binary("sub", x, binary("mul", total(x), inv))
            square = binary("mul", x, x) if layer else unary("square", x)
            variance = binary("mul", total(square), inv)
            scale = unary("rcp", unary("sqrt", binary("add", variance, word(eps))))
        result = binary("mul", x, scale).reshape(value.shape)
    return torch.from_numpy(result).view(torch.bfloat16)


def _rms_chains(graph):
    """Map the call that ends each FP32 RMS chain to its entry cast, epsilon, and calls.

    The chain is x * rsqrt(mean(x ** 2, -1, keepdim=True) + eps) on an FP32 x. When x is a cast from BF16 and the
    only reader casts the result to BF16, both casts belong to the chain. Any other chain has no entry cast.
    Its golden is the BF16 rms_norm sequence, and the seal records how far that departs from the FP32 chain.
    """
    aten = torch.ops.aten

    def call(node, target):
        return isinstance(node, torch.fx.Node) and node.op == "call_function" and node.target == target

    def readers(node):
        return {u for u in node.users if not call(u, aten._assert_tensor_metadata.default)}

    chains = {}
    for mul in graph.nodes:
        if not call(mul, aten.mul.Tensor) or mul.kwargs:
            continue
        x, inv = mul.args
        if not (isinstance(x, torch.fx.Node) and x.meta["val"].dtype == torch.float32
                and call(inv, aten.rsqrt.default)):
            continue
        add = inv.args[0]
        mean = (add.args[0] if call(add, aten.add.Tensor) and isinstance(add.args[1], float)
                and 0 <= add.args[1] < float("inf") else None)
        if not (call(mean, aten.mean.dim) and mean.args[2:] == (True,) and len(mean.args[1]) == 1
                and mean.args[1][0] in (-1, x.meta["val"].ndim - 1)):
            continue
        square = mean.args[0]
        if not (call(square, aten.pow.Tensor_Scalar) and square.args == (x, 2)):
            continue
        inside, eps = {square, mean, add, inv, mul}, add.args[1]
        if any(n.kwargs or not readers(n) <= inside for n in inside - {mul}):
            continue
        exit, = after if len(after := readers(mul)) == 1 else (None,)
        if (call(x, aten.to.dtype) and x.args[1:] == (torch.float32,) and x.args[0].meta["val"].dtype == torch.bfloat16
                and readers(x) <= inside and call(exit, aten.to.dtype) and exit.args[1:] == (torch.bfloat16,)
                and not exit.kwargs):
            chains[exit.name] = (x.name, eps, sorted(n.name for n in inside | {x, exit}))
        else:
            chains[mul.name] = (None, eps, sorted(n.name for n in inside))
    return chains


def _split_writes(graph):
    """Write each in-place call as its pure call and a copy into the operand, so that one set of rules covers both."""
    aten = torch.ops.aten

    def types(call):
        return [str(arg.type) for arg in call._schema.arguments]

    for node in list(graph.nodes):
        if (not isinstance(node.target, torch._ops.OpOverload) or not node.target._schema.is_mutable
                or node.target == aten.copy_.default):
            continue
        name = node.target._schema.name.removeprefix("aten::")
        pure = getattr(getattr(aten, name[:-1], None), node.target._overloadname, None)
        # A pure call that returns a view, as transpose does, is not the value that the write leaves.
        if pure is None or types(pure) != types(node.target) or any(r.alias_info for r in pure._schema.returns):
            raise ValueError(f"{node.name}: {node.target} has no pure call of the same arguments")
        with graph.inserting_after(node):
            write = graph.call_function(aten.copy_.default, (node.args[0], node))
        write.meta = dict(node.meta)
        node.replace_all_uses_with(write, delete_user_cb=lambda user: user is not write)
        node.target = pure


def replay(hw, graph, units=None, *, depart=True):
    """Replay the captured graph with the authorized matrix and vector arithmetic.

    Without depart, every vector operation runs as exported, also ReLU.
    """
    _split_writes(graph.graph)
    named = named_adds(graph.graph)

    class Hardware(hw.Replay):
        clamps = 0

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rows = {}
            self.chains = _rms_chains(self.module.graph)
            self.entries = {entry: exit for exit, (entry, _, _) in self.chains.items()}
            self.inside = {name for _, _, calls in self.chains.values() for name in calls}
            self.held = {}
            self.steps = {}

        def run_node(self, n):
            if units is not None and n.name in units:
                self.unit = units[n.name][1]
            if not depart:
                return super().run_node(n)
            if n.name in self.entries:  # the interpreter frees the BF16 value after its cast
                self.held[self.entries[n.name]] = self.env[n.args[0]]
            aten = torch.ops.aten
            # A chain runs as one rms_norm, so its own sums and products stay as exported.
            lane = _lane(n) if n.name not in self.inside else None
            if timestep(n):
                steps, frequencies = sorted((self.env[v] for v in n.args), key=torch.is_floating_point)
                self.steps[n] = _step_row(steps, frequencies), steps * frequencies
            angle = n.target in (aten.sin.default, aten.cos.default) and n.args[0] in self.steps
            summed = n.target == aten.cumsum.default and not cumulative(n)
            if lane or angle or summed or n.op == "call_function" and n.target in (
                    aten.gelu.default, aten.silu.default, aten.sigmoid.default, aten.softmax.int,
                    aten._softmax.default, aten.layer_norm.default, aten.rms_norm.default):
                row = {"target": str(n.target), "penguin_rtl": _penguin()[0].PENGUIN_PIN,
                       "approved_departure": n.target in DECIDED,
                       "departure": DECIDED.get(n.target, CUMULATED if summed else None),
                       "program": n.target._schema.name.removeprefix("aten::").lstrip("_")}
                if lane:
                    program, basis = lane
                    row.update(program=program, approved_departure=n.name in named,
                               departure=NAMED if n.name in named else basis)
                step, angles = self.steps.get(n.args[0] if angle else n, ({}, None))
                row |= step
                if n.target == aten.gelu.default:
                    row.update(approximate=n.kwargs.get("approximate", "none"), program="gelu_tanh")
                args, kwargs = self.fetch_args_kwargs_from_env(n)
                dtype = n.meta["val"].dtype if lane else args[0].dtype
                if lane and basis in (WIDE, STEP):
                    args = [v.to(torch.bfloat16) if isinstance(v, torch.Tensor) else v for v in args]
                    row["input_cast"] = "bfloat16"
                elif angle:
                    args = args[0].to(torch.bfloat16),
                    row["input_cast"] = "bfloat16"
                elif dtype == torch.float32 and n.target in (
                        aten.gelu.default, aten.silu.default, aten.sigmoid.default, aten.rms_norm.default):
                    # A row program takes the FP32 input rounded to BF16.
                    args = args[0].to(torch.bfloat16), *args[1:]
                    row["input_cast"] = "bfloat16"
                    if n.target != aten.rms_norm.default:
                        row.update(approved_departure=False, departure=ENTRY)
                elif dtype == torch.float32 and row["program"] == "softmax":
                    row["input_cast"] = "bfloat16"
                value = _row(n.target, args, kwargs).to(dtype)
                # The angle is rounded too, so measure its sine or cosine from the exported angle.
                exported = n.target(angles) if angle else super().run_node(n)
                self.rows[n.name] = row | difference(value, exported)
                if angle:
                    gaps = (value - exported)[value.isfinite() & exported.isfinite()].abs()
                    self.rows[n.name]["largest_difference"] = float(gaps.max()) if len(gaps) else None
                return value
            if n.name in self.chains:
                entry, eps, calls = self.chains[n.name]
                x = self.held.pop(n.name) if entry else self.env[n.args[0]]
                self.rows[n.name] = {"target": "fp32_rms_chain", "calls": calls,
                                     "penguin_rtl": _penguin()[0].PENGUIN_PIN,
                                     "approved_departure": False, "program": "rms_norm",
                                     "departure": "BF16 RMSNorm with an FP32 entry cast, approved for "
                                                  f"aten.rms_norm and applied to this chain, {RULE}"}
                if not entry:
                    self.rows[n.name]["input_cast"] = "bfloat16"
                value = _row(aten.rms_norm.default, (x.to(torch.bfloat16), [x.shape[-1]], None, eps), {}).to(x.dtype)
                self.rows[n.name] |= difference(value, super().run_node(n))
                return value
            return super().run_node(n)

        def call_function(self, target, args, kwargs):
            if depart and target == torch.ops.aten.relu.default:
                value = args[0] if args else kwargs['self']
                if value.dtype == torch.bfloat16:
                    self.clamps += 1
                    words = value.view(torch.int16)
                    return words.clamp_min(0).view(torch.bfloat16)
            return super().call_function(target, args, kwargs)

    # torch.compile of the reference's own tiles takes about 20 s once, which only a large graph earns back.
    products = sum(node.meta['val'].numel() * node.args[2].meta['val'].shape[-1]
                   for node in graph.graph.nodes if node.target in hw.CONTRACTIONS)
    compiler = shutil.which(inductor.cpp.cxx[1])  # a host without one runs the same tiles eagerly
    return Hardware(graph, unit='mxu1', compile=products > 1 << 28 and compiler is not None, ipt_variant=VARIANT)


def tensor_digest(value):
    raw = value.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def refused_replay(name):
    """Name the refused output and this processor, by which PyTorch picks its kernels."""
    text, facts = f'unchanged graph differs from {name}', CPUINFO.read_text() if CPUINFO.is_file() else ''
    if model := re.search(r'^model name\s*: (.+)$', facts, re.M):
        text += f' on {model[1]}'
    if isa := os.environ.get('ONEDNN_MAX_CPU_ISA'):
        return f'{text} with ONEDNN_MAX_CPU_ISA={isa}'
    return text + ('. If the export was made on a processor without AVX512_BF16, ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI '
                   'may help, for this deploy alone' if 'avx512_bf16' in facts else '')


@torch.no_grad()
def produce(fx, out, selected=None):
    manifest = json.loads((fx / 'fx_manifest.json').read_text())
    if not manifest.get('native_fp8'):
        raise ValueError('expected a native FP8 export')
    names = ('model.pt2', 'fixtures.safetensors', 'parity.json', 'policy.json')
    sources = {name: digest(fx / name) for name in names}
    for name, sha in sources.items():
        if manifest['files'][name]['sha256'] != sha:
            raise ValueError(f'{name} differs from fx_manifest.json')
    hw = hardware()
    graph = torch.export.load(fx / 'model.pt2').module()
    policy = json.loads((fx / 'policy.json').read_text())
    units = select_units(hw, graph, policy, selected)
    fixtures = load_file(fx / 'fixtures.safetensors')
    cases = json.loads((fx / 'parity.json').read_text())['cases']
    keys = [k for case in cases for k in case['inputs'] + case['outputs']]
    if not cases or sorted(keys) != sorted(fixtures):
        raise ValueError('parity cases must cover every fixture exactly once')
    goldens, records = {}, []
    for index, case in enumerate(cases):
        inputs, outputs = case['inputs'], case['outputs']
        for role, names in (('input', inputs), ('output', outputs)):
            if not names or names != [f'case_{index}.{role}_{i}' for i in range(len(names))]:
                raise ValueError(f'invalid {role} keys for case {index}')

        def run(engine):
            # An export may write to an input and return it, so no replay shares storage with another.
            values = tree_leaves(engine.run(*(fixtures[k].clone() for k in inputs)))
            return [v.clone(memory_format=torch.contiguous_format) for v in values]

        baseline = run(hw.Replay(graph))
        for name, base in zip(outputs, baseline, strict=True):
            saved = fixtures[name]
            if (base.shape != saved.shape or base.dtype != saved.dtype
                    or tensor_digest(base) != tensor_digest(saved)):
                raise ValueError(refused_replay(name))
        engine = replay(hw, graph, units)
        values = run(engine)
        for name, value in zip(outputs, values, strict=True):
            saved = fixtures[name]
            if value.shape != saved.shape or value.dtype != saved.dtype:
                raise ValueError(f'{name} changed shape or dtype')
            goldens[name] = value
        # The export's own MXU1 fixtures run every vector operation as exported.
        rounded = run(replay(hw, graph, units, depart=False)) if engine.rows or engine.clamps else values
        records.append({'case': index, 'contractions': engine.calls, 'relu_clamps': engine.clamps,
                        'bf16_vpu_rows': engine.rows,
                        'inputs': {k: tensor_digest(fixtures[k]) for k in inputs},
                        'outputs': {k: tensor_digest(goldens[k]) for k in outputs},
                        'outputs_against_export': {k: difference(goldens[k], fixtures[k]) for k in outputs
                                                   if goldens[k].dtype in (torch.bfloat16, torch.float32)},
                        'outputs_with_exported_rounding': {
                            k: tensor_digest(v) for k, v in zip(outputs, rounded, strict=True)}})
    out.mkdir(parents=True, exist_ok=False)
    target = out / 'goldens.safetensors'
    save_file(goldens, target)
    seal = {'units': dict(units.values()), 'ipt_variant': VARIANT, 'hardware_sources': SOURCES,
            'torch': torch.__version__, 'producer_sha256': digest(Path(__file__)), 'source_sha256': sources,
            'bf16_adds': {'rounding': 'trunc',
                          'export_policy': {k: v for k, v in policy.get('runtime', {}).get('chip_options', {}).items()
                                            if k.startswith('chip_vadd')},
                          'decision': 'The export policy asks for nearest rounding on residual adds. Truncation is '
                                      'approved for bias and residual adds. Every other sum and every '
                                      'rounded constant names its own basis in bf16_vpu_rows.'},
            'goldens_sha256': digest(target), 'cases': records}
    (out / 'seal.json').write_text(json.dumps(seal, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return seal


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fx', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--unit', action='append', default=[], metavar='SITE=UNIT',
                        help='the unit selected for a site that authorizes more than one')
    args = parser.parse_args()
    torch.set_num_threads(1)
    produce(args.fx, args.out, dict(choice.split('=', 1) for choice in args.unit))
