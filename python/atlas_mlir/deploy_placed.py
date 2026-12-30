"""Deploy a frozen, placed image graph through the stages of an authored deployment."""
from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import runpy
import shutil
import sys

from . import deployment_gate, deployment_kit, deployment_link, shared_build
from .deploy import Refusal, check_hashes, digest
from .toolchain import data_root

HALF_LINE_BYTES = 64 // 2  # Of DRAM, and half a row of BF16.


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


# What writes 0 for the exponent of a head with no finite value, where the program reads an exponent as a number.
_PACK_SCALE = ('aten.mul.Tensor', 'aten.ne.Scalar')


def unplanned_host_calls(source, host):
    """Return the calls whose host placement differs from the capture receipt.

    The host runs every call of a host operation. Of an authored site it may
    also run the panel layout and casts that capture added, the exponent
    constant, and, for a pack whose scale is computed at run time, the zero of
    an absent exponent.
    """
    calls, lineage = source['occurrences'], source['lineage']
    planned = {name: op['target'] for op in source['host_operations'] for name in lineage[op['site']]}
    authored = {r['site'] for r in source['reports'] if r['status'] == 'replaced'}
    live = {call['site'] for call in calls.values() if call['target'] == 'atlas_contract.pack_scaled.default'}
    constants = {name for site in authored for name in lineage[site] if name not in calls}

    def stays(name):
        call = calls.get(name)
        if call is None or call['site'] not in authored:
            return name in constants
        return call['target'] in _LAYOUT or call['site'] in live and call['target'] in _PACK_SCALE

    return {name for name in host if name not in planned and not stays(name)} | (planned.keys() - host)


def passes_through(node, env):
    """Whether a host call that left no operation is a view or cast that hands on its input's type and bytes."""
    import torch

    # An operation that computes may leave its input unchanged on one run. Only a view by its schema can be absent.
    if not getattr(node.target, 'is_view', False):
        return False
    value, result = env[node.args[0]], env[node]
    return (isinstance(result, torch.Tensor) and result.dtype == value.dtype and result.numel() == value.numel()
            and torch.equal(*(v.contiguous().reshape(-1)[:, None].view(torch.uint8) for v in (result, value))))


def turn_stored(engine, turned):
    """Give each captured tensor that Merlin turned, and its views, the order in which the loader writes it.

    The captured call that turns the tensor then hands on its input, or the checks of its value refuse it.
    """
    bound = {}
    for node in engine.module.graph.nodes:
        if node.op == 'get_attr' and node.target in turned:
            bound[node] = engine.env[node].permute(turned[node.target]['permutation'])
        elif node.op == 'call_function' and node.args and node.args[0] in bound and passes_through(node, engine.env):
            bound[node] = bound[node.args[0]]
    for node, value in bound.items():
        engine.env[node] = value.reshape_as(engine.env[node])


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


def gathered(nodes, env, regions, moves, raw, size):
    """Return for each image of moves its cut, which is a captured value with its tiles and readers, and its codes.

    A convolution gather packs before it moves. It reads the elements of the value in memory order, as whole tiles of SIZE bytes
    that zeros complete, and returns what the captured PACKs of the moved tiles return. If it reads several values, they are its
    tiles, and there is no cut. A flatten reads and returns FP8 codes directly.
    """
    import torch

    _, source = _lowered_values(nodes, env, regions)
    constants = unnamed_constants(nodes, regions)
    found = {}
    for symbol, names in moves.items():
        inside = [n for n in nodes if n.name in names]
        values = list(dict.fromkeys(a for n in inside for a in map(source, n.all_input_nodes)
                                    if a.name not in names and a not in constants))
        if values and all(env[v].dtype == torch.float8_e4m3fn for v in values):
            outputs = [n for n in inside if any(user.name not in names for user in n.users)]
            found[symbol] = (None, [raw(env[v]) for v in values], names), [raw(env[n]) for n in outputs]
            continue
        packs = {user for n in inside for user in n.users if user.name not in names}
        tiles = [data[at:at + size].ljust(size, b'\0') for data in (raw(env[v]) for v in values)
                 for at in range(0, len(data), size)]
        found[symbol] = (values[0] if len(values) == 1 else None, tiles, names), [raw(env[n]) for n in nodes if n in packs]
    return found


def gather_ports(block, moves):
    """Return for each image of moves the call results that it reads, with the place of the operand and whether only such images read it.

    BLOCK is the body of the linked program. A result is named by the symbol of its call and its index.
    """
    def callee(op):
        return op.callee.root_reference.data if hasattr(op, 'callee') else None

    return {callee(op): {(callee(value.owner), value.index): (place, all(callee(use.operation) in moves for use in value.uses))
                         for place, value in enumerate(op.operands) if value.owner is not block}
            for op in block.ops if callee(op) in moves}


def taken_over(planned, lineage, moved):
    """Return planned host operations whose capture lineage is nonempty and covered by Atlas moves.

    A label with no captured calls, such as a flatten folded into panel layout, counts separately in folded_ops.
    """
    return [op for op in planned if (names := lineage[op['site']]) and moved.issuperset(names)]


def region_differences(nodes, env, regions, hosts, raw, cuts=()):
    """Return the host regions whose reads or results differ from the captured program.

    A region reads the values it first uses and returns those used outside it, as captured. Its host function may
    take the reads in another order, so they are compared as a multiset, and the results in order. Ignore zero-byte
    reads on both sides because an empty reshape can produce its result without reading its input. A constant that no
    region names is not read, because lowering writes it inside each region that uses it. A wrong one shows only where
    it changes a result on the inputs that are run. No captured call names the cuts for the images of moves, so each of
    the CUTS has the ports that its image reads. A region returns the tiles there, and the value itself only to its other
    readers.

    Lowering may merge the first operation of a call with an equal one of an earlier region, which then names the call
    too. So a region has to match without the calls that a later region names, or without only those of them that others
    read and it does not return. Values with equal bytes are not told apart.
    """
    import torch

    folded, source = _lowered_values(nodes, env, regions)
    constants = unnamed_constants(nodes, regions)

    def readers(node):
        for user in node.users:
            yield from readers(user) if user.name in folded else (user,)

    def read_outside(node, names, cut):  # The moves that take the tiles of a cut do not read the value itself.
        return any(u.name not in names and u.name not in cut.get(source(node), ()) for u in readers(node))

    differ, later = [], set()
    for symbol, args, results in reversed(hosts):
        region, taken, cut = regions[symbol], set(), {}
        for value, tiles, moved, ports in cuts:
            for (host, at), (place, alone) in ports.items():
                if host == symbol and results[at:at + 1] == tiles[place:place + 1]:
                    cut[value] = cut.get(value, set()) | moved
                    taken |= {at} if alone else set()
        results = [data for at, data in enumerate(results) if at not in taken]
        begun = {n.name for n in nodes if n.name in region & later and read_outside(n, region, cut)
                 and not (isinstance(env[n], torch.Tensor) and raw(env[n]) in results)}
        for names in (region - later, region - begun):
            inside = [n for n in nodes if n.name in names]
            reads = dict.fromkeys(a for a in (*(source(a) for n in inside for a in n.all_input_nodes), *cut)
                                  if a.name not in names and a not in constants)
            returned = {source(n) for n in inside if read_outside(n, names, cut)}
            if (Counter(filter(None, (raw(env[n]) for n in reads))) == Counter(filter(None, args))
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


def moves_its_ports(abi, dma):
    """Whether a run moves each port of its image and nothing else, once, or an input of a loop up to once a round."""
    # A block may move by shorter transfers, so both sides are cut into the shortest ones.
    ports = Counter((op, port['address'] + offset) for op, role in [('load', 'inputs'), ('store', 'outputs')]
                    for port in abi[role] for offset in range(0, port['bytes'], HALF_LINE_BYTES))
    moved = Counter((d['op'], d['addr'] + offset) for d in dma for offset in range(0, d['bytes'], HALF_LINE_BYTES))
    most = {'load': abi.get('loop', {}).get('rounds', 1), 'store': 1}
    return (not any(d['bytes'] % HALF_LINE_BYTES for d in dma) and moved.keys() == ports.keys()
            and all(ports[piece] <= n <= ports[piece] * most[piece[0]] for piece, n in moved.items()))


def scaled_inputs(fixtures, index):
    """Return other inputs than those of one fixture, which move the exponents computed at run time.

    They are the inputs of the fixture before it, or its own when there is no other, with the floating ones times four.
    """
    from .export_intake import load_inputs

    # The lowest finite number of a mask would become -inf, and a row that is masked everywhere would become NaN.
    return [value * 4 if value.is_floating_point() and (value * 4).isfinite().all() else value
            for value in load_inputs(fixtures[index - 1])]


def moved_exponents(first, now, calls):
    """Count the live exponents, by call, that the scaled input moved, and name the others. At least one must move."""
    unmoved = [dict(site=calls[name]['site'], call=name) for name, value in now.items() if first.get(name) == value]
    if now and len(unmoved) == len(now):
        sites = sorted({row['site'] for row in unmoved})
        raise Refusal(f'the scaled input moved no exponent computed at run time, so {", ".join(sites)} could hold a '
                      'fixed one; the fixtures must differ in the magnitudes that these sites read')
    return dict(result='EXACT', lane_results=len(now), moved=len(now) - len(unmoved), unmoved=unmoved)


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, record):
    path.write_text(json.dumps(record, indent=2) + '\n')


@dataclass
class PlacedStages:
    provider = 'placed'
    design: object
    source: object
    jtag: bool
    direct_output: bool = field(default=False, kw_only=True)
    fixture: int = 0
    sealed: Path | None = None  # The goldens folder of the first capture, for the captures after it.
    shared: dict = field(default_factory=dict)  # The digests of the build that this fixture took.
    first: Path | None = None  # The deploy folder of the first fixture, whose build this one takes if it is the same.

    objects = staticmethod(deployment_link.with_simulation_objects)
    bind = staticmethod(deployment_gate.bind)
    link = staticmethod(deployment_link.link)
    package = staticmethod(deployment_kit.package)

    @property
    def gives(self):
        """Whether later fixtures of this deploy can take this build."""
        return self.first is None and len(self.source.fixtures) > 1

    def for_fixture(self, fixture):
        return replace(self, fixture=fixture, first=self.sealed and self.sealed.parents[1])

    def admit(self, export, out):
        from atlas_mlir_native.export_capture import capture

        self.source.verify_unchanged()
        capture(data_root(), self.design, export, out / 'capture', fixture=self.fixture, panels=True,
                sealed=self.sealed, onchip=self.jtag)
        self.sealed = out / 'capture/goldens'
        return out

    def _compile(self, interface, compiled, constants):
        from merlin.compiler.frontend import ir
        from merlin.runtime.device_image import load_image
        from . import image_graph

        context = interface.with_name('context.json')
        if self.jtag:
            _write(context, dict(_read(context), atlas_placement='onchip'))
        if self.gives:
            shared_build.publish(interface.parents[1])
        linked = compiled / 'linked.mlir'
        if self.shared and (taken := shared_build.take(self.first, compiled.parent, 'compiled')):
            self.shared['compiled'] = taken
            graph = _read(compiled / 'image-graph.json')
        else:
            graph = image_graph.link(interface, compiled, design=self.design, context=context,
                                     design_path=Path(_read(context)['designs']['atlas']), constants=constants)
            if self.gives:
                shared_build.publish(compiled)
        self.groups = graph['groups']
        regions = graph['host_regions']
        self.identity = digest(compiled / 'image-graph.json')
        self.hashes = {str(compiled / 'image-graph.json'): self.identity}
        for symbol, region in regions.items():
            for host in (compiled / symbol / 'host.mlir', compiled / symbol / 'board.mlir'):
                self.hashes[str(host)] = digest(host)
            self.hashes[str(compiled / region['rv64_object'])] = region['rv64_sha256']
            self.hashes[str(compiled / region['native_library'])] = region['native_sha256']
        self.regions = {symbol: set(region['sites']) for symbol, region in regions.items()}
        self.host_sites = set().union(*self.regions.values())
        self.moves = {group['symbol']: set(group['moves']) for group in self.groups if 'moves' in group}
        self.ports = gather_ports(ir.entry_function(ir.parse(linked.read_text())).body.block, self.moves)
        self.images = {}
        for group in self.groups:
            symbol = group['symbol']
            receipt = compiled / symbol / 'compiled/compile.json'
            image = load_image(receipt, self.design)
            dispatches = image.record.get('connected_image', {}).get('dispatches')
            if dispatches is not None and dispatches != list(range(len(group['indices']))):
                raise Refusal('expected a connected placed image covering its dispatches')
            self.images[symbol] = image, receipt
            self.hashes[str(receipt)] = image.compile_sha256
            self.hashes[str(receipt.with_name('input.mlir'))] = image.record['input_sha256']
            device = image.record['device_image']
            for key in ('path', 'abi'):
                self.hashes[str(receipt.parent / device[key])] = device['sha256' if key == 'path' else 'abi_sha256']
        self.hashes.update({str(path): digest(path) for path in (interface, context, linked)})
        return linked, regions

    def _bind(self, linked, regions):
        """Trace the actual bound calls so the frame grader sees each image's live ports."""
        from merlin.runtime.device_image import image_binder, link_image_calls
        from . import image_graph
        from .exactness.penguin_model import IMAGE_MAX_CYCLES, penguin_binary

        self.runner = penguin_binary()
        binder = image_binder(data_root(), design=self.design, penguin=self.runner, max_cycles=IMAGE_MAX_CYCLES)

        def bind(image, kind):
            invoke = binder(image, kind)

            def run(args, trace):
                timing = []
                results = invoke(args, timing.append)
                launch, = timing
                trace[0].append((image, kind, args, tuple(results), launch))
                return results
            return run

        native = image_graph.native_host_binder(linked.parent, {'host_regions': regions})

        def bind_host(symbol, kind):
            invoke = native(symbol, kind)

            def run(args, trace):
                results = invoke(args)
                trace[1].append((symbol, args, results))
                return results
            return run

        return link_image_calls(linked, design=self.design, bind=bind, bind_host=bind_host)

    def _refused_gathers(self, out, lowered):
        """Return why marked gathers have to stay on the host. Refuse if one is missing without a reason."""
        from .image_graph import split_gathers

        marked = _read(out / 'capture/source.json')['gathers']
        placed = sum('moves' in row for row in _read(lowered / 'forward/context.json')['dispatches'])
        if placed == marked:
            split = marked and split_gathers(lowered / 'forward/interface.mlir', self.design)
            return ['no image can hold a gather with all the PACKs of its codes'] * split
        if self.shared:
            reasons = _read(self.first / 'capture/source.json').get('refused_gathers', [])
            missing = not reasons
        else:
            rows = _read(lowered / 'forward/dispatch-search.json')['refusals']
            reasons = [row.get('reason', row['code']) for row in rows
                       if row['code'] == 'marked_moves' or row.get('mapping') == 'gather']
            missing = placed + len(reasons) != marked
        if missing:
            raise Refusal(f'the capture marks {marked} gathers, {placed} are placed, and the refusals are {reasons}')
        return reasons

    def build(self, out):
        from atlas_mlir_native.authored_application import publish_placed
        from atlas_mlir_native.export_capture import restore_windows
        from merlin.oot.repository import hooks
        from merlin.runtime.abi import signature
        from .deploy import board_settings

        root, bundle = data_root(), out / 'capture/bundle'
        lowered, compiled = out / 'lowered', out / 'compiled'
        inputs = (self.gives or self.first) and shared_build.build_inputs(bundle, self.design, self.jtag)
        self.shared = {}
        if self.gives:
            shared_build.announce(out, inputs)
        elif inputs and shared_build.same_inputs(self.first, inputs) and (taken := shared_build.take(self.first, out, 'lowered')):
            self.shared = dict(fixture=0, lowered=taken)
            context = lowered / 'forward/context.json'
            context.write_text(context.read_text().replace(f'{self.first}/', f'{out}/'))
            shared_build.check_values(bundle, lowered, self.design)

        def lower():
            report = hooks.lower(root, bundle, [self.design], lowered, check_level='final',
                                 elements=frozenset({'bf16', 'f8E4M3FN'}))
            if not (report['ok'] and report['quantization']['admitted'] and report['programs']['forward']['check']):
                raise Refusal('authored placement did not pass final verification')

        if not self.shared:
            lower()
        if reasons := self._refused_gathers(out, lowered):
            # Restore all host moves and put the convolution PACKs back after them.
            print(f'marked gathers stay on the host: {reasons}', file=sys.stderr)
            restore_windows(out / 'capture', reasons)
            if not self.shared:  # The first fixture has lowered the restored program.
                shutil.rmtree(lowered)
                lower()
        interface = lowered / 'forward/interface.mlir'
        manifest, = _read(bundle / 'bundle.json')['programs']
        rows = manifest['arguments']
        linked, regions = self._compile(interface, compiled, {row['index'] for row in rows if row['kind'] != 'input'})
        self.invoke = self._bind(linked, regions)
        values, _, layouts = shared_build.load_values(bundle, lowered)
        self.arguments = tuple(value.tobytes() for value in values)
        self.turned = {rows[row['argument']]['target']: row for row in layouts}
        self.live = [row['index'] for row in rows if row['kind'] == 'input']
        params = signature(linked.read_text())
        self.inputs = [params[i] for i in self.live]
        self.outputs = [p for p in params if p.output]
        case = self.source.fixtures[self.fixture]
        live = _panels(tuple(t.read_bytes() for t in case.inputs), case.inputs, self.inputs)
        if tuple(self.arguments[i] for i in self.live) != live:
            raise Refusal('placed live input differs from the selected fixture')
        settings = board_settings('onchip' if self.jtag else 'ddr')
        self.launches, self.constants, self.constant_tiles = publish_placed(
            compiled / 'application', linked, self.images, regions, rows, values, case, self.identity,
            design=self.design, clock=settings['clock_hz'], onchip=self.jtag,
            last_steps=_read(out / 'capture/source.json')['last_steps'], direct_output=self.direct_output)
        self.placed_inputs = [row['address'] for row in _read(compiled / 'application/deployment.json')['inputs']]
        self.hashes.update({str(path): digest(path) for path in (
            out / 'capture/source.json', bundle / 'bundle.json',
            compiled / 'application/manifest.json', self.runner)})
        for name, entry in manifest['files'].items():
            self.hashes[str(bundle / 'forward' / name)] = entry['sha256']

    def _check_rows(self, source, saved):
        """Compare the recorded row programs with those generated again for the calls of the saved graph."""
        import torch
        from atlas_mlir_native.row_capture import row_programs

        try:
            self.captured = torch.export.load(saved)  # The placed check runs it, after another check of its digest.
            programs = row_programs(self.design, self.captured)
        except ValueError as error:
            raise Refusal(str(error)) from error
        if source['row_programs'] != programs:
            raise Refusal('generated row programs differ from the design')

    def _lane_ports(self):
        """Find each call of a lane with a port of a separate type, by launch argument and result."""
        from merlin.compiler.frontend import ir
        from merlin.compiler.placement import outlined

        separate = self.design.software['programming']['separate_port_types']
        ports, known = {}, {}
        for index, group in enumerate(self.groups):
            image, receipt = self.images[group['symbol']]
            if image.record['input_sha256'] not in known:  # equal images are read once
                found, chains = known.setdefault(image.record['input_sha256'], []), {}
                module = ir.parse(receipt.with_name('input.mlir').read_text())
                entry = ir.entry_function(module).body.block
                for dispatch in outlined.dispatches(module):
                    types = [str(v.type.element_type) for v in (*dispatch.call.operands, *dispatch.call.results)]
                    if set(types) & set(separate):
                        # Each call of such a lane reads launch arguments, or the result of the call before it in
                        # the same image as its seed. The last call of such a chain returns one launch result.
                        result, = dispatch.call.results
                        operands = dispatch.call.operands
                        chains[result] = [*(a for v in operands if v in chains for a in chains[v]),
                                          *(entry.args.index(v) for v in operands if v not in chains)]
                        if result in entry.last_op.operands:
                            found.append((chains[result], list(entry.last_op.operands).index(result)))
            if known[image.record['input_sha256']]:
                ports[index] = known[image.record['input_sha256']]
        return ports

    def measure(self, context, out):
        source = _read(out / 'capture/source.json')
        seal = out / 'capture/goldens/seal.json'
        self.hashes[str(seal)] = source['golden_seal_sha256']
        self.hashes[str(out / 'capture/deployed.pt2')] = source['deployed_sha256']
        self.hashes[str(seal.with_name('goldens.safetensors'))] = _read(seal)['goldens_sha256']
        check_hashes(self.hashes)
        if (source['fixture'] != self.fixture or source['source_files'] != self.source.inventory
                or source['bundle_sha256'] != digest(out / 'capture/bundle/bundle.json')):
            raise Refusal('placed capture differs from the selected source')
        self._check_rows(source, out / 'capture/deployed.pt2')
        sites = [r['site'] for r in source['reports'] if r['status'] == 'replaced']
        moved = set().union(*self.moves.values())
        planned, self.gathers = source['host_operations'], source['gathers']
        self.refused_gathers = source.get('refused_gathers', [])
        self.moved_ops = taken_over(planned, source['lineage'], moved)
        self.folded_ops = [op for op in planned if not source['lineage'][op['site']]]
        self.host_ops = [op for op in planned if op not in self.moved_ops and op not in self.folded_ops]
        self.lane_ports = self._lane_ports()
        unplanned = unplanned_host_calls(source, self.host_sites)
        # A planned call may leave no operation. Placed execution shows on every input that it hands on its input.
        self.folded = unplanned - self.host_sites - moved
        if unplanned & self.host_sites:
            raise Refusal('outlined host operations differ from capture')
        accounted = sites + [op['site'] for op in planned]
        if Counter(accounted) != Counter(source['lineage'].keys()) or len(sites) != len(source['reports']):
            raise Refusal('placed image must cover every authored site')
        self.sites = sites
        context.update(authored_export=self.source, fixture=self.fixture, authored_hashes=self.hashes,
                       placed=self.identity)
        deployment_link.objects(context)

    def reference(self, context):
        import numpy as np
        import torch
        from safetensors.torch import load_file

        check_hashes(self.hashes)
        out = context['out']
        directory = out / 'capture/goldens'
        seal = _read(directory / 'seal.json')
        case = self.source.fixtures[self.fixture]
        tensors = load_file(directory / 'goldens.safetensors')
        values = {}
        for i, output in enumerate(case.outputs):
            value = tensors[output.name]
            if value.dtype == torch.bfloat16:
                value = value.view(torch.uint16)
            elif value.dtype == torch.float32:
                value = value.view(torch.uint32)
            values[f'output_{i}'] = value.numpy()
        expected = seal['cases'][self.fixture]
        if (expected['inputs'] != {t.name: t.sha256() for t in case.inputs}
                or expected['outputs'] != {t.name: sha256(v.tobytes()).hexdigest()
                                           for t, v in zip(case.outputs, values.values(), strict=True)}):
            raise Refusal('hardware golden does not match the fixture seal')
        root = out / 'reference'
        root.mkdir()
        np.savez(root / 'expected.npz', **values)
        rules = out / 'target-rules.json'
        _write(rules, dict(units=seal['units'], ipt_variant=seal['ipt_variant'], numerics='rtl',
                           hardware_sources=seal['hardware_sources']))
        _write(root / 'reference.json', dict(
            status='EXPECTED', mode='hardware_fixture', fixture=self.fixture, inventory=self.source.inventory,
            placed_compile_sha256=context['placed'], compiler_arithmetic_or_emitted_program_inputs=False,
            implementation_sha256={'goldens.py': seal['producer_sha256']},
            target_rules_sha256=digest(rules), expected_sha256=digest(root / 'expected.npz'),
            outputs={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in values.items()}))
        context['reference'] = root
        self.expected = tuple(v.tobytes() for v in values.values())

    def exact(self, context):
        gate = deployment_gate.exact(context)
        gate = self._check_placed(context, gate)
        self.captured = None  # It can be large, and no later stage reads it.
        return gate

    def _check_placed(self, context, gate):
        import torch
        from .exactness.check_model import random_input
        from .exactness.goldens import hardware, replay, select_units
        from .exactness.penguin_model import verify_runner
        from .export_intake import load_inputs, load_saved_program

        gate.verify()
        record = _read(gate.receipt)
        images = [self.images[symbol][0] for launch in self.launches for symbol in launch.symbols]
        programs = [sha256(launch.code).hexdigest() for launch in self.launches]
        if [item['sha256'] for item in record['instruction_images']] != programs:
            raise Refusal('application did not execute the placed images')
        arena, constants = self.constants
        resident = dict(address=arena, bytes=len(constants), sha256=sha256(constants).hexdigest())
        if record.get('resident') != (resident if constants else None):
            raise Refusal('application did not load the placed constants')
        loads = sum(a != b for a, b in zip([None, *programs], programs))
        hashes = dict(gate.hashes)
        flip = record['byte_flip']
        fixture = self.source.fixtures[self.fixture]
        program, inputs = load_saved_program(replace(self.source, fixtures=(fixture,)))
        graph = program.module()
        hw = hardware()
        selections = _read(context['out'] / 'target-rules.json')['units']
        units = select_units(hw, graph, self.source.metadata['fx_policy'], selections)
        runner_sha = verify_runner(self.runner)
        grader = runpy.run_path(str(data_root() / 'tools/check_penguin_image.py'))
        grade = grader['check']
        root = context['out'] / 'placed'
        root.mkdir()
        checks, strict = {}, {}

        def check(label, i, call, expected, *, mismatch=None):
            image, kind, args, _, _ = call
            directory = root / label / str(i)
            summary = grade(image, args, expected, directory, runner=self.runner, runner_sha256=runner_sha,
                            interlocked=label != 'strict', design=self.design, signature=kind)
            if (not summary['completed'] or summary['model']['numerics'] != 'rtl'
                    or summary['model']['hardware'] != 'atlas' or summary['model']['cycles'] <= 0
                    or summary['passed'] != (mismatch is None) or summary['memory_exact'] != summary['passed']
                    or mismatch and summary['actual_memory_sha256'] != mismatch['expected_memory_sha256']):
                raise Refusal(f'placed {label} failed frame verification')
            path = directory / 'verification.json'
            return summary, (label, str(path), digest(path))

        def joined(label, launch, calls, stored, names, packed):
            """Run one launch without interlocks and compare its transfers, and what it leaves, with its images run alone.

            STORED holds {(address, bytes): data} of what earlier launches stored or the host packed and nothing has
            written since. A tensor that this launch reads in place must be there. PACKED gives the digests of the tiles
            packed by the running application. NAMES has the value or public input rows last written at each port start,
            and the first value recorded at each place that the loader wrote. Reading another is refused, whatever its bytes.
            For loads straight from public inputs we compare only what the launch makes of them.
            """
            from atlas_mlir_native.compact_transfers import omitted
            from atlas_mlir_native.launch_link import moved_transfers, port_addresses, port_moves, row_offset
            from .exactness.model_runtime import constant_spans
            from .exactness.penguin_model import IMAGE_MAX_CYCLES, VMEM_BUS_BASE, VMEM_FILL, run_at

            # A tile whose rows stand in an input is loaded from the input itself. The results show a wrong place, unless it has
            # the same numbers.
            given = dict(zip(self.placed_inputs, map(raw, inputs))) if any(
                'step' in port for _, port in launch.relayed) else {}
            initial, expected, moved, direct = dict(given), {}, [], set()
            host = {(port['address'], port['bytes']) for _, port in launch.inputs}
            relayed = {(port['address'], port['bytes']) for _, port in launch.relayed}
            in_vmem = set().union(*(launch.kept for launch in self.launches))

            def overwrite(spans):
                for at, size in [(at, size) for at, size in stored if any(
                        at < start + count and start < at + size for start, count in spans)]:
                    del stored[at, size]

            def in_input(address):
                return any(start <= address < start + len(data) for start, data in given.items())

            def others(transfers):
                public, rest = [], []
                for row in transfers:
                    if row[0] == 'store' and row[1] in direct:
                        public.append(row)
                    elif row[0] == 'store' or not in_input(row[1]):
                        rest.append(row)
                return rest, sorted(public)

            overwrite(host)
            names.update((port['address'], port.get('source_rows', value)) for value, port in launch.inputs)
            for value, port in launch.constants:  # The loader writes each place once, so its first name stays.
                names.setdefault(port['address'], value)
            for abi, values, (image, _, args, results, run) in zip(launch.ports, launch.values, calls, strict=True):
                reads = len(abi['inputs'])
                preloads, stores, _ = grader['_frame'](image.abi, args, results)
                moves = port_moves(image.abi, port_addresses(abi))
                place = {old: new for old, _, new in moves}
                for address, data in preloads:
                    if in_input(place[address]):
                        continue
                    if (at := place[address] - arena) >= 0 and constants:
                        if constants[at:at + len(data)] != data:
                            raise Refusal(f'placed {label} launch reads another constant than the loader writes')
                        continue
                    if ((place[address], len(data)) in relayed or place[address] in in_vmem) and place[address] not in expected:
                        if stored.get((place[address], len(data))) != data:
                            raise Refusal(f'placed {label} launch reads a place where no earlier launch stored this tensor')
                    elif (place[address], len(data)) not in host and place[address] not in expected:
                        raise Refusal(f'placed {label} launch reads a place that neither the host nor an earlier image wrote')
                    if initial.setdefault(place[address], data) != data and expected.get(place[address]) != data:
                        raise Refusal(f'placed {label} launch reads a tensor that differs from the stored one')
                if any(names.get(port['address']) != port.get('source_rows', value)
                       for port, value in zip(abi['inputs'], values[:reads], strict=True)
                       if not in_input(port['address'])):
                    raise Refusal(f'placed {label} launch reads a tensor where another one lies')
                names.update((port['address'], value) for port, value in zip(abi['outputs'], values[reads:], strict=True))
                strided = {p['address']: (q['step'], p['layout'] == 'bf16_column_halves')
                           for p, q in zip(image.abi['outputs'], abi['outputs'], strict=True) if 'staging' in q}
                strided.update((p['address'], (q['step'], p['layout'] == 'bf16_column_halves'))
                               for p, q in zip(image.abi['inputs'], abi['inputs'], strict=True) if 'step' in q)
                for address, data in stores:
                    step, halves = strided.get(address, (0, False))
                    for offset in range(0, len(data), 32 if step else len(data)):
                        at = place[address] + (row_offset(offset, step, halves) if step else 0)
                        part = data[offset:offset + 32] if step else data
                        if step:
                            direct.add(at)
                        expected[at] = part
                        initial.setdefault(at, bytes(byte ^ 255 for byte in part))
                moved += moved_transfers(run['dma'], moves, strided)
            packed_ports = host | {(p['address'], p['bytes']) for _, p in launch.relayed if 'source_rows' in p}
            for at, _ in packed_ports:
                if packed.get(str(at)) != sha256(initial[at]).hexdigest():
                    raise Refusal(f'placed {label} launch reads a tile the host packed incorrectly')
            kept = {at: data for (at, _), data in stored.items() if at in in_vmem - initial.keys()}
            # A tile can take the place of one that the launch read before, so what comes first in the launch lies on top.
            kept |= {at: initial.pop(at) for at in reversed([*initial]) if at in in_vmem}
            base = min(initial)
            before = bytearray(b'\x5a') * (max(at + len(data) for at, data in initial.items()) - base)
            after = bytearray(before)
            for memory, tensors in ((before, initial), (after, {at: expected.get(at, data) for at, data in initial.items()})):
                for at, data in tensors.items():
                    memory[at - base:at - base + len(data)] = data
            removed = {'load': omitted(launch.short, False), 'store': omitted(launch.short, True)}
            for at in removed['load']:
                first = at - base
                if first < 0 or first + 32 > len(before) or any(before[first:first + 32]):
                    raise Refusal('shortened input omits bytes that are not zero')
                before[first:first + 32] = after[first:first + 32] = b'\xff' * 32
            for at in removed['store']:
                first = at - base
                after[first:first + 32] = before[first:first + 32]
            if launch.short:
                if any(address in removed[op] and size != 32 for op, address, _, size in moved):
                    raise Refusal('shortened transfers split a reference DMA')
                moved = [row for row in moved if row[1] not in removed[row[0]]]
            ports = [port for _, port in launch.constants]
            spans = constant_spans(dict(input_addresses=[port['address'] for port in ports],
                                        input_payload_bytes=[port['bytes'] for port in ports]), arena, arena + len(constants))
            # On chip the ports themselves lie in VMEM, and nothing is kept.
            tiles = dict(vmem=[(at - VMEM_BUS_BASE, data) for at, data in kept.items()],
                         dump_vmem=[(at - VMEM_BUS_BASE, len(expected.get(at, data))) for at, data in kept.items()]) if kept else {}
            # Each image alone starts with a VMEM of zeros, and the application with VMEM_FILL. Its complement here gives each
            # bit that nothing wrote both values.
            run, actual = run_at(launch.code, base, bytes(before), max_cycles=IMAGE_MAX_CYCLES, binary=self.runner,
                                 vmem_fill=VMEM_FILL ^ 0xFF, scratch=root,
                                 constants=[(at, constants[at - arena:end - arena]) for at, end in spans], **tiles)
            if run.cycles >= IMAGE_MAX_CYCLES:
                raise Refusal(f'placed {label} launch of {", ".join(launch.symbols)} ran for {run.cycles} cycles, '
                              f'and a launch may take fewer than {IMAGE_MAX_CYCLES}')
            if (not run.halted or run.halt != 'ecall' or actual != after
                    or others([(d['op'], d['addr'], d['vmem'], d['bytes']) for d in run.dma]) != others(moved)):
                raise Refusal(f'placed {label} launch differs from its images run alone')
            for _, port in launch.inputs:
                if 'source_rows' in port:
                    stored[port['address'], port['bytes']] = initial[port['address']]
            made = {(at, len(data)): data for at, data in expected.items() if at not in direct}
            overwrite(made)
            stored.update(made)
            left = dict(zip(kept, run.vmem, strict=True)) if kept else {}
            for place in [place for place, data in stored.items() if left.get(place[0], data) != data]:
                del stored[place]
            return (run.cycles, sha256(actual).hexdigest(),
                    [{key: row[key] for key in ('op', 'addr', 'bytes')} for row in run.dma])

        def frames(i):
            call = trace[i]
            results = call[3]
            frame, row = check(label, i, call, results)
            rows = [row]
            if label == 'positive':
                rows.append(check('strict', i, call, results)[1])
                wrong = (bytes([results[0][0] ^ 1]) + results[0][1:], *results[1:])
                rows.append(check('corrupt', i, call, wrong, mismatch=frame)[1])
            elif results != original[i]:
                rows.append(check('mismatch', i, call, original[i], mismatch=frame)[1])
            return rows

        def raw(t):
            return t.contiguous().reshape(-1)[:, None].view(torch.uint8).numpy().tobytes()

        tensors = {**self.captured.state_dict, **self.captured.constants}
        for name, row in self.turned.items():
            if raw(tensors[name].permute(row['permutation'])) != self.arguments[row['argument']]:
                raise Refusal(f'the loader writes other bytes for {name} than the captured program has')

        runs, scaled, exponents, now, deployed = {}, None, {}, {}, None
        arguments = list(self.arguments)
        # No fixture holds what the random and the scaled inputs give, so their own replays decide.
        for label in ('positive', 'negative', *(['random'] if 'random' in record else []),
                      *(['scaled'] if self.lane_ports else [])):
            if label != 'positive':
                if label == 'negative':
                    index = flip['input_index']
                    inputs[index].view(torch.uint8).reshape(-1)[flip['input_byte_offset']] ^= flip['xor_mask']
                    if sha256(raw(inputs[index])).hexdigest() != flip['input_after_sha256']:
                        raise Refusal('model checker and placed invocation mutated different inputs')
                elif label == 'random':
                    inputs = [torch.from_numpy(random_input(t.view(torch.uint16).numpy().ravel(), i)).view(t.dtype).view(t.shape)
                              if t.dtype == torch.bfloat16 else t for i, t in enumerate(load_inputs(fixture))]
                else:
                    inputs = scaled_inputs(self.source.fixtures, self.fixture)
                changed = tuple(map(raw, inputs))
                for port, panel in zip(self.live, _panels(changed, fixture.inputs, self.inputs), strict=True):
                    arguments[port] = panel
            engine = replay(hw, graph, units)
            try:
                expected = tuple(map(raw, torch.utils._pytree.tree_leaves(engine.run(*inputs))))
            except Exception as error:
                raise Refusal(f'placed {label} hardware replay failed: {error!r}') from error
            if label in ('positive', 'negative') and (expected == self.expected) != (label == 'positive'):
                raise Refusal(f'placed {label} hardware replay disagrees with the fixture or mutation')
            trace, hosts = [], []
            actual = self.invoke(arguments, (trace, hosts))
            wrong = [name for name, _, results in hosts for number, data in enumerate(results)
                     if self.constant_tiles.get((name, number), data) != data]
            if wrong:
                raise Refusal(f'placed {label} host regions make other constants than the link: {wrong}')
            if hosts or self.folded or self.lane_ports or self.moves:
                # The captured program must itself reproduce the independent replay.
                if deployed is None:
                    deployed = self.captured
                    names = set(deployed.graph_signature.user_inputs)  # torch builds this list again on every read
                    live = [n.meta['val'] for n in deployed.graph.nodes if n.name in names]
                engine = torch.fx.Interpreter(deployed.module(), garbage_collect_values=False)
                captured = engine.run(*(torch.frombuffer(bytearray(arguments[i]), dtype=v.dtype).reshape(v.shape)
                                        for i, v in zip(self.live, live, strict=True)))
                turn_stored(engine, self.turned)
                launched = [(tuple(trace[i][2][a] for a in operands), trace[i][3][result])
                            for i, ports in self.lane_ports.items() for operands, result in ports]
                if not lanes_match(launched, engine, raw, self.regions):
                    raise Refusal('placed lane launches differ from the captured operands or results')
                now = {node.name: value for node, (_, value) in captured_lanes(engine, raw, self.regions).items()
                       if engine.env[node].dtype == torch.int32}
                nodes = list(engine.module.graph.nodes)
                changed = changed_calls(nodes, engine.env, self.regions, self.folded)
                if changed:
                    raise Refusal(f'host calls that left no operation change their value: {changed}')
                cuts = gathered(nodes, engine.env, self.regions, self.moves, raw,
                                self.design.software['programming']['image_capacity']['slot_bytes'])
                differ = region_differences(nodes, engine.env, self.regions, hosts, raw,
                                            [(*cut, self.ports[image]) for image, (cut, _) in cuts.items() if cut[0] is not None])
                for group, call in zip(self.groups, trace, strict=True):
                    if group['symbol'] in cuts:
                        (_, tiles, _), codes = cuts[group['symbol']]
                        differ += [group['symbol']] * ((tiles, codes) != (list(call[2]), list(call[3])))
                if differ:
                    raise Refusal(f'linked host boundaries differ from the captured program in {differ}')
                if _join(tuple(map(raw, torch.utils._pytree.tree_leaves(captured))), fixture.outputs,
                         self.outputs) != expected:
                    raise Refusal('captured program differs from independent replay')
            if label == 'scaled':
                if _join(actual, fixture.outputs, self.outputs) != expected:
                    raise Refusal('placed scaled input disagrees with independent replay')
                scaled = moved_exponents(exponents, now, _read(context['out'] / 'capture/source.json')['occurrences'])
                continue
            exponents = exponents or now
            case = record[label]
            runtime = _read(context['out'] / 'exact' / label / case['runtime_path'])
            if (_join(actual, fixture.outputs, self.outputs) != expected
                    or [sha256(x).hexdigest() for x in expected] != [o['sha256'] for o in case['outputs']]
                    or [r['image_sha256'] for r in runtime['launches']] != programs
                    or case['launch_count'] != len(programs) or case['host_counters']['image_loads'] != loads):
                raise Refusal(f'placed {label} disagrees with the deployed application or independent replay')
            if label == 'random':
                record[label] = dict(result='EXACT', reference='replay', runtime_sha256=case['runtime_sha256'],
                                     outputs={o['name']: o['sha256'] for o in case['outputs']})
                continue
            timings, sequence = [], sha256()
            for i, (image, call) in enumerate(zip(images, trace, strict=True)):
                bound, _, _, _, run = call
                if (bound.compile_sha256 != image.compile_sha256 or run['executable_sha256'] != runner_sha
                        or run['image_sha256'] != image.record['device_image']['sha256']):
                    raise Refusal(f'placed {label} launch differs from the deployed image')
                if not moves_its_ports(image.abi, run['dma']):
                    raise Refusal('placed DMA traffic differs from the bound ports')
                timings.append(run)
            for rows in deployment_link._parallel(frames, range(len(trace))).values():
                for name, path, sha in rows:
                    hashes[path] = sha
                    checks.setdefault(name, []).append(sha)
            if label == 'positive':
                original = [call[3] for call in trace]
            calls, events, device, names = iter(trace), [], {}, {}
            for i, launch in enumerate(self.launches):
                packed = runtime['launches'][i].get('packed_sha256', {})
                cycles, memory, transfers = joined(label, launch, [next(calls) for _ in launch.symbols], device, names, packed)
                if cycles != runtime['launches'][i]['cycles']:
                    raise Refusal(f'placed {label} launch took other cycles than in the application')
                strict.setdefault(i, []).append(memory)
                events += transfers
            for event in events:
                sequence.update(json.dumps((event['op'], event['addr'], event['bytes']), separators=(',', ':')).encode() + b'\n')
            if case['dma']['ordered_events_sha256'] != sequence.hexdigest():
                raise Refusal(f'placed {label} launches moved other data than their images')
            runs[label] = dict(result=case['result'], cycles=case['total_cycles'], launches=case['launch_count'],
                               image_loads=case['host_counters']['image_loads'], dma=events)
            path = root / f'{label}.json'
            _write(path, timings)
            hashes[str(path)] = digest(path)
        gate.verify()
        placed = dict(fixture=self.fixture, compile_sha256=self.identity, groups=self.groups,
                      sites_on_atlas=self.sites, moves_on_atlas=self.moved_ops, host_ops=self.host_ops,
                      folded_ops=self.folded_ops,
                      gathers=dict(marked=self.gathers, placed=len(self.moves), refused=self.refused_gathers),
                      launch_ceiling=len(programs), runs=runs,
                      launches=[dict(launch.record, strict_memory_sha256=strict[i]) for i, launch in enumerate(self.launches)],
                      units=selections, parameters_sha256=self.source.inventory['export/model.safetensors']['sha256'],
                      runner_sha256=runner_sha, checks=checks)
        if scaled:
            placed['scaled_input'] = scaled
        record['placed'] = placed
        _write(gate.receipt, record)
        hashes[str(gate.receipt)] = digest(gate.receipt)
        return replace(gate, hashes=hashes)
