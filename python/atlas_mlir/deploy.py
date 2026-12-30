"""Export-to-ELF stages for atlascc deploy/run. Unavailable stages refuse explicitly.

No environment switch enables stubs or transports. Tests inject adapters through
Python only; the installed command always uses the fail-closed adapters below.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys

from .chiprunner.kit_manifest import system_path


HOST_VECTOR_UNCHECKED = 'host vector unchecked against Saturn errata'


class Refusal(ValueError):
    pass


def safe_path(value):
    # Reject links without following their targets, including parent links.
    if '..' in Path(value).parts:
        raise Refusal('parent path components are not accepted')
    path = system_path(Path(os.path.abspath(value)))
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise Refusal('symlink paths are not accepted')
    return path


F2_PMU_TARGET = 'f2-pmu'


def board_settings(placement, *, f2_pmu=False):
    """Settings from the declared carriers of this placement: their chip clock, and the SoC's UART0 baud."""
    from atlas_mlir_native import soc

    baud = soc.SOC.resource('penguin.uart0').baud
    try:
        rows = [row for row in soc.CARRIERS if row['id'] == 'firesim-tethered'] if f2_pmu else None
        hz, carriers = soc.carrier_clock(placement, rows)
    except ValueError as error:
        raise Refusal(str(error)) from None
    if not baud <= hz <= 0xffffffff or hz % 1000 != 0:
        raise Refusal(f'declared clock {hz} Hz must be integral kHz from {-(-baud // 1000)} to 4294967 kHz')
    return dict(clock_hz=hz, mtime_hz=hz // 1000, uart_divisor=hz // baud - 1, receiver_baud=baud,
                carriers=list(carriers),
                clock_basis=f'declared by {soc.IDENTITY} carriers {", ".join(carriers)}, unmeasured')


def digest(path):
    return hashlib.sha256(safe_path(path).read_bytes()).hexdigest()


def check_hashes(hashes):
    if not hashes:
        raise Refusal('missing bound artifact hashes')
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise Refusal(f'hash drift: {path}')


@dataclass(frozen=True)
class Gate:
    # Internal adapter result, not a new public receipt format. Qualification of
    # the generic adapter is required before constructing this from real executions.
    receipt: Path
    hashes: dict

    def verify(self):
        check_hashes(self.hashes)
        if str(self.receipt) not in self.hashes:
            raise Refusal('EXACT receipt is not authenticated')
        record = json.loads(self.receipt.read_text())
        if (record.get('schema') != 'atlas.model_check.v1' or record.get('status') != 'PASS'
                or record.get('positive', {}).get('result') != 'EXACT'
                or record.get('negative', {}).get('result') != 'MISMATCH'
                or record.get('negative', {}).get('first_mismatch') is None
                or record.get('byte_flip', {}).get('changed_byte_count') != 1
                or record.get('same_application_library') is not True
                or record.get('same_instruction_images') is not True
                or record.get('independent_expected_unchanged') is not True):
            raise Refusal('bound positive EXACT and executed output-changing mutation required')


def verify_placed(receipt, compile_sha256, fixture):
    record = json.loads(safe_path(receipt).read_bytes())
    placed = record.get('placed', {})
    images = record.get('instruction_images', [])
    checks = placed.get('checks', {})
    launches = placed.get('launches', [])
    if (not compile_sha256 or type(fixture) is not int or not images or not placed
            or placed.get('compile_sha256') != compile_sha256 or placed.get('fixture') != fixture
            or placed.get('launch_ceiling') != len(images) or len(launches) != len(images)
            or any(not launch['images'] or len(launch['strict_memory_sha256']) != 2 for launch in launches)
            or any(record.get(label, {}).get('launch_count') != len(images) for label in ('positive', 'negative'))
            or set(checks) != {'positive', 'strict', 'negative', 'mismatch', 'corrupt'}
            or any(not isinstance(rows, list) or not rows or not all(rows)
                   or (label != 'mismatch' and len(rows) != sum(len(launch['images']) for launch in launches))
                   for label, rows in checks.items())):
        raise Refusal('missing or inconsistent placed verification')
    return images, launches


def verify_placed_kit(kit, status):
    from merlin.runtime.device_image import load_image

    from atlas_mlir_native.launch_link import in_place, join_images
    from .deploy_authored import deployment_design

    check = kit / 'qualification/check.json'
    application = kit / 'application'
    graph = application / 'image-graph.json'
    identity = status.get('placed_compile_sha256')
    if (not identity or not status.get('placed_check_sha256') or not check.is_file() or not graph.is_file()
            or digest(check) != status['placed_check_sha256'] or digest(graph) != identity):
        raise Refusal('placed deployment changed since qualification')
    programs, launches = verify_placed(check, identity, status.get('fixture'))
    images = {image['symbol']: image for image in json.loads(graph.read_bytes())['images']}
    if sorted(images) != sorted(symbol for launch in launches for symbol in launch['images']):
        raise Refusal('placed image inventory differs from qualification')
    design = deployment_design(None)
    for i, (launch, program) in enumerate(zip(launches, programs, strict=True)):
        tile = application / 'tiles' / str(i)
        try:
            members = [(symbol, in_place(load_image(
                tile / str(k) / 'compile.json', design, digest=images[symbol]['compile_sha256']), dict(steps), design))
                for k, (symbol, steps) in enumerate(zip(launch['images'], launch['steps'], strict=True))]
            words = [(symbol, image.code, image.abi) for symbol, image in members]
            short, applied = [tuple(spec) for spec in launch.get('short', ())], []
            code = join_images(words, launch['addresses'], design, short, applied)
            if applied != short:
                raise ValueError('shortened transfers differ from qualification')
        except (KeyError, OSError, ValueError) as error:
            raise Refusal(f'placed image changed since qualification: {error}') from None
        if not hashlib.sha256(code).hexdigest() == digest(tile / 'program.bin') == launch['sha256'] == program['sha256']:
            raise Refusal('placed launch differs from its images')


def same_program(first, other, fixture):
    """Each fixture is captured alone, and takes the build of fixture 0 only for an equal program.

    So a value baked into one shows as another image or host object.
    """
    def parts(out):
        graph = json.loads((out / 'kit/application/image-graph.json').read_bytes())
        images = {f"image {image['symbol']}": (image['compile_sha256'], image['input_sha256'])
                  for image in graph['images']}
        # The graph digest covers how images and host regions are wired. The native library of a host region depends on
        # the install, so compare the object the board runs.
        return images | {'graph': graph['graph_sha256']} | {f'host object {symbol}': region['rv64_sha256']
                         for symbol, region in graph['host_regions'].items()}

    ours, theirs = parts(first), parts(other)
    differing = sorted(part for part in ours.keys() | theirs.keys() if ours.get(part) != theirs.get(part))
    if differing:
        raise Refusal(f'fixture {fixture} compiles to another program than fixture 0: ' + ', '.join(differing))


def deploy(export, *, out=None, jtag=False, allow_host_vector=False, stages=None, f2_pmu=False,
           runner_tools: Mapping[str, Path] | None = None, allow_retained=False, direct_output=False) -> Path:
    from .deployment_pmu import export_profile

    export = safe_path(export)
    if not export.is_dir():
        raise Refusal('EXPORT must be an export directory')
    selection = export_profile(export)
    profile = selection[0] if selection else None
    f2_pmu = f2_pmu or selection is not None
    if profile is not None and jtag:
        raise Refusal('the staged FireSim platform requires a DDR deployment')
    profile_hashes = {str(profile): selection[1]} if selection else {}
    settings = board_settings('onchip' if jtag else 'ddr', f2_pmu=f2_pmu)
    out = safe_path(out or (export.name + '-deployment'))
    if out.exists() or out.is_symlink():
        raise Refusal(f'output must be fresh: {out}')
    if export.is_relative_to(out):
        raise Refusal('inputs must be outside output')
    if stages is None:
        from .deploy_authored import AuthoredStages

        authored = AuthoredStages(jtag=jtag, f2_pmu=f2_pmu, profile=profile)
    out.mkdir(parents=True)
    context = dict(export=export, out=out, settings=settings,
                   transport='jtag' if jtag else 'spi', board='sophialake', f2_pmu=f2_pmu, profile=profile)
    status = dict(status='INCOMPLETE', provider='unselected', completed=[], settings=settings, transport=context['transport'])
    if allow_host_vector:
        settings['allow_host_vector'] = True
        status['host_vector_qualification'] = HOST_VECTOR_UNCHECKED

    def step(name, action):
        if profile_hashes:
            check_hashes(profile_hashes)
        result = action()
        if profile_hashes:
            check_hashes(profile_hashes)
        status['completed'].append(name)
        return result

    def admit():
        nonlocal stages
        if stages is None:
            from .deploy_session import SessionStages, session_root

            if session := session_root(export):
                root, hashes = session
                if jtag or profile is None:
                    raise Refusal('composed sessions require a staged FireSim DDR platform')
                stages = SessionStages(profile, authored.design, hashes)
                context['export'] = root
                status['provider'] = 'session'
            else:
                stages, arguments = authored.select(export, out, status, allow_retained=allow_retained)
                return arguments
        else:
            status['provider'] = getattr(type(stages), 'provider', 'injected')
        return stages.admit(context['export'], out)

    pool, others = None, []
    try:
        arguments = step('admit', admit)
        if direct_output and (status['provider'] != 'placed' or jtag):
            raise Refusal('direct output requires a placed DDR deployment')
        if status['provider'] == 'placed':
            stages.direct_output = direct_output
        if status['provider'] == 'placed' and stages.fixture == 0 and len(stages.source.fixtures) > 1:
            from .deployment_link import step_workers, worker_pool

            # Every fixture is a complete deploy in its own folder.
            pool = worker_pool(step_workers())
            others = [pool.submit(deploy, export, out=out / 'fixtures' / str(case.index), jtag=jtag,
                                  allow_host_vector=allow_host_vector, runner_tools=runner_tools,
                                  direct_output=direct_output, stages=stages.for_fixture(case.index)) for case in stages.source.fixtures[1:]]
        step('compile Atlas OOT application', lambda: stages.build(arguments))
        bound = step('measure', lambda: stages.measure(context, arguments))
        if bound is not None:
            arguments = bound
            step('compile Atlas OOT application', lambda: stages.build(arguments))
        step('reference', lambda: stages.reference(context))
        step('objects', lambda: stages.objects(context))
        step('bind', lambda: stages.bind(context))
        gate = step('exact', lambda: stages.exact(context))
        if not isinstance(gate, Gate):
            raise Refusal('missing bound EXACT evidence')
        gate.verify()
        if (status['provider'] == 'placed') != bool(context.get('placed')):
            raise Refusal('provider disagrees with placed verification')
        if context.get('placed'):
            verify_placed(gate.receipt, context['placed'], context['fixture'])
        context['gate'] = gate
        # Recheck directly at the link boundary. The link adapter must check during linking too.
        gate.verify()
        step('link', lambda: stages.link(context))
        if allow_host_vector:
            first = context.get('elf_record', {}).get('startup_qualification', {}).get('host_vector_diagnostic')
            if first:
                print(f'warning: {first[2]}. {HOST_VECTOR_UNCHECKED}', file=sys.stderr)
        gate.verify()
        package_options = {} if runner_tools is None else {'runner_tools': runner_tools}
        step('package', lambda: stages.package(context, **package_options))
        gate.verify()
        if context.get('placed'):
            packaged = out / 'kit/qualification/check.json'
            if digest(packaged) != gate.hashes[str(gate.receipt)]:
                raise Refusal('packaged placed verification differs')
            status['placed_check_sha256'] = digest(packaged)
            status['placed_compile_sha256'] = context['placed']
            status['fixture'] = stages.fixture
            if shared := getattr(stages, 'shared', None):
                status['shared_build'] = shared
            verify_placed_kit(out / 'kit', status)
            if stages.fixture == 0:
                status['fixtures'] = len(stages.source.fixtures)
                for case, other in zip(stages.source.fixtures[1:], others, strict=True):
                    same_program(out, other.result(), case.index)
            gate.verify()
        status['status'] = 'PACKAGED'
    except Exception as error:
        status['error'] = str(error)
        raise
    finally:
        (out / 'deploy-status.json').write_text(json.dumps(status, indent=2) + '\n')
        if pool is not None:
            pool.shutdown()  # Let every started fixture finish, so a failed deploy keeps all statuses.
    return out
