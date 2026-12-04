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


def deploy(export, *, out=None, jtag=False, allow_host_vector=False, stages=None, f2_pmu=False, cycles_only=False,
           runner_tools: Mapping[str, Path] | None = None) -> Path:
    from .deployment_pmu import export_profile

    export = safe_path(export)
    if not export.is_dir():
        raise Refusal('EXPORT must be an export directory')
    selection = export_profile(export)
    profile = selection[0] if selection else None
    f2_pmu = f2_pmu or selection is not None
    if cycles_only and profile is None:
        raise Refusal('cycles-only requires the staged TL100 FireSim DDR profile')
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
                   transport='jtag' if jtag else 'spi', board='sophialake', f2_pmu=f2_pmu and not cycles_only,
                   f2_cycles_only=cycles_only, profile=profile)
    status = dict(status='INCOMPLETE', completed=[], settings=settings, transport=context['transport'])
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
            else:
                stages = authored
        return stages.admit(context['export'], out)

    try:
        arguments = step('admit', admit)
        archive = out / 'host-math' / 'rv64' / 'libmerlin-host-math.a'
        context['host_archives'] = [archive] if archive.is_file() else []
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
        context['gate'] = gate
        # Recheck directly at the link boundary. The link adapter must check during linking too.
        gate.verify()
        step('link', lambda: stages.link(context))
        if allow_host_vector:
            linked = [context.get('elf_record', {}), *(row.get('record', {}) for row in context.get('steps', {}).values())]
            findings = (record.get('startup_qualification', {}).get('host_vector_diagnostic') for record in linked)
            first = min(filter(None, findings), key=lambda row: row[:2], default=None)
            if first:
                print(f'warning: {first[2]}. {HOST_VECTOR_UNCHECKED}', file=sys.stderr)
        gate.verify()
        package_options = {} if runner_tools is None else {'runner_tools': runner_tools}
        step('package', lambda: stages.package(context, **package_options))
        gate.verify()
        status['status'] = 'PACKAGED'
        if context.get('blocked'):
            # Blocked steps keep their step applications: the kit simulates, and live runs refuse.
            status.update(status='PACKAGED_BLOCKED', blocked=context['blocked'])
    except Exception as error:
        status['error'] = str(error)
        raise
    finally:
        (out / 'deploy-status.json').write_text(json.dumps(status, indent=2) + '\n')
    return out
