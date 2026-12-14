"""Package bound on-chip and board artifacts."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import shutil
import struct

from merlin.common.cache import LINK_MIN, place, write_artifact

from .deploy import F2_PMU_TARGET, HOST_VECTOR_UNCHECKED, Gate, Refusal, digest, safe_path
from .deployment_link import RECORD_TAG

# Board run budget in chip cycles (120 s at 100 MHz). A kit states it in seconds at its carrier's declared clock; a
# runner that measures the board clock converts the cycles. The link clock adds chip cycles but never enters the budget.
BOARD_TIMEOUT_CYCLES = 12_000_000_000


def owned_tools() -> dict[str, Path]:
    """Return the installed sources used for exactness and packaging."""
    from atlas_mlir_native.soc import DECLARATION

    root = safe_path(Path(__file__).with_name('chiprunner'))
    names = ('__init__.py', 'composed.py', 'composed_sim.py', 'kit_manifest.py', 'spike_atlas.cc', 'step_inputs.py')
    return {**{name: _member(root, name) for name in names}, 'soc.json': DECLARATION}


_RUN_SH = '''#!/bin/sh
set -eu
exec python3 "$(dirname "$0")/bench/capture_run.py" "$@"
'''

_README = '''# Generated deployment kit

This package contains positive and intentional negative ELF images, independent
positive references, and predicted negative outputs from the authenticated,
executed pre-link mutation. Offline checks are not silicon qualification.
Python 3.10 or newer on Linux is required (macOS is not bench-qualified yet); no pip
dependencies are needed.

Export BUNDLE as this directory's absolute path and NOV_OPENOCD as the absolute
path of an OpenOCD build declared in bench/openocd-builds.json. Keep the conda
install receipt and package cache when using a relocated Linux executable.
No executable is bundled. Before every rung,
obtain the bench owner's explicit authorization, fresh reviewer GO, and exclusive bench
ownership; preserve supplies and stop after any unexpected result. Never retry
or recover automatically.

Authenticate and preflight immediately before each authorized attempt:

```sh
cd "$BUNDLE"
sha256sum -c SHA256SUMS
python3 bench/run_kit.py "$BUNDLE" --dry-run
python3 bench/check_rung.py kit --bundle "$BUNDLE" --dry-run
```

Use a fresh UTC RUN_STAMP (YYYYMMDDTHHMMSSZ) for every attempt. Positive commands:

```sh
sh run.sh "$BUNDLE" "$RUN_STAMP"
python3 bench/check_rung.py kit "runs/kit-$RUN_STAMP-terminal.txt" --bundle "$BUNDLE" --logs "runs/kit-$RUN_STAMP" --run-stamp "$RUN_STAMP" --openocd-path "$NOV_OPENOCD"
```

The intentional negative is a separate authorized rung with a fresh stamp.
First repeat inventory validation and both dry checks using
`--elf negative/chip.elf` for run_kit.py and `--negative` for check_rung.py:

```sh
sh run.sh "$BUNDLE" "$RUN_STAMP" negative
python3 bench/check_rung.py kit "runs/kit-$RUN_STAMP-terminal.txt" --bundle "$BUNDLE" --logs "runs/kit-$RUN_STAMP" --run-stamp "$RUN_STAMP" --openocd-path "$NOV_OPENOCD" --negative
```

Expected return codes are runner 0/checker 0 for positive, runner 1/checker 0 for
negative. Negative success requires status zero, complete UART framing and every
output byte equal to its frozen negative prediction. Timeout, missing completion,
or transport errors never qualify. The wrapper records stdout/stderr and rc in a
new terminal capture, refuses existing capture/log paths, and runs once without
tee. It is the one authorized attempt: it passes the runner's transport flag and
stops a runner that outlives its own bounded waits, recorded as a transport
error with rc 2. Run the checker on the same host with the same absolute BUNDLE.
Preserve the full capture and logs.
'''

_BOARD_README = '''# Board DDR kit

`chip.elf` is the whole application: host code, the bound inputs, and the resident weights, placed in the
board's DDR by its linker script. `bench/soc.json` is the SoC declaration it was placed against.
`memory-plan.json` describes the measured host exclusion and device window. `loader-manifest.json` describes
ELF loads and weight chunks with their hashes. Loading over SPI on Puffin is assumed: the loader must write every
PT_LOAD segment at its physical address, verify the chunks, clear zero-fill tails, and jump to the ELF entry.
When the declared board host ends a run on tohost (`board_program` in `bench/soc.json`), `main` returning (0 after
`ATLAS COMPLETE`, 1 after a nonzero STATUS) waits for the UART to drain and writes `(code << 1) | 1` to `tohost`;
a 0 code does not mean the hashes match.
`negative/chip.elf` is the expected-fail mutation of one bound input. `reference/output_NNN.bin` and
`negative/negative-evidence/output_NNN.bin` are the bytes each must produce. `atlascc run OUT --simulate` loads
and runs both on the simulated board. `atlascc run OUT` refuses until the board's SPI loader exists, and the kit has
no bench runner.

Packaged simulator qualification requires an atlascc runner that passes the verified kit manifest digest.
Older DDR kits without packaged qualification use the legacy simulator arithmetic.
'''


def _copy_artifact(source, destination):
    if source.stat().st_size < LINK_MIN:
        shutil.copyfile(source, destination)
    else:
        place(source, destination)


def _negative_elf(elf, deployment, window, offset, input_end, expected_sha256):
    from .deployment_link import read_only_parameters

    raw = elf.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise Refusal('positive ELF copy differs from the qualified link')
    try:
        shoff = struct.unpack_from('<Q', raw, 40)[0]
        shsize, count, names_index = struct.unpack_from('<HHH', raw, 58)
        if shsize != 64 or not count or names_index >= count or shoff + count * shsize > len(raw):
            raise Refusal('negative ELF section table is invalid')
        sections = [struct.unpack_from('<IIQQQQIIQQ', raw, shoff + i * shsize) for i in range(count)]
        names = sections[names_index]
        strings = raw[names[4]:names[4] + names[5]]
        windows = [sec for sec in sections if strings[sec[0]:].split(b'\0')[0] == b'.window']
        if len(windows) != 1:
            raise Refusal('negative ELF requires one window section')
        section = windows[0]
        phoff = struct.unpack_from('<Q', raw, 32)[0]
        phsize, phcount = struct.unpack_from('<HH', raw, 54)
        if phsize != 56 or phoff + phsize * phcount > len(raw):
            raise Refusal('negative ELF load table is invalid')
        backing = [struct.unpack_from('<IIQQQQQQ', raw, phoff + i * phsize)
                   for i in range(phcount)]
        backing = [load for load in backing if load[0] == 1
                   and load[3] == load[4] == section[3] and load[2] == section[4]
                   and load[5] >= section[5]]
        # Read-only parameters, when declared, are the window's tail in their own load; public inputs precede them.
        if (section[1] != 1 or not section[2] & 2 or len(backing) != 1
                or section[3] != deployment['window']['address'] or not input_end <= section[5] <= len(window)
                or (section[5] < len(window) and not read_only_parameters(deployment))
                or raw[section[4]:section[4] + section[5]] != window[:section[5]]):
            raise Refusal('negative ELF window differs from bound bytes')
    except (IndexError, struct.error) as error:
        raise Refusal('negative ELF section table is invalid') from error
    patched = bytearray(raw)
    patched[section[4] + offset] ^= 128
    return patched


def _negative(kit, manifest, gate, settings, record, sim_record=None):
    """Apply the executed checker mutation to precisely the linked data backing."""
    from .deployment_gate import mutation_input
    from .deployment_link import _elf_record

    deployment, row = manifest['deployment'], mutation_input(manifest)
    receipt = json.loads(gate.receipt.read_text())
    flip = receipt.get('byte_flip', {})
    window = (kit / 'window.bin').read_bytes()
    offset = flip.get('window_byte_offset', -1)
    begin = row['address'] - deployment['window']['address']
    input_end = begin + row['bytes']
    if (not isinstance(offset, int) or not begin <= offset < input_end
            or not 0 <= offset < len(window) or flip.get('xor_mask') != 128
            or flip.get('input_index') != row['index'] or flip.get('input_name') != row['id']
            or flip.get('input_byte_offset') != offset - begin
            or flip.get('address') != deployment['window']['address'] + offset):
        raise Refusal('negative mutation differs from the bound input')
    changed = bytearray(window)
    changed[offset] ^= 128
    sha = lambda data: hashlib.sha256(data).hexdigest()
    if (flip.get('before_byte') != window[offset] or flip.get('after_byte') != changed[offset]
            or flip.get('window_before_sha256') != sha(window)
            or flip.get('window_after_sha256') != sha(changed)
            or flip.get('input_before_sha256') != sha(window[begin:input_end])
            or flip.get('input_after_sha256') != sha(changed[begin:input_end])):
        raise Refusal('negative mutation window authentication differs')
    patched = _negative_elf(kit / 'chip.elf', deployment, window, offset, input_end, record['sha256'])
    negative = kit / 'negative'
    (negative / 'negative-evidence').mkdir(parents=True)
    write_artifact(negative / 'chip.elf', patched)
    metadata = _elf_record(negative / 'chip.elf', deployment, settings)
    if metadata['entry'] != record['entry'] or metadata['loads'] != record['loads']:
        raise Refusal('negative ELF placement differs from positive')
    members = {'negative/chip.elf', 'negative/manifest.json'}
    (negative / 'manifest.json').write_text(json.dumps(dict(sizes=dict(chip=dict(
        loads=metadata['loads'], sha256=metadata['sha256']))), indent=2) + '\n')
    if sim_record:
        destination = kit / 'simulation/negative/chip.elf'
        destination.parent.mkdir()
        write_artifact(destination, _negative_elf(kit / 'simulation/chip.elf', deployment, window, offset, input_end,
                                                  sim_record['sha256']))
        if _elf_record(destination, deployment, settings)['loads'] != sim_record['loads']:
            raise Refusal('negative simulator ELF placement differs from positive')
        members.add('simulation/negative/chip.elf')
    outputs = receipt.get('negative', {}).get('outputs', [])
    expected_rows = deployment['outputs']
    if len(outputs) != len(expected_rows) or {x['index'] for x in outputs} != {x['index'] for x in expected_rows}:
        raise Refusal('negative predictions must cover every output exactly once')
    changed_output = False
    for expected in expected_rows:
        row = next(x for x in outputs if x['index'] == expected['index'])
        source = _member(gate.receipt.parent / 'exact/negative', row['path'])
        if gate.hashes.get(str(source)) != digest(source):
            raise Refusal('negative prediction is not authenticated by EXACT gate')
        data = source.read_bytes()
        if (len(data) != expected['bytes'] or row['bytes'] != len(data)
                or row['name'] != expected['id'] or row['address'] != expected['address']
                or row['sha256'] != sha(data)):
            raise Refusal('negative prediction differs from executed output')
        changed_output |= data != (kit / ('reference/output_%03d.bin' % expected['index'])).read_bytes()
        name = 'negative/negative-evidence/output_%03d.bin' % expected['index']
        write_artifact(kit / name, data)
        members.add(name)
    if not changed_output:
        raise Refusal('negative predictions do not change any output')
    return metadata, members


def _member(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise Refusal('invalid kit inventory member')
    path = safe_path(root / relative)
    if not path.is_file():
        raise Refusal('kit member missing: ' + str(relative))
    return path


_JTAG_RUNNER_TOOLS = {
    'capture_run.py', 'run_kit.py', 'check_rung.py', 'atlas-soc.cfg',
    'openocd-builds.json', 'preflight.py', 'tcl_rpc.py', 'transport_log.py',
}


def _package_tools(owned, runner_tools, *, required=()):
    tools = dict(owned)
    for name, path in (runner_tools or {}).items():
        if (not isinstance(name, str) or Path(name).name != name or name in ('', '.', '..') or name in tools
                or any(c in name for c in '\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029')):
            raise Refusal(f'invalid or duplicate runner tool name: {name}')
        tools[name] = _member(Path(path).parent, Path(path).name)
    missing = set(required) - tools.keys()
    if missing:
        raise Refusal('JTAG requires runner tools from atlascc: ' + ', '.join(sorted(missing)))
    return tools


def package(context, *, runner_tools: Mapping[str, Path] | None = None):
    """Publish a generalized on-chip kit after the bound EXACT gate and link."""
    import numpy as np
    from .deployment_link import _elf_record

    gate = context.get('gate')
    if not isinstance(gate, Gate):
        raise Refusal('packaging requires the bound EXACT gate')
    gate.verify()
    bundle = safe_path(context['bundle'])
    elf = safe_path(context['elf'])
    record = context['elf_record']
    settings = context['settings']
    if digest(elf) != record['sha256'] or any(record.get(key) != settings[key] for key in (
            'clock_hz', 'receiver_baud')):
        raise Refusal('linked ELF identity or clock settings drift')
    _elf_record(elf, json.loads(_member(bundle, 'application/deployment.json').read_text()), settings)
    # The bench runner and its JTAG rungs serve on-chip kits only; a board DDR kit keeps only the SoC declaration.
    jtag = context.get('transport') == 'jtag'
    owned = owned_tools()
    tools = (_package_tools(owned, runner_tools, required=_JTAG_RUNNER_TOOLS) if jtag
             else {'soc.json': owned['soc.json']})
    kit = safe_path(context['out'] / 'kit')
    if kit.exists():
        raise Refusal('kit output must be fresh')
    kit.mkdir()
    copied = set()
    for source, expected in gate.hashes.items():
        source = safe_path(source)
        if source.is_relative_to(bundle):
            name = source.relative_to(bundle)
            if name.as_posix() == 'SHA256SUMS':
                continue
            if digest(source) != expected:
                raise Refusal('bound kit source drift')
            destination = kit / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if name.as_posix() == 'manifest.json':
                shutil.copyfile(source, destination)
            else:
                _copy_artifact(source, destination)
            if digest(destination) != expected:
                raise Refusal('bound kit copy drift')
            copied.add(name.as_posix())
    required = {'manifest.json', 'window.bin', 'reference/expected.npz', 'application/deployment.json'}
    if not required <= copied:
        raise Refusal('gate inventory omits kit inputs: ' + ', '.join(sorted(required - copied)))
    shutil.copyfile(kit / 'manifest.json', kit / 'gate-manifest.json')
    manifest = json.loads((kit / 'manifest.json').read_text())
    deployment = json.loads((kit / 'application/deployment.json').read_text())
    if manifest['deployment'] != deployment or 'paging' in deployment:
        raise Refusal('bound deployment mismatch or unsupported paging')
    expected = {(row['name'], row['role']): row for row in manifest['expected_hashes']}
    ranges = deployment['hash_ranges']
    keys = [(row['id'], row['role']) for row in ranges]
    if (not keys or len(set(keys)) != len(keys) or set(keys) != set(expected)
            or len(expected) != len(manifest['expected_hashes']) or ranges != deployment['outputs']):
        raise Refusal('expected hashes must cover every output exactly once')
    nonzero = False
    with np.load(kit / 'reference/expected.npz', allow_pickle=False) as archive:
        for row in ranges:
            data = archive['output_' + str(row['index'])].tobytes(order='C')
            frozen = expected[row['id'], row['role']]
            if (len(data) != row['bytes'] or len(data) != frozen['bytes']
                    or hashlib.sha256(data).hexdigest() != frozen['sha256']):
                raise Refusal('independent output bytes differ from bound hashes')
            nonzero |= any(data)
            write_artifact(kit / 'reference' / ('output_%03d.bin' % row['index']), data)
    if not nonzero:
        raise Refusal('all-zero output reference cannot qualify packaging')
    _copy_artifact(elf, kit / 'chip.elf')
    if digest(kit / 'chip.elf') != record['sha256']:
        raise Refusal('linked ELF copy drift')
    sim_record = None
    if simulation := context.get('simulation_elf'):
        sim_elf, sim_record = simulation
        (kit / 'simulation').mkdir()
        _copy_artifact(sim_elf, kit / 'simulation/chip.elf')
    negative_record, negative_members = _negative(kit, manifest, gate, settings, record, sim_record)
    manifest['bench'] = dict(entry_address=record['entry'])
    manifest['runner'] = dict(schema='atlas.kit.v1', record_tag=RECORD_TAG)
    if context.get('f2_pmu'):
        manifest['runner']['target'] = F2_PMU_TARGET
        if pmu := context.get('pmu_profile'):
            manifest['runner']['pmu'] = pmu
    manifest.setdefault('sizes', {})['chip'] = dict(loads=record['loads'], sha256=record['sha256'])
    manifest['bench_facts'] = dict(core_clock_hz=settings['clock_hz'], receiver_baud=settings['receiver_baud'],
                                 uart_divisor=settings['uart_divisor'], requested_uart_baud=settings['receiver_baud'],
                                 uart_divisor_basis='predicted from configured clock and requested baud; not observed',
                                 mtime_hz=settings['mtime_hz'], source=settings['clock_basis'],
                                 carriers=settings['carriers'])
    manifest['platform_assumptions'] = dict(timeout_cycles=BOARD_TIMEOUT_CYCLES,
                                            timeout_seconds=BOARD_TIMEOUT_CYCLES / settings['clock_hz'])
    if not jtag:
        qualification = json.loads(gate.receipt.read_bytes())['qualification_sha256']
        for name in ('qualification.json', 'memory-qualification.json'):
            source = context['checker_qualification'] / name
            member = f'qualification/{name}'
            destination = kit / member
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, destination)
            if digest(destination) != qualification[name] or qualification[name] != gate.hashes[str(source)]:
                raise Refusal('packaged simulator qualification differs from the exactness checker')
            copied.add(member)
        manifest['simulation_qualification'] = qualification
    (kit / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (kit / 'bench').mkdir(exist_ok=True)
    for name, source in tools.items():
        shutil.copyfile(source, kit / 'bench' / name)
    if jtag:
        (kit / 'run.sh').write_text(_RUN_SH)
    (kit / 'README.md').write_text(_README if jtag else _BOARD_README)
    (kit / 'qualification').mkdir(exist_ok=True)
    shutil.copyfile(gate.receipt, kit / 'qualification/check.json')
    result = dict(settings=settings, elf_sha256=record['sha256'],
                  negative_elf_sha256=negative_record['sha256'],
                  exact_receipt_sha256=digest(gate.receipt), dry_inventory=False,
                  dry_static_preflight=False, qualification='diagnostic', checker_dry_run=False,
                  transport_executed=False, scope='offline packaging; no silicon execution evidence')
    if settings.get('allow_host_vector'):
        result['host_vector_qualification'] = HOST_VECTOR_UNCHECKED
    (kit / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    members = copied | {'gate-manifest.json', 'chip.elf', 'qualification/check.json', 'result.json'}
    members |= {'bench/' + name for name in tools}
    members |= negative_members | {'README.md'} | ({'run.sh'} if jtag else set())
    members |= {'reference/output_%03d.bin' % row['index'] for row in ranges}
    if not jtag:
        from atlas_mlir_native.soc import DECLARATION_SHA256, deployment_ddr
        from .deployment_loader import describe
        _, _, soc_bytes = deployment_ddr(deployment)
        soc_path = kit / 'bench/soc.json'
        if memory := deployment.get('target_memory'):
            pmu = manifest['runner'].get('pmu', {})
            if any(memory[key] != pmu.get(key) for key in ('agfi', 'profile_sha256')):
                raise Refusal('kit memory and PMU profiles select different FireSim images')
            soc_path.write_bytes(soc_bytes)
        elif digest(soc_path) != DECLARATION_SHA256:
            raise Refusal('kit SoC declaration differs from the declaration the deployment was placed against')
        plan, loader = describe(kit / 'chip.elf', deployment, record)
        for name, data in (('memory-plan.json', plan), ('loader-manifest.json', loader)):
            (kit / name).write_text(json.dumps(data, indent=2) + '\n')
            members.add(name)
        if sim_record:
            _, sim_loader = describe(kit / 'simulation/chip.elf', deployment, sim_record)
            (kit / 'simulation/loader-manifest.json').write_text(json.dumps(sim_loader, indent=2) + '\n')
            members |= {'simulation/chip.elf', 'simulation/loader-manifest.json'}
    (kit / 'SHA256SUMS').write_text(''.join(digest(_member(kit, name)) + '  ' + name + '\n' for name in sorted(members)))
    gate.verify()
    if digest(elf) != record['sha256']:
        raise Refusal('linked ELF identity drift during packaging')
    context['kit'] = kit
    (context['out'] / 'kit-preflight.json').write_text(json.dumps(result, indent=2) + '\n')


def package_staged(context, *, runner_tools: Mapping[str, Path] | None = None):
    """Publish a staged kit: the gated composed plan with each linked step ELF in place of its application.

    A blocked step keeps its generated step application, so the kit simulates but
    refuses live execution. Members are named explicitly; no directory is listed.
    """
    from .chiprunner import composed
    from .deployment_link import _device_errata_check, _elf_record

    gate = context.get('gate')
    if not isinstance(gate, Gate):
        raise Refusal('packaging requires the bound EXACT gate')
    gate.verify()
    bundle, settings = safe_path(context['bundle']), context['settings']
    kit = safe_path(context['out'] / 'kit')
    if kit.exists():
        raise Refusal('kit output must be fresh')
    manifest = json.loads(_member(bundle, 'manifest.json').read_text())
    if gate.hashes.get(str(bundle / 'manifest.json')) != digest(bundle / 'manifest.json'):
        raise Refusal('composed plan is not authenticated by the EXACT gate')
    sources, added = {}, {}
    for region in manifest['composed']['regions']:
        package = Path(region['deployment']).parts[2]
        step = context['steps'][package]
        if 'elf' not in step:
            continue
        record = step['record']
        if digest(step['elf']) != record['sha256'] or record.get('clock_hz') != settings['clock_hz']:
            raise Refusal('linked step ELF identity or clock settings drift: ' + package)
        _elf_record(step['elf'], json.loads(_member(bundle, region['deployment']).read_text()), settings)
        added['steps/%s/chip.elf' % package] = step['elf']
        added['steps/%s/link.json' % package] = context['out'] / 'steps' / package / 'link.json'
        region.update(kind='elf', elf='steps/%s/chip.elf' % package, entry=record['entry'])
        region.pop('sources')
    for region in manifest['composed']['regions']:
        names = [region['deployment'], *(image[key] for image in region['images'] for key in ('program', 'plan')),
                 *region.get('sources', []), *(row['file'] for row in region['weights'])]
        sources.update({name: bundle / name for name in names})
    for row in manifest['composed']['values']:
        sources.update({row[key]: bundle / row[key] for key in ('file', 'reference') if key in row})
    sources[manifest['composed']['negative']['file']] = bundle / manifest['composed']['negative']['file']
    programs = {image['program'] for region in manifest['composed']['regions'] for image in region['images']}
    for name, source in sources.items():
        if name in added or gate.hashes.get(str(source)) != digest(source):
            raise Refusal('kit member is not authenticated by the EXACT gate: ' + name)
        if name in programs:
            _device_errata_check(source.read_bytes())
    sources.update(added)
    sources['qualification/composed-check.json'] = gate.receipt
    required = _JTAG_RUNNER_TOOLS | {'composed_tcl.py'} if context.get('transport') == 'jtag' else ()
    tools = _package_tools(owned_tools(), runner_tools, required=required)
    sources.update({'bench/' + name: path for name, path in tools.items()})
    kit.mkdir()
    for name, source in sources.items():
        target = safe_path(kit / name)
        target.parent.mkdir(parents=True, exist_ok=True)
        _copy_artifact(safe_path(source), target)
    blocked = context.get('blocked', {})
    manifest['composed']['receiver_baud'] = settings['receiver_baud']
    manifest['staged'].update(blocked=blocked, gate=dict(receipt='qualification/composed-check.json',
                                                         receipt_sha256=digest(gate.receipt)))
    if settings.get('allow_host_vector'):
        manifest['staged']['host_vector_qualification'] = HOST_VECTOR_UNCHECKED
    (kit / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    names = sorted([*sources, 'manifest.json'])
    (kit / 'SHA256SUMS').write_text(''.join(digest(kit / name) + '  ' + name + '\n' for name in names))
    try:
        composed.load_plan(kit)
    except (ValueError, KeyError) as error:
        raise Refusal('staged kit plan refused: ' + str(error)) from error
    gate.verify()
    context['kit'] = kit
