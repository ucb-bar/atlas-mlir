"""Offline instruction counts and external transfer geometry of JTAG kits: one linked ELF, or staged step ELFs."""
import json
import re
from hashlib import sha256
from pathlib import Path

from atlas_mlir.chiprunner import composed_sim, kit_manifest

from .plan_cost import _safe


def geometry(kit):
    """The external JTAG transactions of one authenticated kit: a single linked ELF, or every step of a staged kit."""
    kit = _safe(kit)
    return transfer_geometry(kit) if (kit / 'chip.elf').is_file() else staged_geometry(kit)


def transfer_geometry(bundle):
    """Describe a single-ELF kit as its runner moves it: the window upload, the ordered ELF loads (each verified),
    the output dumps, the ELF's startup clear spans, and the uploads of a call (each allocation it restores from the
    window, then each output's poison and each resident input), in runner order."""
    kit = kit_manifest.load(bundle)
    elf = kit['elf'].read_bytes()
    _, loads = composed_sim._elf_loads(elf)
    dep = kit['dep']
    written = {row['address'] for row in [*dep['outputs'], *dep.get('inputs', [])]}
    uploads = (*(('restore', row['address'], row['bytes']) for row in dep.get('allocations', [])
                 if row['role'] != 'immutable_parameters' and row['address'] not in written),
               *(('poison', row['address'], row['bytes']) for row in dep['outputs']),
               *(('inputs', row['address'], row['bytes']) for row in dep.get('inputs', [])))
    return ((dep['window']['address'], dep['window']['bytes']), kit['window'].stat().st_size,
            tuple((address, len(data), size, flags) for address, data, size, flags in loads),
            tuple((row['address'], row['bytes']) for row in dep['outputs']),
            tuple(composed_sim.cleared_spans(elf)), uploads)


def transfer_nonregression(baseline, candidate):
    """Require the same external transactions with no longer ELF loads."""
    base_window, base_bytes, base_loads, base_outputs, base_clears, base_uploads = baseline
    window, size, loads, outputs, clears, uploads = candidate
    return (window == base_window and size == base_bytes and outputs == base_outputs and clears == base_clears
            and uploads == base_uploads and _loads_nonregression(base_loads, loads))


def _loads_nonregression(base_loads, loads):
    return len(loads) == len(base_loads) and all(
        a == b and flags == old_flags and bool(file_size) == bool(old_file_size)
        and file_size <= old_file_size and mem_size <= old_mem_size
        for (a, file_size, mem_size, flags), (b, old_file_size, old_mem_size, old_flags) in zip(loads, base_loads))


def staged_geometry(kit):
    """Describe each staged step as the composed runner moves it, in plan order, from the authenticated kit.

    Per step: the ELF pieces it loads and verifies (step_loads, without the spans the ELF clears at startup and the
    ranges written next), the uploads in runner order (weights, the status word, each output's poison, then the
    inputs), the dumps (every hash range the step's UART record covers), and the clear spans. Members are named by
    the kit's SHA256SUMS; no directory is listed.
    """
    from atlas_mlir.chiprunner import composed

    manifest, _, bound = composed.load_plan(_safe(kit))
    steps = []
    for region in manifest['composed']['regions']:
        if region.get('kind') != 'elf':
            raise ValueError('a staged step without its own ELF has no on-chip price')
        raw = bound(region['elf']).read_bytes()
        pieces, left_out = composed_sim.step_loads(raw, composed_sim.runner_ranges(region))
        # The runner loads the ELF as packaged when step_loads leaves nothing out (composed_tcl prepare).
        loads = pieces if left_out else composed_sim._elf_loads(raw)[1]
        spans = lambda role: tuple((role, row['address'], row['bytes']) for row in region.get(role, []))
        status = region.get('status')
        uploads = (*spans('weights'), *((('status', status['address'], status.get('bytes', 8)),) if status else ()),
                   *(('poison', row['address'], row['bytes']) for row in region['outputs']), *spans('inputs'))
        dumps = tuple((row['address'], row['bytes'])
                      for row in json.loads(bound(region['deployment']).read_text())['hash_ranges'])
        steps.append((region['id'], tuple((address, len(data), size, flags) for address, data, size, flags in loads),
                      uploads, dumps, tuple(composed_sim.cleared_spans(raw))))
    return 'staged', tuple(steps)


def nonregression(baseline, candidate):
    """transfer_nonregression for a single-ELF kit, and for every step of a staged kit with the same step roster:
    the same uploads, dumps, and clear spans, and no longer ELF load."""
    staged = baseline[0] == 'staged', candidate[0] == 'staged'
    if staged != (True, True):
        return staged == (False, False) and transfer_nonregression(baseline, candidate)
    if [step[0] for step in baseline[1]] != [step[0] for step in candidate[1]]:
        return False
    return all(old[2:] == new[2:] and _loads_nonregression(old[1], new[1])
               for old, new in zip(baseline[1], candidate[1]))


def jtag_bytes(geometry):
    """External JTAG bytes of one kit: (uploaded, dumped).

    Uploaded counts every ELF file byte loaded, the window, and every runner write (restores, weights, the status
    word, output poison, and inputs); dumped counts every output or hash-range dump. A poisoned output is uploaded once
    and dumped once, so it counts in both.
    """
    if geometry[0] == 'staged':
        steps = geometry[1]
        return (sum(sum(row[1] for row in step[1]) + sum(row[2] for row in step[2]) for step in steps),
                sum(n for step in steps for _, n in step[3]))
    _, size, loads, outputs, _, uploads = geometry
    return size + sum(row[1] for row in loads) + sum(row[2] for row in uploads), sum(n for _, n in outputs)


EVIDENCE = ('image_sha256', 'active_window_base', 'active_window_bytes', 'active_memory_before_sha256',
            'active_memory_after_sha256', 'instructions')


def device_evidence_equal(baseline, candidate):
    """True when two staged runs launched the same images on the same input and output bytes in every step.

    The device model is deterministic in the program and its initial memory, so equal evidence means equal device
    time; any difference leaves the device term to be timed.
    """
    key = lambda steps: [(step['id'], [tuple(launch[name] for name in EVIDENCE) for launch in step['evidence']])
                         for step in steps]
    return key(baseline) == key(candidate)


def staged_profile(bundle, work):
    """Run a staged kit once in the composed simulator and read every step ELF's Spike brackets and launches."""
    from atlas_mlir.chiprunner import composed

    bundle, work = _safe(bundle), _safe(work)
    manifest, _, bound = composed.load_plan(bundle)
    regions = manifest['composed']['regions']
    if not regions or any(region.get('kind') != 'elf' for region in regions):
        raise ValueError('a staged step without its own ELF has no on-chip price')
    composed.execute(bundle, work, backend='sim')
    tag = manifest['runner']['record_tag']
    steps = []
    for region in regions:
        (launch,) = [work / name for name in _launch_names(work, region['id'])]
        execution = json.loads((launch / 'execution/runtime.json').read_text())
        record = host_counts((launch / 'uart.log').read_bytes(), tag, len(execution['launches']),
                             sha256(bound(region['elf']).read_bytes()).hexdigest())
        record['images'] = [row['image_sha256'] for row in execution['launches']]
        steps.append(dict(id=region['id'], host=record,
                          evidence=[{name: row[name] for name in EVIDENCE} for row in execution['launches']]))
    (work / 'steps.json').write_text(json.dumps(steps, indent=2) + '\n')
    return steps


def _launch_names(work, region_id):
    # SimTransport names each launch folder launch-N-ID in this fresh work folder; exactly one per step.
    names = [path.name for path in work.iterdir() if path.name.startswith('launch-')
             and path.name.split('-', 2)[2:] == [region_id]]
    if len(names) != 1:
        raise ValueError(f'staged step {region_id} ran {len(names)} times')
    return names


def host_counts(uart, tag, launches, elf_sha256):
    """Read Spike instruction brackets. Missing or malformed measurements refuse pricing."""
    text = uart.decode()
    prefix = re.escape(tag)
    statuses = re.findall(rf'^{prefix} STATUS (.+)$', text, re.M)
    phases = re.findall(rf'^{prefix} PHASES (.+)$', text, re.M)
    if (len(statuses) != 1 or not re.fullmatch(r'0 CYCLES [0-9]+', statuses[0])
            or len(phases) != 1 or text.splitlines()[-1:] != [tag + ' COMPLETE']):
        raise ValueError('incomplete on-chip Spike timing record')
    fields = {}
    tokens = phases[0].split()
    if len(tokens) % 2:
        raise ValueError('incomplete on-chip phase counter')
    for name, value in zip(tokens[::2], tokens[1::2]):
        if name in fields or not re.fullmatch(r'[0-9]+', value):
            raise ValueError('invalid on-chip phase counter')
        fields[name] = int(value)
    names = ('load', 'start', 'wait', 'in', 'out')
    required = {name.upper() for name in names} | {'BIND', 'CLEAR', 'WORDS', 'INBYTES', 'OUTBYTES'}
    if not required <= fields.keys():
        raise ValueError('missing on-chip phase counter')
    instructions = int(statuses[0].split()[-1])
    if sum(fields[name.upper()] for name in names) > instructions:
        raise ValueError('on-chip phases exceed STATUS instructions')
    return dict(schema='atlas.host_program_count.v1', backend='spike', elf_sha256=elf_sha256,
                uart_sha256=sha256(uart).hexdigest(), instructions=instructions, device_launches=launches,
                phase_instructions=[(name, fields[name.upper()]) for name in names],
                host_instructions_excluding_wait=instructions - fields['WAIT'],
                clear_instructions=fields['CLEAR'], bind_instructions=fields['BIND'],
                imem_words_written=fields['WORDS'], input_transfer_bytes=fields['INBYTES'],
                output_transfer_bytes=fields['OUTBYTES'])


def profile(bundle, work, *, launches):
    """Run the authenticated, linked positive in a fresh Spike VMEM and check every dumped byte."""
    bundle, work = _safe(bundle), _safe(work)
    kit = kit_manifest.load(bundle)
    dep, elf = kit['dep'], kit['elf']
    raw = elf.read_bytes()
    entry, loads = composed_sim._elf_loads(raw)
    relative = lambda path: path.relative_to(bundle).as_posix()
    images = [dict(program='application/' + row['path'],
                   plan=str(Path('application', row['path']).with_name('execution_plan.json')))
              for row in dep['provider']['images']]
    region = dict(id='onchip', kind='elf', elf=relative(elf), entry=entry, window=dep['provider']['window'],
                  deployment=kit['paths']['deployment'], launches=launches, images=images, outputs=dep['hash_ranges'])
    transport = composed_sim.SimTransport(bundle, work, kit['manifest'])
    try:
        # Preserve the cold runner's order. In particular, the ELF can overlap window.bin.
        transport.write(dep['window']['address'], kit['window'].read_bytes())
        for address, data, size, _ in loads:
            transport.write(address, data + bytes(size - len(data)))
        transport.launch(region)
        result = transport.wait(region, min(kit['settings']['timeout'], 600))
        for reference in kit['references']:
            row = reference['row']
            if transport.read(row['address'], row['bytes']) != reference['data']:
                raise ValueError('on-chip Spike output differs from its frozen reference')
    finally:
        transport.close()
    launch = work / 'launch-1-onchip'
    uart = (launch / 'uart.log').read_bytes()
    record = host_counts(uart, kit['settings']['record_tag'], result['launches'], sha256(raw).hexdigest())
    execution = json.loads((launch / 'execution/runtime.json').read_text())
    record['images'] = [row['image_sha256'] for row in execution['launches']]
    (work / 'host-counts.json').write_text(json.dumps(record, indent=2) + '\n')
    return record
