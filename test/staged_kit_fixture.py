"""Authenticated kits for selection tests: JTAG bench-staged (linked step ELFs and a composed plan), JTAG one linked ELF,
or board DDR one linked ELF."""
import hashlib
import json
import struct

from atlas_mlir.chiprunner.composed_sim import _elf_loads, _payload_elf
from atlas_mlir.chiprunner.kit_manifest import DATA_WINDOW, HOST_WINDOW, PAGE

WINDOW = DATA_WINDOW[0]
# Inside the step window's data load: an output (poisoned, then dumped), an input, and a weight.
OUTPUT, INPUT, WEIGHT = (WINDOW + 16, 16), (WINDOW + 64, 8), (WINDOW + 128, 8)
IMAGE_BYTES = 256


def step_elf(code):
    """A RISC-V ELF64: one executable load at the host scratchpad and one data load at the step window."""
    header = bytearray(64)
    header[:6] = b'\x7fELF\x02\x01'
    struct.pack_into('<HHIQ', header, 16, 2, 243, 1, HOST_WINDOW[0])
    return bytes(_payload_elf(header, [(HOST_WINDOW[0], code, len(code), 5),
                                       (WINDOW, bytes(range(IMAGE_BYTES)), IMAGE_BYTES, 6)]))


def write_staged_kit(kit, codes, tag='ATLAS', blocked=()):
    """Write one step per host code in `codes`, every member listed in SHA256SUMS, and return the regions.

    A step whose index is in `blocked` keeps its step application (no ELF), as a blocked staged step does.
    """
    members, regions = {}, []
    members['inputs/x.bin'] = b'\x01' * INPUT[1]
    members['weights/w.bin'] = b'\x02' * WEIGHT[1]
    for index, code in enumerate(codes):
        package = f'region_{index:03d}'
        members[f'steps/{package}/chip.elf'] = step_elf(code)
        members[f'steps/{package}/deployment.json'] = json.dumps(
            dict(hash_ranges=[dict(id='y', address=OUTPUT[0], bytes=OUTPUT[1])])).encode()
        regions.append(dict(id=f'step_{index:03d}_{package}', kind='elf', elf=f'steps/{package}/chip.elf',
                            entry=HOST_WINDOW[0], deployment=f'steps/{package}/deployment.json', images=[],
                            window=dict(address=WINDOW, bytes=PAGE), launches=0,
                            inputs=[dict(id='x', address=INPUT[0], bytes=INPUT[1], file='inputs/x.bin')],
                            weights=[dict(id='w', address=WEIGHT[0], bytes=WEIGHT[1], file='weights/w.bin')],
                            outputs=[dict(id='y', address=OUTPUT[0], bytes=OUTPUT[1])]))
        if index in blocked:
            del members[f'steps/{package}/chip.elf'], regions[-1]['elf'], regions[-1]['entry']
            regions[-1].update(kind='application', sources=[])
    members['manifest.json'] = json.dumps(dict(runner=dict(record_tag=tag), composed=dict(regions=regions),
                                               staged={})).encode()
    for name, data in members.items():
        (kit / name).parent.mkdir(parents=True, exist_ok=True)
        (kit / name).write_bytes(data)
    (kit / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n'
                                            for name, data in sorted(members.items())))
    return regions


def write_single_kit(kit, code, tag='ATLAS'):
    """Write a single linked-ELF kit the runner loads (kit_manifest.load): chip.elf, its window, and SHA256SUMS."""
    elf = step_elf(code)
    _, loads = _elf_loads(elf)
    reference = bytes(range(1, OUTPUT[1] + 1))
    row = dict(id='y', role='public_output', address=OUTPUT[0], bytes=OUTPUT[1], index=0)
    deployment = dict(window=dict(address=WINDOW, bytes=PAGE), outputs=[row], hash_ranges=[row])
    manifest = dict(deployment=deployment, bench=dict(entry_address=HOST_WINDOW[0]),
                    bench_facts=dict(receiver_baud=115200, core_clock_hz=100000000, source='fixture'),
                    platform_assumptions=dict(timeout_seconds=5),
                    expected_hashes=[dict(name='y', role='public_output', bytes=OUTPUT[1],
                                          sha256=hashlib.sha256(reference).hexdigest())],
                    sizes=dict(chip=dict(sha256=hashlib.sha256(elf).hexdigest(),
                                         loads=[dict(address=a, file_bytes=len(data), memory_bytes=n)
                                                for a, data, n, _ in loads])),
                    runner=dict(schema='atlas.kit.v1', record_tag=tag))
    members = {'chip.elf': elf, 'window.bin': bytes(IMAGE_BYTES), 'bench/atlas-soc.cfg': b'# fixture\n',
               'application/deployment.json': json.dumps(deployment).encode(),
               'reference/output_000.bin': reference, 'manifest.json': json.dumps(manifest).encode()}
    for name, data in members.items():
        (kit / name).parent.mkdir(parents=True, exist_ok=True)
        (kit / name).write_bytes(data)
    (kit / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n'
                                            for name, data in sorted(members.items())))


def write_board_kit(kit, code, tag='ATLAS'):
    """Write a board DDR kit laid out as deployment_kit.package lays out an SPI one, which the board runner loads
    (chiprunner/ddr.plan): chip.elf and its negative at the DDR base, the loader manifest and memory plan, and of the
    bench tools only bench/soc.json (no OpenOCD configuration), every member listed in SHA256SUMS."""
    from atlas_mlir.deployment_loader import describe
    from atlas_mlir_native.soc import DECLARATION, SOC

    ddr = SOC.memory_region('ddr')
    window, weights = ddr.base + 8192, b'W' * 64
    raw = bytearray(256 + len(weights))
    raw[:6] = b'\x7fELF\x02\x01'
    struct.pack_into('<HHIQQ', raw, 16, 2, 243, 1, ddr.base, 64)
    struct.pack_into('<HH', raw, 54, 56, 2)
    loads = [dict(address=ddr.base, file_bytes=len(code), memory_bytes=len(code), flags=5),
             dict(address=window, file_bytes=len(weights), memory_bytes=len(weights), flags=4)]
    raw[192:192 + len(code)], raw[256:] = code, weights
    for i, (load, offset) in enumerate(zip(loads, (192, 256))):
        struct.pack_into('<II6Q', raw, 64 + 56 * i, 1, load['flags'], offset, load['address'], load['address'],
                         load['file_bytes'], load['memory_bytes'], 1)
    elf = bytes(raw)
    row = dict(id='y', role='public_output', address=window + 4096, bytes=16, index=0)
    deployment = dict(host_allocation=dict(address=ddr.base, bytes=8192, usable_bytes=8192),
                      window=dict(address=window, bytes=ddr.capacity_bytes - 8192), allocations=[],
                      parameters=dict(address=window, bytes=len(weights), sha256=hashlib.sha256(weights).hexdigest()),
                      outputs=[row], hash_ranges=[row])
    record = dict(entry=ddr.base, sha256=hashlib.sha256(elf).hexdigest(), loads=loads,
                  host_reservations=dict(__stack_end=ddr.base + 8192), allocated_sections=[], instruction_images={})
    (kit / 'chip.elf').write_bytes(elf)
    plan, loader = describe(kit / 'chip.elf', deployment, record)
    reference = bytes(range(1, row['bytes'] + 1))
    manifest = dict(deployment=deployment, bench=dict(entry_address=ddr.base),
                    bench_facts=dict(receiver_baud=115200, core_clock_hz=100000000, source='fixture'),
                    platform_assumptions=dict(timeout_cycles=1000, timeout_seconds=1e-5),
                    expected_hashes=[dict(name='y', role='public_output', bytes=row['bytes'],
                                          sha256=hashlib.sha256(reference).hexdigest())],
                    sizes=dict(chip=dict(sha256=record['sha256'], loads=loads)),
                    runner=dict(schema='atlas.kit.v1', record_tag=tag))
    members = {'chip.elf': elf, 'negative/chip.elf': elf[:-1] + bytes([elf[-1] ^ 1]), 'window.bin': bytes(64),
               'reference/output_000.bin': reference,
               'application/deployment.json': json.dumps(deployment).encode(), 'bench/soc.json': DECLARATION.read_bytes(),
               'manifest.json': json.dumps(manifest).encode(), 'memory-plan.json': json.dumps(plan).encode(),
               'loader-manifest.json': json.dumps(loader).encode()}
    for name, data in members.items():
        (kit / name).parent.mkdir(parents=True, exist_ok=True)
        (kit / name).write_bytes(data)
    (kit / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n'
                                            for name, data in sorted(members.items())))


def write_bench_rungs(kit):
    """Give a single-ELF kit what a JTAG package adds, so it passes deployment_kit.dry_preflight: the installed bench
    tools, run.sh, and a negative rung (an ELF one bit away, its manifest, and output-changing evidence), listed."""
    from atlas_mlir.deployment_kit import _RUN_SH, owned_tools

    members = {'bench/' + name: source.read_bytes() for name, source in owned_tools().items()}
    members['run.sh'] = _RUN_SH.encode()
    elf = (kit / 'chip.elf').read_bytes()
    negative = elf[:-1] + bytes([elf[-1] ^ 1])
    manifest = json.loads((kit / 'manifest.json').read_text())
    manifest['sizes']['chip']['sha256'] = hashlib.sha256(negative).hexdigest()
    reference = (kit / 'reference/output_000.bin').read_bytes()
    members.update({'negative/chip.elf': negative, 'negative/manifest.json': json.dumps(manifest).encode(),
                    'negative/negative-evidence/output_000.bin': bytes([reference[0] ^ 1]) + reference[1:]})
    for name, data in members.items():
        (kit / name).parent.mkdir(parents=True, exist_ok=True)
        (kit / name).write_bytes(data)
    rows = dict(reversed(line.split('  ', 1)) for line in (kit / 'SHA256SUMS').read_text().splitlines())
    rows.update({name: hashlib.sha256(data).hexdigest() for name, data in members.items()})
    (kit / 'SHA256SUMS').write_text(''.join(f'{rows[name]}  {name}\n' for name in sorted(rows)))
