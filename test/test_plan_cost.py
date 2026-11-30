"""Target-owned scenarios and authenticated emitted host instruction counts."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from atlas_mlir_native import plan_cost


def fixture(tmp_path):
    elf = tmp_path / 'emitted.elf'
    elf.write_bytes(b'arbitrary-generated-code')
    launch = tmp_path / 'launch-1-any-shape'
    launch.mkdir()
    (launch / 'payload.elf').write_bytes(elf.read_bytes())
    request = {'kind': 'elf', 'record_tag': 'ATLAS', 'elf': str(elf),
               'pages': [{'address': 4096, 'data': '01020304'}]}
    (launch / 'request.json').write_text(json.dumps(request))
    records = {'status': 0, 'complete': True, 'instructions': 100,
               'phase_clear': 13, 'device_starts': 2, 'phase_words': 17,
               'phase_inbytes': 32, 'phase_outbytes': 16,
               **{'phase_' + name: count for name, count in
                  [('load', 1), ('start', 2), ('wait', 3), ('in', 4), ('out', 5)]}}
    (launch / 'uart.log').write_text(json.dumps(records))
    # This adapter fixture isolates our contract from the external tool's parser.
    # The real external Spike profile helper tool is exercised separately against existing receipts.
    helper = tmp_path / 'spike_profiles.py'
    helper.write_text('''import hashlib,json
from pathlib import Path
def records(path): return json.loads(Path(path).read_text())
def executable_segments(path, reference=None):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
''')
    return elf, launch, helper


def test_target_resources_keep_unmeasured_calibration_unknown():
    resources = plan_cost.cost_resources()
    calibration = resources['host']['calibration']
    assert calibration['steps'] == 215
    assert calibration['instruction_count'] == 280128706
    assert calibration['silicon_cycles'] == 915297030
    assert calibration['runs_per_kit'] == 1
    assert calibration['cycles_per_instruction']['nominal'] == 915297030 / 280128706
    assert plan_cost.host_cycle_range(100, carrier='puffin') is None
    assert plan_cost.host_cycle_range(100, carrier='firesim-tethered') is None
    assert plan_cost.host_cycle_range(100, carrier='puffin', allow_target_extrapolation=True) == plan_cost.host_cycle_range(100, carrier='albatross')
    assert plan_cost.host_cycle_range(0, carrier='albatross') == dict(lower=0, nominal=0, upper=0)
    assert resources['link']['clock_hz'] == dict(lower=10000000, nominal=25000000, upper=50000000, optional=100000000)
    assert resources['link']['status'] == 'scenario-assumptions'
    resources['link']['bits_per_link_cycle'] = 999
    assert plan_cost.cost_resources()['link']['bits_per_link_cycle'] == 32


def test_explicit_link_clock_and_efficiency():
    assert plan_cost.link_seconds(100, clock_hz=100, protocol_efficiency=0.5) == 0.5
    for value in [0, -1, True, float('nan'), float('inf')]:
        with pytest.raises(ValueError):
            plan_cost.link_seconds(100, clock_hz=value, protocol_efficiency=0.5)
        with pytest.raises(ValueError):
            plan_cost.link_seconds(100, clock_hz=100, protocol_efficiency=value)
    with pytest.raises(ValueError, match='exceed one'):
        plan_cost.link_seconds(1, clock_hz=1, protocol_efficiency=1.1)
    with pytest.raises(ValueError, match='nonnegative integer'):
        plan_cost.host_cycle_range(True, carrier='albatross')
    with pytest.raises(ValueError, match='undeclared carrier'):
        plan_cost.host_cycle_range(1, carrier='future-carrier')


def test_counts_execute_bracket_and_keep_clear_separate(tmp_path):
    elf, launch, helper = fixture(tmp_path)
    count = plan_cost.count_host_step(elf, launch, spike_profiles_tool=helper)
    assert count.instructions == 100
    assert count.clear_instructions == 13
    assert count.residual_instructions == 85
    assert dict(count.phase_instructions)['wait'] == 3
    assert (count.imem_words_written, count.input_transfer_bytes, count.output_transfer_bytes) == (17, 32, 16)
    assert count.to_record()['backend'] == 'spike'
    first = count.input_pages_sha256
    request = json.loads((launch / 'request.json').read_text())
    request['pages'][0]['data'] = '04030201'
    (launch / 'request.json').write_text(json.dumps(request))
    assert plan_cost.count_host_step(elf, launch, spike_profiles_tool=helper).input_pages_sha256 != first
    assert not (tmp_path / '__pycache__').exists()


@pytest.mark.parametrize('mutation,message', [
    ('request', 'request ELF differs'), ('payload', 'payload executable differs'),
    ('status', 'did not complete successfully'), ('incomplete', 'did not complete successfully'),
    ('phases', 'exceed STATUS'),
])
def test_count_rejects_mismatched_or_incomplete_launches(tmp_path, mutation, message):
    elf, launch, helper = fixture(tmp_path)
    if mutation == 'request':
        wrong = tmp_path / 'different.elf'; wrong.write_bytes(b'other-code')
        request = json.loads((launch / 'request.json').read_text())
        request['elf'] = str(wrong)
        (launch / 'request.json').write_text(json.dumps(request))
    elif mutation == 'payload':
        (launch / 'payload.elf').write_bytes(b'other-code')
    else:
        records = json.loads((launch / 'uart.log').read_text())
        records[{'status': 'status', 'incomplete': 'complete', 'phases': 'phase_wait'}[mutation]] = {
            'status': 1, 'incomplete': False, 'phases': 100}[mutation]
        (launch / 'uart.log').write_text(json.dumps(records))
    with pytest.raises(ValueError, match=message):
        plan_cost.count_host_step(elf, launch, spike_profiles_tool=helper)


def test_profile_deadline_and_group_cleanup(tmp_path):
    elf, launch, helper = fixture(tmp_path)
    bundle = tmp_path / 'bundle'; bundle.mkdir()
    (bundle / 'SHA256SUMS').write_text('abc  manifest.json\n')
    (bundle / 'manifest.json').write_text(json.dumps({'composed': {'regions': []}}))
    with pytest.raises(ValueError, match='twenty minutes'):
        plan_cost.profile_emitted_steps(bundle, tmp_path / 'too-long', spike_profiles_tool=helper, timeout_seconds=1200)
    with patch.object(plan_cost.subprocess, 'Popen') as start, patch.object(plan_cost.os, 'killpg') as kill:
        process = start.return_value
        process.pid = 12345
        process.wait.side_effect = [subprocess.TimeoutExpired('profile', 1), 0]
        with pytest.raises(subprocess.TimeoutExpired):
            plan_cost.profile_emitted_steps(bundle, tmp_path / 'timed-out', spike_profiles_tool=helper, timeout_seconds=1)
        kill.assert_called_once_with(12345, plan_cost.signal.SIGKILL)
        assert start.call_args.kwargs['start_new_session'] is True


def test_traversing_paths_and_symlinks_reject_before_reading(tmp_path):
    with pytest.raises(ValueError, match='path traversal refused'):
        plan_cost.count_host_step(tmp_path / '..' / 'outside', tmp_path, spike_profiles_tool=tmp_path / 'helper.py')
    helper = tmp_path / 'helper.py'; helper.write_text('')
    link = tmp_path / 'linked-helper.py'; link.symlink_to(helper)
    with pytest.raises(ValueError, match='symlink path refused'):
        plan_cost.count_host_step(tmp_path / 'elf', tmp_path, spike_profiles_tool=link)


def ddr_fixture(tmp_path, phase_line=''):
    import struct
    elf, execution, helper = fixture(tmp_path)
    # ELF64 header, a 16-byte .text at 0x80000040, then a null and a .text section header; DDR mirrors the file.
    raw = bytearray(b'\x7fELF\x02\x01' + bytes(58))
    struct.pack_into('<Q', raw, 24, 0x80000000)
    raw += b'\x13\x00\x00\x00' * 4
    struct.pack_into('<Q', raw, 40, len(raw)); struct.pack_into('<HH', raw, 58, 64, 2)
    raw += bytes(64) + struct.pack('<IIQQQQIIQQ', 1, 1, 0x6, 0x80000040, 64, 16, 0, 0, 4, 0)
    elf.write_bytes(raw)
    memory = tmp_path / 'ddr.bin'; memory.write_bytes(raw)
    helper.write_text('''import hashlib,json,struct
from pathlib import Path
def segments(path):
    data=Path(path).read_bytes()
    return [(0x80000000,len(data),len(data),5,data)]
def executable_segments(path, reference=None):
    data=Path(path).read_bytes()
    return hashlib.sha256(struct.pack('<QQ',0x80000000,len(data))+data).hexdigest()
''')
    (execution / 'request.json').write_text(json.dumps({
        'entry': 0x80000000, 'ddr': str(memory), 'ddr_base': 0x80000000,
        'ddr_bytes': len(raw), 'record_tag': 'ATLAS'}))
    (execution / 'uart.log').write_text('ATLAS STATUS 0 CYCLES 99\n' + phase_line + 'ATLAS COMPLETE\n')
    (execution / 'result.json').write_text(json.dumps({'exit': 0, 'instructions': 7, 'launches': 2}))
    record = tmp_path / 'run.json'; record.write_text(json.dumps({'verdict': 'EXACT'}))
    return elf, execution, helper, record, memory


def test_ddr_counts_host_status_separately_from_device_and_unknown_phases(tmp_path):
    elf, execution, helper, record, memory = ddr_fixture(tmp_path)
    count = plan_cost.count_ddr_host_program(elf, execution, run_record=record, spike_profiles_tool=helper)
    assert count.instructions == 99
    assert count.device_retired_instructions == 7
    assert count.device_launches == 2
    assert count.clear_instructions is None
    assert count.bind_instructions is None
    assert count.host_instructions_excluding_wait is None
    assert dict(count.phase_instructions) == dict.fromkeys(('load', 'start', 'wait', 'in', 'out'))
    assert count.to_record()['host_device_exclusive_split'] is None
    data = bytearray(memory.read_bytes()); data[8] ^= 1; memory.write_bytes(data)  # header bytes are not code
    assert plan_cost.count_ddr_host_program(elf, execution, run_record=record, spike_profiles_tool=helper).instructions == 99
    data[64] ^= 1; memory.write_bytes(data)
    with pytest.raises(ValueError, match='instructions differ'):
        plan_cost.count_ddr_host_program(elf, execution, run_record=record, spike_profiles_tool=helper)
    memory.write_bytes(b'changed code')
    with pytest.raises(ValueError, match='truncated'):
        plan_cost.count_ddr_host_program(elf, execution, run_record=record, spike_profiles_tool=helper)


def test_ddr_optional_phases_preserve_exclusive_wait_and_clear(tmp_path):
    elf, execution, helper, record, memory = ddr_fixture(
        tmp_path, 'ATLAS PHASES CLEAR 15 BIND 8 LOAD 4 START 2 WAIT 23 WORDS 40 LOADS 1 REUSES 1\n')
    count = plan_cost.count_ddr_host_program(elf, execution, run_record=record, spike_profiles_tool=helper)
    assert count.host_instructions_excluding_wait == 76
    assert count.residual_instructions == 70
    assert count.clear_instructions == 15
    assert count.bind_instructions == 8
    assert count.imem_words_written == 40
    assert dict(count.phase_instructions)['in'] is None
    assert count.to_record()['host_device_exclusive_split'] is not None


def test_cost_resources_attached_to_native_soc_declaration():
    from atlas_mlir_native.soc import SOC
    resources = plan_cost.cost_resources()
    link = resources['link']
    assert SOC.resource(link['resource']).clock_domain == link['clock_domain']
    assert next(c for c in SOC.clocks if c.id == link['clock_domain']).frequency_hz is None


def _declaration(folder, change):
    """A copy of the production declaration with one change, named so that its cost facts' target still matches."""
    document = json.loads(plan_cost._DECLARATION.read_text())
    change(document)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / plan_cost._DECLARATION.name
    path.write_text(json.dumps(document))
    return path


def _row(document, kind, identity):
    return next(row for row in document[kind] if row['id'] == identity)


def test_link_width_and_clock_scenarios_are_read_from_their_resource_and_clock_domain(tmp_path):
    from atlas_mlir import plan_selection
    from atlas_mlir_native.soc import CLOCKS, RESOURCES

    link = plan_cost.cost_resources()['link']
    assert link['clock_hz'] == CLOCKS['serial_tl']['scenarios_hz']
    assert link['bits_per_link_cycle'] == RESOURCES['sophialake.serial_tl']['bits_per_link_cycle'] == 32
    # The sampled points are the declared scenarios, and nothing else (no undeclared 200 MHz point).
    assert plan_selection.POINTS_MHZ == (10, 25, 50, 100)
    assert plan_selection.SCENARIOS == ('device', 'link-10', 'link-25', 'link-nominal', 'link-50', 'link-100')

    def faster(document):
        _row(document, 'clocks', 'serial_tl')['scenarios_hz'] = dict(
            lower=20_000_000, nominal=40_000_000, upper=80_000_000, optional=160_000_000)
        _row(document, 'resources', 'sophialake.serial_tl')['bits_per_link_cycle'] = 64

    with patch.object(plan_cost, '_DECLARATION', _declaration(tmp_path, faster)):
        link = plan_cost.cost_resources()['link']
        assert (link['clock_hz']['upper'], link['bits_per_link_cycle']) == (80_000_000, 64)
        assert plan_selection.link_scenarios() == (
            (20, 40, 80, 160), ('device', 'link-20', 'link-40', 'link-nominal', 'link-80', 'link-160'))


OWNED = {
    'link clock in cost facts': (lambda d: d['cost_facts']['link'].update(clock_hz=dict(lower=1, nominal=1, upper=1)),
                                 'repeat'),
    'link width in cost facts': (lambda d: d['cost_facts']['link'].update(bits_per_link_cycle=32), 'repeat'),
    'DMA latency in cost facts': (lambda d: d['cost_facts'].update(dma=dict(fixed_latency_cycles=16)), 'repeat'),
    'no link width': (lambda d: _row(d, 'resources', 'sophialake.serial_tl').pop('bits_per_link_cycle'),
                      'bits_per_link_cycle'),
    'no link scenarios': (lambda d: _row(d, 'clocks', 'serial_tl').pop('scenarios_hz'), 'clock scenarios'),
    'no DMA latency': (lambda d: _row(d, 'resources', 'atlas.dma').pop('fixed_latency_cycles'),
                       'fixed_latency_cycles'),
    'zero DMA latency': (lambda d: _row(d, 'resources', 'atlas.dma').update(fixed_latency_cycles=0),
                         'positive integer'),
    'unordered scenarios': (lambda d: _row(d, 'clocks', 'serial_tl')['scenarios_hz'].update(optional=5_000_000),
                            'ascending'),
    'scenarios and a frequency': (lambda d: _row(d, 'clocks', 'serial_tl').update(frequency_hz=25_000_000),
                                  'frequency'),
    'another clock source': (lambda d: _row(d, 'clocks', 'atlas').update(source='host'), 'source must be carrier'),
    'on-chip clock copy': (lambda d: d['cost_facts']['onchip'].update(clock_hz=100_000_000), 'repeats'),
    'on-chip DMA copy': (lambda d: d['cost_facts']['onchip'].update(dma=dict(fixed_latency_cycles=16)), 'repeats'),
    'undeclared upload rate': (lambda d: d['cost_facts']['onchip'].update(jtag_upload=dict(observations=[[3, 1]])),
                               'upload rate'),
    'a DDR carrier': (lambda d: d['cost_facts']['onchip'].update(carrier='puffin'), 'on-chip carrier'),
    'no host named': (lambda d: d['cost_facts']['onchip'].pop('from'), 'host resource'),
    'no region named': (lambda d: d['cost_facts']['onchip'].update(region='nowhere'), 'memory region'),
}


@pytest.mark.parametrize('name', OWNED)
def test_cost_facts_refuse_a_fact_its_owner_does_not_hold(tmp_path, name):
    change, message = OWNED[name]
    with patch.object(plan_cost, '_DECLARATION', _declaration(tmp_path, change)), pytest.raises(ValueError, match=message):
        plan_cost.cost_resources()


def test_onchip_copy_calibration_names_what_it_measured_and_takes_its_carrier_clock(tmp_path):
    from atlas_mlir_native.plan_cost import onchip_copy_calibration

    onchip = plan_cost.cost_resources()['onchip']
    assert (onchip['carrier'], onchip['from'], onchip['region'], onchip['clock_hz']) == (
        'albatross', 'penguin.host', 'atlas_data', 100_000_000)

    def clocked(hz):
        return lambda document: _row(document, 'carriers', 'albatross').update(clock_hz=hz)

    # One clock, on the carrier row: changing it there moves the calibration with it.
    with patch.object(plan_cost, '_DECLARATION', _declaration(tmp_path / 'slower', clocked(50_000_000))):
        target = plan_cost.cost_resources()
        assert onchip_copy_calibration(target, 'albatross', 50_000_000) is not None
        assert onchip_copy_calibration(target, 'albatross', 100_000_000) is None
    with patch.object(plan_cost, '_DECLARATION', _declaration(tmp_path / 'unknown', clocked(None))):
        assert onchip_copy_calibration(plan_cost.cost_resources(), 'albatross', 100_000_000) is None


def test_atlas_runs_on_the_clock_its_carrier_supplies():
    from atlas_mlir_native import soc

    assert soc.CLOCKS['atlas'] == dict(source='carrier')
    assert next(row for row in soc.SOC.clocks if row.id == 'atlas').frequency_hz is None
    assert [soc.clock_hz('atlas', carrier) for carrier in ('albatross', 'puffin', 'firesim-tethered')] == [
        100_000_000, 500_000_000, 500_000_000]
    assert soc.clock_hz('serial_tl', 'puffin') is None and soc.clock_hz('host', 'puffin') is None
    with pytest.raises(ValueError, match='carrier'):
        soc.clock_hz('atlas', 'nowhere')
    with pytest.raises(ValueError, match='clock domain'):
        soc.clock_hz('nowhere', 'puffin')
    # Merlin's schema has no field for the Atlas-owned facts, so it receives the rows without them.
    assert soc.SOC.resource('atlas.dma').clock_domain == 'atlas'
    assert plan_cost.cost_resources()['dma'] == dict(resource='atlas.dma', fixed_latency_cycles=16)


def test_ddr_price_refuses_device_timing_at_another_clock_than_the_carriers_atlas_clock(tmp_path, retained_receipts):
    from atlas_mlir_native.retained_plan_cost import price_deployment

    device, host = retained_receipts
    price = lambda: price_deployment(tmp_path, device=device, host=host, carrier='firesim-tethered',
                                     dma_placement='local-ddr', allow_target_extrapolation=True, cpi='nominal')
    assert price() is not None
    device['device_clock_hz'] = device['launches'][0]['device_clock_hz'] = 400_000_000
    with pytest.raises(ValueError, match='Atlas clock'):
        price()


def test_composed_partial_counters_preserve_unknowns(tmp_path):
    elf, launch, helper = fixture(tmp_path)
    with helper.open('a') as stream:
        stream.write('def records(path): raise ValueError("Missing ATLAS DEVICE ")\n')
    (launch / 'uart.log').write_text('ATLAS STATUS 0 CYCLES 99\nATLAS PHASES BIND 8 WAIT 23 WORDS 40\nATLAS COMPLETE\n')
    count = plan_cost.count_host_step(elf, launch, spike_profiles_tool=helper)
    assert count.instructions == 99
    assert count.residual_instructions == 76
    assert count.clear_instructions is None
    assert count.device_starts is None
    assert count.input_transfer_bytes is None
    assert count.bind_instructions == 8
    assert count.imem_words_written == 40
    assert dict(count.phase_instructions) == dict(load=None, start=None, wait=23, **{'in': None, 'out': None})


@pytest.fixture
def retained_receipts(tmp_path):
    import hashlib

    app = tmp_path / 'compiled/application'
    app.mkdir(parents=True)
    (tmp_path / 'bundle').mkdir(); (tmp_path / 'kit').mkdir()
    for name, value in (('selected-plan.json', {}), ('source-request.json', {}),
                        ('deployment.json', {'provider': {'sys_clk_freq_hz': 100_000_000}})):
        (app / name).write_text(json.dumps(value))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    artifacts = {name: digest(app / name) for name in ('selected-plan.json', 'deployment.json', 'source-request.json')}
    (app / 'manifest.json').write_text(json.dumps({'request_digest': 'r', 'stage_artifacts': artifacts,
                                                   'target_identity': 't'}))
    for path, data in ((tmp_path / 'bundle/manifest.json', b'{}'), (tmp_path / 'bundle/window.bin', b'w'),
                       (tmp_path / 'kit/chip.elf', b'elf')):
        path.write_bytes(data)
    launch = {'device_cycles': 1000, 'device_clock_hz': 500_000_000, 'memory_model_sha256': 'm',
              'model_source_sha256': [['a', 'b']], 'inventory_sha256': 'i'}
    device = {'schema': 'atlas.application_device_cost.v1', 'starts': 1, 'launches': [launch], 'device_cycles': 1000,
              'device_clock_hz': 500_000_000, 'imem_words_written': 10, 'host_transfer_bytes': 60,
              'candidate_identity': {'application_manifest_sha256': digest(app / 'manifest.json'), 'request_digest': 'r',
                                     'artifacts': artifacts, 'bundle_manifest_sha256': digest(tmp_path / 'bundle/manifest.json'),
                                     'bound_window_sha256': digest(tmp_path / 'bundle/window.bin')}}
    phases = [['load', 40], ['start', 2], ['wait', 5], ['in', None], ['out', None]]
    host = {'schema': 'atlas.host_program_count.v1', 'elf_sha256': digest(tmp_path / 'kit/chip.elf'), 'uart_sha256': 'u',
            'device_launches': 1, 'imem_words_written': 10, 'instructions': 505, 'phase_instructions': phases,
            'host_instructions_excluding_wait': 500, 'clear_instructions': 7, 'bind_instructions': 3}
    return device, host


def test_retained_pricing_times_imem_publication_once_and_charges_load_host_work(tmp_path, retained_receipts):
    from atlas_mlir_native.plan_cost import host_cycle_range
    from atlas_mlir_native.retained_plan_cost import price_deployment

    device, host = retained_receipts
    phases = host['phase_instructions']
    price = lambda record: price_deployment(tmp_path, device=device, host=record, carrier='firesim-tethered',
                                            dma_placement='local-ddr', allow_target_extrapolation=True)
    cost = price(host)
    # 500 instructions outside WAIT, of which 40 are LOAD: 10 publication stores (timed as link bytes) and 30 of host work.
    expected = host_cycle_range(500 - 10 + 7 + 3, carrier='firesim-tethered', allow_target_extrapolation=True)
    assert cost.base.host_cycles == expected['nominal']
    assert cost.link_bytes == 60 + 4 * 10
    # More LOAD-phase host work with the same published words costs more host time and the same link bytes.
    heavier = dict(host, instructions=505 + 25, host_instructions_excluding_wait=525,
                   phase_instructions=[['load', 65], *phases[1:]])
    assert price(heavier).base.host_cycles == host_cycle_range(525 - 10 + 7 + 3, carrier='firesim-tethered',
                                                               allow_target_extrapolation=True)['nominal']
    assert price(heavier).link_bytes == cost.link_bytes
    short = dict(host, phase_instructions=[['load', 9], *phases[1:]])
    with pytest.raises(ValueError, match='shorter than its published words'):
        price(short)
    unknown = dict(host, phase_instructions=[['load', None], *phases[1:]])
    assert price(unknown) is None
    # Each declared CPI observation prices the same instructions; an undeclared one refuses.
    for cpi in ('lower', 'upper'):
        assert price_deployment(tmp_path, device=device, host=host, carrier='firesim-tethered', dma_placement='local-ddr',
                                allow_target_extrapolation=True, cpi=cpi).base.host_cycles == expected[cpi]
    with pytest.raises(ValueError, match='declared host CPI'):
        price_deployment(tmp_path, device=device, host=host, carrier='firesim-tethered', dma_placement='local-ddr',
                         allow_target_extrapolation=True, cpi='typical')


def test_jtag_copy_rates_are_bound_to_the_target_and_keep_directions_separate():
    from fractions import Fraction
    from atlas_mlir_native.plan_cost import onchip_copy_calibration

    target = plan_cost.cost_resources()
    calibration, rates = onchip_copy_calibration(target, 'albatross', 100_000_000)
    assert calibration['status'] == 'observed-phase-ratio-extrapolation'
    assert rates['in']['lower'] == Fraction(11894239, 3512384)
    assert rates['out']['upper'] == Fraction(7738857, 2261584)
    assert onchip_copy_calibration(target, 'puffin', 100_000_000) is None
    assert onchip_copy_calibration(target, 'albatross', 500_000_000) is None


@pytest.mark.parametrize('tamper', [
    lambda s: s.replace('OUTBYTES 5', 'OUTBYTES -5'),
    lambda s: s.replace('INBYTES 3', 'INBYTES 3 INBYTES 3'),
    lambda s: s.replace('OUT 11', 'OUT 101'),
    lambda s: s.replace('ATLAS COMPLETE', ''),
    lambda s: s.replace('BIND 3 ', ''),
])
def test_jtag_host_counts_reject_corrupt_or_partial_measurements(tamper):
    from atlas_mlir_native.onchip_profile import host_counts

    uart = (b'ATLAS STATUS 0 CYCLES 100\n'
            b'ATLAS PHASES CLEAR 2 BIND 3 LOAD 15 WORDS 10 START 5 WAIT 30 IN 7 INBYTES 3 OUT 11 OUTBYTES 5\n'
            b'ATLAS COMPLETE\n')
    counts = host_counts(uart, 'ATLAS', 1, 'elf')
    assert counts['input_transfer_bytes'] == 3 and counts['output_transfer_bytes'] == 5
    assert counts['host_instructions_excluding_wait'] == 70
    with pytest.raises(ValueError):
        host_counts(tamper(uart.decode()).encode(), 'ATLAS', 1, 'elf')


def test_jtag_price_replaces_copy_phases_and_counts_all_of_load(tmp_path, retained_receipts):
    from fractions import Fraction
    from math import ceil
    from atlas_mlir_native.retained_plan_cost import _digest, _identity, price_deployment

    device, host = retained_receipts
    app = tmp_path / 'compiled/application'
    window = {'address': 4096, 'bytes': 4096}
    (app / 'deployment.json').write_text(json.dumps({
        'window': window, 'provider': {'window': window, 'sys_clk_freq_hz': 100_000_000},
    }))
    manifest = json.loads((app / 'manifest.json').read_text())
    artifacts = dict(manifest['stage_artifacts'], **{'deployment.json': _digest(app / 'deployment.json')})
    (app / 'manifest.json').write_text(json.dumps(dict(manifest, stage_artifacts=artifacts)))
    device['candidate_identity'].update(application_manifest_sha256=_digest(app / 'manifest.json'),
                                        artifacts=artifacts)
    device.update(device_clock_hz=100_000_000, placement='onchip')
    target = plan_cost.cost_resources()
    memory_model = {'frequencyGHz': 0.1, 'fixed_latency_cycles': target['dma']['fixed_latency_cycles']}
    device['launches'][0].update(device_clock_hz=100_000_000, memory_model_sha256=_identity(memory_model),
                                 program_sha256='grouped-image')
    host.update(phase_instructions=[('load', 40), ('start', 2), ('wait', 5), ('in', 20), ('out', 25)],
                input_transfer_bytes=41, output_transfer_bytes=19, images=['grouped-image'])
    (tmp_path / 'kit/window.bin').write_bytes((tmp_path / 'bundle/window.bin').read_bytes())

    def price(**observations):
        return price_deployment(tmp_path, device=device, host=host, dma_placement='onchip',
                                carrier='albatross', **observations)

    cost = price(cpi='upper', copy_rates=('lower', 'upper'))
    cpi = Fraction(str(target['host']['calibration']['cycles_per_instruction']['upper']))
    _, rates = plan_cost.onchip_copy_calibration(target, 'albatross', 100_000_000)
    transfer = 41 * rates['in']['lower'] + 19 * rates['out']['upper']
    assert cost.host_cycles == ceil((500 - 20 - 25 + 7 + 3) * cpi + transfer)
    assert cost.device_cycles == 1000
    assert cost.provenance[-1].startswith('The price excludes external JTAG time')
    host['images'] = ['another-image']
    with pytest.raises(ValueError, match='executed image order'):
        price()
    host['images'] = ['grouped-image']
    host['output_transfer_bytes'] += 1
    with pytest.raises(ValueError, match='copy bytes'):
        price()
    host['output_transfer_bytes'] -= 1
    device['launches'][0]['memory_model_sha256'] = 'another-model'
    with pytest.raises(ValueError, match='DMA differs'):
        price()
    device['launches'][0]['memory_model_sha256'] = _identity(memory_model)
    (tmp_path / 'kit/window.bin').write_bytes(b'bad')
    with pytest.raises(ValueError, match='window differs'):
        price()
    (tmp_path / 'kit/window.bin').write_bytes((tmp_path / 'bundle/window.bin').read_bytes())
    device['device_clock_hz'] = device['launches'][0]['device_clock_hz'] = 50_000_000
    with pytest.raises(ValueError, match='Atlas clock'):
        price()


def test_jtag_geometry_leaves_tail_and_address_changes_unpriced():
    from atlas_mlir_native.onchip_profile import transfer_nonregression

    # An ELF load also overlaps the separate window upload. An address shift
    # or growth of either file bytes or the zero-fill tail requires evidence.
    baseline = ((100, 32), 19, ((100, 17, 21, 6),), ((112, 3),), ((101, 4),), (('poison', 112, 3),))
    assert transfer_nonregression(baseline, baseline)
    assert transfer_nonregression(baseline, (*baseline[:2], ((100, 16, 20, 6),), *baseline[3:]))
    for segment in ((101, 17, 21, 6), (100, 18, 21, 6), (100, 17, 22, 6), (100, 17, 21, 4), (100, 0, 21, 6)):
        assert not transfer_nonregression(baseline, (*baseline[:2], (segment,), *baseline[3:]))
    assert not transfer_nonregression(baseline, ((100, 31), *baseline[1:]))
    assert not transfer_nonregression(baseline, (*baseline[:3], ((112, 4),), *baseline[4:]))
    assert not transfer_nonregression(baseline, (*baseline[:4], ((102, 4),), baseline[5]))
    # A restored allocation or a longer poison write is another upload.
    for uploads in ((('restore', 120, 4), ('poison', 112, 3)), (('poison', 112, 4),)):
        assert not transfer_nonregression(baseline, (*baseline[:5], uploads))


def test_jtag_profile_starts_fresh_and_checks_overlapping_window_and_elf(tmp_path, monkeypatch):
    from atlas_mlir_native import onchip_profile

    elf, window = tmp_path / 'chip.elf', tmp_path / 'window.bin'
    elf.write_bytes(b'elf')
    window.write_bytes(b'window')
    row = dict(address=101, bytes=3)
    dep = dict(window=dict(address=100, bytes=9), provider=dict(window={}, images=[]), hash_ranges=[row])
    kit = dict(dep=dep, elf=elf, window=window, paths={'deployment': 'application/deployment.json'},
               manifest={}, references=[dict(row=row, data=b'ab\0')],
               settings={'timeout': 10, 'record_tag': 'ATLAS'})
    monkeypatch.setattr(onchip_profile.kit_manifest, 'load', lambda bundle: kit)
    monkeypatch.setattr(onchip_profile.composed_sim, '_elf_loads', lambda data: (12, [(101, b'ab', 3, 6)]))
    sessions = []

    class Transport:
        def __init__(self, bundle, work, manifest):
            sessions.append(self)
            self.memory = {}
            self.work = work
            self.closed = False

        def write(self, address, data):
            self.memory.update(enumerate(data, address))

        def launch(self, region):
            assert region['kind'] == 'elf' and region['launches'] == 1

        def wait(self, region, timeout):
            launch = self.work / 'launch-1-onchip'
            (launch / 'execution').mkdir(parents=True)
            (launch / 'execution/runtime.json').write_text('{"launches":[{"image_sha256":"image"}]}')
            (launch / 'uart.log').write_text(
                'ATLAS STATUS 0 CYCLES 100\n'
                'ATLAS PHASES CLEAR 2 BIND 3 LOAD 15 WORDS 10 START 5 WAIT 30 IN 7 INBYTES 3 OUT 11 OUTBYTES 5\n'
                'ATLAS COMPLETE\n')
            return {'launches': 1}

        def read(self, address, length):
            return bytes(self.memory[address + i] for i in range(length))

        def close(self):
            self.closed = True

    monkeypatch.setattr(onchip_profile.composed_sim, 'SimTransport', Transport)
    counts = onchip_profile.profile(tmp_path, tmp_path / 'first', launches=1)
    sessions[0].memory[103] = 0xff
    assert onchip_profile.profile(tmp_path, tmp_path / 'second', launches=1) == counts
    kit['references'][0]['data'] = b'ab\xff'
    with pytest.raises(ValueError, match='frozen reference'):
        onchip_profile.profile(tmp_path, tmp_path / 'corrupt', launches=1)
    assert all(session.closed for session in sessions)


def _onchip_step(instructions=200, wait=20, phases_in=30, phases_out=10, inbytes=8, outbytes=4, tag='a'):
    phases = [('load', 15), ('start', 5), ('wait', wait), ('in', phases_in), ('out', phases_out)]
    return dict(schema='atlas.host_program_count.v1', backend='spike', elf_sha256='elf-' + tag, uart_sha256='uart-' + tag,
                instructions=instructions, device_launches=1, phase_instructions=phases,
                host_instructions_excluding_wait=instructions - wait, clear_instructions=6, bind_instructions=4,
                imem_words_written=10, input_transfer_bytes=inbytes, output_transfer_bytes=outbytes)


def test_staged_price_is_the_sum_of_every_step_with_one_host_rounding():
    from fractions import Fraction
    from math import ceil
    from atlas_mlir_native.retained_plan_cost import price_staged

    target = plan_cost.cost_resources()
    steps = [_onchip_step(tag='a'), _onchip_step(instructions=301, tag='b')]
    observation = dict(carrier='albatross', clock_hz=100_000_000, cpi='upper', copy_rates=('lower', 'upper'),
                       target_identity='t', device_cycles=0)
    cost = price_staged(steps, **observation)
    cpi = Fraction(str(target['host']['calibration']['cycles_per_instruction']['upper']))
    _, rates = plan_cost.onchip_copy_calibration(target, 'albatross', 100_000_000)
    each = [(step['host_instructions_excluding_wait'] + 6 + 4 - 30 - 10) * cpi
            + 8 * rates['in']['lower'] + 4 * rates['out']['upper'] for step in steps]
    assert cost.host_cycles == ceil(sum(each)) and cost.device_cycles == 0
    assert (cost.device_clock_hz, cost.host_clock_hz) == (100_000_000, 100_000_000)
    assert cost.provenance[:2] == ('elf-a', 'uart-a') and cost.provenance[2:4] == ('elf-b', 'uart-b')
    # All steps or nothing: one unpriced step, no step, or an undeclared clock leave the whole kit unknown.
    unknown = dict(_onchip_step(tag='c'), clear_instructions=None)
    assert price_staged([steps[0], unknown], **observation) is None
    assert price_staged([], **observation) is None
    assert price_staged(steps, **dict(observation, clock_hz=50_000_000)) is None
    assert price_staged(steps, **dict(observation, device_cycles=None)) is None
    with pytest.raises(ValueError, match='phases exceed'):
        price_staged([dict(steps[0], instructions=70, host_instructions_excluding_wait=50)], **observation)


def test_staged_geometry_keeps_every_step_to_the_single_elf_rule():
    from atlas_mlir_native.onchip_profile import jtag_bytes, nonregression

    step = ('step_000', ((100, 17, 21, 6),), (('weights', 200, 8), ('poison', 400, 2), ('inputs', 300, 4)),
            ((400, 2),), ((101, 4),))
    other = ('step_001', ((500, 9, 9, 5),), (('poison', 700, 2), ('inputs', 600, 4)), ((700, 2),), ())
    base = ('staged', (step, other))
    assert nonregression(base, base)
    # Uploads: ELF file bytes, weights, poison, inputs; output poison is uploaded and its range dumped, once each.
    assert jtag_bytes(base) == (17 + 8 + 2 + 4 + 9 + 2 + 4, 2 + 2)
    shrunk = ('staged', (step, ('step_001', ((500, 8, 9, 5),), *other[2:])))
    assert nonregression(base, shrunk) and jtag_bytes(shrunk) == (jtag_bytes(base)[0] - 1, 4)
    for changed in (('step_001', ((500, 10, 9, 5),), *other[2:]),                  # a longer ELF load
                    ('step_001', ((501, 9, 9, 5),), *other[2:]),                   # a moved ELF load
                    ('step_001', other[1], (('weights', 800, 1), *other[2]), *other[3:]),  # a new weight upload
                    ('step_001', other[1], (('poison', 700, 2), ('inputs', 600, 5)), *other[3:]),  # a longer input
                    ('step_001', other[1], (('poison', 700, 3), ('inputs', 600, 4)), *other[3:]),  # longer poison
                    ('step_001', *other[1:3], ((700, 3),), ()),                    # a longer dump
                    ('step_001', *other[1:4], ((9, 1),)),                          # a new clear span
                    ('step_002', *other[1:])):                                     # another step
        assert not nonregression(base, ('staged', (step, changed)))
    assert not nonregression(base, ('staged', (step,)))
    single = ((100, 32), 19, ((100, 17, 21, 6),), ((112, 3),), ((101, 4),), (('restore', 120, 4), ('poison', 112, 3)))
    assert nonregression(single, single) and not nonregression(single, base) and not nonregression(base, single)
    assert jtag_bytes(single) == (19 + 17 + 4 + 3, 3)


def test_staged_geometry_reads_the_authenticated_kit_as_the_runner_moves_it(tmp_path):
    from atlas_mlir_native.onchip_profile import geometry, jtag_bytes
    from staged_kit_fixture import INPUT, OUTPUT, WEIGHT, write_staged_kit

    kit = tmp_path / 'kit'
    regions = write_staged_kit(kit, [b'code', b'longer code'])
    kind, steps = geometry(kit)
    assert kind == 'staged' and [step[0] for step in steps] == [region['id'] for region in regions]
    _, loads, uploads, dumps, clears = steps[1]
    # step_loads: the code, then the data load without the output, input, and weight ranges written next.
    assert [row[1] for row in loads] == [11, 16, 32, 56, 120] and clears == ()
    assert uploads == (('weights', *WEIGHT), ('poison', *OUTPUT), ('inputs', *INPUT)) and dumps == (OUTPUT,)
    assert jtag_bytes((kind, steps)) == (4 + 11 + 2 * (224 + 8 + 16 + 8), 2 * 16)
    (kit / 'steps/region_001/chip.elf').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='inventory drift'):
        geometry(kit)


def test_staged_device_term_cancels_only_for_identical_execution_evidence():
    from atlas_mlir_native.onchip_profile import device_evidence_equal

    launch = dict(image_sha256='i', active_window_base=1, active_window_bytes=2, active_memory_before_sha256='b',
                  active_memory_after_sha256='a', instructions=7)
    steps = [dict(id='s0', evidence=[launch]), dict(id='s1', evidence=[])]
    assert device_evidence_equal(steps, json.loads(json.dumps(steps)))
    for key, value in (('image_sha256', 'j'), ('active_memory_before_sha256', 'c'), ('instructions', 8),
                       ('active_window_bytes', 3)):
        assert not device_evidence_equal(steps, [dict(steps[0], evidence=[dict(launch, **{key: value})]), steps[1]])
    assert not device_evidence_equal(steps, steps[:1])
    assert not device_evidence_equal(steps, [steps[0], dict(steps[1], id='s2')])
    assert not device_evidence_equal(steps, [dict(steps[0], evidence=[launch, launch]), steps[1]])


def test_staged_profile_reads_every_step_once_in_plan_order(tmp_path, monkeypatch):
    from atlas_mlir.chiprunner import composed
    from atlas_mlir_native import onchip_profile

    from staged_kit_fixture import write_staged_kit

    kit = tmp_path / 'kit'
    regions = write_staged_kit(kit, [b'step 0', b'step 1'])
    launch = dict.fromkeys(onchip_profile.EVIDENCE, 'x')
    runs = []

    def execute(bundle, work, backend):
        runs.append(backend)
        for index, region in enumerate(regions, 1):
            folder = work / f'launch-{index}-{region["id"]}'
            (folder / 'execution').mkdir(parents=True)
            (folder / 'execution/runtime.json').write_text(json.dumps(dict(launches=[dict(launch, extra=1)])))
            (folder / 'uart.log').write_text(
                'ATLAS STATUS 0 CYCLES 100\n'
                f'ATLAS PHASES CLEAR 2 BIND 3 LOAD 15 WORDS 10 START 5 WAIT 30 IN {7 + index} INBYTES 3 OUT 11 OUTBYTES 5\n'
                'ATLAS COMPLETE\n')

    monkeypatch.setattr(composed, 'execute', execute)
    steps = onchip_profile.staged_profile(kit, tmp_path / 'work')
    assert runs == ['sim'] and [step['id'] for step in steps] == [region['id'] for region in regions]
    assert [dict(step['host']['phase_instructions'])['in'] for step in steps] == [8, 9]
    assert steps[0]['evidence'] == [launch] and steps[1]['host']['images'] == ['x']
    assert json.loads((tmp_path / 'work/steps.json').read_text()) == json.loads(json.dumps(steps))
    # A step that ran twice, or a step with no ELF of its own, refuses.
    monkeypatch.setattr(composed, 'execute', lambda bundle, work, backend: (execute(bundle, work, backend),
                        (work / f'launch-9-{regions[0]["id"]}').mkdir()))
    with pytest.raises(ValueError, match='ran 2 times'):
        onchip_profile.staged_profile(kit, tmp_path / 'again')
    blocked = tmp_path / 'blocked-kit'
    write_staged_kit(blocked, [b'step 0', b'step 1'], blocked={1})
    with pytest.raises(ValueError, match='without its own ELF'):
        onchip_profile.staged_profile(blocked, tmp_path / 'blocked')
    # The measurement reads only an authenticated kit.
    (kit / 'steps/region_000/chip.elf').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='inventory drift'):
        onchip_profile.staged_profile(kit, tmp_path / 'tampered')
