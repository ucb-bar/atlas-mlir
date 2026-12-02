"""Source work, busy events, and aggregation must retain distinct denominators."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'test'))
from penguin_utilization import summarize


def run(cycles, active):
    return dict(completed=True, stop='Halt(Ecall)', interlocks='none', tile=32, numerics='rtl', hardware='atlas',
                cycles=cycles, clock_ghz=0.5, dram_model='test', dram_read_bytes=3072, dram_write_bytes=2048,
                issued_macs=dict(mxu0=0, mxu1=32768), dma_commands=dict(read=3, write=2),
                instruction_counts={'vmatmul.mxu1': 1},
                units=[dict(name=name, busy_cycles=n) for name,n in
                       [('Matrix0',0),('Matrix1',active),('Vector0',0),('DMA0',cycles)]],
                engine_activity=dict(definition='model all operations', bit_order=['MXU0','MXU1','VPU'],
                                     cycles_by_mask=[cycles-active,0,active,0,0,0,0,0], interval_cycles=cycles))


def test_sum_work_and_cycles_before_normalizing():
    result = summarize([run(100,50),run(900,90)], dict(mxu0=0,mxu1=32768))
    mxu = result['mxu']['mxu1']
    assert result['interval']['cycles'] == 1000
    assert result['engine_activity']['duty']['Matrix1'] == pytest.approx(0.14)
    assert mxu['source_work_efficiency'] == 0.5
    assert mxu['useful_mac_utilization'] == pytest.approx(32768/(1024*1000))
    assert mxu['useful_mac_utilization'] == mxu['issued_mac_utilization'] * mxu['source_work_efficiency']
    assert result['dual_mxu_useful_mac_utilization'] == mxu['useful_mac_utilization']/2
    assert result['dma']['commands'] == dict(read=6,write=4)
    assert result['dma']['requested_bytes_per_cycle'] == 10240/1000
    assert result['hardware_roofline'] is None
    assert result['vpu_useful_utilization'] is None


@pytest.mark.parametrize('change', ['bins','counter','clock','event','work','incomplete'])
def test_refuses_incompatible_denominators_and_unissued_work(change):
    a, b = run(100,50),run(900,90)
    useful = dict(mxu0=0,mxu1=32768)
    if change == 'bins': b['engine_activity']['cycles_by_mask'][0] -= 1
    if change == 'counter': b['units'][1]['busy_cycles'] += 1
    if change == 'clock': b['clock_ghz'] = 1
    if change == 'event': b['engine_activity']['definition'] = 'RTL compute only'
    if change == 'work': useful['mxu0'] = 1
    if change == 'incomplete': b['completed'] = False
    with pytest.raises(ValueError):
        summarize([a,b],useful)


def test_absent_source_work_is_not_guessed_from_busy_or_issued_counts():
    result = summarize([run(100,50)])
    assert result['mxu']['mxu1']['issued_macs'] == 32768
    assert result['mxu']['mxu1']['useful_macs'] is None
    assert result['dual_mxu_useful_mac_utilization'] is None
