from fractions import Fraction
import math
import pytest
from atlas_mlir_native.link_range import payload_service_cells, declared_payload_cells, service_at_rate


def test_exact_payload_cells_cover_boundaries_and_limits():
    cells = payload_service_cells(device_hz=10, beat_bytes=2,
            lower_rate=3, nominal_rate=5, upper_rate=10)
    assert [row['payload_cycles'] for row in cells] == [7, 6, 5, 4, 3, 2]
    assert cells[0]['lower_rate'] == 3
    assert cells[-1]['lower_rate'] == cells[-1]['upper_rate'] == 10
    assert cells[-1]['upper_inclusive']
    for row in cells:
        low, high = row['lower_rate'], row['upper_rate']
        assert math.ceil(20 / low) == row['payload_cycles']
        if low < high:
            assert math.ceil(20 / ((low + high) / 2)) == row['payload_cycles']
        assert (math.ceil(20 / high) == row['payload_cycles']) == row['upper_inclusive']
    for left, right in zip(cells, cells[1:]):
        assert left['upper_rate'] == right['lower_rate']
        assert not left['upper_inclusive']
    with pytest.raises(ValueError):
        payload_service_cells(device_hz=10, beat_bytes=2, lower_rate=0, nominal_rate=1, upper_rate=2)


def test_declared_scenarios_realize_every_cell_exactly():
    cells = declared_payload_cells(device_hz=500_000_000)
    assert len(cells) == 1521
    for row in cells:
        service = service_at_rate(row['representative_rate'])
        rate = Fraction(service['clock_hz'] * service['width_bits'], 8) * Fraction(service['protocol_efficiency'])
        assert rate == row['representative_rate']
        assert math.ceil(Fraction(32 * 500_000_000) / rate) == row['payload_cycles']
