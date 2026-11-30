from dataclasses import replace
from fractions import Fraction
import json
import pytest
from atlas_mlir import plan_selection as ps
from merlin.compiler.planning.complete_plan_cost import CompletePlanCost, CompletePlanCostRange


def cost(cycles):
    return CompletePlanCostRange(CompletePlanCost(cycles, 0, 500_000_000, 500_000_000,
        'target', 'model', ('synthetic', 'payload-beat-bytes=32')), 0, (1, 1, 1), 'link', ('synthetic',))


def grid():
    from atlas_mlir.plan_range import cells
    rows = {name: {ps.BASELINE: cost(100), ps.ROLLED: cost(90)} for name in ps.SCENARIOS}
    for name, low, high, rate in cells(500_000_000, 32):
        rows[name] = {i: replace(c, service_bytes_per_second=(low, low, high))
                      for i, c in rows['device'].items()}
    return rows


def test_complete_cells_allow_selection_and_missing_cell_refuses():
    rows = grid()
    assert ps.decide({'lower': rows})['selected'] == ps.ROLLED
    del rows['cell-80']
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE


def test_sampled_dominance_with_interior_loss_or_tie_refuses():
    rows = grid()
    # A loss or tie anywhere inside a required point cell refuses.
    for cycles in (101, 100):
        rows['cell-80'][ps.ROLLED] = replace(rows['cell-80'][ps.ROLLED], base=cost(cycles).base)
        result = ps.decide({'lower': rows})
        assert result['selected'] == ps.BASELINE
        assert result['sampled_selection'] == ps.ROLLED


def test_cells_cover_exact_thresholds_and_representatives():
    from atlas_mlir.plan_range import cells
    import math
    rows = cells(500_000_000, 32)
    assert [name for name, *_ in rows] == ['cell-160', 'cell-80', 'cell-40', 'cell-20']
    for name, low, high, rate in rows:
        q = int(name.split('-')[1])
        assert math.ceil(Fraction(32 * 500_000_000, rate)) == q
        assert low <= rate <= high
    assert all(low < high for _, low, high, _ in rows)  # retain each cell's interior


@pytest.fixture
def target_clocks(tmp_path, monkeypatch):
    from atlas_mlir_native import plan_cost

    declaration = tmp_path / plan_cost._DECLARATION.name
    document = json.loads(plan_cost._DECLARATION.read_text())
    serial_tl = next(clock for clock in document['clocks'] if clock['id'] == 'serial_tl')
    monkeypatch.setattr(plan_cost, '_DECLARATION', declaration)
    return document, serial_tl, declaration


def test_cells_follow_the_target_operating_points(target_clocks):
    from atlas_mlir.plan_range import cells

    document, serial_tl, declaration = target_clocks
    serial_tl['operating_points_hz'] = [50_000_000, 200_000_000]
    declaration.write_text(json.dumps(document))
    assert [name for name, *_ in cells(500_000_000, 32)] == [
        'cell-320', 'cell-160', 'cell-80', 'cell-40', 'cell-20',
    ]
    result = ps.decide({'lower': grid()})
    assert result['selected'] == ps.ROLLED
    assert '50 and 200 MHz' in result['reason']


def test_cells_refuse_missing_operating_points(target_clocks):
    from atlas_mlir.plan_range import cells

    document, serial_tl, declaration = target_clocks
    declaration.write_text(json.dumps(document))
    rows = grid()
    serial_tl.pop('operating_points_hz', None)
    declaration.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='operating_points_hz'):
        cells(500_000_000, 32)
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE


def test_endpoint_limits_include_host_traffic_and_refuse_bad_bounds():
    rows = grid()
    rows['cell-80'][ps.ROLLED] = replace(rows['cell-80'][ps.ROLLED], link_bytes=1000000)
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE
    rows = grid()
    rows['cell-80'][ps.ROLLED] = cost(90)
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE


def test_cell_prices_reuse_points_and_missing_measurement_is_unknown():
    from atlas_mlir.plan_range import cells, complete_prices, service
    rows = {'device': dict(device_clock_hz=500_000_000, dma_beat_bytes=32)}
    expected = cells(500_000_000, 32)
    for name, low, high, rate in expected:
        clock, efficiency = service(rate)
        rows[name] = dict(device_clock_hz=500_000_000, dma_beat_bytes=32,
            launches=[dict(link_service=(('clock_hz', clock), ('width_bits', '32'),
                                        ('protocol_efficiency', efficiency)))])
    # A differently named old sample covers the same schedule and needs no rerun.
    rows['link-50'] = rows.pop('cell-80')
    called = []
    def price(name):
        called.append(name)
        return cost(90)
    result = dict(complete_prices(dict(device=rows), price))
    assert len(result) == len(expected) and result['cell-80'] is not None
    assert 'link-50' in called
    del rows['cell-40']
    assert dict(complete_prices(dict(device=rows), price))['cell-40'] is None
    rows['link-50']['dma_beat_bytes'] = 64
    with pytest.raises(ValueError, match='geometry'):
        dict(complete_prices(dict(device=rows), price))


def test_fractional_service_same_cell_preserves_feedback_and_blocked_pop():
    from atlas_mlir_native.link_cost import PayloadLinkBackend
    class Memory:
        def reset(self): self.pending = []; self.events = []
        def can_accept(self, cycle): return len(self.pending) < 2
        def issue(self, request): self.pending.append(request)
        def response(self, cycle): return self.pending[0] if self.pending else None
        def pop_response(self, cycle): self.events.append(cycle); self.pending.pop(0)
        @property
        def outstanding(self): return len(self.pending)
    def trace(efficiency):
        backend = PayloadLinkBackend(Memory(), device_hz=10, link_hz=10,
                                     width_bits=8, efficiency=efficiency, beat_bytes=2)
        events = []
        for edge in range(40):
            if backend.can_accept(edge): backend.issue(edge)
            value = backend.response(edge)
            events.append((edge, value, backend.can_accept(edge)))
            if value is not None and edge % 3 == 0: backend.pop_response(edge)
        return events, backend.backend.events
    # Service 2.1 and 3 are in the same q=3 cell; 2 is in q=2.
    assert trace(Fraction(20, 21)) == trace(Fraction(2, 3))
    assert trace(1) != trace(Fraction(2, 3))


def test_retained_evidence_names_every_extra_cell(tmp_path):
    from atlas_mlir.plan_range import cells
    record = tmp_path / 'cost/device/application-device-cost.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(device_clock_hz=500_000_000, dma_beat_bytes=32)))
    kept = set(ps._cell_records(tmp_path))
    for name, *_ in cells(500_000_000, 32):
        assert f'cost/{name}/application-device-cost.json' in kept
        assert f'cost/{name}.log' in kept


@pytest.mark.parametrize('cell', ['cell-40', 'cell-20'])
def test_loss_at_either_declared_clock_refuses(cell):
    rows = grid()
    rows[cell][ps.ROLLED] = replace(rows[cell][ps.ROLLED], base=cost(101).base)
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE


def test_low_clock_sample_winner_losing_at_100_refuses():
    rows = grid()
    rows['link-100'][ps.ROLLED] = cost(101)
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE


def test_only_declared_point_cells_are_required():
    rows = grid()
    rows = {name: row for name, row in rows.items()
            if not name.startswith('cell-') or name in ('cell-160', 'cell-80', 'cell-40', 'cell-20')}
    result = ps.decide({'lower': rows})
    assert result['selected'] == ps.ROLLED
    assert result['reason'] == ('modeled complete-plan dominance at 100 and 200 MHz serial-link clocks '
                                'and declared efficiency corners; no claim at other clocks or for physical performance')


@pytest.mark.parametrize('cell', ['cell-160', 'cell-80', 'cell-40', 'cell-20'])
def test_point_win_with_loss_inside_its_service_cell_refuses(cell):
    from merlin.compiler.planning.complete_plan_cost import compare_complete_plan_costs
    rows = grid()
    baseline, candidate = rows[cell][ps.BASELINE], rows[cell][ps.ROLLED]
    low, _, high = baseline.service_bytes_per_second
    # Candidate saves host bytes but loses device cycles: it wins at the
    # declared point (low) and loses toward the faster end of that same cell.
    cycles = 100 + int(500_000_000 * 1_000_000 * (Fraction(1, low) + Fraction(1, high)) / 2)
    rows[cell] = {ps.BASELINE: replace(baseline, link_bytes=1_000_000),
                  ps.ROLLED: replace(candidate, base=cost(cycles).base)}
    point = tuple((i, replace(c, service_bytes_per_second=(low, low, low))) for i, c in rows[cell].items())
    assert compare_complete_plan_costs(point)['selected_identity'] == ps.ROLLED
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE
