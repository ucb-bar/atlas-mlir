from dataclasses import replace
from fractions import Fraction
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
    del rows['cell-81']
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE


def test_sampled_dominance_with_interior_loss_or_tie_refuses():
    rows = grid()
    # q=81 lies between raw 25 and 50 MHz samples (q=160 and 80).
    for cycles in (101, 100):
        rows['cell-81'][ps.ROLLED] = replace(rows['cell-81'][ps.ROLLED], base=cost(cycles).base)
        result = ps.decide({'lower': rows})
        assert result['selected'] == ps.BASELINE
        assert result['sampled_selection'] == ps.ROLLED


def test_cells_cover_exact_thresholds_and_representatives():
    from atlas_mlir.plan_range import cells
    import math
    rows = cells(500_000_000, 32)
    assert len(rows) == int(rows[0][0].split('-')[1]) - int(rows[-1][0].split('-')[1]) + 1
    for name, low, high, rate in rows:
        q = int(name.split('-')[1])
        assert math.ceil(Fraction(32 * 500_000_000, rate)) == q
        assert low <= rate <= high
    assert rows[-1][1] == rows[-1][2]  # upper endpoint singleton


def test_endpoint_limits_include_host_traffic_and_refuse_bad_bounds():
    rows = grid()
    rows['cell-81'][ps.ROLLED] = replace(rows['cell-81'][ps.ROLLED], link_bytes=1000000)
    assert ps.decide({'lower': rows})['selected'] == ps.BASELINE
    rows = grid()
    rows['cell-81'][ps.ROLLED] = cost(90)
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
    del rows['cell-81']
    assert dict(complete_prices(dict(device=rows), price))['cell-81'] is None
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
    import json
    from atlas_mlir.plan_range import cells
    record = tmp_path / 'cost/device/application-device-cost.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(device_clock_hz=500_000_000, dma_beat_bytes=32)))
    kept = set(ps._cell_records(tmp_path))
    for name, *_ in cells(500_000_000, 32):
        assert f'cost/{name}/application-device-cost.json' in kept
        assert f'cost/{name}.log' in kept
