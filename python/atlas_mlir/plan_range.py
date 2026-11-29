"""Exhaustive service cells of the authenticated integer-edge payload backend.

The device schedule is constant when ceil(beat_bytes * device_hz / rate)
is constant. Compare the host term at both cell limits, including open limits.
No monotonicity across cells is assumed. This is a model proof, not a protocol
calibration. Fractional port utilization is diagnostic, never schedule state.
"""
from dataclasses import replace
from fractions import Fraction
import math


def cells(device_hz, beat_bytes):
    from atlas_mlir_native.plan_cost import cost_resources
    from .plan_selection import POINTS_MHZ

    link = cost_resources()['link']
    width = link['bits_per_link_cycle']
    rates = [Fraction(link['clock_hz'][k] * width, 8) * Fraction(str(link['protocol_efficiency'][k]))
             for k in ('lower', 'nominal', 'upper')]
    # The selector's required 10 to 200 MHz proof envelope is a policy
    # obligation, not a claim that a carrier has a calibrated 200 MHz link.
    rates += [Fraction(mhz * 1_000_000 * width, 8) for mhz in (*POINTS_MHZ, 10, 200)]
    lower, upper = min(rates), max(rates)
    if type(beat_bytes) is not int or beat_bytes <= 0:
        raise ValueError('missing DMA beat geometry')
    numerator = beat_bytes * device_hz
    first, last = math.ceil(numerator / upper), math.ceil(numerator / lower)
    if last - first > 100_000:
        raise ValueError('service cell enumeration budget exceeded')
    result = []
    for ticks in range(last, first - 1, -1):
        low = max(lower, Fraction(numerator, ticks))
        high = min(upper, Fraction(numerator, ticks - 1)) if ticks > 1 else upper
        rate = math.ceil(low)
        if rate > high or math.ceil(Fraction(numerator, rate)) != ticks:
            raise ValueError('service cell has no whole-byte representative')
        # Widen only the host service interval to integral bounds supported by
        # the shared comparator. This is conservative even at open limits.
        result.append((f'cell-{ticks}', math.floor(low), math.ceil(high), rate))
    return tuple(result)


def service(rate):
    from atlas_mlir_native.plan_cost import cost_resources
    width = cost_resources()['link']['bits_per_link_cycle']
    clock = math.ceil(Fraction(rate * 8, width))
    return str(clock), str(Fraction(rate * 8, clock * width))


def complete_prices(measured, price):
    """Price each required cell using a measured representative in that cell."""
    device = measured['device']['device']
    if 'dma_beat_bytes' not in device:
        return
    device_hz, beat_bytes = device['device_clock_hz'], device['dma_beat_bytes']
    if type(beat_bytes) is not int or beat_bytes <= 0:
        raise ValueError('missing DMA beat geometry')
    numerator = beat_bytes * device_hz
    by_ticks = {}
    for name, device in measured['device'].items():
        if name == 'device':
            continue
        if (device.get('dma_beat_bytes') != beat_bytes or device['device_clock_hz'] != device_hz):
            raise ValueError('cell clock or DMA geometry changed')
        services = {tuple(map(tuple, launch['link_service'])) for launch in device['launches']}
        if len(services) != 1:
            raise ValueError('inconsistent cell services')
        declared = dict(services.pop())
        rate = (Fraction(int(declared['clock_hz']) * int(declared['width_bits']), 8)
                * Fraction(declared['protocol_efficiency']))
        by_ticks[math.ceil(numerator / rate)] = name
    for name, low, high, rate in cells(device_hz, beat_bytes):
        source = by_ticks.get(int(name.split('-')[1]))
        value = None if source is None else price(source)
        yield name, None if value is None else replace(value,
            base=replace(value.base, provenance=(*value.base.provenance, f'payload-beat-bytes={beat_bytes}')),
            service_bytes_per_second=(low, low, high),
            provenance=(*value.provenance, 'Integer-edge constant device schedule; host interval rounded outward'))


def prove(prices, roster):
    from merlin.compiler.planning.complete_plan_cost import compare_complete_plan_costs
    from .plan_selection import BASELINE, _strict
    reports, winners = {}, set()
    for observation, scenarios in prices.items():
        reference = scenarios.get('device', {}).get(BASELINE)
        if reference is None or not hasattr(reference, 'base'):
            return None, reports
        cell_rows = [row for name, row in scenarios.items() if name.startswith('cell-')]
        if not cell_rows:
            return None, reports
        beats = {entry for row in cell_rows for value in row.values() if value is not None
                 for entry in value.base.provenance if entry.startswith('payload-beat-bytes=')}
        if len(beats) != 1:
            return None, reports
        beat_bytes = int(next(iter(beats)).split('=')[1])
        for name, low, high, rate in cells(reference.base.device_clock_hz, beat_bytes):
            row = scenarios.get(name, {})
            if any(row.get(i) is None or row[i].service_bytes_per_second != (low, low, high) for i in roster):
                return None, reports
            decision = compare_complete_plan_costs(tuple((i, row[i]) for i in roster))
            winner = decision['selected_identity'] if decision['status'] == 'dominant' and _strict(decision) else None
            winners.add(winner)
            reports[f'{observation}/{name}'] = dict(status=decision['status'], selected=winner)
    return (next(iter(winners)) if len(winners) == 1 else None), reports
