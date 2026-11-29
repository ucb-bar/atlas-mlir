"""Exact service cells for the integer-edge payload link timing model.

Core/DDR handshakes occur on integer edges. For this backend, the time at which
one payload becomes visible depends only on ceil(payload_cycles). All service
rates in one cell therefore execute the same timing schedule. This certificate
is specific to the declared backend, not to a physical serial protocol.
"""
from fractions import Fraction
from hashlib import sha256
import math
from pathlib import Path


def payload_service_cells(*, device_hz, beat_bytes, lower_rate, nominal_rate, upper_rate):
    for name, value in (("device_hz", device_hz), ("beat_bytes", beat_bytes)):
        if type(value) is not int or value <= 0:
            raise ValueError(name + " must be a positive integer")
    lower, nominal, upper = map(Fraction, (lower_rate, nominal_rate, upper_rate))
    if not 0 < lower <= nominal <= upper:
        raise ValueError("positive ordered service bounds are required")
    numerator = beat_bytes * device_hz
    first, last = math.ceil(numerator / upper), math.ceil(numerator / lower)
    if last - first > 100_000:
        raise ValueError("service range exceeds the exact-cell enumeration budget")
    cells = []
    for ticks in range(last, first - 1, -1):
        low = max(lower, Fraction(numerator, ticks))
        high = min(upper, Fraction(numerator, ticks - 1)) if ticks > 1 else upper
        # A service exactly at a transition belongs to the faster cell. In
        # particular, the declared upper bound may require a singleton cell.
        include_upper = math.ceil(numerator / high) == ticks
        if low < high or low == high and include_upper:
            cells.append(dict(id=str(ticks), lower_rate=low, upper_rate=high,
                              upper_inclusive=include_upper,
                              representative_rate=low, payload_cycles=ticks))
    return tuple(cells)


def declared_payload_cells(*, device_hz, beat_bytes=32):
    from .plan_cost import cost_resources
    link = cost_resources()["link"]
    rates = tuple(Fraction(link["clock_hz"][key] * link["bits_per_link_cycle"], 8)
                  * Fraction(str(link["protocol_efficiency"][key]))
                  for key in ("lower", "nominal", "upper"))
    return payload_service_cells(device_hz=device_hz, beat_bytes=beat_bytes,
        lower_rate=rates[0], nominal_rate=rates[1], upper_rate=rates[2])


def service_at_rate(rate):
    """Choose declared clock/efficiency facts realizing an exact cell rate."""
    from .plan_cost import cost_resources
    link = cost_resources()["link"]
    rate = Fraction(rate)
    efficiency = link["protocol_efficiency"]
    for clock in (link["clock_hz"][key] for key in ("lower", "nominal", "upper")):
        fraction = rate / Fraction(clock * link["bits_per_link_cycle"], 8)
        if Fraction(str(efficiency["lower"])) <= fraction <= Fraction(str(efficiency["upper"])):
            return dict(placement="dma-ddr-serial-tandem", clock_hz=clock,
                        width_bits=link["bits_per_link_cycle"], protocol_efficiency=str(fraction))
    raise ValueError("rate cannot be represented by declared clock/efficiency scenarios")


def certificate():
    from . import link_cost
    return dict(contract="integer-edge payload-service cells v1",
        link_backend_sha256=sha256(Path(link_cost.__file__).read_bytes()).hexdigest(),
        cell_generator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        premise="only ceil(payload service cycles) changes the integer-edge handshakes; no timing CSR control flow",
        scope="declared serial-tandem model, not calibrated physical protocol")
