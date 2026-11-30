"""Explicit payload-service composition for emitted-program experiments.

This is an assumed serial tandem after the DDR response, not a calibration of
Puffin's protocol. Callers must establish that the candidate's DMA path crosses
this resource. Payload bytes are charged once, within execution, never added to
elapsed time a second time. Protocol efficiency folds overhead into service.
"""
from fractions import Fraction


class PayloadLinkBackend:
    def __init__(self, backend, *, device_hz, link_hz, width_bits, efficiency, beat_bytes):
        for value in (device_hz, link_hz, width_bits, beat_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("link clocks, width and beat size must be positive integers")
        efficiency = Fraction(str(efficiency))
        if not 0 < efficiency <= 1:
            raise ValueError("finite link timing requires protocol efficiency in (0, 1]")
        self.backend = backend
        self.service_cycles = Fraction(beat_bytes * 8 * device_hz, link_hz * width_bits) / efficiency
        # Every response start/pop time is an integer core edge. Thus only
        # ceil(service_cycles) affects visibility and feedback into DDR/core.
        # link_range enumerates these exact cells for continuum comparison.
        self.reset()

    def reset(self):
        self.backend.reset()
        self._presented = None
        self._ready = None
        self._available = Fraction(0)
        self._port_cycles = Fraction(0)

    @property
    def port_cycles(self):
        return float(self._port_cycles)

    @property
    def outstanding(self):
        return self.backend.outstanding

    def can_accept(self, cycle):
        return self.backend.can_accept(cycle)

    def issue(self, request):
        self.backend.issue(request)

    def response(self, cycle):
        if self._presented is None:
            request = self.backend.response(cycle)
            if request is None:
                return None
            self._presented = request
            self._ready = max(Fraction(cycle), self._available) + self.service_cycles
        if cycle >= self._ready:
            return self._presented
        return None

    def pop_response(self, cycle):
        if self.response(cycle) is None:
            raise RuntimeError("link response popped before payload service completed")
        self.backend.pop_response(cycle)
        self._available = Fraction(cycle)
        self._port_cycles += self.service_cycles
        self._ready = self._presented = None
