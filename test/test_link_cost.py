"""A declared payload resource must change execution, not just result labels."""
from fractions import Fraction
import pytest
from atlas_mlir_native.link_cost import PayloadLinkBackend


def test_payload_link_backpressure():
    class ReadyMemory:
        def reset(self): self.pending = []
        def can_accept(self, cycle): return len(self.pending) < 2
        def issue(self, request): self.pending.append(request)
        def response(self, cycle): return self.pending[0] if self.pending else None
        def pop_response(self, cycle): self.pending.pop(0)
        @property
        def outstanding(self): return len(self.pending)

    def elapsed(clock, efficiency):
        backend = PayloadLinkBackend(ReadyMemory(), device_hz=500_000_000,
                                     link_hz=clock, width_bits=32,
                                     efficiency=efficiency, beat_bytes=32)
        backend.issue("first")
        backend.issue("second")
        assert not backend.can_accept(0)
        assert backend.response(0) is None
        cycle = 0
        for expected in ("first", "second"):
            while backend.response(cycle) is None: cycle += 1
            assert backend.response(cycle) == expected
            assert backend.response(cycle) == expected
            backend.pop_response(cycle)
        assert backend.outstanding == 0
        assert backend.port_cycles == cycle
        backend.reset()
        assert backend.port_cycles == 0
        return cycle

    assert elapsed(10_000_000, 1) == 800
    assert elapsed(50_000_000, 1) == 160
    assert elapsed(50_000_000, Fraction(1, 2)) == 320
    for bad in (0, -1, 2):
        with pytest.raises(ValueError, match="efficiency"):
            elapsed(50_000_000, bad)
