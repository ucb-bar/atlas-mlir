"""Cost actual repeated publications with their distinct bound inputs."""
from hashlib import sha256
from pathlib import Path
from fractions import Fraction
import pytest
from atlas_mlir_native import application_cost
from atlas_mlir_native.program_cost import ProgramEstimate


def test_publication_replay_costs_each_launch(tmp_path, monkeypatch):
    binary = b'\x73\0\0\0'
    digest = sha256(binary).hexdigest()
    snapshots = []

    def estimate(program, inventory, **kwargs):
        assert Path(program).read_bytes() == binary
        snapshots.append(kwargs['pages'])
        return ProgramEstimate(digest, 'inventory', 'curve', 'input', 100, (),
                               7, 1, 1, (), 32, 0, 1)
    monkeypatch.setattr(application_cost, 'estimate_program', estimate)

    class Runtime:
        def __init__(self, atlas_root):
            self.memory = bytearray(b'one')
            self.base = 128
            self.images = {digest: (binary, {})}
            self.imem = {0: int.from_bytes(binary, 'little')}
            self.running = False
            self.starts = 0
            self.errors = []
            self.transfers = [{'bytes': 3}]
        def write(self, context, address, word):
            if address == 0x40018:
                self.starts += 1
                self.memory[:] = b'two'

    def replay(runtime_type):
        runtime = runtime_type(tmp_path)
        runtime.write(None, 0x20000, 0)
        runtime.write(None, 0x40018, 1)
        runtime.write(None, 0x40018, 1)
        return runtime

    record = application_cost.estimate_compiled_application(tmp_path / 'cost', replay=replay,
                runtime_type=Runtime, memory_model={}, max_cycles=100)
    assert snapshots == [((128, b'one'),), ((128, b'two'),)]
    assert record['starts'] == 2 and record['device_cycles'] == 14
    assert record['dma_load_bytes'] == 64 and record['imem_words_written'] == 1
    assert application_cost.complete_seconds(record, host_instructions=10, host_cpi=2,
                                             host_clock_hz=100) == Fraction(34, 100)
    with pytest.raises(ValueError, match='CPI'):
        application_cost.complete_seconds(record, host_instructions=10, host_cpi=None, host_clock_hz=100)


def test_resident_starts_are_costed_from_their_published_images(tmp_path, monkeypatch):
    # With resident images IMEM holds an entry jump and several bodies, so each start names its image in the schedule.
    images = {sha256(raw).hexdigest(): (raw, {}) for raw in (b'\x73\0\0\0', b'\x13\0\0\0\x73\0\0\0')}
    timed = []

    def estimate(program, inventory, **kwargs):
        timed.append(Path(program).read_bytes())
        return ProgramEstimate('d', 'inventory', 'curve', 'input', 100, (), 5, 1, 1, (), 0, 0, 1)
    monkeypatch.setattr(application_cost, 'estimate_program', estimate)
    order = [*images, next(iter(images))]

    class Runtime:
        def __init__(self, atlas_root):
            self.memory, self.base, self.images, self.imem = bytearray(b'x'), 0, images, {}
            self.residency = dict(starts=[(digest, 4) for digest in order])
            self.running, self.starts, self.errors, self.transfers = False, 0, [], []
        def write(self, context, address, word):
            if address == 0x40018:
                self.starts += 1

    def replay(runtime_type):
        runtime = runtime_type(tmp_path)
        for _ in order:
            runtime.write(None, 0x20004, 0)
            runtime.write(None, 0x40018, 1)
        return runtime

    record = application_cost.estimate_compiled_application(tmp_path / 'cost', replay=replay,
                runtime_type=Runtime, memory_model={}, max_cycles=100)
    assert timed == [images[digest][0] for digest in order]
    assert record['starts'] == 3 and record['device_cycles'] == 15 and record['imem_words_written'] == 3
