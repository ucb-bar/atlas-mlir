"""Launch budgets follow completed functional work and declared memory service."""
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas_mlir import plan_timing


def test_slow_link_launch_is_measured(tmp_path, monkeypatch):
    from atlas_mlir_native import program_cost
    from atlas_mlir.exactness import model_runtime
    dump = tmp_path / 'dump'
    launch = dump / 'launch-00000'
    launch.mkdir(parents=True)
    (launch / 'input.pages').write_bytes(b'')
    (launch / 'launch.json').write_text(json.dumps(dict(
        fill=0, prefix_bytes=32, runs=[], base=0x80000000,
        input_sha256=sha256(bytes(32)).hexdigest(), inventory='unused', inventory_sha256='inventory')))
    (dump / 'application-launches.json').write_text(json.dumps(dict(
        starts=1, launches=[{}], execution_launches=[dict(instructions=100000)],
        imem_words_written=10, host_transfer_bytes=32, candidate_identity={})))
    curve = tmp_path / 'curve.json'
    curve.write_text(json.dumps(dict(frequencyGHz=.5, curves={'100': [[100, 10], [200, 20]]})))
    seen = []
    elapsed = 160_000_001

    def estimate(*args, max_cycles, max_instructions=None, **kwargs):
        # A deterministic timing stand-in keeps this regression fast; a real
        # 128M-edge simulation belongs in the deployment gates.
        cycles = elapsed
        if max_cycles < cycles:
            raise TimeoutError('device estimate exceeded max_cycles')
        assert max_instructions == 100000
        seen.append(max_cycles)
        return SimpleNamespace(inventory_sha256='inventory', device_clock_hz=500000000,
            device_cycles=cycles, dma_load_bytes=32, dma_store_bytes=0,
            to_record=lambda: dict(device_cycles=cycles))

    monkeypatch.setattr(program_cost, 'estimate_program', estimate)
    monkeypatch.setattr(model_runtime, 'authenticate_model', lambda root: None)
    plan_timing.time(Path(__file__).parents[1], tmp_path, dump, tmp_path / 'baseline', curve, 10000000, '1/2', 32)
    elapsed = 128_000_001
    plan_timing.time(Path(__file__).parents[1], tmp_path, dump, tmp_path / 'timed', curve, 10000000, '1/2', 32)
    result = json.loads((tmp_path / 'timed/application-device-cost.json').read_text())
    assert result['device_cycles'] == 128_000_001
    assert len(seen) == 2
    from atlas_mlir import plan_selection as selection
    from merlin.compiler.planning.complete_plan_cost import CompletePlanCost
    baseline = json.loads((tmp_path / 'baseline/application-device-cost.json').read_text())
    def price(row):
        return CompletePlanCost(row['device_cycles'], 0, row['device_clock_hz'], 1,
                                'target', 'model', ('test timing',))
    alternative = selection.ALTERNATIVES[0]
    prices = {scenario: {selection.BASELINE: price(baseline), alternative: price(result)}
              for scenario in selection.SCENARIOS}
    decision = selection.decide({'carrier': prices}, roster=(selection.BASELINE, alternative))
    assert decision['sampled_selection'] == alternative
    assert decision['selected'] == selection.BASELINE  # preserve the tandem interval rule



def test_runaway_stops_at_replayed_instruction_count(tmp_path):
    import struct
    from npu_model.configs import isa_definition as isa
    from atlas_mlir_native.program_cost import estimate_program
    program = tmp_path / 'loop.bin'
    program.write_bytes(b''.join(struct.pack('<I', insn.to_bytecode()) for insn in
                                [isa.JAL(rd=0, imm=0), isa.ADDI(rd=0, rs1=0, imm=0)]))
    with pytest.raises(TimeoutError, match='instruction'):
        estimate_program(program, Path(__file__).parents[1] / 'docs/selected-variant-inventory.json',
                         memory_model=dict(frequencyGHz=.5, fixed_latency_cycles=16),
                         trace_path=tmp_path / 'trace.json', pages=((0x20000000, bytes(32)),),
                         max_cycles=100000, max_instructions=10)


@pytest.mark.parametrize('link_hz', [None, 10_000_000, 200_000_000])
def test_derived_budget_finishes_real_dma(tmp_path, link_hz):
    import struct
    from npu_model.configs import isa_definition as isa
    from atlas_mlir_native.program_cost import estimate_program, launch_cycle_bound
    instructions = [isa.LUI(rd=1, imm=0x80000), isa.ADDI(rd=2, rs1=0, imm=32),
                    isa.DMA_LOAD(rd=0, rs1=1, rs2=2, ch=0), isa.DMA_WAIT(ch=0),
                    isa.DELAY(imm=4095), isa.ADDI(rd=0, rs1=0, imm=0), isa.ECALL()]
    binary = tmp_path / 'dma.bin'
    binary.write_bytes(b''.join(struct.pack('<I', i.to_bytecode()) for i in instructions))
    curve = dict(frequencyGHz=.5, curves={'100': [[100, 10], [200, 20]], '0': [[10, 30], [20, 40]]})
    service = None if link_hz is None else dict(placement='dma-ddr-serial-tandem', clock_hz=link_hz,
                                               width_bits=32, protocol_efficiency='1/2')
    bound = launch_cycle_bound(len(instructions), curve, service)
    row = estimate_program(binary, Path(__file__).parents[1] / 'docs/selected-variant-inventory.json',
                           memory_model=curve, trace_path=tmp_path / 'trace.json',
                           pages=((0x80000000, bytes(32)),), max_cycles=bound,
                           max_instructions=len(instructions), link_service=service)
    assert 4095 < row.device_cycles < bound
    assert row.dma_load_bytes == 32
