"""Timing executes emitted words and rejects incomplete work."""
import json
from pathlib import Path
import struct

import pytest

from atlas_mlir_native.program_cost import estimate_program


def test_emitted_program_estimate(tmp_path):
    from npu_model.configs import isa_definition as isa

    inventory = Path(__file__).parents[1] / "docs" / "selected-variant-inventory.json"
    curve = {"measuredChannels": 1, "accessBytes": 32, "frequencyGHz": 0.5,
             "curves": {"100": [[100, 10], [200, 20]], "0": [[100, 10], [200, 20]]}}

    def run(instructions, name, limit=1000, pages=(), link_service=None):
        program = tmp_path / (name + ".bin")
        program.write_bytes(b"".join(struct.pack("<I", insn.to_bytecode()) for insn in instructions))
        return estimate_program(program, inventory, memory_model=curve,
                                trace_path=tmp_path / (name + ".json"), pages=pages, max_cycles=limit,
                                link_service=link_service)

    base = run([isa.ADDI(rd=1, rs1=0, imm=9), isa.ECALL()], "base")
    delayed = run([isa.ADDI(rd=1, rs1=0, imm=9), isa.DELAY(imm=7), isa.ADDI(rd=2, rs1=0, imm=1), isa.ECALL()], "delayed")
    assert delayed.device_cycles > base.device_cycles
    assert base.retired_instructions == 1
    assert base.imem_words == 2
    assert base.dma_commands == base.dma_load_bytes == base.dma_store_bytes == 0
    assert json.loads(json.dumps(base.to_record()))["numerics"] == "rtl"
    with pytest.raises(TimeoutError, match="max_cycles"):
        run([isa.DELAY(imm=40), isa.ADDI(rd=2, rs1=0, imm=1), isa.ECALL()], "timeout", limit=3)
    with pytest.raises(ValueError, match="legal completion"):
        run([isa.ADDI(rd=1, rs1=0, imm=9)], "unterminated")

    # The branch executes the same static transfer twice; count execution, not words.
    dma = run([isa.LUI(rd=1, imm=0x80000), isa.ADDI(rd=2, rs1=0, imm=32),
               isa.ADDI(rd=3, rs1=0, imm=2),
               isa.DMA_LOAD(rd=0, rs1=1, rs2=2, ch=0),
               isa.DMA_WAIT(ch=0), isa.ADDI(rd=3, rs1=3, imm=-1),
               isa.BNE(rs1=3, rs2=0, imm=-6), isa.ADDI(rd=4, rs1=0, imm=0),
               isa.ADDI(rd=5, rs1=1, imm=32), isa.DMA_STORE(rd=5, rs1=0, rs2=2, ch=0),
               isa.DMA_WAIT(ch=0), isa.ECALL()], "dma", pages=((0x80000000, bytes(range(32))),))
    assert dma.dma_commands == 3
    assert dma.dma_load_bytes == 64
    assert dma.dma_store_bytes == 32
    assert dict(dma.unit_busy_cycles)["DMA0"] > 0
    assert len(dma.model_source_sha256) == 5

    transfer = [isa.LUI(rd=1, imm=0x80000), isa.ADDI(rd=2, rs1=0, imm=32),
                isa.DMA_LOAD(rd=0, rs1=1, rs2=2, ch=0), isa.DMA_WAIT(ch=0), isa.ECALL()]
    service = dict(placement="dma-ddr-serial-tandem", clock_hz=10_000_000,
                   width_bits=32, protocol_efficiency="1/2")
    slow = run(transfer, "link-slow", pages=((0x80000000, bytes(range(32))),), link_service=service)
    fast = run(transfer, "link-fast", pages=((0x80000000, bytes(range(32))),),
               link_service={**service, "clock_hz": 50_000_000})
    assert slow.device_cycles > fast.device_cycles
    assert slow.dma_load_bytes == fast.dma_load_bytes == 32
    assert slow.link_service != fast.link_service
    same_cell = [run(transfer, "cell-" + str(index), pages=((0x80000000, bytes(range(32))),),
                     link_service={**service, "clock_hz": 50_000_000,
                                   "protocol_efficiency": efficiency})
                 for index, efficiency in enumerate(("1000/1001", "81/82"))]
    # Both service durations round to 81 core edges, despite different rates.
    assert same_cell[0].device_cycles == same_cell[1].device_cycles

    # DMA captures x2 before a scalar-load response writes x2 at the same edge.
    # The second transfer remains 32 bytes even though x2 is 64 after tick().
    writeback = run([
        isa.LUI(rd=1, imm=0x80000), isa.ADDI(rd=2, rs1=0, imm=32),
        isa.DMA_LOAD(rd=0, rs1=1, rs2=2, ch=0), isa.DMA_WAIT(ch=0),
        isa.LW(rd=2, rs1=0, imm=0),
        isa.ADDI(rd=0, rs1=0, imm=0), isa.ADDI(rd=0, rs1=0, imm=0),
        isa.DMA_LOAD(rd=0, rs1=1, rs2=2, ch=0), isa.DMA_WAIT(ch=0), isa.ECALL(),
    ], "dma-size-writeback", pages=((0x80000000, struct.pack("<I", 64) + bytes(28)),))
    assert writeback.dma_commands == 2 and writeback.dma_load_bytes == 64

    with pytest.raises(ValueError, match="work in flight"):
        run([isa.LUI(rd=1, imm=0x80000), isa.ADDI(rd=2, rs1=0, imm=32),
             isa.DMA_LOAD(rd=0, rs1=1, rs2=2, ch=0), isa.ECALL()], "pending",
            pages=((0x80000000, bytes(range(32))),))
    for frequency in [float("nan"), float("inf"), 0, True]:
        with pytest.raises(ValueError, match="frequencyGHz"):
            estimate_program("unused", "unused", memory_model={**curve, "frequencyGHz": frequency},
                             trace_path=tmp_path / "unused.json", pages=(), max_cycles=10)


def test_fixed_onchip_timing_maps_bound_window_below_ddr(tmp_path):
    from npu_model.configs import isa_definition as isa

    base = 0x200c0000
    inventory = Path(__file__).parents[1] / "docs/selected-variant-inventory.json"
    program = tmp_path / "onchip.bin"
    instructions = (isa.LUI(rd=1, imm=base >> 12), isa.ADDI(rd=2, rs1=0, imm=32),
                    isa.DMA_LOAD(rd=0, rs1=1, rs2=2, ch=0), isa.DMA_WAIT(ch=0), isa.ECALL())
    program.write_bytes(b"".join(struct.pack("<I", insn.to_bytecode()) for insn in instructions))
    timing = estimate_program(program, inventory, memory_model={"frequencyGHz": 0.1, "fixed_latency_cycles": 16},
                              trace_path=tmp_path / "onchip.json", pages=((base, bytes(range(32))),), max_cycles=1000)
    assert timing.device_clock_hz == 100_000_000
    assert timing.dma_load_bytes == 32 and timing.dma_commands == 1
