"""penguin-perfmodel as the Atlas reference: identity, memory readback, the VMEM bus window, and RTL numerics.

Requires ATLAS_PENGUIN_ROOT, a clean penguin-perfmodel checkout at PENGUIN_PIN built with --features rtl-numerics.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/atlas_mlir/exactness"))
import penguin_model  # noqa: E402
import penguin_runtime  # noqa: E402

pytestmark = pytest.mark.skipif(not os.environ.get("ATLAS_PENGUIN_ROOT"), reason="ATLAS_PENGUIN_ROOT is unset")

EBREAK = 0x00100073


def lui(rd, upper):
    return upper << 12 | rd << 7 | 0x37


def addi(rd, rs1, imm):
    return (imm & 0xFFF) << 20 | rs1 << 15 | rd << 7 | 0x13


def dma(store, rd, rs1, rs2, ch=0):
    return int(store) << 25 | rs2 << 20 | rs1 << 15 | ch << 12 | rd << 7 | 0x7B


def dma_wait(ch=0):
    return 0x0200007F | ch << 12


def words(*items):
    return b"".join(item.to_bytes(4, "little") for item in items)


def test_identity_is_pinned_rtl_atlas():
    identity = penguin_model.penguin_identity()
    assert identity["revision"] == penguin_model.PENGUIN_PIN
    assert (identity["numerics"], identity["hardware"], identity["tile"]) == ("rtl", "atlas", 32)


def test_preload_and_readback_after_halt():
    run = penguin_model.run_program(words(EBREAK), dram=[(0x9000_0000, b"atlas")], vmem=[(0x40, b"vmem")],
                                    dump_dram=[(0x9000_0000, 5)], dump_vmem=[(0x40, 4), (0x44, 4)])
    assert (run.stop, run.halt, run.error) == ("halt", "ebreak", None)
    assert run.dram == [b"atlas"] and run.vmem == [b"vmem", b"\xcd" * 4]
    assert {"DMA0", "Matrix1", "Vector0"} <= set(run.units)


def test_bus_window_routes_to_vmem():
    assert penguin_model.bus_target(0x2000_0000, 1) == ("vmem", 0)
    assert penguin_model.bus_target(0x2017_FFC0, 64) == ("vmem", 0x17_FFC0)
    assert penguin_model.bus_target(0x8000_0000, 64) == ("dram", 0x8000_0000)
    with pytest.raises(ValueError):
        penguin_model.bus_target(0x2017_FFC0, 128)


def test_dma_from_vmem_bus_window_and_back_to_dram():
    """A DMA whose bus address is in [0x2000_0000, 0x2018_0000) is served by VMEM at address - 0x2000_0000."""
    payload = bytes(range(64))
    program = words(lui(1, 0x200C0),            # x1 = 0x200C_0000, VMEM byte 0xC_0000 over the bus
                    addi(2, 0, 0x400),           # x2 = VMEM word address 0x400, byte 0x1000
                    addi(3, 0, 64),              # x3 = 64 bytes
                    dma(False, 2, 1, 3), dma_wait(),
                    lui(4, 0x80000),             # x4 = DRAM 0x8000_0000
                    dma(True, 4, 2, 3), dma_wait(), EBREAK)
    run = penguin_model.run_program(program, vmem=[(0xC_0000, payload)], dump_vmem=[(0x1000, 64)],
                                    dump_dram=[(0x8000_0000, 64)], interlocked=True)
    assert (run.halt, run.error) == ("ebreak", None)
    assert run.vmem == [payload] and run.dram == [payload]
    assert [(row["op"], row["mem"], row["addr"], row["vmem"], row["bytes"]) for row in run.dma] == [
        ("load", "vmem", 0x200C_0000, 0x1000, 64), ("store", "dram", 0x8000_0000, 0x1000, 64)]
    assert run.units["DMA0"]["instructions"] == 2  # dma.load and dma.store; dma.wait waits at issue


def test_real_ddr_store_one_beat_past_window_is_refused():
    base = 0x9000_0000
    window = penguin_runtime.dma_window(base, 64, 64, memory="dram")
    payload = bytes(range(64))
    program = words(lui(1, base >> 12), addi(1, 1, 64), addi(2, 0, 64),
                    dma(True, 1, 0, 2), dma_wait(), EBREAK)
    run = penguin_model.run_program(program, vmem=[(0, payload)], dump_dram=[(base + 64, 64)],
                                    interlocked=True, trace=True)
    assert (run.halt, run.error) == ("ebreak", None)
    assert run.dram == [payload]
    assert penguin_runtime.check_dma_evidence(run) == {"store": 1}
    with pytest.raises(AssertionError, match=r"DMA store leaves published window: 0x90000040\+64"):
        penguin_runtime.check_dma_bounds(run.dma, window, launch=1)


def test_numerics_bridge_matches_rtl_cases():
    import penguin_numerics as pn
    # npu_model PR 84 / penguin rtl-math/tests/golden.rs: inner-product sums that cancel below eight bits normalize.
    a46 = [219, 180, 224, 235, 100, 91, 110, 113, 241, 96, 200, 104, 68, 231, 240, 110, 225, 81, 234, 233, 103, 105,
           100, 222, 236, 229, 241, 109, 236, 97, 84, 104]
    w46 = [93, 191, 104, 220, 112, 105, 219, 198, 236, 75, 95, 233, 222, 234, 236, 109, 105, 217, 91, 108, 233, 110,
           84, 227, 89, 241, 84, 49, 91, 81, 79, 178]
    a47 = [213, 238, 234, 193, 228, 196, 218, 111, 230, 116, 109, 112, 233, 79, 102, 220, 101, 112, 233, 178, 74, 76,
           205, 233, 232, 91, 230, 104, 236, 220, 236, 102]
    w47 = [93, 224, 225, 84, 234, 231, 240, 212, 229, 193, 114, 104, 218, 240, 96, 104, 223, 217, 82, 83, 100, 220,
           232, 106, 233, 227, 232, 225, 76, 234, 221, 235]
    assert pn.matmul("mxu1", np.array([a46]), np.array([w46]).T, np.array([[0xC717]]))[0, 0] == 0xBDC0
    assert pn.matmul("mxu1", np.array([a47]), np.array([w47]).T, np.array([[0xC702]]))[0, 0] == 0x3E00
    assert pn.to_fp8(np.array([0x3F80]), 127)[0] == 0x38
    assert pn.to_fp8(np.array([0x0001]), 127)[0] == 0  # BF16 subnormals flush to zero in the FP8 pack
    assert pn.from_fp8(np.array([0x38], np.uint8), 127)[0] == 0x3F80
