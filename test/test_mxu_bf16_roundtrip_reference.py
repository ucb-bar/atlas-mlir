"""Reference-model proof that BF16 accumulator pop/reload preserves every bit, on penguin-perfmodel.

Ported from npu_model (ArchState.write_acc_bf16, VMATPOP_BF16_ACC, VMATPUSH_ACC_BF16, read_acc_bf16). penguin-perfmodel
exposes no accumulator dump, so each program loads a 32x32 BF16 tile from VMEM into a register pair, pushes it into
accumulator 0, pops it to a pair, pushes that into accumulator 1, pops it to another pair, and stores both pairs. Both
stores must equal the loaded tile, so every pattern survives two pop/reload round trips on each unit. Encodings follow
penguin-perfmodel src/isa/instructions.rs (VLS opcode 0x07; VR opcode 0x77; vload/vstore imm counts 128 bytes).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/atlas_mlir/exactness"))
import penguin_model  # noqa: E402

EBREAK = 0x00100073
# (vmatpush.acc.bf16, vmatpop.bf16.acc) funct7 per unit.
UNITS = {"mxu0": (0b0000100, 0b0001000), "mxu1": (0b0000101, 0b0001001)}


def vls(funct2, vd, imm, rs1=0):
    return (imm & 0xFFF) << 20 | rs1 << 15 | funct2 << 13 | vd << 7 | 0x07


def vload(vd, imm):
    return vls(0, vd, imm)


def vstore(vd, imm):
    return vls(1, vd, imm)


def vr(funct7, vd=0, vs1=0, vs2=0):
    return funct7 << 25 | vs2 << 19 | vs1 << 13 | vd << 7 | 0x77


def round_trip_program(push, pop):
    words = (vload(0, 0), vload(1, 8),            # m0:m1 = VMEM bytes 0..2047
             vr(push, vd=0, vs1=0),               # acc0 = m0:m1
             vr(pop, vd=2, vs2=0),                # m2:m3 = acc0
             vr(push, vd=1, vs1=2),               # acc1 = m2:m3
             vr(pop, vd=4, vs2=1),                # m4:m5 = acc1
             vstore(2, 32), vstore(3, 40),        # VMEM bytes 4096..6143
             vstore(4, 64), vstore(5, 72),        # VMEM bytes 8192..10239
             EBREAK)
    return b"".join(word.to_bytes(4, "little") for word in words)


@unittest.skipUnless(os.environ.get("ATLAS_PENGUIN_ROOT"), "ATLAS_PENGUIN_ROOT is unset")
class BF16AccumulatorRoundTripReferenceTest(unittest.TestCase):
    def test_all_65536_bf16_patterns_on_both_units(self):
        self.assertEqual(penguin_model.penguin_identity()["numerics"], "rtl")
        for unit, (push, pop) in UNITS.items():
            program = round_trip_program(push, pop)
            for offset in range(0, 65536, 1024):
                with self.subTest(unit=unit, first_pattern=offset):
                    expected = np.arange(offset, offset + 1024, dtype=np.uint16).tobytes()
                    run = penguin_model.run_program(program, vmem=[(0, expected)],
                                                    dump_vmem=[(4096, 2048), (8192, 2048)], interlocked=True)
                    self.assertTrue(run.halted, f"{run.stop} {run.halt} {run.error}")
                    # Byte comparison also checks signed zero, subnormals,
                    # infinities, and every signaling/quiet NaN payload.
                    self.assertEqual(run.vmem, [expected, expected])


if __name__ == "__main__":
    unittest.main()
