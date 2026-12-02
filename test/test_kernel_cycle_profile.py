"""In-program cycle snapshots in the registered Atlas compiler pipeline."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import struct
import unittest

import torch

from npu_model.configs import isa_definition as isa
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.hardware import Core
from npu_model.logging import Logger, LoggerConfig
from npu_model.software.program import InstantiableProgram

from test_resident_vmem_boundary import source
from test_virtual_lowering import BIN, EXAMPLES, ROOT, run
from tools.check_program_decode import decode_binary
from tools.model_instructions import model_instruction


class KernelCycleProfileTest(unittest.TestCase):
    def compile_image(self, profile: bool) -> tuple[str, bytes]:
        option = "--atlas-compile=profile-kernel-cycles=true" if profile else "--atlas-compile"
        compiled = run("atlas-opt", source(), option)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        emitted = run("atlas-emit", compiled.stdout)
        self.assertEqual(emitted.returncode, 0, emitted.stderr)
        image = b"".join(struct.pack("<I", int(word, 16)) for word in emitted.stdout.splitlines())
        return compiled.stdout, image

    def execute(self, image: bytes, seed: int) -> dict:
        inventory = json.loads((ROOT / "docs/selected-variant-inventory.json").read_text())
        instructions = [
            model_instruction(row, inventory, isa)
            for row in decode_binary(inventory, image)["instructions"]
        ]
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        torch.set_num_threads(1)
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        one = torch.full((1024,), 0x38, dtype=torch.uint8)
        core.arch_state.write_vmem(135168 * 4, 0, one)
        core.arch_state.write_vmem(135424 * 4, 0, one)
        core.arch_state.write_vmem(135680 * 4, 0, torch.full((2048,), 0xA5, dtype=torch.uint8))
        core.arch_state.halted = False
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 10000:
            core.tick()
        self.assertTrue(core.is_finished(), "profiled kernel did not halt")
        self.assertFalse(any(unit.has_in_flight for unit in core.exus))
        core.stop()
        return {
            "vmem": core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes(),
            "cycles": core.cycle_count - start,
            "instret": core.arch_state.read_csrf(0xC01),
            "complete": core.arch_state.read_csrf(0xC10),
            "profile": core.arch_state.read_csrf(0xC11),
            "dma_busy": next(unit.busy_cycles for unit in core.exus
                             if type(unit).__name__ == "DmaExecutionUnit"),
        }

    def test_profiled_resident_kernel_matches_unprofiled_full_vmem(self) -> None:
        normal_ir, normal = self.compile_image(False)
        profiled_ir, profiled = self.compile_image(True)
        self.assertNotIn("atlas.kernel_cycle_profile", normal_ir)
        self.assertIn('atlas.kernel_cycle_profile = "dbg1-c00-delta32-v1"', profiled_ir)
        self.assertLess(len(profiled), 65536)
        self.assertEqual(len(profiled), len(normal) + 24)
        for seed in (317, 719):
            with self.subTest(seed=seed):
                plain = self.execute(normal, seed)
                measured = self.execute(profiled, seed)
                self.assertEqual(measured["vmem"], plain["vmem"])
                expected = struct.pack("<I", 0x42004200) * 512
                self.assertEqual(measured["vmem"][135680 * 4:135680 * 4 + 2048], expected)
                self.assertEqual((plain["dma_busy"], measured["dma_busy"]), (0, 0))
                self.assertEqual((plain["complete"], measured["complete"]), (1, 1))
                self.assertEqual(measured["instret"], plain["instret"] + 6)
                self.assertGreater(measured["profile"], 0)
                self.assertLessEqual(measured["profile"], measured["cycles"])
                self.assertGreaterEqual(measured["profile"], measured["cycles"] - 16)

    def test_profiled_generated_branch_and_loop_still_encode(self) -> None:
        for name in ("virtual_bf16_dynamic_branch_program.mlir", "virtual_k_loop.mlir"):
            with self.subTest(name=name):
                compiled = run("atlas-opt", (EXAMPLES / name).read_text(),
                               "--atlas-compile=profile-kernel-cycles=true")
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
                verified = run("atlas-emit", compiled.stdout, "--program-json")
                self.assertEqual(verified.returncode, 0, verified.stderr)
                ops = [row["operation"] for row in json.loads(verified.stdout)["instructions"]]
                self.assertIn("atlas.branch", ops)
                self.assertEqual(ops.count("atlas.trap"), 1)
                self.assertEqual(compiled.stdout.count("atlas.kernel_cycle_profile,"), 6)


if __name__ == "__main__":
    unittest.main()
