"""Fail-closed resident VMEM slots through the registered virtual compiler."""

from __future__ import annotations

import json
import re
import unittest

from test_virtual_lowering import BIN, run


def source() -> str:
    return """module {
  func.func @resident() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %out_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %a = "atlas.virtual_restore"(%s0, %a_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s2, %w = "atlas.virtual_restore"(%s1, %w_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %weight = "atlas.virtual_mxu_load_weight"(%s2, %w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc = "atlas.virtual_mxu_reset"(%s3, %a, %weight) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %y = "atlas.virtual_mxu_readout_bf16"(%s4, %acc) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s6 = "atlas.virtual_save"(%s5, %out_slot, %y) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s6 : !atlas.virtual_state
  }
}
"""


class ResidentVMEMBoundaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue((BIN / "atlas-opt").is_file(), "build atlas-opt first")
        self.assertTrue((BIN / "atlas-emit").is_file(), "build atlas-emit first")

    def compile(self, text: str):
        return run("atlas-opt", text, "--atlas-compile")

    def test_registered_pipeline_emits_only_vmem_boundary(self) -> None:
        result = self.compile(source())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("atlas.resident_vmem", result.stdout)
        self.assertIn("external_inputs", result.stdout)
        self.assertNotIn("atlas.input_dram_base", result.stdout)
        program = run("atlas-emit", result.stdout, "--program-json")
        self.assertEqual(program.returncode, 0, program.stderr)
        operations = [
            row["operation"] for row in json.loads(program.stdout)["instructions"]
        ]
        self.assertEqual(operations.count("atlas.vload"), 2)
        self.assertEqual(operations.count("atlas.vstore"), 2)
        self.assertFalse(any(name.startswith("atlas.dma") for name in operations))

    def test_uninitialized_ordinary_slot_still_rejected(self) -> None:
        text = source().replace('purpose = "input"', 'purpose = "scratch"', 1)
        result = self.compile(text)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not initialized", result.stderr)

    def test_resident_input_requires_pinning_and_mode(self) -> None:
        for text in (
            source().replace("pinned = true", "pinned = false", 1),
            source().replace(" attributes {atlas.resident_vmem}", ""),
        ):
            with self.subTest(text=text[:110]):
                self.assertNotEqual(self.compile(text).returncode, 0)

    def test_resident_slot_rejects_alias_and_out_of_pool_address(self) -> None:
        for text in (
            source().replace("slot_word = 135424 : i32", "slot_word = 135168 : i32", 1),
            source().replace("slot_word = 135168 : i32", "slot_word = 196608 : i32", 1),
        ):
            with self.subTest(text=text[:160]):
                self.assertNotEqual(self.compile(text).returncode, 0)

    def test_full_resident_contract_admits_distant_slots(self) -> None:
        text = (
            source()
            .replace("attributes {atlas.resident_vmem}",
                     "attributes {atlas.resident_vmem, atlas.resident_full_vmem}")
            .replace("slot_word = 135168 : i32", "slot_word = 1024 : i32")
            .replace("slot_word = 135424 : i32", "slot_word = 32768 : i32")
            .replace("slot_word = 135680 : i32", "slot_word = 254464 : i32")
        )
        result = self.compile(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("atlas.resident_full_vmem", result.stdout)
        self.assertNotIn("atlas.dma", result.stdout)

    def test_precise_resident_slots_can_reorder_disjoint_input_reads(self) -> None:
        text = source().replace(
            "attributes {atlas.resident_vmem}",
            "attributes {atlas.resident_vmem, atlas.resident_full_vmem}",
        )
        a_line = next(i for i, row in enumerate(text.splitlines(), 1) if "%s1, %a =" in row)
        w_line = next(i for i, row in enumerate(text.splitlines(), 1) if "%s2, %w =" in row)

        def positions(option: str) -> dict[int, int]:
            result = run("atlas-opt", text, option, "--mlir-print-debuginfo")
            self.assertEqual(result.returncode, 0, result.stderr)
            checked = run("atlas-opt", result.stdout, "--verify-atlas-virtual-stream")
            self.assertEqual(checked.returncode, 0, checked.stderr)
            lines = [int(n) for n in re.findall(r'loc\("<stdin>":(\d+):\d+\)', result.stdout)]
            return {line: i for i, line in enumerate(lines)}

        conservative = positions("--schedule-atlas-virtual=random-seed=1")
        precise = positions("--schedule-atlas-virtual=random-seed=1 precise-resident-slots=true")
        self.assertLess(conservative[a_line], conservative[w_line])
        self.assertLess(precise[w_line], precise[a_line])
        compiled = run("atlas-opt", text, "--atlas-compile=precise-resident-slots=true")
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        self.assertEqual(run("atlas-emit", compiled.stdout).returncode, 0)
        prefetched = run(
            "atlas-opt", text,
            "--atlas-compile=precise-resident-slots=true prefetch-resident-weights=true",
        )
        self.assertEqual(prefetched.returncode, 0, prefetched.stderr)
        self.assertEqual(run("atlas-emit", prefetched.stdout).returncode, 0)

    def test_full_resident_contract_rejects_scratch_tail_bounds_and_alias(self) -> None:
        base = (
            source()
            .replace("attributes {atlas.resident_vmem}",
                     "attributes {atlas.resident_vmem, atlas.resident_full_vmem}")
            .replace("slot_word = 135168 : i32", "slot_word = 1024 : i32")
            .replace("slot_word = 135424 : i32", "slot_word = 32768 : i32")
            .replace("slot_word = 135680 : i32", "slot_word = 254464 : i32")
        )
        for word in (0, 256, 512, 254976, 261888, 1024):
            with self.subTest(slot_word=word):
                result = self.compile(base.replace("slot_word = 32768 : i32",
                                                   f"slot_word = {word} : i32"))
                self.assertNotEqual(result.returncode, 0)

    def test_full_resident_contract_requires_resident_mode(self) -> None:
        text = source().replace(
            "attributes {atlas.resident_vmem}",
            "attributes {atlas.resident_full_vmem}",
        )
        result = self.compile(text)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires atlas.resident_vmem", result.stderr)

    def test_full_resident_pack_compiles_without_dma(self) -> None:
        text = (
            source()
            .replace("attributes {atlas.resident_vmem}",
                     "attributes {atlas.resident_vmem, atlas.resident_full_vmem}")
            .replace('kind = "fp8", words = 256 : i32, slot_word = 135168 : i32',
                     'kind = "bf16", words = 512 : i32, slot_word = 1024 : i32')
            .replace("slot_word = 135424 : i32", "slot_word = 32768 : i32")
            .replace("slot_word = 135680 : i32", "slot_word = 254464 : i32")
            .replace('-> (!atlas.virtual_state, !atlas.virtual_fp8)\n    %s2, %w',
                     '-> (!atlas.virtual_state, !atlas.virtual_bf16)\n'
                     '    %packed = "atlas.virtual_pack_fp8"(%a) {scale_code = 122 : i32} '
                     ': (!atlas.virtual_bf16) -> !atlas.virtual_fp8\n'
                     '    %s2, %w', 1)
            .replace('"atlas.virtual_mxu_reset"(%s3, %a, %weight)',
                     '"atlas.virtual_mxu_reset"(%s3, %packed, %weight)')
        )
        result = self.compile(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("atlas.resident_full_vmem", result.stdout)
        self.assertNotIn("atlas.dma", result.stdout)

    def test_resident_mode_rejects_dram_boundary_and_wrong_direction(self) -> None:
        for text in (
            source().replace(
                "attributes {atlas.resident_vmem}",
                "attributes {atlas.resident_vmem, atlas.input_dram_base = 2415919104 : i64}",
            ),
            source().replace('purpose = "input"', 'purpose = "output"', 1),
        ):
            with self.subTest(text=text[:160]):
                self.assertNotEqual(self.compile(text).returncode, 0)

    def test_slot_copy_cannot_write_resident_output(self) -> None:
        text = source().replace(
            '    %s1, %a =',
            '    %tmp_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136192 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill\n'
            '    %s1, %a =',
        ).replace(
            '    %s6 = "atlas.virtual_save"(%s5, %out_slot, %y)',
            '    %s5a = "atlas.virtual_save"(%s5, %tmp_slot, %y) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state\n'
            '    %s5b = "atlas.virtual_slot_copy"(%s5a, %tmp_slot, %out_slot) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_spill) -> !atlas.virtual_state\n'
            '    %s6 = "atlas.virtual_save"(%s5b, %out_slot, %y)',
        )
        result = self.compile(text)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("slot copy cannot write a resident input/output slot", result.stderr)

    def test_source_attention_pack_codes_are_admitted(self) -> None:
        pack = (
            '    %packed = "atlas.virtual_pack_fp8"(%y) '
            '{scale_code = CODE : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8\n'
        )
        for code in (117, 121):
            with self.subTest(code=code):
                text = source().replace(
                    '    %s6 = "atlas.virtual_save"',
                    pack.replace("CODE", str(code))
                    + '    %s6 = "atlas.virtual_save"',
                )
                text = text.replace(
                    '{kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "output"',
                    '{kind = "fp8", words = 256 : i32, slot_word = 135680 : i32, purpose = "output"',
                ).replace(
                    '"atlas.virtual_save"(%s5, %out_slot, %y) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16)',
                    '"atlas.virtual_save"(%s5, %out_slot, %packed) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8)',
                )
                result = self.compile(text)
                self.assertEqual(result.returncode, 0, result.stderr)
        text = source().replace(
            '    %s6 = "atlas.virtual_save"',
            pack.replace("CODE", "256") + '    %s6 = "atlas.virtual_save"',
        )
        result = self.compile(text)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("scale_code", result.stderr)


if __name__ == "__main__":
    unittest.main()
