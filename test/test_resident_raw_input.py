"""Fail-closed resident raw-input scalar gather through atlas-compile."""

from __future__ import annotations

import json
import unittest

from test_virtual_lowering import BIN, ROOT, run


def source() -> str:
    return (ROOT / "examples/handoff/resident_raw_input/source-virtual.mlir").read_text()


class ResidentRawInputTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue((BIN / "atlas-opt").is_file())
        self.assertTrue((BIN / "atlas-emit").is_file())

    def compile(self, text: str):
        return run("atlas-opt", text, "--atlas-compile")

    def test_pinned_raw_input_indexed_load_compiles_without_dma(self) -> None:
        compiled = self.compile(source())
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        self.assertIn("atlas.resident_vmem", compiled.stdout)
        self.assertIn("external_inputs", compiled.stdout)
        self.assertIn("slot_index_load", compiled.stdout)
        self.assertNotIn("atlas.input_dram_base", compiled.stdout)
        program = run("atlas-emit", compiled.stdout, "--program-json")
        self.assertEqual(program.returncode, 0, program.stderr)
        operations = [
            row["operation"] for row in json.loads(program.stdout)["instructions"]
        ]
        self.assertEqual(operations.count("atlas.scalar_load"), 2)
        self.assertEqual(operations.count("atlas.scalar_store"), 1)
        self.assertFalse(any(name.startswith("atlas.dma") for name in operations))

    def test_raw_input_rejects_unpinned_and_missing_mode(self) -> None:
        for changed in (
            source().replace("purpose = \"input\", pinned = true",
                             "purpose = \"input\", pinned = false"),
            source().replace(" attributes {atlas.resident_vmem}", ""),
        ):
            with self.subTest(changed=changed[:100]):
                self.assertNotEqual(self.compile(changed).returncode, 0)

    def test_raw_output_and_wrong_access_reject(self) -> None:
        changed = source().replace('kind = "i32", words = 1 : i32',
                                   'kind = "raw", words = 256 : i32')
        result = self.compile(changed)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("raw is input-only", result.stderr)
        changed = source().replace('"atlas.virtual_slot_load"(%s0, %input)',
                                   '"atlas.virtual_slot_load"(%s0, %output)')
        self.assertNotEqual(self.compile(changed).returncode, 0)
        changed = source().replace('purpose = "input", pinned = true',
                                   'purpose = "scratch", pinned = true')
        self.assertNotEqual(self.compile(changed).returncode, 0)
        changed = source().replace(
            '    %s3 = "atlas.virtual_save"(%s2, %output, %element)',
            '    %s2b = "atlas.virtual_slot_store"(%s2, %input, %element) '
            '{kind = "sb", byte_offset = 0 : i32} : '
            '(!atlas.virtual_state, !atlas.virtual_spill, i32) -> !atlas.virtual_state\n'
            '    %s3 = "atlas.virtual_save"(%s2b, %output, %element)',
        )
        result = self.compile(changed)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("resident input is read-only", result.stderr)

    def test_raw_input_rejects_out_of_bounds_and_unproved_index(self) -> None:
        for changed in (
            source().replace('byte_offset = 0 : i32}',
                             'byte_offset = 1024 : i32}', 1),
            source().replace('%index = arith.andi %seed, %limit : i32',
                             '%index = arith.addi %seed, %limit : i32'),
            source().replace('slot_word = 135168 : i32',
                             'slot_word = 196608 : i32'),
            source().replace('slot_word = 135424 : i32',
                             'slot_word = 135423 : i32'),
        ):
            with self.subTest(changed=changed[:100]):
                self.assertNotEqual(self.compile(changed).returncode, 0)

    def test_generated_provenance_cannot_drop_external_raw_input(self) -> None:
        compiled = self.compile(source())
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        external = "external_inputs = [{word = 135168 : i32, words = 256 : i32}]"
        self.assertIn(external, compiled.stdout)
        changed = compiled.stdout.replace(external, "external_inputs = []", 1)
        checked = run("atlas-opt", changed, "--verify-atlas-generated-schedule")
        self.assertNotEqual(checked.returncode, 0)
        self.assertIn("buffer contract", checked.stderr)


if __name__ == "__main__":
    unittest.main()
