"""Optional native pipeline and exact on-chip PACK relayout regressions."""
from __future__ import annotations
from atlas_mlir_native import native_support
from check_program_decode import audit_program, decode_binary
from atlas_mlir_native.options import codegen_options, current_codegen_options

from dataclasses import replace


import copy
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ATLAS_BIN = os.environ["ATLAS_OOT_BIN_DIR"]
PACK_VIRTUAL = '''module {
  func.func @pack() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415925248 : i64, atlas.output_dram_base = 2415990784 : i64} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %s1, %x = "atlas.virtual_input_bf16"(%s0) {index = 0 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %y = "atlas.virtual_pack_fp8"(%x) {scale_code = 127 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %out = arith.constant -1878976512 : i32
    %bytes = arith.constant 1024 : i32
    %s2 = "atlas.virtual_dma_store_fp8"(%s1, %y, %out, %bytes) : (!atlas.virtual_state, !atlas.virtual_fp8, i32, i32) -> !atlas.virtual_state
    return %s2 : !atlas.virtual_state
  }
}
'''


class NativePipelinePackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory = json.loads((ROOT / "docs/selected-variant-inventory.json").read_text())
        cls.program, cls.binary = cls.emit(PACK_VIRTUAL)

    @staticmethod
    def emit(source):
        machine = native_support._run(
            [str(Path(ATLAS_BIN) / "atlas-opt"), *native_support.NATIVE_PIPELINES["mandatory"], "-"],
            input_text=source,
        )
        program = json.loads(native_support._run(
            [str(Path(ATLAS_BIN) / "atlas-emit"), "--program-json", "-"], input_text=machine,
        ))
        words = native_support._run([str(Path(ATLAS_BIN) / "atlas-emit"), "-"], input_text=machine)
        return program, b"".join(int(w, 16).to_bytes(4, "little") for w in words.split())

    def check_pack(self, program, binary=None, *, relu=False):
        audit_program(self.inventory, program, self.binary if binary is None else binary)
        # Minimum issue distances along this tile's load, conversion and store path.
        path = [("vload", 35), ("vload", 34)]
        if relu:
            path.append(("vpu_unary", 66))
        path.extend([("bf16_to_fp8", 65), ("fp8_to_bf16", 66), ("mxu_push", 2),
                     ("mxu_pop", 32), ("vstore", 34), ("store", 0)])
        tracked = {name for name, _ in path}
        cycle = ready = 0
        operands = []
        scale = None
        for row in program["instructions"]:
            fields = row["fields"]
            op = fields.get("direction", row["operation"].removeprefix("atlas."))
            if op == "scalar_load" and fields["kind"] in ("seli", "seld"):
                scale = (fields["kind"], fields["dst"], fields["offset"])
            if op in ("bf16_to_fp8", "fp8_to_bf16", "mxu_pop"):
                self.assertEqual(scale, ("seli", fields["scale_reg"], 127), f"wrong scale for {op}")
                scale = None
            if op in tracked:
                expected, latency = path.pop(0)
                self.assertEqual(op, expected)
                self.assertGreaterEqual(cycle, ready, f"early {op}")
                ready = cycle + latency
                operands.append(fields)
            cycle += 1 + (fields["cycles"] if op == "delay" else 0)
        self.assertFalse(path)

        # BF16 operands name the low register of a consecutive pair.
        low, high, *unary, pack, unpack, push, pop, store, _ = operands
        pair = (low["dst"], high["dst"])
        if relu:
            activation, = unary
            self.assertEqual(activation["kind"], "relu")
            self.assertEqual((activation["src"], activation["src"] + 1), pair)
            pair = (activation["dst"], activation["dst"] + 1)
        self.assertEqual((pack["src"], pack["src"] + 1), pair, "PACK reads the wrong BF16 pair")
        self.assertEqual(unpack["src"], pack["dst"])
        self.assertEqual(push["kind"], "acc_bf16")
        self.assertEqual(push["src"], unpack["dst"])
        self.assertEqual((pop["unit"], pop["slot"]), (push["unit"], push["slot"]))
        self.assertEqual(pop["format"], "fp8", "wrong pop format")
        self.assertEqual(store["src"], pop["dst"])

    def test_pipeline_default_and_choices(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(native_support._native_pipeline(), "mandatory")
        for selected in ("mandatory", "optimized"):
            with self.subTest(selected=selected), codegen_options(replace(current_codegen_options(), native_pipeline=selected)):
                self.assertEqual(native_support._native_pipeline(), selected)
        with self.assertRaises(ValueError), codegen_options(replace(current_codegen_options(), native_pipeline="typo")):
            native_support._native_pipeline()

    def test_optimized_pipeline_accepts_same_raw_virtual(self) -> None:
        machine = native_support._run(
            [str(Path(ATLAS_BIN) / "atlas-opt"), *native_support.NATIVE_PIPELINES["optimized"], "-"],
            input_text=PACK_VIRTUAL,
        )
        native_support._run(
            [str(Path(ATLAS_BIN) / "atlas-opt"), *native_support.NATIVE_CHECKS, "-"],
            input_text=machine,
        )

    def test_optimized_pipeline_enforces_selected_program_budget(self) -> None:
        with codegen_options(replace(current_codegen_options(), program_size_limit_bytes=4)):
            with self.assertRaises(native_support.NativeCompilationError):
                native_support._run(
                    [str(Path(ATLAS_BIN) / "atlas-opt"),
                     *native_support.NATIVE_PIPELINES["optimized"], "-"],
                    input_text=PACK_VIRTUAL,
                )

    def test_optimized_pipeline_accepts_mxu_pressure(self) -> None:
        from test_mxu_spilling import mxu_pressure

        machine = native_support._run(
            [str(Path(ATLAS_BIN) / "atlas-opt"), *native_support.NATIVE_PIPELINES["optimized"], "-"],
            input_text=mxu_pressure(count=5, reset=True),
        )
        native_support._run(
            [str(Path(ATLAS_BIN) / "atlas-opt"), *native_support.NATIVE_CHECKS, "-"],
            input_text=machine,
        )

    def test_relu_before_pack_keeps_exact_on_chip_roundtrip(self) -> None:
        source = PACK_VIRTUAL.replace('    %y = "atlas.virtual_pack_fp8"(%x)',
            '    %relu = "atlas.virtual_vpu_unary"(%x) {kind = "relu"} '
            ': (!atlas.virtual_bf16) -> !atlas.virtual_bf16\n' '    %y = "atlas.virtual_pack_fp8"(%relu)')
        program, binary = self.emit(source)
        self.check_pack(program, binary, relu=True)
        self.check_operand_mutations(program, relu=True)
        self.check_short_delays(program, relu=True)
        self.assertEqual(program["word_count"], 39)

    def test_pack_uses_exact_on_chip_roundtrip(self) -> None:
        self.check_pack(self.program)
        self.check_operand_mutations(self.program, relu=False)
        rows = self.program["instructions"]
        conversions = [row["fields"] for row in rows if row["operation"] == "atlas.vpu_pack"]
        self.assertEqual([fields["direction"] for fields in conversions], ["bf16_to_fp8", "fp8_to_bf16"])
        self.assertEqual((conversions[0]["dst"], conversions[1]["src"]), (62, 62))
        self.assertEqual(sum(row["operation"] == "atlas.mxu_push" for row in rows), 1)
        self.assertEqual(sum(row["operation"] == "atlas.mxu_pop" for row in rows), 1)
        self.assertFalse(any(row["operation"] in {"atlas.branch", "atlas.scalar_store"} for row in rows))

    def test_pack_rejects_changed_conversion_fields_scales_and_words(self) -> None:
        rows = self.program["instructions"]
        selected = { "pack": next(i for i, row in enumerate(rows) if row["operation"] == "atlas.vpu_pack"), "unpack":
            next(i for i, row in enumerate(rows) if row["operation"] == "atlas.vpu_pack" and row["fields"]["direction"]
            == "fp8_to_bf16"), "push": next(i for i, row in enumerate(rows) if row["operation"] == "atlas.mxu_push"),
            "pop": next(i for i, row in enumerate(rows) if row["operation"] == "atlas.mxu_pop"), }
        mutations = [(index, "offset", 126) for index, row in enumerate(rows)
                     if row["operation"] == "atlas.scalar_load" and row["fields"].get("kind") == "seli"]
        mutations.extend((selected[name], field, value) for name, field, value in (("pack", "src", 0), ("pack", "dst",
            60), ("pack", "scale_reg", 2), ("unpack", "src", 60), ("unpack", "dst", 36), ("unpack", "direction",
            "bf16_to_fp8"), ("push", "src", 36), ("push", "kind", "acc_fp8"), ("pop", "scale_reg", 2), ("pop", "unit",
            1),))
        for index, field, value in mutations:
            with self.subTest(index=index, field=field):
                program = copy.deepcopy(self.program)
                program["instructions"][index]["fields"][field] = value
                with self.assertRaises(ValueError):
                    self.check_pack(program)
        for index in (*selected.values(), *(i for i, row in enumerate(rows)
                        if row["operation"] == "atlas.scalar_load")):
            with self.subTest(encoded_word=index):
                program = copy.deepcopy(self.program)
                program["instructions"][index]["word_u32"] ^= 1 << 7
                with self.assertRaises(ValueError):
                    self.check_pack(program)

    def check_operand_mutations(self, original, *, relu):
        rows = original["instructions"]
        words = [row["word_u32"] for row in rows]

        def check():
            binary = b"".join(word.to_bytes(4, "little") for word in words)
            self.check_pack(decode_binary(self.inventory, binary), binary, relu=relu)

        for i, row in enumerate(rows):
            op = row["operation"]
            changes = []
            if op == "atlas.vpu_pack" and row["fields"]["direction"] == "bf16_to_fp8":
                changes.append((words[i] & ~(63 << 19), "PACK reads the wrong BF16 pair"))
            if op in ("atlas.vpu_pack", "atlas.mxu_pop"):
                changes.append((words[i] ^ (1 << 13), "wrong scale"))
            if op == "atlas.scalar_load" and row["fields"]["kind"] == "seli":
                changes.append((words[i] ^ (1 << 20), "wrong scale"))
            if op == "atlas.mxu_pop":
                changes.append((words[i] + (2 << 25), "wrong pop format"))
            for changed, message in changes:
                words[i] = changed
                with self.subTest(index=i, word=hex(changed)), self.assertRaisesRegex(AssertionError, message):
                    check()
                words[i] = row["word_u32"]

        # Exercise MXU1 with scale register 0 and output register 34.
        push = next(i for i, row in enumerate(rows) if row["operation"] == "atlas.mxu_push")
        pop = next(i for i, row in enumerate(rows) if row["operation"] == "atlas.mxu_pop")
        store = next(i for i, row in enumerate(rows) if row["operation"] == "atlas.vstore")
        words[push] |= 1 << 25
        words[pop - 1] &= ~(31 << 7)
        words[store] = (words[store] & ~(63 << 7)) | (34 << 7)
        words[pop] = 0x0e001177
        check()
        words[pop] = 0x12001177
        with self.assertRaisesRegex(AssertionError, "wrong pop format"):
            check()

    def test_pack_rejects_shortened_conversion_delays(self) -> None:
        self.check_short_delays(self.program, relu=False)

    def check_short_delays(self, original, *, relu):
        for index, row in enumerate(original["instructions"]):
            if row["operation"] != "atlas.delay":
                continue
            with self.subTest(delay=index):
                program = copy.deepcopy(original)
                delay = program["instructions"][index]
                delay["fields"]["cycles"] = delay["explicit_delay_cycles"] = 1
                delay["word_u32"] = (delay["word_u32"] & 0xfffff) | (1 << 20)
                delay["word_hex"] = f'{delay["word_u32"]:08x}'
                binary = b"".join(r["word_u32"].to_bytes(4, "little") for r in program["instructions"])
                with self.assertRaisesRegex(AssertionError, "early "):
                    self.check_pack(program, binary, relu=relu)


if __name__ == "__main__":
    unittest.main()
