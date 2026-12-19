"""Functional SSA, allocation-aware fusion and the checked Merlin compiler entry."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin")).resolve()
EXAMPLE = ROOT / "examples/handoff/merlin_tile/continuation.mlir"


@unittest.skipUnless((BIN / "atlas-opt").is_file(), "build atlas-opt and atlas-emit")
class AtlasTileTests(unittest.TestCase):
    def opt(self, source, *flags, check=True):
        return subprocess.run([BIN / "atlas-opt", *flags, "-"], input=source, text=True,
                              capture_output=True, check=check)

    def test_shared_weight_and_ordered_continuation(self):
        virtual = self.opt(EXAMPLE.read_text(), "--lower-atlas-tile-to-virtual").stdout
        self.assertEqual(virtual.count('"atlas.virtual_input_fp8"'), 4)
        self.assertEqual(virtual.count('"atlas.virtual_mxu_accumulate"'), 1)
        optimized = self.opt(virtual, "--reuse-atlas-immutable-weights").stdout
        self.assertEqual(optimized.count('"atlas.virtual_input_fp8"'), 3)
        machine = self.opt(optimized, "--atlas-compile-unscheduled").stdout
        self.assertEqual(machine.count('kind = "accumulate"'), 1)
        self.assertEqual(machine.count('"atlas.mxu_pop"'), 1)
        explicit = self.opt(optimized.replace(", atlas.retain_bf16_accumulators", ""),
                            "--atlas-compile-unscheduled").stdout
        self.assertEqual(explicit.count('"atlas.mxu_pop"'), 2)

    def test_both_returned_partials_survive(self):
        source = EXAMPLE.read_text().replace(" -> tensor<32x32xbf16> {",
                                             " -> (tensor<32x32xbf16>, tensor<32x32xbf16>) {")
        source = source.replace("return %second : tensor<32x32xbf16>",
                                "return %second, %first : tensor<32x32xbf16>, tensor<32x32xbf16>")
        machine = self.opt(source, "--lower-atlas-tile-to-virtual",
                           "--reuse-atlas-immutable-weights", "--atlas-compile-unscheduled").stdout
        self.assertEqual(machine.count('"atlas.mxu_pop"'), 2)

    def test_other_tile_width_is_rejected_by_registered_dialect(self):
        wrong = EXAMPLE.read_text().replace("32x32xf8", "32x16xf8")
        result = self.opt(wrong, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)

    def test_two_matrix_engines_share_typed_vector_results(self):
        source = EXAMPLE.with_name("two_layer_mlp.mlir").read_text()
        virtual = self.opt(source, "--lower-atlas-tile-to-virtual").stdout
        self.assertEqual(virtual.count('"atlas.virtual_input_fp8"'), 3)
        self.assertEqual(virtual.count('"atlas.virtual_mxu_reset"'), 2)
        self.assertEqual(virtual.count('"atlas.virtual_vpu_unary"'), 1)
        self.assertEqual(virtual.count('"atlas.virtual_pack_fp8"'), 1)
        self.assertEqual(virtual.count('"atlas.virtual_output_bf16"'), 1)
        machine = self.opt(virtual, "--atlas-compile").stdout
        command = [BIN / "atlas-emit", "-"]
        machine_bytes = machine.encode("utf-8")
        hex_words = subprocess.check_output(command, input=machine_bytes).splitlines()
        binary = subprocess.check_output([*command, "--raw-le32"], input=machine_bytes)
        self.assertEqual(binary, b"".join(int(word, 16).to_bytes(4, "little") for word in hex_words))

        exposed = source.replace(") -> tensor<32x32xbf16> {",
                                 ") -> (tensor<32x32xbf16>, tensor<32x32xbf16>) {")
        exposed = exposed.replace("return %result : tensor<32x32xbf16>",
                                  "return %result, %relu : tensor<32x32xbf16>, tensor<32x32xbf16>")
        virtual = self.opt(exposed, "--lower-atlas-tile-to-virtual").stdout
        self.assertEqual(virtual.count('"atlas.virtual_output_bf16"'), 2)
        self.opt(virtual, "--atlas-compile")

        repeated = source.replace(
            "module {", 'module attributes {atlas.tile_reuse = [{kind = "retain_weight", '
                        'producer = 1 : i64, consumer = 2 : i64, mapping = "mxu0_matmul", '
                        'unit = "atlas"}]} {')
        repeated = repeated.replace('"atlas_tile.mxu1_matmul"', '"atlas_tile.mxu0_matmul"')
        repeated = repeated.replace(
            "return %result", '%last = "atlas_tile.mxu0_matmul"(%codes, %w1) '
            ": (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>\n"
            "    return %last")
        virtual = self.opt(repeated, "--lower-atlas-tile-to-virtual").stdout
        self.assertEqual(virtual.count('"atlas.virtual_mxu_reset"'), 3)
        self.assertEqual(virtual.count('"atlas.virtual_mxu_load_weight"'), 2)

        outside_byte = source.replace("127 : i32", "256 : i32")
        refused = self.opt(outside_byte, "--lower-atlas-tile-to-virtual", check=False)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("scale_code", refused.stderr)

    @unittest.skipUnless(os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec")
    def test_manifest_entry_preserves_abi_and_refuses_contract_changes(self):
        from merlin.compiler.interface.tiles import contract_digest, tile_program
        from merlin.contracts import load_design
        from merlin.oot.grading.probe import compile as compile_oot
        from merlin.oot.repository import hooks, manifest

        design_path = Path(os.environ["MERLIN_OOT_DESIGN"]).resolve()
        design = load_design(design_path)
        text = tile_program(design, "mxu1_matmul", seeded=True)
        with tempfile.TemporaryDirectory() as scratch:
            temporary = Path(scratch)
            source = temporary / "input.mlir"
            source.write_text(text)
            cfg = hooks.context(hooks.load(ROOT, manifest.load(ROOT)))
            cfg["designs"] = {design.name: str(design_path)}
            context = temporary / "context.json"
            context.write_text(json.dumps(cfg))
            out = temporary / "build"
            command = [sys.executable, ROOT / "tools/compile.py", source, "--context", context, "--out"]
            record = compile_oot(ROOT, source, out, context=context, design=design_path)
            self.assertEqual([stage["level"] for stage in record["stages"]], ["tile", "isa"])
            self.assertEqual(record["device_image"]["format"], "raw-le32")
            self.assertFalse((out / "llvm.mlir").exists())
            abi = json.loads((out / "abi.json").read_text())
            self.assertEqual([r["bytes"] for r in abi["inputs"]], [1024, 1024, 2048])
            self.assertEqual(abi["outputs"][0]["address"], 0x90001800)
            self.assertEqual(record["device_image"]["instruction_counts"]["VMATMUL_ACC_MXU1"], 1)
            self.assertEqual(sum(record["device_image"]["instruction_counts"].values()),
                             record["device_image"]["word_count"])
            self.assertEqual(record["input_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(record["device_image"]["sha256"], hashlib.sha256((out / "program.bin").read_bytes()).hexdigest())

            fake_bin = temporary / "bin"
            fake_bin.mkdir()
            (fake_bin / "atlas-opt").symlink_to(BIN / "atlas-opt")
            fake_emit = fake_bin / "atlas-emit"
            fake_emit.write_text(
                f"#!{sys.executable}\n"
                "import subprocess, sys\n"
                "if sys.argv[1] == '--raw-le32':\n"
                "    for channel in range(8):\n"
                "        sys.stdout.buffer.write((0x0093827b | (channel << 12)).to_bytes(4, 'little'))\n"
                "    sys.stdout.buffer.flush()\n"
                f"sys.exit(subprocess.call([{str(BIN / 'atlas-emit')!r}, *sys.argv[1:]]))\n"
            )
            fake_emit.chmod(0o755)
            unsafe = temporary / "unsafe"
            result = subprocess.run([*command, unsafe, "--native-bin", fake_bin], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("DMA ring order check failed at word 7", result.stderr)
            self.assertFalse(unsafe.exists())

            wrong = text.replace(contract_digest(design, "mxu1_matmul"), "0" * 64)
            source.write_text(wrong)
            rejected = temporary / "rejected"
            result = subprocess.run([*command, rejected], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("contract", result.stderr)
            self.assertFalse(rejected.exists())
            native = self.opt(wrong, "--allow-unregistered-dialect",
                              "--convert-merlin-input-to-atlas-tile", check=False)
            self.assertNotEqual(native.returncode, 0)
            self.assertIn("unimplemented Atlas", native.stderr)


if __name__ == "__main__":
    unittest.main()
