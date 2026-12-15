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

    def test_packed_independent_tiles_share_one_weight_transfer(self):
        source = """module {
  func.func @rows(%a0: tensor<32x32xf8E4M3FN>, %a1: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>)
      -> (tensor<32x32xbf16>, tensor<32x32xbf16>) {
    %r0 = "atlas_tile.mxu1_matmul"(%a0, %w) : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    %r1 = "atlas_tile.mxu1_matmul"(%a1, %w) : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    return %r0, %r1 : tensor<32x32xbf16>, tensor<32x32xbf16>
  }
}
"""
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            report = Path(tmp) / "abi.json"
            virtual = self.opt(source, f"--lower-atlas-tile-to-virtual=abi-report={report} "
                                       "authored-readout=scale load-sides=1").stdout
            abi = json.loads(report.read_text())
        self.assertEqual(virtual.count('"atlas.virtual_dma_load_fp8"'), 4)
        self.assertEqual(virtual.count('"atlas.virtual_mxu_reset"'), 2)
        self.assertEqual(virtual.count('"atlas.virtual_dma_store_bf16"'), 2)
        self.assertIn("atlas.output_dram_bytes = 4096 : i64", virtual)
        first, second = abi["outputs"]
        self.assertEqual(second["address"] - first["address"], first["bytes"])
        self.assertEqual(first["address"], abi["inputs"][-1]["address"] + abi["inputs"][-1]["bytes"])
        refused = self.opt(source, "--lower-atlas-tile-to-virtual=authored-readout=qk_scale", check=False)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("invalid authored contraction readout", refused.stderr)

    def test_other_tile_width_is_rejected_by_registered_dialect(self):
        wrong = EXAMPLE.read_text().replace("32x32xf8", "32x16xf8")
        result = self.opt(wrong, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", result.stderr)

    @unittest.skipUnless(os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec")
    def test_manifest_entry_preserves_abi_and_refuses_contract_changes(self):
        from merlin.compiler.interface.tiles import contract_digest, tile_program
        from merlin.contracts import load_design
        from merlin.oot.grading.probe import _check_record
        from merlin.oot.repository.composition import resolve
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
            subprocess.run([*command, out], check=True)
            self.assertFalse(_check_record(resolve(ROOT), out))
            abi = json.loads((out / "abi.json").read_text())
            self.assertEqual([r["bytes"] for r in abi["inputs"]], [1024, 1024, 2048])
            self.assertEqual(abi["outputs"][0]["address"], 0x90001800)
            record = json.loads((out / "compile.json").read_text())
            self.assertEqual(record["device_image"]["instruction_counts"]["VMATMUL_ACC_MXU1"], 1)
            self.assertEqual(sum(record["device_image"]["instruction_counts"].values()),
                             record["device_image"]["word_count"])
            self.assertEqual(record["input_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(record["device_image"]["sha256"], hashlib.sha256((out / "program.bin").read_bytes()).hexdigest())

            from atlas_mlir_native.mxu1_capture import recipe

            cfg["quantization"] = recipe(design, "mxu1_matmul")
            context.write_text(json.dumps(cfg))
            replay = temporary / "replay"
            subprocess.run([*command, replay], check=True)
            self.assertEqual((out / "program.bin").read_bytes(), (replay / "program.bin").read_bytes())

            fake_bin = temporary / "bin"
            fake_bin.mkdir()
            (fake_bin / "atlas-opt").symlink_to(BIN / "atlas-opt")
            fake_emit = fake_bin / "atlas-emit"
            fake_emit.write_text(
                f"#!{sys.executable}\n"
                "import subprocess, sys\n"
                "if sys.argv[1] != '--tile-abi':\n"
                "    for channel in range(8):\n"
                "        print(f'{0x0093827b | (channel << 12):08x}', flush=True)\n"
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
