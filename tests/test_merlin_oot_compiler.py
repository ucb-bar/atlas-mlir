"""Functional SSA, allocation-aware fusion and the checked Merlin compiler entry."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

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
    def test_pack_scales_are_checked_at_their_source_sites(self):
        from merlin.contracts import isa, load_design

        source = """module {
  func.func @two_scales(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>)
      -> (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) {
    %bf = "atlas_tile.mxu0_matmul"(%a, %b)
      : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    %left = "atlas_tile.pack_fp8"(%bf) {scale_code = 127 : i32}
      : (tensor<32x32xbf16>) -> tensor<32x32xf8E4M3FN> loc("left")
    %right = "atlas_tile.pack_fp8"(%bf) {scale_code = 128 : i32}
      : (tensor<32x32xbf16>) -> tensor<32x32xf8E4M3FN> loc("right")
    return %left, %right : tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>
  }
}"""
        virtual = self.opt(source, "--lower-atlas-tile-to-virtual", "--mlir-print-debuginfo").stdout
        machine = self.opt(virtual, "--atlas-compile", "--mlir-print-debuginfo").stdout.encode()
        image = subprocess.check_output([BIN / "atlas-emit", "--raw-le32", "-"], input=machine)
        word_map = json.loads(subprocess.check_output([BIN / "atlas-emit", "--map-json", "-"], input=machine))
        with patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            compiler = runpy.run_path(str(ROOT / "tools/compile.py"))
        sites = compiler["pack_sites"](word_map, image)
        design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
        check = compiler["check_image"]
        scales = {"left": 127, "right": 128}
        options = dict(mappings=(), residency=(), pack_scales=scales, sites=sites)
        _, _, packs = check(design, image, {"VFP8PACK": 2}, **options)
        self.assertEqual({key: row["scale_code"] for key, row in packs.items()}, scales)

        words = [word for (word,) in struct.iter_unpack("<I", image)]
        instructions = design.isa["instructions"]
        reaching_scale = {}
        setters = {}
        for index, word in enumerate(words):
            name, args = isa.decode(instructions, word)
            if name == "SELI":
                reaching_scale[args["scale_register"]] = (index, args)
            elif name == "VFP8PACK":
                setters[sites[index]] = reaching_scale[args["scale_register"]]
        for source, (index, args) in setters.items():
            words[index] = isa.encode(instructions, "SELI", {**args, "scale_bits": 255 - scales[source]})
        swapped = b"".join(struct.pack("<I", word) for word in words)
        with self.assertRaisesRegex(ValueError, "native word map differs from emitted word"):
            compiler["pack_sites"](word_map, swapped)
        with self.assertRaisesRegex(ValueError, "VFP8PACK scale differs from verified source"):
            check(design, swapped, {"VFP8PACK": 2}, **options)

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

            fake_emit.write_text(
                f"#!{sys.executable}\n"
                "import struct, subprocess, sys\n"
                f"out = subprocess.check_output([{str(BIN / 'atlas-emit')!r}, *sys.argv[1:]])\n"
                "if sys.argv[1] == '--raw-le32':\n"
                "    out = b''.join(struct.pack('<I', 0x1067 if word & 0x707F == 0x1067 else word)  # DELAY 0\n"
                "                   for word, in struct.iter_unpack('<I', out))\n"
                "sys.stdout.buffer.write(out)\n"
            )
            result = subprocess.run([*command, unsafe, "--native-bin", fake_bin], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Atlas issue floor violation", result.stderr)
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
