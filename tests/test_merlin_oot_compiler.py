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
        shared = self.opt(EXAMPLE.read_text(), "--lower-atlas-tile-to-virtual=share-inputs=true").stdout
        self.assertEqual(shared.count('"atlas.virtual_input_fp8"'), 3)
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

    def test_bias_broadcast_checks_both_halves_without_scalar_copies(self):
        source = """module {
  func.func @bias(%a: tensor<32x32xbf16>, %b: tensor<32xbf16>) -> tensor<32x32xbf16> {
    %out = "atlas_tile.bias"(%a, %b) : (tensor<32x32xbf16>, tensor<32xbf16>) -> tensor<32x32xbf16>
    return %out : tensor<32x32xbf16>
  }
}"""
        machine = self.opt(source, "--lower-atlas-tile-to-virtual", "--atlas-compile").stdout
        self.assertNotIn('"atlas.scalar_store"', machine)
        self.assertEqual(machine.count('kind = "col_max"'), 2)
        for field, changed, reason in (
            ('immediate = 65408', 'immediate = 65535', "BF16 row padding"),
            ('kind = "col_max"', 'kind = "col_min"', "BF16 row broadcast"),
            ('immediate = -2016', 'immediate = -2048', "DRAM"),
        ):
            with self.subTest(field=field):
                wrong = machine.replace(field, changed, 1)
                self.assertNotEqual(machine, wrong)
                refused = subprocess.run([BIN / "atlas-emit", "-"], input=wrong, text=True, capture_output=True)
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn(reason, refused.stderr)

    @unittest.skipUnless(os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec")
    def test_spilled_immediate_needs_both_original_halves(self):
        from merlin.contracts import isa, load_design

        design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
        with patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            check = runpy.run_path(str(ROOT / "tools/compile.py"))["check_image"]

        def word(name, **args):
            return struct.pack("<I", isa.encode(design.isa["instructions"], name, args))

        def verify(*middle):
            image = b"".join((
                word("VLI_ALL", destination=2, immediate=16128),
                word("VSTORE", source=2, rs1=0, immediate=0),
                word("VSTORE", source=3, rs1=0, immediate=8),
                *middle,
                word("VLOAD", destination=4, rs1=0, immediate=0),
                word("VLOAD", destination=5, rs1=0, immediate=8),
                word("VMUL_BF16", destination=6, lhs=0, rhs=4),
            ))
            return check(design, image, {"VLI_ALL": 1}, mappings=(), residency=(),
                         binary_sites={"scale": ("VMUL_BF16", 1, 16128)}, sites={0: "scale", 5 + len(middle): "scale"})

        self.assertEqual(verify()[3]["scale"]["load_word"], 0)
        for overwrite in (word("VSTORE", source=2, rs1=0, immediate=8),
                          word("VSTORE", source=6, rs1=0, immediate=0),
                          word("SW", rs1=0, rs2=1, immediate_high=0, immediate_low=4),
                          word("DMA_LOAD_ANY", local_address_register=1, channel=0, host_address_register=2,
                               size_register=3)):
            with self.subTest(overwrite=overwrite), self.assertRaisesRegex(ValueError, "no matching immediate"):
                verify(overwrite)

    @unittest.skipUnless(os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec")
    def test_the_scale_that_a_dense_pack_loads_is_checked(self):
        from merlin.contracts import isa, load_design

        types = "tensor<32x32xbf16>", "tensor<32x32xf8E4M3FN>"
        packs = "".join(f'    %{name} = "atlas_tile.pack_fp8"(%{name}x) {{scale_code = {scale} : i32, dense_rows}} : '
                        f'({types[0]}) -> {types[1]} loc("{name}")\n' for name, scale in (("a", 121), ("b", 128)))
        source = (f"module {{\n  func.func @dense(%ax: {types[0]}, %bx: {types[0]}) -> ({types[1]}, {types[1]}) {{\n"
                  f"{packs}    return %a, %b : {types[1]}, {types[1]}\n  }}\n}}")
        machine = self.opt(source, "--lower-atlas-tile-to-virtual", "--atlas-compile=mxu-pack-relayout=false",
                           "--mlir-print-debuginfo").stdout.encode()
        image = subprocess.check_output([BIN / "atlas-emit", "--raw-le32", "-"], input=machine)
        word_map = json.loads(subprocess.check_output([BIN / "atlas-emit", "--map-json", "-"], input=machine))
        with patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            compiler = runpy.run_path(str(ROOT / "tools/compile.py"))
        design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
        options = dict(mappings=(), residency=(), sites=compiler["vector_sites"](word_map, image))

        def check(image, **scales):
            return compiler["check_image"](design, image, {"VFP8PACK": 2}, pack_scales=scales, **options)[2]

        self.assertEqual({key: row["scale_code"] for key, row in check(image, a=121, b=128).items()}, dict(a=121, b=128))
        with self.assertRaisesRegex(ValueError, "scale differs from verified source"):
            check(image, a=121, b=127)
        # Without its load a pack would take the scale of the pack before it.
        words = [word for (word,) in struct.iter_unpack("<I", image)]
        modes = design.isa["instructions"]
        names = [isa.decode(modes, word)[0] for word in words]
        self.assertEqual((names.count("SELI"), names.count("SW")), (2, 0))
        words[names.index("SELI", names.index("SELI") + 1)] = isa.encode(modes, "ADDI", {"rd": 0, "rs1": 0, "immediate": 0})
        with self.assertRaisesRegex(ValueError, "scale differs from verified source"):
            check(struct.pack(f"<{len(words)}I", *words), a=121, b=128)

    @unittest.skipUnless(os.environ.get("MERLIN_OOT_DESIGN"), "set MERLIN_OOT_DESIGN to the selected Atlas spec")
    def test_pack_scales_and_immediates_are_checked_at_their_source_sites(self):
        from merlin.contracts import isa, load_design

        source = """module {
  func.func @two_scales(%a: tensor<32x32xf8E4M3FN>, %b: tensor<32x32xf8E4M3FN>)
      -> (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) {
    %bf = "atlas_tile.mxu0_matmul"(%a, %b)
      : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    %a1_factor = "atlas_tile.splat"() {bits = 16128 : i32} : () -> tensor<32x32xbf16> loc("a1")
    %a1 = "atlas_tile.binary"(%bf, %a1_factor) {kind = "mul"}
      : (tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16> loc("a1")
    %a2_factor = "atlas_tile.splat"() {bits = 16000 : i32} : () -> tensor<32x32xbf16> loc("a2")
    %a2 = "atlas_tile.binary"(%bf, %a2_factor) {kind = "mul"}
      : (tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16> loc("a2")
    %left = "atlas_tile.pack_fp8"(%a1) {scale_code = 127 : i32}
      : (tensor<32x32xbf16>) -> tensor<32x32xf8E4M3FN> loc("left")
    %right = "atlas_tile.pack_fp8"(%a2) {scale_code = 128 : i32}
      : (tensor<32x32xbf16>) -> tensor<32x32xf8E4M3FN> loc("right")
    return %left, %right : tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>
  }
}"""
        virtual = self.opt(source, "--lower-atlas-tile-to-virtual", "--mlir-print-debuginfo").stdout
        machine = self.opt(virtual, "--atlas-compile=mxu-pack-relayout=false", "--mlir-print-debuginfo").stdout.encode()
        image = subprocess.check_output([BIN / "atlas-emit", "--raw-le32", "-"], input=machine)
        word_map = json.loads(subprocess.check_output([BIN / "atlas-emit", "--map-json", "-"], input=machine))
        with patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            compiler = runpy.run_path(str(ROOT / "tools/compile.py"))
        sites = compiler["vector_sites"](word_map, image)
        design = load_design(Path(os.environ["MERLIN_OOT_DESIGN"]))
        check = compiler["check_image"]
        scales = {"left": 127, "right": 128}
        immediates = {"a1": 16128, "a2": 16000}
        binary_sites = {k: ("VMUL_BF16", 1, v) for k, v in immediates.items()}
        options = dict(mappings=(), residency=(), pack_scales=scales, binary_sites=binary_sites, sites=sites)
        _, _, packs, factors = check(design, image, {"VFP8PACK": 2, "VLI_ALL": 2, "VMUL_BF16": 2}, **options)
        self.assertEqual({key: row["immediate_bits"] for key, row in factors.items()}, immediates)
        self.assertEqual({key: row["scale_code"] for key, row in packs.items()}, scales)
        wrong = {**binary_sites, "a1": ("VMUL_BF16", 0, immediates["a1"])}
        with self.assertRaisesRegex(ValueError, "no matching immediate"):
            check(design, image, {}, **{**options, "binary_sites": wrong})

        words = [word for (word,) in struct.iter_unpack("<I", image)]
        instructions = design.isa["instructions"]
        altered = words.copy()
        for key, other in (("a1", "a2"), ("a2", "a1")):
            index = factors[key]["load_word"]
            name, args = isa.decode(instructions, words[index])
            altered[index] = isa.encode(instructions, name, {**args, "immediate": immediates[other]})
        with self.assertRaisesRegex(ValueError, "VLI_ALL immediate differs from verified source"):
            check(design, struct.pack(f"<{len(altered)}I", *altered), {}, **options)

        altered = words.copy()
        index = factors["a1"]["word"]
        name, args = isa.decode(instructions, words[index])
        _, other = isa.decode(instructions, words[factors["a2"]["word"]])
        altered[index] = isa.encode(instructions, name, {**args, "rhs": other["rhs"]})
        with self.assertRaisesRegex(ValueError, "VMUL_BF16 has no matching immediate"):
            check(design, struct.pack(f"<{len(altered)}I", *altered), {}, **options)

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
            compiler["vector_sites"](word_map, swapped)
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
