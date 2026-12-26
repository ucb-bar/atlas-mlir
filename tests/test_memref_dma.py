"""Check a stock Affine transfer region through the native Atlas emitter."""

import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin")).resolve()
PENGUIN = os.environ.get("MERLIN_PENGUIN_PERFMODEL")
DESIGN = os.environ.get("MERLIN_OOT_DESIGN")
FACTS = os.environ.get("MERLIN_ATLAS_FACTS")
EXAMPLE = ROOT / "examples/handoff/memref_dma"
DRAM = 0x90000000
OUTPUT_OFFSET = 0x2000


@unittest.skipUnless(DESIGN and FACTS and (BIN / "atlas-emit").is_file(),
                     "set MERLIN_OOT_DESIGN and MERLIN_ATLAS_FACTS and build Atlas native tools")
class AtlasMemRefDMA(unittest.TestCase):
    def setUp(self):
        helper = tempfile.TemporaryDirectory()
        self.addCleanup(helper.cleanup)
        self.work = Path(helper.name)

    def prepare(self, path, *, overlap=False):
        checked = self.work / (path.stem + ("-overlap" if overlap else "-checked"))
        options = ["--overlap"] if overlap else []
        subprocess.run([sys.executable, "-m", "merlin.cli", "schedule", "dma", path, "--host", *options,
                        "--external-buffers-disjoint", "--out", checked],
                       check=True, capture_output=True, text=True)
        return checked / "dma.mlir"

    def compile(self, path, name, output=None):
        image = self.work / name
        output_base = DRAM + OUTPUT_OFFSET if output is None else output
        args = [sys.executable, ROOT / "tools/compile_memref_dma.py", path, "--design", DESIGN,
                "--facts", FACTS, "--commands", Path(DESIGN).parent / "cca.json", "--native-bin", BIN,
                "--bind", f"0={DRAM:#x}", f"1={output_base:#x}", "--out", image]
        return subprocess.run(args, capture_output=True, text=True), image

    def test_checked_addresses_compile_and_aliased_bindings_are_refused(self):
        source = self.prepare(EXAMPLE / "two_slots.mlir")
        result, image = self.compile(source, "checked")
        self.assertEqual(result.returncode, 0, result.stderr)
        proof = json.loads((image / "dma.json").read_text())
        self.assertEqual(proof["peak_pending"], 2)
        self.assertEqual(proof["ring"], {"status": "PASS"})
        writes = [event["dram_byte"] for event in proof["events"] if event["op"] == "store"]
        self.assertEqual(writes, [DRAM + OUTPUT_OFFSET + index * 1024 for index in range(4)])
        for name, at, reason in (("alias", DRAM, "disjoint"), ("misaligned", DRAM + OUTPUT_OFFSET + 4, "aligned")):
            with self.subTest(name=name):
                refused, path = self.compile(source, name, at)
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn(reason, refused.stderr)
                self.assertFalse(path.exists())

    def test_store_before_load_completion_is_refused(self):
        text = (EXAMPLE / "two_slots.mlir").read_text()
        text = text.replace("      affine.dma_wait %read_tag[0], %size : memref<2xi32>\n", "")
        source = self.work / "early.mlir"
        source.write_text(text)
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.prepare(source)
        self.assertIn("conflicts with an outstanding DMA transfer", error.exception.stderr)

    def test_conflicting_load_and_store_keep_the_original_order(self):
        text = (EXAMPLE / "one_outstanding.mlir").read_text()
        # The first store now changes the caller bytes read by the next load.
        text = text.replace("%output[%step * 512]", "%source[%step * 512 + 256]")
        source = self.work / "write_before_read.mlir"
        source.write_text(text)
        checked = self.prepare(source)
        optimized = self.prepare(source, overlap=True)
        proof = json.loads((optimized.parent / "dma-proof.json").read_text())
        self.assertEqual(proof["optimization"]["status"], "unchanged")
        self.assertEqual(proof["peak_pending"], 1)
        self.assertEqual(checked.read_bytes(), optimized.read_bytes())

    def test_scalar_compute_refuses_flags_and_direct_ddr_access(self):
        text = (EXAMPLE / "scalar_update.mlir").read_text()
        cases = (
            ("overflow", text.replace("%value, %bias : i32", "%value, %bias overflow<nsw> : i32"),
             "wrapping i32"),
            ("ddr", text.replace("%tiles[0, %i] : memref<2x256xi32, 1>\n        %adjusted",
                                 "%source[%i] : memref<1024xi32>\n        %adjusted"), "private VMEM"),
        )
        for name, payload, reason in cases:
            with self.subTest(name=name):
                source = self.work / f"{name}.mlir"
                source.write_text(payload)
                result, image = self.compile(self.prepare(source), name)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertFalse(image.exists())

    @unittest.skipUnless(PENGUIN, "set MERLIN_PENGUIN_PERFMODEL to the Atlas RTL-numerics executable")
    def test_both_orders_preserve_full_guarded_dram(self):
        from atlas_mlir.exactness.penguin_model import verify_runner

        verify_runner(PENGUIN)
        for name, addend in (("one_outstanding", 0), ("scalar_update", 23)):
            with self.subTest(name=name):
                self.check_both_orders(name, addend)

    def check_both_orders(self, example, addend):
        guard = 32
        payload = 4096
        cycles = []
        for name, overlap in (("serial", False), ("automatic", True)):
            checked = self.prepare(EXAMPLE / f"{example}.mlir", overlap=overlap)
            proof = json.loads((checked.parent / "dma-proof.json").read_text())
            self.assertEqual(proof["peak_pending"], 1 + int(overlap))
            result, image = self.compile(checked, f"{example}-{name}")
            self.assertEqual(result.returncode, 0, result.stderr)
            compiled = json.loads((image / "dma.json").read_text())
            self.assertEqual(compiled["scalar_loads"], 32 if addend else 0)
            self.assertEqual(compiled["scalar_stores"], 32 if addend else 0)
            for seed in (73, 401):
                initial = Random(seed).randbytes(OUTPUT_OFFSET + payload + 2 * guard)
                expected = bytearray(initial)
                expected[OUTPUT_OFFSET + guard:OUTPUT_OFFSET + guard + payload] = initial[guard:guard + payload]
                if addend:
                    for panel in range(4):
                        for lane in range(8):
                            start = OUTPUT_OFFSET + guard + 1024 * panel + 4 * lane
                            value = int.from_bytes(expected[start:start + 4], "little")
                            expected[start:start + 4] = ((value + addend) & 0xffffffff).to_bytes(4, "little")
                (image / "initial.bin").write_bytes(initial)
                subprocess.run([PENGUIN, "program.bin", "--seed", str(seed), "--max-cycles", "50000",
                                "--dram", f"initial.bin@{DRAM - guard:#x}",
                                "--dump-dram", f"actual.bin@{DRAM - guard:#x}:{len(initial)}",
                                "--json", "run.json", "-o", "trace.log"],
                               cwd=image, check=True, capture_output=True)
                timing = json.loads((image / "run.json").read_text())
                self.assertEqual((timing["hardware"], timing["numerics"], timing["halt"]), ("atlas", "rtl", "ecall"))
                self.assertEqual((image / "actual.bin").read_bytes(), expected)
                if seed == 73:
                    cycles.append(timing["cycles"])
        self.assertLess(cycles[1], cycles[0])


if __name__ == "__main__":
    unittest.main()
