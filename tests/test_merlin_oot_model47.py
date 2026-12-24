"""Run the two-instruction K64 recurrence on the pinned penguin-perfmodel."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin")).resolve()


@unittest.skipUnless(os.environ.get("ATLAS_PENGUIN_ROOT") and (BIN / "atlas-opt").is_file(),
                     "set ATLAS_PENGUIN_ROOT and build the native tools")
class OrderedContinuationModelTest(unittest.TestCase):
    def test_retained_and_published_partials_match_all_bf16_words(self):
        import torch

        runtime_source = ROOT / "python/atlas_mlir/exactness"
        sys.path[:0] = [str(runtime_source), str(ROOT / "python")]
        from sources import bind
        bind(runtime_source, ROOT)
        import penguin_model
        from atlas_mlir_native.layout import pack_bf16_pair_halves
        from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane

        self.assertEqual(penguin_model.penguin_identity()["numerics"], "rtl")
        torch.set_num_threads(1)
        rng = random.Random(702)
        # Non-symmetric signed operands exercise both 16-column BF16 halves.
        codes = (0, 8, 30, 44, 53, 55, 56, 68, 162, 181, 184, 193)
        a0, w, a1 = [tuple(tuple(rng.choice(codes) for _ in range(32)) for _ in range(32))
                      for _ in range(3)]
        first = [mxu1_cap448_lane(row, col) for row in a0 for col in w]
        second = [mxu1_cap448_lane(a1[i], w[j], first[32 * i + j]) for i in range(32) for j in range(32)]
        def pack(words):
            return pack_bf16_pair_halves(struct.pack("<1024H", *words))

        example = (ROOT / "examples/handoff/merlin_tile/continuation.mlir").read_text()
        for publish_intermediate in (False, True):
            with self.subTest(publish_intermediate=publish_intermediate), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                source = example
                expected = [pack(second)]
                if publish_intermediate:
                    source = source.replace(" -> tensor<32x32xbf16> {",
                                            " -> (tensor<32x32xbf16>, tensor<32x32xbf16>) {")
                    source = source.replace("return %second : tensor<32x32xbf16>",
                                            "return %second, %first : tensor<32x32xbf16>, tensor<32x32xbf16>")
                    expected.append(pack(first))
                subprocess.run([BIN / "atlas-opt", "-", "--lower-atlas-tile-to-virtual=abi-report=abi.json",
                                "--reuse-atlas-immutable-weights", "--atlas-compile-unscheduled",
                                "-o", "machine.mlir"], cwd=work, input=source, text=True, check=True)
                words = subprocess.check_output([BIN / "atlas-emit", work / "machine.mlir"], text=True)
                image = b"".join(struct.pack("<I", int(word, 16)) for word in words.splitlines())
                abi = json.loads((work / "abi.json").read_bytes())
                base = abi["inputs"][0]["address"]
                extent = abi["outputs"][-1]["address"] - base + 2048 + 64
                memory = bytearray(rng.randbytes(extent))
                for row, tile in zip(abi["inputs"], (a0, w, a1), strict=True):
                    start = row["address"] - base
                    memory[start:start + row["bytes"]] = b"".join(bytes(r) for r in tile)
                run, actual = penguin_model.run_at(image, base, memory, interlocked=True, max_cycles=1_000_000,
                                                   scratch=work)
                self.assertTrue(run.halted and run.halt in ("ebreak", "ecall"), (run.stop, run.halt, run.error))
                for row, data in zip(abi["outputs"], expected, strict=True):
                    start = row["address"] - base
                    memory[start:start + row["bytes"]] = data
                self.assertEqual(actual, bytes(memory))


if __name__ == "__main__":
    unittest.main()
