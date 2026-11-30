"""tools/check_dma_ring.py: launch n issues only after launch n - WINDOW is known complete."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_dma_ring  # noqa: E402

WINDOW = json.loads((ROOT / "runtime/selected-host-map.json").read_text())["dma_command_slots"] - 1
HALT, NOP = 0x00000073, 0x00000013


def dma(channel: int, store: bool = False) -> int:
    # reg x4, DRAM x7, size x9; the check reads only the channel and direction.
    return (int(store) << 25) | (9 << 20) | (7 << 15) | (channel << 12) | (4 << 7) | 0x7b


def wait(channel: int) -> int:
    return 0x0200007f | (channel << 12)


def branch(words: int, lhs: int = 1, rhs: int = 2) -> int:
    """BNE lhs, rhs to `words` instruction words away (two displacement units per word)."""
    imm = (2 * words) & 0x1fff
    return ((imm >> 12 & 1) << 31) | ((imm >> 5 & 63) << 25) | (rhs << 20) | (lhs << 15) | (1 << 12) \
        | ((imm >> 1 & 15) << 8) | ((imm >> 11 & 1) << 7) | 0x63


def check(words: list[int]) -> dict:
    return check_dma_ring.check_binary(b"".join(word.to_bytes(4, "little") for word in words))


def elf(symbols: dict[str, list[int]]) -> bytes:
    """A minimal 64-bit little-endian ELF: one data section holding each symbol's words, and a symbol table."""
    data, entries, names = b"", [b"\0" * 24], b"\0"
    for name, words in symbols.items():
        body = b"".join(word.to_bytes(4, "little") for word in words)
        entries.append(struct.pack("<IBBHQQ", len(names), 1, 0, 1, 0x1000 + len(data), len(body)))
        names += name.encode() + b"\0"
        data += body
    table = b"".join(entries)
    offsets = [64, 64 + len(data), 64 + len(data) + len(table)]
    shoff = offsets[2] + len(names)
    header = b"\x7fELF\x02\x01\x01" + b"\0" * 9 + struct.pack("<HHIQQQIHHHHHH", 2, 243, 1, 0, 0, shoff, 0, 64, 0, 0,
                                                              64, 4, 0)
    sections = [b"\0" * 64,
                struct.pack("<IIQQQQIIQQ", 0, 1, 2, 0x1000, offsets[0], len(data), 0, 0, 4, 0),
                struct.pack("<IIQQQQIIQQ", 0, 2, 0, 0, offsets[1], len(table), 3, 1, 8, 24),
                struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, offsets[2], len(names), 0, 0, 1, 0)]
    return header + data + table + names + b"".join(sections)


class DMARingCheckTest(unittest.TestCase):
    def assert_refused(self, words: list[int], word: int, reason: str) -> None:
        result = check(words)
        self.assertEqual((result["status"], result["word"]), ("REFUSED", word), result)
        self.assertIn(reason, result["reason"])

    def test_window_is_the_declared_command_slots_less_one(self) -> None:
        self.assertEqual(WINDOW, 7)
        self.assertEqual(check_dma_ring.launch_window(), WINDOW)

    def test_a_window_of_launches_may_be_in_flight_and_one_more_may_not(self) -> None:
        for count in (WINDOW, WINDOW + 1):
            with self.subTest(count=count):
                words = [dma(channel) for channel in range(count)] + [wait(channel) for channel in range(count)] + [HALT]
                if count == WINDOW:
                    self.assertEqual(check(words), dict(status="PASS", launches=count, window=WINDOW))
                else:
                    self.assert_refused(words, WINDOW, f"launch {WINDOW} earlier (word 0, channel 0)")

    def test_formal_counterexample_order(self) -> None:
        # An old store stays live while each later command is waited on, so at
        # most two are pending, yet the launch one window later wraps onto it.
        later = [word for _ in range(WINDOW) for word in (dma(1), wait(1))]
        self.assert_refused([dma(0, store=True)] + later + [wait(0), HALT], 2 * WINDOW - 1, "not known complete")
        safe = [dma(0, store=True)] + later[:-2] + [wait(0)] + later[-2:] + [HALT]
        self.assertEqual(check(safe)["status"], "PASS")

    def test_waiting_for_the_launch_one_window_earlier_keeps_any_stream_legal(self) -> None:
        words = []
        for n in range(4 * WINDOW):
            if n >= WINDOW:
                words.append(wait((n - WINDOW) % 8))
            words.append(dma(n % 8))
        words += [wait(n % 8) for n in range(3 * WINDOW, 4 * WINDOW)] + [HALT]
        self.assertEqual(check(words)["status"], "PASS")
        words.remove(wait(0))  # The first wait, for launch zero.
        self.assert_refused(words, WINDOW, "word 0, channel 0")

    def test_every_exit_must_establish_every_launch(self) -> None:
        # Programs run one after another, so a live launch at ECALL or at the
        # last word would count toward the next program's window.
        self.assert_refused([dma(0), HALT], 1, "program ends while the DMA launch at word 0")
        self.assert_refused([dma(0)], 1, "program ends")
        self.assertEqual(check([dma(0), wait(0), HALT])["status"], "PASS")

    def test_one_wait_cannot_establish_two_launches_on_a_channel(self) -> None:
        self.assert_refused([dma(0), dma(0), wait(0), HALT], 3, "program ends")

    def test_loop_iterations_count_toward_the_window(self) -> None:
        body = [dma(1), wait(1), branch(-2), NOP]
        self.assert_refused([dma(0, store=True)] + body + [wait(0), HALT], 1, "not known complete")
        self.assertEqual(check([dma(0, store=True), wait(0)] + body + [HALT])["status"], "PASS")

    def test_a_delay_slot_runs_on_both_paths(self) -> None:
        # The launch in the branch's delay slot also runs when the branch skips its wait.
        self.assert_refused([branch(3), dma(0), wait(0), HALT], 3, "program ends while the DMA launch at word 1")
        self.assertEqual(check([branch(3), dma(0), NOP, wait(0), HALT])["status"], "PASS")

    def test_a_branch_on_one_register_goes_one_way(self) -> None:
        # BEQ x0, x0 always jumps over the halt that would leave the launch live; BNE x0, x0 never does.
        beq = branch(4, lhs=0, rhs=0) & ~(1 << 12)
        self.assertEqual(check([beq, dma(0), HALT, NOP, wait(0), HALT])["status"], "PASS")
        self.assert_refused([branch(4, lhs=0, rhs=0), dma(0), HALT, NOP, wait(0), HALT], 2, "program ends")

    def test_an_indirect_jump_is_refused(self) -> None:
        jalr = (1 << 15) | 0x67
        self.assert_refused([jalr, NOP, HALT], 0, "JALR")

    def test_cli_reads_words_hex_and_elf_images(self) -> None:
        good = [dma(0), wait(0), HALT]
        bad = [dma(channel) for channel in range(WINDOW + 1)] + [wait(channel) for channel in range(WINDOW + 1)] + [HALT]
        image = "atlas_image_" + hashlib.sha256(b"".join(w.to_bytes(4, "little") for w in good)).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "good.bin").write_bytes(b"".join(w.to_bytes(4, "little") for w in good))
            (folder / "bad.hex").write_text("".join(f"{w:08x}\n" for w in bad))
            (folder / "kit.elf").write_bytes(elf({image: good, "atlas_program": bad, "other": [0]}))

            def cli(*paths: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run([sys.executable, str(ROOT / "tools/check_dma_ring.py"), *paths],
                                      cwd=folder, capture_output=True, text=True, timeout=60)

            result = cli("good.bin")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("PASS good.bin: 1 DMA launch instructions, window 7", result.stdout)
            result = cli("good.bin", "bad.hex", "kit.elf")
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertEqual([line.split()[0] + " " + line.split()[1].rstrip(":") for line in result.stdout.splitlines()],
                             ["PASS good.bin", "REFUSED bad.hex", f"PASS kit.elf:{image}",
                              "REFUSED kit.elf:atlas_program"])
            self.assertEqual(cli("missing.bin").returncode, 2)


class DeploymentRingCheckTest(unittest.TestCase):
    def test_deployment_refuses_an_image_that_breaks_the_order_rule(self) -> None:
        from atlas_mlir_native.provider_deployment import _check_dma_ring

        refusals = []
        with tempfile.TemporaryDirectory() as folder:
            good, bad = Path(folder) / "good.bin", Path(folder) / "bad.bin"
            good.write_bytes(b"".join(w.to_bytes(4, "little") for w in [dma(0), wait(0), HALT]))
            bad.write_bytes(b"".join(w.to_bytes(4, "little") for w in [dma(0), HALT]))
            _check_dma_ring([good], lambda *args: refusals.append(args))
            self.assertEqual(refusals, [])
            _check_dma_ring([good, bad], lambda *args: refusals.append(args))
        [(message, status)] = refusals
        self.assertEqual(status, "unqualified_target")
        self.assertIn("REFUSED", message)
        self.assertIn("bad.bin", message)

    def test_installed_wheel_layout_finds_the_check(self) -> None:
        """The wheel's layout (pyproject wheel.packages and CMakeLists.txt's share/ install), outside the source."""
        import os
        import shutil

        with tempfile.TemporaryDirectory() as folder:
            site = Path(folder) / "site-packages"
            for package in ("atlas_mlir", "atlas_mlir_native"):
                shutil.copytree(ROOT / "python" / package, site / package,
                                ignore=shutil.ignore_patterns("__pycache__"))
            share = site / "atlas_mlir/share"
            (share / "tools").mkdir(parents=True)
            for script in (ROOT / "tools").glob("*.py"):
                shutil.copy2(script, share / "tools")
            (share / "docs").mkdir()
            shutil.copy2(ROOT / "docs/selected-variant-inventory.json", share / "docs")
            shutil.copytree(ROOT / "runtime", share / "runtime", ignore=lambda _, names: [
                name for name in names if Path(name).suffix not in {"", ".c", ".h", ".json", ".S", ".ld"}])
            # The install hook's build record, and the Requires-Dist metadata the wheel carries instead of pyproject.
            subprocess.run([sys.executable, "-B", str(ROOT / "ci/write_build_record.py"), "--package",
                            str(site / "atlas_mlir"), "--revision", "0" * 40, "--dirty", "0", "--llvm", "0",
                            "--compiler", "test"], check=True)
            import tomllib
            project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
            requires = [f"Requires-Dist: {line}" for line in project["dependencies"]]
            requires += [f'Requires-Dist: {line}; extra == "capture"'
                         for line in project["optional-dependencies"]["capture"]]
            info = site / f"atlas_mlir-{project['version']}.dist-info"
            info.mkdir()
            (info / "METADATA").write_text("\n".join(["Metadata-Version: 2.1", "Name: atlas-mlir",
                                                      f"Version: {project['version']}", *requires]) + "\n")
            good, bad = Path(folder) / "good.bin", Path(folder) / "bad.bin"
            good.write_bytes(b"".join(w.to_bytes(4, "little") for w in [dma(0), wait(0), HALT]))
            bad.write_bytes(b"".join(w.to_bytes(4, "little") for w in [dma(0), HALT]))
            # Only the installed copy and the dependencies outside the source tree are importable.
            path = [str(site)] + [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                                  if entry and not Path(entry).resolve().is_relative_to(ROOT)]
            env = {key: value for key, value in os.environ.items() if key != "ATLAS_ROOT"}
            env["PYTHONPATH"] = os.pathsep.join(path)
            probe = """import sys
from pathlib import Path
from atlas_mlir_native import provider_deployment
assert Path(provider_deployment.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
refusals = []
for image in sys.argv[2:]:
    provider_deployment._check_dma_ring([image], lambda *args: refusals.append(args))
    print(repr(refusals.pop()) if refusals else "ACCEPTED")
"""
            result = subprocess.run([sys.executable, "-B", "-c", probe, str(site), str(good), str(bad)], cwd=folder,
                                    env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        accepted, refused = result.stdout.splitlines()
        self.assertEqual(accepted, "ACCEPTED")
        self.assertIn("unqualified_target", refused)
        self.assertIn("REFUSED", refused)
        self.assertIn("bad.bin", refused)


if __name__ == "__main__":
    unittest.main()
