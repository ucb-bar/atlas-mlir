"""tools/check_dma_ring.py: launch n issues only after launch n - WINDOW is known complete."""

from __future__ import annotations

import json
from pathlib import Path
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


class DMARingCheckTest(unittest.TestCase):
    def assert_refused(self, words: list[int], word: int, reason: str) -> None:
        result = check(words)
        self.assertEqual((result["status"], result["word"]), ("REFUSED", word), result)
        self.assertIn(reason, result["reason"])

    def test_a_window_of_launches_may_be_in_flight_and_one_more_may_not(self) -> None:
        for count in (WINDOW, WINDOW + 1):
            with self.subTest(count=count):
                words = [dma(channel) for channel in range(count)] + [wait(channel) for channel in range(count)] + [HALT]
                if count == WINDOW:
                    self.assertEqual(check(words)["status"], "PASS")
                else:
                    self.assert_refused(words, WINDOW, f"launch {WINDOW} earlier (word 0, channel 0)")

    def test_formal_counterexample_order(self) -> None:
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

    def test_every_exit_must_establish_every_launch(self) -> None:
        self.assert_refused([dma(0), HALT], 1, "program ends while the DMA launch at word 0")
        self.assert_refused([dma(0)], 1, "program ends")

    def test_one_wait_cannot_establish_two_launches_on_a_channel(self) -> None:
        self.assert_refused([dma(0), dma(0), wait(0), HALT], 3, "program ends")

    def test_loop_iterations_count_toward_the_window(self) -> None:
        body = [dma(1), wait(1), branch(-2), NOP]
        self.assert_refused([dma(0, store=True)] + body + [wait(0), HALT], 1, "not known complete")
        self.assertEqual(check([dma(0, store=True), wait(0)] + body + [HALT])["status"], "PASS")

    def test_a_delay_slot_runs_on_both_paths(self) -> None:
        self.assert_refused([branch(3), dma(0), wait(0), HALT], 3, "program ends while the DMA launch at word 1")
        self.assertEqual(check([branch(3), dma(0), NOP, wait(0), HALT])["status"], "PASS")

    def test_a_terminal_redirect_requires_a_delay_slot(self) -> None:
        self.assert_refused([NOP, branch(-1)], 1, "redirect is missing its delay slot")

    def test_a_delay_slot_cannot_hold_a_redirect_or_a_halt(self) -> None:
        for word in (branch(1), HALT):
            with self.subTest(word=word):
                self.assert_refused([branch(2), word, HALT], 1, "a delay slot holds a redirect or a halt")

    def test_an_undecodable_delay_slot_is_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "bad.bin"
            image.write_bytes(branch(2).to_bytes(4, "little") + b"\xff" * 4)
            result = subprocess.run([sys.executable, check_dma_ring.__file__, str(image)],
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertTrue(result.stdout.startswith(f"UNREADABLE {image}: word 1:"), result.stdout)

    def test_a_branch_on_one_register_goes_one_way(self) -> None:
        beq = branch(4, lhs=0, rhs=0) & ~(1 << 12)
        self.assertEqual(check([beq, dma(0), HALT, NOP, wait(0), HALT])["status"], "PASS")
        self.assert_refused([branch(4, lhs=0, rhs=0), dma(0), HALT, NOP, wait(0), HALT], 2, "program ends")

    def test_an_indirect_jump_is_refused(self) -> None:
        jalr = (1 << 15) | 0x67
        self.assert_refused([jalr, NOP, HALT], 0, "JALR")

class DeploymentRingCheckTest(unittest.TestCase):
    def test_deployment_refuses_an_image_that_breaks_the_order_rule(self) -> None:
        from atlas_mlir_native.provider_deployment import _check_dma_ring

        refusals = []
        with tempfile.TemporaryDirectory() as folder:
            good, bad = Path(folder) / "good.bin", Path(folder) / "bad.bin"
            good.write_bytes(b"".join(w.to_bytes(4, "little") for w in [dma(0), wait(0), HALT]))
            bad.write_bytes(b"".join(w.to_bytes(4, "little") for w in [dma(0), HALT]))
            _check_dma_ring([good, bad], lambda *args: refusals.append(args))
        [(message, status)] = refusals
        self.assertEqual(status, "unqualified_target")
        self.assertIn("REFUSED", message)
        self.assertIn("bad.bin", message)

    def test_installed_wheel_layout_finds_the_check(self) -> None:
        import shutil
        from unittest.mock import patch

        from atlas_mlir import toolchain
        from atlas_mlir_native import provider_deployment

        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "site-packages" / "atlas_mlir"
            share = package / "share"
            for name in ("tools/compile_atlas_linalg_tile.py", "tools/check_dma_ring.py",
                         "tools/check_program_decode.py", "tools/check_variant_inventory.py",
                         "docs/selected-variant-inventory.json", "runtime/selected-host-map.json"):
                dest = share / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, dest)
            bad = Path(folder) / "bad.bin"
            bad.write_bytes(b"".join(w.to_bytes(4, "little") for w in [dma(0), HALT]))
            refusals = []
            with (patch.object(toolchain, "PACKAGE", package),
                  patch.object(toolchain, "SOURCE_ROOT", Path(folder)),
                  patch.dict("os.environ", {"ATLAS_ROOT": ""}),
                  patch.object(provider_deployment.subprocess, "run", wraps=provider_deployment.subprocess.run) as scan):
                provider_deployment._check_dma_ring([bad], lambda *args: refusals.append(args))
        self.assertEqual(scan.call_args.args[0][2], str(share / "tools/check_dma_ring.py"))
        [(message, _)] = refusals
        self.assertIn(f"REFUSED {bad} word 1: program ends", message)


if __name__ == "__main__":
    unittest.main()
