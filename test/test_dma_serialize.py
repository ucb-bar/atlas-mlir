"""Opt-in dma-serialize keeps at most one explicit DMA in flight, and the stream verifier enforces it."""
import os
import re
import subprocess
import unittest
from pathlib import Path

from test_blocked_reuse import BIN, generate, scalar_plan


def compile_text(virtual, options):
    run = subprocess.run([str(BIN/'atlas-opt'), f'--atlas-compile={options}', '-'],
                         input=virtual, capture_output=True, text=True, timeout=120)
    return run


def launches_with_pending(machine):
    """Walk the emitted stream: count DMA launches issued while another transfer is unwaited."""
    pending, overlapped = set(), 0
    for line in machine.splitlines():
        op = re.search(r'"atlas\.(dma|dma_wait)"', line)
        if not op:
            continue
        channel = re.search(r'channel = (\d+)', line)
        if op.group(1) == 'dma':
            overlapped += bool(pending)
            pending.add(int(channel.group(1)))
        else:
            pending.discard(int(channel.group(1)))
    return overlapped


class DMASerializeTest(unittest.TestCase):
    def test_serialized_stream_has_no_overlapping_launch_and_verifies(self):
        _, virtual = generate(scalar_plan(96, 64, 768))
        default = compile_text(virtual, 'program-size-limit-bytes=65536')
        serial = compile_text(virtual, 'program-size-limit-bytes=65536 dma-serialize=true')
        self.assertEqual(default.returncode, 0, default.stderr[-2000:])
        self.assertEqual(serial.returncode, 0, serial.stderr[-2000:])
        self.assertGreater(launches_with_pending(default.stdout), 0)
        self.assertEqual(launches_with_pending(serial.stdout), 0)
        self.assertIn('atlas.dma_serialized', serial.stdout.split('\n', 1)[0])
        self.assertNotIn('atlas.dma_serialized', default.stdout.split('\n', 1)[0])
        timing = subprocess.run([str(BIN/'atlas-opt'), '--verify-atlas-timing', '-'], input=serial.stdout,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(timing.returncode, 0, timing.stderr[-2000:])

    def test_verifier_rejects_overlap_in_a_serialized_stream(self):
        _, virtual = generate(scalar_plan(96, 64, 768))
        default = compile_text(virtual, 'program-size-limit-bytes=65536')
        marked = default.stdout.replace('module attributes {', 'module attributes {atlas.dma_serialized, ', 1)
        check = subprocess.run([str(BIN/'atlas-opt'), '--verify-atlas-machine-stream', '-'], input=marked,
                               capture_output=True, text=True, timeout=60)
        self.assertNotEqual(check.returncode, 0)
        self.assertIn('launches a DMA while another may be in flight in a dma-serialized stream', check.stderr)


if __name__ == '__main__':
    unittest.main()
