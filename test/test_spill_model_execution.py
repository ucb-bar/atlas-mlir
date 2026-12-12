"""Spill execution on penguin-perfmodel, the Atlas reference (requires ATLAS_PENGUIN_ROOT), separate from RTL checks.

Ported from npu_model (numerics="rtl"; the MXU cases used randomize_init seed 187). penguin-perfmodel starts the
registers and MXU buffers from penguin_model.REGISTER_SEED instead, and VMEM is filled with 0xCD as before.
"""

import json
import os
import sys
import unittest

import penguin_model

from test_mxu_spilling import (
    mxu_diamond,
    mxu_diamond_inputs,
    mxu_inputs,
    mxu_loop,
    mxu_loop_inputs,
    mxu_pressure,
)
from test_spill_resources import (
    block_pressure,
    entry_pressure,
    fp8_block_pressure,
    scalar_pressure,
)
from test_virtual_spilling import ROOT, compile_program, pressure

DRAM_BASE = 0x90000000


def execute(binary, regions):
    """Run binary with regions preloaded; dump DRAM from DRAM_BASE through the last region (at least 0x21900 bytes)."""
    length = max(0x21900, *(address + len(data) - DRAM_BASE for address, data in regions))
    return penguin_model.run_program(binary, dram=regions, dump_dram=[(DRAM_BASE, length)], max_cycles=500000,
                                     interlocked=True)


@unittest.skipUnless(os.environ.get('ATLAS_PENGUIN_ROOT'), 'ATLAS_PENGUIN_ROOT is unset')
class SpillModelExecutionTest(unittest.TestCase):
    def test_mxu_spills_restore_before_continuation_on_both_units(self):

        from tools.check_program_decode import decode_binary

        self.assertEqual(penguin_model.penguin_identity()['numerics'], 'rtl')
        inventory = json.loads((ROOT / 'docs/selected-variant-inventory.json').read_text())
        if True:
            cases = [(unit, continuation, reset, iterations, None)
                     for unit in (0, 1)
                     for continuation, reset, iterations in ((False, False, 0), (True, False, 0),
                                                             (True, True, 0), (True, False, 1),
                                                             (True, False, 3))]
            cases += [(None, True, False, 0, take) for take in (0, 1, 2, 3)]
            for unit, continuation, reset, iterations, take in cases:
                with self.subTest(unit=unit, continuation=continuation, reset=reset, iterations=iterations, take=take):
                    if take is None:
                        tiles, outputs = mxu_inputs(continuation, reset=reset)
                        source = mxu_loop(unit, iterations) if iterations else mxu_pressure(unit, continuation=continuation, reset=reset)
                        if iterations:
                            tiles, outputs = mxu_loop_inputs(iterations)
                    else:
                        source = mxu_diamond()
                        tiles, outputs = mxu_diamond_inputs(take)
                    _, emitted = compile_program(source)
                    binary = b''.join(row['word_u32'].to_bytes(4, 'little') for row in emitted['instructions'])
                    decode_binary(inventory, binary)  # the selected decoder admits every emitted word
                    initial = bytearray((i*17+43) % 256 for i in range(0x21900))
                    for i, tile in enumerate(tiles):
                        initial[i*2048:i*2048+len(tile)] = tile
                    if take is not None:
                        initial[0x10000:0x10400] = take.to_bytes(4, 'little') + bytes(1020)
                    expected = bytearray(initial)
                    for i, data in enumerate(outputs):
                        expected[0x20000+i*2048:0x20800+i*2048] = data
                    # The outputs may extend past the preload (the diamond cases do): dump through the last one.
                    run = execute(binary, [(DRAM_BASE, bytes(initial)), (DRAM_BASE + len(initial),
                                                                         bytes(len(expected) - len(initial)))])
                    self.assertTrue(run.halted, f'{run.stop} {run.halt} {run.error}')
                    self.assertEqual(run.dram[0][:len(expected)], bytes(expected))

    def test_spill_programs_execute_with_preserved_inputs_and_guards(self):

        sys.path.insert(0, str(ROOT))
        try:
            from tools.check_program_decode import decode_binary
        finally:
            sys.path.pop(0)

        self.assertEqual(penguin_model.penguin_identity()['numerics'], 'rtl')
        inventory = json.loads((ROOT / 'docs/selected-variant-inventory.json').read_text())
        cases = [('bf16', pressure(), 32), ('block-loop', block_pressure(True), 16),
                 ('scalar', scalar_pressure(), 2), ('scalar-loop', scalar_pressure(True), 2),
                 ('entry', entry_pressure(), 2), ('entry-i1', entry_pressure(True), 2),
                 ('fp8-loop', fp8_block_pressure(), 33)]
        if True:
            for name, source, count in cases:
                with self.subTest(case=name):
                    _, emitted = compile_program(source)
                    binary = b''.join(row['word_u32'].to_bytes(4, 'little') for row in emitted['instructions'])
                    decode_binary(inventory, binary)  # the selected decoder admits every emitted word
                    size = 1024 if name == 'fp8-loop' else 2048
                    tiles = [bytes((j*17+i*29) % 256 for j in range(size)) for i in range(count)]
                    inputs = [(0x90000000+i*2048, tile) for i, tile in enumerate(tiles)]
                    if name == 'block-loop':
                        inputs.append((0x9001f800, bytes([73])*1024))
                    if name.startswith('scalar'):
                        inputs.append((0x90010000, (1).to_bytes(4, 'little')+bytes(1020)))
                    if name.startswith('entry'):
                        controls = b''.join(value.to_bytes(4, 'little') for value in range(1, 19))
                        if name == 'entry-i1':
                            controls += (3).to_bytes(4, 'little')
                        inputs.append((0x90010000, controls+bytes(1024-len(controls))))
                    outputs = count if name in ('bf16', 'block-loop', 'fp8-loop') else 1
                    inputs.append((0x90020000+outputs*size, bytes([91])*64))
                    run = execute(binary, inputs)
                    self.assertTrue(run.halted, f'{run.stop} {run.halt} {run.error}')
                    dram = run.dram[0]
                    for i in range(outputs):
                        expected = tiles[(i+3) % count] if name in ('block-loop', 'fp8-loop') else tiles[i]
                        start = 0x20000+i*size
                        self.assertEqual(dram[start:start+size], expected)
                    for address, data in inputs:
                        self.assertEqual(dram[address-DRAM_BASE:address-DRAM_BASE+len(data)], data)


if __name__ == '__main__':
    unittest.main()
