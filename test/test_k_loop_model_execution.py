"""Execute counted DMA/MXU loops on penguin-perfmodel, the Atlas reference (requires ATLAS_PENGUIN_ROOT).

Ported from npu_model (b97b2f5, numerics="rtl", randomize_init seed 197): penguin-perfmodel starts the registers
and MXU buffers from penguin_model.REGISTER_SEED instead, and VMEM is filled with 0xCD as before.
"""

import json
import os
import unittest

import penguin_model
from test_bounded_dma_addresses import loop_inputs, loop_source
from test_virtual_spilling import ROOT, compile_program

DRAM_BASE = 0x90000000


@unittest.skipUnless(os.environ.get('ATLAS_PENGUIN_ROOT'), 'ATLAS_PENGUIN_ROOT is unset')
class KLoopModelExecutionTest(unittest.TestCase):
    def test_looped_reduction_preserves_dram_inputs_and_guards(self):
        from tools.check_program_decode import decode_binary

        self.assertEqual(penguin_model.penguin_identity()['numerics'], 'rtl')
        inventory = json.loads((ROOT / 'docs/selected-variant-inventory.json').read_text())
        for count in (1, 2, 3, 7):
            with self.subTest(k_tiles=count):
                _, emitted = compile_program(loop_source(count))
                binary = b''.join(row['word_u32'].to_bytes(4, 'little') for row in emitted['instructions'])
                decode_binary(inventory, binary)  # the selected decoder admits every emitted word
                initial = bytearray((i*17+43) % 256 for i in range(0x20900))
                inputs, output = loop_inputs(count)
                for address, data in inputs:
                    start = address-DRAM_BASE
                    initial[start:start+len(data)] = data
                run = penguin_model.run_program(binary, dram=[(DRAM_BASE, bytes(initial))],
                                                dump_dram=[(DRAM_BASE, len(initial))], max_cycles=500000,
                                                interlocked=True)
                self.assertTrue(run.halted, f'{run.stop} {run.halt} {run.error}')
                initial[0x20000:0x20800] = output
                self.assertEqual(run.dram[0], bytes(initial))


if __name__ == '__main__':
    unittest.main()
