"""The penguin-perfmodel assembler skips without its ISA table and refuses what it cannot encode."""

import os
import unittest
from unittest.mock import patch

import atlas_assembler


class AtlasAssemblerTest(unittest.TestCase):
    def test_missing_isa_table_skips(self) -> None:
        with patch.dict(os.environ, {"ATLAS_PENGUIN_ROOT": ""}):
            with self.assertRaises(unittest.SkipTest):
                atlas_assembler.assemble("nop")

    @unittest.skipUnless(os.environ.get("ATLAS_PENGUIN_ROOT"), "set ATLAS_PENGUIN_ROOT for penguin-perfmodel's ISA table")
    def test_pseudo_labels_and_refusals(self) -> None:
        self.assertEqual(atlas_assembler.assemble("nop"), atlas_assembler.assemble("addi x0, x0, 0"))
        self.assertEqual(atlas_assembler.assemble("top: addi x1, x0, 1\naddi x2, x0, 2"),
                         atlas_assembler.assemble("addi x1, x0, 1 # one\naddi x2, x0, 2 // two"))
        for source in (".word 0", "nosuchop x1", "addi x1, x0"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                atlas_assembler.assemble(source)


if __name__ == "__main__":
    unittest.main()
