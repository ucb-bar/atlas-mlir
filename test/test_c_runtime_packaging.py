"""Check the runtime headers that a package takes."""

import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RuntimePackagingTest(unittest.TestCase):
    def test_runtime_headers_reject_missing_or_linked_dependencies(self):
        from atlas_mlir_native.c_runtime import runtime_headers

        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            shutil.copyfile(ROOT / "runtime/atlas_host.h", runtime / "atlas_host.h")
            with self.assertRaisesRegex(ValueError, "absent or unsafe"):
                runtime_headers(runtime)
            (runtime / "atlas_host_layout.h").symlink_to(ROOT / "runtime/atlas_host_layout.h")
            with self.assertRaisesRegex(ValueError, "absent or unsafe"):
                runtime_headers(runtime)
            (runtime / "atlas_host_layout.h").unlink()
            shutil.copyfile(ROOT / "runtime/atlas_host_layout.h", runtime / "atlas_host_layout.h")
            self.assertEqual(runtime_headers(runtime), runtime_headers(ROOT / "runtime"))
