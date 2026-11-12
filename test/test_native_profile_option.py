"""Kernel cycle profiling is an invocation codegen option of every native image."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
import tempfile

from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

from atlas_mlir_native.binding import NATIVE_PIPELINES, _run, _scheduled_virtual_pipeline
from atlas_mlir_native.region_composition import compile_virtual_with_receipt
from test_virtual_lowering import BIN, EXAMPLES, run


class NativeProfileOptionTest(unittest.TestCase):
    def test_pipeline_table_follows_codegen_options(self) -> None:
        self.assertEqual(NATIVE_PIPELINES["optimized"], ("--atlas-compile",))
        self.assertEqual(_scheduled_virtual_pipeline("mandatory"),
                         ("--atlas-compile-schedule", "--atlas-compile-unscheduled"))
        with codegen_options(CodegenOptions(profile_kernel_cycles=True)):
            self.assertEqual(NATIVE_PIPELINES["optimized"], ("--atlas-compile=profile-kernel-cycles=true",))
            self.assertEqual(NATIVE_PIPELINES["mandatory"],
                             ("--atlas-compile-unscheduled=profile-kernel-cycles=true",))
            self.assertEqual(_scheduled_virtual_pipeline("mandatory"),
                             ("--atlas-compile-schedule", "--atlas-compile-unscheduled=profile-kernel-cycles=true"))
            self.assertEqual(set(NATIVE_PIPELINES), {"mandatory", "optimized"})
        self.assertEqual(NATIVE_PIPELINES["mandatory"], ("--atlas-compile-unscheduled",))
        with self.assertRaises(ValueError):
            CodegenOptions(profile_kernel_cycles=1)

    def test_profiled_and_functional_images_are_distinct_for_both_pipelines(self) -> None:
        virtual = (EXAMPLES / "virtual_k_loop.mlir").read_text()
        for pipeline in ("mandatory", "optimized"):
            with self.subTest(pipeline=pipeline), tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as root:
                plain = compile_virtual_with_receipt(virtual, tools=BIN, pipeline=pipeline, destination=Path(root))
                with codegen_options(CodegenOptions(profile_kernel_cycles=True)):
                    profiled = compile_virtual_with_receipt(virtual, tools=BIN, pipeline=pipeline,
                                                            destination=Path(root))
                self.assertNotIn("atlas.kernel_cycle_profile", plain)
                self.assertIn('atlas.kernel_cycle_profile = "dbg1-c00-delta32-v1"', profiled)
                emitted = run("atlas-emit", profiled, "--program-json")
                self.assertEqual(emitted.returncode, 0, emitted.stderr)

    def test_program_size_budget_composes_with_profile_option(self) -> None:
        virtual = (EXAMPLES / "virtual_k_loop.mlir").read_text()
        with codegen_options(CodegenOptions(profile_kernel_cycles=True, program_size_limit_bytes=65536)):
            machine = _run([str(BIN / "atlas-opt"), *NATIVE_PIPELINES["optimized"], "-"], input_text=virtual)
        self.assertIn("atlas.kernel_cycle_profile", machine)
        with codegen_options(CodegenOptions(profile_kernel_cycles=True, program_size_limit_bytes=4)):
            with self.assertRaises(Exception):
                _run([str(BIN / "atlas-opt"), *NATIVE_PIPELINES["optimized"], "-"], input_text=virtual)


if __name__ == "__main__":
    unittest.main()
