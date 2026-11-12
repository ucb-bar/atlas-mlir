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


class ProfileStreamReplayTest(unittest.TestCase):
    def _program(self, option):
        import json

        virtual = (EXAMPLES / "virtual_k_loop.mlir").read_text()
        machine = run("atlas-opt", virtual, option)
        self.assertEqual(machine.returncode, 0, machine.stderr)
        emitted = run("atlas-emit", machine.stdout, "--program-json")
        self.assertEqual(emitted.returncode, 0, emitted.stderr)
        return json.loads(emitted.stdout)

    def test_registered_instrumentation_strips_to_the_functional_stream(self):
        from atlas_mlir_native.binding import _without_kernel_cycle_profile
        from merlin.semantic_compiler.target_binding import NativeCompilationError

        plain = self._program("--atlas-compile")
        profiled = self._program("--atlas-compile=profile-kernel-cycles=true")
        self.assertIs(_without_kernel_cycle_profile(plain), plain)
        with self.assertRaisesRegex(NativeCompilationError, "unselected"):
            _without_kernel_cycle_profile(profiled)
        with codegen_options(CodegenOptions(profile_kernel_cycles=True)):
            stripped = _without_kernel_cycle_profile(profiled)
            key = lambda row: (row["operation"], {k: v for k, v in row["fields"].items()  # noqa: E731
                                                   if k != "atlas.virtual_cfg_block"})
            self.assertEqual(len(stripped["instructions"]), len(plain["instructions"]))
            self.assertEqual([key(r) for r in stripped["instructions"]], [key(r) for r in plain["instructions"]])
            tampered = dict(profiled, instructions=[dict(r, fields=dict(r["fields"])) for r in profiled["instructions"]])
            tampered["instructions"][1]["fields"]["address"] = 0xC10
            with self.assertRaisesRegex(NativeCompilationError, "registered form"):
                _without_kernel_cycle_profile(tampered)
