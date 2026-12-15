"""Run the generated C interface against the real model's instruction executor."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_looped_mnk import ROOT, build_snapshot
from test_tiled_softmax import build_case


@unittest.skipUnless(
    os.environ.get("MERLIN_NATIVE_ROOT") and os.environ.get("ATLAS_OOT_BIN_DIR"),
    "select Merlin and Atlas tools",
)
class SoftmaxCPackageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from atlas_mlir_native.softmax_c import prepare_c_package

        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        snapshot = build_snapshot(cls.root / "snapshot")
        cls.snapshot = snapshot
        cls.cases = []
        for shape in ((1, 65), (33, 96), (1, 113)):
            root = cls.root / f"case-{shape[0]}-{shape[1]}"
            root.mkdir()
            plan, compiled, _ = build_case(snapshot, root, shape, "split", candidate_nodes=24)
            record, files = prepare_c_package(root / "source-request.json", root, "layer", target_source=ROOT)
            package = root / "c-package"
            package.mkdir()
            for filename, data in files.items():
                (package / filename).parent.mkdir(parents=True, exist_ok=True)
                (package / filename).write_bytes(data)
            cls.cases.append((root, plan, compiled, record, package))
        from atlas_mlir_native.row_loop import compile_row_loop, prepare_plan
        from test_tiled_softmax import source_request

        from merlin.compiler.semantic.search.exploration import SearchLimits

        root = cls.root / "case-row-loop"
        request = source_request((33, 163))
        compile_row_loop(snapshot, request, target_source=ROOT, destination=root, limits=SearchLimits())
        plan = prepare_plan(request).tiling
        record, files = prepare_c_package(root / "source-request.json", root, "layer", target_source=ROOT)
        package = root / "c-package"
        package.mkdir()
        for filename, data in files.items():
            (package / filename).parent.mkdir(parents=True, exist_ok=True)
            (package / filename).write_bytes(data)
        cls.cases.append((root, plan, [root], record, package))
        source_artifact = os.environ.get("ATLAS_SOURCE_SOFTMAX_ARTIFACT")
        if source_artifact:
            from atlas_mlir_native.binding import AtlasNativeBinding
            from atlas_mlir_native.row_softmax import prepare_row_softmax
            from atlas_mlir_native.softmax_c_source import prepare_source_c_package

            from merlin.compiler.frontend.inputs import load_compile_inputs

            root = cls.root / "source-case"
            root.mkdir()
            source_artifact = Path(source_artifact)
            shutil.copytree(source_artifact / "compile-inputs", root / "compile-inputs")
            staged = load_compile_inputs(root / "compile-inputs")
            precision = AtlasNativeBinding.prepare_precision_graph(
                staged.program,
                entry=staged.entry,
                policy=staged.precision_policy,
                original_source_sha256=staged.original_source_sha256,
            )
            plan = prepare_row_softmax(precision.request)
            (root / "source-request.json").write_text(json.dumps(precision.request.record()))
            compiled = []
            for index in range(len(plan.regions)):
                path = root / f"compiled-{index}"
                shutil.copytree(source_artifact / f"compiled/compiled-{index}", path)
                compiled.append(path)
            record, files = prepare_source_c_package(
                root / "compile-inputs/program.mlir",
                root / "compile-inputs/precision-policy.json",
                root,
                "layer",
                entry=None,
                target_source=ROOT,
                compile_inputs=root / "compile-inputs",
            )
            package = root / "c-package"
            package.mkdir()
            for filename, data in files.items():
                (package / filename).parent.mkdir(parents=True, exist_ok=True)
                (package / filename).write_bytes(data)
            cls.cases.append((root, plan, compiled, record, package))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_cli_publication_identity_and_rv64_object(self):
        from atlas_mlir_native.softmax_c import prepare_c_package

        clang = shutil.which("clang")
        for root, _, compiled, record, package in self.cases:
            if not clang:
                self.fail("Clang is required for the RV64 lp64d object check")
            subprocess.run(
                [
                    clang,
                    "--target=riscv64-unknown-elf",
                    "-march=rv64gcv",
                    "-mabi=lp64d",
                    "-ffreestanding",
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    "layer.c",
                    "-o",
                    "layer.rv64.o",
                ],
                cwd=package,
                check=True,
                capture_output=True,
            )
            elf = (package / "layer.rv64.o").read_bytes()
            self.assertEqual(elf[:6], b"\x7fELF\x02\x01")
            self.assertEqual(int.from_bytes(elf[48:52], "little") & 6, 4)  # double-float ABI
            destination = self.root / (root.name + "-cli-c-package")
            command = [
                os.sys.executable,
                str(ROOT / "tools/atlas_graph_model_bridge.py"),
                "--request",
                str(root / "source-request.json"),
                "--compiled",
                str(root),
                "--c-package-name",
                "layer",
                "--out",
                str(destination),
            ]
            if "source_interface" in record:
                command = [
                    os.sys.executable,
                    str(ROOT / "tools/atlas_graph_model_bridge.py"),
                    "--linalg",
                    str(root / "compile-inputs/program.mlir"),
                    "--compile-inputs",
                    str(root / "compile-inputs"),
                    "--diagnostic-graph-policy",
                    str(root / "compile-inputs/precision-policy.json"),
                    "--compiled",
                    str(root),
                    "--c-package-name",
                    "layer",
                    "--out",
                    str(destination),
                ]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                (destination / "layer.c").read_bytes(),
                (package / "layer.c").read_bytes(),
            )
            self.assertNotEqual(subprocess.run(command, capture_output=True, check=False).returncode, 0)
            separate = self.root / (root.name + "-separate-runtime")
            separate_command = command.copy()
            separate_command[separate_command.index("--out") + 1] = str(separate)
            separate_command += ["--runtime-linkage", "separate"]
            result = subprocess.run(separate_command, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((separate / "manifest.json").read_text())["runtime_linkage"], "separate")
            for filename in ("layer.c", "runtime/atlas_host.c"):
                subprocess.run(
                    [
                        clang,
                        "--target=riscv64-unknown-elf",
                        "-march=rv64gcv",
                        "-mabi=lp64d",
                        "-ffreestanding",
                        "-std=c11",
                        "-O2",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-c",
                        filename,
                        "-o",
                        filename + ".o",
                    ],
                    cwd=separate,
                    check=True,
                    capture_output=True,
                )
            linker = shutil.which("ld.lld")
            self.assertIsNotNone(linker, "LLD is required for relocatable region linking")
            subprocess.run(
                [linker, "-r", "layer.c.o", "runtime/atlas_host.c.o", "-o", "linked.rv64.o"],
                cwd=separate,
                check=True,
                capture_output=True,
            )
            binary = compiled[0] / "program.bin"
            old = binary.read_bytes()
            try:
                binary.write_bytes(bytes([old[0] ^ 1]) + old[1:])
                with self.assertRaisesRegex(ValueError, "binary differs|stage artifact changed"):
                    prepare_c_package(root / "source-request.json", root, "layer", target_source=ROOT)
            finally:
                binary.write_bytes(old)

    @unittest.skipUnless(os.environ.get("ATLAS_SOURCE_SOFTMAX_ARTIFACT"), "select a captured softmax compilation")
    def test_staged_source_cli_replays_the_precision_and_row_group(self):
        root = self.root / "source-case"
        common = [
            "--engine",
            "merlin_native",
            "--support",
            "atlas",
            "--snapshot",
            str(self.snapshot.root),
            "--compile-inputs",
            str(root / "compile-inputs"),
            "--diagnostic-graph-policy",
            str(root / "compile-inputs/precision-policy.json"),
            "--row-softmax-tile-index",
            "0",
            "--mode",
            "diagnostic",
        ]
        destination = self.root / "source-cli"
        limits = Path(os.environ["ATLAS_SOURCE_SOFTMAX_ARTIFACT"]) / "search-limits.json"
        command = [
            os.sys.executable,
            "-m",
            "merlin.development.targetgen.cli",
            "native-compile",
            *common,
            "--target-source",
            str(ROOT),
            "--abi",
            "auto",
            "--search-limits",
            str(limits),
            "--out",
            str(destination),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        verify = [
            os.sys.executable,
            "-m",
            "merlin.development.targetgen.cli",
            "native-verify",
            *common,
            "--artifact",
            str(destination),
            "--out",
            str(self.root / "source-verify.json"),
        ]
        result = subprocess.run(verify, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        verify[verify.index("--row-softmax-tile-index") + 1] = "1"
        self.assertNotEqual(subprocess.run(verify, capture_output=True, check=False).returncode, 0)

if __name__ == "__main__":
    unittest.main()
