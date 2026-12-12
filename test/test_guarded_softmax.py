"""Compile guarded masked softmax and execute empty/nonempty rows on the model."""

import dataclasses
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_looped_mnk import ROOT, build_snapshot


def policy_for(source):
    from atlas_mlir_native.pointwise_math import MATH_POLICY
    from atlas_mlir_native.reduction import REDUCTION_POLICY
    from atlas_mlir_native.row_softmax import GUARDED_SOFTMAX_POLICY, MASKED_SOFTMAX_POLICY
    from atlas_mlir_native.sigmoid import SIGMOID_POLICY
    from test_application_c_package import ApplicationLayoutPolicyTest

    return ApplicationLayoutPolicyTest().policy() | {
        "schema": "atlas.diagnostic_application_precision.v15",
        "source_sha256": source.source_identity,
        "reduction": REDUCTION_POLICY,
        "pointwise_math": MATH_POLICY,
        "sigmoid": SIGMOID_POLICY,
        "masked_softmax": MASKED_SOFTMAX_POLICY,
        "guarded_masked_softmax": GUARDED_SOFTMAX_POLICY,
        "host_predicates": ["mask"],
        "host_integer_ops": ["i64_add"],
    }


@unittest.skipUnless(
    os.environ.get("MERLIN_NATIVE_ROOT") and os.environ.get("ATLAS_OOT_BIN_DIR"), "select Merlin and Atlas tools"
)
class GuardedSoftmaxTest(unittest.TestCase):
    shape = (2, 33)
    candidate_nodes = 256
    model_cycle_limit = 500000

    @classmethod
    def setUpClass(cls):
        from atlas_mlir_native.application import AtlasApplicationAdapter
        from atlas_mlir_native.binding import TARGET_IDENTITY

        from merlin.compiler.build.regions import compile_semantic_application, verify_semantic_application
        from merlin.compiler.semantic.search.exploration import SearchLimits
        from atlas_test_fixtures.guarded_softmax_source import guarded_graph

        cls.temporary = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        cls.root = Path(cls.temporary.name)
        cls.source = dataclasses.replace(
            guarded_graph(cls.shape), target_identity=TARGET_IDENTITY, lowering_policy="diagnostic"
        )
        cls.policy = policy_for(cls.source)
        cls.adapter = AtlasApplicationAdapter(cls.policy, original_source_sha256=cls.source.source_identity)
        cls.snapshot = build_snapshot(cls.root)
        cls.artifact = cls.root / "compiled"
        cls.manifest = compile_semantic_application(
            cls.source,
            adapter=cls.adapter,
            snapshot=cls.snapshot,
            target_source=ROOT,
            destination=cls.artifact,
            limits=SearchLimits(candidate_nodes=cls.candidate_nodes),
            name="guarded",
            capacity=1 << 20,
        )
        cls.check = verify_semantic_application(
            cls.source, adapter=cls.adapter, snapshot=cls.snapshot, target_source=ROOT, artifact=cls.artifact
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_explicit_policy_one_program_and_mixed_source_C_interface(self):
        from atlas_mlir_native.application import AtlasApplicationAdapter

        from merlin.compiler.semantic.target_binding import NativeCompilationError

        self.assertEqual(self.check["status"], "checked")
        self.assertEqual(len(self.manifest["segments"]), 1)
        source = self.artifact / "c-package/combined/guarded_combined.c"
        commands = [
            [
                shutil.which("cc"),
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-c",
                str(source),
                "-o",
                str(self.root / "native.o"),
            ]
        ]
        if cross := os.environ.get("MERLIN_RISCV_GCC"):
            commands.append(
                [
                    cross,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-ffreestanding",
                    "-march=rv64gcv",
                    "-mabi=lp64d",
                    "-mstrict-align",
                    "-c",
                    str(source),
                    "-o",
                    str(self.root / "rv64.o"),
                ]
            )
        for command in commands:
            subprocess.run(command, check=True, capture_output=True)
        old = self.policy | {"schema": "atlas.diagnostic_application_precision.v14"}
        del old["guarded_masked_softmax"]
        with self.assertRaisesRegex(NativeCompilationError, "no compiled application route"):
            AtlasApplicationAdapter(old, original_source_sha256=self.source.source_identity).plan(self.source)
        with self.assertRaisesRegex(NativeCompilationError, "guarded masked softmax policy"):
            AtlasApplicationAdapter(
                self.policy | {"guarded_masked_softmax": "unqualified"},
                original_source_sha256=self.source.source_identity,
            )

class WideGuardedSoftmaxTest(GuardedSoftmaxTest):
    """Stage one 1024-column row group and retain one device launch."""

    shape = (32, 1024)
    candidate_nodes = 1024
    # The independently executed uniform-row screen takes 540,052 cycles.
    model_cycle_limit = 1000000
