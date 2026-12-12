"""Source-bound MXU1 QK-style conversion, batch/tail C dispatch, and model bytes."""
from __future__ import annotations

from dataclasses import replace
from math import prod
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.mxu1_contraction import POLICY, prepare_source, compile_source, prepare_c_package
from merlin.compiler.semantic.model import ConstantBinding, IndexMap, KernelRequest, SemanticNode, TensorType

ROOT = Path(__file__).resolve().parents[1]


def source_request(m=1, n=33, k=64, batch=()):
    rank = len(batch)+2
    dims = rank+1
    axes = tuple(tuple(int(i == j) for j in range(dims)) for i in range(dims))
    prefix = axes[:rank-2]
    maps = tuple(IndexMap(dims, (*prefix, *pair), (0,)*rank)
                 for pair in ((axes[-3], axes[-1]), (axes[-1], axes[-2]), (axes[-3], axes[-2])))
    a = SemanticNode('left', 'input', (), TensorType((*batch, m, k), 'f32', 'raw-bit-pattern'), effect='input')
    b = SemanticNode('right', 'input', (), TensorType((*batch, k, n), 'f32', 'raw-bit-pattern'), effect='input')
    seed = SemanticNode('zero', 'constant', (), TensorType((*batch, m, n), 'f32', 'raw-bit-pattern'), effect='constant')
    result = SemanticNode('output', 'source_f32_matmul_unqualified', ('left', 'right', 'zero'), seed.type,
                          (("reduction_order", "unresolved"), ("numeric_semantics", "source-f32-mul-add-unqualified-v1"),
                           ("scalar_add_order", "accumulator-product")), index_maps=(*maps, maps[-1]))
    return KernelRequest((a, b, seed, result), ('output',), ('external',), (('left', 'external'), ('right', 'external')),
                         TARGET_IDENTITY, 'diagnostic', constants=(ConstantBinding('zero', 'f32-le-raw', '00000000'*(prod(batch)*m*n)),))


def policy_for(source, exponents=(3, 2)):
    return dict(policy=POLICY, source_request_digest=source.digest(), provenance_sha256='12'*32,
                operand_encode_exponents=list(exponents))


class MXU1SourcePlanTest(unittest.TestCase):
    def test_dense_batched_maps_scales_and_round_before_flush(self):
        import numpy as np
        source = source_request(batch=(2,))
        plan = prepare_source(source, policy_for(source))
        self.assertEqual(plan.batch_count, 2)
        self.assertEqual(plan.restore_exponent, -5)
        self.assertEqual([node.op for node in plan.body.nodes if node.effect == 'pure'], ['matmul', 'matmul_accumulate'])
        spec = plan.operand_specs[0]
        values = np.array([[0, -0., 448/8, -448/8, (2**-6)*(1-2**-5)/8]], np.float32)
        self.assertEqual(spec.encode(values).tolist(), [[0, 0, 126, 254, 8]])
        self.assertEqual(spec.underflow_rounding, 'round-normal-significand-then-flush')

    def test_policy_source_seed_geometry_and_broadcast_refusals(self):
        source = source_request()
        for wrong in (policy_for(source)|{'provenance_sha256':'bad'}, policy_for(source)|{'source_request_digest':'00'*32},
                      policy_for(source)|{'operand_encode_exponents':[33, 0]}):
            with self.assertRaises(ValueError):
                prepare_source(source, wrong)
        for k in (31, 65, 288):
            current = source_request(k=k)
            with self.assertRaises(ValueError):
                prepare_source(current, policy_for(current))
        bad_seed = replace(source, constants=(ConstantBinding('zero', 'f32-le-raw', '00000080'*33),))
        with self.assertRaisesRegex(ValueError, 'positive-zero'):
            prepare_source(bad_seed, policy_for(bad_seed))
        batch = source_request(batch=(2,))
        wrong = replace(batch.node('right'), type=replace(batch.node('right').type, shape=(1, 64, 33)))
        changed = replace(batch, nodes=tuple(wrong if node.id == 'right' else node for node in batch.nodes))
        with self.assertRaisesRegex(ValueError, 'identical dense batches'):
            prepare_source(changed, policy_for(changed))


@unittest.skipUnless(os.environ.get('MERLIN_NATIVE_ROOT') and os.environ.get('ATLAS_OOT_BIN_DIR'), 'select native tools')
class MXU1SourceNativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from atlas_mlir_native.binding import AtlasNativeBinding
        from merlin.compiler.semantic.target_binding import build_native_snapshot, packaged_egg_bridge_path
        from merlin.compiler.semantic.search.exploration import SearchLimits
        retained = os.environ.get('ATLAS_MXU1_SOURCE_OUT')
        cls.temporary = None if retained else tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        cls.work = Path(retained or cls.temporary.name)
        cls.work.mkdir(exist_ok=True)
        cls.snapshot = build_native_snapshot(AtlasNativeBinding.profile(), destination=cls.work/'snapshot',
            crate=packaged_egg_bridge_path(), cargo_target_dir=Path(os.environ.get('ATLAS_MXU1_CARGO_TARGET', cls.work/'cargo')),
            source_revision='source-bound-model47-mxu1')
        cls.cases = []
        for m, n, batch in ((1, 33, ()), (3, 33, (2,))):
            source = source_request(m=m, n=n, batch=batch)
            policy = policy_for(source)
            case = cls.work/('dense' if not batch else 'batch2')
            compile_source(cls.snapshot, source, policy, target_source=ROOT, destination=case,
                           limits=SearchLimits(candidate_nodes=256, wall_timeout_s=120))
            record, files = prepare_c_package(source, case, 'layer', policy=policy, target_source=ROOT)
            package = case/'c-package'
            package.mkdir()
            for filename, payload in files.items():
                path = package/filename
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(payload)
            cls.cases.append((source, policy, case, package, record))

    @classmethod
    def tearDownClass(cls):
        if cls.temporary:
            cls.temporary.cleanup()

    def test_c_package_native_and_rv64_compile_and_tamper_refusal(self):
        for source, policy, case, package, record in self.cases:
            self.assertEqual(record['launches_per_call'], prepare_source(source, policy).launches_per_call)
            for compiler, flags, output in ((shutil.which('cc'), ['-fPIC'], 'native.o'),
                    (str(Path(os.environ['ATLAS_LLVM_BIN'])/'clang'), ['--target=riscv64-unknown-elf', '-march=rv64gcv', '-mabi=lp64d', '-ffreestanding', '-Wno-gcc-install-dir-libstdcxx'], 'rv64.o')):
                subprocess.run([compiler, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', *flags, '-c', 'layer.c', '-o', output], cwd=package, check=True, capture_output=True)
            with self.assertRaises(ValueError):
                prepare_c_package(source, case, 'changed', policy=policy|{'operand_encode_exponents':[0, 0]}, target_source=ROOT)

if __name__ == '__main__':
    unittest.main()
