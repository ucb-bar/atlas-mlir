"""Source-attributed cap448 MXU1 BF16 continuation and native byte checks."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from atlas_mlir_native.binding import (
    AtlasNativeBinding, MXU1_CAP448_POLICY, MXU1_CAP448_INPUT_DOMAIN,
    MXU1_CAP448_SEED_DOMAIN, _mxu0_maps, _mxu0_accumulate_maps,
    check_mxu1_cap448_stream,
)
from atlas_mlir_native.reference import mxu1_cap448_lane, _mxu1_product_fields
from merlin.compiler.semantic.model import KernelRequest, SemanticNode, TensorType

ROOT = Path(__file__).resolve().parents[1]


def request(*, tiles=2, seeded=False):
    fp8 = TensorType((32, 32), 'fp8_e4m3', 'raw-bit-pattern')
    bf16 = TensorType((32, 32), 'bf16', 'raw-bit-pattern')
    output = TensorType((32, 32), 'bf16', MXU1_CAP448_POLICY)
    inputs = tuple(SemanticNode(f'{role}{i}', 'input', (), fp8,
                               (("input_domain", MXU1_CAP448_INPUT_DOMAIN),), 'input')
                   for i in range(tiles) for role in ('a', 'w'))
    if seeded:
        inputs += (SemanticNode('seed', 'input', (), bf16,
                                (("input_domain", MXU1_CAP448_SEED_DOMAIN),), 'input'),)
    contractions = []
    for i in range(tiles):
        continued = seeded or i > 0
        children = (f'a{i}', f'w{i}') + (((f's{i-1}' if i else 'seed'),) if continued else ())
        contractions.append(SemanticNode(f's{i}', 'matmul_accumulate' if continued else 'matmul',
                                        children, output, index_maps=_mxu0_accumulate_maps() if continued else _mxu0_maps()))
    return KernelRequest((*inputs, *contractions), (contractions[-1].id,), ('external',),
                         tuple((node.id, 'external') for node in inputs),
                         AtlasNativeBinding.profile().target_identity, lowering_policy='diagnostic')


class MXU1Cap448ScalarTest(unittest.TestCase):
    def test_cap448_zero_ties_seed_and_old_domain(self):
        zero = (0,) * 32
        self.assertEqual(mxu1_cap448_lane(zero, zero), 0)
        # A sum that cancels below eight bits is normalized to the exact sum.
        self.assertEqual(mxu1_cap448_lane((0x7e, 0xfe, 0x08) + zero[3:],
                                         (0x7e, 0x7e, 0x30) + zero[3:]), 0x3c00)
        self.assertEqual(mxu1_cap448_lane((0x7e,)*32, (0x38,)*32), 0x4660)  # 14336
        self.assertEqual(mxu1_cap448_lane(zero, zero, 0x3f81), 0x3f81)
        a = (0x18,) + zero[1:]
        self.assertEqual(mxu1_cap448_lane(a, a, 0x3f80), 0x3f80)
        self.assertEqual(mxu1_cap448_lane(a, a, 0x3f81), 0x3f82)
        for bad in (1, 0x80, 0x7f, 0xff):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mxu1_cap448_lane((bad,) + zero[1:], zero)
        with self.assertRaises(ValueError):
            _mxu1_product_fields(0x78, 0x38)
        for seed in (0x8000, 1, 0x7f80, 0x7fc0):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                mxu1_cap448_lane(zero, zero, seed)

@unittest.skipUnless(os.environ.get('MERLIN_NATIVE_ROOT') and os.environ.get('ATLAS_OOT_BIN_DIR'), 'select native tools')
class MXU1Cap448NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from merlin.compiler.semantic.target_binding import build_native_snapshot, packaged_egg_bridge_path
        retained = os.environ.get('ATLAS_MXU1_TEST_OUT')
        cls.temporary = None if retained else tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        cls.work = Path(retained or cls.temporary.name)
        cls.work.mkdir(exist_ok=True)
        cls.snapshot = build_native_snapshot(AtlasNativeBinding.profile(), destination=cls.work/"snapshot",
            crate=packaged_egg_bridge_path(), cargo_target_dir=Path(os.environ.get("ATLAS_MXU1_CARGO_TARGET", cls.work/"cargo")),
            source_revision="model47-cap448-mxu1-native-test")

    @classmethod
    def tearDownClass(cls):
        if cls.temporary:
            cls.temporary.cleanup()

    def test_native_k64_and_bf16_seed(self):
        from merlin.compiler.semantic.search.exploration import SearchLimits
        from merlin.compiler.semantic.target_binding import verify_native_publication, NativeCompilationError
        for seeded in (False, True):
            source = request(seeded=seeded)
            destination = self.work / ('seeded' if seeded else 'reset')
            inputs = {node.id: 3+i for i, node in enumerate(source.nodes) if node.op == 'input'}
            manifest = AtlasNativeBinding.compile(self.snapshot, source, fixed_inputs=inputs, fixed_outputs=(35,),
                target_source=ROOT, destination=destination, limits=SearchLimits(candidate_nodes=256))
            verify_native_publication(destination, manifest, engine='merlin_native', request_digest=source.digest(), target_identity=source.target_identity)
            program = json.loads((destination/'physical-program.json').read_text())
            plan = json.loads((destination/'execution_plan.json').read_text())
            # The pass records state 'timed'; its unconditional success and
            # machine-stream success define the backend's verified tier.
            self.assertEqual(program['timing_state'], 'timed')
            self.assertNotIn('atlas.dram_contract', (destination/'atlas-machine.mlir').read_text())
            self.assertEqual(plan['operation'], 'mxu1_cap448_seeded_ordered')
            source_ids = tuple(inputs)
            arguments = dict(request=source, source_ids=source_ids, input_slots=tuple(inputs.values()), output_slot=35)
            check_mxu1_cap448_stream(program, **arguments)
            changed = copy.deepcopy(program)
            [row for row in changed['instructions'] if row['operation'] == 'atlas.mxu_matmul'][-1]['fields']['accumulate'] = False
            with self.assertRaises(NativeCompilationError):
                check_mxu1_cap448_stream(changed, **arguments)

if __name__ == '__main__':
    unittest.main()
