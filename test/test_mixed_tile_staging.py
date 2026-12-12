"""Mixed FP8/BF16 tiles compose selected primitives through exact source edges."""
from __future__ import annotations

from dataclasses import replace
import unittest

from atlas_mlir_native.binding import (
    BF16_BINARY_ATTRS,
    MXU1_CAP448_POLICY,
    MXU1_CAP448_INPUT_DOMAIN,
    ROUNDED_PACK_DOMAIN,
    ROUNDED_PACK_POLICY,
    TARGET_IDENTITY,
    _mxu0_maps,
)
from atlas_mlir_native.resident_graph import is_staged_mixed, mixed_boundary_request, mixed_memory_plan
from merlin.compiler.semantic.model import (
    ConstantBinding, KernelRequest, SemanticNode, TensorType, pointwise_identity_maps,
)


def request(*, expose=True, transpose=False, seeded=False):
    raw = TensorType((32, 32), 'bf16', 'raw-bit-pattern')
    fp8 = TensorType((32, 32), 'fp8_e4m3', 'raw-bit-pattern')
    packed = replace(fp8, numerical_policy=ROUNDED_PACK_POLICY)
    attrs = BF16_BINARY_ATTRS['mul_bf16_zero']
    x = SemanticNode('x', 'input', (), raw, (("input_domain", ROUNDED_PACK_DOMAIN),), 'input')
    weight = SemanticNode('weight', 'constant', (), fp8, (("input_domain", MXU1_CAP448_INPUT_DOMAIN),), 'constant')
    scale = SemanticNode('scale', 'constant', (), raw, (attrs[0],), 'constant')
    pack = SemanticNode('packed', 'pack_fp8', ('x',), packed,
                        (("input_domain", ROUNDED_PACK_DOMAIN), ("scale_code", 127)),
                        index_maps=pointwise_identity_maps(2, 1))
    transposes = ()
    if transpose:
        from atlas_mlir_native.binding import _transpose_maps
        transposes = (SemanticNode('transposed', 'transpose', ('packed',), packed, index_maps=_transpose_maps()),)
    from atlas_mlir_native.binding import _mxu0_accumulate_maps
    seed = (SemanticNode('seed', 'constant', (), raw, effect='constant'),) if seeded else ()
    dot = SemanticNode('dot', 'matmul_accumulate' if seeded else 'matmul',
                       ('transposed' if transpose else 'packed', 'weight') + (('seed',) if seeded else ()),
                       replace(raw, numerical_policy=MXU1_CAP448_POLICY),
                       index_maps=_mxu0_accumulate_maps() if seeded else _mxu0_maps())
    output = SemanticNode('output', 'mul_bf16_zero', ('dot', 'scale'), raw, attrs,
                          index_maps=pointwise_identity_maps(2, 2))
    outputs = (pack.id, *((transposes[-1].id,) if transposes else ()), dot.id, output.id) if expose else (output.id,)
    return KernelRequest((x, weight, scale, *seed, pack, *transposes, dot, output), outputs, ('external',)*len(outputs),
                         ((x.id, 'external'),), TARGET_IDENTITY, lowering_policy='diagnostic',
                         constants=(ConstantBinding(weight.id, 'fp8_e4m3-raw', '38'*1024),
                                    ConstantBinding(scale.id, 'bf16-le-raw', '003f'*1024),
                                    *((ConstantBinding('seed', 'bf16-le-raw', '803f'*1024),) if seeded else ())))


class MixedTilePlanTest(unittest.TestCase):
    def test_source_partition_transport_and_typed_fp8_edges(self):
        source = request(transpose=True)
        self.assertTrue(is_staged_mixed(source))
        digest = source.digest()
        cuts, _, sizes, _ = mixed_memory_plan(source)
        self.assertEqual([tuple(node.op for node in cut.nodes if node.effect == 'pure') for cut in cuts],
                         [('pack_fp8',), ('transpose',), ('matmul',), ('mul_bf16_zero',)])
        self.assertEqual(sizes['packed'], 1024)
        self.assertEqual(sizes['dot'], 2048)
        body = mixed_boundary_request(cuts[2])
        self.assertEqual(body.node('transposed').type.numerical_policy, 'raw-bit-pattern')
        self.assertEqual(source.node('transposed').type.numerical_policy, ROUNDED_PACK_POLICY)
        self.assertEqual(source.digest(), digest)
        self.assertEqual(body.node('dot'), source.node('dot'))

    def test_sources_stay_immutable_and_completed_tiles_reuse_storage(self):
        source = request(expose=False)
        cuts, slots, sizes, buffers = mixed_memory_plan(source)
        readonly = next(buffer for buffer in buffers if buffer['name'] == '$readonly')
        self.assertTrue(readonly['persistent'])
        self.assertEqual({slots[key] for key in ('x', 'weight', 'scale')}, {0, 1, 2})
        self.assertTrue(all(slots[key] >= 3 for key in ('packed', 'dot', 'output')))
        self.assertLess(len(set(slots[key] for key in ('packed', 'dot', 'output'))), 3)
        self.assertEqual(len(cuts), 3)
        self.assertEqual(sizes['weight'], 1024)

    def test_incompatible_policy_shape_and_single_op_are_not_mixed_staging(self):
        source = request()
        wrong = replace(source.node('packed'), type=replace(source.node('packed').type, numerical_policy='unqualified'))
        self.assertFalse(is_staged_mixed(replace(source, nodes=tuple(wrong if node.id == wrong.id else node for node in source.nodes))))
        wide = replace(source, nodes=tuple(replace(node, type=replace(node.type, shape=(32, 64))) if node.id == 'x' else node for node in source.nodes))
        self.assertFalse(is_staged_mixed(wide))
        from merlin.compiler.partition.semantic_regions import extract_semantic_region
        self.assertFalse(is_staged_mixed(extract_semantic_region(source, ('packed',))))


if __name__ == '__main__':
    unittest.main()
