"""Permuted code-operand storage is packed to the same device tiles as materialized bytes."""
import ctypes
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from atlas_mlir_native import already_quantized as native
from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.layout_rules import AtlasLayoutRules
from merlin.semantic_compiler.layout_propagation import propagate_layouts
from merlin.semantic_compiler.model import IndexMap, KernelRequest, SemanticNode, TensorType, pointwise_identity_maps

ATLAS = Path(__file__).resolve().parents[1]
ATTRS = dict(semantic_kind='prequantized_contraction', code_dtype='uint8', exponent_dtype='int32',
             weight_format='atlas_e4m3', dequantization='e4m3(code)*2^exponent', rhs_transposed='true',
             output_rescale='2^(lhs_exp+rhs_exp)', bias_order='after_output_cast', output_dtype='float32')


def contraction(lhs_shape, rhs_shape, out_shape, **extra):
    def inp(key, shape, dtype):
        return SemanticNode(key, 'input', (), TensorType(shape, dtype, 'raw-bit-pattern'), effect='input')
    nodes = (inp('a', lhs_shape, 'i8'), inp('sx', (), 'i32'), inp('w', rhs_shape, 'i8'), inp('sw', (), 'i32'))
    y = SemanticNode('y', 'atlas.pv_matmul', tuple(n.id for n in nodes), TensorType(out_shape, 'f32', 'raw-bit-pattern'),
                     tuple(sorted({**ATTRS, **extra}.items())))
    return KernelRequest((*nodes, y), ('y',), ('external',), tuple((n.id, 'external') for n in nodes),
                         TARGET_IDENTITY, 'diagnostic')


SHIM = '''#include "probe.h"
static atlas_host host; static probe_context region; static probe_source_context source;
static uint8_t raw[PROBE_WORKSPACE_BYTES],converted[PROBE_SOURCE_WORKSPACE_BYTES];
static unsigned starts; static uint8_t *log_bytes; static size_t log_size,log_used;
static uint32_t read32(void *c,uintptr_t a) {(void)c;return a==0x40004u?starts:5u;}
static void write32(void *c,uintptr_t a,uint32_t v) {(void)c;if(a==0x40018u&&v==1u)++starts;}
static int put(void *c,uintptr_t a,const uint8_t *v,size_t n) {(void)c;(void)a;
  for(size_t i=0;i<n && log_used<log_size;++i) log_bytes[log_used++]=v[i]; return 0;}
static int get(void *c,uintptr_t a,uint8_t *v,size_t n) {(void)c;(void)a;for(size_t i=0;i<n;++i)v[i]=(uint8_t)((i%2u)?0x3fu:0x80u);return 0;}
size_t invoke(const void *a,const void *sx,const void *w,const void *sw,void *out,uint8_t *log,size_t size) {
 starts=0;log_bytes=log;log_size=size;log_used=0;
 if(atlas_host_init(&host,(atlas_host_map){0x20000u,0x40000u,131072u},(atlas_host_mmio){read32,write32,0},(atlas_host_memory){1,0,0}))return 0;
 if(probe_bind(&region,&host,(atlas_tile_memory_io){put,get,0},raw,sizeof(raw),20u))return 0;
 if(probe_source_bind(&source,&region,converted,sizeof(converted)))return 0;
 const void *inputs[]={a,sx,w,sw};void *outputs[]={out};
 return probe_source_dispatch(&source,inputs,outputs)?0:log_used;
}
'''


def packed_tiles(source, a, w):
    """Compile the generated packer against a mock device; return every byte put to device tiles."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); compiled = root / 'compiled'; compiled.mkdir()
        plan = native.prepare_source(source)
        (compiled / 'already-quantized-plan.json').write_text(json.dumps(plan.record()))
        for role, body in native._native_bodies(plan):
            directory = compiled / role; directory.mkdir()
            abi = native.AtlasNativeBinding.plan_boundary_abi(body)
            addresses = [native.DRAM_BASE + abi['fixed_inputs'][n.id] * native.TILE_BYTES for n in body.nodes if n.effect == 'input']
            (directory / 'manifest.json').write_text(json.dumps({'target_inventory_sha256': sha256(
                (ATLAS / 'docs/selected-variant-inventory.json').read_bytes()).hexdigest()}))
            (directory / 'source-request.json').write_text(json.dumps(body.record()))
            (directory / 'execution_plan.json').write_text(json.dumps(dict(input_addresses=addresses,
                output_addresses=[native.DRAM_BASE + abi['fixed_outputs'][0] * native.TILE_BYTES],
                operation='mxu1_cap448_seeded_ordered')))
            (directory / 'program.bin').write_bytes((0x00100073).to_bytes(4, 'little'))
            (directory / 'physical-program.json').write_text(json.dumps({'instructions': [{'word_u32': 0x00100073}]}))
        with patch.object(native, 'verify_native_publication'):
            _, files = native.prepare_c_package(source, compiled, 'probe', target_source=ATLAS)
        package = root / 'c'; package.mkdir()
        for key, data in files.items():
            path = package / key; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
        (package / 'shim.c').write_text(SHIM)
        subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC', 'probe.c',
                        'runtime/atlas_host.c', 'shim.c', '-o', 'probe.so'], cwd=package, check=True, capture_output=True)
        lib = ctypes.CDLL(str(package / 'probe.so'))
        lib.invoke.restype = ctypes.c_size_t
        lib.invoke.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t]
        sx = np.zeros((), np.int32); sw = np.zeros((), np.int32)
        out = np.zeros(int(np.prod(source.node('y').type.shape)) * 4, np.uint8)
        log = np.zeros(1 << 22, np.uint8)
        used = lib.invoke(a.ctypes.data, sx.ctypes.data, w.ctypes.data, sw.ctypes.data, out.ctypes.data,
                          log.ctypes.data, log.size)
        assert used > 0, 'generated packer refused the source'
        return log[:used].tobytes()


@unittest.skipUnless(shutil.which('cc'), 'C compiler unavailable')
class StoragePermutationPackingTest(unittest.TestCase):
    def test_permuted_rhs_and_lhs_pack_identical_tiles_to_materialized_operands(self):
        rng = np.random.default_rng(11)
        valid = np.array([0, *range(8, 127), *range(136, 255)], np.uint8)
        # Logical PV: P [1,2,3,37] x V^T [1,2,5,37] (N=5, K=37); V is stored [1,2,37,5].
        p = rng.choice(valid, (1, 2, 3, 37)); v = rng.choice(valid, (1, 2, 37, 5))
        materialized = contraction((1, 2, 3, 37), (1, 2, 5, 37), (1, 2, 3, 5))
        permuted = contraction((1, 2, 3, 37), (1, 2, 37, 5), (1, 2, 3, 5), rhs_storage_permutation='0,1,3,2')
        expected = packed_tiles(materialized, p, np.ascontiguousarray(v.transpose(0, 1, 3, 2)))
        self.assertEqual(packed_tiles(permuted, p, v), expected)
        # A head/sequence-permuted LHS storage [1,3,2,37] (logical [1,2,3,37]).
        stored = np.ascontiguousarray(p.transpose(0, 2, 1, 3))
        both = contraction((1, 3, 2, 37), (1, 2, 37, 5), (1, 2, 3, 5),
                           lhs_storage_permutation='0,2,1,3', rhs_storage_permutation='0,1,3,2')
        self.assertEqual(packed_tiles(both, stored, v), expected)

    def test_invalid_permutation_attributes_refuse(self):
        for text in ('0,1,2', '0,1,3,3', '0, 1,3,2', ''):
            with self.subTest(text=text), self.assertRaises(ValueError):
                native.prepare_source(contraction((1, 2, 3, 37), (1, 2, 37, 5), (1, 2, 3, 5),
                                                  rhs_storage_permutation=text))


class AtlasRulePropagationTest(unittest.TestCase):
    def _graph(self, rows=1, reduce='tensor'):
        def node(key, op, inputs, shape, dtype, attrs=(), maps=(), effect='pure'):
            policy = 'signed-i32' if dtype == 'i32' else 'raw-bit-pattern'
            return SemanticNode(key, op, inputs, TensorType(shape, dtype, policy), attrs=attrs, index_maps=maps, effect=effect)
        quant = tuple(sorted(dict(semantic_kind='static_activation_quantizer', mode='static', reduce=reduce,
                                  rows=rows, rule='ref', static_exp=-7, tag='', code_dtype='uint8',
                                  exponent_dtype='int32', weight_format='atlas_e4m3',
                                  dequantization='e4m3(code)*2^exponent').items()))
        swap = IndexMap(4, ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1), (0, 0, 1, 0)), (0, 0, 0, 0))
        nodes = (
            node('v', 'input', (), (1, 2, 37, 5), 'f32', effect='input'),
            node('p', 'input', (), (1, 2, 3, 37), 'i8', effect='input'),
            node('sp', 'input', (), (), 'i32', effect='input'),
            node('t', 'transpose', ('v',), (1, 2, 5, 37), 'f32', maps=(swap, pointwise_identity_maps(4, 1)[-1])),
            node('b', 'f32_to_bf16', ('t',), (1, 2, 5, 37), 'bf16', (('numeric_semantics', 'f32-to-bf16-rne-v1'),),
                 pointwise_identity_maps(4, 1)),
            node('codes', 'atlas.quantize_act.codes', ('b',), (1, 2, 5, 37), 'i8', quant),
            node('exp', 'atlas.quantize_act.exponent', ('b',), (), 'i32', quant),
            node('y', 'atlas.pv_matmul', ('p', 'sp', 'codes', 'exp'), (1, 2, 3, 5), 'f32', tuple(sorted(ATTRS.items()))),
        )
        return KernelRequest(nodes, ('y',), ('external',), (('v', 'external'), ('p', 'external'), ('sp', 'external')),
                             TARGET_IDENTITY, 'diagnostic')

    def test_transpose_moves_through_convert_and_quantizer_into_pv_storage(self):
        rewritten, receipt = propagate_layouts(self._graph(), AtlasLayoutRules())
        self.assertNotIn('transpose', [node.op for node in rewritten.nodes])
        y = rewritten.node('y')
        self.assertEqual(dict(y.attrs)['rhs_storage_permutation'], '0,1,3,2')
        self.assertEqual(rewritten.node(y.inputs[2]).type.shape, (1, 2, 37, 5))
        region = KernelRequest(
            (*(n for n in rewritten.nodes if n.id in ('p', 'sp')),
             replace(rewritten.node(y.inputs[2]), op='input', inputs=(), attrs=(), effect='input'),
             replace(rewritten.node(y.inputs[3]), op='input', inputs=(), attrs=(), effect='input'), y),
            ('y',), ('external',), tuple((key, 'external') for key in ('p', 'sp', y.inputs[2], y.inputs[3])),
            TARGET_IDENTITY, 'diagnostic')
        plan = native.prepare_source(region)
        self.assertEqual((plan.m, plan.n, plan.k), (3, 5, 37))
        self.assertEqual(plan.record()['operand_storage_permutations'], [[0, 1, 2, 3], [0, 1, 3, 2]])

    def test_per_axis_quantizer_keeps_the_transpose(self):
        for rows, reduce in ((2, 'tensor'), (1, 'axis')):
            graph = self._graph(rows=rows, reduce=reduce)
            rewritten, _ = propagate_layouts(graph, AtlasLayoutRules())
            self.assertEqual(rewritten.digest(), graph.digest())


if __name__ == '__main__':
    unittest.main()


class PermutedRouteSelectionTest(unittest.TestCase):
    def test_counted_route_reads_only_an_rhs_final_axes_swap(self):
        import os
        from atlas_mlir_native.quantized_loop_sizing import counted_reads_permutation, size_counted
        from atlas_mlir_native.quantized_row_blocks import NoFittingRowBlock, prepare_schedule

        swap = contraction((1, 2, 3, 37), (1, 2, 37, 5), (1, 2, 3, 5), rhs_storage_permutation='0,1,3,2')
        both = contraction((1, 3, 2, 37), (1, 2, 37, 5), (1, 2, 3, 5),
                           lhs_storage_permutation='0,2,1,3', rhs_storage_permutation='0,1,3,2')
        self.assertTrue(counted_reads_permutation(native.prepare_source(swap)))
        self.assertFalse(counted_reads_permutation(native.prepare_source(both)))
        sizing = size_counted(native.prepare_source(both))
        self.assertEqual(sizing.record()['route'], 'k32_tiles')
        self.assertEqual(sizing.record()['reason'], 'operand_storage_permutation')
        with patch.dict(os.environ, {'ATLAS_QLOOP_COUNTED_RHS_SWAP': '0'}):
            self.assertFalse(counted_reads_permutation(native.prepare_source(swap)))
            sizing = size_counted(native.prepare_source(swap))
            self.assertEqual(sizing.record()['reason'], 'operand_storage_permutation')
        with self.assertRaises(NoFittingRowBlock):
            prepare_schedule(swap)


@unittest.skipUnless(__import__('os').environ.get('MERLIN_NATIVE_SNAPSHOT'), 'select a native snapshot')
class PermutedQuantizedLoopPublicationTest(unittest.TestCase):
    @patch.dict(__import__('os').environ, {'ATLAS_QLOOP_COUNTED_RHS_SWAP': '0'})
    def test_permuted_contraction_publishes_and_replays_the_k32_route(self):
        from atlas_mlir_native import quantized_loop
        from atlas_mlir_native.quantized_loop_sizing import selected_route
        from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options

        source = contraction((1, 2, 3, 37), (1, 2, 37, 5), (1, 2, 3, 5), rhs_storage_permutation='0,1,3,2')
        with codegen_options(CodegenOptions(io_memory_bytes=int(__import__('os').environ.get('MERLIN_NATIVE_IO_BYTES', '67108864')))), tempfile.TemporaryDirectory(dir=__import__('os').environ.get('TMPDIR')) as temp:
            destination = Path(temp) / 'compiled'
            from merlin.semantic_compiler.snapshot import open_native_snapshot
            snapshot = open_native_snapshot(Path(__import__('os').environ['MERLIN_NATIVE_SNAPSHOT']))
            quantized_loop.compile_source(snapshot, source, target_source=ATLAS, destination=destination, limits=__import__('merlin.semantic_compiler.search', fromlist=['SearchLimits']).SearchLimits())
            route = selected_route(native.prepare_source(source), destination)
            self.assertEqual(route, 'k32_tiles')


class PartialAbsorptionTest(unittest.TestCase):
    """Head-split permutations stay materialized on codes; only a final-axes swap is absorbed."""

    def _graph(self, columns, stored, kind):
        quant = tuple(sorted(dict(semantic_kind='static_activation_quantizer', mode='static', reduce='tensor',
                                  rows=1, rule='ref', static_exp=-7, tag='', code_dtype='uint8',
                                  exponent_dtype='int32', weight_format='atlas_e4m3',
                                  dequantization='e4m3(code)*2^exponent').items()))
        rank = 4
        read = IndexMap(rank, tuple(tuple(int(j == c) for j in range(rank)) for c in columns), (0,) * rank)
        logical = [0] * rank
        for i, c in enumerate(columns):
            logical[c] = stored[i]
        f32 = lambda shape: TensorType(tuple(shape), 'f32', 'raw-bit-pattern')  # noqa: E731
        nodes = (
            SemanticNode('v', 'input', (), f32(stored), effect='input'),
            SemanticNode('p', 'input', (), TensorType((1, 2, 3, logical[3]), 'i8', 'raw-bit-pattern'), effect='input'),
            SemanticNode('sp', 'input', (), TensorType((), 'i32', 'signed-i32'), effect='input'),
            SemanticNode('t', 'transpose', ('v',), f32(logical), index_maps=(read, pointwise_identity_maps(4, 1)[-1])),
            SemanticNode('b', 'f32_to_bf16', ('t',), TensorType(tuple(logical), 'bf16', 'raw-bit-pattern'),
                         (('numeric_semantics', 'f32-to-bf16-rne-v1'),), index_maps=pointwise_identity_maps(4, 1)),
            SemanticNode('codes', 'atlas.quantize_act.codes', ('b',), TensorType(tuple(logical), 'i8', 'raw-bit-pattern'), quant),
            SemanticNode('exp', 'atlas.quantize_act.exponent', ('b',), TensorType((), 'i32', 'signed-i32'), quant),
            SemanticNode('y', kind, ('p', 'sp', 'codes', 'exp'), f32((1, 2, 3, logical[2])), tuple(sorted(ATTRS.items()))),
        )
        return KernelRequest(nodes, ('y',), ('external',), (('v', 'external'), ('p', 'external'), ('sp', 'external')),
                             TARGET_IDENTITY, 'diagnostic')

    def test_head_split_is_materialized_on_codes_and_swap_absorbed(self):
        # K: stored [1,5(seq),2(head),4] -> logical [1,2,5,4]; innermost kept -> residual only.
        k = self._graph((0, 2, 1, 3), (1, 5, 2, 4), 'atlas.qk_matmul')
        rewritten, _ = propagate_layouts(k, AtlasLayoutRules())
        y = rewritten.node('y')
        self.assertNotIn('rhs_storage_permutation', dict(y.attrs))
        residual = rewritten.node(y.inputs[2])
        self.assertEqual((residual.op, residual.type.dtype, residual.type.shape), ('transpose', 'i8', (1, 2, 5, 4)))
        self.assertEqual(rewritten.node(residual.inputs[0]).op, 'atlas.quantize_act.codes')
        # V: stored [1,5(seq),2(head),4] -> logical V^T [1,2,4,5]; head split materialized, swap absorbed.
        v = self._graph((0, 3, 1, 2), (1, 5, 2, 4), 'atlas.pv_matmul')
        rewritten, _ = propagate_layouts(v, AtlasLayoutRules())
        y = rewritten.node('y')
        self.assertEqual(dict(y.attrs)['rhs_storage_permutation'], '0,1,3,2')
        residual = rewritten.node(y.inputs[2])
        self.assertEqual((residual.op, residual.type.dtype, residual.type.shape), ('transpose', 'i8', (1, 2, 5, 4)))
        plan = native.prepare_source(KernelRequest(
            (rewritten.node('p'), rewritten.node('sp'),
             replace(residual, op='input', inputs=(), index_maps=(), effect='input'),
             replace(rewritten.node(y.inputs[3]), op='input', inputs=(), attrs=(), effect='input'), y),
            ('y',), ('external',), tuple((key, 'external') for key in ('p', 'sp', residual.id, y.inputs[3])),
            TARGET_IDENTITY, 'diagnostic'))
        self.assertEqual((plan.m, plan.n, plan.k), (3, 4, 5))
