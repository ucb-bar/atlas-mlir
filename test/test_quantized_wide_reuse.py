"""Wider bounded activation caching keeps the original ordered arithmetic."""
from atlas_mlir_native.options import codegen_options, current_codegen_options

from dataclasses import replace
import unittest

from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.quantized_loop import execution_layout, virtual_source
from atlas_mlir_native.quantized_operand_reuse import activation_residency, WIDE_CACHE_TILES
from test_already_quantized import source_request


class WideReuseTest(unittest.TestCase):
    def setUp(self):

        options = codegen_options(replace(current_codegen_options(), io_memory_bytes=64*1024*1024))
        options.__enter__()
        self.addCleanup(options.__exit__, None, None, None)

    def test_recorded_candidate_bounds_and_tamper_rejection(self):
        for k in (32, 2048, 2049, 5632, 6144, 6145, 8192):
            plan = prepare_source(source_request(m=1,n=33,k=k,batch=()))
            cache = activation_residency(plan, 'wide-cache')
            self.assertEqual(cache.tile_count, min((k+31)//32,WIDE_CACHE_TILES))
            layout = execution_layout(plan,operand_reuse='wide-cache')
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
                virtual_source(plan,layout)
            layout['operand_reuse_cached_tiles'] -= 1
            with self.assertRaisesRegex(ValueError,'schedule differs'):
                virtual_source(plan,layout)
        plan = prepare_source(source_request(m=1,n=32,k=5632,batch=()))
        self.assertIsNone(activation_residency(plan,'wide-cache'))

    def test_native_wide_publication_and_rebinding(self):
        import tempfile
        from pathlib import Path
        from atlas_mlir_native import quantized_loop, quantized_loop_c
        from atlas_mlir_native.selection_materialization import SelectionCapture, bind_counted
        from merlin.compiler.build.materialization import canonical_request
        from merlin.compiler.semantic.search.exploration import SearchLimits
        from test_exponent_restoration import ROOT
        from test_looped_mnk import build_snapshot
        source = source_request(m=1,n=33,k=5632,batch=())
        canonical = canonical_request(source,source_identity_policy='provenance')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = SelectionCapture(build_snapshot(root/'snapshot'))
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='wide-cache')):
                quantized_loop.compile_source(capture,canonical,target_source=ROOT,
                    destination=root/'compiled',limits=SearchLimits())
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
                with self.assertRaisesRegex(ValueError, 'sizing context changed'):
                    bind_counted(source,canonical,root/'compiled',root/'different-options',capture,target_source=ROOT)
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='wide-cache')):
                bind_counted(source,canonical,root/'compiled',root/'bound',capture,target_source=ROOT)
                record, files = quantized_loop_c.prepare_c_package(source,root/'bound','wide',target_source=ROOT)
                self.assertEqual(record['output_node_ids'],list(source.outputs))
                self.assertTrue(files)

if __name__ == '__main__':
    unittest.main()
