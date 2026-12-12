"""Paired rows share operands without changing per-output K order."""
from atlas_mlir_native.options import codegen_options, current_codegen_options

from dataclasses import replace
import unittest

from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.exponent_restoration import Restoration
from atlas_mlir_native.quantized_loop import execution_layout,virtual_source as ordinary_source
from atlas_mlir_native.quantized_panel_reuse import admitted, virtual_source
from atlas_mlir_native.region_composition import rematerialize_scalar_constants
from atlas_mlir_native.restoration_budget import fallback_tiles
from test_already_quantized import source_request


def panel_virtual(plan,layout):
    return rematerialize_scalar_constants(virtual_source(plan,layout,
        Restoration(plan,layout,scalar_fallback=bool(fallback_tiles(plan)))))


class PanelReuseTest(unittest.TestCase):
    def setUp(self):

        options=codegen_options(replace(current_codegen_options(), io_memory_bytes=64*1024*1024))
        options.__enter__()
        self.addCleanup(options.__exit__,None,None,None)

    def test_small_odd_batched_and_unbounded_geometries_decline(self):
        for m,n,k,batch in ((32,64,1024,()),(65,64,1024,()),(64,32,1024,()),
                            (64,64,65,()),(64,64,6145,()),(64,64,1024,(2,))):
            plan=prepare_source(source_request(m=m,n=n,k=k,batch=batch))
            self.assertFalse(admitted(plan))
            with self.assertRaises(ValueError):
                panel_virtual(plan,execution_layout(plan))
            fallback=execution_layout(plan,operand_reuse='paired-cache')
            wide=execution_layout(plan,operand_reuse='wide-cache')
            self.assertEqual(ordinary_source(plan,fallback),ordinary_source(plan,wide))
        for m in (33,64,97,128):
            plan=prepare_source(source_request(m=m,n=35,k=1024,batch=()))
            self.assertTrue(admitted(plan))

    def test_recorded_policy_replay_and_native_rebinding(self):
        import tempfile
        from pathlib import Path
        from atlas_mlir_native import quantized_loop,quantized_loop_c
        from atlas_mlir_native.selection_materialization import SelectionCapture,bind_counted
        from merlin.compiler.build.materialization import canonical_request
        from merlin.compiler.semantic.search.exploration import SearchLimits
        from test_exponent_restoration import ROOT
        from test_looped_mnk import build_snapshot
        source=source_request(m=33,n=35,k=1025,batch=())
        plan=prepare_source(source)
        layout=execution_layout(plan,operand_reuse='paired-cache')
        self.assertEqual(layout['operand_reuse'],'paired-cache')
        for key in ('operand_reuse_panel_m_tiles','operand_reuse_panel_k_tiles','operand_reuse_cached_tiles'):
            changed={**layout,key:1}
            with self.assertRaisesRegex(ValueError,'schedule differs'):
                ordinary_source(plan,changed)
        canonical=canonical_request(source,source_identity_policy='provenance')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            capture=SelectionCapture(build_snapshot(root/'native'))
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='paired-cache')):
                quantized_loop.compile_source(capture,canonical,target_source=ROOT,
                    destination=root/'compiled',limits=SearchLimits())
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
                with self.assertRaisesRegex(ValueError, 'sizing context changed'):
                    bind_counted(source,canonical,root/'compiled',root/'different-options',capture,target_source=ROOT)
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='paired-cache')):
                bind_counted(source,canonical,root/'compiled',root/'bound',capture,target_source=ROOT)
                record,files=quantized_loop_c.prepare_c_package(source,root/'bound','paired',target_source=ROOT)
                self.assertEqual(record['output_node_ids'],list(source.outputs))
                self.assertTrue(files)
                self.assertEqual(ordinary_source(plan,layout),panel_virtual(plan,layout))

if __name__=='__main__':
    unittest.main()
