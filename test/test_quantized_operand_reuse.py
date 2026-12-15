"""MXU1 residency preserves transport, K order, exponent checks and memory."""
from atlas_mlir_native.options import codegen_options, current_codegen_options

from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import unittest


from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.binding import DRAM_BASE, NATIVE_PIPELINES
from atlas_mlir_native.quantized_loop import execution_layout, virtual_source
from atlas_mlir_native.quantized_operand_reuse import activation_residency
from test_already_quantized import source_request
from test_exponent_restoration import BIN, ROOT


class QuantizedOperandReuseTest(unittest.TestCase):
    def test_quantized_cache_does_not_select_or_change_mxu0(self):
        from atlas_mlir_native.looped_tiling import _virtual
        from types import SimpleNamespace
        geometry = SimpleNamespace(counts=(1, 2, 1), tile_bytes=(1024, 1024, 2048),
                                   buffer_bytes=(1024, 2048, 4096))
        addresses, output = (DRAM_BASE, DRAM_BASE + 2048), DRAM_BASE + 4096
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
            original = _virtual(geometry, addresses, output, unit=0)
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='row-cache')):
            self.assertEqual(_virtual(geometry, addresses, output, unit=0), original)
        with self.assertRaisesRegex(ValueError, 'requires MXU1'):
            _virtual(geometry, addresses, output, unit=0, cache_a=True)

    def test_recorded_schedule_survives_option_change(self):
        plan = prepare_source(source_request(m=1, n=65, k=257, batch=()))
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='row-cache')):
            layout = execution_layout(plan)
            virtual = virtual_source(plan, layout)
        self.assertEqual(layout['operand_reuse_requested'], 'row-cache')
        self.assertEqual(layout['operand_reuse'], 'row-cache')
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
            self.assertEqual(virtual_source(plan, layout), virtual)
        damaged = dict(layout, operand_reuse='ordered')
        with self.assertRaisesRegex(ValueError, 'schedule differs'):
            virtual_source(plan, damaged)

    def test_default_layout_and_sizing_identity_omit_new_fields(self):
        from atlas_mlir_native.quantized_loop_sizing import _identity
        from merlin.compiler.semantic.search.exploration import SearchLimits
        plan = prepare_source(source_request(m=1, n=65, k=257, batch=()))
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
            layout = execution_layout(plan)
        self.assertNotIn('operand_reuse_requested', layout)
        self.assertNotIn('operand_reuse', layout)
        identity = _identity(plan, virtual_source(plan, layout), ROOT, BIN, SearchLimits(), 'ordered')
        self.assertNotIn('exact_float_unroll', identity['codegen'])
        self.assertNotIn('operand_reuse_requested', identity)

    def test_default_materialization_identity_omits_ordered_policy(self):
        from atlas_mlir_native.application import AtlasApplicationAdapter
        from types import SimpleNamespace
        choice = SimpleNamespace(to_dict=lambda: dict(id='test', nodes=[], inputs=[], outputs=[],
                                                      resident_inputs=[], resident_outputs=[]))
        adapter = AtlasApplicationAdapter.__new__(AtlasApplicationAdapter)
        source = source_request(m=1, n=64, k=32, batch=())
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
            original = adapter.materialization_identity(source, choice)
        self.assertNotIn('quantized_operand_reuse', original['compilation_identity'])
        self.assertNotIn('exact_float_unroll', original['compilation_identity'])
        self.assertNotIn('exact_binary_lane_groups', original['compilation_identity'])
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered', exact_binary_lane_groups=True)):
            grouped = adapter.materialization_identity(source, choice)
        self.assertIs(grouped['compilation_identity'].pop('exact_binary_lane_groups'), True)
        self.assertEqual(grouped, original)

        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')), \
                codegen_options(replace(current_codegen_options(), exact_float_unroll=True)):
            unrolled = adapter.materialization_identity(source, choice)
        self.assertIs(unrolled['compilation_identity'].pop('exact_float_unroll'), True)
        self.assertEqual(unrolled, original)
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='row-cache')):
            cached = adapter.materialization_identity(source, choice)
        self.assertEqual(cached['compilation_identity']['quantized_operand_reuse'], 'row-cache')
        del cached['compilation_identity']['quantized_operand_reuse']
        self.assertEqual(cached, original)

    def test_native_sizing_binding_and_export_use_recorded_policy(self):
        from atlas_mlir_native import quantized_loop as loop, quantized_loop_c as native_c
        from atlas_mlir_native.quantized_loop_sizing import size_counted, selected_route
        from atlas_mlir_native.selection_materialization import SelectionCapture, bind_counted

        from merlin.compiler.semantic.search.exploration import SearchLimits
        from test_looped_mnk import build_snapshot
        source = source_request(m=1, n=65, k=65, batch=())
        canonical = replace(source, source_identity='canonical-policy-test')
        plan = prepare_source(canonical)
        with tempfile.TemporaryDirectory(prefix='atlas-row-cache-policy-') as directory, \
                codegen_options(replace(current_codegen_options(), io_memory_bytes=67108864)):
            directory = Path(directory)
            capture = SelectionCapture(build_snapshot(directory/'native'))
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='row-cache')):
                sized = size_counted(plan, target_source=ROOT)
                loop.compile_source(capture, canonical, target_source=ROOT,
                                    destination=directory/'materialized', limits=SearchLimits())
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
                self.assertIsNot(size_counted(plan, target_source=ROOT, operand_reuse='row-cache'), sized)
                recorded_layout = execution_layout(plan, operand_reuse=sized.record()['operand_reuse_requested'])
                self.assertEqual(recorded_layout['operand_reuse_requested'], 'row-cache')
                self.assertEqual(virtual_source(plan, recorded_layout).encode(),
                                 (directory/'materialized/atlas-virtual.mlir').read_bytes())
                self.assertNotEqual(virtual_source(plan, execution_layout(plan)),
                                    virtual_source(plan, recorded_layout))
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='row-cache')):
                self.assertEqual(selected_route(plan, directory/'materialized'), 'counted')
                bind_counted(source, canonical, directory/'materialized', directory/'bound',
                             capture, target_source=ROOT)
                record, files = native_c.prepare_c_package(source, directory/'bound', 'cached', target_source=ROOT)
                self.assertTrue(record)
                self.assertTrue(files)
            self.assertEqual((directory/'bound/atlas-virtual.mlir').read_bytes(),
                             (directory/'materialized/atlas-virtual.mlir').read_bytes())

    def test_capacity_single_consumer_and_expansion_refusals_keep_ordered_source(self):
        for k, n, admitted in ((1, 33, True), (2048, 64, True), (2049, 64, False), (32, 32, False)):
            plan = prepare_source(source_request(m=1, n=n, k=k, batch=()))
            with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='row-cache')):
                self.assertEqual(activation_residency(plan) is not None, admitted)
        plan = prepare_source(source_request(m=1, k=2049, batch=()))
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='row-cache')):
            cached = virtual_source(plan, execution_layout(plan))
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='ordered')):
            self.assertEqual(cached, virtual_source(plan, execution_layout(plan)))
        with self.assertRaises(ValueError), codegen_options(replace(current_codegen_options(), quantized_operand_reuse='unknown')):
            activation_residency(plan)

    def test_missing_cache_writer_is_rejected_by_standard_memory_proofs(self):
        plan = prepare_source(source_request(m=35, n=67, k=65, batch=()))
        with codegen_options(replace(current_codegen_options(), quantized_operand_reuse='row-cache')):
            virtual = virtual_source(plan, execution_layout(plan))
        lines = virtual.splitlines()
        writer = next(line for line in lines if '"atlas.virtual_save"' in line and '%cached_a0,' in line)
        # Retain the state chain but erase the only writer of the first slot.
        import re
        output = writer.strip().split(' = ')[0]
        before = re.search(r'"atlas.virtual_save"\((%[^,]+)', writer)[1]
        changed = '\n'.join(line.replace(output, before) for line in lines if line != writer)
        result = subprocess.run([str(BIN/'atlas-opt'), *NATIVE_PIPELINES['mandatory'], '-'],
                                input=changed, text=True, capture_output=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)

if __name__ == '__main__':
    unittest.main()
