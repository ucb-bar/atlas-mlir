"""Slicing, source offsets and relocation for the shared float emitter."""
import json
from pathlib import Path
import unittest

from atlas_mlir_native import exact_float_application as app
from atlas_mlir_native import exact_float_device as device
from atlas_mlir_native.limits import functional_instruction_limit
from atlas_mlir_native.native_support import DRAM_BASE
from atlas_mlir_native.options import CodegenOptions, codegen_options
from atlas_test_fixtures.exact_float import request


class ExactFloatScheduleTest(unittest.TestCase):
    def test_binary_lowering_refuses_before_emission(self):
        for op in ("bf16_add", "bf16_sub"):
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, "no authored cast lowering"):
                device.virtual_program(device.prepare_plan(request(op)))

    def test_full_and_tail_source_mapping(self):
        for op in device.OPS:
            chunk=app.prepare_plan(request(op,device.MAX_LEAF_ELEMENTS[op]+3)).chunk_elements
            count=2*chunk+3
            p=app.prepare_plan(request(op,count))
            self.assertEqual(len(p.bodies),2)
            offsets=[0,chunk,2*chunk]
            self.assertEqual(len(p.launches),len(offsets))
            self.assertEqual([row['body_index'] for row in p.launches],[0,0,1])
            self.assertEqual([r['input_offset_bytes'] for r in p.launches],[i*p.plan.width for i in offsets])
            self.assertEqual([r['output_bytes'] for r in p.launches],[min(chunk,count-i)*p.plan.output_width for i in offsets])

    def test_selected_io_window_caps_larger_chunks(self):
        for window,expected in ((262144,32256),(67108864,43008)):
            with codegen_options(CodegenOptions(io_memory_bytes=window)):
                p=app.prepare_plan(request('f32_neg',100000))
                self.assertEqual(p.chunk_elements,expected)
                self.assertTrue(all(device.prepare_plan(body).workspace_bytes<=window for body in p.bodies))

    def test_scoped_budget_preserves_default_and_complete_tail(self):
        source = request('bf16_add', 131075)
        self.assertEqual(functional_instruction_limit(), 1_000_000)
        self.assertEqual(len(app.prepare_plan(source).launches), 129)
        with codegen_options(CodegenOptions(io_memory_bytes=67108864,
                                            execution_instruction_limit=128_000_000)):
            plan = app.prepare_plan(source)
            self.assertEqual(plan.chunk_elements, 131072)
            self.assertEqual(len(plan.launches), 2)
            self.assertEqual(plan.launches[-1]['input_bytes'], 6)
            self.assertEqual(plan.launches[-1]['output_offset_bytes'], 262144)
        self.assertEqual(functional_instruction_limit(), 1_000_000)

    def test_exact_float_refuses_invalid_complete_spans_without_tools(self):
        for op in device.OPS:
            for base in (True, -32, 0x08000001, 0x07ffffe0, 0x08010000,
                             0x0800ffe0, 0xffffffe0, 1 << 32):
                with self.subTest(op=op, base=base), self.assertRaisesRegex(ValueError, "DMA memory windows"):
                    device.prepare_plan(request(op), io_memory_base=base)

    def test_exact_float_default_records_on_pinned_merlin(self):
        expected = json.loads((Path(__file__).parent / "fixtures/exact-float-default-records.json").read_text())
        for op in expected:
            with self.subTest(op=op):
                self.assertEqual(request(op).digest(), expected[op]["source_request_digest"])
                self.assertEqual(device.prepare_plan(request(op)).record(), expected[op])
                self.assertEqual(device.prepare_plan(request(op), io_memory_base=DRAM_BASE).record(), expected[op])

    def test_exact_float_scratchpad_span_may_end_at_window_boundary(self):
        for op in device.OPS:
            source = request(op)
            size = device.prepare_plan(source).workspace_bytes
            plan = device.prepare_plan(source, io_memory_base=0x08010000 - size)
            self.assertEqual(plan.status_address + 32, 0x08010000)
            with self.assertRaises(ValueError):
                device.prepare_plan(source, io_memory_base=plan.io_memory_base + 32)
