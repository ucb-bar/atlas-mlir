"""Blocked activation-VMEM / weight-column reuse for counted MXU1 qlinear loops."""
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import subprocess
import unittest
from unittest import mock

from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.blocked_reuse import (W_CHUNK_TILES, _check_stream_plan, blocked_a_rows, generated_dma,
                                             needs_extended_frame, stream_plan, virtual_blocked,
                                             weight_stream_enabled)
from atlas_mlir_native.exponent_restoration import Restoration
from atlas_mlir_native.restoration_budget import fallback_tiles
from atlas_mlir_native.quantized_loop import execution_layout, operand_reuse, virtual_source
from atlas_mlir_native.restoration_budget import instruction_bound
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.semantic_compiler.model import TensorType
from test_already_quantized import source_request

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('ATLAS_OOT_BIN_DIR', ROOT/'build/bin'))


def scalar_plan(m, n, k, *, scalar_weight_exponent=True):
    source = source_request(m=m, n=n, k=k, batch=())
    if scalar_weight_exponent:
        source = replace(source, nodes=tuple(
            replace(node, type=TensorType((), 'i32', 'raw-bit-pattern')) if node.id == 'sw' else node
            for node in source.nodes))
    return prepare_source(source)


def generate(plan, *, raw=False):
    with codegen_options(CodegenOptions(program_size_limit_bytes=65536, io_memory_bytes=1 << 26)):
        layout = execution_layout(plan)
        if not raw:
            return layout, virtual_source(plan, layout)
        # Unprinted emitter text keeps the SSA names used by the order checks.
        counts = tuple((value + 31)//32 for value in (plan.m, plan.n, plan.k))
        restoration = Restoration(plan, layout, scalar_fallback=bool(fallback_tiles(plan)), hoist_factors=True)
        return layout, virtual_blocked(counts, tuple(layout['input_addresses'][:2]), layout['output_addresses'][0],
                                       rows=layout['operand_reuse_rows'], restoration=restoration,
                                       output_window_bytes=layout['output_bytes']+layout['status_bytes'])


class BlockedReuseTest(unittest.TestCase):
    def test_policy_selects_largest_fitting_dividing_block(self):
        self.assertEqual(blocked_a_rows(scalar_plan(64, 64, 64)), 2)
        self.assertEqual(blocked_a_rows(scalar_plan(50, 2048, 720)), 2)
        # The default 192-product body keeps native-route tool calls in budget;
        # the explicit 384-product build uses sixteen rows and the opt-in frame.
        self.assertEqual(blocked_a_rows(scalar_plan(1024, 768, 768)), 8)
        with mock.patch.dict(os.environ, {'ATLAS_QLOOP_BLOCK_PRODUCTS': '384'}):
            self.assertEqual(blocked_a_rows(scalar_plan(1024, 768, 768)), 16)
            self.assertEqual(blocked_a_rows(scalar_plan(1024, 64, 2048)), 4)
        with mock.patch.dict(os.environ, {'ATLAS_QLOOP_BLOCK_PRODUCTS': '385'}), self.assertRaises(ValueError):
            blocked_a_rows(scalar_plan(1024, 768, 768))
        self.assertTrue(needs_extended_frame(16, 24))
        self.assertFalse(needs_extended_frame(8, 24))
        self.assertFalse(needs_extended_frame(2, 23))
        self.assertEqual(blocked_a_rows(scalar_plan(96, 64, 64)), 3)
        # Long K is chunked; 384 unrolled products per column bound the block.
        self.assertEqual(blocked_a_rows(scalar_plan(64, 64, 800)), 2)
        self.assertEqual(blocked_a_rows(scalar_plan(50, 720, 2048)), 2)
        self.assertEqual(blocked_a_rows(scalar_plan(1024, 64, 2048)), 2)
        # One M tile already streams W once; per-row weight exponents keep the
        # existing restoration path.
        self.assertIsNone(blocked_a_rows(scalar_plan(32, 64, 64)))
        self.assertIsNone(blocked_a_rows(scalar_plan(64, 64, 64, scalar_weight_exponent=False)))
        self.assertEqual(operand_reuse(scalar_plan(32, 64, 64)), ('resident-a', None))

    def test_batched_heads_stage_each_block_once_and_compile(self):
        # Attention-shaped batched loops: per-head (rank-3) or shared weights.
        for per_head in (True, False):
            with self.subTest(per_head=per_head):
                source = source_request(m=50, n=163, k=64, batch=(15,))
                source = replace(source, nodes=tuple(
                    replace(node, type=TensorType((), 'i32', 'raw-bit-pattern')) if node.id == 'sw' else
                    replace(node, type=TensorType((15, 163, 64), 'i8', 'raw-bit-pattern')) if node.id == 'w' and per_head else node
                    for node in source.nodes))
                plan = prepare_source(source)
                self.assertEqual(operand_reuse(plan), ('blocked-a-vmem', 2))
                _, virtual = generate(plan)
                self.assertIn('^blk_b_header', virtual)
                self.assertEqual(virtual.count('"atlas.virtual_dma_load_bf16"'), 2)
                full = subprocess.run([str(BIN/'atlas-opt'), '--atlas-compile=program-size-limit-bytes=65536', '-'],
                                      input=virtual, capture_output=True, text=True, timeout=120)
                self.assertEqual(full.returncode, 0, full.stderr[-3000:])
        self.assertEqual(generated_dma((2, 6, 2), 2, batch=15)['transfer_bytes'],
                         15 * (2 * 2 + 6 * 2) * 1024 + (15 * 12 + 2) * 2048)

    def test_generated_dma_reduces_weight_reloads_by_block(self):
        self.assertEqual(generated_dma((32, 24, 24), 16)['transfer_bytes'],
                         768 * 1024 + 2 * 24 * 24 * 1024 + (768 + 2) * 2048)
        self.assertEqual(generated_dma((32, 24, 24), 8)['transfer_bytes'],
                         768 * 1024 + 4 * 24 * 24 * 1024 + (768 + 2) * 2048)
        self.assertEqual(generated_dma((32, 24, 24))['transfer_bytes'], 21_237_760)

    def test_every_tile_product_keeps_row_column_and_k_order(self):
        for shape in ((64, 64, 64), (96, 64, 768), (50, 96, 720), (64, 64, 1600)):
            with self.subTest(shape=shape):
                plan = scalar_plan(*shape)
                layout, virtual = generate(plan, raw=True)
                rows = layout['operand_reuse_rows']
                self.assertEqual(layout['operand_reuse'], 'blocked-a-vmem')
                kc = (shape[2] + 31)//32
                # One block of activation tiles, one weight column, two hoisted exponent pages.
                self.assertEqual(virtual.count('"atlas.virtual_dma_load_fp8"'), rows*kc + kc)
                self.assertEqual(virtual.count('"atlas.virtual_dma_load_bf16"'), 2)
                saves = re.findall(r'"atlas.virtual_save"\(%\S+, %blk_a(\d+)_(\d+), %blk_al(\d+)\)', virtual)
                self.assertEqual([(int(i), int(k), int(t)) for i, k, t in saves],
                                 [(t//kc, t % kc, t) for t in range(rows*kc)])
                products = re.findall(r'%blk_acc(\d+)_(\d+)_s, %blk_acc\d+_\d+ = "atlas.virtual_mxu_(reset|accumulate)"'
                                      r'\(%\S+, %blk_x(\d+)_(\d+), %blk_wt(\d+)_(\d+)', virtual)
                self.assertEqual(len(products), rows*kc)
                by_row = {}
                for row, k, kind, a_row, a_k, pair, w_k in products:
                    self.assertEqual((row, k), (a_row, a_k))
                    self.assertEqual(k, w_k)
                    self.assertEqual(int(pair), int(row) - int(row) % 2)
                    self.assertEqual(kind, 'reset' if k == '0' else 'accumulate')
                    by_row.setdefault(int(row), []).append(int(k))
                self.assertEqual(by_row, {row: list(range(kc)) for row in range(rows)})
                # Weight is pushed once per K tile and row pair.
                self.assertEqual(virtual.count('"atlas.virtual_mxu_load_weight"'), kc*((rows + 1)//2))
                # Each later 24-tile weight chunk reseeds every row from the
                # partial sum saved by the previous chunk, in chunk order.
                chunks = list(range(24, kc, 24))
                carries = re.findall(r'%blk_carry(\d+)_(\d+)_s, %blk_carry\d+_\d+ = "atlas.virtual_restore"', virtual)
                partials = re.findall(r'%blk_yc(\d+)_(\d+)_s = "atlas.virtual_save"', virtual)
                expected = sorted((row, start) for start in chunks for row in range(rows))
                self.assertEqual(sorted((int(r), int(c)) for r, c in carries), expected)
                self.assertEqual(sorted((int(r), int(c) + 24) for r, c in partials), expected)
                for row, start in expected:
                    self.assertRegex(virtual, rf'"atlas.virtual_mxu_load_acc_bf16"\(%\S+, %blk_carry{row}_{start}\)')

    def test_scalar_exponent_factors_and_verdict_are_hoisted_once(self):
        plan = scalar_plan(96, 64, 768)
        _, virtual = generate(plan, raw=True)
        entry, loops = virtual.split('^blk_m_header(', 1)
        # Both broadcast factors are reduced once, before any loop; each tile
        # only restores them, multiplies twice and reads the launch verdict.
        self.assertEqual(entry.count('kind = "col_sum"'), 2)
        self.assertEqual(entry.count('kind = "row_sum"'), 2)
        self.assertNotIn('"atlas.virtual_vpu_reduce"', loops)
        # The launch-invariant guard is taken once at entry; admitted tiles are
        # restored ((result*lhs)*rhs) and stored inline in the column body, so
        # stores overlap later row pairs. Refusal zero-fills every tile.
        self.assertEqual(entry.count('%restore_verdict)'), 1)
        self.assertEqual(entry.count('atlas.exponent_restoration_guard = "normal_pow2_v1"'), 1)
        self.assertNotIn('%restore_verdict', loops)
        self.assertNotIn('^blk_r_header', virtual)
        self.assertEqual(loops.count('kind = "mul"'), 2 * 3)
        self.assertEqual(len(re.findall(r'%blk_o\d+_s = "atlas.virtual_dma_store_bf16"', loops)), 3)
        self.assertIn('^blk_z_header', entry)

    def test_extended_frame_marker_is_dram_mode_only(self):
        plan = scalar_plan(64, 64, 64)
        _, virtual = generate(plan)
        self.assertNotIn('atlas.dram_extended_spill_frame', virtual)
        marked = virtual.replace('atlas.retain_bf16_accumulators', 'atlas.retain_bf16_accumulators, atlas.dram_extended_spill_frame', 1)
        full = subprocess.run([str(BIN/'atlas-opt'), '--atlas-compile=program-size-limit-bytes=65536', '-'],
                              input=marked, capture_output=True, text=True, timeout=120)
        self.assertEqual(full.returncode, 0, full.stderr[-3000:])
        self.assertIn('atlas.dram_extended_spill_frame', full.stdout.split('\n', 1)[0])
        self.assertIn('frame_words_available = 126976', full.stdout)
        timing = subprocess.run([str(BIN/'atlas-opt'), '--verify-atlas-timing', '-'],
                                input=full.stdout, capture_output=True, text=True, timeout=60)
        self.assertEqual(timing.returncode, 0, timing.stderr[-3000:])
        bad = marked.replace('atlas.dram_extended_spill_frame', 'atlas.dram_extended_spill_frame = 1 : i32', 1)
        rejected = subprocess.run([str(BIN/'atlas-opt'), '--atlas-compile', '-'],
                                  input=bad, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('extended spill frame is a unit marker', rejected.stderr)

    def test_registered_pipeline_timing_and_instruction_bound(self):
        for shape in ((64, 64, 64), (96, 64, 768)):
            with self.subTest(shape=shape):
                plan = scalar_plan(*shape)
                _, virtual = generate(plan)
                full = subprocess.run([str(BIN/'atlas-opt'), '--atlas-compile=program-size-limit-bytes=65536', '-'],
                                      input=virtual, capture_output=True, text=True, timeout=120)
                self.assertEqual(full.returncode, 0, full.stderr[-3000:])
                timing = subprocess.run([str(BIN/'atlas-opt'), '--verify-atlas-timing', '-'],
                                        input=full.stdout, capture_output=True, text=True, timeout=60)
                self.assertEqual(timing.returncode, 0, timing.stderr[-3000:])
                emitted = subprocess.run([str(BIN/'atlas-emit'), '--program-json', '-'],
                                         input=full.stdout, capture_output=True, text=True, timeout=60)
                self.assertEqual(emitted.returncode, 0, emitted.stderr[-3000:])
                bound = instruction_bound(virtual, full.stdout, json.loads(emitted.stdout))
                self.assertTrue(bound['admitted'])


class WeightStreamTest(unittest.TestCase):
    """Opt-in streamed issue order (ATLAS_QLOOP_WEIGHT_STREAM=1)."""

    def test_plan_bounds_registers_and_loads_each_tile_once_in_order(self):
        # One pair: a single chunk with a 12-tile lookahead, no carries.
        chunks, prologue, after = stream_plan(2, 23)
        self.assertEqual(chunks, [range(0, 23)])
        self.assertEqual(prologue, list(range(12)))
        self.assertEqual(after[0], [12])
        self.assertEqual(after[10], [22])
        self.assertEqual(after[11:], [[]] * 12)
        # Several pairs: balanced <=12-tile chunks; chunk j+1 spread over chunk j.
        chunks, prologue, after = stream_plan(8, 24)
        self.assertEqual(chunks, [range(0, 12), range(12, 24)])
        self.assertEqual(prologue, list(range(12)))
        self.assertEqual([i for i, tiles in enumerate(after) if tiles], list(range(0, 48, 4)))
        self.assertEqual(stream_plan(2, 30)[0], [range(0, 30)])
        self.assertEqual([len(c) for c in stream_plan(4, 30)[0]], [10, 10, 10])
        for rows, kc in ((2, 1), (2, 64), (3, 5), (8, 24), (16, 24), (4, 64), (6, 13)):
            with self.subTest(rows=rows, kc=kc):
                chunks, prologue, after = stream_plan(rows, kc)
                self.assertLessEqual(_check_stream_plan(rows, kc, chunks, prologue, after), W_CHUNK_TILES)

    def test_plan_checker_refuses_bad_plans(self):
        chunks, prologue, after = stream_plan(8, 24)
        late = [list(t) for t in after]
        late[0], late[-1] = [], late[0]
        with self.assertRaises(ValueError):
            _check_stream_plan(8, 24, chunks, prologue, late)  # loads out of order
        with self.assertRaises(ValueError):
            _check_stream_plan(8, 24, chunks, prologue[:-1], after)  # tile 11 never loaded
        with self.assertRaisesRegex(ValueError, 'holds 26 weight registers'):
            # Two 13-tile chunks live at once exceed the 24-register budget.
            _check_stream_plan(8, 26, [range(0, 13), range(13, 26)], list(range(13)),
                               [list(range(13, 26))] + [[] for _ in range(4 * 26 - 1)])

    def test_streamed_ir_keeps_every_chain_and_issues_loads_before_use(self):
        for shape in ((96, 64, 768), (50, 96, 720), (64, 64, 1600), (128, 64, 64)):
            with self.subTest(shape=shape):
                plan = scalar_plan(*shape)
                with mock.patch.dict(os.environ, {'ATLAS_QLOOP_WEIGHT_STREAM': '0'}):
                    _, legacy = generate(plan, raw=True)
                with mock.patch.dict(os.environ, {'ATLAS_QLOOP_WEIGHT_STREAM': '1'}):
                    layout, streamed = generate(plan, raw=True)
                rows, kc = layout['operand_reuse_rows'], (shape[2] + 31)//32
                self.assertEqual(layout['operand_reuse_schedule'], 'weight-stream-v1')
                key = lambda text: sorted(re.findall(r'"atlas\.virtual_[a-z_0-9]+"', text))
                # Same operations; the only additions are chunk carries.
                chunks = stream_plan(rows, kc)[0]
                extra = (len(chunks) - 1) * rows - (len(range(24, kc, 24)) * rows)
                self.assertEqual(len(key(streamed)), len(key(legacy)) + 2 * extra)
                products = re.findall(r'%blk_acc(\d+)_(\d+)_s, %blk_acc\d+_\d+ = "atlas.virtual_mxu_(reset|accumulate)"', streamed)
                by_row = {}
                for row, k, kind in products:
                    self.assertEqual(kind, 'reset' if k == '0' else 'accumulate')
                    by_row.setdefault(int(row), []).append(int(k))
                self.assertEqual(by_row, {row: list(range(kc)) for row in range(rows)})
                body = streamed.split('^blk_n_body(', 1)[1].split('^blk_n_next(', 1)[0]
                loads = [int(k) for k in re.findall(r'%blk_w(\d+)_s, %blk_w\d+ = "atlas.virtual_dma_load_fp8"', body)]
                self.assertEqual(loads, list(range(kc)))
                for k in range(kc):
                    self.assertLess(body.index(f'%blk_w{k}_s, %blk_w{k} ='), body.index(f', %blk_w{k})'))
                # Some weight load is issued after an MXU product of the same
                # column whenever K exceeds one chunk or lookahead.
                if any(stream_plan(rows, kc)[2]):
                    self.assertLess(body.index('"atlas.virtual_mxu_reset"'), body.rindex('"atlas.virtual_dma_load_fp8"'))
                # Activation staging keeps eight loads launched ahead of their saves.
                stage = streamed.split('^blk_m_body(', 1)[1].split('^blk_n_header(', 1)[0]
                order = re.findall(r'^ +%blk_a(l|s)(\d+)_s\b', stage, re.M)
                ahead = min(rows * kc, 8)
                self.assertEqual(order[:ahead], [('l', str(t)) for t in range(ahead)])
                self.assertEqual(order[ahead + (rows * kc > 8)], ('s', '0'))
                self.assertEqual(sorted(order), sorted([('l', str(t)) for t in range(rows * kc)] +
                                                       [('s', str(t)) for t in range(rows * kc)]))

    def test_streamed_registered_pipeline_timing_and_instruction_bound(self):
        for shape in ((50, 96, 720), (128, 64, 768)):
            with self.subTest(shape=shape), mock.patch.dict(os.environ, {'ATLAS_QLOOP_WEIGHT_STREAM': '1'}):
                plan = scalar_plan(*shape)
                _, virtual = generate(plan)
                full = subprocess.run([str(BIN/'atlas-opt'), '--atlas-compile=program-size-limit-bytes=65536', '-'],
                                      input=virtual, capture_output=True, text=True, timeout=120)
                self.assertEqual(full.returncode, 0, full.stderr[-3000:])
                timing = subprocess.run([str(BIN/'atlas-opt'), '--verify-atlas-timing', '-'],
                                        input=full.stdout, capture_output=True, text=True, timeout=60)
                self.assertEqual(timing.returncode, 0, timing.stderr[-3000:])
                emitted = subprocess.run([str(BIN/'atlas-emit'), '--program-json', '-'],
                                         input=full.stdout, capture_output=True, text=True, timeout=60)
                self.assertEqual(emitted.returncode, 0, emitted.stderr[-3000:])
                self.assertTrue(instruction_bound(virtual, full.stdout, json.loads(emitted.stdout))['admitted'])

    def test_switch_is_validated(self):
        with mock.patch.dict(os.environ, {'ATLAS_QLOOP_WEIGHT_STREAM': 'yes'}), self.assertRaises(ValueError):
            weight_stream_enabled()


if __name__ == '__main__':
    unittest.main()
