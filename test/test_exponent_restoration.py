"""Device readout against the retained independent host-domain reference."""
import json
import os
import re
from pathlib import Path
import subprocess
import unittest

import numpy as np

from atlas_mlir_native.already_quantized import prepare_source
from atlas_mlir_native.binding import DRAM_BASE, NATIVE_PIPELINES, NATIVE_CHECKS
from atlas_mlir_native.exponent_restoration import Restoration
from atlas_mlir_native.quantized_loop import execution_layout
from atlas_mlir_native.region_composition import rematerialize_scalar_constants
from test_already_quantized import source_request

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('ATLAS_OOT_BIN_DIR', ROOT/'build/bin'))
S = '!atlas.virtual_state'
T = '!atlas.virtual_bf16'


def raw_fixture(plan, layout):
    """Feed completed readouts through the typed hook without an MXU."""
    batches = int(np.prod(plan.batch_shape))
    out = layout['output_addresses'][0]
    restoration = Restoration(plan, layout, vector=False, logical_rows=False)
    def c(name, value):
        return f'%{name} = arith.constant {value-(1<<32) if value >= 1<<31 else value} : i32'
    pages = restoration.pages()
    carried = [i for i, page in enumerate(pages) if page[2]]
    page_names = ['restore_lpage', 'restore_rpage']
    args = ''.join(', %'+page_names[i] for i in carried)
    types = ', i32'*len(carried)
    params = ''.join(', %'+page_names[i]+': i32' for i in carried)
    initial = ''.join(', %page_base'+str(i) for i in carried)
    lines = ['module {',f'func.func @looped_matmul() -> {S} attributes {{atlas.input_dram_base = {DRAM_BASE} : i64, atlas.output_dram_base = {out} : i64, atlas.output_dram_bytes = {layout["output_bytes"]+layout["status_bytes"]} : i64}} {{',
             f'%start = "atlas.virtual_start"() : () -> {S}',*restoration.entry(),c('zero_m',0),c('input_base',DRAM_BASE),c('output_base',out)]
    for i, page in enumerate(pages):
        lines.append(c('page_base'+str(i), page[0]))
    lines += [f'cf.br ^batch_header(%restore_start, %zero_m, %input_base, %output_base{initial} : {S}, i32, i32, i32{types})',
             f'^batch_header(%bs: {S}, %batch: i32, %raw_address: i32, %batch_y: i32{params}):',c('batch_count',batches),
             '%more = arith.cmpi ult, %batch, %batch_count : i32',
             f'cf.cond_br %more, ^batch_body(%bs : {S}), ^all_done(%bs : {S})',
             f'^batch_body(%batch_start: {S}):',f'cf.br ^m_body(%batch_start : {S})',
             f'^m_body(%mb: {S}):','%ytile = arith.addi %batch_y, %zero_m : i32',c('input_bytes',2048),
             f'%read, %raw = "atlas.virtual_dma_load_bf16"(%mb, %raw_address, %input_bytes) : ({S}, i32, i32) -> ({S}, {T})',
             f'cf.br ^store(%read, %raw : {S}, {T})',f'^store(%ss: {S}, %result: {T}):',c('out_bytes',2048)]
    lines += restoration.tile(exponent_addresses=[page_names[i] if i in carried else 'page_base'+str(i) for i in range(2)])
    lines += [c('one',1),c('stride',2048),'%batch_next = arith.addi %batch, %one : i32',
             '%raw_next = arith.addi %raw_address, %stride : i32','%out_next = arith.addi %batch_y, %stride : i32']
    for i in carried:
        lines += [c('page_stride'+str(i),pages[i][2]),f'%next_page{i} = arith.addi %{page_names[i]}, %page_stride{i} : i32']
    next_pages = ''.join(', %next_page'+str(i) for i in carried)
    lines += [f'cf.br ^batch_header(%stored, %batch_next, %raw_next, %out_next{next_pages} : {S}, i32, i32, i32{types})',
             f'^all_done(%final: {S}):',*restoration.finish('final'),'}}']
    return rematerialize_scalar_constants('\n'.join(lines)+'\n')


def compile_fixture(source, *, pipeline='mandatory'):
    result = subprocess.run([str(BIN/'atlas-opt'),*NATIVE_PIPELINES[pipeline],'-'],input=source,
                            capture_output=True,text=True,timeout=30)
    if result.returncode:
        raise AssertionError(result.stderr)
    checked = subprocess.run([str(BIN/'atlas-opt'),*NATIVE_CHECKS,'--verify-atlas-timing','-'],input=result.stdout,
                             capture_output=True,text=True,timeout=30)
    if checked.returncode:
        raise AssertionError(checked.stderr)
    emitted = subprocess.run([str(BIN/'atlas-emit'),'--program-json','-'],input=result.stdout,
                             capture_output=True,text=True,timeout=30)
    if emitted.returncode:
        raise AssertionError(emitted.stderr)
    return result.stdout,json.loads(emitted.stdout)


@unittest.skipUnless((BIN/'atlas-opt').is_file(), 'Atlas compiler binaries unavailable')
class ExponentRestorationTest(unittest.TestCase):
    def test_counter_freshness_distinguishes_dynamic_iterations_with_equal_writer_sets(self):
        from atlas_mlir_native.restoration_budget import _fresh_counter_read, _natural_loops
        # Equal global {seed,update} writer IDs do not distinguish a load made
        # in an enclosing iteration from the current inner-header read.
        graph={0:[1],1:[2,4],2:[3],3:[1],4:[]}
        restores={10:(100,1,7),20:(200,0,7),30:(300,2,7)}
        effects={0:[('restore',200,7,20)],1:[('restore',100,7,10)],
                 2:[('restore',300,7,30)],3:[('save',400,7,50)],4:[]}
        members={1,2,3}
        self.assertFalse(_fresh_counter_read(1,members,10,20,restores=restores,effects=effects,successors=graph))
        self.assertTrue(_fresh_counter_read(1,members,10,30,restores=restores,effects=effects,successors=graph))
        effects[1].insert(0,('save',600,7,70))
        self.assertFalse(_fresh_counter_read(1,members,10,30,restores=restores,effects=effects,successors=graph))
        effects[1].pop(0)
        effects[2].insert(0,('save',500,7,60))
        self.assertFalse(_fresh_counter_read(1,members,10,30,restores=restores,effects=effects,successors=graph))
        # A nested body can execute the same update writer twice before
        # returning to the outer header. With step2^31, those two writes wrap
        # its counter back to zero despite identical global writer ID sets.
        nested={0:[1],1:[2,6],2:[3],3:[4,5],4:[3],5:[1],6:[]}
        nested_effects={block:[] for block in nested}
        nested_effects[1]=[('restore',100,7,10)]
        nested_effects[4]=[('restore',300,7,30),('save',400,7,50)]
        nested_restores={10:(100,1,7),30:(300,4,7)}
        self.assertFalse(_fresh_counter_read(1,{1,2,3,4,5},10,30,restores=nested_restores,
                                            effects=nested_effects,successors=nested))
        # Two entries into a cycle have no natural header. Dropping certified
        # backedges must expose it as an uncounted cycle and fail closed.
        with self.assertRaisesRegex(ValueError,'uncounted CFG cycle'):
            _natural_loops({0:[1,2],1:[2],2:[1,3],3:[]},0)

    def test_large_images_explicitly_refuse_unbudgeted_scalar_fallback(self):
        from atlas_mlir_native.quantized_loop import virtual_source
        from atlas_mlir_native.restoration_budget import instruction_bound
        plan=prepare_source(source_request(m=64,n=96,k=65,batch=()))
        layout=execution_layout(plan)
        self.assertEqual(layout['restoration_admission']['scalar_fallback_tile_budget'],0)
        self.assertEqual(layout['restoration_admission']['successful_exponent_domain'],'vector_domain_only')
        source=virtual_source(plan,layout)
        self.assertNotIn('^restore_word_header',source)
        self.assertIn('^restore_scalar',source)
        machine,physical=compile_fixture(source)
        proof=instruction_bound(source,machine,physical)
        self.assertTrue(proof['admitted'])
        self.assertLessEqual(proof['instruction_bound'],1_000_000)
        # Every encoded word, including both numeric arms and control delay
        # slots, belongs to exactly one proved block in the bound receipt.
        self.assertEqual(sum(block['encoded_words'] for block in proof['blocks']),len(physical['instructions']))
        broken=json.loads(json.dumps(physical))
        broken['instructions'][0]['fields'].pop('atlas.virtual_cfg_block')
        with self.assertRaisesRegex(ValueError,'ownership'):
            instruction_bound(source,machine,broken)
        with self.assertRaisesRegex(ValueError,'final loop condition'):
            instruction_bound(source,machine.replace('predicate = 6 : i32','predicate = 7 : i32'),physical)
        helper=json.loads(json.dumps(physical))
        helper['instructions'][0]['fields']['atlas.virtual_cfg_helper']='pack'
        with self.assertRaisesRegex(ValueError,'helper control'):
            instruction_bound(source,machine,helper)
        # Keep the same unsigned comparison bounds, but change all captured
        # unit increments to zero. A bound-only inventory would miss this.
        zero_step=re.sub(r'constant = 1 : i32', 'constant = 0 : i32',machine)
        with self.assertRaisesRegex(ValueError,'zero final induction step'):
            instruction_bound(source,zero_step,physical)
        with self.assertRaisesRegex(ValueError,'instruction bound:'):
            instruction_bound(source,re.sub(r'constant = 1 : i32','constant = -1 : i32',machine),physical)

    def test_small_images_retain_scalar_domain_and_overbudget_images_are_refused(self):
        from atlas_mlir_native.quantized_loop import virtual_source
        from atlas_mlir_native.restoration_budget import instruction_bound
        plan=prepare_source(source_request(m=32,n=32,k=65,batch=(2,)))
        layout=execution_layout(plan)
        self.assertEqual(layout['restoration_admission']['scalar_fallback_tile_budget'],2)
        self.assertEqual(layout['restoration_admission']['successful_exponent_domain'],'full_scalar_admission')
        source=virtual_source(plan,layout)
        self.assertIn('^restore_word_header',source)
        machine,physical=compile_fixture(source)
        proof=instruction_bound(source,machine,physical)
        self.assertTrue(proof['admitted'])
        # An image whose charged physical body is too large cannot pass the
        # admission predicate, even if its observed executions take a fast arm.
        expanded=json.loads(json.dumps(physical))
        expanded['instructions'] *= 10
        for index,word in enumerate(expanded['instructions']):
            # Repeated dict references need independent records for indices.
            expanded['instructions'][index]={**word,'word_index':index}
        self.assertFalse(instruction_bound(source,machine,expanded)['admitted'])

    def test_counted_batch_has_one_body_and_one_default_compile(self):
        from atlas_mlir_native.quantized_loop import virtual_source
        plan=prepare_source(source_request(m=32,n=32,k=65,batch=(32,)))
        virtual=virtual_source(plan,execution_layout(plan))
        self.assertEqual(virtual.count('^batch_header('), 3)
        self.assertEqual(virtual.count('"atlas.virtual_mxu_reset"'), 1)
        self.assertEqual(virtual.count('atlas.exponent_scratch = "status"'), 1)
        _, program=compile_fixture(virtual)
        self.assertLess(len(program['instructions']), 32768)

    def test_raw_completed_readout_fixture_compiles_with_default_checks(self):
        source=source_request(m=32,n=32,k=32,batch=())
        plan=prepare_source(source);layout=execution_layout(plan)
        virtual=raw_fixture(plan,layout)
        machine,program=compile_fixture(virtual)
        self.assertTrue(program['instructions'])
        self.assertIn('slot_index_load',machine)

if __name__=='__main__':
    unittest.main()
