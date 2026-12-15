"""Complete matrix-prefix slicing authenticates bytes and publishes atomically."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from atlas_mlir_native.options import CodegenOptions, codegen_options, current_codegen_options
from atlas_mlir_native import layout_device as device
from atlas_mlir_native import layout_prefix_application as prefix

from merlin.compiler.semantic.model import ConstantBinding, IndexMap
from test_layout_device import request

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get('ATLAS_OOT_BIN_DIR', ROOT / 'build/bin'))


def transpose(heads=32, rows=512, columns=64):
    return request('transpose', ((1, heads, rows, columns),), (1, heads, columns, rows), dtype='i8',
        mapping=IndexMap(4, ((1,0,0,0),(0,1,0,0),(0,0,0,1),(0,0,1,0)), (0,0,0,0)))


def concat(heads=32, rows=512, columns=32):
    return request('concat', ((1,heads,rows,columns),)*2, (1,heads,rows,columns*2), axis=3)


def arrays(source):
    rng = np.random.default_rng(512997)
    p = device.prepare_source(source)
    return [rng.integers(0, 256, size=size, dtype=np.uint8).tobytes() for size in p.input_bytes]


def expected(source, raw):
    p = device.prepare_source(source)
    operands = [np.frombuffer(value, dtype=np.dtype(f'V{p.width}')).reshape(node.type.shape)
                for node, value in zip(p.operands, raw, strict=True)]
    if p.output.op == 'transpose':
        return operands[0].swapaxes(-2,-1).copy().tobytes()
    return np.concatenate(operands, axis=dict(p.output.attrs)['axis']).tobytes()


class PrefixCase(unittest.TestCase):
    def setUp(self):
        context = codegen_options(replace(current_codegen_options(), io_memory_bytes=59768832))
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)


class PrefixScheduleTest(PrefixCase):
    def test_real_geometries_reuse_one_complete_matrix_body(self):
        for source in (transpose(), concat()):
            plan = device.prepare_source(source)
            schedule = prefix.prepare_plan(plan)
            self.assertEqual(len(schedule.bodies), 1)
            self.assertEqual(len(schedule.launches), 4)
            body = schedule.bodies[0]
            self.assertEqual(body.nodes[-1].type.shape[:-2], (1,8))
            self.assertEqual(body.nodes[-1].type.shape[-2:], source.nodes[-1].type.shape[-2:])
            self.assertEqual(body.nodes[-1].attrs, source.nodes[-1].attrs)
            self.assertEqual(body.nodes[-1].index_maps, source.nodes[-1].index_maps)
            raw = arrays(source)
            result = bytearray(plan.output_bytes)
            coverage = []
            for launch in schedule.launches:
                parts = [raw[plan.output.inputs.index(span['node_id'])][span['offset_bytes']:span['offset_bytes']+span['bytes']]
                         for span in launch['inputs']]
                data = expected(body, parts)
                start = launch['output_offset_bytes']
                self.assertEqual(len(data), launch['output_bytes'])
                result[start:start+len(data)] = data
                coverage.append((start,start+len(data)))
            self.assertEqual(coverage, [(i*plan.output_bytes//4,(i+1)*plan.output_bytes//4) for i in range(4)])
            self.assertEqual(bytes(result), expected(source, raw))

    def test_flattened_prefix_remainder_and_immutable_byte_spans(self):
        source = concat(heads=5,rows=32,columns=16)
        # A nontrivial original multidimensional prefix remains dense.
        source = replace(source, nodes=tuple(replace(node,type=replace(node.type,
            shape=(2,*node.type.shape[1:]))) for node in source.nodes))
        raw = arrays(source)
        operand = replace(source.nodes[0],op='constant',effect='constant')
        source = replace(source,nodes=(operand,*source.nodes[1:]),input_storages=((source.nodes[1].id,'external'),),
            constants=(ConstantBinding(operand.id,'bf16-le-raw',raw[0].hex()),))
        with patch.object(prefix,'MAX_CONCAT_BYTES',6144):
            schedule = prefix.prepare_plan(device.prepare_source(source))
        self.assertEqual([call['matrix_count'] for call in schedule.launches], [3,3,3,1])
        result = bytearray(device.prepare_source(source).output_bytes)
        for call in schedule.launches:
            body = schedule.bodies[call['body_index']]
            constant = bytes.fromhex(body.constants[0].data_hex)
            span = call['constants'][0]
            self.assertEqual(constant,raw[0][span['offset_bytes']:span['offset_bytes']+span['bytes']])
            self.assertEqual(span['source_sha256'],sha256(raw[0]).hexdigest())
            self.assertEqual(span['child_sha256'],sha256(constant).hexdigest())
            variable = call['inputs'][0]
            data = expected(body,[constant,raw[1][variable['offset_bytes']:variable['offset_bytes']+variable['bytes']]])
            start=call['output_offset_bytes'];result[start:start+len(data)]=data
        self.assertEqual(bytes(result),expected(source,raw))


@unittest.skipUnless((BIN/'atlas-opt').is_file(),'select built Atlas tools')
class PrefixCompilationTest(PrefixCase):
    def test_only_mandatory_layout_uses_full_finalizer_coverage(self):
        from atlas_mlir_native.binding import NATIVE_CHECKS
        from merlin.compiler.semantic.target_binding import NativeCompilationError
        source=request(shapes=((3,32),),shape=(96,))
        original_run=device._run
        def guarded_run(command,**kwargs):
            if all(check in command for check in NATIVE_CHECKS):
                raise NativeCompilationError('compile_error','independent optimized postcheck control')
            return original_run(command,**kwargs)
        for pipeline in ('mandatory','optimized'):
            with self.subTest(pipeline=pipeline), tempfile.TemporaryDirectory(prefix='atlas-layout-finalizer-') as directory, \
                    codegen_options(replace(current_codegen_options(), native_pipeline=pipeline)), \
                    patch.object(device,'_run',side_effect=guarded_run):
                destination=Path(directory)/'compiled'
                if pipeline == 'optimized':
                    with self.assertRaisesRegex(NativeCompilationError,'independent optimized postcheck control'):
                        device.compile_source(None,source,target_source=ROOT,destination=destination,limits=None)
                    self.assertFalse(destination.exists())
                else:
                    device.compile_source(None,source,target_source=ROOT,destination=destination,limits=None)
                    bound=json.loads((destination/'layout-instruction-bound.json').read_text())
                    self.assertTrue(bound['admitted'])
                    self.assertEqual(bound['max_instructions'],1000000)

    def test_export_and_rehashed_slice_mutations_refuse(self):
        source=concat()
        with tempfile.TemporaryDirectory(prefix='atlas-prefix-export-') as directory:
            root=Path(directory);compiled=root/'compiled'
            manifest=device.compile_source(None,source,target_source=ROOT,destination=compiled,limits=None)
            record,files=device.prepare_c_package(source,compiled,'prefix_test',target_source=ROOT)
            self.assertEqual(record['launches_per_invocation'],4)
            self.assertEqual(record['device_launch_schedule']['total_launches'],4)
            self.assertEqual(record['native_program_paths'],['segments/body_000'])
            bound=json.loads((compiled/'segments/body_000/layout-instruction-bound.json').read_text())
            self.assertTrue(bound['admitted']);self.assertEqual(bound['max_instructions'],1000000)
            for filename,data in files.items():
                path=root/filename;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-fsyntax-only','prefix_test.c','runtime/atlas_host.c'],cwd=root,check=True,capture_output=True)
            path=compiled/'layout-prefix-schedule.json';original=path.read_bytes()
            for field,value in (('output_offset_bytes',0),('matrix_count',9)):
                changed=json.loads(original);changed['launches'][1][field]=value
                path.write_text(json.dumps(changed));manifest['stage_artifacts'][path.name]=sha256(path.read_bytes()).hexdigest()
                (compiled/'layout-prefix-manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError,'slice schedule'):
                    device.prepare_c_package(source,compiled,'changed',target_source=ROOT)
            path.write_bytes(original);manifest['stage_artifacts'][path.name]=sha256(original).hexdigest()
            (compiled/'layout-prefix-manifest.json').write_text(json.dumps(manifest))
            changed=json.loads(original);changed['launches'][1]['inputs'][0]['offset_bytes']=0
            path.write_text(json.dumps(changed));manifest['stage_artifacts'][path.name]=sha256(path.read_bytes()).hexdigest()
            (compiled/'layout-prefix-manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'slice schedule'):
                device.prepare_c_package(source,compiled,'changed',target_source=ROOT)

    def test_indivisible_matrix_above_default_instruction_bound_refuses(self):
        source=transpose(heads=1,rows=1024,columns=1024)
        self.assertIsNone(prefix.prepare_plan(device.prepare_source(source)))
        with tempfile.TemporaryDirectory(prefix='atlas-prefix-refusal-') as directory:
            with self.assertRaisesRegex(Exception,'instruction bound exceeds 1000000'):
                device.compile_source(None,source,target_source=ROOT,destination=Path(directory)/'compiled',limits=None)


if __name__=='__main__':unittest.main()


def test_prefix_children_preserve_explicit_base(tmp_path):
    if not (BIN / 'atlas-opt').is_file():
        import pytest
        pytest.skip('select built Atlas tools')
    with codegen_options(CodegenOptions(io_memory_bytes=67108864)):
        source = concat()
        compiled = tmp_path / 'compiled'
        base = 0x80000000
        device.compile_source(None, source, target_source=ROOT, destination=compiled,
                              limits=None, io_memory_base=base)
        manifest = json.loads((compiled / 'layout-prefix-manifest.json').read_text())
        for row in manifest['segments']:
            execution = json.loads((compiled / row['path'] / 'execution_plan.json').read_text())
            assert execution['input_addresses'][0] == base
        device.prepare_c_package(source, compiled, 'relocated_prefix', target_source=ROOT,
                                 io_memory_base=base)
