"""Shared stage code built through the Merlin frontend API (looped M/N/K plans, inputs, and parsed stages).

The cases in test_program_sharing.py run with the pinned Merlin. These import merlin.compiler.transforms and
merlin.compiler.frontend, which the pinned Merlin no longer has, so merlin-frontend-api-tests.txt gates this module.
"""
import json
import os

import pytest

from test_program_sharing import EXAMPLES, NATIVE, TOOLS, compile_program, copy_stages, execute


@pytest.mark.skipif(not NATIVE or not os.environ.get('ATLAS_PENGUIN_ROOT'),
                    reason='select Atlas tools and penguin-perfmodel')
def test_shared_matrix_body_preserves_ordered_k_and_resets_each_invocation():
    from atlas_mlir_native.looped_tiling import prepare_plan
    from merlin.compiler.transforms.tiling import materialize_looped_mnk_inputs
    from test_looped_mnk import source_request

    plan = prepare_plan(source_request(1, 1, 257))
    _, _, program = compile_program((EXAMPLES / 'nested_k_sharing.mlir').read_text(), True)
    for trial in range(3):
        a = bytes(0x38 if i in (0,256) else 0 for i in range(257))
        w = bytes((0x38 if trial != 1 else 0xb8) if i in (0,256) else 0 for i in range(257))
        operands = materialize_looped_mnk_inputs(plan, {'a':a,'w':w})
        initial = bytearray((i*29+trial*47)%256 for i in range(81920))
        for offset, payload in zip((0,16384),operands,strict=True):
            initial[offset:offset+len(payload)] = payload
        expected = bytearray(initial)
        tile = (0x4000 if trial != 1 else 0xc000).to_bytes(2,'little')+bytes(2046)
        expected[65536:69632] = tile*2
        assert execute(program, initial) == expected


@pytest.mark.skipif(not NATIVE or not os.environ.get('ATLAS_PENGUIN_ROOT'),
                    reason='select Atlas tools and penguin-perfmodel')
def test_composition_api_keeps_dependent_intermediates_on_device(tmp_path):
    from atlas_mlir_native.region_composition import DeviceBuffer, VirtualStage, compose_regions
    from merlin.compiler.frontend.linalg_mlir import parse_mlir_text
    from xdsl.dialects.builtin import ModuleOp
    from xdsl.printer import Printer
    import io

    module = parse_mlir_text(copy_stages())
    stages = []
    for index, function in enumerate(tuple(module.body.block.ops)):
        # All stages have the same shape. Only their explicit addresses differ.
        # The second and third stages consume the previous stage's result.
        if index:
            from xdsl.dialects.arith import ConstantOp
            from xdsl.dialects.builtin import IntegerAttr
            for op in function.walk():
                if isinstance(op, ConstantOp) and op.value.value.data == 0x90000000+index*2048-(1<<32):
                    op.properties['value'] = IntegerAttr(0x90004000+(index-1)*2048-(1<<32),32)
        module.body.block.detach_op(function)
        fragment = ModuleOp([function])
        stream = io.StringIO(); Printer(stream=stream).print_op(fragment)
        stages.append(VirtualStage(f'stage{index}',stream.getvalue(),
            ('input' if index==0 else f'out{index-1}',),(f'out{index}',)))
    buffers = [DeviceBuffer('input',0x90000000,2048,'bf16_bytes')]
    buffers += [DeviceBuffer(f'out{i}',0x90004000+i*2048,2048,'bf16_bytes') for i in range(3)]
    compiled = tmp_path/'compiled'
    manifest = compose_regions(stages,buffers=buffers,initialized=('input',),outputs=('out2',),
        destination=compiled,tools=TOOLS,io_memory_bytes=32768,share_bodies=True)
    assert manifest['launches_per_invocation'] == 1 and manifest['stage_count'] == 3
    record = json.loads((compiled/'execution_plan.json').read_text())
    assert record['share_bodies'] is True
    assert 'instruction-bound.json' in manifest['files']
    assert json.loads((compiled/'instruction-bound.json').read_text())['admitted']
    program = json.loads((compiled/'physical-program.json').read_text())
    initial = bytes((i*71+i//128)%256 for i in range(32768))
    expected = bytearray(initial)
    expected[16384:16384+6144] = initial[:2048]*3
    assert execute(program, initial) == expected
    from merlin.compiler.semantic.codegen import CodegenOptions, codegen_options
    with codegen_options(CodegenOptions(execution_instruction_limit=1)):
        with pytest.raises(ValueError, match='execution instruction budget'):
            compose_regions(stages,buffers=buffers,initialized=('input',),outputs=('out2',),
                destination=tmp_path/'refused',tools=TOOLS,io_memory_bytes=32768,share_bodies=True)
    assert not (tmp_path/'refused/manifest.json').exists()
