"""Unit dimensions cannot create movement or constrain DMA alignment."""
import os

import pytest

from atlas_mlir_native.layout_device import prepare_source, virtual_program
from atlas_mlir_native.restoration_budget import instruction_bound
from merlin.compiler.semantic.model import IndexMap
from test_exponent_restoration import compile_fixture
from test_layout_device import request, reference


def singleton_transpose(shape, permutation, dtype):
    return request('transpose', (shape,), tuple(shape[i] for i in permutation), dtype=dtype,
                   mapping=IndexMap(len(shape), tuple(tuple(int(i == axis) for axis in permutation)
                                                    for i in range(len(shape))), (0,)*len(shape)))


@pytest.mark.skipif(not (os.environ.get('ATLAS_PENGUIN_ROOT') and os.environ.get('ATLAS_OOT_BIN_DIR')),
                    reason='select penguin-perfmodel and Atlas tools')
@pytest.mark.parametrize('pipeline', ['mandatory', 'optimized'])
@pytest.mark.parametrize('shape,permutation,dtype', [
    ((32,32,1), (2,0,1), 'bf16'), ((1,3,32), (1,0,2), 'i8'),
    ((32,1,32), (2,1,0), 'i8'), ((1,3,7), (1,2,0), 'f32'),
])
def test_public_layouts_execute_exactly_with_tails_and_real_permutations(tmp_path, pipeline, shape, permutation, dtype):
    from penguin_application import execute

    source = singleton_transpose(shape, permutation, dtype)
    plan = prepare_source(source)
    virtual = virtual_program(plan)
    machine, program = compile_fixture(virtual, pipeline=pipeline)
    assert instruction_bound(virtual, machine, program)['admitted']
    raw = bytes((i*37 + i//64*11) % 256 for i in range(plan.input_bytes[0]))
    base = plan.io_memory_base-64
    memory = bytearray([0xa5])*(plan.workspace_bytes+128)
    memory[64:64+len(raw)] = raw
    actual, stats = execute(program, memory, base, tmp_path / 'model')
    output = plan.output_address-base
    assert actual[output:output+plan.output_bytes] == reference(source, [raw])
    assert actual[:output] == memory[:output]
    assert actual[output+plan.physical_bytes:] == memory[output+plan.physical_bytes:]
    if 'dram_read_bytes' in stats and all(segment['mode'] == 'dma' for segment in plan.segments):
        assert stats['dram_read_bytes'] == stats['dram_write_bytes'] == plan.physical_bytes
