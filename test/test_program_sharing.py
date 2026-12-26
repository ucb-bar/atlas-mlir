"""Shared stage code preserves explicit addresses, order and one completion."""
import json
import os
from pathlib import Path
import subprocess

import pytest


TOOLS = Path(os.environ.get('ATLAS_OOT_BIN_DIR', 'build/bin'))
NATIVE = bool(os.environ.get('ATLAS_OOT_BIN_DIR'))
EXAMPLES = Path(__file__).parent / 'examples'


def tool(name, source, *options):
    return subprocess.run([str(TOOLS/name), *options, '-'], input=source,
                          capture_output=True, text=True)


def two_functions(name):
    """An example with its function a second time, under another name and with another output address."""
    head, function = (EXAMPLES / name).read_text().rsplit('\n}', 1)[0].split('\n', 1)
    second = function
    for old, new in (('@first', '@second'), ('2415984640', '2415986688'), ('-1878982656', '-1878980608')):
        assert second.count(old) == 1
        second = second.replace(old, new)
    return '\n'.join((head, function, second, '}\n'))


def copy_stages(count=3):
    functions = []
    for index in range(count):
        functions.append(f'''
  func.func @stage{index}() -> !atlas.virtual_state attributes {{
    atlas.input_dram_base = 2415919104 : i64,
    atlas.output_dram_base = {0x90004000+index*2048} : i64,
    atlas.output_dram_bytes = 2048 : i64}} {{
    %s = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a = arith.constant {0x90000000+index*2048-(1<<32)} : i32
    %b = arith.constant {0x90004000+index*2048-(1<<32)} : i32
    %n = arith.constant 2048 : i32
    %t, %v = "atlas.virtual_dma_load_bf16"(%s, %a, %n)
      : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %end = "atlas.virtual_dma_store_bf16"(%t, %v, %b, %n)
      : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    return %end : !atlas.virtual_state
  }}''')
    names = ', '.join(f'"stage{i}"' for i in range(count))
    return f'module attributes {{atlas.program_entries = [{names}]}} {{'+''.join(functions)+'}'


def compile_program(source, shared, pipeline='--atlas-compile-unscheduled'):
    composed = tool('atlas-opt', source, f'--compose-atlas-program=share-bodies={str(shared).lower()}')
    assert composed.returncode == 0, composed.stderr
    native = tool('atlas-opt', composed.stdout, pipeline)
    assert native.returncode == 0, native.stderr
    checked = tool('atlas-opt', native.stdout, '--verify-atlas-generated-schedule',
                   '--verify-atlas-machine-stream', '--verify-atlas-timing')
    assert checked.returncode == 0, checked.stderr
    emitted = tool('atlas-emit', native.stdout, '--program-json')
    assert emitted.returncode == 0, emitted.stderr
    program = json.loads(emitted.stdout)
    traps = [r for r in program['instructions'] if r['operation'] == 'atlas.trap']
    assert len(traps) == 1 and traps[0]['fields']['kind'] == 'ecall'
    return composed.stdout, native.stdout, program


@pytest.mark.skipif(not NATIVE, reason='select Atlas tools')
@pytest.mark.parametrize('count', [1, 2, 3, 5])
def test_address_parameters_share_one_body_and_keep_a_finite_bound(count):
    from atlas_test_fixtures.restoration_budget import instruction_bound

    source, machine, program = compile_program(copy_stages(count), True)
    assert source.count('"atlas.virtual_dma_store_bf16"') == 1
    assert source.count('"atlas.virtual_start"') == 1
    bound = instruction_bound(source, machine, program, max_instructions=1000000)
    assert bound['admitted']


@pytest.mark.skipif(not NATIVE, reason='select Atlas tools')
def test_different_operations_attributes_and_value_uses_do_not_share():
    source = copy_stages(2)
    insertion = '''
    %u = "atlas.virtual_vpu_binary"(%v, %v) {kind = "add"}
      : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %end = "atlas.virtual_dma_store_bf16"(%t, %u, %b, %n)'''
    source = source.replace('%end = "atlas.virtual_dma_store_bf16"(%t, %v, %b, %n)', insertion)
    for changed in (
        source.replace('kind = "add"', 'kind = "sub"', 1),
        source.replace('(%t, %u, %b, %n)', '(%t, %v, %b, %n)', 1),
        source.replace('arith.constant 2048 : i32',
                       '"arith.constant"() <{value = 2048 : i32}> {test.tag = 1 : i32} : () -> i32', 1),
    ):
        result = tool('atlas-opt', changed, '--compose-atlas-program=share-bodies=true')
        assert result.returncode == 0, result.stderr
        assert result.stdout.count('"atlas.virtual_dma_store_bf16"') == 2
    # Function-scoped policies must still agree before body sharing is considered.
    changed = source.replace('atlas.input_dram_base', 'atlas.test_policy = 1 : i64, atlas.input_dram_base', 1)
    refused = tool('atlas-opt', changed, '--compose-atlas-program=share-bodies=true')
    assert refused.returncode != 0 and 'matching Atlas function attributes' in refused.stderr


def merged_addresses(middle):
    return f'''module {{
  func.func @joined_addresses() -> !atlas.virtual_state attributes {{
    atlas.input_dram_base = 2415919104 : i64,
    atlas.output_dram_base = 2415984640 : i64,
    atlas.output_dram_bytes = 2048 : i64}} {{
    %s = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %cond = arith.constant true
    cf.cond_br %cond, ^first(%s : !atlas.virtual_state), ^choose(%s : !atlas.virtual_state)
  ^first(%a: !atlas.virtual_state):
    %p0 = arith.constant -1879048192 : i32
    cf.br ^read(%a, %p0 : !atlas.virtual_state, i32)
  ^choose(%b: !atlas.virtual_state):
    cf.cond_br %cond, ^second(%b : !atlas.virtual_state), ^third(%b : !atlas.virtual_state)
  ^second(%c: !atlas.virtual_state):
    %p1 = arith.constant {middle} : i32
    cf.br ^read(%c, %p1 : !atlas.virtual_state, i32)
  ^third(%d: !atlas.virtual_state):
    %p2 = arith.constant -1879044096 : i32
    cf.br ^read(%d, %p2 : !atlas.virtual_state, i32)
  ^read(%e: !atlas.virtual_state, %p: i32):
    %n = arith.constant 2048 : i32
    %o = arith.constant -1878982656 : i32
    %t, %v = "atlas.virtual_dma_load_bf16"(%e, %p, %n)
      : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %end = "atlas.virtual_dma_store_bf16"(%t, %v, %o, %n)
      : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    return %end : !atlas.virtual_state
  }}
}}'''


@pytest.mark.skipif(not NATIVE, reason='select Atlas tools')
def test_every_incoming_address_is_checked_including_unaligned_interior():
    valid = tool('atlas-opt', merged_addresses(-1879046144), '--atlas-compile-unscheduled')
    assert valid.returncode == 0, valid.stderr
    replay = tool('atlas-opt', valid.stdout, '--verify-atlas-generated-schedule', '--verify-atlas-timing')
    assert replay.returncode == 0, replay.stderr
    for middle in (-1879046143, -1, 0x40000):
        invalid = tool('atlas-opt', merged_addresses(middle), '--atlas-compile-unscheduled')
        assert invalid.returncode != 0
    # Replay independently reconstructs the retained source address choices;
    # the live analysis has already finished by the time this is changed.
    original = 'constant = -1879046144 : i32'
    assert original in valid.stdout
    for middle in (-1879046143, -1, 0x40000):
        forged = valid.stdout.replace(original, f'constant = {middle} : i32', 1)
        refused = tool('atlas-opt', forged, '--verify-atlas-generated-schedule')
        assert refused.returncode != 0
        assert 'bounded DMA address' in refused.stderr


def execute(tmp_path, program, initial, trial):
    binary = b''.join(row['word_u32'].to_bytes(4,'little') for row in program['instructions'])
    (tmp_path/'program.bin').write_bytes(binary)
    (tmp_path/'config.json').write_text(json.dumps(dict(numerics='rtl',compute='cpu',
        pack_layout='register_rows',dram_base=0x90000000,dram_size=len(initial))))
    (tmp_path/'initial.bin').write_bytes(initial)
    out = tmp_path/f'state{trial}'
    result = subprocess.run([os.environ['ATLAS_RUST_NPU_MODEL'],str(tmp_path/'program.bin'),
        '--config',str(tmp_path/'config.json'),'--load',f'{0x90000000}:{tmp_path/"initial.bin"}',
        '--dump-state',str(out)],capture_output=True,check=True)
    report = json.loads(result.stdout)
    assert report['completed'] and report['halt_reason'] == 'ecall'
    return b''.join((out/f'dram_{address:016x}.bin').read_bytes()
                   for address in range(0x90000000,0x90000000+len(initial),4096))


@pytest.mark.skipif(not NATIVE or not os.environ.get('ATLAS_RUST_NPU_MODEL'),
                    reason='select Atlas tools and Rust')
@pytest.mark.parametrize('pipeline', ['--atlas-compile-unscheduled',
                                     '--atlas-compile=enhanced-virtual-scheduling=true'])
def test_shared_copies_run_once_with_distinct_inputs_and_guarded_outputs(tmp_path, pipeline):
    _, _, program = compile_program(copy_stages(), True, pipeline)
    for trial in range(3):
        initial = bytes((i*17+trial*23+i//256)%256 for i in range(32768))
        expected = bytearray(initial)
        expected[16384:16384+6144] = initial[:6144]
        actual = execute(tmp_path, program, initial, trial)
        assert actual == expected


@pytest.mark.skipif(not NATIVE, reason='select Atlas tools')
def test_shared_nested_k_loops_reduce_encoded_image_size():
    source = two_functions('nested_k_sharing.mlir')
    plain, _, before = compile_program(source, False)
    shared, machine, after = compile_program(source, True)
    assert shared.count('"atlas.virtual_mxu_reset"')*2 == plain.count('"atlas.virtual_mxu_reset"')
    assert len(after['instructions']) < len(before['instructions'])
    from atlas_test_fixtures.restoration_budget import instruction_bound
    assert instruction_bound(shared, machine, after, max_instructions=1000000)['admitted']


@pytest.mark.skipif(not NATIVE, reason='select Atlas tools')
def test_loop_bounds_stay_literal_and_shared_image_obeys_the_code_budget():
    changed = two_functions('literal_k_sharing.mlir').replace('%k_count = arith.constant 2',
                                            '%k_count = arith.constant 3',1)
    shared = tool('atlas-opt',changed,'--compose-atlas-program=share-bodies=true')
    plain = tool('atlas-opt',changed,'--compose-atlas-program')
    assert shared.returncode == plain.returncode == 0
    assert shared.stdout == plain.stdout
    source = two_functions('nested_k_sharing.mlir').replace('atlas.input_dram_base',
        'atlas.program_size_limit_bytes = 1600 : i64, atlas.input_dram_base')
    assert source.count('atlas.program_size_limit_bytes = 1600 : i64') == 2
    _, _, program = compile_program(source,True)
    assert len(program['instructions'])*4 <= 1600
    refused = tool('atlas-opt',source,'--compose-atlas-program','--atlas-compile-unscheduled')
    assert refused.returncode != 0
    refused = tool('atlas-opt',source.replace('1600 : i64','1024 : i64'),
                   '--compose-atlas-program=share-bodies=true','--atlas-compile-unscheduled')
    assert refused.returncode != 0
