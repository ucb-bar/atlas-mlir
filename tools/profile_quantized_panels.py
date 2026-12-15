#!/usr/bin/env python3
"""Measure matched authored MXU1 contractions on the pinned penguin-perfmodel.

This is an evaluator, not model capture or a hardware performance claim. Source
compilation never consumes the randomized execution samples. Cycles, instruction
counts, and per-unit busy cycles are penguin-perfmodel's (interlocked); the
compared output is the complete DRAM image the program may touch.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'test')]
POLICIES = ('ordered', 'row-cache', 'prefix-cache', 'wide-cache', 'paired-cache', 'panel-cache')


def revision(path):
    def git(*arguments):
        return subprocess.check_output(['git', '-C', str(path), *arguments], stderr=subprocess.DEVNULL)
    try:
        return dict(commit=git('rev-parse', 'HEAD').decode().strip(),
                    tracked_diff_sha256=sha256(git('diff', 'HEAD')).hexdigest())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def penguin():
    """The penguin_model adapter, imported from this checkout's exactness directory."""
    sys.path.insert(0, str(ROOT / 'python/atlas_mlir/exactness'))
    import penguin_model
    return penguin_model


def execute(physical, memory, base, destination, *, max_cycles=100_000_000, timeout=1800):
    """Run an emitted program once on penguin-perfmodel with memory at base; return (memory after, stats).

    Every word must decode under the RTL inventory and bind to penguin-perfmodel's ISA (tools/model_instructions).
    The program must halt at ECALL without a model error. VMEM starts filled with penguin_model.VMEM_FILL.
    """
    from tools.model_instructions import check_program, program_bytes

    model = penguin()
    destination.mkdir(parents=True)
    binary = program_bytes(row['word_u32'] for row in physical['instructions'])
    inventory = json.loads((ROOT / 'docs/selected-variant-inventory.json').read_text())
    check_program(inventory, binary)
    (destination / 'program.bin').write_bytes(binary)
    (destination / 'input.bin').write_bytes(memory)
    kind, at = model.bus_target(base, len(memory))
    run = model.run_program(binary, interlocked=True, max_cycles=max_cycles, timeout=timeout,
                            **{kind: [(at, bytes(memory))], f'dump_{kind}': [(at, len(memory))]})
    stats = dict(model='penguin-perfmodel', interlocked=True, cycles=run.cycles, total_instructions=run.instructions,
                 stop=run.stop, halt=run.halt, error=run.error, pc=run.pc,
                 unit_instructions={name: unit['instructions'] for name, unit in run.units.items()},
                 unit_busy_cycles=run.busy_cycles(), program_sha256=sha256(binary).hexdigest())
    (destination / 'stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    if not run.halted or run.halt != 'ecall':
        raise RuntimeError(f'penguin-perfmodel did not halt at ECALL: {json.dumps(stats)} {run.stderr[-2000:]}')
    return getattr(run, kind)[0], stats


def memory_fixture(plan, layout, request, seed=4029):
    """Packed random FP8 operands and signed exponent pages."""
    import numpy as np
    from atlas_mlir_native.binding import DRAM_BASE
    from test_quantized_loop import packed

    rng = np.random.default_rng(seed)
    end = layout['status_address'] - DRAM_BASE + layout['status_bytes']
    memory = bytearray([0xa5]) * (end + 4096)
    codes = np.array([0, 0x08, 0x28, 0x38, 0x3f, 0x77, 0x78, 0x7e, 0x88, 0xb8, 0xfe], dtype=np.uint8)
    for node, address, size in zip(plan.operand_ids, layout['input_addresses'], layout['input_buffer_bytes']):
        data = packed(rng.choice(codes, size=request.node(node).type.shape)).tobytes()
        assert len(data) == size, (node, len(data), size)
        memory[address - DRAM_BASE:address - DRAM_BASE + size] = data
    for geometry, address in zip(layout['exponent_layouts'], layout['exponent_addresses']):
        page = np.zeros(geometry['bytes'] // 4, dtype='<i4').reshape(-1, 512)
        if geometry['mode'] == 'row':
            for batch in range(geometry['batches']):
                for row in range(geometry['rows']):
                    page[batch * geometry['tiles'] + row // 32, row % 32] = (row // 32 + batch) % 3 - 1
        else:
            page[:, 0] = np.arange(len(page)) % 3 - 1
        memory[address - DRAM_BASE:address - DRAM_BASE + geometry['bytes']] = page.tobytes()
    return memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dimension, default in (('m', 128), ('n', 128), ('k', 768)):
        parser.add_argument('--'+dimension, type=int, default=default)
    parser.add_argument('--pipeline', choices=('mandatory', 'optimized'), default='optimized')
    parser.add_argument('--policies', nargs=2, choices=POLICIES, default=('ordered', 'panel-cache'),
                        help='two operand-reuse schedules whose complete output memory must agree')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if min(args.m, args.n, args.k) <= 0:
        parser.error('matrix extents must be positive')
    if not os.environ.get('ATLAS_PENGUIN_ROOT') or not os.environ.get('ATLAS_OOT_BIN_DIR'):
        parser.error('select ATLAS_PENGUIN_ROOT (penguin-perfmodel at the pin) and ATLAS_OOT_BIN_DIR')

    from atlas_mlir_native.already_quantized import prepare_source
    from atlas_mlir_native.binding import DRAM_BASE
    from atlas_mlir_native.options import codegen_options, current_codegen_options
    from atlas_mlir_native.quantized_loop import execution_layout, virtual_source
    from atlas_mlir_native.restoration_budget import instruction_bound
    from test_already_quantized import source_request
    from test_exponent_restoration import compile_fixture

    identity = penguin().penguin_identity()
    args.out.mkdir(parents=True, exist_ok=False)
    request = source_request(m=args.m, n=args.n, k=args.k, batch=())
    plan = prepare_source(request)
    options = replace(current_codegen_options(), io_memory_bytes=67108864,
                      execution_instruction_limit=128000000, exponent_page_cache=True)
    tools = Path(os.environ['ATLAS_OOT_BIN_DIR'])
    merlin = os.environ.get('MERLIN_NATIVE_ROOT')
    provenance = dict(atlas=revision(ROOT), merlin=revision(Path(merlin)) if merlin else None,
                      reference_model=identity,
                      compiler_tools={name: sha256((tools / name).read_bytes()).hexdigest()
                                      for name in ('atlas-opt', 'atlas-emit')},
                      evaluator_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out / 'source-request.json').write_text(json.dumps(request.record(), indent=2)+'\n')
    results, outputs = [], []
    with codegen_options(options):
        memory = memory_fixture(plan, execution_layout(plan, operand_reuse=args.policies[0]), request)
        for policy in args.policies:
            layout = execution_layout(plan, operand_reuse=policy)
            source = virtual_source(plan, layout)
            machine, program = compile_fixture(source, pipeline=args.pipeline)
            bound = instruction_bound(source, machine, program)
            assert bound['admitted'] and len(program['instructions'])*4 <= 131072
            destination = args.out / policy
            actual, stats = execute(program, memory, DRAM_BASE, destination)
            begin = layout['output_addresses'][0]-DRAM_BASE
            status = layout['status_address']-DRAM_BASE
            end = status+layout['status_bytes']
            assert actual[:begin] == memory[:begin] and actual[end:] == memory[end:]
            assert int.from_bytes(actual[status:status+4], 'little') == 0
            (destination / 'virtual.mlir').write_text(source)
            (destination / 'machine.mlir').write_text(machine)
            (destination / 'output.bin').write_bytes(actual)
            (destination / 'execution-plan.json').write_text(json.dumps(layout, indent=2)+'\n')
            (destination / 'instruction-bound.json').write_text(json.dumps(bound, indent=2)+'\n')
            outputs.append(actual)
            results.append(dict(policy=policy, operand_reuse=layout.get('operand_reuse'), dispatches=1,
                                encoded_bytes=len(program['instructions'])*4,
                                input_sha256=sha256(memory).hexdigest(), output_sha256=sha256(actual).hexdigest(),
                                virtual_sha256=sha256(source.encode()).hexdigest(),
                                machine_sha256=sha256(machine.encode()).hexdigest(), **stats))
    assert outputs[0] == outputs[1], 'complete output memory differs'
    report = dict(shape=[args.m, args.n, args.k], pipeline=args.pipeline, provenance=provenance,
                  execution_tier='penguin-perfmodel', model_revision=identity['revision'],
                  exact_memory_match=True, measurements=results,
                  scope='authored contraction; penguin-perfmodel interlocked, RTL numerics; device cycles only')
    (args.out / 'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({**report, 'provenance': 'see comparison.json'}, indent=2))


if __name__ == '__main__':
    main()
