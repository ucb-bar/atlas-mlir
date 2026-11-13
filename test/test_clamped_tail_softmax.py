"""bf16-row-relative-clamped-tail-pad32-v1: admission, device clamp and proof.

The clamped tail admits the span80 codes and maxima without a span limit and
inserts max(score-row_max, -80) before exp. On span <= 80 rows it is the
identity (byte-identical outputs); on wider rows each probability moves by
less than 1025*e^-80 < 2^-105 in exact arithmetic (see CLAMPED_TAIL_SEMANTICS).
"""
import ctypes
import dataclasses
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from atlas_mlir_native.row_softmax import (
    CLAMPED_TAIL_DOMAIN,
    CLAMPED_TAIL_FLOOR_CODE,
    CLAMPED_TAIL_SEMANTICS,
    ROWSPAN80_DOMAIN,
    prepare_inputs,
    prepare_row_softmax,
)
from atlas_mlir_native.softmax_precision import input_spec, lower_semantic_softmax
from test_tiled_softmax import reference, source_request

MODEL_SEEDS = (733, 1187)


def payload(values):
    return b''.join(struct.pack('<H', struct.unpack('<I', struct.pack('<f', x))[0] >> 16) for x in values)


def plan(shape, domain=CLAMPED_TAIL_DOMAIN, *, masked=False):
    request = source_request(shape, masked)
    request = replace(request, nodes=(replace(request.nodes[0], attrs=(("input_domain", domain),)),
                                      *request.nodes[1:]))
    return prepare_row_softmax(request)


def test_semantics_document_states_the_proof_obligations():
    for text in ('max(d, -80)', 'byte-identical', '1025*e^-80 < 2^-105', 'FP8', '[-32, 48]', 'no span limit'):
        assert text in CLAMPED_TAIL_SEMANTICS
    assert 1025 * math.exp(-80) < 2.0**-105 and math.exp(-80) < 2.0**-115
    assert math.exp(-80) / 1024 > 2.0**-126  # smallest probability stays normal


def test_plan_adds_exactly_one_max_per_column_against_a_floor_constant():
    old, new = plan((33, 65), ROWSPAN80_DOMAIN), plan((33, 65))
    assert old.pad_element == new.pad_element == b'\x00\xc2'
    assert old.policy == new.policy
    assert new.record()['difference_floor_hex'] == struct.pack('<H', CLAMPED_TAIL_FLOOR_CODE).hex()
    assert 'difference_floor_hex' not in old.record()
    for a, b in zip(old.regions, new.regions, strict=True):
        ops = lambda region: [node.op for node in region.request.nodes]
        assert len(ops(b)) == len(ops(a)) + new.column_tiles + 1
        floor, *rest = b.request.constants
        assert floor.node_id == 'difference_floor'
        assert set(np.frombuffer(bytes.fromhex(floor.data_hex), '<u2')) == {CLAMPED_TAIL_FLOOR_CODE}
        assert rest == list(a.request.constants)
        nodes = {node.id: node for node in b.request.nodes}
        exps = [node for node in b.request.nodes if node.op == 'exp_bf16']
        assert len(exps) == new.column_tiles
        for exp in exps:
            clamp = nodes[exp.inputs[0]]
            assert clamp.op == 'max_bf16' and clamp.inputs[1] == 'difference_floor'
            assert nodes[clamp.inputs[0]].op == 'sub_bf16_rne'
        assert [n.op for n in b.request.nodes if n.id != 'difference_floor' and n.op != 'max_bf16'] == [
            n.op for n in a.request.nodes if n.op != 'max_bf16']
    assert input_spec(CLAMPED_TAIL_DOMAIN).admitted_code_ranges == input_spec(ROWSPAN80_DOMAIN).admitted_code_ranges


@pytest.mark.parametrize('values', [[40, -43], [48, -72], [-32, -128], [12.5, -80, -100, 0], [-0.0, 0.0]])
def test_admits_rows_wider_than_span80(values):
    prepare_inputs(plan((1, len(values))), payload(values))
    if max(values) - min(values) > 80:
        with pytest.raises(ValueError, match='domain'):
            prepare_inputs(plan((1, len(values)), ROWSPAN80_DOMAIN), payload(values))


@pytest.mark.parametrize('values', [[-32.25, -128], [48.25, 0], [129, 0], [2.0**-120, 0], [-136, 0]])
def test_still_refuses_code_range_and_maximum_violations(values):
    with pytest.raises(ValueError, match='domain'):
        prepare_inputs(plan((1, len(values))), payload(values))


def test_masked_rows_use_the_same_admission():
    selected = plan((1, 3), masked=True)
    prepare_inputs(selected, payload([40, -50, -32]), payload([1, 1, 0]))
    with pytest.raises(ValueError, match='padding'):
        prepare_inputs(selected, payload([40, -50, 0]), payload([1, 1, 0]))


def test_semantic_lowering_records_the_clamped_domain():
    from atlas_mlir_native.binding import TARGET_IDENTITY
    from merlin.tests.ir.test_softmax_source import source_graph

    graph = replace(source_graph((1, 3)), target_identity=TARGET_IDENTITY, lowering_policy='diagnostic')
    span80 = lower_semantic_softmax(graph, score_domain=ROWSPAN80_DOMAIN)
    clamped = lower_semantic_softmax(graph, score_domain=CLAMPED_TAIL_DOMAIN)
    assert dict(clamped.request.nodes[0].attrs)['input_domain'] == CLAMPED_TAIL_DOMAIN
    assert span80.request.digest() != clamped.request.digest()


def test_application_selects_clamped_tail_for_unmasked_softmax_only():
    from atlas_mlir_native.application import AtlasApplicationAdapter as Precision

    for unmasked in (CLAMPED_TAIL_DOMAIN, ROWSPAN80_DOMAIN):
        state = SimpleNamespace(unmasked_score_domain=unmasked, already_quantized_score_domain=ROWSPAN80_DOMAIN)
        assert Precision._score_domain(state, 'softmax') == unmasked
        for kind in ('masked_softmax', 'select_keep_masked_softmax', 'guarded_softmax'):
            assert Precision._score_domain(state, kind) == ROWSPAN80_DOMAIN


def test_exact_clamped_softmax_meets_the_stated_bound():
    rng = np.random.default_rng(5)
    for span in (83, 120, 176):
        x = np.concatenate([[42.75, 42.75 - span], rng.uniform(42.75 - span, 42.75, 1022)])
        d = x - x.max()
        exact = np.exp(d) / np.exp(d).sum()
        clamped = np.exp(np.maximum(d, -80)) / np.exp(np.maximum(d, -80)).sum()
        assert np.abs(exact - clamped).max() < 2.0**-105
        assert clamped[d < -80].max() < 2.0**-105  # a static FP8 quantizer rounds these to zero


@pytest.fixture(scope='module')
def preflight():
    compiler = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if compiler is None:
        pytest.skip('a C compiler is required')
    from merlin.compile.c_softmax_mask import render_bf16_row_span_preflight

    root = Path(tempfile.mkdtemp(dir=os.environ.get('TMPDIR')))
    helpers = [render_bf16_row_span_preflight(1, 4, prefix, maximum_lower_bound=-32, maximum_upper_bound=48,
                                              maximum_span=span)
               for prefix, span in (('ct', None), ('s80', 80))]
    source = root / 'preflight.c'
    source.write_text('#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n' + '\n'.join(helpers)
                      + '\nint ct_entry(const uint8_t *in){return ct_row_span(in,0);}'
                      + '\nint s80_entry(const uint8_t *in){return s80_row_span(in,0);}\n')
    library = root / 'libpreflight.so'
    subprocess.run([compiler, '-std=c11', '-Wall', '-Wextra', '-Werror', '-Wno-unused-function', '-shared',
                    '-fPIC', str(source), '-o', str(library)], check=True, capture_output=True)
    yield ctypes.CDLL(str(library))
    shutil.rmtree(root)


@pytest.mark.parametrize('values, clamped, span80', [
    ([40, -43, 0, 1], 0, 1), ([48, -72, -128, 0], 0, 1), ([-32, -112, -32, -40], 0, 0),
    ([2.0**-119, -80, 0, 0], 0, 1), ([-32.25, -40, -50, -60], 1, 1), ([48.25, 0, 0, 0], 1, 1),
])
def test_c_preflight_agrees_with_host_admission(preflight, values, clamped, span80):
    data = payload(values)
    assert preflight.ct_entry(data) == clamped
    assert preflight.s80_entry(data) == span80
    for domain, status in ((CLAMPED_TAIL_DOMAIN, clamped), (ROWSPAN80_DOMAIN, span80)):
        try:
            prepare_inputs(plan((1, 4), domain), data)
            accepted = 0
        except ValueError:
            accepted = 1
        assert accepted == status


def test_generated_c_package_selects_unbounded_span_preflight():
    import inspect

    from atlas_mlir_native import softmax_c

    text = inspect.getsource(softmax_c)
    assert 'maximum_span = 80 if score_domain == ROWSPAN80_DOMAIN else None' in text
    assert 'constants[{constant_slots}]' in text


# --- npu_model ----------------------------------------------------------------------------------

def _row_codes(rng, shape, span):
    """BF16 score codes with row maximum in [-32,48] and exact row span in (span-8, span]."""
    rows = []
    for _ in range(shape[0]):
        top = rng.uniform(-6, 44)
        row = rng.uniform(top - span, top, shape[1])
        row[rng.integers(shape[1])], row[rng.integers(shape[1])] = top, top - span
        rows.append(row)
    codes = (np.asarray(rows, '<f4').view('<u4') >> 16).astype(np.uint16)
    values = (codes.astype(np.uint32) << 16).view('<f4')
    assert np.all(values.max(1) <= 48) and np.all(values.max(1) >= -32) and np.all(np.abs(values) <= 128)
    return codes


def _clamped_reference(selected, codes):
    from atlas_mlir_native import exp_lane

    original = exp_lane.vexp_bf16_bits

    def floored(code):
        value = struct.unpack('<f', struct.pack('<I', int(code) << 16))[0]
        return original(CLAMPED_TAIL_FLOOR_CODE if value < -80 else code)

    with patch.object(exp_lane, 'vexp_bf16_bits', floored):
        return reference(selected, codes)


def _compile(snapshot, selected, root):
    from atlas_mlir_native.binding import AtlasNativeBinding
    from merlin.semantic_compiler.search import SearchLimits
    from test_looped_mnk import ROOT

    compiled = []
    for index, region in enumerate(selected.regions):
        destination = root / f'compiled-{index}'
        abi = AtlasNativeBinding.plan_boundary_abi(region.request)
        AtlasNativeBinding.compile(snapshot, region.request, fixed_inputs=abi['fixed_inputs'],
                                   fixed_outputs=tuple(abi['fixed_outputs']), target_source=ROOT,
                                   destination=destination, limits=SearchLimits(candidate_nodes=128))
        compiled.append(destination)
    return compiled


def _run_model(selected, compiled, codes, seed):
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.logging import LoggerConfig
    from npu_model.simulation import Simulation
    from npu_model.software.program import InstantiableProgram
    from test_looped_mnk import ROOT
    from test_spill_model_execution import model_instruction

    from tools.check_program_decode import decode_binary

    torch.set_num_threads(1)
    inventory = json.loads((ROOT / 'docs/selected-variant-inventory.json').read_text())
    groups = prepare_inputs(selected, codes.astype('<u2').tobytes())
    outputs = []
    for region, destination, group in zip(selected.regions, compiled, groups, strict=True):
        execution = json.loads((destination / 'execution_plan.json').read_text())
        manifest = json.loads((destination / 'manifest.json').read_text())
        payloads = dict(group)
        for constant in manifest.get('constant_inputs', []):
            payloads[constant['node_id']] = (destination / constant['path']).read_bytes()
        sources = [node.id for node in region.request.nodes if node.effect in {'input', 'constant'}]
        program = InstantiableProgram([
            model_instruction(row, inventory, isa)
            for row in decode_binary(inventory, (destination / 'program.bin').read_bytes())['instructions']])
        program.dram_base = 0x90000000
        initial = bytearray([0xA5]) * (256 * 1024)
        for name, address in zip(sources, execution['input_addresses'], strict=True):
            at = address - program.dram_base
            initial[at:at + len(payloads[name])] = payloads[name]
        program.memory_regions = [(0, torch.tensor(list(initial), dtype=torch.uint8))]
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(config.arch_state_config, numerics='rtl',
                                                       randomize_init=True, init_seed=seed)
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as log:
            simulation = Simulation(config, LoggerConfig(filename=str(Path(log) / 'model.json')), program,
                                    verbose=False)
            state = simulation.core.arch_state
            try:
                state.vmem.fill_(0xCD)
                simulation.run(max_cycles=1000000)
                assert state.halted and simulation.get_stats().runtime_errors == 0
                at = execution['output_addresses'][0]
                size = 2048 * selected.column_tiles
                outputs.append(bytes(state.read_dram(at, size).tolist()))
            finally:
                state.close()
    return outputs


def _logical(selected, outputs):
    from atlas_mlir_native.layout import unpack_bf16_pair_halves
    from merlin.semantic_compiler.tiled_softmax import assemble_row_softmax_outputs

    groups = [[unpack_bf16_pair_halves(out[i * 2048:(i + 1) * 2048]) for i in range(selected.column_tiles)]
              for out in outputs]
    codes = np.frombuffer(assemble_row_softmax_outputs(selected, groups), '<u2').reshape(selected.shape)
    return (codes.astype(np.uint32) << 16).view('<f4').astype(np.float64)


@pytest.fixture(scope='module')
def model_snapshot():
    if os.environ.get('ATLAS_RUN_NPU_MODEL') != '1' or not os.environ.get('ATLAS_OOT_BIN_DIR'):
        pytest.skip('enable the selected npu_model and Atlas tools')
    if os.environ.get('ATLAS_NATIVE_SNAPSHOT'):
        from merlin.semantic_compiler.snapshot import open_native_snapshot
        yield open_native_snapshot(Path(os.environ['ATLAS_NATIVE_SNAPSHOT']))
        return
    from test_looped_mnk import build_snapshot
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as root:
        yield build_snapshot(Path(root))


SHAPE = (33, 96)


def _route_envelope(exact):
    """Selected span80 BF16 route error envelope versus exact softmax.

    Chopped BF16 differences (up to 0.25 at |d|>64) and the exp lane give
    relative errors near 0.56 at d~-70 and absolute errors near 2^-7 on the
    measured span80 rows; this envelope is checked on that route first.
    """
    return np.minimum(0.75 * exact + 2.0**-105, 2.0**-6)


def _exact(codes):
    values = (codes.astype(np.uint32) << 16).view('<f4').astype(np.float64)
    d = values - values.max(1, keepdims=True)
    return d, np.exp(d) / np.exp(d).sum(1, keepdims=True)


@pytest.fixture(scope='module')
def compiled_routes(model_snapshot):
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as root:
        routes = {}
        for domain in (ROWSPAN80_DOMAIN, CLAMPED_TAIL_DOMAIN):
            selected = plan(SHAPE, domain)
            (Path(root) / domain).mkdir()
            routes[domain] = selected, _compile(model_snapshot, selected, Path(root) / domain)
        yield routes


@pytest.mark.parametrize('seed', MODEL_SEEDS)
def test_model_span80_rows_are_byte_identical(compiled_routes, seed):
    codes = _row_codes(np.random.default_rng(seed), SHAPE, 80)
    span80, clamped = (compiled_routes[d] for d in (ROWSPAN80_DOMAIN, CLAMPED_TAIL_DOMAIN))
    old, new = _run_model(*span80, codes, seed), _run_model(*clamped, codes, seed)
    assert old == new
    assert [b''.join(g) for g in reference(span80[0], codes)] == old
    _, exact = _exact(codes)
    assert np.all(np.abs(_logical(span80[0], old) - exact) <= _route_envelope(exact))


@pytest.mark.parametrize('seed', MODEL_SEEDS)
@pytest.mark.parametrize('span', [83, 120])
def test_model_wide_rows_match_f32_within_the_stated_bound(compiled_routes, seed, span):
    codes = _row_codes(np.random.default_rng(seed + span), SHAPE, span)
    selected, compiled = compiled_routes[CLAMPED_TAIL_DOMAIN]
    with pytest.raises(ValueError, match='domain'):
        prepare_inputs(compiled_routes[ROWSPAN80_DOMAIN][0], codes.astype('<u2').tobytes())
    outputs = _run_model(selected, compiled, codes, seed)
    assert [b''.join(g) for g in _clamped_reference(selected, codes)] == outputs
    d, exact = _exact(codes)
    clamped = d < -80
    assert clamped.any()
    got = _logical(selected, outputs)
    # Unclamped lanes keep the span80 route's envelope (the clamp moves them
    # by < 2^-105 in exact arithmetic); clamped lanes are within 2^-105.
    assert np.all(np.abs(got - exact) <= _route_envelope(exact) + 2.0**-105)
    assert np.abs(got - exact)[clamped].max() < 2.0**-105


_C_PROBE = r'''
#include "layer.h"
static uint32_t r32(void *c, uintptr_t a) { (void)c; (void)a; return 0; }
static void w32(void *c, uintptr_t a, uint32_t w) { (void)c; (void)a; (void)w; }
static int wfail(void *c, uintptr_t a, const uint8_t *s, size_t n) { (void)c; (void)a; (void)s; (void)n; return 1; }
static int rfail(void *c, uintptr_t a, uint8_t *d, size_t n) { (void)c; (void)a; (void)d; (void)n; return 1; }
static uint8_t workspace[LAYER_WORKSPACE_BYTES], out[LAYER_BYTES];
int probe(const uint8_t *in) {
  atlas_host host = {0};
  layer_context ctx;
  atlas_tile_memory_io io = {wfail, rfail, 0};
  host.mmio.read32 = r32; host.mmio.write32 = w32;
  if (layer_bind(&ctx, &host, io, workspace, sizeof workspace, 1) != LAYER_OK) return -1;
  return (int)layer_run(&ctx, in, out, 0);
}
'''


@pytest.mark.parametrize('domain', [ROWSPAN80_DOMAIN, CLAMPED_TAIL_DOMAIN])
def test_generated_c_run_refuses_exactly_like_prepare_inputs(model_snapshot, domain):
    """The generated row-loop C entry returns INPUT_DOMAIN (kernel_status 2) before any device I/O."""
    compiler = shutil.which('cc') or shutil.which('gcc')
    if compiler is None:
        pytest.skip('a C compiler is required')
    from atlas_mlir_native.row_loop import compile_row_loop
    from atlas_mlir_native.softmax_c import prepare_c_package
    from merlin.semantic_compiler.search import SearchLimits
    from test_looped_mnk import ROOT

    shape = (33, 64)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as temporary:
        root = Path(temporary) / 'case'
        compile_row_loop(model_snapshot, plan(shape, domain).source, target_source=ROOT, destination=root,
                         limits=SearchLimits())
        _, files = prepare_c_package(root / 'source-request.json', root, 'layer', target_source=ROOT,
                                     score_domain=domain)
        package = Path(temporary) / 'c-package'
        for filename, data in files.items():
            (package / filename).parent.mkdir(parents=True, exist_ok=True)
            (package / filename).write_bytes(data)
        (package / 'probe.c').write_text(_C_PROBE)
        library = package / 'libprobe.so'
        subprocess.run([compiler, '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC', '-I', str(package),
                        str(package / 'layer.c'), str(package / 'probe.c'), '-o', str(library)],
                       check=True, capture_output=True)
        probe = ctypes.CDLL(str(library)).probe
        base = [12.0, -20.0] + [0.0] * (shape[1] - 2)
        for row in ([40, -43], [48, -72], [42.75, -40.5], [-32.25, -40], [48.25, 0], [129, 0], [2.0**-120, 0]):
            scores = payload(base * 5 + (row + [0.0] * (shape[1] - 2)) + base * (shape[0] - 6))
            try:
                prepare_inputs(plan(shape, domain), scores)
                admitted = True
            except ValueError:
                admitted = False
            status = probe(scores)
            assert status >= 0 and (status != 2) == admitted, (row, status)
