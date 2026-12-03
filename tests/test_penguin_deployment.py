"""Real fixed-address publication replay with host objects and a negative input."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects.func import ReturnOp
from xdsl.dialects.tensor import ExtractSliceOp
from m2m.ir.text import module_to_text, parse_module
from atlas_mlir_native.authored_application import publish_application
from atlas_mlir_native.mixed import MixedProgram, _describe, digest
from atlas_mlir_native.mixed_authored import TypedSource
from atlas_mlir_native.source_ops import Atlas
from atlas_mlir.deploy import Refusal
from merlin.contracts import load_design

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'test'))
from penguin_deployment import replay
import penguin_deployment
from penguin_model import build_record
from test_grouped_publication import fixture

pytestmark = pytest.mark.skipif(
    not all(os.environ.get(k) for k in ('ATLAS_RUST_NPU_MODEL', 'ATLAS_OOT_BIN_DIR', 'MERLIN_OOT_DESIGN', 'LLVM_BIN')),
    reason='select Penguin and the native/host migration compilers',
)


@pytest.mark.parametrize('grouping', ['off', 'bounded'])
@pytest.mark.parametrize('k', [33, 803])
@pytest.mark.parametrize('imem_policy', ['off', 'auto'])
def test_fixed_address_driver_host_object_and_mutation(tmp_path, monkeypatch, grouping, k, imem_policy):
    mixed, values, expected = fixture(tmp_path / 'source.mlir', False, k)
    # Add a real standard-MLIR host region after the two-head device contraction.
    module = parse_module((tmp_path / 'source.mlir').read_text(), dialects=(Atlas,))
    fn = next(iter(module.body.block.ops))
    block = fn.body.block
    ret = block.last_op
    result = ret.arguments[0]
    op = ExtractSliceOp.from_static_parameters(result, [0, 0, 0], [1, *expected.shape[1:]])
    block.erase_op(ret)
    block.add_ops([op, ReturnOp(op.result)])
    fn.update_function_type()
    path = tmp_path / 'with-host.mlir'
    path.write_text(module_to_text(module))
    adapter = TypedSource(path, arguments=[SimpleNamespace(name=f'x{i}', kind='input') for i in range(4)], values=values)
    mixed = MixedProgram(adapter, _describe(adapter), digest(path))
    monkeypatch.setenv('ATLAS_NATIVE_GROUPING', grouping)
    monkeypatch.setenv('ATLAS_NATIVE_IMEM_RESIDENCY', imem_policy)
    appdir = tmp_path / 'application'
    kwargs = {}
    if grouping == 'bounded':
        model = build_record(Path(os.environ['ATLAS_RUST_NPU_MODEL']))
        kwargs['development_memory'] = dict(backend='penguin-perfmodel', model_commit=model['simulator_commit'],
                                           model_binary_sha256=model['binary_sha256'], capacity_bytes=2 << 30)
    publish_application(mixed, load_design(os.environ['MERLIN_OOT_DESIGN']), appdir,
                        clock=500_000_000, binaries=Path(os.environ['ATLAS_OOT_BIN_DIR']), runtime=ROOT / 'runtime', **kwargs)
    abi = json.loads((appdir / 'handoff/abi.json').read_text())
    assert abi['host_phases'], 'fixture must link an actual native host region'
    inputs, wanted = tmp_path / 'inputs.npz', tmp_path / 'expected.npz'
    np.savez(inputs, **{f'input_{i}': v for i, v in enumerate(values)})
    np.savez(wanted, output_0=expected[:1])
    # A finite FP8 change large enough to survive long-K BF16 rounding.
    report = replay(appdir, inputs, wanted, tmp_path / 'replay', mutation_mask=0x40)
    assert report['status'] == 'PASS'
    assert report['cases']['original']['outputs'][0]['exact']
    assert not report['cases']['mutated']['outputs'][0]['exact']
    assert report['host_build']['host_phases']
    execution = report['cases']['original']['execution']
    counters = execution['host_counters']
    assert counters['image_loads'] > 0
    assert counters['image_loads'] + counters['image_reuses'] == execution['launches']
    assert execution['observed_imem_write_bytes'] == 4 * counters['imem_words_written'] > 0
    if grouping == 'off':
        assert counters['image_reuses'] > 0, 'singleton fixture must reuse its installed image'
    metrics = execution['utilization']
    assert metrics['mxu']['mxu1']['useful_macs'] == 2 * 3 * 100 * k
    assert metrics['mxu']['mxu1']['issued_macs'] == 2 * 4 * ((k + 31) // 32) * 32 ** 3
    assert metrics['dual_mxu_useful_mac_utilization'] == metrics['mxu']['mxu1']['useful_mac_utilization'] / 2
    deployment = json.loads((appdir / 'deployment.json').read_text())
    residency = deployment['provider'].get('imem_residency')
    if imem_policy == 'auto' and k == 803 and grouping == 'bounded':
        assert residency, 'the alternating long-K images must benefit from residency'
        assert residency['imem_words']['resident'] < residency['imem_words']['one_image']
        assert counters['imem_words_written'] == residency['imem_words']['resident']
        assert counters['image_loads'] == residency['image_loads']
        launches = [json.loads(line) for line in (tmp_path / 'replay/original/execution/launches.jsonl').read_text().splitlines()]
        assert all(row['stats']['image_frame']['entry_instructions'] == 2 for row in launches)
        assert all(row['stats']['instruction_counts']['jal'] == 1 for row in launches)
        # Both the host slot array and the shadow are actual linked BSS.
        assert residency['host_shadow_bytes'] == deployment['host_map']['imem_bytes']
        assert residency['host_slot_bytes'] == 24 * residency['slots']
        entry = residency['starts'][0][1]
        write = penguin_deployment.PenguinRuntime.write

        def corrupt_body(self, context, address, word):
            if address == 0x20000 + 4 * entry:
                word ^= 1
            return write(self, context, address, word)

        with monkeypatch.context() as patch:
            patch.setattr(penguin_deployment.PenguinRuntime, 'write', corrupt_body)
            with pytest.raises(ValueError, match='resident image differs from the published body'):
                replay(appdir, inputs, wanted, tmp_path / 'corrupt-image', mutation_mask=0x40)

        def wrong_entry(self, context, address, word):
            if address == 0x20000:
                word = 0x73  # Early successful halt must not bypass the intended image.
            return write(self, context, address, word)

        with monkeypatch.context() as patch:
            patch.setattr(penguin_deployment.PenguinRuntime, 'write', wrong_entry)
            with pytest.raises(ValueError, match='resident entry differs from the scheduled image'):
                replay(appdir, inputs, wanted, tmp_path / 'wrong-entry', mutation_mask=0x40)
    elif imem_policy == 'off' or k == 33:
        assert residency is None
    if kwargs:
        from atlas_mlir_native.deployment_platform import platform_files
        assert deployment['placement'] == 'development'
        with pytest.raises(ValueError, match='cannot produce a hardware handoff'):
            platform_files(deployment)
    assert execution['launches'] == sum(c.get('launches_per_invocation', 0) for c in deployment['calls'])
    if k == 803 and grouping == 'off':
        # A change rounded away by the actual arithmetic cannot pass a negative gate.
        with pytest.raises(ValueError, match='mutated: expected exact'):
            replay(appdir, inputs, wanted, tmp_path / 'unobservable', mutation_mask=8)
    if k == 33 and grouping == 'bounded':
        execute = penguin_deployment.execute

        def corrupt_guard(*args, **kwargs):
            actual, stats = execute(*args, **kwargs)
            return actual[:-1] + bytes([actual[-1] ^ 1]), stats

        with monkeypatch.context() as patch:
            patch.setattr(penguin_deployment, 'execute', corrupt_guard)
            with pytest.raises(ValueError, match='device changed memory outside'):
                replay(appdir, inputs, wanted, tmp_path / 'corrupt-guard', mutation_mask=0x40)
    # An edited authenticated publication must fail before executing C.
    with (appdir / 'handoff/capsule_combined.c').open('a') as stream:
        stream.write('\n/* unexpected edit */\n')
    with pytest.raises(Refusal, match='hash drift'):
        replay(appdir, inputs, wanted, tmp_path / 'tampered', mutation_mask=0x40)
