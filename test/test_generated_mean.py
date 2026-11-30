"""Generated mean selects device sum and emitted host f32 division, bit for bit."""
from dataclasses import replace
import ctypes
import numpy as np
import pytest
import torch

from atlas_mlir_native.compiler_interface import describe_targets, describe_target_families
from atlas_mlir_native.generated_export_policy import EXPORT_FAMILIES
from atlas_mlir_native.generated_policy import adapter_for_claims
from atlas_mlir_native.application import AtlasApplicationAdapter
from atlas_mlir_native.reduction import REDUCTION_POLICY
from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.reference_eval import placed_device
from atlas_mlir_native.reference_eval.evaluator import Tensor
from merlin.compiler.quantization.policy_generation import generate_policy
from merlin.compiler.partition.semantic_regions import extract_semantic_region
from test_host_source_compositions import _graph, _compile
from test_source_reference_device import rules


class Mean(torch.nn.Module):
    def forward(self, x):
        return x.mean(dim=-1, keepdim=True)


@pytest.mark.parametrize('width', [3, 7, 33, 65])
def test_generated_mean_and_direct_reference_match_emitted_division(tmp_path, width):
    values = np.zeros((2, width), np.float32)
    values[:, 0] = [1, 7]
    # Width 33+ exercises two device tiles and a chopped carry.
    if width > 32:
        values[:, 1] = 2**-8
        values[:, 32] = 2**-9
    graph = _graph(Mean(), torch.from_numpy(values))
    # Capture attaches this authenticated source provenance before preparation.
    graph = replace(graph, target_identity=TARGET_IDENTITY, nodes=tuple(replace(n, attrs=(*n.attrs, ('source_operation', 'aten.mean.dim')))
                     if n.op == 'source_f32_reduce_add_unqualified' else n for n in graph.nodes))
    policy = generate_policy(graph, describe_targets(), describe_target_families(),
                             original_source_sha256='a'*64, preparation_sha256='b'*64,
                             authorized_precision_changes=(REDUCTION_POLICY,), selected_family_ids=EXPORT_FAMILIES)
    claims = [(r['node'], r['family']) for r in policy['selected_families']]
    adapter = adapter_for_claims(AtlasApplicationAdapter, graph, claims,
                                 source_sha256='a'*64, policy_json='{}')
    plan = adapter.plan(graph)
    assert sum(dict(r.metadata).get('kind') == 'reduction' for r in plan.selected) == 1
    division = next(n for n in graph.nodes if n.op == 'f32_div')
    assert dict(claims)[division.id] == 'host.f32-div'
    assert any(f == 'atlas.mean-sum' for _, f in claims)
    # Execute the selected device numerical sequence independently of the reference.
    from npu_model.configs.numerics import NUMERICS
    rtl = NUMERICS['rtl']
    source = torch.from_numpy(values).to(torch.bfloat16)
    total = torch.zeros((2,), dtype=torch.bfloat16)
    for start in range(0, width, 32):
        tile = torch.zeros((2, 32), dtype=torch.bfloat16)
        tile[:, :min(32, width-start)] = source[:, start:start+32]
        total = rtl.add(total, rtl.row_sum(tile).reshape(2))
    total_f32 = total.float().numpy()
    region = extract_semantic_region(graph, (division.id,))
    record, function = _compile(tmp_path, region, 'divide')
    arrays = {division.inputs[0]: total_f32.copy(),
              division.inputs[1]: np.full((2,), width, np.float32)}
    output = np.zeros((2,), np.float32)
    pointers = (ctypes.c_void_p * len(record['inputs']))(*(arrays[k].ctypes.data for k in record['inputs']))
    assert function(None, pointers, (ctypes.c_void_p * 1)(output.ctypes.data)) == 0
    actual = placed_device.call('aten.mean.dim', [Tensor(values, 'f32'), [-1], True], {}, rules())
    np.testing.assert_array_equal(actual.raw.reshape(2), output.view(np.uint32))
    old = rtl.mul(total, rtl.unary('rcp', torch.full((2,), width, dtype=torch.bfloat16))).float().numpy()
    assert np.any(old.view(np.uint32) != output.view(np.uint32))
    if width == 3:
        np.testing.assert_array_equal(output.view(np.uint32), [0x3eaaaaab, 0x40155555])
