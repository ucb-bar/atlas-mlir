"""Exercise source scale and dtype handling at the native graph/device boundary."""
import pytest
import torch
from torch.fx import symbolic_trace

from atlas_mlir_native.native_fx import AtlasPhase


class Readback:
    def __init__(self):
        self.shapes = []

    def contract(self, lhs, rhs):
        assert lhs.is_contiguous() and rhs.is_contiguous()
        self.shapes.append((tuple(lhs.shape), tuple(rhs.shape)))
        return torch.full((lhs.shape[0], rhs.shape[0]), 3, dtype=torch.bfloat16)


def test_source_scale_after_device_readout():
    device = Readback()
    runner = AtlasPhase(symbolic_trace(torch.nn.Identity()), device, [])
    lhs = torch.zeros(1, 2, 4, dtype=torch.uint8)
    rhs = torch.zeros(7, 4, dtype=torch.uint8)
    value = runner._linear(lhs, torch.tensor(-3), rhs, torch.tensor(2), torch.tensor(0.5),
                           'bfloat16', 'atlas_e4m3')
    assert device.shapes == [((2, 4), (7, 4))]
    assert value.shape == (1, 2, 7) and value.dtype == torch.bfloat16
    assert torch.all(value == 2)


def test_attention_preserves_head_scale_and_rejects_unadmitted_linear_shape():
    device = Readback()
    runner = AtlasPhase(symbolic_trace(torch.nn.Identity()), device, [])
    lhs = torch.zeros(1, 2, 3, 5, dtype=torch.uint8)
    rhs = torch.zeros(1, 2, 4, 5, dtype=torch.uint8)
    sl = torch.tensor([0, -2]).reshape(1, 2, 1, 1)
    sr = torch.tensor([-1, 3]).reshape(1, 2, 1, 1)
    values = runner._attention(lhs, sl, rhs, sr, 1)
    assert values.shape == (1, 2, 3, 4) and values.dtype == torch.float32
    assert torch.all(values[:, 0] == 3) and torch.all(values[:, 1] == 12)
    assert device.shapes == [((3, 5), (4, 5)), ((3, 5), (4, 5))]
    with pytest.raises(ValueError, match='scalar parent exponents'):
        runner._linear(lhs, sl, rhs, sr, None, 'bfloat16', 'atlas_e4m3')


def test_whole_phase_plan_rejects_changed_quantizer_type_order_and_literal():
    pytest.importorskip("exporter.atlas_fx_ops")

    class Quantize(torch.nn.Module):
        def forward(self, x):
            return torch.ops.atlas.quantize_act(x, "dynamic", "tensor", "ref", None, "uint8")

    x = torch.ones(2, 4, dtype=torch.bfloat16)
    module = torch.export.export(Quantize(), (x,)).module()
    row = {'node': 'quantize_act', 'operator': 'atlas.quantize_act.default',
           'operands': ['tensor<2x4xbf16>'], 'results': ['tensor<2x4xi8>', 'tensor<i32>'],
           'literals': {'mode': 'dynamic', 'reduce': 'tensor', 'rule': 'ref', 'static_exp': None,
                        'code_dtype': 'uint8', 'tag': '', 'rows': 32}}
    correct = AtlasPhase(module, Readback(), [row])
    correct.run(x)
    correct.assert_complete()
    for change in ({'node': 'moved'}, {'operands': ['tensor<4x2xbf16>']}, {'results': ['tensor<2x4xi8>']},
                   {'literals': {**row['literals'], 'rule': 'nc'}}):
        with pytest.raises(ValueError):
            AtlasPhase(module, Readback(), [{**row, **change}]).run(x)
    incomplete = AtlasPhase(module, Readback(), [row, row])
    incomplete.run(x)
    with pytest.raises(ValueError, match='only 1 of 2'):
        incomplete.assert_complete()


def test_unfolded_convolution_restores_nchw_channel_bias():
    device = Readback()
    phase = AtlasPhase(symbolic_trace(torch.nn.Identity()), device, [])
    lhs, rhs = torch.zeros(6, 5, dtype=torch.uint8), torch.zeros(2, 5, dtype=torch.uint8)
    value = phase._convolution(lhs, torch.tensor(-1), rhs, torch.tensor(1),
                               torch.tensor([2., -1.]), "bfloat16", "atlas_e4m3", 1, 2, 3)
    assert value.shape == (1, 2, 2, 3)
    assert torch.all(value[:, 0] == 5) and torch.all(value[:, 1] == 2)
    assert device.shapes == [((6, 5), (2, 5))]
