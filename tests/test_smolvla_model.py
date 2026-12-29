"""Check the real-workload runner's head-wise dispatch and MLIR source-region bindings."""
from io import StringIO
import json
from pathlib import Path
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parents[1] / "examples/merlin_models/smolvla"
sys.path.insert(0, str(HERE))
try:
    from action_decode import ActionReadout
    from check import check_region
    from run_smolvla import Dispatcher
finally:
    sys.path.remove(str(HERE))


class Device:
    def __init__(self):
        self.shapes = []

    def contract(self, lhs, rhs):
        self.shapes.append((list(lhs.shape), list(rhs.shape)))
        a, b = (x.view(torch.float8_e4m3fn).float() for x in (lhs, rhs))
        return (a @ b.T).bfloat16()


def test_attention_head_and_source_region():
    device = Device()
    records = StringIO()
    run = Dispatcher(device, lambda a, w, bias: (a @ w.T).bfloat16().float(), records).bind("self_attn", "qk")
    keys = torch.arange(1, 13, dtype=torch.float32).reshape(1, 2, 2, 3)
    out = run(torch.ones(1, 2, 4, 3), keys)
    assert device.shapes == [([4, 3], [2, 3]), ([4, 3], [2, 3])]
    assert torch.equal(out[0, :, 0], keys.sum(-1)[0])
    row = json.loads(records.getvalue())
    source = {"region": "matmul", "owner": "self_attn", "operands": [[2, 4, 3], [2, 3, 2]],
              "aten": "aten.bmm.default"}
    check_region(row, source)
    with pytest.raises(ValueError, match="operands"):
        check_region(row, {**source, "operands": [[2, 4, 3], [2, 2, 3]]})
    with pytest.raises(ValueError, match="owners"):
        check_region(row, {**source, "owner": "other"})


def test_convolution_uses_source_weight_times_columns_order():
    row = {"lhs_shape": [35, 27], "rhs_shape": [64, 27], "role": "RefQuantConv2d", "phase": "prefix",
           "call": 0, "site": "patch"}
    check_region(row, {"owner": "patch", "operands": [[64, 27], [27, 35]], "aten": "aten.convolution.default"})


def test_action_readout_uses_observation_coordinates():
    module = ActionReadout({"mean": [1, -2], "std": [.5, 3]})
    actions, physical = module(torch.tensor([[[2., 3., 9.]]]))
    assert actions.tolist() == [[[2., 3.]]]
    assert physical.tolist() == [[[2., 7.]]]
