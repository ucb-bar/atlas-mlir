"""Flow-slice fixtures execute on npu_model with a host<->device transfer census.

The staged route (every region boundary through host memory) is the bit-exact
reference for device-resident buffers: later routes must reproduce these output
digests and remove ``between_launches`` traffic.
"""

import os
from hashlib import sha256

import device_resident_fixtures as fixtures
import pytest

# Staged-route output SHA-256 for deterministic seed-0 inputs.
STAGED_OUTPUTS = {
    "quantized_linear": "693aff19b63be4bb8ed7e41803d0888d2daa892ee2407bb7faea2357abf64f56",
    "mlp": "5993e3a21f392c5ebf7e9a98761eb72dd2280eaec2a8bd65f4923a13a1111fb4",
    "norm": "2c726d4f59c9c3bd6399da98c220624d19b5b5e50111d85e732dda83cd80709e",
}

needs_model = pytest.mark.skipif(
    not (os.environ.get("ATLAS_OOT_BIN_DIR") and os.environ.get("NPU_MODEL_ROOT")
         and os.environ.get("ATLAS_RUN_NPU_MODEL") == "1"),
    reason="select native Atlas tools, NPU_MODEL_ROOT and ATLAS_RUN_NPU_MODEL=1")


@pytest.mark.parametrize("name", sorted(fixtures.FIXTURE_REGIONS))
def test_fixture_is_an_exact_flow_slice_with_its_policy(name):
    source, policy = fixtures.load(name)
    assert policy["schema"].startswith("atlas.diagnostic_application_precision.")
    assert source.outputs and all(source.node(key).effect == "pure" for key in source.outputs)
    assert {source.node(key).effect for key, _ in source.input_storages} == {"input"}


@needs_model
@pytest.mark.parametrize("name", sorted(fixtures.FIXTURE_REGIONS))
def test_staged_route_executes_with_census(name, tmp_path):
    from application_execution import compile_application, execute_application

    source, policy = fixtures.load(name)
    manifest = compile_application(source, policy, tmp_path / "app")
    inputs = fixtures.inputs_for(source, manifest["application_interface"])
    status, outputs, census, _ = execute_application(tmp_path / "app", source, inputs, tmp_path / "run")
    assert status == 0
    assert sha256(outputs[0].tobytes()).hexdigest() == STAGED_OUTPUTS[name]
    assert census["device_launches"] >= len([row for row in manifest["regions"] if row["placement"] != "host"])
    # Staged route: every interior boundary crosses host memory between launches.
    between = census["phases"]["between_launches"]
    assert between["write_bytes"] > 0 and between["read_bytes"] > 0
