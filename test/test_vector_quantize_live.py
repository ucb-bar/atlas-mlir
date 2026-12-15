"""Live vector quantizer generation, checked against the frozen oracle on penguin-perfmodel."""
import pytest

from test_vector_activation_quantize import CASES, check


@pytest.mark.parametrize("name", CASES)
def test_live_generation_meets_the_frozen_oracle(name):
    from atlas_mlir_native import vector_quantize as vector
    from atlas_mlir_native.activation_quantize_device import virtual_program
    from test_activation_quantize_device import dynamic_source
    from test_already_quantized import quantizer_source

    source = {"static": lambda: quantizer_source(count=32, fixed=-127),
              "head": lambda: dynamic_source(shape=(1, 1, 64), reduce="head"),
              "finite_head_block": lambda: dynamic_source(shape=(1, 1, 96), reduce="head_block", rule="nc"),
              "ref_head": lambda: dynamic_source(shape=(1, 1, 96), reduce="head", rule="ref")}[name]()
    check(name, virtual_program(vector.prepare_plan(source)))
