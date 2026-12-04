import pytest

from atlas_mlir.exactness.check_model import _default_flip_offset


@pytest.mark.parametrize("token", [0, 128])
def test_flip_offset_for_tokens_with_zero_low_seven_bits(token):
    assert _default_flip_offset(token.to_bytes(8, "little")) == 0
