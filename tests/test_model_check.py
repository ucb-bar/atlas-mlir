import shutil
import subprocess

import numpy as np
import pytest

from atlas_mlir.exactness.check_model import _default_flip_offset, random_input, WARNINGS


@pytest.mark.parametrize("token", [0, 128])
def test_flip_offset_for_tokens_with_zero_low_seven_bits(token):
    assert _default_flip_offset(token.to_bytes(8, "little")) == 0


@pytest.mark.parametrize("words, low, high, signs", [
    ([0x3F80, 0x3F00], 0x3B81, 0x3F80, {0}), ([0x4980, 0xBF80], 0x4581, 0x4980, {0, 0x8000}),
    ([0, 0x8000], 0x3C00, 0x3FFF, {0}), ([0x0080, 0], 1, 0x0080, {0}),
    ([0x007F, 0x8001], 1, 0x007F, {0, 0x8000})], ids=["positive", "both signs", "zero", "smallest normal", "subnormal"])
def test_random_inputs_stay_in_the_range_of_the_fixture(words, low, high, signs):
    made = random_input(np.array(words * 4096, np.uint16), 0)
    size = made & 0x7FFF
    assert (size.min(), size.max(), set((made & 0x8000).tolist())) == (low, high, signs)


@pytest.mark.parametrize("word", (0xFF7F, 0x7F80, 0x7FC0), ids=["lowest", "infinity", "NaN"])
def test_a_mask_has_no_random_input(word):
    mask = np.array([0, word], np.uint16)
    assert np.array_equal(random_input(mask, 0), mask)


def test_the_checker_build_skips_only_the_indentation_warning():
    listed = subprocess.run([shutil.which("gcc"), *WARNINGS, "-Q", "--help=warnings"],
                            check=True, capture_output=True, text=True).stdout.splitlines()
    state = {line.split()[0]: line.split()[-1] for line in listed if line.startswith("  -W")}
    assert state["-Wmisleading-indentation"] == "[disabled]"
    assert state["-Wunused-variable"] == state["-Wmaybe-uninitialized"] == "[enabled]"
