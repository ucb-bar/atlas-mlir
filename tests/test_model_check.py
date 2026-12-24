import shutil
import subprocess

import pytest

from atlas_mlir.exactness.check_model import WARNINGS, _default_flip_offset


@pytest.mark.parametrize("token", [0, 128])
def test_flip_offset_for_tokens_with_zero_low_seven_bits(token):
    assert _default_flip_offset(token.to_bytes(8, "little")) == 0


def test_the_checker_build_skips_only_the_indentation_warning():
    listed = subprocess.run([shutil.which("gcc"), *WARNINGS, "-Q", "--help=warnings"],
                            check=True, capture_output=True, text=True).stdout.splitlines()
    state = {line.split()[0]: line.split()[-1] for line in listed if line.startswith("  -W")}
    assert state["-Wmisleading-indentation"] == "[disabled]"
    assert state["-Wunused-variable"] == state["-Wmaybe-uninitialized"] == "[enabled]"
