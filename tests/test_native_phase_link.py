"""Validate the permitted scalar library calls in native host phases."""

import pytest

from atlas_mlir.deployment_link import _phase_library_calls


REFERENCE = """
      2e4:       auipc  ra, 0x0
                 00000000000002e4:  R_RISCV_CALL_PLT expf
      2e8:       jalr   ra <.Lpcrel_hi9+0x62>
      2ec:       fsw    fa0, 0x0(s10)
      2f0:       ret
"""


def test_native_phase_direct_libm_call():
    assert _phase_library_calls(REFERENCE) == {"expf"}
    assert _phase_library_calls("2e0: ret\n") == set()


@pytest.mark.parametrize("code", [
    REFERENCE.replace("expf", "dlsym"),
    REFERENCE.replace("jalr   ra", "jalr   a0"),
    REFERENCE.replace("R_RISCV_CALL_PLT expf", "R_RISCV_RELAX *ABS*"),
    REFERENCE + "2f4: jr a0\n",
])
def test_native_phase_rejects_unverified_call(code):
    with pytest.raises(ValueError, match="unverified call"):
        _phase_library_calls(code)
