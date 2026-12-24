"""Validate the permitted scalar library calls in native host phases."""

import pytest

from atlas_mlir.deployment_link import phase_library_calls


REFERENCE = """
      2e4:       auipc  ra, 0x0
                 00000000000002e4:  R_RISCV_CALL_PLT expf
      2e8:       jalr   ra <.Lpcrel_hi9+0x62>
      2ec:       fsw    fa0, 0x0(s10)
      2f0:       ret
"""


def test_native_phase_direct_libm_call():
    assert phase_library_calls(REFERENCE, admitted=("expf",)) == {"expf"}
    assert phase_library_calls("2e0: ret\n", admitted=("expf",)) == set()


def test_native_phase_call_offsets_are_section_local():
    code = ("Disassembly of section .text.first:\n" + REFERENCE
            + "Disassembly of section .text.second:\n" + REFERENCE.replace("expf", "erff"))
    assert phase_library_calls(code, admitted=("expf", "erff")) == {"expf", "erff"}
    with pytest.raises(ValueError, match="unverified call"):
        phase_library_calls(code, admitted=("erff",))


@pytest.mark.parametrize("code", [
    REFERENCE.replace("expf", "dlsym"),
    REFERENCE.replace("expf", "expf + 0x4"),
    REFERENCE.replace("jalr   ra", "jalr   a0"),
    REFERENCE.replace("R_RISCV_CALL_PLT expf", "R_RISCV_RELAX *ABS*"),
    REFERENCE + "2f4: jr a0\n",
])
def test_native_phase_rejects_unverified_call(code):
    with pytest.raises(ValueError, match="unverified call"):
        phase_library_calls(code, admitted=("expf",))


def test_phase_refuses_non_newlib_symbol_by_name():
    from atlas_mlir.deploy import Refusal

    with pytest.raises(Refusal, match="unverified call to vendor_exp"):
        phase_library_calls(REFERENCE.replace("expf", "vendor_exp"), admitted=("expf",))
