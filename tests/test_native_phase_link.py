"""Validate the permitted scalar library calls in native host phases."""

import subprocess

import pytest

from atlas_mlir.deployment_link import PHASE_CALLS, phase_library_calls, phase_stack_usage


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
    REFERENCE.replace("jalr   ra", "jr     t1"),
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


def test_phase_admits_the_copies_of_the_optimizer_and_no_other():
    from atlas_mlir.deploy import Refusal

    tail = REFERENCE.replace("auipc  ra", "auipc  t1").replace("jalr   ra", "jr     t1")
    for code in (REFERENCE, tail):
        for call in ("memcpy", "memset"):
            assert phase_library_calls(code.replace("expf", call), admitted=PHASE_CALLS) == {call}
        with pytest.raises(Refusal, match="unverified call to memmove"):
            phase_library_calls(code.replace("expf", "memmove"), admitted=PHASE_CALLS)


def test_a_phase_counts_the_same_frame_for_either_exponential(tmp_path):
    from atlas_mlir.deploy import Refusal
    from merlin.runtime.artifact import llvm_tool

    def usage(call, kind):
        source, target = tmp_path / f"{call}.ll", tmp_path / f"{call}.o"
        source.write_text(f"declare {kind} @{call}({kind})\n"
                          f"define void @phase(ptr %p) {{\n  %x = load {kind}, ptr %p\n"
                          f"  %y = call {kind} @{call}({kind} %x)\n  store {kind} %y, ptr %p\n  ret void\n}}\n")
        subprocess.run([llvm_tool("llc"), "-O2", "-mtriple=riscv64-unknown-elf", "-mattr=+m,+a,+f,+d,+c",
                        "-target-abi=lp64d", "-code-model=medium", "-stack-size-section", "-filetype=obj",
                        source, "-o", target], check=True)
        return phase_stack_usage(target, "phase", admitted=PHASE_CALLS)

    frame, calls = usage("expf", "float")
    assert frame > 0 and calls == {"expf"}
    assert usage("exp", "double") == (frame, {"exp"})
    with pytest.raises(Refusal, match="unverified call to pow"):
        usage("pow", "double")
