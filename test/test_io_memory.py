"""Atlas code generation checks the complete external allocation."""
import pytest

from atlas_test_fixtures.native_support import DRAM_BASE, dram_slots, validate_explicit_io_base, validate_io_window
from atlas_mlir_native.options import CodegenOptions, codegen_options
from merlin.compiler.semantic.target_binding import NativeCompilationError


@pytest.mark.parametrize("base,size,capacity_base,capacity", [
    (0x90000001, 262144, None, None),
    (0x20000, 262144, None, None),
    (0x40000, 262144, None, None),
    (0xBFFFF800, 4096, 0x80000000, 1 << 30),
    (0x80000000, 64 << 20, 0x80000000, (64 << 20) - 2048),
    (0x200C0000, 1 << 20, None, None),
])
def test_complete_window_refuses_invalid_placement(base, size, capacity_base, capacity):
    with codegen_options(CodegenOptions(io_memory_base=base, io_memory_bytes=size,
            io_memory_capacity_base=capacity_base, io_memory_capacity_bytes=capacity)):
        with pytest.raises(NativeCompilationError):
            validate_io_window()


@pytest.mark.parametrize("base,size", [(0x200C0000, 768 << 10), (0x80000000, 64 << 20)])
def test_window_context_controls_leaf_plans(base, size):
    with codegen_options(CodegenOptions(io_memory_base=base, io_memory_bytes=size)):
        assert validate_io_window() == (base, size)
        assert dram_slots() == size // 2048


def test_explicit_base_cannot_escape_declared_capacity():
    with codegen_options(CodegenOptions(io_memory_base=0xA0000000, io_memory_bytes=64 << 20,
            io_memory_capacity_base=0xA0000000, io_memory_capacity_bytes=64 << 20)):
        with pytest.raises(NativeCompilationError, match="capacity"):
            validate_explicit_io_base(DRAM_BASE)


@pytest.mark.parametrize("reason,status", [
    ("Atlas work budget exhausted: x", "resource_limit"),
    ("solver budget=10", "resource_limit"),
    ("malformed input", "compile_error"),
])
def test_atlas_tool_refusal_keeps_diagnostic_and_class(reason, status):
    import sys
    from atlas_test_fixtures.native_support import _run
    from atlas_mlir_native.work_budget import CountedWorkExhausted

    diagnostics = []
    with pytest.raises(NativeCompilationError) as failure:
        _run([sys.executable, "-c", "import sys; sys.exit(sys.argv[1])", reason],
             input_text="", diagnostics=diagnostics)
    assert failure.value.status == status
    assert isinstance(failure.value, CountedWorkExhausted) == (status == "resource_limit")
    assert reason in failure.value.reason
    assert diagnostics == [reason + "\n"]
