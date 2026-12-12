"""Atlas tool invocation and memory contracts shared by native publishers."""

from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from merlin.compiler.semantic.target_binding import NativeCompilationError

from .soc import SOC


RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
TARGET_IDENTITY = f"atlas-rtl-{RTL_REVISION}:movement-mxu01-vpu-pack-tile-v24"


TILE_BYTES = 2048
# Default tile I/O base: the FPGA-compatible test-data convention 256 MiB into the declared DDR region.
# Deployments select io_memory_base from the declared SoC instead.
DRAM_BASE = SOC.memory_region("ddr").base + 0x10000000
_tile_io_base = ContextVar("tile_io_base", default=None)
DRAM_SLOTS = 128


def _aligned(n, alignment=32):
    return (n + alignment - 1) // alignment * alignment


def io_memory_base():
    """Selected invocation base, with an optional nested tile override."""
    from atlas_mlir_native.options import current_codegen_options

    scoped = _tile_io_base.get()
    selected = current_codegen_options().io_memory_base
    return scoped if scoped is not None else DRAM_BASE if selected is None else selected


def validate_io_window(base=None, size=None):
    """Check the complete allocation window against DMA and installed capacity."""
    from atlas_mlir_native.options import current_codegen_options
    from .memory_windows import dma_span_in_window

    options = current_codegen_options()
    base = io_memory_base() if base is None else base
    size = options.io_memory_bytes if size is None else size
    size = DRAM_SLOTS * TILE_BYTES if size is None else size
    alignment = options.io_memory_alignment or TILE_BYTES
    if (type(alignment) is not int or alignment < TILE_BYTES or alignment & (alignment - 1)
            or type(base) is not int or base % alignment
            or type(size) is not int or size <= 0 or size % TILE_BYTES
            or not dma_span_in_window(base, size)):
        raise NativeCompilationError("compile_error", "I/O window must use whole tiles, be aligned, and fit one DMA window within the 32-bit buffer ABI")
    capacity_base, capacity = options.io_memory_capacity_base, options.io_memory_capacity_bytes
    if (capacity_base is None) != (capacity is None):
        raise NativeCompilationError("compile_error", "declared capacity requires both base and byte size")
    if capacity is not None and (type(capacity_base) is not int or type(capacity) is not int
            or capacity_base < 0 or capacity <= 0 or capacity_base + capacity > 1 << 32
            or not capacity_base <= base < base + size <= capacity_base + capacity):
        raise NativeCompilationError("compile_error", "I/O window exceeds declared memory capacity")
    return base, size


def validate_explicit_io_base(base, *, alignment=32):
    """Check an API override while retaining legacy leaf DMA alignment.

    Invocation geometry remains unchanged. A declared capacity contains the
    complete override window; legacy callers retain their actual-span checks.
    """
    from atlas_mlir_native.options import current_codegen_options

    options = current_codegen_options()
    _, size = validate_io_window()
    alignment = options.io_memory_alignment or alignment
    if (type(alignment) is not int or alignment < 32 or alignment & (alignment - 1)
            or type(base) is not int or base < 0 or base % alignment):
        raise NativeCompilationError("compile_error", "I/O base must respect selected memory alignment")
    capacity_base, capacity = options.io_memory_capacity_base, options.io_memory_capacity_bytes
    if capacity is not None and not capacity_base <= base < base + size <= capacity_base + capacity:
        raise NativeCompilationError("compile_error", "I/O window exceeds declared memory capacity")
    return base


def dram_slots():
    """Selected I/O allocation window, separate from fixed on-chip memories.

    The default is the original diagnostic window. An explicit byte budget
    changes the snapshot's external bank geometry. It does not establish a
    platform mapping, cache policy or additional VMEM/register capacity.
    The current host buffer ABI admits only 32-bit device addresses.
    """
    _, size = validate_io_window()
    return size // TILE_BYTES


NATIVE_PIPELINES = {
    "mandatory": ("--atlas-compile-unscheduled",),
    "optimized": ("--atlas-compile=enhanced-virtual-scheduling=true",),
}
NATIVE_CHECKS = ("--verify-atlas-generated-schedule", "--verify-atlas-machine-stream")


def _native_pipeline() -> str:
    from atlas_mlir_native.options import current_codegen_options
    return current_codegen_options().native_pipeline

def _scheduled_virtual_pipeline(pipeline=None):
    """Schedule virtual IR, retaining the selected physical timing policy."""
    pipeline = _native_pipeline() if pipeline is None else pipeline
    stages = NATIVE_PIPELINES[pipeline]
    return ("--atlas-compile-schedule", *stages) if pipeline == "mandatory" else stages


@lru_cache(maxsize=32)
def _tool_digest(path, device, inode, size, modified, changed):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _with_program_size_limit(arguments, budget):
    """Add the selected limit once, preserving all existing option text."""
    if budget is None:
        return list(arguments)
    import shlex

    budgeted_passes = ("--lower-atlas-virtual-to-machine", "--atlas-compile",
                       "--atlas-compile-unscheduled", "--atlas-compile-lower")
    result = []
    for argument in arguments:
        name, separator, options = argument.partition("=")
        if name not in budgeted_passes:
            result.append(argument)
            continue
        # Inspect only the dedicated budget option. Never reconstruct other
        # options: quoted report paths and their original spelling stay intact.
        try:
            explicit = [option.partition("=")[2] for option in shlex.split(options)
                        if option.startswith("program-size-limit-bytes=")]
        except ValueError as error:
            raise NativeCompilationError("compile_error", "invalid pass option quoting: " + str(error)) from error
        if explicit:
            if len(explicit) != 1 or explicit[0] != str(budget):
                raise NativeCompilationError(
                    "compile_error", "explicit program-size-limit-bytes must occur once and equal selected budget " + str(budget))
            result.append(argument)
        else:
            result.append(argument + (" " if separator else "=")
                          + "program-size-limit-bytes=" + str(budget))
    return result


def _run(command: list[str], *, input_text: str, diagnostics: list[str] | None = None) -> str:
    from atlas_mlir_native.options import current_codegen_options

    from .work_budget import CountedWorkExhausted, TOOL_HANG_GUARD_SECONDS

    command = _with_program_size_limit(
        command, current_codegen_options().program_size_limit_bytes)
    def invoke():
        try:
            result = subprocess.run(command, input=input_text, text=True, capture_output=True, timeout=TOOL_HANG_GUARD_SECONDS, check=False)
        except subprocess.TimeoutExpired as exc:
            # A caller that tries another option on this refusal must still leave a line in the compile log.
            print(f"atlas tool: wall-clock limit fired: hang detector of {TOOL_HANG_GUARD_SECONDS} s on "
                  f"{Path(command[0]).name}", file=sys.stderr, flush=True)
            raise NativeCompilationError("compile_error", f"internal error: Atlas tool hang detector exceeded {TOOL_HANG_GUARD_SECONDS} seconds: {exc}") from exc
        except OSError as exc:
            raise NativeCompilationError("tool_unavailable", f"Atlas tool failed: {exc}") from exc
        if result.returncode:
            if diagnostics is not None:
                diagnostics.append(result.stderr)
            reason = f"Atlas tool rejected selected program: {result.stderr.strip()}"
            if "work budget exhausted" in result.stderr.lower() or "budget=" in result.stderr:
                raise CountedWorkExhausted(reason)
            raise NativeCompilationError("compile_error", reason)
        return json.dumps([result.stdout, result.stderr]).encode()

    # Cache only pure stdin/stdout tools. Original request publications and
    # their complete source replay are regenerated on every region invocation.
    from merlin.compiler.build.materialization import cached_tool_output
    tool = Path(command[0])
    pure = tool.name in {"atlas-opt", "atlas-emit"} and command[-1:] == ["-"] and not any(
        arg == "-o" or arg.startswith(("-o=", "--output")) for arg in command[1:])
    if pure and tool.is_file():
        stat = tool.stat()
        identity = dict(command=command, executable_sha256=_tool_digest(
            str(tool.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
            codegen=current_codegen_options().identity_record())
        payload = cached_tool_output(namespace="atlas.pure_tool.v1", input_bytes=input_text.encode(),
                                     compilation_identity=identity, invoke=invoke)
    else:
        payload = invoke()
    stdout, stderr = json.loads(payload)
    if diagnostics is not None:
        diagnostics.append(stderr)
    return stdout
