"""Check native tile ports and execute the generated host transfer callbacks."""

import ctypes
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects import arith, builtin, math
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import Block, Region

from atlas_mlir_native.authored_application import _native_object_flags, _tile_ports, _tile_residency, _tile_source, publish_application
from atlas_mlir_native.mixed import MixedProgram, _describe, digest
from atlas_mlir_native.mixed_authored import TypedSource
from atlas_mlir_native.soc import deployment_ddr
from atlas_mlir_native.source_ops import QLinearOp, QuantizeActOp
from atlas_mlir_native.tile_abi import TileABI
from m2m.ir.text import module_to_text
from merlin.verification.reference import storage_dtype


def test_native_fma_requires_host_support(monkeypatch):
    triple = "x86_64-linux-gnu"
    arg = arith.ConstantOp(builtin.FloatAttr(1.0, builtin.f32))
    fma = math.FmaOp(arg, arg, arg)
    monkeypatch.setattr(Path, "read_text", lambda self: "flags : avx fma\nflags : avx")
    assert _native_object_flags(triple, [arg]) == ("-relocation-model=pic",)
    with pytest.raises(ValueError, match="requires verified x86-64 AVX and FMA support"):
        _native_object_flags(triple, [fma])
    monkeypatch.setattr(Path, "read_text", lambda self: "flags : avx fma")
    assert _native_object_flags(triple, [fma]) == ("-relocation-model=pic", "-mattr=+fma")


def test_reindexed_k64_operand_swap_is_refused():
    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    inputs = [dict(index=i, address=geometry.input_base + 2048 * i, dtype="fp8_e4m3fn",
                   layout="row_major", bytes=1024) for i in range(4)]
    output = dict(index=0, address=geometry.input_base + 8192, dtype="bf16",
                  layout="bf16_column_halves", bytes=2048)
    abi = dict(schema="atlas.oot.tile-abi.v1", entry="forward", geometry=asdict(geometry),
               inputs=inputs, outputs=[output])
    assert _tile_ports(abi, geometry, 2, False) == (inputs, output)
    inputs[2]["address"], inputs[3]["address"] = inputs[3]["address"], inputs[2]["address"]
    with pytest.raises(ValueError, match="ordered operand"):
        _tile_ports(abi, geometry, 2, False)


def _row_pair_fixture(path, n, k):
    metadata = {key: builtin.StringAttr(value) for key, value in
                dict(code_dtype="uint8", exponent_dtype="int32", weight_format="atlas_e4m3").items()}

    def literals(**values):
        return {**metadata,
                **{"m2m.literal." + key: builtin.StringAttr(json.dumps(value)) for key, value in values.items()}}

    tensor = builtin.TensorType
    types = [tensor(builtin.bf16, (64, k)), tensor(builtin.i8, (n, k)), tensor(builtin.i32, ())]
    block = Block(arg_types=types)
    quantizer = QuantizeActOp.create(
        operands=[block.args[0]], result_types=[tensor(builtin.i8, (64, k)), types[-1]],
        attributes=literals(mode="static", reduce="tensor", rule="ref", code_dtype="uint8", static_exp=0))
    result = tensor(builtin.bf16, (64, n))
    linear = QLinearOp.create(
        operands=[*quantizer.results, *block.args[1:]], result_types=[result],
        attributes=literals(out_dtype="bfloat16", weight_format="atlas_e4m3"))
    block.add_ops([quantizer, linear, ReturnOp(linear.result)])
    module = builtin.ModuleOp([FuncOp.from_region("forward", types, [result], Region(block))])
    module.verify()
    path.write_text(module_to_text(module))
    arguments = [SimpleNamespace(name=f"x{i}", kind=kind)
                 for i, kind in enumerate(("input", "constant", "constant"))]
    values = [np.ones((64, k), dtype=storage_dtype("bf16")), np.full((n, k), 0x38, np.uint8),
              np.zeros((), dtype=np.int32)]
    adapter = TypedSource(path, arguments=arguments, values=values)
    return MixedProgram(adapter, _describe(adapter), digest(path))


@pytest.mark.parametrize(("n", "k", "input_slots", "window", "expected", "attempts"), [
    (32, 384, 128, 163840, ("n", 1, 2), [(12, 1, 1), (12, 1, 2)]),
    (32, 384, 128, 180224, ("m", 2, 1), [(12, 1, 1), (12, 1, 2)]),
    (64, 384, 128, 262144, ("n", 2, 2), [(12, 2, 1)]),
    (128, 384, 128, 524288, ("n", 4, 2), [(12, 4, 1)]),
    (32, 384, 128, 131072, None, [(12, 1, 1), (12, 1, 2)]),
    (32, 64, 4, 180224, ("n", 1, 2), [(2, 1, 1)]),
])
def test_row_pair_publication_chooses_a_cheaper_fitting_schedule(tmp_path, monkeypatch, n, k, input_slots,
                                                               window, expected, attempts):
    from atlas_mlir_native import model_executor

    memory = deployment_ddr({})[0]
    geometry = TileABI(32, 32, 32, 1024, 2, input_slots, 4, 131072, 0x90000000)
    monkeypatch.setattr(TileABI, "selected", classmethod(lambda cls, design, binaries: geometry))
    monkeypatch.setenv("ATLAS_NATIVE_GROUPING", "bounded")
    observed = []

    def compile_tile(design, geometry, panels, seeded, job, *, groups, row_tiles, **kwargs):
        observed.append((panels, groups, row_tiles))
        output_tiles = groups * row_tiles
        count = (output_tiles + 1) * panels
        assert not seeded
        inputs = [dict(index=i, address=geometry.input_base + geometry.result_bytes * i, dtype="fp8_e4m3fn",
                       layout="row_major", bytes=geometry.register_bytes) for i in range(count)]
        outputs = [dict(index=i, address=geometry.input_base + geometry.result_bytes * (count + i), dtype="bf16",
                        layout="bf16_column_halves", bytes=geometry.result_bytes) for i in range(output_tiles)]
        folder = job / "compiled"
        folder.mkdir(parents=True)
        abi = dict(schema="atlas.oot.tile-abi.v1", entry="forward", geometry=asdict(geometry),
                   inputs=inputs, outputs=outputs)
        (folder / "abi.json").write_text(json.dumps(abi))
        (folder / "program.bin").write_bytes(bytes(972 if output_tiles == 1 else 1488))
        (folder / "compile.json").write_text(json.dumps(dict(immutable_fp8_loads=count)))

    monkeypatch.setattr(model_executor, "_compile", compile_tile)
    mixed = _row_pair_fixture(tmp_path / "source.mlir", n, k)
    runtime = Path(__file__).resolve().parents[1] / "runtime"
    published = tmp_path / "application"
    profile = dict(profile="test", agfi="test", profile_sha256="a" * 64, base=memory.base,
                   capacity_bytes=geometry.input_base - memory.base + window, evidence="test fixture")
    options = dict(clock=500_000_000, binaries=tmp_path, runtime=runtime, target_memory=profile)
    if expected is None:
        with pytest.raises(ValueError, match="instruction images exceed the DDR window"):
            publish_application(mixed, None, published, **options)
        assert not published.exists()
    else:
        publish_application(mixed, None, published, **options)
        deployment = json.loads((published / "deployment.json").read_text())
        call, = [call for call in deployment["calls"] if call["placement"] == "accelerator"]
        axis, output_tiles, launches = expected
        assert (call["tile_grouping"]["axis"], call["tile_grouping"]["groups"]) == (axis, output_tiles)
        assert call["launches_per_invocation"] == launches
        image, = deployment["provider"]["images"]
        assert image["bytes"] == (972 if output_tiles == 1 else 1488)
        plan = json.loads((published / "tiles/0/execution_plan.json").read_text())
        assert len(plan["output_addresses"]) == output_tiles
        assert not (published / "tiles/1").exists()
        assert deployment["window_required_bytes"] + deployment["window_image_reserve_bytes"] <= window
    assert observed == attempts


@pytest.fixture(scope="module")
def tile_callback(tmp_path_factory):
    """Real generated C, with a recording memory backend and a fixed device output."""
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("host C compiler is unavailable")
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("native-tile-reads")
    geometry = TileABI(32, 32, 32, 1024, 2, 128, 128, 131072, 0x90000000)
    ports = [([dict(address=0, bytes=1024), dict(address=2048, bytes=1024),
               dict(address=4096, bytes=2048)], dict(address=6144, bytes=2048))]
    source = r'''
#include "atlas_host.h"
#include <string.h>
static size_t read_count, read_bytes, starts, writes, error_stage;
static uintptr_t addresses[2];
static size_t lengths[2];
static uint16_t device[1024], seed[1024];
atlas_host_result atlas_host_ensure_loaded(atlas_host *h, const uint32_t *p, size_t n) {
  return error_stage == 2 ? ATLAS_HOST_INVALID : ATLAS_HOST_OK;
}
atlas_host_result atlas_host_start(atlas_host *h, const atlas_host_buffer *p, size_t n) {
  ++starts;
  return error_stage == 3 ? ATLAS_HOST_BUSY : ATLAS_HOST_OK;
}
atlas_host_result atlas_host_wait(atlas_host *h, size_t n) {
  return error_stage == 4 ? ATLAS_HOST_TIMEOUT : ATLAS_HOST_OK;
}
static int put(void *context, uintptr_t address, const uint8_t *src, size_t bytes) {
  ++writes;
  if (error_stage == 1) return -1;
  if (address == 4096 && bytes == sizeof(seed)) memcpy(seed, src, bytes);
  return 0;
}
static int get(void *context, uintptr_t address, uint8_t *dst, size_t bytes) {
  if (read_count >= 2 || address < 6144 || address + bytes > 8192) return -1;
  addresses[read_count] = address;
  lengths[read_count++] = bytes;
  read_bytes += bytes;
  if (error_stage == 4 + read_count) return -1;
  memcpy(dst, (const uint8_t *)device + address - 6144, bytes);
  return 0;
}
'''
    source += _tile_source(geometry, [b"\x73\x00\x00\x00"], ports)
    source += r'''
struct guarded_context { uint64_t before; atlas_authored_context ctx; uint64_t after; };
static struct guarded_context storage;
void reset(const uint16_t *result, size_t fail) {
  memset(&storage, 0xa5, sizeof(storage));
  storage.ctx.host = 0;
  storage.ctx.io = (atlas_tile_memory_io){put, get, 0};
  storage.ctx.polls = 100;
  memcpy(device, result, sizeof(device));
  error_stage = fail;
  read_count = read_bytes = starts = writes = 0;
}
int invoke(size_t rows, size_t cols, int final_segment, uint16_t *result) {
  uint8_t operands[1024] = {0};
  read_count = read_bytes = 0;
  int status = atlas_tile_0(&storage.ctx, operands, operands, 32, 0, rows, cols, final_segment);
  memcpy(result, storage.ctx.result, sizeof(storage.ctx.result));
  return status;
}
size_t counter(size_t key) {
  return key == 0 ? read_count : key == 1 ? read_bytes : key == 2 ? starts : writes;
}
size_t span(size_t index, int length) { return length ? lengths[index] : addresses[index]; }
void uploaded_seed(uint16_t *result) { memcpy(result, seed, sizeof(seed)); }
int guards(void) { return storage.before == UINT64_C(0xa5a5a5a5a5a5a5a5)
                      && storage.after == UINT64_C(0xa5a5a5a5a5a5a5a5); }
'''
    c, so = work / "callback.c", work / "callback.so"
    c.write_text(source)
    subprocess.run([cc, "-std=c11", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                    "-Wno-unused-parameter", "-Wno-unused-function", "-I", str(root / "runtime"),
                    str(c), "-o", str(so)], check=True)
    library = ctypes.CDLL(str(so))
    pointer = ctypes.POINTER(ctypes.c_uint16)
    library.reset.argtypes = [pointer, ctypes.c_size_t]
    library.invoke.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, pointer]
    library.counter.argtypes = [ctypes.c_size_t]
    library.counter.restype = ctypes.c_size_t
    library.span.argtypes = [ctypes.c_size_t, ctypes.c_int]
    library.span.restype = ctypes.c_size_t
    library.uploaded_seed.argtypes = [pointer]
    return library


@pytest.mark.parametrize("rows", [1, 2, 17, 31, 32])
@pytest.mark.parametrize("cols", [1, 15, 16, 17, 31, 32])
@pytest.mark.parametrize("final", [False, True])
def test_native_tile_reads_only_live_final_rows(tile_callback, rows, cols, final):
    lib = tile_callback
    # Every physical word differs; a wrong contiguous read cannot mimic both halves.
    device = np.arange(1024, dtype=np.uint16) + 1000
    result = np.empty_like(device)
    pointer = ctypes.POINTER(ctypes.c_uint16)
    lib.reset(device.ctypes.data_as(pointer), 0)
    assert lib.invoke(rows, cols, final, result.ctypes.data_as(pointer)) == 0
    full = not final or rows == 32 and cols > 16
    expected_spans = [(6144, 2048)] if full else [(6144 + h * 1024, rows * 32)
                                                              for h in range((cols + 15) // 16)]
    assert [(lib.span(i, 0), lib.span(i, 1)) for i in range(lib.counter(0))] == expected_spans
    assert lib.counter(1) == sum(length for _, length in expected_spans)
    assert lib.counter(2) == 1
    assert lib.guards()
    expected = np.full(1024, 0xa5a5, dtype=np.uint16)
    for address, length in expected_spans:
        start = (address - 6144) // 2
        expected[start:start + length // 2] = device[start:start + length // 2]
    np.testing.assert_array_equal(result, expected)
    # A non-final result is used verbatim as the next invocation's full seed.
    if not final:
        assert lib.invoke(rows, cols, True, result.ctypes.data_as(pointer)) == 0
        seed = np.empty_like(device)
        lib.uploaded_seed(seed.ctypes.data_as(pointer))
        np.testing.assert_array_equal(seed, device)


@pytest.mark.parametrize(("stage", "status", "reads", "starts"), [
    (1, -2, 0, 0), (2, 1, 0, 0), (3, 2, 0, 1), (4, 4, 0, 1),
    (5, -2, 1, 1), (6, -2, 2, 1),
])
def test_native_tile_transfer_failure_stops_execution(tile_callback, stage, status, reads, starts):
    pointer = ctypes.POINTER(ctypes.c_uint16)
    device = np.zeros(1024, dtype=np.uint16)
    result = np.empty_like(device)
    tile_callback.reset(device.ctypes.data_as(pointer), stage)
    assert tile_callback.invoke(1, 32, True, result.ctypes.data_as(pointer)) == status
    assert tile_callback.counter(0) == reads
    assert tile_callback.counter(2) == starts
    assert tile_callback.guards()


def test_resident_tile_launches_match_the_published_call_order():
    first = struct.pack("<3I", 0x00100093, 0x13, 0x73)
    second = struct.pack("<4I", 0x00200093, 0x13, 0x13, 0x73)
    images = [first, second]
    rows = [dict(path=f"tiles/{index}/program.bin", sha256=sha256(raw).hexdigest())
            for index, raw in enumerate(images)]
    calls = [(2, [0, 1] * 3), (4, [1, 0] * 3)]
    provider = _tile_residency(images, rows, calls, 16)
    residency = provider["imem_residency"]
    assert [residency["images"][image] for image, _ in residency["starts"]] == [
        rows[index]["sha256"] for _, order in calls for index in order]
    assert [call["context_index"] for call in provider["regions"]] == [2, 4]
    assert not _tile_residency(images, rows, [(2, [0] * 6)], 16)
