"""Check the physical ports for a two-panel contraction."""

from dataclasses import asdict
from pathlib import Path

import pytest
from xdsl.dialects import arith, builtin, math

from atlas_mlir_native.authored_application import (_MOVE, _TRANSFER, _TURN, _device_bytes, _driver, _held_ports,
                                                    _host_objects, _join_source, _layout, _native_object_flags,
                                                    _placed_source, _result_rows, _split_source, _standing_panels,
                                                    _tile_ports, _turn_source, _used_rows, _with_constant_tiles)
from atlas_mlir_native.tile_abi import TileABI
from atlas_mlir.deploy import Refusal
from atlas_mlir.deployment_link import PHASE_CALLS, phase_stack_usage
from atlas_mlir.exactness import check_model
from atlas_mlir.exactness.check_model import memory_windows, resident_arena
from atlas_mlir.exactness.model_runtime import active_dram_prefix, check_immutable_memory, constant_spans, output_ranges
from atlas_mlir.exactness.penguin_model import IMAGE_MAX_CYCLES
from atlas_mlir.image_graph import compile_host_region, native_host_binder
from atlas_mlir.toolchain import data_root
from atlas_mlir_native import launch_link
from atlas_mlir_native.authored_host import (_ARGUMENT, _places, _row_steps, compile_region, compile_static_host, constant_results,
                                             constant_values, joined_rows, keep_roundings, source_rows, static_host_ir,
                                             turned_rows, without_zero_rows)
from atlas_mlir_native.launch_link import Launch, only_launched, symbol
from collections import Counter
import ctypes
from hashlib import sha256
import json
from merlin.compiler.frontend import ir
from merlin.infra.processes import run
from merlin.runtime.abi import POINTER_LIST_ABI, Param, signature
from merlin.runtime.artifact import llvm_tool
from merlin.runtime.host_phase import compile_host, HostProfile, outline_host
from merlin.verification.reference import storage_dtype
import numpy as np
import re
import subprocess
from types import SimpleNamespace
from xdsl.utils.exceptions import VerifyException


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


def test_mixed_image_outputs_keep_the_full_bf16_tile_and_protect_fp8_padding():
    base = 0x90000000
    inputs = [dict(address=base, bytes=2048)]
    outputs = [dict(address=base + 2048, bytes=1024), dict(address=base + 4096, bytes=2048)]
    _, (plan,), *_ = _layout([], [], {}, {}, [bytes(4)], [(inputs, outputs)],
                             clock=1, workspace_bytes=64, calls=[], onchip=False)
    assert active_dram_prefix(plan, base, 8192) == 6144
    ranges = output_ranges(plan, base, 8192)
    assert ranges == ((2048, 3072), (4096, 6144))
    changed = bytearray(8192)
    changed[6143] = 1
    check_immutable_memory(bytes(8192), changed, ranges)
    changed[3072] = 1
    with pytest.raises(AssertionError, match="outside"):
        check_immutable_memory(bytes(8192), changed, ranges)
    for sizes in ([1024], [1024, 0], [1024, True], [1024, 8192]):
        with pytest.raises(AssertionError, match="footprint"):
            output_ranges(dict(plan, output_payload_bytes=sizes), base, 8192)
    # The window starts at the lowest port, which a looped image does not name first.
    behind = [dict(address=base + 2048, bytes=1024), dict(address=base, bytes=64)]
    placement, *_ = _layout([], [], {}, {}, [bytes(4)], [(behind, outputs[1:])],
                            clock=1, workspace_bytes=64, calls=[], onchip=False)
    assert placement["window"]["address"] == base
    # In a later image of the run it can also be an output.
    placement, *_ = _layout([], [], {}, {}, [bytes(4), bytes(4)], [(behind[:1], outputs[1:]), (behind[:1], inputs)],
                            clock=1, workspace_bytes=64, calls=[], onchip=False)
    assert placement["window"]["address"] == base
    packed = [dict(address=base + 4096, bytes=2048, source_rows=(("x", 0, 80, 32),))]
    placement, (plan,), *_ = _layout([], [], {}, {}, [bytes(4)], [(packed, outputs[:1])],
                                    clock=1, workspace_bytes=64, calls=[], onchip=False)
    assert placement["window"]["address"] == base and plan["packed_inputs"] == [0]


def test_fused_host_operations_round_each_bf16_result(tmp_path):
    source, output = tmp_path / "host.mlir", tmp_path / "canonical.mlir"
    source.write_text("""#id = affine_map<(d0) -> (d0)>
    func.func @forward(%a: tensor<4xbf16>, %b: tensor<4xbf16>, %c: tensor<4xbf16>) -> tensor<4xbf16> {
      %e = tensor.empty() : tensor<4xbf16>
      %r = linalg.generic {indexing_maps = [#id, #id, #id, #id], iterator_types = ["parallel"]}
          ins(%a, %b, %c : tensor<4xbf16>, tensor<4xbf16>, tensor<4xbf16>) outs(%e : tensor<4xbf16>) {
      ^bb0(%x: bf16, %y: bf16, %z: bf16, %o: bf16):
        %m = arith.mulf %x, %y : bf16
        %s = arith.addf %m, %z : bf16
        linalg.yield %s : bf16
      } -> tensor<4xbf16>
      return %r : tensor<4xbf16>
    }""")
    buffered, _ = static_host_ir(source, HostProfile.load(data_root()))
    run([llvm_tool("mlir-opt"), buffered, "--canonicalize", "-o", output], timeout=60, log=tmp_path / "opt.log")
    assert output.read_text().count("arith.truncf") == 2


def _verified_host_region(directory, inputs, body):
    """Compile an elementwise host region of BODY over INPUTS and return the IR that Merlin rewrote."""
    (directory / "rv64").mkdir()
    types = [f"tensor<4x{t}>" for t in inputs]
    (directory / "host.mlir").write_text(f"""#id = affine_map<(d0) -> (d0)>
    func.func @forward({", ".join(f"%a{i}: {t}" for i, t in enumerate(types))}) -> tensor<4xbf16> {{
      %e = tensor.empty() : tensor<4xbf16>
      %r = linalg.generic {{indexing_maps = [{", ".join(["#id"] * (len(types) + 1))}], iterator_types = ["parallel"]}}
          ins({", ".join(f"%a{i}" for i in range(len(types)))} : {", ".join(types)}) outs(%e : tensor<4xbf16>) {{
      ^bb0({", ".join(f"%x{i}: {t}" for i, t in enumerate(inputs))}, %o: bf16):
        {body}
        %p = math.exp %w : f32
        %t = arith.truncf %p : f32 to bf16
        linalg.yield %t : bf16
      }} -> tensor<4xbf16>
      return %r : tensor<4xbf16>
    }}""")
    compile_static_host(directory / "host.mlir", directory / "rv64", HostProfile.load(Path(__file__).parents[1]))
    return directory / "rv64/widened-math.mlir"


def test_a_bf16_sum_keeps_its_rounding_before_an_exponential(tmp_path):
    source, output = _verified_host_region(tmp_path, ["bf16", "bf16"], """%m = arith.mulf %x0, %x1 : bf16
        %s = arith.addf %m, %x0 : bf16
        %w = arith.extf %s : bf16 to f32"""), tmp_path / "canonical.mlir"
    run([llvm_tool("mlir-opt"), source, "--canonicalize", "-o", output], timeout=60, log=tmp_path / "opt.log")
    # One cast each for the product, the sum, the f64 exponential, and the result.
    assert output.read_text().count("arith.truncf") == 4


@pytest.mark.parametrize("body", ["""%n = "arith.trunci"(%x0) : (i32) -> i8
        %w = arith.sitofp %n : i8 to f32""", """%c = arith.constant 1 : index
        %n = tensor.extract %a0[%c] : tensor<4xi32>
        %w = arith.sitofp %n : i32 to f32"""], ids=["trunci", "extract"])
def test_a_default_property_stops_no_host_region(tmp_path, body):
    assert _verified_host_region(tmp_path, ["i32"], body).exists()


@pytest.mark.parametrize("cast, source, result", [
    ("trunci %x overflow<nsw>", "i32", "i8"), ("extf %x fastmath<nnan>", "bf16", "f32"),
    ("truncf %x fastmath<nnan,contract>", "f32", "bf16")])
def test_a_property_that_promises_more_stops_every_host_region(tmp_path, cast, source, result):
    region = tmp_path / "host.mlir"
    region.write_text(f"""func.func @forward(%a: tensor<4x{source}>) -> tensor<4x{result}> {{
      %e = tensor.empty() : tensor<4x{result}>
      %r = linalg.map ins(%a : tensor<4x{source}>) outs(%e : tensor<4x{result}>) (%x: {source}, %o: {result}) {{
        %n = arith.{cast} : {source} to {result}
        linalg.yield %n : {result}
      }}
      return %r : tensor<4x{result}>
    }}""")
    with pytest.raises(VerifyException, match="must have the default"):
        static_host_ir(region, HostProfile.load(data_root()))


def _converting(*casts, narrow="bf16"):
    """A host region that computes %n of NARROW from each i64 %x of its input."""
    return "\n".join(["#id = affine_map<(d0) -> (d0)>", f"func.func @forward(%a: tensor<8xi64>) -> tensor<8x{narrow}> {{",
                      f"  %e = tensor.empty() : tensor<8x{narrow}>",
                      "  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = [\"parallel\"]}",
                      f"      ins(%a : tensor<8xi64>) outs(%e : tensor<8x{narrow}>) {{", f"  ^bb0(%x: i64, %o: {narrow}):",
                      *casts, f"    linalg.yield %n : {narrow}", f"  }} -> tensor<8x{narrow}>",
                      f"  return %r : tensor<8x{narrow}>", "}"])


@pytest.mark.parametrize("convert, wide, narrow, value, word", [
    ("sitofp", "f32", "bf16", -(1 << 32) - (1 << 24) - 1, 0xcf80), ("sitofp", "f64", "f32", -(1 << 60) - (1 << 36) - 1, 0xdd800000),
    ("uitofp", "f32", "bf16", (1 << 63) + (1 << 55) + 1, 0x5f00), ("uitofp", "f64", "f32", (1 << 63) + (1 << 39) + 1, 0x5f000000)])
def test_a_converted_integer_keeps_both_roundings_without_a_call(tmp_path, convert, wide, narrow, value, word):
    """Each VALUE is one beyond the midpoint of two results, so one rounding gives the word after WORD.

    The board and the check of the linked graph each compile the region."""
    region = _converting(f"%w = arith.{convert} %x : i64 to {wide}", f"%n = arith.truncf %w : {wide} to {narrow}", narrow=narrow)
    record = compile_host_region(tmp_path, "host", region, set(), set(), False, 32, 120)
    assert phase_stack_usage(tmp_path / record["rv64_object"], "forward", admitted=PHASE_CALLS)[1] == set()
    here = HostProfile(expand_bf16=True, target_triple=subprocess.check_output(["cc", "-dumpmachine"], text=True).strip(),
                       object_flags=("-relocation-model=pic",), optimize_host_ir=True)
    (tmp_path / "board").mkdir()
    built = compile_host(tmp_path / "host/host.buffers.mlir", tmp_path / "board", 2, 120, profile=here, abi=POINTER_LIST_ABI)
    subprocess.run(["cc", "-shared", str(built), "-o", str(tmp_path / "host.so")], check=True)
    memory, offsets, pointer = np.zeros(16, np.uint64), np.array([0, 64], np.int64), ctypes.c_void_p
    memory[:8] = value % (1 << 64)
    ctypes.CDLL(str(tmp_path / "host.so")).forward(pointer(memory.ctypes.data), pointer(offsets.ctypes.data))
    words = np.dtype({"bf16": np.uint16, "f32": np.uint32}[narrow])
    assert memory[8:].view(words)[:8].tolist() == [word] * 8
    signature = ir.entry_function(ir.parse(region)).function_type
    checked, = native_host_binder(tmp_path, {"host_regions": {"host": record}})("host", signature)([memory[:8].tobytes()])
    assert np.frombuffer(checked, words).tolist() == [word] * 8


@pytest.mark.parametrize("helper, casts", [
    ("__truncsfbf2", ["%n = arith.sitofp %x : i64 to bf16"]),
    ("__truncdfbf2", ["%w = arith.sitofp %x : i64 to f64", "%n = arith.truncf %w : f64 to bf16"])])
def test_the_link_refuses_a_conversion_to_bf16_by_a_helper(tmp_path, helper, casts):
    """PyTorch rounds both through f32, and the second helper rounds once."""
    source, rv64 = tmp_path / "host.mlir", tmp_path / "rv64"
    rv64.mkdir()
    source.write_text(_converting(*casts))
    built, *_ = compile_static_host(source, rv64, HostProfile.load(Path(__file__).parents[1]))
    with pytest.raises(Refusal, match=f"unverified call to {helper}"):
        phase_stack_usage(built, "forward", admitted=PHASE_CALLS)


def test_a_converted_integer_changes_no_word_of_a_constant():
    region = """func.func @forward(%a: tensor<i64>) -> (f32, tensor<2xbf16>, tensor<2xbf16>) {
      %zeros = arith.constant dense<[0.0, -0.0]> : tensor<2xbf16>
      %nans = arith.constant dense<[0x7F81, 0xFFC1]> : tensor<2xbf16>
      %x = tensor.extract %a[] : tensor<i64>
      %n = arith.sitofp %x : i64 to f32
      return %n, %zeros, %nans : f32, tensor<2xbf16>, tensor<2xbf16>
    }"""
    result = keep_roundings(region)
    constants = [op.value.data.data for op in ir.parse(result).walk()
                 if op.name == "arith.constant" and isinstance(op.value, builtin.DenseIntOrFPElementsAttr)]
    assert result != region
    assert constants == [np.array(words, np.uint16).tobytes() for words in ([0, 0x8000], [0x7F81, 0xFFC1])]


def test_a_host_region_takes_one_pointer_list_and_records_it(tmp_path):
    source, directory = tmp_path / "host.mlir", tmp_path / "rv64"
    directory.mkdir()
    source.write_text("""func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
      return %b, %a : tensor<4xf32>, tensor<4xf32>
    }""")
    rv64, params, temporary = compile_static_host(source, directory, HostProfile.load(Path(__file__).parents[1]))
    assert (len(params), temporary) == (4, 0)
    assert "llvm.func @forward(%arg0: !llvm.ptr, %arg1: !llvm.ptr)" in (directory / "host.llvm.mlir").read_text()
    record = json.loads((directory / "compile.json").read_text())
    assert record["abi"] == POINTER_LIST_ABI
    # A region of an earlier build, with one C argument for each pointer, does not reach the driver.
    (directory / "compile.json").write_text(json.dumps(dict(record, abi="merlin.c")))
    with pytest.raises(ValueError, match=POINTER_LIST_ABI):
        _host_objects(directory, rv64, "atlas_phase_0", [], {})


def test_the_optimizer_makes_a_host_fill_one_admitted_call(tmp_path):
    source, directory = tmp_path / "host.mlir", tmp_path / "rv64"
    directory.mkdir()
    source.write_text("""func.func @forward(%a: tensor<64xf32>) -> tensor<64xf32> {
      %zero = arith.constant 0.0 : f32
      %e = tensor.empty() : tensor<64xf32>
      %r = linalg.fill ins(%zero : f32) outs(%e : tensor<64xf32>) -> tensor<64xf32>
      return %r : tensor<64xf32>
    }""")
    rv64, *_ = compile_static_host(source, directory, HostProfile.load(Path(__file__).parents[1]))
    assert json.loads((directory / "compile.json").read_text())["llvm_opt_pipeline"] == "default<O2>"
    assert phase_stack_usage(rv64, "forward", admitted=PHASE_CALLS)[1] == {"memset"}


def _library(directory, text, *flags):
    """Compile TEXT with the runtime's headers and sources in reach."""
    source, library = directory / "test.c", directory / "test.so"
    source.write_text(text)
    subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-Wno-unused-function", "-shared", "-fPIC", *flags, "-I",
                    str(data_root() / "runtime"), str(source), "-o", str(library)], check=True)
    return ctypes.CDLL(str(library))


def test_a_run_refuses_a_step_outside_the_measured_range(tmp_path):
    """The host checks every step where the input lies, before it calls the first phase."""
    steps = np.zeros(3, np.int64)
    deployment = {"inputs": [dict(address=steps.ctypes.data, bytes=24, last_step=99)], "max_polls": 1,
                  "outputs": [dict(address=0, bytes=0, id="", role="")],
                  "host_map": dict(imem_address=0, csr_address=0, imem_bytes=0)}
    header, source = _driver(deployment, dict(address=0, bytes=0), [steps.ctypes.data])
    text = header.replace("#pragma once", "").replace("capsule_combined.h", "atlas_host.c") + _TRANSFER % 2048 + """
static int calls;
static int merlin_forward(void *c, const void *const *in, void *const *out, void *w, size_t n) {
  (void)c; (void)in; (void)out; (void)w; (void)n;
  return ++calls, 0;
}
""" + source + """
int run(void) {
  static atlas_host host;
  driver.host = &host, calls = 0;
  int status = merlin_deployment_run();
  return status ? status - 100 * calls : calls;
}
"""
    run = _library(tmp_path, text).run
    for row, status in (([0, 1, 99], 1), ([0, 1, 100], -4), ([100, 1, 2], -4), ([0, -1, 2], -4), ([0, 2**40, 2], -4)):
        steps[:] = row
        assert run() == status, row


def test_a_panel_moves_at_any_size_and_offset(tmp_path):
    """The linked ELF and the model check of one window copy the halves directly. Other callbacks get them through a buffer."""
    library = _library(tmp_path, """#include "atlas_host.c"
""" + _TRANSFER % 8192 + """
static int calls;
static int put(void *c, uintptr_t at, const uint8_t *from, size_t n) { (void)c; memcpy((void *)at, from, n); return ++calls, 0; }
static int get(void *c, uintptr_t at, uint8_t *to, size_t n) { (void)c; memcpy(to, (const void *)at, n); return ++calls, 0; }
int run(uint8_t *port, uint8_t *tile, int write, unsigned rows, unsigned half, unsigned used, int direct) {
  atlas_authored_context ctx = {0, {put, get, 0}, 1};
  if (direct) ctx.io = (atlas_tile_memory_io){atlas_host_direct_memory_write, atlas_host_direct_memory_read, 0};
  calls = 0;
  return transfer(&ctx, (uintptr_t)port, tile, write, rows, half, used, 2 * half, 0, 0, 0) ? -1 : calls;
}
""")
    random, room = np.random.default_rng(0), 8192 + 1024
    memory = [np.zeros(room + 64, np.uint8) for _ in range(2)]
    memory = [a[-a.ctypes.data % 64:][:room] for a in memory]  # from the start of a cache line
    shapes = [(rows, 32) for rows in (1, 3, 4, 5, 16, 32, 33)] + [(32, half) for half in (1, 16, 31, 33, 64)]
    shapes += [(0, size) for size in (4, 48, 63, 64, 65, 255, 256, 257, 1024, 2048 + 48)]  # as they are, without halves
    offsets = [(at, at) for at in (0, 1, 8, 56, 63, 64, 65, 248, 255, 256, 257)] + [(0, 8), (8, 0), (0, 1), (1, 0), (64, 256)]
    for rows, half in shapes:
        size, whole = 2 * rows * half or half, rows or half
        for port_at, tile_at in offsets:
            for write, used in ((1, whole), (0, whole), (0, whole // 2)):
                for direct in (1, 0):
                    port, tile = memory
                    port[:], tile[:] = random.integers(0, 256, (2, room), np.uint8)
                    want_port, want_tile = port.copy(), tile.copy()
                    in_port, in_tile = want_port[port_at:][:size], want_tile[tile_at:][:size]
                    if rows:
                        in_port, in_tile = in_port.reshape(2, rows, half), in_tile.reshape(rows, 2, half).transpose(1, 0, 2)
                    if write:
                        in_port[:] = in_tile
                    else:  # A read may leave out the last rows, or bytes.
                        first = np.s_[:, :used] if rows else np.s_[:used]
                        in_tile[first] = in_port[first]
                    calls = library.run(ctypes.c_void_p(port.ctypes.data + port_at), ctypes.c_void_p(tile.ctypes.data + tile_at),
                                        write, rows, half, used, direct)
                    where = (rows, half, port_at, tile_at, write, used, direct)
                    assert calls == (0 if direct else 2 if rows > used else 1), where
                    assert np.array_equal(port, want_port) and np.array_equal(tile, want_tile), where


def test_two_fences_order_the_direct_copies_of_each_launch(tmp_path):
    """Two launches use the same ports, with host work between them.

    The device sees what was stored before the last fence, and the host sees the results from the first fence after the halt.
    A start takes effect late, and until then the status still shows the ECALL of the launch before.
    """
    halves = dict(bytes=2048, layout="bf16_column_halves")
    launch = _launch([halves, dict(bytes=2048, layout="row_major"), halves])
    plain, halved = (port["address"] for _, port in launch.outputs)
    library = _library(tmp_path, f"""#define _GNU_SOURCE
#include <sys/mman.h>
static void fence(void);
#define __sync_synchronize fence
#include "atlas_host.c"
{_TRANSFER % 2048}{_MOVE}{_placed_source("phase", launch, 32, (0, 0, 0), (0, 0))}
enum {{ BASE = {launch.inputs[0][1]["address"]}u, SIZE = 65536, PLAIN = {plain}u - BASE, HALVED = {halved}u - BASE }};
""" + """
static uint8_t seen[SIZE], result[2048];
static uint32_t retired;
static int fences, late, noticed;
static void fence(void) {
  ++fences;
  if (noticed) memcpy((uint8_t *)(uintptr_t)BASE + HALVED, result, 2048), memcpy((uint8_t *)(uintptr_t)BASE + PLAIN, result, 1024);
  noticed = 0;
  memcpy(seen, (void *)(uintptr_t)BASE, SIZE);
}
static uint32_t load(void *c, uintptr_t at) {
  (void)c;
  if (at == ATLAS_CSR_RETIRED) return retired;
  if (at != ATLAS_CSR_STATUS) return 0;
  if (late && !--late) {
    for (int i = 0; i < 2048; ++i) result[i] = seen[i] ^ seen[4096 + i] ^ seen[8192 + i];
    ++retired;
    noticed = 1;
  }
  return ATLAS_HALTED | ATLAS_ECALL << ATLAS_HALT_REASON_SHIFT;
}
static void store(void *c, uintptr_t at, uint32_t word) {
  (void)c;
  if (at == ATLAS_CSR_EXEC_CONTROL && word == 1) late = 3;
}
int run(const void *const *in, void *const *first, void *const *second) {
  void *at = mmap((void *)(uintptr_t)BASE, SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (at != (void *)(uintptr_t)BASE) return -100;
  static atlas_host host;
  atlas_authored_context ctx = {&host, {atlas_host_direct_memory_write, atlas_host_direct_memory_read, 0}, 10};
  if (atlas_host_init(&host, (atlas_host_map){1 << 20, 0, 1 << 16}, (atlas_host_mmio){load, store, 0}, (atlas_host_memory){1, 0, 0}))
    return -101;
  int status = phase(&ctx, in, first);
  static _Alignas(8) uint8_t work[2048];
  for (int i = 0; i < 2048; ++i) work[i] = ((const uint8_t *)first[1])[i] + 1;
  if (!status) status = phase(&ctx, (const void *const[]){work, in[1], in[2]}, second);
  munmap(at, SIZE);
  return status ? status : fences;
}
""")
    pointers = lambda arrays: (ctypes.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
    given = list(np.random.default_rng(0).integers(0, 256, (3, 2048), np.uint8))
    launches = [[np.zeros(1024, np.uint8), np.zeros(2048, np.uint8)] for _ in range(2)]
    fences = library.run(pointers(given), *map(pointers, launches))
    in_port = lambda tile: tile.reshape(32, 2, 32).transpose(1, 0, 2).ravel()
    for made, tile in zip(launches, (given[0], launches[0][1] + np.uint8(1)), strict=True):
        result = in_port(tile) ^ given[1] ^ in_port(given[2])
        assert np.array_equal(made[0], result[:1024]) and np.array_equal(in_port(made[1]), result)
    assert fences == 2 * len(launches)


def _launch(inputs):
    """A launch over INPUTS and three stored ports, of which the host reads the last and the first."""
    base = 0x90000000
    reads = [dict(address=base + 4096 * i, **port) for i, port in enumerate(inputs)]
    stored = [dict(address=base + 4096 * (len(inputs) + i), bytes=size, layout=layout) for i, (size, layout) in
              enumerate([(2048, "bf16_column_halves"), (1024, "row_major"), (1024, "row_major")])]
    return Launch(("image",), bytes(8), (dict(inputs=reads, outputs=stored),), tuple(enumerate(reads)),
                  ((0, stored[2]), (1, stored[0])))


_PORTS = [dict(bytes=1024, layout="row_major"), dict(bytes=2048, layout="bf16_column_halves"),
          dict(bytes=64, logical_bytes=4, layout="row_major"), dict(bytes=1024, layout="bf16_column_halves")]


@pytest.mark.parametrize("unread, fill", [((0, 0), False), ((256, 1540), False), ((256, 1540), True), ((1024, 2048), True)])
def test_a_launch_moves_each_operand_in_order_with_its_own_size(tmp_path, unread, fill):
    """The host leaves out the last bytes of a result, by whole rows of column halves. The check can fill them."""
    launch = _launch(_PORTS * 3)
    run = _library(tmp_path, "#define ATLAS_FILL_UNREAD 1\n" * fill + """#include "atlas_host.h"
#include <string.h>
""" + _TRANSFER % 2048 + _MOVE + _placed_source("phase", launch, 32, [0] * len(launch.inputs), unread) + """
static uint64_t (*trace)[3], (*begun)[3];
static uint8_t *bytes;
static int calls, refused, limit;
static int note(uint64_t kind, uintptr_t at, size_t n) {
  uint64_t row[3] = {kind, at, n};
  if (calls < limit) memcpy(trace[calls], row, sizeof row);
  return calls++ == refused;
}
static int put(void *c, uintptr_t at, const uint8_t *from, size_t n) { (void)c; if (calls < limit) memcpy(bytes + calls * 2048, from, n); return note(0, at, n); }
static int get(void *c, uintptr_t at, uint8_t *to, size_t n) { (void)c; if (calls < limit) memcpy(to, bytes + calls * 2048, n); return note(2, at, n); }
int atlas_host_direct_memory_write(void *c, uintptr_t at, const uint8_t *from, size_t n) { return put(c, at, from, n); }
int atlas_host_direct_memory_read(void *c, uintptr_t at, uint8_t *to, size_t n) { return get(c, at, to, n); }
uint64_t atlas_host_now(const atlas_host *h) { (void)h; return 0; }
atlas_host_result atlas_host_ensure_loaded(atlas_host *h, const uint32_t *w, size_t n) { (void)h; (void)w; (void)n; return ATLAS_HOST_OK; }
atlas_host_result atlas_host_start(atlas_host *h, const atlas_host_buffer *b, size_t n) {
  (void)h;
  for (size_t i = 0; i < n && i < (size_t)limit; ++i) {
    uint64_t row[3] = {b[i].address, b[i].size_bytes, b[i].access};
    memcpy(begun[i], row, sizeof row);
  }
  note(1, 0, n);
  return ATLAS_HOST_OK;
}
atlas_host_result atlas_host_wait(atlas_host *h, size_t n) { (void)h; (void)n; return ATLAS_HOST_OK; }
int run(const void *const *in, void *const *out, uint64_t (*rows)[3], uint64_t (*ports)[3], uint8_t *data, int size, int refuse, int *made) {
  static atlas_host host;
  atlas_authored_context ctx = {&host, {put, get, 0}, 1};
  trace = rows, begun = ports, bytes = data, calls = 0, limit = size, refused = refuse;
  int status = phase(&ctx, in, out);
  *made = calls;
  return status;
}
""").run
    pointers = lambda arrays: (ctypes.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
    halves = lambda a, size: a[:size].reshape(32, 2, -1).transpose(1, 0, 2).ravel()
    random = np.random.default_rng(0)
    given = [random.integers(0, 256, 2048, np.uint8) for _ in launch.inputs]
    made = [np.zeros(2048, np.uint8) for _ in launch.outputs]
    # The second result has 32 rows of two halves with 32 bytes each.
    first, rows = 1024 - unread[0], 32 - unread[1] // 64
    count = len(given) + 1 + (2 if rows == 32 else 3)
    trace, begun = np.zeros((count, 3), np.uint64), np.zeros((count, 3), np.uint64)
    data = random.integers(0, 256, (count, 2048), np.uint8)

    def call(refuse):
        calls = ctypes.c_int()
        status = run(pointers(given), pointers(made), *(a.ctypes.data_as(ctypes.c_void_p) for a in (trace, begun, data)),
                     count, refuse, ctypes.byref(calls))
        return status, calls.value

    assert call(-1) == (0, count)
    size = lambda port: port.get("logical_bytes", port["bytes"])
    row = lambda kind, port: [kind, port["address"], port["bytes"]]
    stored = launch.stored
    moves = [*(row(0, port) for _, port in launch.inputs), [1, 0, len(given) + 3], [2, stored[2]["address"], first],
             *([[2, stored[0]["address"], 2048]] if rows == 32 else [
                 [2, stored[0]["address"] + half, 32 * rows] for half in (0, 1024)])]
    assert trace.tolist() == moves
    read, written = 0, 1  # as atlas_host_access has them
    assert begun[:len(given) + 3].tolist() == [*([port["address"], port["bytes"], read] for _, port in launch.inputs),
                                              *([port["address"], port["bytes"], written] for port in stored)]
    for (_, port), tile, sent in zip(launch.inputs, given, data):
        n = size(port)
        assert np.array_equal(sent[:n], halves(tile, n) if port["layout"] == "bf16_column_halves" else tile[:n])
        # A constant in the arena has the bytes that this copy would have put into its port.
        assert _device_bytes(tile[:n], port, 32) == sent[:port["bytes"]].tobytes()
    left, table = 255 if fill else 0, made[1].reshape(32, 2, 32)
    results = data[len(given) + 1:]
    assert np.array_equal(made[0][:first], results[0][:first]) and not made[0][1024:].any()
    assert (made[0][first:1024] == left).all() and (table[rows:] == left).all()
    sent = results[1].reshape(2, 32, 32) if rows == 32 else results[1:3].reshape(2, 64, 32)
    assert np.array_equal(table[:rows], sent[:, :rows].transpose(1, 0, 2))
    for refuse in [*range(len(given)), *range(len(given) + 1, count)]:  # A refused move ends the launch, and no other follows it.
        trace[:] = 0
        assert call(refuse) == (-2, refuse + 1)
        assert trace.tolist() == moves[:refuse + 1] + [[0, 0, 0]] * (count - refuse - 1)


@pytest.mark.parametrize("cut", ["", "beside", "narrow", "halfwords", "repeated", "pieces"])
@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("layout, size", [("row_major", 1024), ("row_major", 2048), ("bf16_column_halves", 1024),
                                          ("bf16_column_halves", 2048)])
def test_a_launch_clears_the_rows_that_a_tile_leaves_out(tmp_path, layout, size, direct, cut):
    """A port holds what an earlier launch left there, and the tile's memory ends with its last live row.

    With CUT the rows stand in one tensor, those of all tiles beside each other, or the same ones for all in a tensor that is
    50 BF16 words wide, or one row there is every row of all tiles. Or a tile comes in pieces from two tensors, and only
    after the last one the port is cleared and sent. The host of the board traps on a word that is not aligned, and this one
    counts them.
    """
    base, used, row = 0x90000000, [1, 13, 24, 31, 32, 4], size // 32
    step = dict(beside=len(used) * row, narrow=100, halfwords=98).get(cut, 0)
    sources = [[(0, row * i if cut == "beside" else 0, step, n)] for i, n in enumerate(used)] if cut else None
    if cut == "pieces":  # The first rows of a tile come from tensor 0, one after them from any place in tensor 1, and the rest from 0.
        step = 2 * row
        sources = [[piece for piece in ((0, row * (i % 2), step, n // 2), (1, row * i + 2 * (i % 2), 0, min(n, 1)), (0, row, step, n - n // 2 - 1))
                    if piece[-1]] for i, n in enumerate(used)]
    ports = [dict(address=base + 2048 * i, bytes=size, layout=layout) for i in range(len(used))]
    launch = Launch(("image",), bytes(8), (dict(inputs=ports, outputs=[]),), tuple(enumerate(ports)), ())
    library = _library(tmp_path, """
#include "atlas_host.h"
#include <string.h>
""" + _TRANSFER % 2048 + _MOVE + _placed_source("phase", launch, 32, [row * (32 - n) for n in used], (), sources) + f"""
static uint8_t *memory;
int misaligned, sent;
void __ubsan_handle_type_mismatch_v1(void *what, void *at) {{ (void)what; (void)at; ++misaligned; }}
static int plain(void *c, uintptr_t at, const uint8_t *from, size_t n) {{ (void)c; ++sent; memcpy(memory + at - {base}u, from, n); return 0; }}
""" + """
int atlas_host_direct_memory_write(void *c, uintptr_t at, const uint8_t *from, size_t n) { (void)c; memcpy((void *)at, from, n); return 0; }
int atlas_host_direct_memory_read(void *c, uintptr_t at, uint8_t *to, size_t n) { (void)c; memcpy(to, (void *)at, n); return 0; }
uint64_t atlas_host_now(const atlas_host *h) { (void)h; return 0; }
atlas_host_result atlas_host_ensure_loaded(atlas_host *h, const uint32_t *w, size_t n) { (void)h; (void)w; (void)n; return ATLAS_HOST_OK; }
atlas_host_result atlas_host_start(atlas_host *h, const atlas_host_buffer *b, size_t n) { (void)h; (void)b; (void)n; return ATLAS_HOST_OK; }
atlas_host_result atlas_host_wait(atlas_host *h, size_t n) { (void)h; (void)n; return ATLAS_HOST_OK; }
int run(const void *const *in, uint8_t *data, int direct, int count, const atlas_operand *moves) {
  static atlas_host host;
  atlas_authored_context ctx = {&host, {direct ? atlas_host_direct_memory_write : plain, atlas_host_direct_memory_read, 0}, 1};
  memory = data;
  if (!direct) return phase(&ctx, in, 0);
  atlas_host_buffer ports[6];
  for (int i = 0; i < 6; ++i) ports[i].address = (uintptr_t)data + 2048 * i;
  return move(&ctx, ports, moves, count, (void *const *)in, 1);
}
""", "-fsanitize=alignment")
    halved = layout == "bf16_column_halves"
    random = np.random.default_rng(0)
    tiles = [random.integers(1, 256, (n, size // 32), np.uint8) for n in used]
    backing = np.full(len(used) * 2048 + 64, 0xA5, np.uint8)  # what another launch left
    data = backing[-backing.ctypes.data % 64:][:len(used) * 2048]
    held = tiles
    if cut:
        held = [random.integers(1, 256, (32, step) if step else (1, row), np.uint8), random.integers(1, 256, (1, 8 * row), np.uint8)]
        tiles = [np.concatenate([held[i].ravel()[first + step * k:][:row] for i, first, step, n in pieces for k in range(n)]).reshape(-1, row)
                 for pieces in sources]
    pointers = (ctypes.c_void_p * len(held))(*(t.ctypes.data for t in held))
    # The direct copies take the same table at the addresses that this process has.
    table = np.array([(i, 32, row // 2, rows, *place, not halved) if halved or cut else (i, 0, size, n * row, i, 0, row, 1)
                      for i, n in enumerate(used) for *place, rows in (sources[i] if cut else [(i, 0, row, n)])], np.uint32)
    text = _placed_source("phase", launch, 32, [row * (32 - n) for n in used], (), sources)
    assert f"reads[] = {{{', '.join('{' + ', '.join(map(str, move)) + '}' for move in table.tolist())}}}" in text
    assert library.run(pointers, data.ctypes.data_as(ctypes.c_void_p), int(direct), len(table), table.ctypes.data_as(ctypes.c_void_p)) == 0
    assert ctypes.c_int.in_dll(library, "misaligned").value == 0
    assert ctypes.c_int.in_dll(library, "sent").value == (0 if direct else len(used))
    for port, tile, n in zip(data.reshape(-1, 2048), tiles, used):
        whole = np.zeros((32, size // 32), np.uint8)
        whole[:n] = tile
        assert np.array_equal(port[:size], whole.reshape(32, 2, -1).transpose(1, 0, 2).ravel() if halved else whole.ravel())
        assert (port[size:] == 0xA5).all()


def test_a_tile_that_a_host_step_or_an_output_needs_is_not_only_launched():
    tile, names = "tensor<32x32xbf16>", ["once", "twice", "both", "host", "output", "returned", "unused"]
    block = ir.entry_function(ir.parse(f"""
func.func private @image({tile}, {tile}, {tile}) -> {tile}
func.func private @other({tile}) -> {tile}
func.func private @region({tile}, {tile}) -> {tile}
func.func @forward({", ".join(f"%{name}: {tile}" for name in names)}) -> ({tile}, {tile}, {tile}) {{
  %a = func.call @image(%once, %twice, %both) : ({tile}, {tile}, {tile}) -> {tile}
  %b = func.call @other(%twice) : ({tile}) -> {tile}
  %c = func.call @region(%both, %host) : ({tile}, {tile}) -> {tile}
  %d = func.call @other(%returned) : ({tile}) -> {tile}
  func.return %a, %output, %returned : {tile}, {tile}, {tile}
}}""")).body.block
    found = {name for name, value in zip(names, block.args, strict=True) if only_launched(value, {"image": 0, "other": 0})}
    assert found == {"once", "twice", "unused"}


def test_a_host_region_leaves_only_the_zero_rows_at_the_end_of_a_tile_to_its_launch():
    tile, live = "tensor<32x32xbf16>", "tensor<5x32xbf16>"
    names = ["live", "sliced", "read", "below", "spread", "narrow", "negative", "other"]
    text = f"""
func.func @forward(%rows: {live}, %part: tensor<5x9xbf16>, %old: {tile}) -> ({", ".join([tile] * len(names))}) {{
  %zero = arith.constant 0.0 : bf16
  %minus = arith.constant -0.0 : bf16
  %pad = tensor.splat %zero : tensor<32x96xbf16>
  %zeros = tensor.extract_slice %pad[0, 32] [32, 32] [1, 1] : tensor<32x96xbf16> to {tile}
  %plain = tensor.splat %zero : {tile}
  %signed = tensor.splat %minus : {tile}
  %live = tensor.insert_slice %rows into %plain[0, 0] [5, 32] [1, 1] : {live} into {tile}
  %sliced = tensor.insert_slice %rows into %zeros[0, 0] [5, 32] [1, 1] : {live} into {tile}
  %read = tensor.insert_slice %rows into %plain[0, 0] [5, 32] [1, 1] : {live} into {tile}
  %below = tensor.insert_slice %rows into %plain[1, 0] [5, 32] [1, 1] : {live} into {tile}
  %spread = tensor.insert_slice %rows into %plain[0, 0] [5, 32] [2, 1] : {live} into {tile}
  %narrow = tensor.insert_slice %part into %plain[0, 0] [5, 9] [1, 1] : tensor<5x9xbf16> into {tile}
  %negative = tensor.insert_slice %rows into %signed[0, 0] [5, 32] [1, 1] : {live} into {tile}
  %other = tensor.insert_slice %rows into %old[0, 0] [5, 32] [1, 1] : {live} into {tile}
  func.return {", ".join("%" + name for name in names)} : {", ".join([tile] * len(names))}
}}"""
    # The host reads one tile itself, so that one stays whole.
    board, rows = without_zero_rows(text, {i for i, name in enumerate(names) if name != "read"})
    assert dict(zip(names, rows, strict=True)) == dict.fromkeys(names, 32) | dict(live=5, sliced=5)
    assert [param.shape for param in signature(board) if param.output] == [(n, 32) for n in rows]


def test_the_panels_that_stand_in_a_tensor_and_the_copies_of_the_others_give_every_panel(tmp_path):
    """The tensor has 50 rows and 80 columns, so the last panels of a row are not whole and are copied."""
    record = Param("input", "bf16", (1, 50, 80))
    record = type("Record", (), dict(shape=record.shape, dtype="BF16", nbytes=record.nbytes))
    panels = [Param(f"t{i}", "bf16", (32, 32)) for i in range(6)]
    standing = _standing_panels(record, panels)
    assert standing == [(0, 160, 32), (64, 160, 32), None, (5120, 160, 18), (5184, 160, 18), None]
    kept = [i for i, place in enumerate(standing) if place is None]
    given = np.random.default_rng(0).integers(1, 256, (50, 160), np.uint8)
    whole = np.zeros((64, 192), np.uint8)
    whole[:50, :160] = given
    tiles = np.full((len(kept), 32, 64), 0xA5, np.uint8)
    library = _library(tmp_path, "#include <stdint.h>\n#include <string.h>\n"
                       + _split_source(record, panels, kept))
    pointers = (ctypes.c_void_p * len(kept))(*(tile.ctypes.data for tile in tiles))
    assert library.split_inputs(None, (ctypes.c_void_p * 1)(given.ctypes.data), pointers) == 0
    for i, place in enumerate(standing):
        tile = np.zeros((32, 64), np.uint8)
        if place:
            first, step, rows = place
            for row in range(rows):
                tile[row] = given.reshape(-1)[first + row * step:][:64]
        else:
            tile = tiles[kept.index(i)]
        assert np.array_equal(tile, whole[i // 3 * 32:][:32, i % 3 * 64:][:, :64])


def test_a_launch_reads_only_whole_rows_of_an_argument_with_zeros_after_them():
    tile, names = "tensor<32x32xbf16>", ["cut", "padded", "last", "single", "joined", "mixed", "strided", "narrow", "minus", "turned",
                                         "bytes", "exponent", "line", "read"]
    types = [dict(bytes="tensor<32x32xf8E4M3FN>", exponent="tensor<1x1xi32>", line="tensor<32xbf16>").get(name, tile) for name in names]
    text = f"""
func.func @forward(%unused: {tile}, %x: tensor<1x50x96xbf16>, %y: tensor<50x96xbf16>, %z: tensor<40x33xf8E4M3FN>, %e: tensor<1x4xi32>) -> ({", ".join(types)}) {{
  %zero = arith.constant 0.0 : bf16
  %negative = arith.constant -0.0 : bf16
  %flat = tensor.collapse_shape %x [[0, 1, 2]] : tensor<1x50x96xbf16> into tensor<4800xbf16>
  %rows = tensor.expand_shape %flat [[0, 1]] output_shape [50, 96] : tensor<4800xbf16> into tensor<50x96xbf16>
  %zeros = tensor.splat %zero : tensor<64x96xbf16>
  %signed = tensor.splat %negative : tensor<64x96xbf16>
  %all = tensor.insert_slice %rows into %zeros[0, 0] [50, 96] [1, 1] : tensor<50x96xbf16> into tensor<64x96xbf16>
  %odd = tensor.insert_slice %rows into %signed[0, 0] [50, 96] [1, 1] : tensor<50x96xbf16> into tensor<64x96xbf16>
  %cut = tensor.extract_slice %rows[0, 32] [32, 32] [1, 1] : tensor<50x96xbf16> to {tile}
  %padded = tensor.extract_slice %all[32, 64] [32, 32] [1, 1] : tensor<64x96xbf16> to {tile}
  %blank = tensor.splat %zero : {tile}
  %end = tensor.extract_slice %y[49, 64] [1, 32] [1, 1] : tensor<50x96xbf16> to tensor<1x32xbf16>
  %last = tensor.insert_slice %end into %blank[0, 0] [1, 32] [1, 1] : tensor<1x32xbf16> into {tile}
  %single = tensor.insert_slice %end into %blank[3, 0] [1, 32] [1, 1] : tensor<1x32xbf16> into {tile}
  %other = tensor.extract_slice %y[0, 0] [1, 32] [1, 1] : tensor<50x96xbf16> to tensor<1x32xbf16>
  %joined = tensor.insert_slice %other into %cut[1, 0] [1, 32] [1, 1] : tensor<1x32xbf16> into {tile}
  %start = tensor.extract_slice %rows[0, 0] [32, 32] [1, 1] : tensor<50x96xbf16> to {tile}
  %mixed = tensor.insert_slice %other into %start[0, 0] [1, 32] [1, 1] : tensor<1x32xbf16> into {tile}
  %strided = tensor.extract_slice %rows[0, 0] [32, 32] [1, 2] : tensor<50x96xbf16> to {tile}
  %few = tensor.extract_slice %y[0, 0] [32, 9] [1, 1] : tensor<50x96xbf16> to tensor<32x9xbf16>
  %narrow = tensor.insert_slice %few into %blank[0, 0] [32, 9] [1, 1] : tensor<32x9xbf16> into {tile}
  %minus = tensor.extract_slice %odd[32, 64] [32, 32] [1, 1] : tensor<64x96xbf16> to {tile}
  %empty = tensor.empty() : {tile}
  %turned = linalg.transpose ins(%cut : {tile}) outs(%empty : {tile}) permutation = [1, 0]
  %bytes = tensor.extract_slice %z[1, 1] [32, 32] [1, 1] : tensor<40x33xf8E4M3FN> to tensor<32x32xf8E4M3FN>
  %exponent = tensor.extract_slice %e[0, 1] [1, 1] [1, 1] : tensor<1x4xi32> to tensor<1x1xi32>
  %line = tensor.extract_slice %flat[96] [32] [1] : tensor<4800xbf16> to tensor<32xbf16>
  func.return {", ".join("%" + ("cut" if name == "read" else name) for name in names)} : {", ".join(types)}
}}"""
    # The row of %y in the mixed tile has the same place in its tensor as the row of %x that it covers.
    found = dict(zip(names, source_rows(text, set(range(len(names) - 1)), 32), strict=True))
    assert {name: source for name, source in found.items() if source} == dict(
        cut=[(1, 64, 192, 32)], padded=[(1, 32 * 192 + 128, 192, 18)], last=[(2, 49 * 192 + 128, 64, 1)], bytes=[(3, 34, 33, 32)],
        mixed=[(2, 0, 64, 1), (1, 192, 192, 31)], joined=[(1, 64, 64, 1), (2, 0, 64, 1), (1, 64 + 2 * 192, 192, 30)])


def test_a_launch_reads_a_repeated_tile_from_the_argument_only_if_its_rows_stand_there():
    tile = "tensor<32x32xbf16>"

    def repeat(name, source, into, maps, body="linalg.yield %e : bf16", more=""):
        rank = into.count("x")
        dims = ", ".join(f"d{i}" for i in range(rank))
        maps = ", ".join(f"affine_map<({dims}) -> ({m})>" for m in maps)
        kinds = ", ".join(['"parallel"'] * rank)
        return f"""
  %{name}_to = tensor.empty() : tensor<{into}>
  %{name} = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{kinds}]}} ins({source}) outs(%{name}_to : tensor<{into}>) {{
  ^bb0(%e: bf16, {more}%o: bf16):
    {body}
  }} -> tensor<{into}>"""

    def edge(name, source, rows, columns):
        return f"""
  %{name}_all = tensor.insert_slice %{source} into %zeros[0, 0] [{rows}, {columns}] [1, 1] : tensor<{rows}x{columns}xbf16> into tensor<64x96xbf16>
  %{name} = tensor.extract_slice %{name}_all[32, 64] [32, 32] [1, 1] : tensor<64x96xbf16> to {tile}"""

    line, flat = "%line : tensor<96xbf16>", ("d1", "d0, d1")
    steps = [
        repeat("lines", line, "50x96xbf16", flat),
        f"\n  %row = tensor.extract_slice %lines[7, 32] [32, 32] [1, 1] : tensor<50x96xbf16> to {tile}",
        edge("edge", "lines", 50, 96),
        repeat("fewer", "%short : tensor<90xbf16>", "50x90xbf16", flat), edge("narrow", "fewer", 50, 90),
        repeat("heads", "%mask : tensor<1x1x64x64xbf16>", "1x4x64x64xbf16", ("d0, 0, d2, d3", "d0, d1, d2, d3")),
        f"\n  %head = tensor.extract_slice %heads[0, 3, 32, 32] [1, 1, 32, 32] [1, 1, 1, 1] : tensor<1x4x64x64xbf16> to {tile}",
        repeat("column", "%side : tensor<32xbf16>", "32x32xbf16", ("d0", "d0, d1")),
        repeat("scalar", "%one : tensor<bf16>", "32x32xbf16", ("", "d0, d1")),
        repeat("turned", f"%square : {tile}", "32x32xbf16", ("d1, d0", "d0, d1")),
        repeat("placed", f"%square : {tile}", "32x32xbf16", ("d0, d1", "d1, d0")),
        repeat("doubled", f"%square : {tile}", "32x32xbf16", ("d0, d1", "d0, d1"),
               "%s = arith.addf %e, %e : bf16\n    linalg.yield %s : bf16"),
        repeat("second", f"%square, %other : {tile}, {tile}", "32x32xbf16", ("d0, d1", "d0, d1", "d0, d1"),
               "linalg.yield %f : bf16", "%f: bf16, "),
    ]
    names = ["row", "edge", "narrow", "head", "column", "scalar", "turned", "placed", "doubled", "second"]
    text = f"""
func.func @forward(%line: tensor<96xbf16>, %short: tensor<90xbf16>, %mask: tensor<1x1x64x64xbf16>, %side: tensor<32xbf16>, %one: tensor<bf16>, %square: {tile}, %other: {tile}) -> ({", ".join([tile] * len(names))}) {{
  %zero = arith.constant 0.0 : bf16
  %zeros = tensor.splat %zero : tensor<64x96xbf16>{"".join(steps)}
  func.return {", ".join("%" + name for name in names)} : {", ".join([tile] * len(names))}
}}"""
    found = dict(zip(names, source_rows(text, set(range(len(names))), 32), strict=True))
    # The rows of the edge tile after the 18 live ones are left to the launch, and a tile with zeros beside its lanes is made.
    assert {name: source for name, source in found.items() if source} == dict(
        row=[(0, 64, 0, 32)], edge=[(0, 128, 0, 18)], head=[(2, 32 * 128 + 64, 128, 32)])


def test_a_launch_reads_a_tile_of_a_join_from_each_tensor_that_has_its_rows():
    """The host makes a tile whose pieces are not whole rows, or not all moves."""
    tile, names = "tensor<32x32xbf16>", ["old", "two", "three", "end", "shifted", "beside", "computed", "bytes"]
    types = [dict(bytes="tensor<32x32xf8E4M3FN>").get(name, tile) for name in names]
    text = f"""
func.func @forward(%x: tensor<40x64xbf16>, %y: {tile}, %z: tensor<4x64xbf16>, %w: tensor<20x33xbf16>, %b: tensor<30x64xf8E4M3FN>, %c: tensor<8x64xf8E4M3FN>) -> ({", ".join(types)}) {{
  %zero = arith.constant 0.0 : bf16
  %blank = tensor.splat %zero : tensor<96x32xbf16>
  %left = tensor.extract_slice %x[0, 32] [40, 32] [1, 1] : tensor<40x64xbf16> to tensor<40x32xbf16>
  %few = tensor.extract_slice %z[0, 0] [4, 32] [1, 1] : tensor<4x64xbf16> to tensor<4x32xbf16>
  %some = tensor.extract_slice %y[0, 0] [22, 32] [1, 1] : {tile} to tensor<22x32xbf16>
  %join = tensor.concat dim(0) %left, %few, %some : (tensor<40x32xbf16>, tensor<4x32xbf16>, tensor<22x32xbf16>) -> tensor<66x32xbf16>
  %all = tensor.insert_slice %join into %blank[0, 0] [66, 32] [1, 1] : tensor<66x32xbf16> into tensor<96x32xbf16>
  %old = tensor.extract_slice %all[0, 0] [32, 32] [1, 1] : tensor<96x32xbf16> to {tile}
  %three = tensor.extract_slice %all[32, 0] [32, 32] [1, 1] : tensor<96x32xbf16> to {tile}
  %end = tensor.extract_slice %all[64, 0] [32, 32] [1, 1] : tensor<96x32xbf16> to {tile}
  %half = tensor.extract_slice %y[16, 0] [16, 32] [1, 1] : {tile} to tensor<16x32xbf16>
  %other = tensor.extract_slice %x[1, 0] [16, 32] [1, 1] : tensor<40x64xbf16> to tensor<16x32xbf16>
  %two = tensor.concat dim(0) %half, %other : (tensor<16x32xbf16>, tensor<16x32xbf16>) -> {tile}
  %odd = tensor.extract_slice %w[0, 1] [16, 32] [1, 1] : tensor<20x33xbf16> to tensor<16x32xbf16>
  %shifted = tensor.concat dim(0) %half, %odd : (tensor<16x32xbf16>, tensor<16x32xbf16>) -> {tile}
  %lanes = tensor.extract_slice %y[0, 0] [32, 16] [1, 1] : {tile} to tensor<32x16xbf16>
  %others = tensor.extract_slice %x[0, 0] [32, 16] [1, 1] : tensor<40x64xbf16> to tensor<32x16xbf16>
  %beside = tensor.concat dim(1) %lanes, %others : (tensor<32x16xbf16>, tensor<32x16xbf16>) -> {tile}
  %empty = tensor.empty() : tensor<16x32xbf16>
  %sum = linalg.add ins(%half, %other : tensor<16x32xbf16>, tensor<16x32xbf16>) outs(%empty : tensor<16x32xbf16>) -> tensor<16x32xbf16>
  %computed = tensor.concat dim(0) %half, %sum : (tensor<16x32xbf16>, tensor<16x32xbf16>) -> {tile}
  %codes = tensor.extract_slice %b[0, 32] [30, 32] [1, 1] : tensor<30x64xf8E4M3FN> to tensor<30x32xf8E4M3FN>
  %more = tensor.extract_slice %c[6, 0] [2, 32] [1, 1] : tensor<8x64xf8E4M3FN> to tensor<2x32xf8E4M3FN>
  %bytes = tensor.concat dim(0) %codes, %more : (tensor<30x32xf8E4M3FN>, tensor<2x32xf8E4M3FN>) -> tensor<32x32xf8E4M3FN>
  func.return {", ".join("%" + name for name in names)} : {", ".join(types)}
}}"""
    found = dict(zip(names, source_rows(text, set(range(len(names))), 32), strict=True))
    assert {name: pieces for name, pieces in found.items() if pieces} == dict(
        old=[(0, 64, 128, 32)], two=[(1, 16 * 64, 64, 16), (0, 128, 128, 16)],
        three=[(0, 32 * 128 + 64, 128, 8), (2, 0, 128, 4), (1, 0, 64, 20)], end=[(1, 20 * 64, 64, 2)],
        shifted=[(1, 16 * 64, 64, 16), (3, 2, 66, 16)], bytes=[(4, 32, 64, 30), (5, 6 * 64, 64, 2)])


def test_the_rows_of_a_tile_are_steps_only_if_every_word_after_them_is_zero():
    places = np.full((4, 8), -1)
    places[:2] = (1 << _ARGUMENT) + 5 + 20 * np.arange(2)[:, None] + np.arange(8)
    assert _row_steps(places, 2) == (1, 10, 40, 2)
    late, gap, back, other = places.copy(), places.copy(), places[[1, 0, 2, 3]], places.copy()
    late[3, 7], gap[1, 4] = 0, -1
    other[1] += 1 << _ARGUMENT
    assert [_row_steps(tile, 2) for tile in (late, gap, back, other, np.full((4, 8), -1))] == [None] * 5


def test_a_region_that_only_joins_tiles_tells_where_their_rows_go(tmp_path):
    tile = "tensor<32x32xbf16>"

    def region(result, body, shape="1x40x64"):
        return f"""
func.func @forward(%a: {tile}, %b: {tile}, %c: {tile}, %d: {tile}) -> tensor<{shape}xbf16> {{
  %top = tensor.concat dim(1) %a, %b : ({tile}, {tile}) -> tensor<32x64xbf16>
  %empty = tensor.empty() : tensor<32x64xbf16>
  %half = tensor.insert_slice %c into %empty[0, 0] [32, 32] [1, 1] : {tile} into tensor<32x64xbf16>
  %low = tensor.insert_slice %d into %half[0, 32] [32, 32] [1, 1] : {tile} into tensor<32x64xbf16>
  %all = tensor.concat dim(0) %top, %low : (tensor<32x64xbf16>, tensor<32x64xbf16>) -> tensor<64x64xbf16>
{body}
  func.return {result} : tensor<{shape}xbf16>
}}"""

    cut = "  %cut = tensor.extract_slice %all[0, 0] [40, 64] [1, 1] : tensor<64x64xbf16> to tensor<40x64xbf16>\n"
    view = "  %out = tensor.expand_shape %{} [[0, 1], [2]] output_shape [1, 40, 64] : tensor<40x64xbf16> into tensor<1x40x64xbf16>"
    assert joined_rows(region("%out", cut + view.format("cut"))) == [
        (0, 128, 32, 64), (64, 128, 32, 64), (32 * 128, 128, 8, 64), (32 * 128 + 64, 128, 8, 64)]
    # Merlin returns a reshaped join in the memory of the result, and its parser does not know this operation.
    text = region("%out", cut + view.format("cut"))
    block = ir.entry_function(ir.parse(text)).body.block
    *steps, last = block.ops
    outlined = outline_host(block.args, last.operands, steps, join_in_place=True)
    assert "bufferization.materialize_in_destination" in outlined and joined_rows(outlined) == joined_rows(text)
    _, _, temporary = compile_region(tmp_path / "region", block.args, last.operands, steps, HostProfile.load(Path(__file__).parents[1]))
    assert not temporary  # The host writes each tile straight into the result.
    # Its other form writes into a buffer and returns nothing.
    into = ("  %m = \"memref.alloc\"() : () -> memref<40x64xbf16>\n"
            "  \"bufferization.materialize_in_destination\"(%cut, %m) : (tensor<40x64xbf16>, memref<40x64xbf16>) -> ()\n")
    assert joined_rows(region("%out", cut + into + view.format("cut"))) == joined_rows(text)
    narrow = "  %out = tensor.extract_slice %all[0, 0] [64, 40] [1, 1] : tensor<64x64xbf16> to tensor<64x40xbf16>"
    assert joined_rows(region("%out", narrow, "64x40")) == [(0, 80, 32, 64), (64, 80, 32, 16), (2560, 80, 32, 64), (2624, 80, 32, 16)]
    late = "  %out = tensor.extract_slice %all[8, 0] [40, 64] [1, 1] : tensor<64x64xbf16> to tensor<40x64xbf16>"
    turned = ("  %e = tensor.empty() : tensor<64x64xbf16>\n"
              "  %out = linalg.transpose ins(%all : tensor<64x64xbf16>) outs(%e : tensor<64x64xbf16>) permutation = [1, 0]")
    twice = "  %out = tensor.concat dim(0) %top, %top : (tensor<32x64xbf16>, tensor<32x64xbf16>) -> tensor<64x64xbf16>"
    padded = ("  %zero = arith.constant 0.0 : bf16\n  %zeros = tensor.splat %zero : tensor<65x64xbf16>\n"
              "  %out = tensor.insert_slice %all into %zeros[0, 0] [64, 64] [1, 1] : tensor<64x64xbf16> into tensor<65x64xbf16>")
    for body, shape in ((late, "40x64"), (turned, "64x64"), (twice, "64x64"), (padded, "65x64")):
        assert joined_rows(region("%out", body, shape)) is None
    assert joined_rows(region("%top", "", "32x64")) is None  # Two tiles are not in it.
    more = region("%all", "", "64x64").replace("-> tensor<64x64xbf16> {", f"-> (tensor<64x64xbf16>, {tile}) {{")
    assert joined_rows(more.replace("return %all : tensor<64x64xbf16>", f"return %all, %a : tensor<64x64xbf16>, {tile}")) is None


def test_a_tile_of_constants_has_the_words_that_the_host_would_write():
    row, tile = "tensor<1x4xbf16>", "tensor<2x4xbf16>"
    region = f"""
func.func @forward(%a: {tile}, %x: {tile}, %b: tensor<4x2xbf16>) -> ({tile}, {tile}, {tile}, {tile}, {tile}) {{
  %inf = arith.constant 0x7F80 : bf16
  %minus = arith.constant -0.0 : bf16
  %masked = tensor.splat %inf : {tile}
  %signed = tensor.splat %minus : {tile}
  %cut = tensor.extract_slice %a[1, 1] [1, 3] [1, 1] : {tile} to tensor<1x3xbf16>
  %mixed = tensor.insert_slice %cut into %masked[0, 0] [1, 3] [1, 1] : tensor<1x3xbf16> into {tile}
  %turned = linalg.transpose ins(%b : tensor<4x2xbf16>) outs(%signed : {tile}) permutation = [1, 0]
  %live = tensor.extract_slice %x[0, 0] [1, 4] [1, 1] : {tile} to {row}
  %other = tensor.insert_slice %live into %signed[1, 0] [1, 4] [1, 1] : {row} into {tile}
  func.return %mixed, %signed, %turned, %other, %a : {tile}, {tile}, {tile}, {tile}, {tile}
}}"""
    # The fourth tile has a row of an input, and the host reads the fifth.
    found = constant_results(region, {0, 1, 2, 3}, {0, 2})
    assert list(found) == [0, 1, 2]
    dtype = np.dtype(storage_dtype("bf16"))
    a, x, b = (np.arange(at, at + 8, dtype=np.uint16).view(dtype).reshape(shape) for at, shape in ((16, (2, 4)), (32, (2, 4)), (48, (4, 2))))
    words = [constant_values(places, [a, x, b], dtype).view(np.uint16).tolist() for places in found.values()]
    assert words == [[[21, 22, 23, 0x7F80], [0x7F80] * 4], [[0x8000] * 4] * 2, [[48, 50, 52, 54], [49, 51, 53, 55]]]


def test_a_tile_with_a_word_of_an_input_is_never_a_constant(tmp_path):
    tile = "tensor<2x2xi32>"
    (tmp_path / "host").mkdir()
    (tmp_path / "host/host.mlir").write_text(f"""
func.func @forward(%a: {tile}, %b: {tile}) -> ({tile}, {tile}) {{
  %row = tensor.extract_slice %b[0, 0] [1, 2] [1, 1] : {tile} to tensor<1x2xi32>
  %both = tensor.insert_slice %row into %a[1, 0] [1, 2] [1, 1] : tensor<1x2xi32> into {tile}
  func.return %both, %both : {tile}, {tile}
}}""")

    def entry():
        return ir.entry_function(ir.parse(f"""
func.func private @host({tile}, {tile}) -> ({tile}, {tile})
func.func private @image({tile}, {tile}) -> {tile}
func.func @forward(%a: {tile}, %b: {tile}) -> {tile} {{
  %0:2 = func.call @host(%a, %b) : ({tile}, {tile}) -> ({tile}, {tile})
  %1 = func.call @image(%0#0, %0#1) : ({tile}, {tile}) -> {tile}
  func.return %1 : {tile}
}}""")).body.block

    values, regions = [np.arange(at, at + 4, dtype=np.int32).reshape(2, 2) for at in (0, 4)], {"host": {"constant_results": [0, 1]}}
    rows = [dict(name="a", kind="parameter"), dict(name="b", kind="buffer")]
    block = entry()
    named, arrays, results = _with_constant_tiles(block, tmp_path / "linked.mlir", regions, rows, values)
    # The two equal tiles are one argument, and the image reads it twice.
    assert [row["name"] for row in named] == ["a", "b", "constant_tile_0"] and arrays[2].tolist() == [[0, 1], [4, 5]]
    assert results == {("host", number): arrays[2].tobytes() for number in (0, 1)}
    assert [list(op.operands) for op in block.ops][1] == [block.args[2]] * 2
    rows[1]["kind"] = "input"
    with pytest.raises(ValueError, match="host has a tile that is recorded as constant and depends on an input"):
        _with_constant_tiles(entry(), tmp_path / "linked.mlir", regions, rows, values)


def test_a_chain_of_inserts_keeps_one_array_and_changes_no_join_that_is_read_again():
    row, all_ = "tensor<1x4xbf16>", "tensor<4x4xbf16>"
    steps = "\n".join(f"  %{i + 1} = tensor.insert_slice %r{i} into %{i}[{i}, 0] [1, 4] [1, 1] : {row} into {all_}" for i in range(4))
    block = ir.entry_function(ir.parse(f"""
func.func @forward({", ".join(f"%r{i}: {row}" for i in range(4))}) -> ({all_}, {all_}) {{
  %0 = tensor.empty() : {all_}
{steps}
  %again = tensor.insert_slice %r0 into %2[3, 0] [1, 4] [1, 1] : {row} into {all_}
  func.return %4, %again : {all_}, {all_}
}}""")).body.block
    places, values = _places(block), [op.results[0] for op in block.ops if op.results]
    # Two steps read the second join, so it stays. The third one goes on in the array of the last one.
    assert [value in places for value in values] == [True, False, True, False, True, True]
    rows = [place[:, 0] >> 40 for place in (places[values[k]] for k in (2, 4, 5))]
    assert np.array_equal(rows, [[0, 1, -1, -1], [0, 1, 2, 3], [0, 1, -1, 0]])


def test_the_output_is_joined_from_the_ports(tmp_path):
    """Each place holds other bytes, so that the join shows where it reads. One tile has no port, one has rank 3, and two are
    not whole, of which one is narrower than half a row. The last one has rows of 33 bytes."""
    base, random = 0x90000000, np.random.default_rng(0)
    halves, row_major = (dict(layout=layout) for layout in ("bf16_column_halves", "row_major"))
    ports = [dict(halves, address=base), dict(row_major, address=base + 2048), None, dict(halves, address=base + 4096),
             dict(row_major, address=base + 6144), dict(halves, address=base + 8192)]
    kinds = [(port, Param("", "bf16", (1, 32, 32) if port is ports[3] else (32, 32))) for port in ports] + [(None, Param("", "f8E4M3FN", (2, 33)))]
    step = 2 * 64 + 40  # two whole tiles beside one with 20 of 32 columns in 32 rows, and with 10 in the 13 rows below
    parts = [(top * step + left, step, rows, cols) for top, rows, end in ((0, 32, 40), (32, 13, 20))
             for left, cols in ((0, 64), (64, 64), (128, end))] + [(45 * step, step, 2, 33)]
    library = _library(tmp_path, f"""#define _GNU_SOURCE
#include <sys/mman.h>
#include "atlas_host.c"
{_TRANSFER % 2048}{_join_source(kinds, parts)}
int run(const uint8_t *ports, void *const *list) {{
  void *at = mmap((void *){base}ul, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (at != (void *){base}ul) return -1;
  memcpy(at, ports, 16384);
  join_outputs(0, list);
  munmap(at, 16384);
  return 0;
}}
""")
    ports = random.integers(0, 256, 16384, np.uint8)
    tiles = [random.integers(0, 256, (rows, 64 if rows == 32 else 33), np.uint8) for rows in (32,) * 6 + (2,)]
    out = np.full(47 * step + 64, 0xA5, np.uint8)
    pointers = (ctypes.c_void_p * 8)(*(tile.ctypes.data for tile in tiles), out.ctypes.data)
    assert library.run(ports.ctypes.data_as(ctypes.c_void_p), pointers) == 0
    grid = out[:47 * step].reshape(47, step)
    for (port, _), tile, (first, _, rows, cols) in zip(kinds, tiles, parts, strict=True):
        if port:
            tile = ports[port["address"] - base:][:2048]
            tile = tile.reshape(2, 32, 32).transpose(1, 0, 2).reshape(32, 64) if port["layout"] == "bf16_column_halves" else tile.reshape(32, 64)
        assert np.array_equal(grid[first // step:][:rows, first % step:][:, :cols], tile[:rows, :cols])
    assert (out[47 * step:] == 0xA5).all() and (grid[32:45, 148:] == 0xA5).all() and (grid[45:, 33:] == 0xA5).all()


def _planes(permutation=(4, 2, 0, 3, 1), first="%in0"):
    """Planes of 3 by 5 pixels in 40 channels from a grid of 2 by 2 places. The 6 rows of a tile are pixels in 2 lines of 3,
    two apart, and each place has a tile of 32 channels and one of which 8 are kept. The crop leaves out 9 pixels."""
    tile, sizes = "tensor<6x32xbf16>", (2, 2, 2, 3, 40)
    turned = "x".join(str(sizes[axis]) for axis in permutation)
    rows = "\n".join(f"""  %pair{n} = tensor.concat dim(1) {first if n == 0 else f"%in{2 * n}"}, %in{2 * n + 1} : ({tile}, {tile}) -> tensor<6x64xbf16>
  %cut{n} = tensor.extract_slice %pair{n}[0, 0] [6, 40] [1, 1] : tensor<6x64xbf16> to tensor<6x40xbf16>""" for n in range(4))
    return f"""
func.func @forward({", ".join(f"%in{n}: {tile}" for n in range(8))}) -> tensor<1x40x3x5xbf16> {{
{rows}
  %all = tensor.concat dim(0) %cut0, %cut1, %cut2, %cut3 : ({", ".join(["tensor<6x40xbf16>"] * 4)}) -> tensor<24x40xbf16>
  %grid = tensor.expand_shape %all [[0, 1, 2, 3], [4]] output_shape [2, 2, 2, 3, 40] : tensor<24x40xbf16> into tensor<2x2x2x3x40xbf16>
  %empty = tensor.empty() : tensor<{turned}xbf16>
  %turned = linalg.transpose ins(%grid : tensor<2x2x2x3x40xbf16>) outs(%empty : tensor<{turned}xbf16>) permutation = {list(permutation)}
  %flat = tensor.collapse_shape %turned [[0, 1, 2, 3, 4]] : tensor<{turned}xbf16> into tensor<960xbf16>
  %whole = tensor.expand_shape %flat [[0, 1, 2, 3]] output_shape [1, 40, 4, 6] : tensor<960xbf16> into tensor<1x40x4x6xbf16>
  %out = tensor.extract_slice %whole[0, 0, 0, 0] [1, 40, 3, 5] [1, 1, 1, 1] : tensor<1x40x4x6xbf16> to tensor<1x40x3x5xbf16>
  func.return %out : tensor<1x40x3x5xbf16>
}}"""


def test_a_region_that_turns_tiles_into_planes_tells_where_their_columns_go():
    size, runs = turned_rows(_planes())
    # (tile, first row, rows, first place) in the order of the places, with a step of two pixels.
    first = [(0, 0, 3, 0), (2, 0, 2, 1), (4, 0, 3, 5), (6, 0, 2, 6), (0, 3, 3, 10), (2, 3, 2, 11)]
    assert size == 15 and runs == [[tile + side, row, rows, plane, columns, place, 2]
                                   for side, plane, columns in ((0, 0, 32), (1, 32, 8)) for tile, row, rows, place in first]
    assert joined_rows(_planes()) is None
    # A wider tile whose last columns are cut off, a result of two dimensions, and one plane that is left over.
    wide = _planes(first="%cut").replace("%in0: tensor<6x32xbf16>", "%in0: tensor<6x64xbf16>").replace("  %pair0", """\
  %cut = tensor.extract_slice %in0[0, 0] [6, 32] [1, 1] : tensor<6x64xbf16> to tensor<6x32xbf16>
  %pair0""", 1)
    out, tile = "tensor<1x40x3x5xbf16>", "tensor<6x32xbf16>"
    flat = _planes().replace(f"-> {out} {{", "-> tensor<40x15xbf16> {").replace(f"  func.return %out : {out}", f"""\
  %flat2 = tensor.collapse_shape %out [[0, 1], [2, 3]] : {out} into tensor<40x15xbf16>
  func.return %flat2 : tensor<40x15xbf16>""")
    assert turned_rows(wide) == turned_rows(flat) == (size, runs)

    def channels(first, count):
        return _planes().replace("%whole[0, 0, 0, 0] [1, 40,", f"%whole[0, {first}, 0, 0] [1, {count},").replace(
            out, f"tensor<1x{count}x3x5xbf16>")
    assert turned_rows(channels(0, 33)) == (size, [[*run[:4], min(run[4], 33 - run[3]), *run[5:]] for run in runs])
    assert turned_rows(channels(4, 28)) is None  # The planes begin inside a tile.
    assert turned_rows(_planes().replace("bf16", "f32")) is None
    assert turned_rows(_planes().replace(f"-> {out} {{", f"-> ({out}, {tile}) {{").replace(
        f"return %out : {out}", f"return %out, %in0 : {out}, {tile}")) is None
    assert turned_rows("""
func.func @forward(%a: tensor<3x4x1xbf16>) -> tensor<4x3xbf16> {
  %rows = tensor.collapse_shape %a [[0], [1, 2]] : tensor<3x4x1xbf16> into tensor<3x4xbf16>
  %empty = tensor.empty() : tensor<4x3xbf16>
  %out = linalg.transpose ins(%rows : tensor<3x4xbf16>) outs(%empty : tensor<4x3xbf16>) permutation = [1, 0]
  func.return %out : tensor<4x3xbf16>
}""") is None  # The argument is no tile.
    assert turned_rows(_planes((0, 2, 1, 3, 4))) is None  # The rows stay rows.
    assert turned_rows(_planes((2, 4, 0, 3, 1))) is None  # Two lines of one pixel stand in two planes of one channel.
    zeros = "  %z = arith.constant 0.0 : bf16\n  %zeros = tensor.splat %z : tensor<6x32xbf16>\n  %pair0"
    assert turned_rows(_planes(first="%zeros").replace("  %pair0", zeros, 1)) is None
    other = """  %column = tensor.extract_slice %in2[0, 5] [6, 1] [1, 1] : tensor<6x32xbf16> to tensor<6x1xbf16>
  %mixed = tensor.insert_slice %column into %cut0[0, 3] [6, 1] [1, 1] : tensor<6x1xbf16> into tensor<6x40xbf16>
  %all = tensor.concat dim(0) %mixed"""
    assert turned_rows(_planes().replace("  %all = tensor.concat dim(0) %cut0", other)) is None  # The first plane is right.
    shifted = """
func.func @forward(%a: tensor<2x5xbf16>) -> tensor<5x2xbf16> {
  %zero = arith.constant 0.0 : bf16
  %zeros = tensor.splat %zero : tensor<2x5xbf16>
  %first = tensor.extract_slice %a[0, 0] [1, 4] [1, 1] : tensor<2x5xbf16> to tensor<1x4xbf16>
  %second = tensor.extract_slice %a[1, 0] [1, 5] [1, 1] : tensor<2x5xbf16> to tensor<1x5xbf16>
  %one = tensor.insert_slice %first into %zeros[0, 1] [1, 4] [1, 1] : tensor<1x4xbf16> into tensor<2x5xbf16>
  %rows = tensor.insert_slice %second into %one[1, 0] [1, 5] [1, 1] : tensor<1x5xbf16> into tensor<2x5xbf16>
  %empty = tensor.empty() : tensor<5x2xbf16>
  %out = linalg.transpose ins(%rows : tensor<2x5xbf16>) outs(%empty : tensor<5x2xbf16>) permutation = [1, 0]
  func.return %out : tensor<5x2xbf16>
}"""
    assert turned_rows(shifted) is None  # A zero stands before the first column, where a column of its own would stand.


def test_grouped_planes_use_distinct_cache_sets(tmp_path):
    library = _library(tmp_path, "#include <stdint.h>\n#include <stddef.h>\n" + _TURN + """
int group(size_t bytes) { return separate_planes(bytes / sizeof(uint16_t)); }
""")
    for stride in (2048, 2730, 3072, 4094, 4096, 4098, 8192):
        assert not library.group(stride)
    for stride in (64, 1250, 4032, 4160, 4802):
        assert library.group(stride)


@pytest.mark.parametrize("columns", [17, 32])
@pytest.mark.parametrize("pitch", [15, 32, 2048])
def test_the_output_is_turned_from_the_ports(tmp_path, columns, pitch):
    """Each place holds other bytes, so that the planes show where they come from. Two tiles have no port."""
    base, random = 0x90000000, np.random.default_rng(0)
    layouts = ["bf16_column_halves", "row_major", None, "bf16_column_halves", "row_major", "bf16_column_halves", None, "row_major"]
    kinds = [(layout and dict(address=base + 512 * n, layout=layout), Param("", "bf16", (6, 32))) for n, layout in enumerate(layouts)]
    size, runs = turned_rows(_planes())
    for run in runs:
        run[4] = min(columns, run[4])
    library = _library(tmp_path, f"""#define _GNU_SOURCE
#include <sys/mman.h>
#include "atlas_host.c"
{_TRANSFER % 2048}{_turn_source(kinds, pitch, runs)}
int run(const uint8_t *ports, void *const *list) {{
  void *at = mmap((void *){base}ul, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (at != (void *){base}ul) return -1;
  memcpy(at, ports, 4096);
  join_outputs(0, list);
  munmap(at, 4096);
  return 0;
}}
""")
    ports, tiles = random.integers(0, 1 << 16, (8, 256), np.uint16), random.integers(0, 1 << 16, (8, 6, 32), np.uint16)
    out = np.full(40 * pitch + 32, 0xA5A5, np.uint16)
    pointers = (ctypes.c_void_p * 9)(*(tile.ctypes.data for tile in tiles), out.ctypes.data)
    assert library.run(ports.ctypes.data_as(ctypes.c_void_p), pointers) == 0
    read = [tile if layout is None else port[:192].reshape(6, 32) if layout == "row_major"
            else port[:192].reshape(2, 6, 16).transpose(1, 0, 2).reshape(6, 32) for layout, port, tile in zip(layouts, ports, tiles)]
    grid = np.concatenate([np.concatenate(read[n:n + 2], 1)[:, :40] for n in range(0, 8, 2)]).reshape(2, 2, 2, 3, 40)
    grid[..., columns:32] = 0xA5A5
    planes = out[:40 * pitch].reshape(40, pitch)
    assert np.array_equal(planes[:, :size].reshape(40, 3, 5), grid.transpose(4, 2, 0, 3, 1).reshape(40, 4, 6)[:, :3, :5])
    assert (planes[:, size:] == 0xA5A5).all() and (out[40 * pitch:] == 0xA5A5).all()


def test_the_join_publishes_only_after_every_callback_succeeds(tmp_path):
    from merlin.runtime import link_calls
    from merlin.runtime.static import static_driver

    tile, out = (Param(name, "bf16", (32, 32), output) for name, output in (("tile", False), ("out", True)))
    graph = link_calls([("phase", [], ["tile"], None), ("finish", [], [], None),
                        ("join_outputs", ["tile"], ["out"], None)], inputs=[], returns=["out"])
    driver = static_driver(graph, inputs=[], returns=["out"], types={"tile": tile, "out": out},
                           entries=[("phase", None), ("finish", None), ("join_outputs", (tile, out))],
                           pointer_lists=True, results_in_place=True)
    port = dict(address=0x90000000, bytes=2048, layout="bf16_column_halves")
    launch = Launch(("image",), bytes(8), (dict(inputs=[], outputs=[port]),), (), ((0, port),))
    run = _library(tmp_path, f"""#define _GNU_SOURCE
#include <sys/mman.h>
#include "atlas_host.c"
{driver.source}
{_TRANSFER % 2048}{_MOVE}
static int fault;
#define atlas_host_ensure_loaded(h, w, n) ((void)(w), 0)
#define atlas_host_start(h, b, n) ((void)(b), fault == 1 ? -1 : 0)
#define atlas_host_wait(h, n) (fault == 2 ? ATLAS_HOST_TIMEOUT : fault == 3 ? ATLAS_HOST_BAD_HALT : 0)
{_placed_source("phase", launch, 32, (), (0,), left=(0,))}
{_join_source([(port, tile)], [(0, 64, 32, 64)])}
int finish(void *ctx, const void *const *inputs, void *const *outputs) {{ return fault == 4 ? -4 : 0; }}
int run(int fail, void *out, const void *data) {{
  static _Alignas(16) uint8_t workspace[{driver.workspace_bytes}];
  atlas_host host = {{0}};
  atlas_authored_context ctx = {{.host = &host}};
  void *at = mmap((void *){port["address"]}ul, 2048, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (at != (void *){port["address"]}ul) return -99;
  memcpy(at, data, 2048);
  fault = fail;
  int status = merlin_forward(&ctx, NULL, &out, workspace, sizeof workspace);
  munmap(at, 2048);
  return status;
}}
""").run
    data = np.random.default_rng(0).integers(0, 256, 2048, np.uint8)
    expected = data.reshape(2, 32, 32).transpose(1, 0, 2).ravel()
    for fault, status in enumerate((0, -1, 4, 5, -4)):
        output = np.full(2048, 0xa5, np.uint8)
        assert run(fault, output.ctypes.data_as(ctypes.c_void_p), data.ctypes.data_as(ctypes.c_void_p)) == status
        assert np.all(output == (0xa5 if fault else expected))


def test_a_launch_leaves_the_tiles_of_the_join_in_their_ports():
    launch = _launch(_PORTS)
    plain, left = (_placed_source("phase", launch, 32, [0] * 4, (0, 0), left=which) for which in ((), (0,)))
    table = plain.split("writes[] = {{")[1].split("}};")[0].split("}, {")
    assert f"writes[] = {{{{{table[1]}}}}};" in left and "move(ctx, ports, writes, 1, outputs, 0)" in left


def test_a_tile_that_another_step_or_the_output_reads_leaves_its_port():
    tile, names = "tensor<32x32xbf16>", ["joined", "twice", "both", "host", "returned"]
    block = ir.entry_function(ir.parse(f"""
func.func private @region({tile}, {tile}) -> {tile}
func.func private @join({", ".join([tile] * 5)}) -> {tile}
func.func @forward({", ".join(f"%{name}: {tile}" for name in names)}) -> ({tile}, {tile}) {{
  %a = func.call @region(%both, %host) : ({tile}, {tile}) -> {tile}
  %b = func.call @join(%joined, %twice, %twice, %both, %a) : ({", ".join([tile] * 5)}) -> {tile}
  func.return %b, %returned : {tile}, {tile}
}}""")).body.block
    results = list(zip(block.args, names, strict=True))
    assert list(_held_ports(results, list(block.ops)[1]).values()) == ["joined", "twice"]
    assert list(_held_ports(results, block.last_op).values()) == ["returned"]


def test_the_code_of_a_launch_does_not_grow_with_its_ports():
    sources = [_placed_source("phase", _launch(_PORTS * n), 32, [64, 0, 0, 0] * n, (0, 64)) for n in (1, 2000)]
    small, large = (re.sub(r"\{.*\}|\d+", "", source) for source in sources)
    assert small == large and small.count("move(ctx, ") == 2
    assert sources[0].count(";") == sources[1].count(";")  # also in the braces that the line above leaves out


def test_a_host_region_reads_the_rows_that_its_slices_and_joins_keep():
    tile = "tensor<32x32xbf16>"
    names = ["left", "right", "top", "bottom", "whole", "strided", "dropped", "part", "under", "unused"]
    module = ir.parse(f"""
func.func @forward({", ".join(f"%{name}: {tile}" for name in names)}) -> (tensor<24x64xbf16>, tensor<4x32xbf16>, tensor<16x32xbf16>, tensor<32xbf16>, tensor<10x32xbf16>, {tile}) {{
  %wide = tensor.concat dim(1) %left, %right : ({tile}, {tile}) -> tensor<32x64xbf16>
  %rows = tensor.extract_slice %wide[0, 0] [24, 64] [1, 1] : tensor<32x64xbf16> to tensor<24x64xbf16>
  %tall = tensor.concat dim(0) %top, %bottom : ({tile}, {tile}) -> tensor<64x32xbf16>
  %some = tensor.extract_slice %tall[31, 0] [4, 32] [1, 1] : tensor<64x32xbf16> to tensor<4x32xbf16>
  %step = tensor.extract_slice %strided[0, 0] [16, 32] [2, 1] : {tile} to tensor<16x32xbf16>
  %line = tensor.extract_slice %dropped[3, 0] [1, 32] [1, 1] : {tile} to tensor<32xbf16>
  %head = tensor.extract_slice %whole[0, 0] [2, 32] [1, 1] : {tile} to tensor<2x32xbf16>
  %cut = tensor.extract_slice %part[0, 0] [16, 32] [1, 1] : {tile} to tensor<16x32xbf16>
  %put = tensor.insert_slice %cut into %under[4, 0] [16, 32] [1, 1] : tensor<16x32xbf16> into {tile}
  %upper = tensor.extract_slice %put[0, 0] [10, 32] [1, 1] : {tile} to tensor<10x32xbf16>
  func.return %rows, %some, %step, %line, %upper, %whole : tensor<24x64xbf16>, tensor<4x32xbf16>, tensor<16x32xbf16>, tensor<32xbf16>, tensor<10x32xbf16>, {tile}
}}""")
    block, seen = ir.entry_function(module).body.block, {}
    *steps, last = block.ops
    region = ir.parse(outline_host(block.args, last.operands, steps, join_in_place=True))  # with the joins as Merlin writes them
    used = [_used_rows(value, seen) for value in ir.entry_function(region).body.block.args]
    # The four rows of the tall one are the last row of its first tile and the first three of its second.
    assert dict(zip(names, used)) == dict(left=24, right=24, top=32, bottom=3, whole=32, strided=32, dropped=32,
                                         part=6, under=10, unused=0)


def test_the_host_reads_the_rows_of_a_result_that_any_of_its_steps_needs():
    """A tile can go to the output, to host regions, and to later images of the same launch."""
    tile = "tensor<32x32xbf16>"
    head = ir.entry_function(ir.parse(f"""
func.func @forward(%a: {tile}, %b: {tile}, %rate: tensor<f32>) -> (tensor<9x32xbf16>, tensor<20x32xbf16>, tensor<f32>) {{
  %0 = tensor.extract_slice %a[0, 0] [9, 32] [1, 1] : {tile} to tensor<9x32xbf16>
  %1 = tensor.extract_slice %b[0, 0] [20, 32] [1, 1] : {tile} to tensor<20x32xbf16>
  func.return %0, %1, %rate : tensor<9x32xbf16>, tensor<20x32xbf16>, tensor<f32>
}}""")).body.block
    entry = ir.entry_function(ir.parse(f"""
func.func private @make() -> ({", ".join([tile] * 6)}, tensor<f32>)
func.func private @more({tile}) -> {tile}
func.func private @host({tile}, {tile}, tensor<f32>) -> {tile}
func.func @forward() -> ({tile}, {tile}, {tile}) {{
  %t:7 = func.call @make() : () -> ({", ".join([tile] * 6)}, tensor<f32>)
  %next = func.call @more(%t#3) : ({tile}) -> {tile}
  %far = func.call @more(%t#4) : ({tile}) -> {tile}
  %also = func.call @more(%t#5) : ({tile}) -> {tile}
  %x = func.call @host(%t#0, %t#1, %t#6) : ({tile}, {tile}, tensor<f32>) -> {tile}
  %y = func.call @host(%t#1, %t#5, %t#6) : ({tile}, {tile}, tensor<f32>) -> {tile}
  func.return %t#0, %t#1, %t#2 : {tile}, {tile}, {tile}
}}""")).body.block
    make, following, far, also, *_ = entry.ops
    assert symbol(make) == "make"
    count = lambda joined, *relayed: [
        _result_rows(v, [make, following], entry.last_op, joined, {"host": head.args}, {}, relayed) for v in make.results]
    # The output keeps 12, 5, and 7 rows of its tiles. The regions read 9 rows of the first and 20 of the second.
    assert count([12, 5, 7]) == [12, 20, 7, 0, 32, 32, 1]
    assert count([]) == [32, 32, 32, 0, 32, 32, 1]
    # Another launch that reads a tile where it was stored needs no row from the host, and a region still needs its own.
    fourth, fifth = (make.results[4], far), (make.results[5], also)
    assert count([12, 5, 7], fourth) == [12, 20, 7, 0, 0, 32, 1]
    assert count([12, 5, 7], fourth, fifth) == [12, 20, 7, 0, 0, 20, 1]
    assert _used_rows(head.args[2], {}) == 1


def test_the_window_ends_where_the_constants_of_the_images_start(tmp_path):
    base, end, arena = 0x90000000, 0xC0000000, bytes(range(256)) * 32
    first = end - len(arena)

    def layout(*inputs):
        ports = [dict(address=a, bytes=n) for a, n in inputs], [dict(address=base + 4096, bytes=2048)]
        return _layout([], [], {}, {}, [bytes(4)], [ports], clock=1, workspace_bytes=64, calls=[], onchip=False, arena=arena)

    deployment, (plan,), *_ = layout((base, 1024), (first, 1024), (first + 1024, 1024), (first + 4096, 2048))
    assert deployment["window"] == deployment["provider"]["window"] == dict(address=base, bytes=first - base)
    row = dict(address=first, bytes=8192, sha256=sha256(arena).hexdigest())
    assert deployment["resident"] == dict(row, path="handoff/resident.bin", loads=[dict(row, name="constants")])
    assert [r["address"] for r in deployment["provider"]["reservations"]] == [base, base + 4096]
    memory_windows(deployment)
    (tmp_path / "handoff").mkdir()
    (tmp_path / "handoff/resident.bin").write_bytes(arena)
    assert resident_arena(deployment, tmp_path) == arena
    # The simulated launch sees its live ports, and each run of its constants, but nothing between them.
    assert active_dram_prefix(plan, base, end - base, first - base) == 6144
    assert constant_spans(plan, first, end) == [(first, first + 2048), (first + 4096, first + 6144)]
    # A live port that the workspace overlaps would still pass the check of the kit, which keeps the two memories apart.
    deployment["provider"]["reservations"][1]["bytes"] = 2049
    with pytest.raises(AssertionError, match="reservation overlaps a published buffer"):
        memory_windows(deployment)
    for port in ((first - 32, 1024), (end - 32, 1024)):
        with pytest.raises(ValueError, match="leaves the device window"):
            layout((base, 1024), port)


@pytest.mark.parametrize("address, length, refused", [
    (0, 2048, False), (6144, 32, True), (1 << 20, 1024, False), ((1 << 20) + 1024, 32, True), ((1 << 20) - 32, 64, True)])
def test_a_launch_with_constants_reads_nothing_between_its_live_ports_and_them(monkeypatch, address, length, refused):
    monkeypatch.syspath_prepend(str(Path(check_model.__file__).parent))
    from penguin_runtime import dma_window, PenguinFunctionalRuntime

    base, start = 0x90000000, 0x90000000 + (1 << 20)
    runtime = object.__new__(PenguinFunctionalRuntime)
    runtime.dma_window, runtime.starts = dma_window(base, (1 << 20) + 4096, 1 << 20, memory="dram"), 1
    runtime.dma_beyond_active = runtime.dma_transfers = 0
    runtime.dma_bytes, runtime.dma_spans, runtime.dma_sequence = Counter(), {}, sha256()
    row = dict(op="load", mem="dram", addr=base + address, vmem=0, bytes=length, cycle=0)
    if refused:
        with pytest.raises(AssertionError, match="neither a live port nor a constant"):
            runtime.check_dma([row], 6144, [(start, start + 1024)])
    else:
        runtime.check_dma([row], 6144, [(start, start + 1024)])
        assert runtime.dma_bytes == {"load": length}
    # Neither a launch nor the host writes a constant.
    with pytest.raises(AssertionError, match="DMA store leaves published window"):
        runtime.check_dma([dict(row, op="store", addr=start, bytes=32)], 6144, [(start, start + 1024)])
    # Nor does a launch without constants store past its live ports, where the simulated memory would drop the bytes.
    runtime.check_dma([dict(row, op="store", addr=base + 6112, bytes=32)], 6144)
    with pytest.raises(AssertionError, match="neither a live port nor a constant"):
        runtime.check_dma([dict(row, op="store", addr=base + 6144, bytes=32)], 6144)
    runtime.base, runtime.staging_bytes, runtime.memory = base, 1 << 20, bytearray((1 << 20) + 4096)
    runtime.running, runtime.immutable_loads = False, [dict(address=start, bytes=1024)]
    with pytest.raises(AssertionError, match="host write leaves regional staging"):
        runtime._transfer("write", start, None, 32)


def test_the_loops_of_a_launch_stay_below_the_cycles_that_it_may_take(monkeypatch):
    tile, base = "tensor<32x32xbf16>", 0x90000000
    port = lambda address: dict(address=address, bytes=2048, dtype="bf16", layout="row_major")
    abi = dict(inputs=[port(base)], outputs=[port(base + 4096)], geometry=dict(input_base=base))
    third = dict(abi, loop=dict(cycles=IMAGE_MAX_CYCLES // 3))
    images = dict(loop=(SimpleNamespace(code=b"code", abi=third), None), image=(SimpleNamespace(code=b"code", abi=abi), None))
    monkeypatch.setattr(launch_link, "_can_move", lambda *_: (set(), 0))
    names = "loop", "image", "loop", "loop", "loop", "image"
    calls = "\n".join(f"  %{n + 1} = func.call @{name}(%{n}) : ({tile}) -> {tile}" for n, name in enumerate(names))
    block = ir.entry_function(ir.parse(f"""
func.func private @loop({tile}) -> {tile}
func.func private @image({tile}) -> {tile}
func.func @forward(%0: {tile}) -> {tile} {{
{calls}
  func.return %{len(names)} : {tile}
}}""")).body.block
    groups = launch_link.launch_groups(list(block.ops)[:-1], images, 1 << 17, None)
    assert [len(group) for group in groups] == [4, 2]  # Three thirds are below the limit by one cycle, and four are not.


def test_each_constant_piece_of_the_images_has_one_place(monkeypatch):
    tile = "tensor<32x32xf8E4M3FN>"
    port = lambda address, **row: dict(dict(address=address, bytes=1024, dtype="fp8_e4m3fn", layout="row_major"), **row)
    base = 0x90000000
    single = dict(inputs=[port(base), port(base + 4096)], outputs=[port(base + 8192)])
    ranged = dict(inputs=[port(base), port(base + 4096), port(base + 5120)], outputs=[port(base + 8192)],
                  loop=dict(rhs_base=base + 4096, rhs_bytes=2048))
    other = dict(inputs=[port(base), port(base + 4096, layout="other")], outputs=[port(base + 8192)])
    images = {name: (SimpleNamespace(code=name.encode(), abi=dict(abi, geometry=dict(input_base=base))), None)
              for name, abi in dict(one=single, two=ranged, three=other, four=single, stuck=single).items()}
    entry = ir.entry_function(ir.parse(f"""
func.func private @one({tile}, {tile}) -> {tile}
func.func private @two({tile}, {tile}, {tile}) -> {tile}
func.func private @three({tile}, {tile}) -> {tile}
func.func private @four({tile}, {tile}) -> {tile}
func.func private @stuck({tile}, {tile}) -> {tile}
func.func @forward(%x: {tile}, %a: {tile}, %b: {tile}, %c: {tile}) -> {tile} {{
  %0 = func.call @one(%x, %a) : ({tile}, {tile}) -> {tile}
  %1 = func.call @two(%0, %a, %b) : ({tile}, {tile}, {tile}) -> {tile}
  %2 = func.call @three(%1, %a) : ({tile}, {tile}) -> {tile}
  %3 = func.call @four(%2, %a) : ({tile}, {tile}) -> {tile}
  %4 = func.call @stuck(%3, %c) : ({tile}, {tile}) -> {tile}
  func.return %4 : {tile}
}}""")).body.block
    walked, moves = [], {}
    monkeypatch.setattr(launch_link, "_can_move", lambda name, *_: walked.append(name) or (None if name == "stuck" else (set(), 0)))
    calls = list(entry.ops)[:-1]
    slots = launch_link.ConstantSlots(entry.args[1:], 0xC0000000, moves)
    # Only the image that cannot move has a launch of its own. Without the slots another layout or another range ends one.
    order = [calls[i] for i in (0, 2, 1, 3, 4)]
    assert launch_link.launch_groups(order, images, 1 << 17, None, moves, slots) == [order[:4], order[4:]]
    assert launch_link.launch_groups(order, images, 1 << 17, None, moves) == [order[:1], order[1:2], order[2:4], order[4:]]
    groups = [calls[:2], *([call] for call in calls[2:])]
    for group in groups:
        slots.add(group, images)
    # A tile, the range of a loop with this tile, and the tile in another layout. The fourth image reads the first place.
    assert slots.bytes == 3 * 4096 and slots.base == 0xC0000000 - 3 * 4096
    places = [slots.places(group, images) for group in groups]
    at = base + 4096
    assert places == [[{at: slots.base}, {at: slots.base + 4096}], [{at: slots.base + 8192}], [{at: slots.base}], [{}]]
    # An image alone leaves no hole where its constants stood, and one that cannot move keeps its addresses.
    monkeypatch.setattr(launch_link, "join_images", lambda *_: b"")
    alone = launch_link.link_launch(groups[2], images, None, slots)
    assert launch_link.port_addresses(alone.ports[0]) == [base, slots.base, base + 4096]
    assert [v for v, _ in alone.inputs] == [calls[3].arguments[0]] and [v for v, _ in alone.constants] == [entry.args[1]]
    # Two tensors at one place stay two, also when they have the same bytes.
    clash = dict(images, four=(SimpleNamespace(code=b"", abi=dict(images["four"][0].abi, outputs=[port(base)])), None))
    with pytest.raises(ValueError, match="two tensors of a launch overlap"):
        launch_link.link_launch(groups[2], clash, None, slots)
    stuck = launch_link.link_launch(groups[3], images, None, slots)
    assert launch_link.port_addresses(stuck.ports[0]) == launch_link.port_addresses(single)
    assert [v for v, _ in stuck.inputs] == [calls[3].results[0], entry.args[3]] and not stuck.constants
    launch_link.place_launches(groups, images, moves, slots)
    slots.end = base + 4 * 4096  # One slot stays below the constants.
    with pytest.raises(ValueError, match="12288 bytes of constants leave too little device memory for a launch"):
        launch_link.place_launches(groups, images, moves, slots)
    assert sorted(walked) == sorted(images)


def test_ranges_with_another_constant_or_another_order_have_their_own_places():
    tile = "tensor<32x32xf8E4M3FN>"
    ports = [dict(address=address, bytes=1024, dtype="fp8_e4m3fn", layout="row_major") for address in (4096, 5120, 8192)]
    image, turned = (SimpleNamespace(abi=dict(inputs=inputs, outputs=ports[2:], loop=dict(rhs_base=4096, rhs_bytes=2048)))
                     for inputs in (ports[:2], ports[1::-1]))
    entry = ir.entry_function(ir.parse(f"""
func.func private @image({tile}, {tile}) -> {tile}
func.func private @turned({tile}, {tile}) -> {tile}
func.func @forward(%a: {tile}, %b: {tile}, %c: {tile}) -> {tile} {{
  %0 = func.call @image(%a, %b) : ({tile}, {tile}) -> {tile}
  %1 = func.call @image(%a, %c) : ({tile}, {tile}) -> {tile}
  %2 = func.call @image(%a, %b) : ({tile}, {tile}) -> {tile}
  %3 = func.call @turned(%a, %b) : ({tile}, {tile}) -> {tile}
  func.return %3 : {tile}
}}""")).body.block
    calls, images = list(entry.ops)[:-1], {"image": (image, None), "turned": (turned, None)}
    slots = launch_link.ConstantSlots(entry.args, 0xC0000000, {"image": set(), "turned": set()})
    slots.add(calls, images)
    assert slots.places(calls, images) == [{4096: slots.base + at} for at in (0, 4096, 0, 8192)]


def test_a_launch_reads_a_tensor_where_an_earlier_launch_stored_it(monkeypatch):
    tile, base = "tensor<32x32xf8E4M3FN>", 0x90000000
    port = lambda offset, layout="row_major": dict(address=base + offset, bytes=1024, dtype="fp8_e4m3fn", layout=layout)
    abi = lambda *offsets, **loop: dict(inputs=[port(at) for at in offsets[:2]], outputs=[port(offsets[2])], loop=loop)
    images = dict(plain=abi(0, 4096, 8192), gapped=abi(0, 8192, 65536), stuck=abi(0, 4096, 8192),
                  other=dict(abi(0, 4096, 8192), inputs=[port(0), port(4096, "other")]),
                  ranged=abi(0, 1024, 4096, lhs_base=base, lhs_bytes=2048),
                  # The one tile of a range that does not begin with it.
                  inner=abi(0, 5120, 8192, rhs_base=base + 4096, rhs_bytes=2048))
    images = {name: (SimpleNamespace(code=b"", abi=dict(abi, geometry=dict(input_base=base))), None)
              for name, abi in images.items()}
    # The images use all of the VMEM, so every tensor goes over DRAM.
    moves = {name: None if name == "stuck" else (set(), -1) for name in images}
    monkeypatch.setattr(launch_link, "join_images", lambda *_: bytes(4))

    def link(*rows, returns=()):
        """Link one image for each launch, (name, operand, operand), and replay two calls of the program."""
        head = [f"func.func private @{name}({tile}, {tile}) -> {tile}" for name in images]
        body = [f"  %{i} = func.call @{name}({a}, {b}) : ({tile}, {tile}) -> {tile}" for i, (name, a, b) in enumerate(rows)]
        returns = [f"%{len(rows) - 1}", *returns]
        types = ", ".join([tile] * len(returns))
        text = "\n".join([*head, f"func.func @forward(%x: {tile}, %y: {tile}) -> ({types}) {{", *body,
                          f"  func.return {', '.join(returns)} : {types}", "}"])
        calls = list(ir.entry_function(ir.parse(text)).body.block.ops)[:-1]
        groups = [[call] for call in calls]
        placed, reads = launch_link.place_launches(groups, images, moves)
        launches = [launch_link.link_launch(group, images, None, None, placed[number], reads)
                    for number, group in enumerate(groups)]
        memory = {}

        def write(address, data):
            for at in [at for at in memory if abs(at - address) < 1024]:
                del memory[at]
            memory[address] = data

        for run in range(2):
            for call, launch in zip(calls, launches, strict=True):
                for value, given in launch.inputs:
                    write(given["address"], (run, value, given["layout"]))
                for value, given in zip(call.arguments, launch.ports[0]["inputs"], strict=True):
                    assert memory.get(given["address"]) == (run, value, given["layout"])
                stored, = launch.ports[0]["outputs"]
                write(stored["address"], (run, call.results[0], stored["layout"]))
        return launches

    address = lambda launch, role="outputs": [port["address"] for port in launch.ports[0][role]]
    copies = lambda launches: [(len(launch.inputs), len(launch.relayed), len(launch.outputs)) for launch in launches]
    chain = ("plain", "%x", "%y"), ("plain", "%y", "%0"), ("plain", "%0", "%1"), ("plain", "%1", "%2")
    launches = link(*chain)
    # The host writes the two entry tensors and reads the last result, and nothing in between.
    assert copies(launches) == [(2, 0, 0), (1, 1, 0), (0, 2, 0), (0, 2, 1)]
    # Once its last reader is through, a place is used again.
    assert address(launches[3]) == address(launches[0])
    # The platform hears of each range that the device touches, and a relayed one is a read.
    source = _placed_source("phase", launches[3], 32, [], [0])
    for at in address(launches[3], "inputs"):
        assert f"{{{at}u, 1024u, ATLAS_HOST_DEVICE_READ}}" in source
    assert "static const atlas_operand reads[] = {};" in source

    # An image between the store and the last read has gaps, and its own input lies on the stored tensor.
    launches = link(("gapped", "%x", "%y"), ("gapped", "%x", "%y"), ("plain", "%0", "%1"))
    assert copies(launches) == [(2, 0, 0), (2, 0, 0), (0, 2, 1)]
    assert address(launches[1], "inputs")[1] != base + 8192 == address(launches[0])[0]
    # The host still reads a tensor that it returns, or that another launch cannot read in place.
    assert copies(link(*chain[:2], returns=["%0"])) == [(2, 0, 1), (1, 1, 1)]
    launches = link(("plain", "%x", "%y"), ("plain", "%x", "%0"), ("other", "%1", "%0"))
    assert copies(launches) == [(2, 0, 1), (1, 1, 0), (1, 1, 1)]
    # In another layout, or in a range with a tile that no launch stored, the host carries the tensor.
    assert copies(link(*chain[:2], ("other", "%0", "%1"))) == [(2, 0, 0), (1, 1, 1), (1, 1, 1)]
    # Its copy does not lie on the stored tensor, which a later launch still reads.
    assert copies(link(chain[0], ("other", "%x", "%0"), ("plain", "%0", "%1"))) == [(2, 0, 1), (2, 0, 0), (0, 2, 1)]
    for name, relayed in ("ranged", 0), ("inner", 1):
        assert len(link(*chain[:2], (name, "%x", "%1"))[-1].relayed) == relayed
    # A launch that keeps its addresses can lie on every place, so no tensor stays in place across it.
    launches = link(*chain[:1], ("stuck", "%y", "%0"), ("plain", "%0", "%1"))
    assert copies(launches) == [(2, 0, 1), (2, 0, 0), (1, 1, 1)]
    assert address(launches[1], "inputs") == [base, base + 4096]


def test_short_ports_require_zero_input_bytes_and_only_the_join_as_reader():
    from atlas_mlir_native.authored_application import _short_ports

    ty = "tensor<32x32xbf16>"
    block = ir.entry_function(ir.parse(f"""
func.func private @join({ty}, {ty}, {ty}) -> {ty}
func.func @forward(%x: {ty}, %y: {ty}, %z: {ty}) -> ({ty}, {ty}) {{
  %a = func.call @join(%x, %x, %y) : ({ty}, {ty}, {ty}) -> {ty}
  func.return %a, %y : {ty}, {ty}
}}""")).body.block
    x, y, z = block.args
    join = next(iter(block.ops))
    tile = dict(bytes=2048, layout="bf16_column_halves")
    outputs = [(x, dict(tile, address=4096)), (y, dict(tile, address=8192))]
    inputs = [(z, dict(tile, address=12288))]
    launch = Launch(("img",), b"", (), inputs, outputs)
    views = {z: [("a", 0, 64, 1), ("b", 0, 64, 2)]}
    parts = [(0, 128, 3, 32), (32, 128, 1, 64), (96, 128, 32, 32)]
    # The second use of x needs the high half of its first row. Returning y also reads its entire second 1 KiB.
    assert list(_short_ports(launch, views, join, parts)) == [
        (False, 12288, 2048, 7 | 7 << 32), (True, 4096, 2048, 7 | 1 << 32)]
    assert not list(_short_ports(launch, {}, None, ()))
