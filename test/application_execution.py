"""Compile a semantic application and execute its generated C on npu_model.

Test helper only. The generated combined C pair is linked with a small shim and
driven through ``FunctionalModelRuntime`` callbacks; the runtime record is then
summarized by ``transfer_census``. No host arithmetic is added by the harness.
"""

from __future__ import annotations

import ctypes as ct
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DTYPES = {"f32": np.float32, "bf16": np.uint16, "i8": np.uint8, "i32": np.int32, "i1": np.bool_}


def _merlin_tools() -> Path:
    import merlin

    return Path(merlin.__file__).resolve().parents[2] / "examples/atlas/whole-model/unchanged_fx"


FLOW_IO_MEMORY_BYTES = 64 * 1024 * 1024  # the flow publication's --io-memory-bytes


def compile_application(source, policy, destination: Path, *, name="app", capacity=1 << 26, reuse=True,
                        io_memory_bytes=FLOW_IO_MEMORY_BYTES):
    from atlas_mlir_native.application import AtlasApplicationAdapter
    from merlin.compile.semantic_application import compile_semantic_application
    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
    from merlin.semantic_compiler.search import SearchLimits
    from test_looped_mnk import build_snapshot

    adapter = AtlasApplicationAdapter(policy, original_source_sha256=policy["source_sha256"])
    with codegen_options(CodegenOptions(io_memory_bytes=io_memory_bytes)):
        snapshot = build_snapshot(destination.parent / (destination.name + "-snapshot"))
        return compile_semantic_application(
            source, adapter=adapter, snapshot=snapshot, target_source=ROOT, destination=destination,
            limits=SearchLimits(), name=name, capacity=capacity,
            reuse_materializations=reuse, reuse_region_materializations=reuse,
        )


def _library(artifact: Path, manifest: dict, output: Path) -> Path:
    interface, name = manifest["application_interface"], manifest["application_name"]
    header = artifact / "c-package" / interface["header"]
    source = artifact / "c-package" / interface["source"]
    output.mkdir(parents=True, exist_ok=True)
    shim = output / "shim.c"
    shim.write_text(f'''#include "{header.name}"
static atlas_host host;
static {name}_context context;
int bind(atlas_host_read32 read, atlas_host_write32 write, atlas_tile_write put, atlas_tile_read get) {{
  if (atlas_host_init(&host, (atlas_host_map){{0x20000u,0x40000u,131072u}},
      (atlas_host_mmio){{read,write,0}}, (atlas_host_memory){{1,0,0}})) return -1;
  return {name}_bind(&context, &host, (atlas_tile_memory_io){{put,get,0}}, 20u);
}}
int run(const void *const *inputs, void *const *outputs) {{ return {name}_run(&context, inputs, outputs); }}
size_t completed_regions(void) {{ return context.state.completed; }}
''' + (f"int bind_session(const void *const *inputs) {{ return {name}_bind_session(&context, inputs); }}\n"
       if interface.get("platform_binding", {}).get("bind_session") else ""))
    library = output / f"{name}.so"
    subprocess.run(["cc", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-frounding-math",
                    "-ffp-contract=off", "-shared", "-fPIC", "-I", str(header.parent), str(source), str(shim),
                    "-lm", "-o", str(library)], check=True, capture_output=True)
    return library


def _model_memory(plans):
    """Model DRAM from 0x90000000 through the highest declared device byte (at least 64 MiB)."""
    end = 0x90000000 + 64 * 1024 * 1024
    for plan in plans.values():
        for address, size in plan.get("output_ranges", []):
            end = max(end, address + size)
        for address, size in zip(plan.get("input_addresses", []),
                                 plan.get("input_payload_bytes", plan.get("input_buffer_bytes", []))):
            if type(address) is int and type(size) is int:
                end = max(end, address + size)
        for address, size in zip(plan.get("exponent_addresses", []), plan.get("exponent_buffer_bytes", [])):
            end = max(end, address + size)  # device-resident RHS exponent pages
    return -(-(end - 0x90000000) // 2048) * 2048


def execute_application(artifact: Path, source, inputs, output: Path, *, max_instructions=20_000_000,
                        memory_bytes=None):
    """Return ``(status, outputs, census, runtime_record)`` for one invocation.

    The census also records ``completed_regions`` (calls finished before return).
    """
    for path in (str(ROOT), str(_merlin_tools())):
        if path not in sys.path:
            sys.path.insert(0, path)
    from functional_runtime import FunctionalModelRuntime
    from transfer_census import transfer_census

    manifest = json.loads((artifact / "manifest.json").read_text())
    interface = manifest["application_interface"]
    if interface.get("model_parameters"):
        raise ValueError("fixture applications keep parameters as dynamic inputs")
    library = _library(artifact, manifest, output / "host-library")
    images, plans = [], {}
    for segment in manifest["segments"]:
        directory = artifact / segment["path"]
        raw = (directory / "program.bin").read_bytes()
        if sha256(raw).hexdigest() != segment["binary_sha256"]:
            raise ValueError("program SHA mismatch")
        plans[segment["binary_sha256"]] = json.loads((directory / "execution_plan.json").read_text())
        images.append(raw)
    from device_resident_fixtures import abi_types, output_types

    for value, expected in zip(inputs, abi_types(source, interface), strict=True):
        if list(value.shape) != expected["shape"] or value.dtype != np.dtype(DTYPES[expected["dtype"]]):
            raise ValueError("input differs from generated ABI")
    outputs = [np.full(spec["shape"], 0xA5, dtype=DTYPES[spec["dtype"]]) for spec in output_types(source, interface)]
    runtime = FunctionalModelRuntime(
        ROOT, Path(os.environ["NPU_MODEL_ROOT"]), images, output / "execution", image_plans=plans,
        memory_bytes=memory_bytes or _model_memory(plans), max_instructions=max_instructions, trace_payloads=False,
        compact_dram_prefix=True)
    host = ct.CDLL(str(library))
    host.bind.argtypes = [type(callback) for callback in runtime.callbacks]
    if host.bind(*runtime.callbacks):
        raise AssertionError("generated application bind failed")
    host.run.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    in_ptrs = (ct.c_void_p * len(inputs))(*(value.ctypes.data for value in inputs))
    out_ptrs = (ct.c_void_p * len(outputs))(*(value.ctypes.data for value in outputs))
    if hasattr(host, "bind_session"):
        # Session inputs are uploaded once per session, before the first run.
        host.bind_session.argtypes = [ct.POINTER(ct.c_void_p)]
        if host.bind_session(in_ptrs):
            raise AssertionError("generated application session binding failed")
    status = host.run(in_ptrs, out_ptrs)
    host.completed_regions.restype = ct.c_size_t
    completed = int(host.completed_regions())
    record = runtime.finish()
    return status, outputs, {**transfer_census(record), "completed_regions": completed}, record
