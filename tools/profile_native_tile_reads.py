"""Oracle and callback measurement helpers for authored deployment images."""

import ctypes
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "test"), str(ROOT / "tools")]

from atlas_mlir_native.mxu1_lane import mxu1_cap448_lane
from rust_model import Application

def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def revision(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args])
    return {"commit": git("rev-parse", "HEAD").decode().strip(),
            "tracked_diff_sha256": sha256(git("diff", "HEAD")).hexdigest()}


def package(module, geometry, shape, keys, selected_segments, images, ports, out, *, groups=1):
    m, n, k = shape
    selected = [keys.index(segment) for segment in selected_segments]
    header = (ROOT / "runtime/atlas_host.h").read_text()
    header = header.replace('#include "atlas_host_layout.h"',
                            (ROOT / "runtime/atlas_host_layout.h").read_text())
    header += """
typedef struct { int unused; } profile_context;
int profile_bind(profile_context *, atlas_host *, atlas_tile_memory_io, size_t);
int profile_run(profile_context *, const void *const *, void *const *);
"""
    runtime = (ROOT / "runtime/atlas_host.c").read_text().replace(
        '#include "atlas_host.h"', '#include "profile_combined.h"')
    source = runtime + module._tile_source(geometry, images, ports)
    source += module._attention(geometry, (1, m, n, k, 0), selected, [key[0] for key in keys],
                                "contract", **({"groups": groups} if groups != 1 else {}))
    source += """
static atlas_authored_context current;
int profile_bind(profile_context *unused, atlas_host *host, atlas_tile_memory_io io, size_t polls) {
  (void)unused;
  memset(&current, 0xa5, sizeof(current));
  current.host = host; current.io = io; current.polls = polls;
  return 0;
}
int profile_run(profile_context *unused, const void *const *inputs, void *const *outputs) {
  (void)unused;
  return contract(&current, inputs, outputs);
}
"""
    combined = out / "combined"
    combined.mkdir(parents=True)
    (combined / "profile_combined.c").write_text(source)
    (combined / "profile_combined.h").write_text(header)


def oracle(lhs, rhs):
    m, k = lhs.shape
    n = len(rhs)
    lhs, rhs = [np.pad(x, ((0, 0), (0, (-k) % 32))).reshape(len(x), -1, 32).tolist()
                for x in (lhs, rhs)]
    words = np.zeros((m, n), np.uint16)
    for row, left in enumerate(lhs):
        for col, right in enumerate(rhs):
            word = 0
            for a, w in zip(left, right, strict=True):
                word = mxu1_cap448_lane(a, w, word)
            words[row, col] = word
    return (words.astype(np.uint32) << 16).view(np.float32)


def measure(module, geometry, shape, keys, selected_segments, images, ports, lhs, rhs, expected, out, executor, *, groups=1):
    package(module, geometry, shape, keys, selected_segments, images, ports, out, groups=groups)
    base = geometry.input_base
    outputs = lambda p: [p] if isinstance(p, dict) else p
    extent = max(port["address"] + port["bytes"] for _, ports_ in ports for port in outputs(ports_)) - base
    size = (extent + 4096 + 4095) // 4096 * 4096
    app = Application(out, "profile", out / "run", base=base, size=size, executor=executor)
    exponent = ctypes.c_int32(0)
    inputs = [ctypes.create_string_buffer(lhs.tobytes()), exponent,
              ctypes.create_string_buffer(rhs.tobytes()), exponent]
    # Sentinels around the caller-owned logical output detect out-of-bounds writes.
    output = np.full(expected.size + 2, 0x4f123456, np.uint32)
    view = output[1:-1].view(np.float32).reshape(expected.shape)
    buffer = (ctypes.c_float * expected.size).from_address(view.ctypes.data)
    app.invoke(inputs, [buffer])
    if not np.array_equal(view.view(np.uint32), expected.view(np.uint32)):
        raise ValueError("Rust-backed callback differs from independent ordered-K32 oracle")
    if output[0] != 0x4f123456 or output[-1] != 0x4f123456:
        raise ValueError("logical output guard was overwritten")
    image_ports = {sha256(image).hexdigest(): port for image, (_, port) in zip(images, ports, strict=True)}
    for index in range(len(app.stats)):
        launch = out / "run" / f"launch-{index}"
        bundle = json.loads((launch / "program.json").read_text())
        image = b"".join(word.to_bytes(4, "little") for word in bundle["words"])
        returned = outputs(image_ports[sha256(image).hexdigest()])
        before = (launch / "input.bin").read_bytes()
        after = b"".join((launch / "state" / f"dram_{address:016x}.bin").read_bytes()
                         for address in range(base, base + size, 4096))
        masked = bytearray(after)
        for port in returned:
            begin, end = port["address"] - base, port["address"] - base + port["bytes"]
            masked[begin:end] = before[begin:end]
        if bytes(masked) != before:
            raise ValueError("device wrote outside its declared output port")
    (out / "output.bin").write_bytes(view.tobytes())
    return {"exact": True, "output_sha256": digest(out / "output.bin"),
            "final_memory_sha256": sha256(app.memory).hexdigest(),
            "launches": len(app.stats), "device_cycles": sum(s["cycles"] for s in app.stats),
            "host_upload_bytes": app.upload_bytes, "host_download_bytes": app.download_bytes,
            "host_upload_calls": app.upload_calls, "host_download_calls": app.download_calls,
            "device_dma_read_bytes": sum(s["dram_read_bytes"] for s in app.stats),
            "device_dma_write_bytes": sum(s["dram_write_bytes"] for s in app.stats),
            "device_stats": app.stats}
