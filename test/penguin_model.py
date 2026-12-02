"""Checked observation adapter for penguin-perfmodel, with static hazard checks."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


def build_record(binary):
    binary = Path(binary).resolve()
    record = json.loads(binary.with_name("build.json").read_text())
    if (record.get("schema") != "atlas.penguin-runner-build.v1"
            or record.get("binary_sha256") != sha256(binary.read_bytes()).hexdigest()
            or (record.get("hardware"), record.get("numerics"), record.get("interlocks"))
            != ("atlas", "rtl", "none")):
        raise ValueError("Penguin runner build identity is missing or differs from its binary")
    return record


def execute(physical, memory, base, destination):
    binary = Path(os.environ["ATLAS_RUST_NPU_MODEL"])
    build_record(binary)
    destination.mkdir(parents=True)
    program = b"".join(row["word_u32"].to_bytes(4, "little") for row in physical["instructions"])
    (destination / "program.bin").write_bytes(program)
    (destination / "input.bin").write_bytes(memory)
    # Keep the raw input image and physical words available to the shared audit.
    (destination / "program.json").write_text(json.dumps({
        "words": [row["word_u32"] for row in physical["instructions"]],
        "simulator": "penguin-perfmodel", "memory_base": base, "memory_bytes": len(memory),
    }) + "\n")
    result = subprocess.run([str(binary.resolve()), str(destination / "program.bin"),
                             str(destination / "input.bin"), str(base), str(destination / "output.bin"),
                             str(destination / "stats.json"), "100000000", str(destination / "trace.kanata")],
                            capture_output=True, text=True, timeout=120)
    (destination / "runner.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"Penguin execution failed; see {destination}: {result.stderr}")
    stats = json.loads((destination / "stats.json").read_text())
    if (stats.get("schema") != "atlas.penguin-run.v1" or not stats.get("completed")
            or stats.get("stop") != "Halt(Ecall)"
            or (stats.get("hardware"), stats.get("numerics"), stats.get("interlocks")) != ("atlas", "rtl", "none")):
        raise ValueError(f"Penguin did not complete under the required contract: {stats}")
    actual = (destination / "output.bin").read_bytes()
    if len(actual) != len(memory):
        raise ValueError("Penguin returned the wrong memory span")
    state = destination / "state"
    state.mkdir()
    first = base - base % 4096
    padded = bytes(base - first) + actual
    padded += bytes(-len(padded) % 4096)
    for offset in range(0, len(padded), 4096):
        (state / f"dram_{first + offset:016x}.bin").write_bytes(padded[offset:offset + 4096])
    return actual, stats
