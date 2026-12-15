"""Run directed BF16 quantizers with the phase 1 host C output as the oracle."""
import json
import os
from pathlib import Path
import struct
import subprocess

import penguin_model
import pytest

EXAMPLES = Path(__file__).parent / "examples"
BIN = Path(os.environ.get("ATLAS_OOT_BIN_DIR", "build/bin"))
CASES = json.loads((EXAMPLES / "vector_quantize_oracle.json").read_text())


@pytest.mark.parametrize("name", CASES)
def test_directed_vectors_exponents_padding_and_guards(name):
    check(name, (EXAMPLES / f"vector_quantize_{name}.mlir").read_text())


def check(name, program):
    case = CASES[name]
    machine = subprocess.check_output([BIN / "atlas-opt", "--atlas-compile-schedule",
                                       "--atlas-compile-unscheduled", "-"], input=program, text=True)
    subprocess.run([BIN / "atlas-opt", "--verify-atlas-generated-schedule",
                    "--verify-atlas-machine-stream", "--verify-atlas-timing"],
                   input=machine, text=True, check=True, stdout=subprocess.DEVNULL)
    emitted = json.loads(subprocess.check_output([BIN / "atlas-emit", "--program-json", "-"],
                                                 input=machine, text=True))
    binary = b"".join(struct.pack("<I", row["word_u32"]) for row in emitted["instructions"])

    directed = [0, 0x8000, 1, 127, 128, 0x3f88, 0x3f98, 0x3ff8, 0x7f7f, 0xff7f]
    if name != "finite_head_block":
        directed.extend([0x7f80, 0xff80, 0x7fc1, 0xffff])
    count = case["count"]
    raw = b"".join(struct.pack("<H", directed[i % len(directed)]) for i in range(count))
    initial = bytearray(b"\xa5" * (case["workspace_bytes"] + 64))
    initial[:case["input_bytes"]] = raw.ljust(case["input_bytes"], b"\0")
    wanted = bytearray(initial)
    code, exponent = case["code_offset"], case["exponent_offset"]
    wanted[code:exponent] = bytes.fromhex(case["codes"]).ljust(exponent - code, b"\0")
    wanted[exponent:case["workspace_bytes"]] = bytes.fromhex(case["exponents"]).ljust(case["exponent_bytes"], b"\0")

    run, actual = penguin_model.run_at(binary, 0x90000000, initial, max_cycles=100_000, interlocked=True)
    assert run.halted and run.halt in ("ecall", "ebreak"), (run.stop, run.halt, run.error)
    assert actual == wanted
