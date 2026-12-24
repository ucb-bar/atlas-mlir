"""Check an Atlas OOT image using the pinned Penguin binary and a captured oracle."""

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_compiled_tile import _check_operands, _frame, _mappings, validate_image
from atlas_mlir.exactness.penguin_model import IMAGE_MAX_CYCLES, bus_target, verify_runner
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.oot.grading.image_panel import load_panel, result_record
from merlin.runtime.device_image import DeviceImage
from merlin.verification.numerical import load_program


def check(image, arguments, goldens, destination, *, runner, runner_sha256, interlocked=False, timeout=120, design=None,
          signature=None):
    runner = Path(runner).resolve(strict=True)
    if verify_runner(runner) != runner_sha256:
        raise ValueError("Penguin runner differs from the selected panel")
    if signature is not None:
        if design is None:
            raise ValueError("an Atlas image signature needs its design")
        mappings = validate_image(image, signature, design)
    else:
        encoding = image.record["device_image"]
        if encoding.get("format", "raw-le32") != "raw-le32":
            raise ValueError("Atlas requires a raw-le32 device image")
        capacity = image.abi["geometry"]["imem_bytes"]
        if (not image.code or len(image.code) % 4 or len(image.code) > capacity
                or design is not None and capacity != design.software["configuration"]["imem_bytes"]
                or encoding.get("word_count") != len(image.code) // 4):
            raise ValueError("Atlas image exceeds its instruction memory contract")
        mappings = _mappings(image.record)
    _check_operands(mappings, image.abi, arguments, design)
    preloads, poisoned, guards = _frame(image.abi, arguments, [bytes(b ^ 255 for b in data) for data in goldens])
    _, outputs, _ = _frame(image.abi, arguments, goldens)
    base = min(address for address, _ in [*preloads, *poisoned, *guards])
    end = max(address + len(data) for address, data in [*preloads, *poisoned, *guards])
    kind, offset = bus_target(base, end - base)
    initial = bytearray([0x5A]) * (end - base)
    for address, data in [*preloads, *poisoned, *guards]:
        initial[address - base:address - base + len(data)] = data
    expected = initial.copy()
    for address, data in outputs:
        expected[address - base:address - base + len(data)] = data

    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    code, memory, dump = (destination / name for name in ("program.bin", "initial.bin", "final.bin"))
    report = destination / "penguin.json"
    code.write_bytes(image.code)
    memory.write_bytes(initial)
    argv = [str(runner), str(code), f"--{kind}", f"{memory}@{offset}", f"--dump-{kind}", f"{dump}@{offset}:{len(initial)}",
            "--json", str(report), "--max-cycles", str(IMAGE_MAX_CYCLES)]
    if interlocked:
        argv.append("--interlocked")
    with (destination / "penguin.log").open("w") as log:
        result = subprocess.run(argv, cwd=destination, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, timeout=timeout)
    stats = json.loads(report.read_text()) if report.is_file() else {}
    actual = dump.read_bytes() if dump.is_file() else b""
    correct = actual == expected
    finished = (result.returncode == 0 and stats.get("error") is None
                and stats.get("stop") == "halt" and stats.get("halt") == "ecall")
    compatible = stats.get("hardware") == "atlas" and stats.get("numerics") == "rtl"
    timed = type(stats.get("cycles")) is int and stats["cycles"] > 0
    passed = correct and finished and compatible and timed
    summary = "exact, completed Atlas image" if passed else (stats.get("error") or
              "Atlas image did not finish with exact outputs and preserved memory")
    receipt = {"passed": passed, "summary": summary, "cycles": stats["cycles"] if passed else None,
               "engine": "penguin-perfmodel", "timing_scope": "device", "interlocked": interlocked,
               "runner_sha256": runner_sha256, "compile_sha256": image.compile_sha256,
               "image_sha256": sha256_bytes(image.code), "golden_sha256": [sha256_bytes(g) for g in goldens],
               "expected_memory_sha256": sha256_bytes(expected),
               "actual_memory_sha256": sha256_bytes(actual), "memory_exact": correct, "completed": finished,
               "exit": result.returncode, "model": stats}
    write_pretty_json(destination / "verification.json", receipt)
    return receipt


def handwritten(panel, lowered, binaries, runner, out, *, interlocked, timeout, full_pipeline=False):
    """Evaluate the pinned handwritten scheduling pipeline on identical virtual programs.

    The virtual IR and ABI come from a trusted frontend replay. The handwritten
    checkout owns allocation, timing and encoding. This measures the physical
    compilation boundary alone.
    """
    record, cases = load_panel(panel)
    opt, emit = (binaries.resolve() / name for name in ("atlas-opt", "atlas-emit"))
    if not opt.is_file() or not emit.is_file():
        raise FileNotFoundError("the handwritten atlas-opt and atlas-emit are required")
    out.mkdir(parents=True, exist_ok=False)
    pipeline = (["--atlas-compile"] if full_pipeline else
                ["--atlas-compile-verify", "--atlas-compile-spill", "--atlas-compile-lower", "--atlas-compile-time"])
    results = {}
    for name, (interface, bundle, program) in cases.items():
        compiled = lowered / name / "compiled"
        receipt = compiled / "compile.json"
        declaration = json.loads(receipt.read_text())
        if declaration["input_sha256"] != sha256_file(interface):
            raise ValueError(f"{name}: virtual program was compiled from another interface")
        abi = compiled / declaration["device_image"]["abi"]
        if sha256_file(abi) != declaration["device_image"]["abi_sha256"]:
            raise ValueError(f"{name}: virtual program ABI changed")
        data = load_program(bundle, program, io_only=True)
        destination = out / name
        destination.mkdir()
        machine = destination / "machine.mlir"
        argv = [str(opt), str(compiled / "virtual.mlir"), *pipeline, "-o", str(machine)]
        subprocess.run(argv, cwd=destination, check=True, timeout=timeout)
        words = subprocess.check_output([str(emit), str(machine)], cwd=destination, text=True, timeout=timeout)
        program_words = [int(word, 16) for word in words.split()]
        code = b"".join(struct.pack("<I", word) for word in program_words)
        baseline = DeviceImage({"device_image": {"word_count": len(program_words)}},
                               json.loads(abi.read_text()), code, sha256_file(machine))
        results[name] = check(baseline, [array.tobytes() for array in data.arguments],
                              [array.tobytes() for array in data.goldens], destination / "execution",
                              runner=runner, runner_sha256=record["runner_sha256"], interlocked=interlocked,
                              timeout=timeout)
    answer = result_record(panel, Path(__file__), record["runner_sha256"], results, interlocked=interlocked)
    answer["baseline"] = {"boundary": "atlas-virtual-to-binary", "pipeline": pipeline,
                          "tools_sha256": {tool.name: sha256_file(tool) for tool in (opt, emit)}}
    write_pretty_json(out / "verification.json", answer)
    return answer


def main():
    parser = argparse.ArgumentParser(description=handwritten.__doc__)
    for name in ("panel", "lowered", "binaries", "runner", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--interlocked", action="store_true")
    parser.add_argument("--full-pipeline", action="store_true", help="include the handwritten virtual scheduler")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    result = handwritten(args.panel, args.lowered.resolve(), args.binaries, args.runner, args.out.resolve(),
                         interlocked=args.interlocked, timeout=args.timeout, full_pipeline=args.full_pipeline)
    print(args.out / "verification.json")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
