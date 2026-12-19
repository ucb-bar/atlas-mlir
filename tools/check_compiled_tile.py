"""Execute a compiled Atlas device image on the CIRCT Arc core and check raw host goldens."""

from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import inspect
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from merlin.contracts import Design
    from merlin.runtime.device_image import DeviceImage
    from xdsl.dialects.builtin import FunctionType


ROOT = Path(__file__).resolve().parents[1]
# Match the selected host launch protocol in runtime/atlas_host.c.
ATLAS_ECALL = 2
CHECK_DIRECTORY = "arc"
_ARC_LOCK = Lock()
sys.path.insert(0, str(ROOT / "python"))

from atlas_mlir_native.layout import pack_bf16_pair_halves, unpack_bf16_pair_halves


def arc_environment(arc):
    """Resolve a Merlin Atlas Arc installation's model and state paths."""
    modelir = Path(arc).resolve() / "mlc-overlay"
    selected = modelir / "runs/circt-arc/atlas"
    return {"ATLAS_MODELIR_ROOT": str(modelir),
            "ATLAS_ARC_MODEL": str(selected / "native_run/libatlas_model.so"),
            "ATLAS_ARC_STATE": str(selected / "outputs/atlas_state.json"),
            "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"]))}


def _platform(*, modelir=None, model=None, state=None, arc=None):
    defaults = arc_environment(arc) if arc is not None else os.environ
    required = (modelir or defaults.get("ATLAS_MODELIR_ROOT"),
                model or defaults.get("ATLAS_ARC_MODEL"), state or defaults.get("ATLAS_ARC_STATE"))
    if not all(required):
        raise ValueError("select an Arc installation or set ATLAS_MODELIR_ROOT, ATLAS_ARC_MODEL and ATLAS_ARC_STATE")
    return tuple(Path(path).resolve(strict=True) for path in required)


def _sha(data):
    return sha256(data).hexdigest()


def _executable_digest(executable):
    with executable.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _frame(abi, inputs, output_buffers):
    if abi.get("schema") != "atlas.oot.tile-abi.v1" or not inputs or not output_buffers:
        raise ValueError("expected a compiled Atlas tile ABI and explicit input and output buffers")
    if (len(abi["inputs"]) != len(inputs) or len(abi["outputs"]) != len(output_buffers)
            or len(inputs) > abi["geometry"]["input_slots"]
            or len(output_buffers) > abi["geometry"]["output_slots"]):
        raise ValueError("buffer counts differ from the compiled Atlas tile ABI")
    preloads, outputs, slots = [], [], []
    for group, buffers in (("inputs", inputs), ("outputs", output_buffers)):
        for index, (slot, data) in enumerate(zip(abi[group], buffers, strict=True)):
            address = slot["address"]
            if (type(address) is not int or address % 2048 or not 0 <= address <= 2**32 - 2048
                    or slot["index"] != index or slot["bytes"] != len(data)):
                raise ValueError(f"{group}[{index}] differs from its compiled byte extent or device slot")
            slots.append(address)
            layout = slot["dtype"], slot["layout"], len(data)
            if layout == ("fp8_e4m3fn", "row_major", 1024):
                (preloads if group == "inputs" else outputs).append((address, data))
            elif layout == ("bf16", "bf16_column_halves", 2048):
                physical = pack_bf16_pair_halves(data)
                if group == "outputs":
                    outputs.append((address, physical))
                else:
                    preloads.append((address, physical))
            else:
                raise ValueError(f"unsupported {group}[{index}] Atlas tile layout {layout}")
    base, end = min(slots), max(slots) + 2048
    # Arc models a 1 MiB wrapping DRAM aperture. Keep a single, unaliased frame.
    if len(set(slots)) != len(slots) or base // (1 << 20) != (end + 31) // (1 << 20):
        raise ValueError("compiled slots overlap or cross the Arc DRAM aperture")
    guards = [(address + len(data), bytes([0x5a]) * (2048 - len(data)))
              for address, data in (*preloads, *outputs) if len(data) < 2048]
    guards.append((end, bytes([0x5a]) * 32))
    return preloads, outputs, guards


def _run_arc(modelir, model, state, words, memory, max_cycles):
    # The installed cosim harness loads its interface inventory relative to its source root.
    previous = Path.cwd()
    sys.path.insert(0, str(modelir))
    try:
        os.chdir(modelir)
        from mlc.backends import cosim_atlas

        original = cosim_atlas.CosimCore

        class AtlasCore(original):
            def peek(self, signal):
                if signal == "io_halted" and not self.has(signal):
                    signal = "scalar/halt_now"
                return super().peek(signal)

            def poke(self, signal, value):
                # Older selected elaborations omit these unused TileLink fields.
                if signal in ("io_dmaTL_d_bits_opcode", "io_dmaTL_d_bits_size") and not self.has(signal):
                    return
                return super().poke(signal, value)

        options = {}
        if "halt_signal" in inspect.signature(cosim_atlas.run_program).parameters:
            options["halt_signal"] = "scalar/halt_now"
        cosim_atlas.CosimCore = AtlasCore
        try:
            return cosim_atlas.run_program(model, state, words, preload=memory, max_cycles=max_cycles, **options)
        finally:
            cosim_atlas.CosimCore = original
    finally:
        os.chdir(previous)
        sys.path.remove(str(modelir))


def _execute(mappings, raw, abi, inputs, output_buffers, *, modelir, model, state, max_cycles):
    if not raw or len(raw) % 4 or len(raw) > abi["geometry"]["imem_bytes"]:
        raise ValueError("invalid instruction stream length for the compiled instruction memory")
    _check_operands(mappings, abi, inputs)
    init, outputs, guards = _frame(abi, inputs, output_buffers)
    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    # The Arc harness temporarily changes the process working directory and CosimCore class.
    with _ARC_LOCK:
        result = _run_arc(modelir, model, state, words, [*init, *outputs, *guards], max_cycles)
    physical = [result.slave.captured(address, len(initial)) for address, initial in outputs]
    preserved = all(result.slave.captured(addr, len(data)) == data for addr, data in [*init, *guards])
    completed = result.halted and result.halt_reason == ATLAS_ECALL
    return result, physical, preserved, completed


def _mappings(record):
    return tuple(record["mappings"]) if "mappings" in record else (record["mapping"],)


def _logical_output(slot, data):
    return unpack_bf16_pair_halves(data) if slot["dtype"] == "bf16" else data


def _check_operands(mappings, abi, inputs):
    if "mxu0_matmul" in mappings and any(
        (code & 0x78) == 0x78 for slot, operand in zip(abi["inputs"], inputs, strict=True)
        if slot["dtype"] == "fp8_e4m3fn" for code in operand
    ):
        raise ValueError("FP8 exponent 15 is outside the pinned MXU0 operand domain")


def _execute_penguin(executable, code, abi, inputs, outputs, max_cycles, timeout):
    """Run one pinned device image through Penguin's native binary interface."""
    from merlin.common import cpu_pool

    initial, written, guards = _frame(abi, inputs, outputs)
    base = min(address for address, _ in (*initial, *written, *guards))
    end = max(address + len(data) for address, data in (*initial, *written, *guards))
    frame = bytearray(end - base)
    for address, data in (*initial, *written, *guards):
        frame[address - base:address - base + len(data)] = data
    with tempfile.TemporaryDirectory(prefix="atlas-penguin-") as directory:
        root = Path(directory)
        (root / "program.bin").write_bytes(code)
        (root / "input.bin").write_bytes(frame)
        command = [str(executable), "program.bin", "--interlocked", "--max-cycles", str(max_cycles),
                   "--dram", f"input.bin@{base}", "--dump-dram", f"output.bin@{base}:{len(frame)}",
                   "--json", "timing.json"]
        with cpu_pool.slot(1, label="Atlas Penguin image"):
            result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=timeout,
                                    env=cpu_pool.child_env(), check=False)
        if result.returncode:
            raise ValueError(f"Atlas Penguin model failed: {result.stderr[-2000:]}")
        timing = json.loads((root / "timing.json").read_text())
        if (timing.get("stop") != "halt" or timing.get("halt") != "ecall" or timing.get("error") is not None
                or timing.get("hardware") != "atlas" or timing.get("numerics") != "rtl"
                or type(timing.get("cycles")) is not int or timing["cycles"] < 1):
            raise ValueError("Atlas Penguin model has no completed RTL-numerics timing result")
        memory = (root / "output.bin").read_bytes()
    if len(memory) != len(frame):
        raise ValueError("Atlas Penguin model returned a different DRAM frame")

    def read(address, size):
        return memory[address - base:address - base + size]

    if any(read(address, len(data)) != data for address, data in (*initial, *guards)):
        raise ValueError("Atlas Penguin image changed an input or guard")
    return [read(address, len(data)) for address, data in written], timing


def bind_image(
    image: DeviceImage, signature: FunctionType, *, design: Design,
    modelir: Path | None = None, model: Path | None = None, state: Path | None = None,
    arc: Path | None = None, native_bin: Path | None = None, max_cycles: int = 20000,
    penguin: Path | None = None, penguin_sha256: str | None = None, timeout: float = 120,
):
    """Bind one compiled image to a selected Atlas execution platform."""
    from atlas_mlir_native.tile_abi import TileABI

    if (penguin is None) != (penguin_sha256 is None):
        raise ValueError("select a Penguin executable with its expected SHA-256")
    if penguin is None:
        modelir, model, state = _platform(modelir=modelir, model=model, state=state, arc=arc)
    else:
        if any(option is not None for option in (arc, modelir, model, state)) or timeout <= 0:
            raise ValueError("select one Atlas platform and a positive timeout")
        penguin = Path(penguin).resolve(strict=True)
        if not penguin.is_file() or _executable_digest(penguin) != penguin_sha256:
            raise ValueError("Atlas Penguin model differs from its executable pin")
    native_bin = Path(native_bin or os.environ.get("ATLAS_OOT_BIN_DIR", ROOT / "build/bin"))
    mappings = _mappings(image.record)
    matrix = tuple(mapping for mapping in mappings if mapping in design.software["mappings"])
    geometry = TileABI.selected(design, native_bin, **({"mapping": matrix[0]} if matrix else {}))
    if any(TileABI.selected(design, native_bin, mapping=mapping) != geometry for mapping in matrix[1:]):
        raise ValueError("Atlas image mappings disagree on their native tile ABI")
    encoding = image.record["device_image"]
    word_count = encoding["word_count"]
    if encoding.get("format", "raw-le32") != "raw-le32":
        raise ValueError("Atlas requires a raw-le32 device image")
    if (image.abi.get("schema") != "atlas.oot.tile-abi.v1" or max_cycles < 1
            or len(image.code) != 4 * word_count or len(image.code) > geometry.imem_bytes):
        raise ValueError("invalid Atlas device image or ABI")
    fields = ("tile_m", "tile_n", "tile_k", "register_bytes", "result_registers",
              "input_slots", "output_slots", "imem_bytes")
    for name in fields:
        if image.abi["geometry"][name] != getattr(geometry, name):
            raise ValueError(f"Atlas ABI geometry differs from the spec: {name}")
    check_signature(image.abi, signature, geometry, mappings)
    outputs = [bytes([0xa5]) * slot["bytes"] for slot in image.abi["outputs"]]

    def logical(values):
        return [_logical_output(slot, value)
                for value, slot in zip(values, image.abi["outputs"], strict=True)]

    def invoke(arguments, context):
        if penguin is not None:
            _check_operands(mappings, image.abi, arguments)
            values, timing = _execute_penguin(penguin, image.code, image.abi, arguments, outputs, max_cycles, timeout)
            if callable(context):
                context(timing | {"engine": "penguin", "executable_sha256": penguin_sha256,
                                  "image_sha256": image.record["device_image"]["sha256"]})
            return logical(values)
        _, values, preserved, completed = _execute(
            mappings, image.code, image.abi, arguments, outputs,
            modelir=modelir, model=model, state=state, max_cycles=max_cycles,
        )
        if not preserved or not completed:
            raise ValueError("Atlas image failed to complete or changed an input or guard")
        return logical(values)

    return invoke


def check_signature(abi, signature, geometry, mappings):
    """Compare the declared MLIR tensor boundaries with the physical Atlas ABI."""
    from xdsl.dialects.builtin import NoneAttr, TensorType

    for group, types in (("inputs", signature.inputs), ("outputs", signature.outputs)):
        for slot, tensor in zip(abi[group], types, strict=True):
            if not isinstance(tensor, TensorType) or not isinstance(tensor.encoding, NoneAttr):
                raise ValueError("Atlas device ABI expects ordinary ranked tensors")
            if slot["dtype"] == "fp8_e4m3fn":
                expected = ("f8E4M3FN", (geometry.tile_m, geometry.tile_k), geometry.register_bytes, "row_major")
            else:
                expected = ("bf16", (geometry.tile_m, geometry.tile_n), geometry.result_bytes, "bf16_column_halves")
                if (slot["dtype"] != "bf16" or group == "inputs"
                        and not set(mappings).intersection(("mxu1_matmul", "relu", "pack_fp8"))):
                    raise ValueError(f"unsupported Atlas buffer type for {mappings}: {slot['dtype']}")
            actual = (str(tensor.element_type), tensor.get_shape(), slot["bytes"], slot["layout"])
            if actual != expected:
                raise ValueError(f"Atlas {group} tensor and image layout disagree: {actual}")


def check(compiled, inputs, goldens, out, *, modelir=None, model=None, state=None, arc=None, max_cycles=20000):
    modelir, model, state = _platform(modelir=modelir, model=model, state=state, arc=arc)
    record_path = compiled / "compile.json"
    record_bytes = record_path.read_bytes()
    record = json.loads(record_bytes)
    if record.get("schema") != "merlin.oot.compile" or not isinstance(record.get("device_image"), dict):
        raise ValueError("expected a native Atlas OOT compile receipt")
    image = record["device_image"]
    if (image.get("path"), image.get("abi")) != ("program.bin", "abi.json"):
        raise ValueError("expected the Atlas program.bin and abi.json device image")
    if image.get("format", "raw-le32") != "raw-le32":
        raise ValueError("Atlas requires a raw-le32 device image")
    raw, abi_bytes = ((compiled / name).read_bytes() for name in (image["path"], image["abi"]))
    if (_sha(raw) != image.get("sha256") or _sha(abi_bytes) != image.get("abi_sha256")
            or not raw or len(raw) % 4 or len(raw) // 4 != image.get("word_count")):
        raise ValueError("image or ABI disagrees with its native compile receipt")
    abi = json.loads(abi_bytes)
    # The checker poisons destinations with bytes that differ from the expected output.
    poison = [bytes(value ^ 255 for value in expected) for expected in goldens]
    result, outputs, preserved, completed = _execute(
        _mappings(record), raw, abi, inputs, poison,
        modelir=modelir, model=model, state=state, max_cycles=max_cycles,
    )
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (physical, expected) in enumerate(zip(outputs, goldens, strict=True)):
        slot = abi["outputs"][index]
        logical = _logical_output(slot, physical)
        (out / f"result-{index}.physical.bin").write_bytes(physical)
        path = out / f"result-{index}.bin"
        path.write_bytes(logical)
        width = 2 if slot["dtype"] == "bf16" else 1
        units = "bf16_words" if width == 2 else "fp8_codes"
        mismatches = [i // width for i in range(0, len(expected), width)
                      if logical[i:i + width] != expected[i:i + width]]
        rows.append({"result": path.name, units: len(expected) // width, "mismatches": len(mismatches),
                     "first_mismatches": mismatches[:8], "sha256": _sha(logical), "golden_sha256": _sha(expected)})
    receipt = {"schema": "atlas.oot.arc_verification.v1", "passed": completed and preserved and not any(
        row["mismatches"] for row in rows), "compile_sha256": _sha(record_bytes), "image_sha256": _sha(raw),
        "input_sha256": [_sha(data) for data in inputs], "arc_model_sha256": _sha(model.read_bytes()),
        "arc_state_sha256": _sha(state.read_bytes()), "halted": result.halted, "core_cycles": result.cycles,
        "halt_reason": result.halt_reason,
        "dma_read_beats": result.reads, "dma_write_beats": result.writes, "inputs_and_guards_preserved": preserved,
        "outputs": rows}
    (out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("--argument", action="append", type=Path, required=True, help="raw ABI-ordered input buffer")
    parser.add_argument("--golden", action="append", type=Path, required=True, help="row-major host golden")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modelir", type=Path, default=os.environ.get("ATLAS_MODELIR_ROOT"))
    parser.add_argument("--arc-model", type=Path, default=os.environ.get("ATLAS_ARC_MODEL"))
    parser.add_argument("--arc-state", type=Path, default=os.environ.get("ATLAS_ARC_STATE"))
    parser.add_argument("--max-cycles", type=int, default=20000)
    args = parser.parse_args()
    if not all((args.modelir, args.arc_model, args.arc_state)) or args.max_cycles < 1:
        parser.error("supply the ModelIR root, Arc model, Arc state, and a positive cycle bound")
    try:
        receipt = check(args.compiled, [path.read_bytes() for path in args.argument],
                        [path.read_bytes() for path in args.golden], args.out, modelir=args.modelir.resolve(strict=True),
                        model=args.arc_model.resolve(strict=True), state=args.arc_state.resolve(strict=True),
                        max_cycles=args.max_cycles)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"Atlas Arc tile check: {exc}\n")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
