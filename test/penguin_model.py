"""Checked observation adapter for penguin-perfmodel, with static hazard checks."""

from hashlib import sha256
import json
import os
from pathlib import Path
import selectors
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


class PersistentRunner:
    """Amortize process startup; the Rust adapter resets the entire model per request."""

    def __init__(self, binary, out):
        self.binary = Path(binary).resolve()
        self.identity = build_record(self.binary)
        self.out = Path(out)

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=False)
        self.log = (self.out / 'stderr.log').open('w')
        self.process = subprocess.Popen([str(self.binary), '--server'], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.log, text=True)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        return self

    def run(self, command):
        if Path(command[0]).resolve() != self.binary:
            raise ValueError('persistent runner binary differs from selected model')
        self.process.stdin.write(json.dumps(list(map(str, command))) + '\n')
        self.process.stdin.flush()
        if not self.selector.select(timeout=120):
            self.process.kill()
            raise TimeoutError('Penguin model server did not respond within 120 seconds')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'Penguin model server exited; see {self.out}')
        reply = json.loads(line)
        if type(reply.get('ok')) is not bool or not isinstance(reply.get('error'), str):
            raise ValueError('invalid Penguin server response')
        return subprocess.CompletedProcess(command, 0 if reply['ok'] else 1, '', reply['error'])

    def __exit__(self, exc_type, exc, tb):
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                if exc_type is None:
                    raise RuntimeError('Penguin server did not exit after EOF')
            else:
                if exc_type is None and code:
                    raise RuntimeError(f'Penguin model server failed: {code}')
            if exc_type is None and build_record(self.binary) != self.identity:
                raise ValueError('Penguin server binary changed during execution')
        finally:
            self.selector.close()
            self.log.close()
            self.process.stdout.close()


def execute(physical, memory, base, destination, *, launcher=None, image_frame=None):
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
        "image_frame": image_frame,
    }) + "\n")
    command = [str(binary.resolve()), str(destination / "program.bin"), str(destination / "input.bin"),
               str(base), str(destination / "output.bin"), str(destination / "stats.json"),
               "100000000", str(destination / "trace.kanata")]
    if image_frame is not None:
        command.extend(map(str, image_frame))
    result = (subprocess.run(command, capture_output=True, text=True, timeout=120) if launcher is None
              else launcher.run(command))
    (destination / "runner.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"Penguin execution failed; see {destination}: {result.stderr}")
    stats = json.loads((destination / "stats.json").read_text())
    expected_frame = None if image_frame is None else dict(entry_word=image_frame[0], end_word=image_frame[1],
                                                          entry_instructions=2)
    if stats.get('image_frame') != expected_frame:
        raise ValueError('Penguin did not enforce the selected instruction image frame')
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
