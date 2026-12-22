"""Run generated host C callbacks against the unchanged instruction model."""

from __future__ import annotations

import ctypes as ct
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch


READ = ct.CFUNCTYPE(ct.c_uint32, ct.c_void_p, ct.c_size_t)
WRITE = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_size_t, ct.c_uint32)
MEMORY = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t)
MODEL_PIN = "b97b2f5a97e432141c4ef8504bec396651d77a8f"


def authenticate_model(root):
    result = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if not (name == "npu_model" or name.startswith("npu_model.")) or not filename:
            continue
        path = Path(filename)
        relative = path.relative_to(root)
        payload = path.read_bytes()
        pinned = subprocess.check_output(["git", "-C", str(root), "cat-file", "blob",
                                          f"{MODEL_PIN}:{relative}"])
        if payload != pinned:
            raise AssertionError("instruction-model source differs from pin")
        result[str(relative)] = sha256(payload).hexdigest()
    if not result:
        raise AssertionError("model source inventory is empty")
    return result


def output_ranges(plan, base, memory_bytes):
    """Validate the exact publication's mutable DRAM windows."""
    if plan.get("schema") != "atlas.oot.tile-abi.v1":
        raise AssertionError("unknown device plan schema")
    if "output_addresses" in plan:
        size = plan.get("output_bytes")
        addresses = plan["output_addresses"]
        if type(size) is not int or size <= 0 or not isinstance(addresses, list) or not addresses:
            raise AssertionError("invalid published device output footprint")
        ranges = [(address-base, address-base+size) for address in addresses if type(address) is int]
        if len(ranges) != len(addresses):
            raise AssertionError("invalid published device output address")
    else:
        raise AssertionError("unknown generated device output footprint")
    if any(key in plan for key in ("status_address", "status_bytes", "exponent_addresses", "exponent_buffer_bytes")):
        raise AssertionError("unknown restoration buffer schema")
    for first, last in ranges:
        if not 0 <= first < last <= memory_bytes:
            raise AssertionError("published output footprint leaves device memory")
    return tuple(sorted(ranges))



def active_dram_prefix(plan, base, memory_bytes):
    """Bound the original interpreter to declared inputs, outputs, and scratch."""
    mutable = output_ranges(plan,base,memory_bytes)
    ends = [last for _,last in mutable]
    addresses = plan.get('input_addresses')
    sizes = plan.get('input_payload_bytes')
    if sizes is None:
        sizes = plan.get('input_buffer_bytes')
    if (not isinstance(addresses,list) or not isinstance(sizes,list) or len(addresses)!=len(sizes)):
        raise AssertionError('compact execution needs every declared input payload size')
    inputs = list(zip(addresses,sizes,strict=True))
    for address,size in inputs:
        if type(address) is not int or type(size) is not int or size <= 0 or not base <= address < address+size <= base+memory_bytes:
            raise AssertionError('declared input footprint leaves device memory')
        ends.append(address-base+size)
    return max(ends)


def check_immutable_memory(before, after, ranges):
    if len(before) != len(after):
        raise AssertionError("functional execution changed the device memory size")
    cursor = 0
    for first, last in ranges:
        if before[cursor:first] != after[cursor:first]:
            raise AssertionError("device changed memory outside its declared outputs and scratch")
        cursor = max(cursor, last)
    if before[cursor:] != after[cursor:]:
        raise AssertionError("device changed memory outside its declared outputs and scratch")


class ModelRuntime:
    def __init__(self, atlas_root: Path, model_root: Path, images: list[bytes], output: Path,
                 *, memory_bytes=262144, memory_base=None, image_plans=None, max_cycles=100000):
        if type(memory_bytes) is not int or memory_bytes <= 0:
            raise ValueError("memory_bytes must be a positive integer")
        if memory_base is not None and (type(memory_base) is not int or memory_base < 0):
            raise ValueError("memory_base must be a nonnegative integer")
        from npu_model.configs import isa_definition as isa
        from npu_model.configs.hardware.default import DefaultHardwareConfig
        from npu_model.logging import LoggerConfig
        from npu_model.simulation import Simulation
        from npu_model.software.program import InstantiableProgram
        from tools.check_program_decode import decode_binary
        from tools.model_instructions import model_instruction

        self.authenticate = authenticate_model
        self.model_root = model_root
        self.before = self.authenticate(model_root)
        self.isa, self.config_type = isa, DefaultHardwareConfig
        self.logger_type, self.simulation_type = LoggerConfig, Simulation
        self.program_type, self.model_instruction = InstantiableProgram, model_instruction
        self.inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
        self.images = {sha256(raw).hexdigest(): (raw, decode_binary(self.inventory, raw)) for raw in images}
        self.image_plans = image_plans or {}
        self.max_cycles = max_cycles
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        self.memory = bytearray([0xa5]) * memory_bytes
        self.imem = {}
        self.starts, self.polls, self.running = 0, 0, False
        self.errors, self.launches, self.transfers = [], [], []
        self.base = 0x90000000 if memory_base is None else memory_base
        self.callbacks = READ(self.read), WRITE(self.write), MEMORY(self.put), MEMORY(self.get)

    def read(self, _, address):
        if address == 0x40004:
            return self.starts
        if address != 0x40008:
            self.errors.append(f"unexpected CSR read {address:#x}")
            return 3
        if not self.running:
            return 5
        self.polls += 1
        if self.polls == 1:
            return 0
        self.running = False
        return 3 if self.errors else 5

    def write(self, _, address, word):
        if 0x20000 <= address < 0x40000:
            if address == 0x20000:
                self.imem.clear()
            self.imem[(address - 0x20000) // 4] = word
            return
        if address != 0x40018 or word != 1 or self.running:
            self.errors.append(f"unexpected launch CSR {address:#x}:{word}")
            return
        self.starts += 1
        self.polls, self.running = 0, True
        try:
            raw = b"".join(self.imem[index].to_bytes(4, "little") for index in range(len(self.imem)))
            digest = sha256(raw).hexdigest()
            if digest not in self.images or self.images[digest][0] != raw:
                raise AssertionError("launched image differs from compiled publication")
            decoded = self.images[digest][1]
            program = self.program_type([self.model_instruction(row, self.inventory, self.isa)
                                         for row in decoded["instructions"]])
            program.dram_base = self.base
            initial = bytes(self.memory)
            program.memory_regions = [(0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))]
            config = self.config_type()
            config.arch_state_config = replace(config.arch_state_config, numerics="rtl",
                                               randomize_init=True, init_seed=217)
            simulation = self.simulation_type(config, self.logger_type(
                filename=str(self.output / f"launch-{self.starts}.json")), program, verbose=False)
            state = simulation.core.arch_state
            try:
                state.vmem.fill_(0xcd)
                simulation.run(max_cycles=self.max_cycles)
                stats = simulation.get_stats()
                if not state.halted or stats.runtime_errors:
                    raise AssertionError("generated image failed to halt without runtime errors")
                actual = bytes(state.read_dram(self.base, len(self.memory)).tolist())
                if digest in self.image_plans:
                    plan = self.image_plans[digest]
                    ranges = output_ranges(plan, self.base, len(initial))
                    check_immutable_memory(initial, actual, ranges)
                self.memory[:] = actual
                self.launches.append({"index": self.starts, "image_sha256": digest,
                                      "cycles": stats.cycles,
                                      "memory_before_sha256": sha256(initial).hexdigest(),
                                      "memory_after_sha256": sha256(self.memory).hexdigest()})
            finally:
                state.close()
        except Exception as error:
            self.errors.append(repr(error))

    def _transfer(self, operation, address, value, count):
        if self.running:
            raise AssertionError("host memory transfer precedes device completion")
        offset = address - self.base
        if offset < 0 or count < 0 or offset + count > len(self.memory):
            raise AssertionError("host transfer exceeds declared memory")
        if operation == "write":
            payload = ct.string_at(value, count)
            self.memory[offset:offset + count] = payload
        else:
            payload = bytes(self.memory[offset:offset + count])
            ct.memmove(value, payload, count)
        index = len(self.transfers)
        member = f"transfer-{index}.bin"
        (self.output / member).write_bytes(payload)
        self.transfers.append({"index": index, "operation": operation, "address": address,
                               "bytes": count, "after_launch": self.starts,
                               "sha256": sha256(payload).hexdigest(), "path": member})

    def put(self, _, address, value, count):
        try:
            self._transfer("write", address, value, count)
            return 0
        except Exception as error:
            self.errors.append(repr(error))
            return 1

    def get(self, _, address, value, count):
        try:
            self._transfer("read", address, value, count)
            return 0
        except Exception as error:
            self.errors.append(repr(error))
            return 1

    def finish(self):
        after = self.authenticate(self.model_root)
        if any(after.get(key) != value for key, value in self.before.items()):
            self.errors.append("instruction-model source changed during execution")
        record = {"numerics": "rtl", "model_source_sha256": after, "errors": self.errors,
                  "launches": self.launches, "transfers": self.transfers,
                  "total_cycles": sum(item["cycles"] for item in self.launches)}
        (self.output / "runtime.json").write_text(json.dumps(record, indent=2) + "\n")
        if self.errors:
            raise AssertionError(self.errors)
        return record
