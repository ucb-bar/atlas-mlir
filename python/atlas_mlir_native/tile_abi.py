"""Bind the selected mapping and register spans to the native Atlas tile ABI."""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

MAPPINGS = {"sa": "mxu0_matmul", "ipt": "mxu1_matmul"}
MAPPING = MAPPINGS["ipt"]
UNITS = {"mxu0_matmul": "mxu0", "mxu1_matmul": "mxu1"}


@dataclass(frozen=True)
class TileABI:
    tile_m: int
    tile_n: int
    tile_k: int
    register_bytes: int
    result_registers: int
    input_slots: int
    output_slots: int
    imem_bytes: int
    input_base: int

    @property
    def result_bytes(self):
        return self.register_bytes * self.result_registers

    def segments(self, k):
        """One FP8 A slot and W slot per panel, plus the preceding BF16 seed on reentry."""
        if k <= 0:
            raise ValueError("positive reduction length required")
        remaining = (k + self.tile_k - 1) // self.tile_k
        seeded = False
        while remaining:
            panels = min((self.input_slots - int(seeded)) // 2, remaining)
            if panels < 1:
                raise ValueError("Atlas ABI window cannot hold both operands and a live BF16 seed")
            yield panels, seeded
            remaining -= panels
            seeded = True

    @classmethod
    def selected(cls, design, binaries, *, mapping=MAPPING):
        emitter = Path(binaries) / "atlas-emit"
        if not emitter.is_file():
            raise ValueError(f"build the Atlas native compiler to query its selected boundary ABI: {emitter}")
        native = json.loads(subprocess.check_output([emitter, "--tile-abi"], text=True))
        return cls.derive(design, native, mapping=mapping)

    @classmethod
    def derive(cls, design, native, *, mapping=MAPPING):
        if mapping not in UNITS:
            raise ValueError(f"no native tile ABI for {mapping}")
        binding = design.software["mappings"][mapping]
        policy = design.reduction_policy(mapping)
        m, n, k = binding["tile"]
        cfg = design.software["configuration"]
        mem = design.memory(binding["operand_storage"])
        reduction = design.numerics["reductions"][binding["reduction"]]
        formats = design.numerics["formats"]
        operand, acc = (formats[reduction[key]] for key in ("operand", "accumulator"))
        if (
            (m, n, k) != (native["tile_side"],) * 3
            or cfg["tile"] != k
            or (mapping == MAPPING and policy["accumulation"]["instruction_k"] != k)
            or not binding["transpose_weights"]
            or operand["name"] != "fp8.e4m3.raw"
            or acc["name"] != "bf16.raw"
        ):
            raise ValueError(
                f"selected tile geometry or numerical format differs from the native {mapping} encoding"
            )

        stages = {item["role"]: item["instruction"] for item in binding["stages"]}
        catalog = {item["id"]: item for item in design.isa["instructions"]}

        def register(role, file):
            fields = [x for x in catalog[stages[role]]["register_operands"] if x["register_file"] == file]
            if len(fields) != 1:
                raise ValueError(f"{mapping} {role} needs one {file} binding")
            return fields[0]

        reg_bytes = m * k * operand["bits"] // 8
        result_bytes = m * n * acc["bits"] // 8
        for role in ("load_weights", "load_seed", "first_product", "next_product", "readout"):
            if role not in stages:
                raise ValueError(f"{mapping} requires a {role} instruction")
            field = register(role, "mreg")
            needed = result_bytes if role in ("load_seed", "readout") else reg_bytes
            if (
                1 << field["width"] != native["register_count"]
                or field["span"] * reg_bytes != needed
                or field["access"] != ("write" if role == "readout" else "read")
            ):
                raise ValueError(f"{mapping} {role} register encoding or span disagrees with its physical tile")
        if not 1 <= binding["weight_slots"] <= 1 << register("load_weights", "mxu_weight_slot")["width"]:
            raise ValueError("weight-slot count exceeds its ISA register encoding")
        if (
            reg_bytes != native["register_bytes"]
            or result_bytes != native["slot_bytes"]
            or result_bytes % reg_bytes
            or n % (result_bytes // reg_bytes)
        ):
            raise ValueError("physical FP8 or BF16 register layout differs from selected numerical widths")
        if (
            binding["operand_storage"] != binding["result_storage"]
            or mem["banks"] != cfg["vmem_banks"]
            or mem["bytes"] != cfg["vmem_bank_bytes"] * mem["banks"]
            or mem["bytes"] != native["vmem_bytes"]
            or mem["address_unit"]["bytes"] != native["word_bytes"]
            or mem["row_bytes"] != cfg["vmem_line_bytes"]
            or mem["row_bytes"] != n * operand["bits"] // 8
            or cfg["imem_bytes"] != native["imem_bytes"]
        ):
            raise ValueError("configured storage and native word, row, VMEM or IMEM layout disagree")
        bank = mem["bytes"] // mem["banks"]
        # The code generator dedicates a separate boundary window to each direction.
        # The raw tile route reserves a BF16-sized slot even for an FP8 input.
        slots = [
            min(bank, native[key]) // result_bytes for key in ("input_window_bytes", "output_window_bytes")
        ]
        if slots[0] < 2 or slots[1] < 1:
            raise ValueError("insufficient boundary storage for one product")
        return cls(m, n, k, reg_bytes, result_bytes // reg_bytes, *slots, cfg["imem_bytes"], native["tile_input_base"])
