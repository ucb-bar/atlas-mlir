#!/usr/bin/env python3
"""Emit a verified Atlas image from bounded SCF and MemRef DMA with i32 arithmetic."""

import argparse
from argparse import ArgumentTypeError
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from check_delay_floors import require_floors
from check_dma_ring import check_binary, launch_window
from check_program_decode import INVENTORY, decode_binary

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.compiler.schedule import from_design, load_facts
from merlin.compiler.schedule.dma import parse_native_dma
from merlin.contracts import isa, load_design
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.isa.command_binding import load_command_binding
from xdsl.utils.exceptions import ParseError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from atlas_mlir.toolchain import bin_dir
from atlas_mlir_native.memref_dma import lower


def check_events(receipt, decoded, design, binding, machine):
    """Reconstruct physical addresses from decoded scalar definitions and DMA operands."""
    storage = design.memory("vmem")
    word_bytes, row_bytes = storage["address_unit"]["bytes"], storage["row_bytes"]
    registers = {0: 0}
    actual = []
    intervals = []
    for entry in decoded["instructions"]:
        op, fields = entry["operation"], entry["fields"]
        match op:
            case "atlas.upper" if fields["kind"] == "lui":
                registers[fields["dst"]] = fields["immediate"] << 12
            case "atlas.alu_imm" if fields["kind"] == "addi":
                registers[fields["dst"]] = (registers[fields["src"]] + fields["immediate"]) & 0xffffffff
            case "atlas.alu_reg" if fields["kind"] in ("add", "sub"):
                dst, lhs, rhs = (fields[key] for key in ("dst", "lhs", "rhs"))
                actual.append({"op": fields["kind"], "dst": dst, "lhs": lhs, "rhs": rhs,
                               "known_lhs": registers.get(lhs), "known_rhs": registers.get(rhs)})
                registers.pop(dst, None)
            case "atlas.scalar_load" if fields["kind"] == "lw":
                address = registers[fields["base"]] + fields["offset"]
                actual.append({"op": "scalar_load", "vmem_byte": address, "dst": fields["dst"]})
                registers.pop(fields["dst"], None)
            case "atlas.scalar_store" if fields["kind"] == "sw":
                address = registers[fields["base"]] + fields["offset"]
                actual.append({"op": "scalar_store", "vmem_byte": address, "src": fields["src"],
                               "known_src": registers.get(fields["src"])})
            case "atlas.dma_config" if registers[fields["base_reg"]] == 0:
                pass
            case "atlas.dma":
                event = {"op": fields["direction"], "channel": fields["channel"],
                         "dram_byte": registers[fields["dram"]],
                         "vmem_byte": registers[fields["reg"]] * word_bytes,
                         "bytes": registers[fields["size"]]}
                actual.append(event)
                decoded_name = machine.decoded.get(entry["mode_id"])
                model = binding.effects.get(decoded_name)
                if model is None:
                    raise ValueError("Atlas DMA instruction has no joined RTL effect")
                operands = {"channel": fields["channel"], "local_address_register": registers[fields["reg"]],
                            "host_address_register": event["dram_byte"], "size_register": event["bytes"]}
                effect = model.evaluate(binding.constants | operands, set(), None, None)
                first = event["vmem_byte"] // row_bytes
                rows = [first, first + event["bytes"] // row_bytes]
                access = "local_writes" if event["op"] == "load" else "local_reads"
                other = "local_reads" if event["op"] == "load" else "local_writes"
                regions = effect.get(access, ())
                if (effect.get("issues") != event["channel"] or effect.get(other) != []
                        or [(region["memory"], region["rows"]) for region in regions] != [("vmem", rows)]):
                    raise ValueError("Atlas DMA physical address or completion scope differs from the RTL effect")
                intervals.append({"word": entry["word_index"], "access": access, "rows": rows})
            case "atlas.dma_wait":
                source = machine.decoded.get(entry["mode_id"])
                model = binding.effects.get(source)
                if model is None:
                    raise ValueError("Atlas DMA wait has no joined RTL effect")
                effect = model.evaluate(binding.constants | fields, set(), None, None)
                if effect.get("completes") != fields["channel"]:
                    raise ValueError("Atlas DMA wait differs from its RTL channel completion")
                actual.append({"op": "wait", "channel": fields["channel"]})
            case "atlas.delay" | "atlas.trap" if op == "atlas.delay" or fields["kind"] == "ecall":
                pass
            case _:
                raise ValueError(f"Atlas DMA image contains unexpected decoded operation {op}")
    if actual != receipt["events"]:
        raise ValueError("decoded Atlas effects differ from the verified scalar and DMA sequence")
    return intervals


def compile_image(source, bindings, design, out, binaries, *, facts, commands):
    if out.exists():
        raise ValueError("Atlas DMA output requires a new directory")
    payload = source.read_bytes()
    parsed = parse_native_dma(payload.decode("utf-8"))
    window = launch_window()
    machine, receipt = lower(parsed, design, dram_bindings=bindings, launch_window=window)
    facts = load_facts(facts)
    target = load_command_binding(commands, facts)
    geometry = from_design(design, facts, target)
    opt, emit = (binaries.resolve() / name for name in ("atlas-opt", "atlas-emit"))
    native = json.loads(subprocess.check_output([emit, "--tile-abi"], text=True))
    memory = design.memory("vmem")
    word_bytes = memory["address_unit"]["bytes"]
    imem_bytes = design.software["configuration"]["imem_bytes"]
    if (word_bytes, memory["bytes"], imem_bytes) != (
            native["word_bytes"], native["vmem_bytes"], native["imem_bytes"]):
        raise ValueError("Atlas DMA spec differs from native word, VMEM or IMEM geometry")
    inventory = json.loads(INVENTORY.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".memref-dma-", dir=out.parent) as tmp:
        work = Path(tmp) / "output"
        work.mkdir()
        (work / "machine-input.mlir").write_text(machine)
        subprocess.run([opt, "machine-input.mlir", "--insert-atlas-delays",
                        "--verify-atlas-machine-stream", "--verify-atlas-timing",
                        "-o", "machine.mlir"], cwd=work, check=True)
        code = subprocess.check_output([emit, "--raw-le32", "machine.mlir"], cwd=work)
        if len(code) > imem_bytes:
            raise ValueError("Atlas static DMA schedule exceeds IMEM")
        ring = check_binary(code, window=window, inventory=inventory)
        if ring["status"] != "PASS":
            raise ValueError(f"Atlas DMA ring rejected word {ring['word']}: {ring['reason']}")
        require_floors(design, code)
        decoded = decode_binary(inventory, code)
        modes = design.isa["instructions"]
        disallowed = forbidden(design)
        for word in decoded["instructions"]:
            name, operands = isa.decode(modes, word["word_u32"])
            if (name in disallowed or name != word["mode_id"]
                    or isa.encode(modes, name, operands) != word["word_u32"]):
                raise ValueError("Atlas DMA image differs from the selected ISA decode and instruction policy")
        intervals = check_events(receipt, decoded, design, target, geometry)
        (work / "program.bin").write_bytes(code)
        write_pretty_json(work / "decoded.json", decoded)
        write_pretty_json(work / "dma.json", receipt | {
            "image_sha256": decoded["binary_sha256"], "ring": ring, "launch_window": window,
            "word_count": decoded["word_count"], "input_file_sha256": sha256_bytes(payload),
            "atlas_opt_sha256": sha256_file(opt), "atlas_emit_sha256": sha256_file(emit),
            "effect_identity": target.effect_identity, "vmem_rows": intervals,
        })
        work.replace(out)


def _binding(value):
    ordinal, separator, address = value.partition("=")
    try:
        if not separator:
            raise ValueError
        return int(ordinal), int(address, 0)
    except ValueError:
        raise ArgumentTypeError("expected ORDINAL=DRAM_BASE") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="generic SCF/MemRef IR from merlin schedule dma")
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True, help="selected Atlas CIRCT facts directory")
    parser.add_argument("--commands", type=Path, required=True, help="Atlas ISA and RTL effect binding")
    parser.add_argument("--bind", type=_binding,
                        nargs="+", required=True, metavar="ORDINAL=DRAM_BASE")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path)
    args = parser.parse_args()
    try:
        bindings = dict(args.bind)
        if len(bindings) != len(args.bind):
            raise ValueError("multiple bindings for one caller buffer")
        compile_image(args.input, bindings, load_design(args.design), args.out, args.native_bin or bin_dir(ROOT),
                      facts=args.facts, commands=args.commands)
    except (OSError, ValueError, ParseError, subprocess.CalledProcessError) as error:
        sys.exit(f"Atlas MemRef DMA: {error}")


if __name__ == "__main__":
    main()
