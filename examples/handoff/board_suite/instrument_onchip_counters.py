#!/usr/bin/env python3
"""Add in-program cycle/instret snapshots to the three qualified on-chip cases.

This is an offline transformation. It neither connects to JTAG nor touches the board.
It deliberately leaves the existing data/guard checks to the bounded Tcl runners.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path


CASES = ("vpu_add_onchip", "mxu0_onchip", "mxu1_onchip")
HERE = Path(__file__).resolve().parent
RUNNERS = {"vpu_add_onchip": "run-vpu-add-onchip.openocd.tcl",
           "mxu0_onchip": "run-mxu0-onchip.openocd.tcl",
           "mxu1_onchip": "run-mxu1-onchip.openocd.tcl"}


def instrument(source: str) -> str:
    lines = source.splitlines()
    start_index = next(i for i, line in enumerate(lines) if '%s0 = "atlas.start"' in line)
    first_index = next(i for i, line in enumerate(lines) if '%s1 = ' in line)
    trap_index = next(i for i, line in enumerate(lines) if '"atlas.trap"' in line)
    assert first_index == start_index + 1
    assert lines[first_index].count("(%s0)") == 1
    lines[first_index] = lines[first_index].replace("(%s0)", "(%snap_inst_begin)")
    lines[start_index + 1:start_index + 1] = [
        '  %snap_cycle_begin = "atlas.csr"(%s0) {kind = "rrs", dst = 20 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state',
        '  %snap_inst_begin = "atlas.csr"(%snap_cycle_begin) {kind = "rrs", dst = 21 : i32, source = 0 : i32, address = 3073 : i32} : (!atlas.state) -> !atlas.state',
    ]
    trap_index += 2
    trap = lines[trap_index]
    predecessor = re.search(r'"atlas.trap"\((%s\d+)\)', trap)
    assert predecessor is not None
    lines[trap_index] = trap.replace(predecessor.group(1), "%snap_dbg_inst")
    lines[trap_index:trap_index] = [
        f'  %snap_inst_end = "atlas.csr"({predecessor.group(1)}) {{kind = "rrs", dst = 22 : i32, source = 0 : i32, address = 3073 : i32}} : (!atlas.state) -> !atlas.state',
        '  %snap_cycle_end = "atlas.csr"(%snap_inst_end) {kind = "rrs", dst = 23 : i32, source = 0 : i32, address = 3072 : i32} : (!atlas.state) -> !atlas.state',
        '  %snap_delta_cycle = "atlas.alu_reg"(%snap_cycle_end) {kind = "sub", dst = 24 : i32, lhs = 23 : i32, rhs = 20 : i32} : (!atlas.state) -> !atlas.state',
        '  %snap_delta_inst = "atlas.alu_reg"(%snap_delta_cycle) {kind = "sub", dst = 25 : i32, lhs = 22 : i32, rhs = 21 : i32} : (!atlas.state) -> !atlas.state',
        '  %snap_dbg_cycle = "atlas.csr"(%snap_delta_inst) {kind = "rrw", dst = 0 : i32, source = 24 : i32, address = 3088 : i32} : (!atlas.state) -> !atlas.state',
        '  %snap_dbg_inst = "atlas.csr"(%snap_dbg_cycle) {kind = "rrw", dst = 0 : i32, source = 25 : i32, address = 3089 : i32} : (!atlas.state) -> !atlas.state',
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = {}
    for name in CASES:
        source = HERE / f"{name}.mlir"
        dest = args.out / f"{name}_counter.mlir"
        dest.write_text(instrument(source.read_text()))
        subprocess.run([str(args.atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(dest), "-o", "/dev/null"], check=True)
        emitted = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(dest)], text=True)
        words = emitted.splitlines()
        program = json.loads(subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(dest)], text=True))
        assert all(row["operation"] != "atlas.dma" for row in program["instructions"])
        assert len(words) * 4 <= 64 * 1024
        image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
        (args.out / f"{name}_counter.words.txt").write_text(emitted)
        runner = (HERE / RUNNERS[name]).read_text()
        runner, count = re.subn(r"set words \{[^}]+\}", "set words {" + " ".join(words) + "}", runner)
        assert count == 1
        runner, count = re.subn(r"IMEM_VERIFIED=\d+", f"IMEM_VERIFIED={len(words)}", runner)
        assert count == 1
        words_index = runner.index("set words {")
        loop_index = runner.index("for {set i 0}", words_index)
        loop_end = runner.index("\n", loop_index)
        loop_line, count = re.subn(r"\{\$i < \d+\}", "{$i < " + str(len(words)) + "}", runner[loop_index:loop_end])
        assert count == 1
        runner = runner[:loop_index] + loop_line + runner[loop_end:]
        before = ('  checkhex DBG0_AFTER [readhex 0x00040010] 00000001\n'
                  '  checkhex DBG1_AFTER [readhex 0x00040014] 00000000')
        after = ('  scan [readhex 0x00040010] %x delta_cycles\n'
                 '  scan [readhex 0x00040014] %x delta_insts\n'
                 '  if {$delta_cycles < 1 || $delta_cycles > 1000000} { error "invalid cycle delta $delta_cycles" }\n'
                 '  if {$delta_insts < 1 || $delta_insts > 1000} { error "invalid instruction delta $delta_insts" }\n'
                 '  echo "ATLAS_CYCLES_SAMPLED=$delta_cycles"\n'
                 '  echo "ATLAS_INSTRET_SAMPLED=$delta_insts"\n'
                 '  echo "INSTRET_AFTER=[readhex 0x00040004]"')
        assert before in runner
        runner = runner.replace(before, after)
        runner = f"# Generated from {RUNNERS[name]} and {name}_counter.mlir.\n" + runner
        (args.out / f"run-{name.replace('_', '-')}-counter.openocd.tcl").write_text(runner)
        receipt[name] = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                         "instrumented_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                         "image_sha256": hashlib.sha256(image).hexdigest(),
                         "words": len(words), "image_bytes": len(words) * 4,
                         "requires_dram": False}
    (args.out / "counter-instrumentation.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
