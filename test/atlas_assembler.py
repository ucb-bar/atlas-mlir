"""Atlas assembly for the reference-word tests, encoded with penguin-perfmodel's ISA table.

A small two-pass assembler in this file encodes Atlas assembly text with penguin-perfmodel's ISA table,
tools/model_instructions.py penguin_isa(), which is parsed from
$ATLAS_PENGUIN_ROOT/src/isa/instructions.rs (define_isa! rows) and src/isa/encoding.rs (slot layouts). The tests use
this assembler as an independent encoding oracle against compiler output (atlas-emit words). That independence holds:
penguin's Rust table is written and maintained in the penguin-perfmodel repository and is not generated from, or read
by, the atlas-mlir compiler, so a word that matches here was produced by two separate encoders.

Syntax accepted (inferred from test/examples/*.S and the test call sites): one instruction per line; comments start
with "#" or "//"; "label:" definitions (optionally followed by an instruction on the same line); case-insensitive
mnemonics spelled as penguin's table spells them (ADDI, dma.load, vmatmul.acc.mxu0, ...); operands in the table's
operand order, with "imm(rs1)" expanding to the imm and rs1 operands; registers x0-x31 (and RISC-V ABI names),
e0-e31, m0-m63, acc0-acc1, w0-w1, ch0-ch7; integer immediates in any Python base, where signed fields also accept the
raw unsigned field value (LUI x1, 0x90000); branch and jal targets are a label or a signed displacement in
instruction words, encoded into the BImm/JImm field as twice the word count (the convention stated in
test/examples/branch_two_positions_loop.S and emitted by atlas-emit); pseudo-instruction nop (addi x0, x0, 0).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
import sys
import unittest


_TOOLS = Path(__file__).resolve().parents[1] / "tools"
_ABI = {name: index for index, name in enumerate(
    "zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6".split())}
_ABI["fp"] = 8
_PREFIX = {"XReg": "x", "EReg": "e", "MReg": "m", "MRegPair": "m", "Acc": "acc", "WBuf": "w", "Channel": "ch"}
_PCREL = {"BImm", "JImm"}
_PSEUDO = {"nop": "addi x0, x0, 0"}
_LABEL = re.compile(r"^([A-Za-z_.$][\w.$]*)\s*:\s*(.*)$")
_MEMORY = re.compile(r"^(.*)\(\s*([\w]+)\s*\)$")


def penguin_table():
    """penguin-perfmodel's ISA table (tools/model_instructions.py), read from ATLAS_PENGUIN_ROOT."""
    if not os.environ.get("ATLAS_PENGUIN_ROOT"):
        raise unittest.SkipTest("set ATLAS_PENGUIN_ROOT for penguin-perfmodel's ISA table")
    if str(_TOOLS) not in sys.path:
        sys.path.insert(0, str(_TOOLS))
    import model_instructions

    return model_instructions.penguin_isa()


def _register(token: str, kind: str, line: str) -> int:
    token = token.lower()
    if kind == "XReg" and token in _ABI:
        return _ABI[token]
    prefix = _PREFIX[kind]
    if not token.startswith(prefix) or not token[len(prefix):].isdigit():
        raise ValueError(f"expected a {kind} register ({prefix}N), not {token!r}: {line}")
    return int(token[len(prefix):])


def _statements(source: str):
    """(mnemonic, operand tokens, line) per instruction, and label -> word index."""
    statements, labels = [], {}
    for raw in source.splitlines():
        line = raw.split("#", 1)[0].split("//", 1)[0].strip()
        while (match := _LABEL.match(line)):
            if match.group(1) in labels:
                raise ValueError(f"duplicate label {match.group(1)}")
            labels[match.group(1)] = len(statements)
            line = match.group(2).strip()
        if not line:
            continue
        if line.startswith("."):
            raise ValueError(f"penguin assembler has no directive support: {raw.strip()}")
        mnemonic, _, rest = line.partition(" ")
        mnemonic = mnemonic.strip().lower()
        if mnemonic in _PSEUDO and not rest.strip():
            mnemonic, _, rest = _PSEUDO[mnemonic].partition(" ")
        tokens = []
        for token in filter(None, (t.strip() for t in rest.split(","))):
            memory = _MEMORY.match(token)
            tokens.extend([memory.group(1).strip() or "0", memory.group(2)] if memory else [token])
        statements.append((mnemonic, tokens, raw.strip()))
    return statements, labels


def _li(match: re.Match) -> str:
    register, value = match[1], int(match[2], 0) & 0xFFFFFFFF
    low = ((value & 0xFFF) ^ 0x800) - 0x800
    high = ((value - low) >> 12) & 0xFFFFF
    if not high:
        return f"addi {register}, x0, {low}"
    return f"lui {register}, {high}" + (f"\naddi {register}, {register}, {low}" if low else "")


_RTL = (
    (r"LI\s+(x\d+),\s*(-?\w+)", _li),
    (r"(DMA\.(?:CONFIG|LOAD|STORE|WAIT)\s+(?:x\d+,\s*)*)(\d+)", r"\1ch\2"),
    (r"(VLOAD|VSTORE)\s+(\d+),\s*(x\d+),\s*(-?\d+)", r"\1 m\2, \4(\3)"),
    (r"VMATPUSH\.W\.MXU0\s+(\d+),\s*(\d+)", r"vmatpush.weight.mxu0 w\1, m\2"),
    (r"VMATMUL\.MXU0\s+(\d+),\s*(\d+),\s*(\d+)", r"vmatmul.mxu0 acc\1, m\2, w\3"),
    (r"VMATPOP\.BF16\.MXU0\s+(\d+),\s*(\d+)", r"vmatpop.bf16.acc.mxu0 m\1, acc\2"),
)


def from_rtl(source: str) -> str:
    """The RTL checkout's assembly text that these tests read, in the syntax of assemble(). Other instructions stay as they are."""
    lines = []
    for raw in source.splitlines():
        line = raw.split("#", 1)[0].strip()
        for pattern, text in _RTL:
            if match := re.fullmatch(pattern, line):
                line = text(match) if callable(text) else match.expand(text)
                break
        lines.append(line)
    return "\n".join(lines)


def assemble(source: str) -> list[int]:
    isa = penguin_table()
    rows = {row.mnemonic: row for row in isa.rows}
    statements, labels = _statements(source)
    words = []
    for index, (mnemonic, tokens, line) in enumerate(statements):
        row = rows.get(mnemonic)
        if row is None:
            raise ValueError(f"penguin-perfmodel ISA has no mnemonic {mnemonic}: {line}")
        if len(tokens) != len(row.operands):
            raise ValueError(f"{mnemonic} takes {[n for n, _, _ in row.operands]}, got {tokens}: {line}")
        operands = {}
        for token, (name, kind, _) in zip(tokens, row.operands):
            if kind in _PREFIX:
                operands[name] = _register(token, kind, line)
            elif kind in _PCREL:
                words_away = labels[token] - index if token in labels else int(token, 0)
                operands[name] = words_away * 2  # Atlas: doubled word count, see branch_two_positions_loop.S
            else:
                operands[name] = int(token, 0)
        words.append(isa.encode(mnemonic, **operands))
    return words


def word(source: str) -> int:
    return assemble(source)[0]
