"""Checked binding of independently decoded instruction words to the reference model's ISA.

penguin-perfmodel, the reference, executes raw program.bin words, so on penguin this module is a validator and
encoder: every word the RTL-inventory decoder (tools/check_program_decode.py) accepted must also decode, uniquely,
under penguin-perfmodel's own ISA table (src/isa/instructions.rs, the define_isa! rows, with the slot layouts in
src/isa/encoding.rs) as the same operation, and must re-encode from its penguin operands to the identical word.

model_instruction(row, inventory, isa=None) returns a PenguinInstruction record, binding against isa (a PenguinISA)
or, by default, the ISA table of the checkout at ATLAS_PENGUIN_ROOT.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import re
import struct

# Value bits per operand type, and the constructor domain, from OperandKind in src/isa/operands.rs.
_BITS = {"XReg": 5, "EReg": 5, "UImm5": 5, "MReg": 6, "MRegPair": 6, "Acc": 1, "WBuf": 1, "Channel": 3,
         "Imm12": 12, "Imm16": 16, "Imm20": 20, "BImm": 13, "JImm": 21}
_LIMIT = {"MRegPair": 63, "Acc": 2, "WBuf": 2}  # register values must be below this
_EVEN = {"BImm", "JImm"}  # the low bit is implicit zero
_SIGNED = {"Imm12", "Imm16", "Imm20", "BImm", "JImm"}

_ROW = re.compile(r'^\s*(\w+)\s*=\s*"([^"]+)"\s*(!\s*functional)?\s*,\s*(\w+)\s*,\s*(\w+)\s*\{([^}]*)\}\s*\(([^)]*)\)\s*;',
                  re.MULTILINE)
_FORMAT = re.compile(r"pub mod (\w+) \{(.*?)\n    \}", re.DOTALL)
_SLOT = re.compile(r"pub const (\w+): Slot = (?:field!\((\d+),\s*(\d+)\)|Slot \{\s*pieces: &\[(.*?)\],\s*\})", re.DOTALL)


def _place(pieces, value):
    return sum(((value >> src) & ((1 << width) - 1)) << dst for src, width, dst in pieces)


def _extract(pieces, word):
    return sum(((word >> dst) & ((1 << width) - 1)) << src for src, width, dst in pieces)


def _legal(kind, bits):
    return not bits >> _BITS[kind] and bits < _LIMIT.get(kind, 1 << 32) and not (kind in _EVEN and bits & 1)


@dataclass(frozen=True)
class PenguinRow:
    variant: str
    mnemonic: str
    exu: str
    format: str
    functional: bool
    match: int
    mask: int
    operands: tuple  # (name, type, slot pieces)

    @property
    def model_class(self):
        """The RTL inventory's spelling of this mnemonic."""
        return self.mnemonic.upper().replace(".", "_")


@dataclass(frozen=True)
class PenguinISA:
    root: str
    rows: tuple
    table_sha256: dict = field(default_factory=dict)

    def decode(self, word):
        """The unique (row, operands) pair whose fixed bits match word and whose operands are legal, else ValueError."""
        hits = []
        for row in self.rows:
            if word & row.mask == row.match:
                values = {name: _extract(pieces, word) for name, _, pieces in row.operands}
                if all(_legal(kind, values[name]) for name, kind, _ in row.operands):
                    hits.append((row, values))
        if len(hits) != 1:
            raise ValueError(f"word {word:#010x}: penguin-perfmodel ISA has {len(hits)} decodes")
        return hits[0]

    def encode(self, mnemonic, **operands):
        """Word for mnemonic from operand field bits (negative signed immediates are taken as two's complement)."""
        row = next((r for r in self.rows if r.mnemonic == mnemonic), None)
        if row is None:
            raise ValueError(f"penguin-perfmodel ISA has no mnemonic {mnemonic}")
        if set(operands) != {name for name, _, _ in row.operands}:
            raise ValueError(f"{mnemonic} takes {[name for name, _, _ in row.operands]}, not {sorted(operands)}")
        word = row.match
        for name, kind, pieces in row.operands:
            value = operands[name]
            if kind in _SIGNED and -(1 << (_BITS[kind] - 1)) <= value < 0:
                value &= (1 << _BITS[kind]) - 1
            if value < 0 or not _legal(kind, value):
                raise ValueError(f"{mnemonic} operand {name}={operands[name]} is outside {kind}")
            word |= _place(pieces, value)
        return word


@dataclass(frozen=True)
class PenguinInstruction:
    """A word as penguin-perfmodel decodes it."""
    word: int
    variant: str
    mnemonic: str
    exu: str
    operands: dict


@lru_cache(maxsize=None)
def _load(root):
    root = Path(root)
    table, layout = root / "src/isa/instructions.rs", root / "src/isa/encoding.rs"
    encoding = layout.read_text()
    formats = {}
    for name, block in _FORMAT.findall(encoding[encoding.index("pub mod format {"):]):
        slots = {}
        for slot, lo, width, pieces in _SLOT.findall(block):
            slots[slot] = (((0, int(width), int(lo)),) if lo else
                           tuple(tuple(int(x) for x in piece.split(","))
                                 for piece in re.findall(r"\(([^)]*)\)", pieces)))
        formats[name] = slots
    rows = []
    for variant, mnemonic, nonfunctional, exu, fmt, fixed, operands in _ROW.findall(table.read_text()):
        slots = formats[fmt]
        match = 0
        for item in filter(None, (x.strip() for x in fixed.split(","))):
            slot, value = (x.strip() for x in item.split(":"))
            match |= _place(slots[slot], int(value, 0))
        ops = []
        for item in filter(None, (x.strip() for x in operands.split(","))):
            name, kind, slot = re.fullmatch(r"(\w+)\s*:\s*(\w+)\s*(?:\[\w+\])?\s*(?:=>\s*(\w+))?", item).groups()
            ops.append((name, kind, slots[slot or name]))
        operand_bits = 0
        for _, kind, pieces in ops:
            operand_bits |= _place(pieces, (1 << _BITS[kind]) - 1)
        mask = ~operand_bits & 0xFFFFFFFF  # define_isa!: MASK = !OPERANDS, every non-operand bit is fixed
        rows.append(PenguinRow(variant, mnemonic, exu, fmt, not nonfunctional, match, mask, tuple(ops)))
    if not rows:
        raise ValueError(f"no define_isa! rows in {table}")
    digests = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in (table, layout)}
    return PenguinISA(str(root), tuple(rows), digests)


def penguin_isa(root=None):
    """penguin-perfmodel's ISA table, read from ATLAS_PENGUIN_ROOT (or root)."""
    root = root or os.environ.get("ATLAS_PENGUIN_ROOT")
    if not root:
        raise ValueError("ATLAS_PENGUIN_ROOT is required to read penguin-perfmodel's ISA table")
    return _load(str(Path(root).resolve()))


def model_instruction(row, inventory, isa=None):
    """Bind a decoded instruction and require an identical re-encoded word.

    Decode uses the existing RTL inventory, independently of the emitter and its JSON operand annotations.
    """
    table = isa or penguin_isa()
    mode, word = row["mode_id"], row["word_u32"]
    variant = next(v for v in inventory["variants"] if v["id"] == mode)
    penguin, operands = table.decode(word)
    name = penguin.model_class
    if mode.startswith("DMA_"):
        agrees = name == mode.removesuffix("_ANY") and f"{name}_CH{operands['ch']}" in variant["model_classes"]
    else:
        agrees = name in variant["model_classes"]
    if not agrees:
        raise ValueError(f"word {row['word_index']}: inventory mode {mode} is penguin-perfmodel {penguin.mnemonic}")
    if table.encode(penguin.mnemonic, **operands) != word:
        raise ValueError(f"penguin-perfmodel instruction differs from word {row['word_index']}")
    return PenguinInstruction(word, penguin.variant, penguin.mnemonic, penguin.exu, operands)


def check_program(inventory, binary, isa=None):
    """Decode binary with the RTL inventory and bind every word; returns (decode record, instructions)."""
    from tools.check_program_decode import decode_binary

    decoded = decode_binary(inventory, binary)
    return decoded, [model_instruction(row, inventory, isa) for row in decoded["instructions"]]


def program_bytes(instructions):
    """program.bin bytes, as penguin-perfmodel loads them, from instruction words."""
    return b"".join(struct.pack("<I", word) for word in instructions)
