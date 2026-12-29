"""ELF byte extraction for linked fixtures and evidence replay."""
from pathlib import Path
import struct

from atlas_mlir.deploy import Refusal


def _executable_code(path):
    """(address, bytes) of every executable section of a 64-bit little-endian ELF file."""
    raw = Path(path).read_bytes()
    if raw[:4] != b'\x7fELF' or raw[4] != 2 or raw[5] != 1:
        raise Refusal('host ELF is not a 64-bit little-endian ELF file')
    shoff, = struct.unpack_from('<Q', raw, 40)
    shsize, shcount = struct.unpack_from('<2H', raw, 58)
    if shcount and (shsize != 64 or shoff + shsize * shcount > len(raw)):
        raise Refusal('host ELF has an invalid section header table')
    rows = [struct.unpack_from('<IIQQQQ', raw, shoff + i * shsize) for i in range(shcount)]
    return [(address, raw[offset:offset + size]) for _, kind, flags, address, offset, size in rows
            if flags & 4 and kind != 8]  # SHF_EXECINSTR with file contents (not SHT_NOBITS)
