"""The SoC Atlas targets: one declaration owned by this target, declared with the board runtime."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


def _text_fact(value, name):
    if type(value) is not str or not value:
        raise ValueError(f'{name} requires a nonempty immutable string')


def _natural(value, name, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{name} requires an explicit {'positive' if positive else 'nonnegative'} integer")


def _declared(rows, identity, kind):
    for row in rows:
        if row.id == identity:
            return row
    raise ValueError(f'SoC declares no {kind} {identity!r}')


@dataclass(frozen=True)
class ClockDomain:
    id: str
    frequency_hz: int | None
    evidence: str

    def __post_init__(self):
        _text_fact(self.id, 'clock identity')
        _text_fact(self.evidence, 'clock evidence')
        if self.frequency_hz is not None:
            _natural(self.frequency_hz, 'frequency', positive=True)


@dataclass(frozen=True)
class MemoryRegion:
    id: str
    base: int
    capacity_bytes: int
    owner: str
    evidence: str
    address_space: str = "host"

    def __post_init__(self):
        _natural(self.base, 'memory base')
        _natural(self.capacity_bytes, 'memory capacity', positive=True)
        for name in ('id', 'owner', 'evidence', 'address_space'):
            _text_fact(getattr(self, name), name)

    @property
    def end(self):
        return self.base + self.capacity_bytes


@dataclass(frozen=True)
class Resource:
    id: str
    clock_domain: str | None
    capacity_bytes: int | None
    evidence: str
    address: int | None = None
    baud: int | None = None

    def __post_init__(self):
        _text_fact(self.id, 'resource identity')
        _text_fact(self.evidence, 'resource evidence')
        if self.clock_domain is not None:
            _text_fact(self.clock_domain, 'clock domain')
        if self.capacity_bytes is not None:
            _natural(self.capacity_bytes, 'resource capacity')
        if self.address is not None:
            _natural(self.address, 'resource address')
        if self.baud is not None:
            _natural(self.baud, 'serial baud', positive=True)


@dataclass(frozen=True)
class SoC:
    resources: tuple[Resource, ...]
    clocks: tuple[ClockDomain, ...]
    memory_regions: tuple[MemoryRegion, ...]

    def __post_init__(self):
        for rows, kind in ((self.resources, Resource), (self.clocks, ClockDomain),
                           (self.memory_regions, MemoryRegion)):
            if type(rows) is not tuple or any(type(row) is not kind for row in rows):
                raise ValueError('SoC facts require immutable typed records')
            if len({row.id for row in rows}) != len(rows):
                raise ValueError('SoC records must be immutable with unique identities')
        clocks = {row.id for row in self.clocks}
        resources = {row.id for row in self.resources}
        if any(row.clock_domain is not None and row.clock_domain not in clocks for row in self.resources):
            raise ValueError('resource names an undeclared clock domain')
        if any(row.owner not in resources for row in self.memory_regions):
            raise ValueError('memory names an undeclared owner')
        ordered = sorted(self.memory_regions, key=lambda row: (row.address_space, row.base))
        if any(a.address_space == b.address_space and a.end > b.base for a, b in zip(ordered, ordered[1:])):
            raise ValueError('physical memory regions overlap')

    def memory_region(self, name):
        return _declared(self.memory_regions, name, 'memory region')

    def resource(self, name):
        return _declared(self.resources, name, 'resource')

DECLARATION = Path(__file__).with_name("penguin_sophialake.json")
# Records that name the declaration a deployment was placed against use this identity and digest.
IDENTITY = DECLARATION.stem
_DECLARATION_BYTES = DECLARATION.read_bytes()
DECLARATION_SHA256 = sha256(_DECLARATION_BYTES).hexdigest()
_DOCUMENT = json.loads(_DECLARATION_BYTES)
if _DOCUMENT.get('schema') != 'merlin.soc_description.v1':
    raise ValueError('unsupported SoC description schema')
SOC = SoC(tuple(Resource(**row) for row in _DOCUMENT['resources']),
          tuple(ClockDomain(**row) for row in _DOCUMENT['clocks']),
          tuple(MemoryRegion(**row) for row in _DOCUMENT['memory_regions']))
# Upper bound on captured read-only state read for identity: no deployment of this SoC can hold more than its
# declared off-chip memory. Bench-staged kits keep the state on the bench host; a resident deploy checks its own placement.
CAPTURED_STATE_READ_BYTES = SOC.memory_region("ddr").capacity_bytes


def board_program(document):
    """How the board's host starts a DDR program and learns that it ended: an Atlas-owned fact of the declaration."""
    row = document.get("board_program")
    if (not isinstance(row, dict) or set(row) != {"start", "completion", "evidence"}
            or any(type(row[key]) is not str or not row[key] for key in row)
            or row["completion"] not in ("tohost", "return")):
        raise ValueError("SoC declaration requires board_program start, completion (tohost or return), and evidence")
    return dict(row)


BOARD_PROGRAM = board_program(_DOCUMENT)


def host_stack(document):
    """The stack every deployment links for the host core: an Atlas-owned fact of the declaration."""
    row = document.get("host_stack")
    if (not isinstance(row, dict) or set(row) != {"bytes", "evidence"} or type(row["bytes"]) is not int
            or row["bytes"] <= 0 or row["bytes"] % 16 or type(row["evidence"]) is not str or not row["evidence"]):
        raise ValueError("SoC declaration requires host_stack bytes (positive, 16-byte aligned) and evidence")
    return row["bytes"]


HOST_STACK_BYTES = host_stack(_DOCUMENT)
PLACEMENTS = ("onchip", "ddr")


def carriers(document):
    """The boards the chip runs on: an Atlas-owned fact of the declaration, one row per board.

    A row's clock is what the board supplies to the chip, or null while unknown. The serial-TL link clock is a fact of
    each FPGA bitstream, recorded with a run, so no row may carry one and no kit byte depends on it.
    """
    rows = document.get("carriers")
    if not isinstance(rows, list) or not rows:
        raise ValueError("SoC declaration requires carriers")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "placement", "clock_hz", "evidence"}:
            raise ValueError("each carrier declares exactly id, placement, clock_hz, and evidence; "
                             "a link clock belongs to the bitstream, not the carrier")
        if (type(row["id"]) is not str or not row["id"] or row["placement"] not in PLACEMENTS
                or type(row["evidence"]) is not str or not row["evidence"]
                or row["clock_hz"] is not None and (type(row["clock_hz"]) is not int or row["clock_hz"] <= 0)):
            raise ValueError(f"carrier {row.get('id')!r} needs a name, a placement ({' or '.join(PLACEMENTS)}), "
                             "a positive clock_hz or null, and evidence")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("carrier ids must be unique")
    return tuple(dict(row) for row in rows)


CARRIERS = carriers(_DOCUMENT)


def carrier_clock(placement, rows=None):
    """The chip clock every declared carrier of this placement supplies, and those carriers; refuses rather than guess."""
    rows = [row for row in (CARRIERS if rows is None else rows) if row["placement"] == placement]
    if not rows:
        raise ValueError(f"no carrier in the SoC declaration runs {placement} deployments")
    for row in rows:
        if row["clock_hz"] is None:
            raise ValueError(f"carrier {row['id']} declares no chip clock; state it in the SoC declaration's carriers")
    if len({row["clock_hz"] for row in rows}) != 1:
        raise ValueError(f"{placement} carriers supply different chip clocks: "
                         + ", ".join(f"{row['id']} {row['clock_hz']} Hz" for row in rows))
    return rows[0]["clock_hz"], tuple(row["id"] for row in rows)


def development_ddr(profile):
    """A simulator address budget, explicitly separate from board/F2 memory."""
    if (not isinstance(profile, dict) or set(profile) !=
            {"backend", "model_commit", "model_binary_sha256", "capacity_bytes"}
            or profile.get("backend") != "penguin-perfmodel"):
        raise ValueError("incomplete Penguin development memory profile")
    for key, count in (("model_commit", 40), ("model_binary_sha256", 64)):
        value = profile[key]
        if not isinstance(value, str) or len(value) != count or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("invalid development model identity")
    base = SOC.memory_region("ddr").base
    dma = SOC.memory_region("dma")
    size = profile["capacity_bytes"]
    if type(size) is not int or not 0 < size or not dma.base <= base < base + size <= dma.end:
        raise ValueError("development memory exceeds the 32-bit Atlas DMA aperture")
    return MemoryRegion("ddr", base, size, "penguin-perfmodel",
                        "Development address budget only; not populated board or FireSim memory")


def deployment_ddr(deployment):
    """Resolve the native DDR window and the exact SoC declaration for a deployment."""
    memory = deployment.get("target_memory")
    if memory is None:
        return SOC.memory_region("ddr"), IDENTITY, _DECLARATION_BYTES
    if (not isinstance(memory, dict) or set(memory) !=
            {"profile", "agfi", "profile_sha256", "base", "capacity_bytes", "evidence"}):
        raise ValueError("incomplete FireSim memory profile")
    for field in ("profile", "agfi", "profile_sha256", "evidence"):
        _text_fact(memory[field], field)
    if (len(memory["profile_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in memory["profile_sha256"])):
        raise ValueError("invalid FireSim memory profile digest")
    base = SOC.memory_region("ddr").base
    dma = SOC.memory_region("dma")
    size = memory["capacity_bytes"]
    if (type(memory["base"]) is not int or memory["base"] != base or type(size) is not int or not 0 < size
            or not dma.base <= base < base + size <= dma.end):
        raise ValueError("FireSim deployment DDR exceeds the 32-bit Atlas DMA aperture")
    document = json.loads(_DECLARATION_BYTES)
    region = next(row for row in document["memory_regions"] if row["id"] == "ddr")
    region.update(base=base, capacity_bytes=size, owner="firesim.dram", evidence=memory["evidence"])
    old_owner = SOC.memory_region("ddr").owner
    device = next(row for row in document["resources"] if row["id"] == old_owner)
    device.update(id="firesim.dram", capacity_bytes=size, evidence=memory["evidence"])
    document["deployment_platform"] = {key: memory[key] for key in ("profile", "agfi", "profile_sha256")}
    return MemoryRegion(**region), memory["profile"], (json.dumps(document, indent=2) + "\n").encode()
