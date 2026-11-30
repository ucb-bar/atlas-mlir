"""The SoC Atlas targets: one declaration owned by this target, validated by Merlin's generic schema."""
from hashlib import sha256
import json
from pathlib import Path

from merlin.target.soc import soc_description

DECLARATION = Path(__file__).with_name("penguin_sophialake.json")
# Records that name the declaration a deployment was placed against use this identity and digest.
IDENTITY = DECLARATION.stem
DECLARATION_SHA256 = sha256(DECLARATION.read_bytes()).hexdigest()
_DOCUMENT = json.loads(DECLARATION.read_text())
# Atlas-owned facts on Merlin's clock and resource rows. Merlin's generic schema has no field for them, so this module
# validates them and hands Merlin each row without them.
CLOCK_FACTS = ("source", "scenarios_hz", "operating_points_hz")
RESOURCE_FACTS = ("bits_per_link_cycle", "fixed_latency_cycles")
SCENARIO_KEYS = ("lower", "nominal", "upper", "optional")


def row_facts(document):
    """The validated Atlas-owned facts of every clock domain and resource, and the declaration without them.

    A clock domain with source "carrier" runs on the chip clock each carrier row supplies, so its frequency_hz is null.
    A clock domain whose frequency a bitstream or run selects may declare scenarios_hz, the lower, nominal, upper, and
    optional clocks to sample, and operating_points_hz for the service-cell proof. A resource may declare its
    serialized width per link cycle (bits_per_link_cycle) and fixed-latency DMA timing scenario (fixed_latency_cycles).
    """
    clocks = {row["id"]: {name: row[name] for name in CLOCK_FACTS if name in row} for row in document["clocks"]}
    resources = {row["id"]: {name: row[name] for name in RESOURCE_FACTS if name in row}
                 for row in document["resources"]}
    for row in document["clocks"]:
        facts = clocks[row["id"]]
        if facts and row["frequency_hz"] is not None:
            raise ValueError(f"clock {row['id']} declares a fixed frequency alongside selectable clock facts")
        if "source" in facts and (facts["source"] != "carrier" or len(facts) != 1):
            raise ValueError(f"clock {row['id']} source must be carrier, without scenarios or operating points")
        if "scenarios_hz" in facts:
            scenarios = facts["scenarios_hz"]
            if (not isinstance(scenarios, dict) or tuple(scenarios) != SCENARIO_KEYS
                    or any(type(value) is not int or value <= 0 for value in scenarios.values())
                    or list(scenarios.values()) != sorted(scenarios.values())):
                raise ValueError(f"clock {row['id']} scenarios_hz must be ascending positive whole Hz for "
                                 + ", ".join(SCENARIO_KEYS))
        if "operating_points_hz" in facts:
            points = facts["operating_points_hz"]
            if (not isinstance(points, list) or not points
                    or any(type(hz) is not int or hz <= 0 for hz in points)
                    or points != sorted(set(points))):
                raise ValueError(f"clock {row['id']} operating_points_hz must be distinct ascending positive whole Hz")
    for identity, facts in resources.items():
        if any(type(value) is not int or value <= 0 for value in facts.values()):
            raise ValueError(f"resource {identity} declares a link width or DMA latency that is not a positive integer")
    stripped = dict(document,
                    clocks=[{k: v for k, v in row.items() if k not in CLOCK_FACTS} for row in document["clocks"]],
                    resources=[{k: v for k, v in row.items() if k not in RESOURCE_FACTS}
                               for row in document["resources"]])
    return clocks, resources, stripped


CLOCKS, RESOURCES, _MERLIN_DOCUMENT = row_facts(_DOCUMENT)
SOC = soc_description(_MERLIN_DOCUMENT)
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


def clock_hz(domain, carrier):
    """A declared clock domain's frequency on one carrier: its own frequency_hz, or, when its source is the carrier, the
    chip clock that carrier row supplies; None while unknown. Refuses an undeclared domain or carrier."""
    rows = {row.id: row for row in SOC.clocks}
    if domain not in rows:
        raise ValueError(f"SoC declares no clock domain {domain!r}")
    if rows[domain].frequency_hz is not None:
        return rows[domain].frequency_hz
    if CLOCKS[domain].get("source") != "carrier":
        return None
    supplied = {row["id"]: row["clock_hz"] for row in CARRIERS}
    if carrier not in supplied:
        raise ValueError(f"SoC declares no carrier {carrier!r}")
    return supplied[carrier]
