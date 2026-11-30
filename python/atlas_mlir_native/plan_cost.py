"""Target cost resources and dynamic counts of arbitrary emitted host steps.

Spike guest instruction deltas are not silicon cycles. A target calibration is
an explicitly labeled extrapolation from matched executable silicon receipts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import ModuleType


_DECLARATION = Path(__file__).with_name("penguin_sophialake.json")


def _safe(value):
    original = Path(value)
    if ".." in original.parts:
        raise ValueError("path traversal refused")
    path = Path(os.path.abspath(original))
    for part in reversed((path, *path.parents)):
        if part.is_symlink():
            raise ValueError("symlink path refused")
    return path


DMA_RESOURCE = "atlas.dma"


def cost_resources():
    """Return independent target-owned declarations, preserving unknown values.

    Facts live on the rows that own them, and cost_facts may not repeat them: the link's width on its resource and
    its clock scenarios and operating points on its clock domain, the clock of the on-chip copy calibration on its carrier row, and the
    on-chip DMA timing scenario on the atlas.dma resource. The returned record carries what it read from those rows
    (link bits_per_link_cycle, clock_hz and operating_points_hz, on-chip clock_hz, and dma).
    """
    from .soc import carriers, row_facts

    document = json.loads(_DECLARATION.read_text())
    result = document["cost_facts"]
    if result.get("schema") != "atlas.cost_resources.v1" or result.get("target") != _DECLARATION.stem:
        raise ValueError("unsupported target cost facts")
    clock_facts, resource_facts, _ = row_facts(document)
    resources = {row["id"]: row for row in document["resources"]}
    clocks = {row["id"] for row in document["clocks"]}
    for key in ("host", "link"):
        if result[key]["resource"] not in resources:
            raise ValueError("cost fact names an undeclared resource")
    link = result["link"]
    if {"bits_per_link_cycle", "clock_hz", "operating_points_hz"} & set(link) or "dma" in result:
        raise ValueError("cost facts repeat a link width, link clock, or DMA latency that a resource or clock owns")
    if (link["clock_domain"] not in clocks
            or resources[link["resource"]]["clock_domain"] != link["clock_domain"]):
        raise ValueError("link cost clock differs from declared resource clock")
    link_clock = clock_facts[link["clock_domain"]]
    link = result["link"] = dict(link, bits_per_link_cycle=resource_facts[link["resource"]].get("bits_per_link_cycle"),
                                 clock_hz=link_clock.get("scenarios_hz"),
                                 operating_points_hz=link_clock.get("operating_points_hz"))
    if type(link["bits_per_link_cycle"]) is not int or link["bits_per_link_cycle"] <= 0:
        raise ValueError("link requires a positive integer bits_per_link_cycle on its resource")
    if link["clock_hz"] is None:
        raise ValueError("link requires clock scenarios on its clock domain")
    for name in ("clock_hz", "protocol_efficiency"):
        values = link[name]
        for key in ("lower", "nominal", "upper"):
            _positive(values[key], name)
        if not values["lower"] <= values["nominal"] <= values["upper"]:
            raise ValueError("link scenario range is unordered")
    if link["protocol_efficiency"]["upper"] > 1:
        raise ValueError("protocol_efficiency cannot exceed one")
    latency = resource_facts.get(DMA_RESOURCE, {}).get("fixed_latency_cycles")
    if latency is None:
        raise ValueError(f"{DMA_RESOURCE} declares no fixed_latency_cycles timing scenario")
    result["dma"] = dict(resource=DMA_RESOURCE, fixed_latency_cycles=latency)
    if set(result["host"]["carrier_calibration_status"]) != {row["id"] for row in document["carriers"]}:
        raise ValueError("host calibration status must preserve every carrier, including unknowns")
    calibration = result["host"]["calibration"]
    if calibration is not None:
        cpi = calibration["cycles_per_instruction"]
        for key in ("lower", "nominal", "upper"):
            _positive(cpi[key], "cycles_per_instruction")
        if not cpi["lower"] <= cpi["nominal"] <= cpi["upper"]:
            raise ValueError("CPI observations are unordered")
    onchip = result.get("onchip")
    if onchip is not None:
        if {"clock_hz", "dma", "jtag_upload"} & set(onchip):
            raise ValueError("on-chip calibration repeats its carrier's clock or the DMA latency, or declares an "
                             "upload rate that nothing prices")
        boards = {row["id"]: row for row in carriers(document)}
        board = boards.get(onchip["carrier"])
        if board is None or board["placement"] != "onchip":
            raise ValueError("on-chip calibration names no declared on-chip carrier")
        if (onchip.get("from") != result["host"]["resource"]
                or onchip.get("region") not in {row["id"] for row in document["memory_regions"]}):
            raise ValueError("on-chip calibration must name the host resource and the memory region it copies to")
        result["onchip"] = dict(onchip, clock_hz=board["clock_hz"])
    return result


def _observed_rates(samples, what):
    """Exact cycles per byte: observed extrema and the weighted nominal of (cycles, bytes) observations."""
    if not samples or any(type(n) is not int or n <= 0 for pair in samples for n in pair):
        raise ValueError(f"invalid {what}")
    ratios = [Fraction(cycles, size) for cycles, size in samples]
    return dict(lower=min(ratios), upper=max(ratios),
                nominal=Fraction(sum(c for c, _ in samples), sum(n for _, n in samples)))


def onchip_copy_calibration(target, carrier, clock_hz):
    """Return exact cycles per byte from the target's on-chip phase observations.

    None unless they were measured on this carrier and the clock asked for is the one its carrier row declares.
    """
    calibration = target.get("onchip")
    if (calibration is None or calibration["carrier"] != carrier or calibration["clock_hz"] is None
            or calibration["clock_hz"] != clock_hz):
        return None
    rates = {direction: _observed_rates([row[direction] for row in calibration["observations"]],
                                        "on-chip copy calibration")
             for direction in ("in", "out")}
    return calibration, rates


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def host_cycle_range(instructions, *, carrier, allow_target_extrapolation=False):
    """Observed CPI scenarios for STATUS instructions, or None if uncalibrated.

    The calibration measured pure-host STATUS brackets. Applying it to new
    host code, including launch/copy wrappers, is an extrapolation. Exclude
    device WAIT before combining it with device timing; CLEAR/startup/UART
    require separate terms. Extrema are observations, not proven bounds.
    Unmeasured carriers require explicit allow_target_extrapolation=True,
    assuming the same CPU CPI despite clock/carrier/memory placement changes.
    """
    if type(instructions) is not int or instructions < 0:
        raise ValueError("instructions must be a nonnegative integer")
    if type(allow_target_extrapolation) is not bool:
        raise ValueError("allow_target_extrapolation requires explicit boolean")
    host = cost_resources()["host"]
    statuses = host["carrier_calibration_status"]
    if carrier not in statuses:
        raise ValueError("undeclared carrier")
    calibration = host["calibration"]
    if calibration is None or statuses[carrier] is None and not allow_target_extrapolation:
        return None
    return {key: math.ceil(instructions * value)
            for key, value in calibration["cycles_per_instruction"].items()}


def link_seconds(payload_bytes, *, clock_hz, protocol_efficiency):
    """Serialize emitted transfer bytes using explicit link clock and efficiency.

    The caller includes IMEM writes and every actual crossing with its true
    multiplicity. Payload size is not inferred from public tensor dimensions.
    """
    if type(payload_bytes) is not int or payload_bytes < 0:
        raise ValueError("payload_bytes must be a nonnegative integer")
    _positive(clock_hz, "clock_hz")
    _positive(protocol_efficiency, "protocol_efficiency")
    if protocol_efficiency > 1:
        raise ValueError("protocol_efficiency cannot exceed one")
    width = cost_resources()["link"]["bits_per_link_cycle"]
    return payload_bytes * 8 / (width * clock_hz * protocol_efficiency)


def _spike_tool(path):
    # Execute the specified external Spike profile helper helper without creating bytecode beside it.
    path = _safe(path)
    source = path.read_bytes()
    module = ModuleType("_atlas_external_spike_profile")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module, sha256(source).hexdigest()


@dataclass(frozen=True)
class HostStepCount:
    elf_sha256: str
    executable_segments_sha256: str
    input_pages_sha256: str
    request_sha256: str
    uart_sha256: str
    spike_profiles_tool_sha256: str
    instructions: int
    clear_instructions: int | None
    phase_instructions: tuple[tuple[str, int | None], ...]
    residual_instructions: int
    device_starts: int | None
    imem_words_written: int | None
    input_transfer_bytes: int | None
    output_transfer_bytes: int | None
    bind_instructions: int | None

    def to_record(self):
        return {"schema": "atlas.host_step_count.v1", "backend": "spike",
                "scope": "generated STATUS bracket; CLEAR recorded separately; startup/UART excluded",
                **asdict(self)}



def _host_records(tool, uart):
    """Use external Spike profile helper's full parser; preserve unknowns in newer partial receipts."""
    import re

    text = uart.read_text()
    try:
        return tool.records(uart)
    except ValueError as error:
        if not str(error).startswith("Missing ATLAS "):
            raise
    statuses = re.findall(r"^ATLAS STATUS (-?\d+) CYCLES (\d+)$", text, re.M)
    if len(statuses) != 1:
        raise ValueError("missing or duplicate STATUS record")
    result = {"status": int(statuses[0][0]), "instructions": int(statuses[0][1]),
              "complete": bool(text.splitlines() and text.splitlines()[-1] == "ATLAS COMPLETE")}
    for prefix, group in (("ATLAS DEVICE ", "device"), ("ATLAS PHASES ", "phase")):
        rows = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
        if len(rows) > 1:
            raise ValueError("duplicate phase/device record")
        if rows:
            tokens = rows[0].split()
            if len(tokens) % 2:
                raise ValueError("incomplete phase/device record")
            for name, value in zip(tokens[::2], tokens[1::2]):
                key = group + "_" + name.lower()
                if key in result or not value.isdecimal():
                    raise ValueError("invalid phase/device count")
                result[key] = int(value)
    return result


def count_host_step(elf, launch_dir, *, spike_profiles_tool):
    """Read a successful arbitrary emitted step's Spike launch, authenticating code.

    Reuses external Spike profile helper's executable-segment and phase parser, without operation
    names, package-number assumptions or a fixed shape latency lookup. The
    request's bound input pages are hashed to distinguish different snapshots.
    Named phases remain separate: callers must not add WAIT to device timing.
    """
    elf, launch = _safe(elf), _safe(launch_dir)
    tool, tool_digest = _spike_tool(spike_profiles_tool)
    raw = elf.read_bytes()
    request_bytes = _safe(launch / "request.json").read_bytes()
    request = json.loads(request_bytes)
    if request.get("kind") != "elf" or request.get("record_tag") != "ATLAS":
        raise ValueError("counting requires an ATLAS emitted ELF Spike launch")
    if sha256(_safe(request["elf"]).read_bytes()).digest() != sha256(raw).digest():
        raise ValueError("Spike request ELF differs from emitted ELF")
    executable = tool.executable_segments(elf)
    if executable != tool.executable_segments(_safe(launch / "payload.elf"), elf):
        raise ValueError("Spike payload executable differs from emitted ELF")
    uart = _safe(launch / "uart.log")
    records = _host_records(tool, uart)
    if records["status"] != 0 or records["complete"] is not True:
        raise ValueError("Spike launch did not complete successfully")
    names = ("load", "start", "wait", "in", "out")
    phases = tuple((name, records.get("phase_" + name)) for name in names)
    counts = [records["instructions"], records.get("phase_clear"),
              records.get("device_starts"), records.get("phase_words"),
              records.get("phase_inbytes"), records.get("phase_outbytes"),
              *(count for _, count in phases)]
    if any(type(value) is not int or value < 0 for value in counts if value is not None):
        raise ValueError("invalid instruction or transfer count")
    residual = records["instructions"] - sum(count for _, count in phases if count is not None)
    if residual < 0:
        raise ValueError("internal phases exceed STATUS instructions")
    pages = request.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Spike request requires bound input pages")
    digest = sha256()
    addresses = set()
    for page in sorted(pages, key=lambda row: row["address"]):
        address, payload = page["address"], bytes.fromhex(page["data"])
        if type(address) is not int or address < 0 or address in addresses or not payload:
            raise ValueError("invalid bound input page")
        addresses.add(address)
        digest.update(address.to_bytes(8, "little"))
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return HostStepCount(
        sha256(raw).hexdigest(), executable, digest.hexdigest(),
        sha256(request_bytes).hexdigest(), sha256(uart.read_bytes()).hexdigest(), tool_digest,
        records["instructions"], records.get("phase_clear"), phases, residual,
        records.get("device_starts", records.get("phase_starts")), records.get("phase_words"),
        records.get("phase_inbytes"), records.get("phase_outbytes"), records.get("phase_bind"),
    )


def profile_emitted_steps(bundle, work, *, spike_profiles_tool, timeout_seconds=600):
    """Execute a newly emitted composed kit in Spike and count its ELF steps.

    Uses the existing correctness-checking composed simulator. Requires its
    pinned model and tool environment. The entire child process group is
    terminated at a bounded deadline (less than twenty minutes).
    """
    _positive(timeout_seconds, "timeout_seconds")
    if timeout_seconds >= 1200:
        raise ValueError("profile deadline must be less than twenty minutes")
    bundle, work = _safe(bundle), _safe(work)
    if work.exists():
        raise ValueError("profile work directory must be new")
    # Check inventory paths before any runner can access them. No tree traversal.
    for line in _safe(bundle / "SHA256SUMS").read_text().splitlines():
        _, member = line.split("  ", 1)
        if Path(member).is_absolute() or ".." in Path(member).parts:
            raise ValueError("invalid kit member")
        _safe(bundle / member)
    manifest = json.loads(_safe(bundle / "manifest.json").read_text())
    regions = manifest["composed"]["regions"]
    if any(region["kind"] != "elf" for region in regions):
        raise ValueError("instruction counting requires emitted ELF steps")
    work.mkdir(parents=True)
    logs = work / "simulation"
    script = ("import sys; from pathlib import Path; "
              "from atlas_mlir.chiprunner.composed import execute; "
              "execute(Path(sys.argv[1]), Path(sys.argv[2]), backend='sim')")
    with (work / "profile.log").open("wb") as output:
        process = subprocess.Popen([sys.executable, "-B", "-c", script, str(bundle), str(logs)],
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout_seconds)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
    if code:
        raise ValueError("emitted-step Spike profile failed; see profile.log")
    result = {}
    for index, region in enumerate(regions, 1):
        result[region["id"]] = count_host_step(
            _safe(bundle / region["elf"]), _safe(logs / f'launch-{index}-{region["id"]}'),
            spike_profiles_tool=spike_profiles_tool)
    (work / "host-counts.json").write_text(json.dumps(
        {identity: count.to_record() for identity, count in result.items()}, indent=2) + "\n")
    return result


def _instruction_sections(raw):
    """(address, bytes) of every allocated SHF_EXECINSTR PROGBITS section of a little-endian ELF64."""
    import struct

    if raw[:6] != b"\x7fELF\x02\x01":
        raise ValueError("emitted ELF must be little-endian ELF64")
    offset, = struct.unpack_from("<Q", raw, 40)
    size, count = struct.unpack_from("<HH", raw, 58)
    sections = []
    for index in range(count):
        _, kind, flags, address, start, length = struct.unpack_from("<IIQQQQ", raw, offset + index * size)
        if kind == 1 and flags & 0x6 == 0x6 and length:
            body = raw[start:start + length]
            if len(body) != length:
                raise ValueError("emitted ELF instruction section is truncated")
            sections.append((address, body))
    return sorted(sections)


@dataclass(frozen=True)
class HostProgramCount:
    elf_sha256: str
    executable_sections_sha256: str
    request_sha256: str
    uart_sha256: str
    spike_profiles_tool_sha256: str | None
    instructions: int
    device_retired_instructions: int
    device_launches: int
    phase_instructions: tuple[tuple[str, int | None], ...]
    clear_instructions: int | None
    imem_words_written: int | None
    residual_instructions: int
    host_instructions_excluding_wait: int | None
    bind_instructions: int | None

    def to_record(self):
        return {"schema": "atlas.host_program_count.v1", "backend": "spike",
                "scope": "generated DDR STATUS bracket; CLEAR recorded separately when available; startup/binding/UART excluded",
                "host_device_exclusive_split": (
                    "STATUS minus measured WAIT; remaining host work retained"
                    if self.host_instructions_excluding_wait is not None else None), **asdict(self)}


def count_ddr_host_program(elf, execution_dir, *, run_record, spike_profiles_tool):
    """Count an arbitrary single DDR ELF after a successful simulated run.

    The DDR worker's result.instructions counts device ISA instructions. Host
    instructions come only from the generated STATUS rdcycle bracket in Spike.
    Missing optional PHASES counters remain unknown; a measured WAIT enables
    STATUS-minus-WAIT composition. Executable PT_LOAD bytes authenticate live DDR.
    """
    import re
    import struct

    elf, execution = _safe(elf), _safe(execution_dir)
    # The counts come from the kit's own STATUS and PHASES records; a named profile helper is only recorded.
    tool_digest = None if spike_profiles_tool is None else _spike_tool(spike_profiles_tool)[1]
    if json.loads(_safe(run_record).read_text()).get("verdict") != "EXACT":
        raise ValueError("DDR instruction count requires a successful EXACT run")
    request_bytes = _safe(execution / "request.json").read_bytes()
    request = json.loads(request_bytes)
    raw = elf.read_bytes()
    if request["entry"] != int.from_bytes(raw[24:32], "little"):
        raise ValueError("DDR entry differs from emitted ELF")
    # Instruction sections must be unchanged in live DDR. A loadable segment can also hold .data and .bss,
    # which the program writes, so whole executable segments cannot be compared after the run.
    code = _instruction_sections(raw)
    if not code:
        raise ValueError("emitted ELF has no instruction sections")
    digest = sha256()
    with _safe(request["ddr"]).open("rb") as memory:
        for address, body in code:
            offset = address - request["ddr_base"]
            if offset < 0 or offset + len(body) > request["ddr_bytes"]:
                raise ValueError("instruction section is outside board DDR")
            memory.seek(offset)
            live = memory.read(len(body))
            if len(live) != len(body):
                raise ValueError("DDR instruction section is truncated")
            if live != body:
                raise ValueError("DDR instructions differ from emitted ELF")
            digest.update(struct.pack("<QQ", address, len(body)))
            digest.update(body)
    executable = digest.hexdigest()
    uart = _safe(execution / "uart.log").read_bytes()
    tag = request["record_tag"]
    text = uart.decode()
    statuses = re.findall(r"^" + re.escape(tag) + r" STATUS (-?\d+) CYCLES (\d+)$", text, re.M)
    if len(statuses) != 1 or statuses[0][0] != "0" or text.splitlines()[-1] != tag + " COMPLETE":
        raise ValueError("DDR launch did not complete successfully")
    result = json.loads(_safe(execution / "result.json").read_text())
    if result.get("exit") != 0:
        raise ValueError("DDR worker did not exit successfully")
    device_instructions, launches = result["instructions"], result["launches"]
    if any(type(value) is not int or value < 0 for value in (device_instructions, launches)):
        raise ValueError("invalid device instruction or launch count")
    phase_lines = re.findall(r"^" + re.escape(tag) + r" PHASES (.+)$", text, re.M)
    if len(phase_lines) > 1:
        raise ValueError("duplicate DDR PHASES record")
    fields = {}
    if phase_lines:
        tokens = phase_lines[0].split()
        if len(tokens) % 2:
            raise ValueError("incomplete DDR PHASES record")
        for name, value in zip(tokens[::2], tokens[1::2]):
            if name in fields or not value.isdecimal():
                raise ValueError("invalid DDR PHASES counter")
            fields[name] = int(value)
    phases = tuple((name, fields.get(name.upper())) for name in ("load", "start", "wait", "in", "out"))
    instructions = int(statuses[0][1])
    residual = instructions - sum(value for _, value in phases if value is not None)
    if residual < 0:
        raise ValueError("internal phases exceed STATUS instructions")
    wait = fields.get("WAIT")
    return HostProgramCount(sha256(raw).hexdigest(), executable, sha256(request_bytes).hexdigest(),
                            sha256(uart).hexdigest(), tool_digest, instructions,
                            device_instructions, launches, phases, fields.get("CLEAR"), fields.get("WORDS"),
                            residual, instructions - wait if wait is not None else None, fields.get("BIND"))


def profile_ddr_program(bundle, work, *, spike_profiles_tool, timeout_seconds=600):
    """Execute a newly emitted single-ELF DDR kit and count its host instructions.

    Fresh job-local simulated DDR prevents prior board state from supplying
    hidden inputs. Existing DDR loader, output hashes and EXACT checks run in
    full. A deadline signal unwinds the transport, which kills its worker group.
    """
    _positive(timeout_seconds, "timeout_seconds")
    if timeout_seconds >= 1200:
        raise ValueError("profile deadline must be less than twenty minutes")
    bundle, work = _safe(bundle), _safe(work)
    if work.exists():
        raise ValueError("profile work directory must be new")
    for line in _safe(bundle / "SHA256SUMS").read_text().splitlines():
        _, member = line.split("  ", 1)
        if Path(member).is_absolute() or ".." in Path(member).parts:
            raise ValueError("invalid kit member")
        _safe(bundle / member)
    work.mkdir(parents=True)
    script = '''import json,signal,sys
from pathlib import Path
from atlas_mlir.chiprunner.ddr import plan,execute
from atlas_mlir.chiprunner.ddr_sim import SimulatedBoard
def deadline(*unused):
    raise TimeoutError("host profile deadline")
signal.signal(signal.SIGTERM,deadline)
bundle,work=map(Path,sys.argv[1:])
run=plan(bundle)
transport=SimulatedBoard(work/"board",bundle,run["board"],run["ddr"])
try:
    execute(bundle,transport,work/"run")
    (work/"execution.json").write_text(json.dumps({"path":str(transport.work)}))
finally:
    transport.close()
'''
    with (work / "profile.log").open("wb") as output:
        process = subprocess.Popen([sys.executable, "-B", "-c", script, str(bundle), str(work)],
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout_seconds)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise
    if code:
        raise ValueError("emitted DDR Spike profile failed; see profile.log")
    execution = _safe(json.loads((work / "execution.json").read_text())["path"])
    result = count_ddr_host_program(bundle / "chip.elf", execution, run_record=work / "run/run.json",
                                    spike_profiles_tool=spike_profiles_tool)
    (work / "host-counts.json").write_text(json.dumps(result.to_record(), indent=2) + "\n")
    return result
