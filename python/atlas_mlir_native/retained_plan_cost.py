"""Price a whole synchronous application from its retained, executed publication."""
import hashlib
import json
import math
from dataclasses import replace
from fractions import Fraction

from merlin.compiler.planning.complete_plan_cost import CompletePlanCost, CompletePlanCostRange

from .plan_cost import _safe, cost_resources, host_cycle_range, onchip_copy_calibration


def _digest(path):
    return hashlib.sha256(_safe(path).read_bytes()).hexdigest()


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _onchip_instructions(host):
    """CLEAR, BIND, and STATUS less WAIT and the copy brackets of one linked ELF's Spike record; None if unknown.

    LOAD, including every IMEM store, stays in the CPI term. WAIT is replaced by device timing and the copy brackets
    by separately calibrated copies.
    """
    if host.get("schema") != "atlas.host_program_count.v1":
        raise ValueError("unsupported host timing receipt")
    phases = dict(host["phase_instructions"])
    counts = (host.get("host_instructions_excluding_wait"), host.get("clear_instructions"),
              host.get("bind_instructions"), host.get("imem_words_written"), host.get("instructions"))
    if (set(phases) != {"load", "start", "wait", "in", "out"}
            or any(value is None for value in (*counts, *phases.values()))):
        return None
    inputs, clear, bind, words, instructions = counts
    if sum(phases.values()) > instructions:
        raise ValueError("on-chip phases exceed STATUS instructions")
    if any(type(value) is not int or value < 0 for value in (*phases.values(), *counts)):
        raise ValueError("invalid on-chip host instruction count")
    if inputs != instructions - phases["wait"]:
        raise ValueError("invalid Spike host work after excluding device wait")
    if phases["load"] < words:
        raise ValueError("IMEM LOAD phase is shorter than its published words")
    return inputs + clear + bind - phases["in"] - phases["out"]


EXCLUDES_JTAG = ("The price excludes external JTAG time: the target declares no upload rate, so selection keeps "
                 "every external transfer from growing")


def _atlas_clock(carrier):
    """The Atlas clock the declaration gives this carrier, refusing when it gives none."""
    from .soc import clock_hz

    hz = clock_hz("atlas", carrier)
    if hz is None:
        raise ValueError(f"the declaration gives Atlas no clock on carrier {carrier}")
    return hz


def _onchip_host_term(host, instructions, *, target, carrier, clock_hz, cpi, copy_rates):
    """Unrounded host cycles of one linked ELF at one declared observation corner, and the calibration it used.

    None when the carrier or clock has no host or copy calibration.
    """
    if host_cycle_range(instructions, carrier=carrier) is None:
        return None
    calibrated = onchip_copy_calibration(target, carrier, clock_hz)
    if calibrated is None:
        return None
    calibration, rates = calibrated
    copied = (host["input_transfer_bytes"], host["output_transfer_bytes"])
    if any(type(count) is not int or count < 0 for count in copied):
        raise ValueError("invalid on-chip copy bytes")
    try:
        host_cpi = Fraction(str(target["host"]["calibration"]["cycles_per_instruction"][cpi]))
    except KeyError:
        raise ValueError("cpi must name a declared host CPI observation") from None
    term = instructions * host_cpi + sum(count * rates[direction][rate] for count, direction, rate
                                         in zip(copied, ("in", "out"), copy_rates, strict=True))
    return term, calibration


def price_staged(steps, *, carrier, clock_hz, cpi, copy_rates, target_identity, device_cycles):
    """Price a bench-staged on-chip kit as the sum of its steps' on-chip prices; None unless every step is priced.

    Each step is one linked ELF, priced exactly as a single-ELF on-chip plan. device_cycles is the kit's device term,
    at the declared Atlas clock; None (not timed) leaves the kit unknown. The price excludes external JTAG time, so
    selection must keep every external transfer from growing. The host term is rounded once, over the whole kit.
    """
    if not steps or device_cycles is None:
        return None
    target = cost_resources()
    total = Fraction(0)
    for host in steps:
        instructions = _onchip_instructions(host)
        if instructions is None:
            return None
        priced = _onchip_host_term(host, instructions, target=target, carrier=carrier, clock_hz=clock_hz, cpi=cpi,
                                   copy_rates=copy_rates)
        if priced is None:
            return None
        total += priced[0]
        calibration = priced[1]
    model_identity = _identity(["staged", target, carrier, cpi, copy_rates])
    provenance = tuple(item for host in steps for item in (host["elf_sha256"], host["uart_sha256"]))
    return CompletePlanCost(device_cycles, math.ceil(total), _atlas_clock(carrier), clock_hz, target_identity,
        model_identity,
        (*provenance, f"{calibration['evidence']}; {calibration['status']}",
         f"{len(steps)} staged steps; host CPI {cpi}; copy observations {copy_rates}",
         "Sum of every step's CLEAR plus BIND plus STATUS; WAIT replaced by the device term; copy phases replaced by "
         "calibrated copies; IMEM charged in LOAD",
         EXCLUDES_JTAG))


def price_deployment(directory, *, device, host, carrier, dma_placement,
                     allow_target_extrapolation=False, cpi="nominal", copy_rates=("nominal", "nominal")):
    """Compose matching generated device/Spike measurements at the declared target.

    dma_placement must come from the placement being modeled. A serially
    backpressured DMA path is a point estimate at its executed rate. Only an
    independent local DDR path permits the fixed-plus-serialized range proof.
    Host and IMEM payload transit is serialized and excludes device DMA.
    cpi names the declared host CPI observation. On chip, copy_rates selects
    the observed cycles per byte for each direction. The on-chip price excludes
    external JTAG time; selection checks transfer geometry across candidates.
    Device timing must be at the Atlas clock the declaration gives the carrier.
    """
    directory = _safe(directory)
    app = directory / "compiled/application"
    manifest = json.loads(_safe(app / "manifest.json").read_bytes())
    candidate = device["candidate_identity"]
    artifacts = {key: _digest(app / key) for key in
                 ("selected-plan.json", "deployment.json", "source-request.json")}
    if (candidate["application_manifest_sha256"] != _digest(app / "manifest.json")
            or candidate["request_digest"] != manifest["request_digest"]
            or candidate["artifacts"] != artifacts
            or any(manifest["stage_artifacts"].get(k) != v for k, v in artifacts.items())
            or candidate["bundle_manifest_sha256"] != _digest(directory / "bundle/manifest.json")
            or candidate["bound_window_sha256"] != _digest(directory / "bundle/window.bin")
            or host["elf_sha256"] != _digest(directory / "kit/chip.elf")):
        raise ValueError("cost receipts refer to a different emitted application")
    if (host.get("schema") != "atlas.host_program_count.v1"
            or device.get("schema") != "atlas.application_device_cost.v1"):
        raise ValueError("unsupported host or device timing receipt")
    if host["device_launches"] != device["starts"] or device["starts"] != len(device["launches"]):
        raise ValueError("Spike and cycle model disagree on executed launches")
    if host["imem_words_written"] is None or host["host_instructions_excluding_wait"] is None:
        return None
    if host["imem_words_written"] != device["imem_words_written"]:
        raise ValueError("Spike and cycle-model replay disagree on IMEM publication")
    if host.get("clear_instructions") is None or host.get("bind_instructions") is None:
        return None
    phases = dict(host["phase_instructions"])
    inputs = host["host_instructions_excluding_wait"]
    if inputs != host["instructions"] - phases["wait"]:
        raise ValueError("invalid Spike host work after excluding device wait")
    load = phases.get("load")
    if load is None:
        return None
    if load < host["imem_words_written"]:
        raise ValueError("IMEM LOAD phase is shorter than its published words")
    if dma_placement == "onchip":
        instructions = _onchip_instructions(host)
        if instructions is None:
            return None
    else:
        # DDR prices the IMEM payload as serialized bytes. Keep the rest of LOAD as host work.
        instructions = (inputs + host["clear_instructions"] + host["bind_instructions"]
                        - host["imem_words_written"])
    cycles = host_cycle_range(instructions, carrier=carrier,
                              **({"allow_target_extrapolation": True} if allow_target_extrapolation else {}))
    if cycles is None:
        return None
    if cpi not in cycles:
        raise ValueError("cpi must name a declared host CPI observation")
    target = cost_resources()
    link = target["link"]
    launches = device["launches"]
    if not launches or sum(row["device_cycles"] for row in launches) != device["device_cycles"]:
        raise ValueError("device total differs from executed launch costs")
    signatures = {(row["memory_model_sha256"], _identity(row["model_source_sha256"]),
                   row["inventory_sha256"], tuple(map(tuple, row.get("link_service", ()))))
                  for row in launches}
    if len(signatures) != 1 or any(row["device_clock_hz"] != device["device_clock_hz"] for row in launches):
        raise ValueError("launch model or clock changed within the application")
    curve, model, inventory, encoded = signatures.pop()
    service = dict(encoded)
    deployment = json.loads(_safe(app / "deployment.json").read_bytes())
    host_clock = deployment["provider"]["sys_clk_freq_hz"]
    model_identity = _identity([curve, model, inventory, service, target, carrier, allow_target_extrapolation, cpi,
                                copy_rates])
    if device["device_clock_hz"] != _atlas_clock(carrier):
        raise ValueError("device timing is not at the Atlas clock the declaration gives this carrier")
    provenance = (candidate["application_manifest_sha256"], host["elf_sha256"], host["uart_sha256"])
    if dma_placement == "onchip":
        if _digest(directory / "kit/window.bin") != candidate["bound_window_sha256"]:
            raise ValueError("JTAG kit window differs from the timed window")
        if (service or device.get("placement") != "onchip"
                or deployment["provider"]["window"] != deployment["window"]):
            raise ValueError("timing is not for the deployed on-chip window and clock")
        calibrated = onchip_copy_calibration(target, carrier, host_clock)
        if calibrated is None:
            return None
        calibration = calibrated[0]
        expected_model = dict(frequencyGHz=device["device_clock_hz"] / 1_000_000_000,
                              fixed_latency_cycles=target["dma"]["fixed_latency_cycles"])
        if curve != _identity(expected_model):
            raise ValueError("timed on-chip DMA differs from the target scenario")
        if host["images"] != [row["program_sha256"] for row in launches]:
            raise ValueError("Spike and replay disagree on the executed image order")
        copied = (host["input_transfer_bytes"], host["output_transfer_bytes"])
        if (any(type(count) is not int or count < 0 for count in copied)
                or sum(copied) != device["host_transfer_bytes"]):
            raise ValueError("Spike and replay disagree on on-chip copy bytes")
        priced = _onchip_host_term(host, instructions, target=target, carrier=carrier, clock_hz=host_clock, cpi=cpi,
                                   copy_rates=copy_rates)
        if priced is None:
            return None
        # Round the whole host term once. The unrounded term is affine in each observation.
        host_cycles = math.ceil(priced[0])
        return CompletePlanCost(device["device_cycles"], host_cycles, device["device_clock_hz"],
            host_clock, manifest["target_identity"], model_identity,
            (*provenance, f"{calibration['evidence']}; {calibration['status']}",
             f"Host CPI {cpi}; copy observations {copy_rates}; DMA fixed latency {target['dma']['fixed_latency_cycles']} "
             f"cycles, the {target['dma']['resource']} timing scenario",
             "CLEAR plus BIND plus STATUS; WAIT replaced by device timing; copy phases replaced by calibrated copies; IMEM charged in LOAD",
             EXCLUDES_JTAG))
    width = link["bits_per_link_cycle"]
    if dma_placement == "local-ddr" and not service:
        rates = tuple(Fraction(link["clock_hz"][k] * width, 8) *
                      Fraction(str(link["protocol_efficiency"][k])) for k in ("lower", "nominal", "upper"))
    elif dma_placement == "dma-ddr-serial-tandem" and service.get("placement") == dma_placement:
        if int(service["width_bits"]) != width:
            raise ValueError("timed link width differs from declared target")
        rate = Fraction(int(service["clock_hz"]) * width, 8) * Fraction(service["protocol_efficiency"])
        rates = (rate, rate, rate)
    else:
        raise ValueError("declared DMA placement differs from executed memory model")
    if any(rate.denominator != 1 for rate in rates):
        raise ValueError("link service requires whole bytes per second")
    base = CompletePlanCost(device["device_cycles"], cycles[cpi], device["device_clock_hz"],
        host_clock, manifest["target_identity"], model_identity,
        (*provenance, "CLEAR plus BIND plus STATUS excluding WAIT and one store per published IMEM word; includes launch instructions"))
    return CompletePlanCostRange(base, device["host_transfer_bytes"] + 4 * device["imem_words_written"],
        tuple(map(int, rates)), _identity(link),
        ("Serialized host payload and IMEM words, each timed once here; DMA already timed by the device model",
         f"target {cpi} CPI; cross-carrier extrapolation=" + str(allow_target_extrapolation)))
