"""penguin-perfmodel's report as the gate reads it: printed unit counts, every DMA transfer, --seed, and the bounds.

A stand-in CLI writes a fixed JSON report and prints a fixed summary, so these run without a penguin-perfmodel checkout.
"""
import json
from pathlib import Path
import stat
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/atlas_mlir/exactness"))
import penguin_model  # noqa: E402
import penguin_runtime  # noqa: E402

BASE = 0x8000_8000
VMEM_BASE = 0x200C_0000
WINDOW = 0x10000
ARENA = 0x1000
REPORT = dict(hardware="atlas", numerics="rtl", tile=32, cycles=10, instructions=4, stop="halt", halt="ebreak",
              error=None, pc=12, wall_seconds=0.0,
              dma=[dict(op="load", mem="dram", addr=BASE, vmem=0, bytes=64, cycle=3),
                   dict(op="store", mem="dram", addr=BASE + 0x100, vmem=64, bytes=64, cycle=9)])
SUMMARY = ("Per-unit statistics\n"
           "  DMA0:\n    Instructions: 2\n    Busy Cycles:  5\n    Utilization:  50.0%\n"
           "  SALU0:\n    Instructions: 2\n    Busy Cycles:  3\n    Utilization:  30.0%\n")
FAKE = """import json, sys
args = sys.argv[1:]
open(sys.argv[0] + ".argv", "a").write(json.dumps(args) + "\\n")
json.dump(json.load(open(sys.argv[0] + ".json")), open(args[args.index("--json") + 1], "w"))
sys.stdout.write(open(sys.argv[0] + ".out").read())
for flag in ("--dump-dram", "--dump-vmem"):
    for i, arg in enumerate(args):
        if arg == flag:
            path, rest = args[i + 1].split("@")
            open(path, "wb").write(bytes(int(rest.split(":")[1])))
code = int(open(sys.argv[0] + ".exit").read())
if code:
    sys.stderr.write("schedule error: injected")
raise SystemExit(code)
"""


@pytest.fixture(autouse=True)
def fake_checkout(monkeypatch):
    monkeypatch.setattr(penguin_model, "_check_source", lambda root: (penguin_model.PENGUIN_PIN, ""))


def fake_binary(directory, report, exit=0):
    binary = directory / penguin_model.RUNNER
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text(f"#!{sys.executable}\n{FAKE}")
    binary.with_suffix(".build.json").write_text(json.dumps(penguin_model._record(binary)))
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    Path(f"{binary}.json").write_text(json.dumps(report))
    Path(f"{binary}.out").write_text(SUMMARY)
    Path(f"{binary}.exit").write_text(str(exit))
    return binary


def runtime(arena=ARENA, base=BASE):
    """A runtime holding only what check_dma and dma_record read."""
    rt = object.__new__(penguin_runtime.PenguinFunctionalRuntime)
    rt.starts, rt.dma = 1, dict(load=0, store=0)
    rt.dma_window = penguin_runtime.dma_window(base, WINDOW + arena, WINDOW)
    rt.dma_bytes, rt.dma_spans, rt.dma_sequence = penguin_runtime.Counter(), {}, penguin_runtime.sha256()
    rt.dma_transfers, rt.dma_beyond_active = 0, 0
    return rt


@pytest.mark.parametrize("report", [{}, {"dma": {}}, {"dma": None}, {"dma": ""}])
def test_a_report_without_a_dma_array_is_refused(report):
    with pytest.raises(AssertionError, match="JSON array"):
        penguin_model.run_dma(report)


def test_malformed_dma_records_are_refused():
    assert [row["op"] for row in penguin_model.run_dma(REPORT)] == ["load", "store"]
    for row in (None, dict(op="copy", mem="dram", addr=0, vmem=0, bytes=1, cycle=0),
                dict(op="load", mem="dram", addr=-1, vmem=0, bytes=1, cycle=0),
                dict(op="load", mem="imem", addr=0, vmem=0, bytes=1, cycle=0),
                dict(op="load", bus=BASE, vmem=0, bytes=1, cycle=0)):
        with pytest.raises(AssertionError, match="malformed"):
            penguin_model.run_dma({"dma": [row]})


def test_run_program_passes_the_seed_and_reads_the_report(tmp_path):
    binary = fake_binary(tmp_path, REPORT)
    run = penguin_model.run_program(b"\0" * 8, binary=binary, scratch=tmp_path,
                                    dram=[(BASE, b"\1" * 16)], dump_dram=[(BASE, 16)])
    argv = json.loads(Path(f"{binary}.argv").read_text().splitlines()[-1])
    assert argv[argv.index("--seed") + 1] == "217" and run.seed == 217
    assert run.units["DMA0"] == dict(instructions=2, busy_cycles=5)
    assert run.busy_cycles() == {"DMA0": 5, "SALU0": 3}
    assert [row["op"] for row in run.dma] == ["load", "store"] and run.dram == [bytes(16)]


def test_in_window_transfers_pass_and_are_recorded():
    rt = runtime()
    rt.check_dma(REPORT["dma"] + [dict(op="load", mem="dram", addr=BASE + WINDOW, vmem=0, bytes=ARENA, cycle=20),
                                  dict(op="store", mem="vmem", addr=penguin_model.VMEM_BUS_BASE, vmem=0, bytes=64, cycle=21)],
                 active=0x200)
    record = rt.dma_record()
    assert record["transfers"] == 4 and record["bytes"] == dict(load=64 + ARENA, store=128)
    assert record["spans"]["load"] == dict(first=BASE, end=BASE + WINDOW + ARENA)
    assert record["transfers_beyond_active_prefix"] == 1


@pytest.mark.parametrize("row, message", [
    (dict(op="store", mem="dram", addr=BASE + WINDOW - 32, vmem=0, bytes=64, cycle=7), "DMA store leaves published window"),
    (dict(op="store", mem="dram", addr=BASE + WINDOW, vmem=0, bytes=64, cycle=7), "DMA store leaves published window"),
    (dict(op="load", mem="dram", addr=BASE - 64, vmem=0, bytes=64, cycle=7), "DMA load leaves published window"),
    (dict(op="load", mem="dram", addr=BASE + WINDOW + ARENA, vmem=0, bytes=64, cycle=7), "DMA load leaves published window"),
    (dict(op="load", mem="dram", addr=BASE, vmem=0, bytes=0, cycle=7), "DMA load leaves published window"),
    (dict(op="load", mem="dram", addr=BASE, vmem=penguin_model.VMEM_BYTES - 32, bytes=64, cycle=7), "DMA load leaves VMEM"),
    (dict(op="load", mem="vmem", addr=0, vmem=0x400, bytes=64, cycle=7), "DMA load reaches vmem through the bus"),
    (dict(op="store", mem="vmem", addr=BASE, vmem=0, bytes=64, cycle=7), "DMA store reaches vmem through the bus"),
    # Only the six banks of VMEM keep tiles for a later launch.
    (dict(op="load", mem="vmem", addr=penguin_model.VMEM_BUS_BASE - 32, vmem=0, bytes=64, cycle=7), "DMA load reaches vmem through the bus"),
    (dict(op="store", mem="vmem", addr=0x2018_0000 - 32, vmem=0, bytes=64, cycle=7), "DMA store reaches vmem through the bus"),
])
def test_out_of_bounds_transfer_fails(row, message):
    with pytest.raises(AssertionError, match=message):
        runtime().check_dma([REPORT["dma"][0], row], active=WINDOW)


def test_a_reported_store_past_the_window_fails(tmp_path):
    report = dict(REPORT, dma=REPORT["dma"] + [dict(op="store", mem="dram", addr=BASE + WINDOW, vmem=0, bytes=64, cycle=40)])
    run = penguin_model.run_program(b"\0" * 8, binary=fake_binary(tmp_path, report), scratch=tmp_path)
    with pytest.raises(AssertionError, match=r"DMA store leaves published window: 0x80018000\+64 .*cycle 40"):
        runtime().check_dma(run.dma, active=WINDOW)


def test_a_nonzero_exit_is_refused_before_its_report_is_read(tmp_path):
    with pytest.raises(RuntimeError, match="exited 1: schedule error: injected"):
        penguin_model.run_program(b"\0" * 8, binary=fake_binary(tmp_path, REPORT, exit=1), scratch=tmp_path,
                                  dump_dram=[(BASE, 64)])


def test_a_requested_trace_must_be_written(tmp_path):
    with pytest.raises(RuntimeError, match="requested Kanata trace"):
        penguin_model.run_program(b"\0" * 8, binary=fake_binary(tmp_path, REPORT), scratch=tmp_path, trace=True)


def test_dma_audit_requires_a_valid_trace():
    run = penguin_model.PenguinRun(10, 4, "halt", "ebreak", None, 12,
                                    units={"DMA0": {"instructions": 2}}, dma=REPORT["dma"])
    with pytest.raises(AssertionError, match="requested Kanata trace"):
        penguin_runtime.check_dma_evidence(run)
    run.trace = "written but invalid"
    with pytest.raises(AssertionError, match="invalid Kanata trace"):
        penguin_runtime.check_dma_evidence(run)
    run.trace = "Kanata\t0004\nL\t0\t0\t0: dma.load\nL\t1\t0\t1: dma.config\n"
    with pytest.raises(AssertionError, match="differs from its trace"):
        penguin_runtime.check_dma_evidence(run)


def test_repeat_launch_rejects_an_omitted_transfer(monkeypatch):
    trace = "Kanata\t0004\nL\t0\t0\t0: dma.load\nL\t1\t0\t1: dma.store\n"
    rt = runtime()
    rt.base = BASE
    rt.active_bytes, rt.constants = {"image": WINDOW}, {"image": []}
    rt.ranges, rt.image_plans = {"image": []}, {"image": {}}
    rt.memory = bytearray(WINDOW)
    rt.max_cycles = rt.max_instructions = 100
    rt.binary = rt.output = None
    rt.launches, rt._instructions, rt.kept = [], 0, b""
    monkeypatch.setattr(rt, "_program", lambda: (b"program", "image", None))

    reports = iter([REPORT["dma"], REPORT["dma"][:1]])

    def run_program(*args, **options):
        return penguin_model.PenguinRun(
            10, 4, "halt", "ebreak", None, 12, units={"DMA0": {"instructions": 2, "busy_cycles": 5}},
            dma=next(reports), dram=[bytes(WINDOW)], vmem=[b""], trace=trace if options.get("trace") else None,
        )

    monkeypatch.setattr(penguin_model, "run_program", run_program)
    rt._launch()
    rt.starts += 1
    with pytest.raises(AssertionError, match="DMA transfer list differs from its trace"):
        rt._launch()
    assert len(rt.launches) == 1


def test_dma_audit_accepts_a_config_only_launch():
    run = penguin_model.PenguinRun(
        5, 2, "halt", "ebreak", None, 4, units={"DMA0": {"instructions": 1}},
        trace="Kanata\t0004\nL\t0\t0\t0: dma.config\n",
    )
    assert not penguin_runtime.check_dma_evidence(run)


def test_onchip_transfers_accept_physical_bus_addresses_at_both_boundaries():
    rt = runtime(arena=0, base=VMEM_BASE)
    rows = [dict(op="load", mem="vmem", addr=VMEM_BASE, vmem=0, bytes=64, cycle=3),
            dict(op="store", mem="vmem", addr=VMEM_BASE + WINDOW - 64,
                 vmem=penguin_model.VMEM_BYTES - 64, bytes=64, cycle=9)]
    rt.check_dma(rows, active=WINDOW)
    assert rt.dma_record()["spans"] == {
        "load": {"first": VMEM_BASE, "end": VMEM_BASE + 64},
        "store": {"first": VMEM_BASE + WINDOW - 64, "end": VMEM_BASE + WINDOW},
    }


@pytest.mark.parametrize("change, message", [
    ({"addr": VMEM_BASE - 64}, "leaves published window"),
    ({"addr": VMEM_BASE + WINDOW}, "leaves published window"),
    ({"addr": VMEM_BASE + WINDOW - 32}, "leaves published window"),
    ({"addr": VMEM_BASE - penguin_model.VMEM_BUS_BASE}, "leaves published window"),
    ({"mem": "dram"}, "reaches dram through the bus"),
    ({"bytes": 0}, "leaves published window"),
    ({"vmem": penguin_model.VMEM_BYTES - 32}, "leaves VMEM"),
])
def test_onchip_transfers_refuse_wrong_domain_and_out_of_bounds_ranges(change, message):
    row = dict(op="load", mem="vmem", addr=VMEM_BASE, vmem=0, bytes=64, cycle=3)
    row.update(change)
    with pytest.raises(AssertionError, match=message):
        runtime(arena=0, base=VMEM_BASE).check_dma([row], active=WINDOW)


def test_declared_window_must_match_placement_and_fit_its_aperture():
    with pytest.raises(ValueError, match="declared memory placement"):
        penguin_runtime.dma_window(VMEM_BASE, WINDOW, WINDOW, memory="dram")
    with pytest.raises(ValueError, match="outside"):
        penguin_runtime.dma_window(VMEM_BASE, penguin_model.VMEM_BYTES, WINDOW, memory="vmem")
    with pytest.raises(ValueError, match="only DDR"):
        penguin_runtime.dma_window(VMEM_BASE, WINDOW + ARENA, WINDOW, memory="vmem")
