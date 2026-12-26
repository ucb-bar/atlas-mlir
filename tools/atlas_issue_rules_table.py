#!/usr/bin/env python3
"""Generate lib/AtlasIssueRulesTable.inc: penguin-perfmodel's timing model plus atlas-npu eee27e2 issue floors.
penguin-perfmodel (Rust) books each instruction as a Plan of row-stream accesses and resource holds
(src/hardware/{alu,lsu,mxu,vpu,xlu}.rs). This reads those units' default configurations and lane-box assignments
from the Rust source and applies the same plan formulas to fill the compiler's table; the rebuild mirrors
footprintOf and the reservation rules in lib/AtlasTiming.cpp, so change both together when rules change. Atlas issue
rules that penguin-perfmodel does not model are added on top from the atlas-npu RTL (end of derive).
Write: python3 tools/atlas_issue_rules_table.py --penguin CHECKOUT --revision COMMIT
Check: python3 tools/atlas_issue_rules_table.py --penguin CHECKOUT --check
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "lib/AtlasIssueRulesTable.inc"
SOURCES = ["src/configs/atlas.rs", "src/hardware/alu.rs", "src/hardware/lsu.rs", "src/hardware/mxu.rs",
           "src/hardware/vpu.rs", "src/hardware/xlu.rs"]
# The last cycle in which the RTL reports a source register as read, and the first in which a result register is free.
# The scheduler, its verifier, and check_delay_floors.py all read the table, so only these numbers catch a wrong release.
RELEASES = {
    "kVloadTiming": (35,),  # lsu/LSU.scala:193,324, no source register
    "kVstoreTiming": (34,),  # lsu/LSU.scala:194,322, no result register
    "kXluTiming": (33, 66),  # xlu/XLU.scala:124,127,163,187
    # vector/VectorFSM.scala:200,204,216 count the rows and :461,473 report the registers. A lane box adds its latency.
    "kVpuElementwiseTiming": (63, 66),
    "kVpuPackTiming": (63, 66),
    "kVpuUnpackTiming": (31, 67),  # laneBoxes/FP8Unpack.scala
    "kVpuRowSumTiming": (31, 39),  # laneBoxes/SumRedu.scala:50
    "kVpuRowMinMaxTiming": (31, 34),
    "kVpuColReduceTiming": (127, 130),
    "kVpuLoadImmPairTiming": (0, 65),
    "kVpuLoadImmSingleTiming": (0, 33),
}
# mxu/sa/SystolicArraySequencer.scala:207,209,665,670 and mxu/ipt/InnerProductTreesSequencer.scala:198,200,692,697.
MXU_RELEASE = 32, 33


def fail(message: str):
    raise SystemExit(f"issue-rules table: {message}")


def expect(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def field(text: str, block: str, name: str, rows: int) -> int:
    """Integer value of `name: <expr>` inside the Rust block starting at `block`; expr may use rows and ilog2."""
    start = text.find(block)
    expect(start >= 0, f"no {block!r} in the Rust source")
    m = re.search(rf"\b{name}:\s*([^,}}\n]+)", text[start:])
    expect(m is not None, f"{block}: no {name}")
    expr = m.group(1).strip()
    expect(re.fullmatch(r"[\w\s.()+*-]+", expr) is not None, f"{name}: unexpected expression {expr}")
    expr = expr.replace("rows.ilog2()", str(int(math.log2(rows))))
    expect(re.fullmatch(r"[\drows\s()+*-]+", expr) is not None, f"{name}: unexpected expression {expr}")
    return int(eval(expr, {"__builtins__": {}}, {"rows": rows}))


def camel_to_mnemonic(variant: str) -> str:
    return ".".join(p.lower() for p in re.findall(r"[A-Z][a-z0-9]*", variant))


def load(root: Path):
    texts = {s: (root / s).read_text() for s in SOURCES}
    digest = hashlib.sha256(b"".join(s.encode() + b"\0" + texts[s].encode() for s in SOURCES)).hexdigest()
    return texts, digest


def derive(texts) -> dict:
    atlas, alu, lsu, mxu, vpu, xlu = (texts[s] for s in SOURCES)
    R = int(re.search(r"const WIDTH: usize = (\d+);", atlas).group(1))
    bank = re.search(r"VMEM_BANK_BYTES: usize = (\d+) << (\d+);", atlas)
    g = {"rows": R, "line_bytes": R, "bank_bytes": int(bank.group(1)) << int(bank.group(2))}
    t = {"geometry": g}
    # ALU: result written at latency - 1 through the XRF write port; operands read at issue.
    lat = field(alu, "fn default() -> Self", "latency", R)
    t["kScalarTiming"] = (lat, (lat - 1, lat - 1))
    # LSU (LsuConfig::default)
    L = {n: field(lsu, "pub fn default(rows: u32)", n, R)
         for n in ("scalar_at", "load_writeback", "vector_read_at", "vector_latency")}
    wb = L["scalar_at"] + L["load_writeback"]
    # load: VMEM word at scalar_at, rd written at wb (a reader in that cycle sees the old value), ScalarLoad held [0, wb)
    t["kScalarLsuTiming"] = (0, L["scalar_at"], (L["scalar_at"], L["scalar_at"]), wb + 1, (0, wb - 1), (wb, wb))
    vr, vout = L["vector_read_at"], L["vector_read_at"] + L["vector_latency"]
    # vload: VMEM read port + bank rows [vr, vr+R), MRF write rows [vout, vout+R)
    t["kVloadTiming"] = (vr, vout, vout + R, (vr, vr + R - 1), (vr, vr + R - 1))
    # vstore: MRF read port rows [vr, vr+R), VMEM write port + bank rows [vout, vout+R)
    t["kVstoreTiming"] = (vr, vout, vr + R - 1, (vr, vr + R - 1), (vout, vout + R - 1))
    # MXU (MxuConfig::default)
    m = re.search(r"Mxu::Mxu0 => \(([^,]+), (\d+)\),\s*Mxu::Mxu1 => \(([^,]+), (\d+)\)", re.sub(r"//[^\n]*", "", mxu))
    expect(m is not None, "MxuConfig::default pipeline_depth/weight_skew match arms moved")
    ev = lambda e: int(eval(e, {"__builtins__": {}}, {"rows": R}))
    units = [(ev(m.group(1)), int(m.group(2))), (ev(m.group(3)), int(m.group(4)))]
    a = field(mxu, "Self { rows, stride", "read_at", R)
    s = field(mxu, "Self { rows, stride", "sram_latency", R)
    stride = field(mxu, "Self { rows, stride", "stride", R) if "stride: 1" in mxu else 1
    expect(stride == 1, "the compiler assumes an MXU row per cycle")
    t["kMxuTiming"], raw_w, raw_acc = [], [], []
    for depth, skew in units:
        feed, out = a + s, a + s + depth
        hold = (R - 1) * (stride + skew)
        # a later weight push writes column c at a+s+c; matmul reads column c through feed+c*skew+hold
        overwrite = max(feed + c * skew + hold + 1 - (a + s + c) for c in range(R))
        # in-flight matmuls: each spans [0, out+R) and the source port admits one per R cycles
        capacity = math.ceil((out + R) / R)
        # Popped MREGs remain busy through the last write (atlas-npu eee27e2
        # SystolicArraySequencer.scala:522-533,670-673 and ScalarCore.scala:123-146).
        t["kMxuTiming"].append(((out + 1, a + s + R), feed, a + R, capacity, overwrite,
                                ((a, a + R - 1), (a + s, a + s + R - 1), (a + s, a + s + R - 1), (a, a + R - 1))))
        # the rule orders a weight push before a matmul (RAW per column) or another push (WeightWrite held R cycles)
        raw_w.append(max(max(a + s + c + 1 - (feed + c * skew) for c in range(R)), R))
        # the rule orders an accumulator push before a matmul or another push: push_acc writes row r at a+s+r
        # through AccWrite and AccLoadPath; matmul.acc reads row r at a+r (RAW), a matmul writes through AccWrite
        # from out, a second push takes AccLoadPath from a+s
        raw_acc.append(max(s + 1, a + s + R - out, R))
    t["kMxuSourceReadAge"], t["kMxuPushResultAge"], t["kMxuPopResultAge"] = a, a + s, a + s
    # InnerProductTreesSequencer.scala:281-284,305-316 holds the accumulator
    # through the final push row even when the model accepts a shorter interval.
    t["kMxu1WeightUseAfterPush"], t["kMxu1AccumulatorUseAfterPush"] = raw_w[1], max(raw_acc[1], a + s + R)
    # VPU (VpuConfig::default)
    V = {n: field(vpu, "pub fn default(rows: u32)", n, R)
         for n in ("sram_latency", "lane_latency", "row_sum_latency", "unpack_latency")}
    vs, vl = V["sram_latency"], V["lane_latency"]
    e_out = vs + vl
    t["kVpuElementwiseTiming"] = ((0, R, 1), (e_out, e_out + R, 1), 2 * R - 1, e_out + 2 * R)
    p_out = 1 + vs + vl
    t["kVpuPackTiming"] = ((0, R, 1), (p_out, 0, 2), 2 * R - 1, p_out + 2 * (R - 1) + 1)
    u_out = vs + V["unpack_latency"]
    t["kVpuUnpackTiming"] = ((0, 0, 1), (u_out, u_out + R, 1), R - 1, u_out + 2 * R)
    rs_out = vs + V["row_sum_latency"]
    t["kVpuRowSumTiming"] = ((0, 0, 1), (rs_out, rs_out, 1), R - 1, rs_out + R)
    rm_out = vs + vl
    t["kVpuRowMinMaxTiming"] = ((0, 0, 1), (rm_out, rm_out, 1), R - 1, rm_out + R)
    c_out = (2 * R - 1) + vs + vl
    t["kVpuColReduceTiming"] = ((0, R, 1), (c_out, c_out + R, 1), 2 * R - 1, c_out + 2 * R)
    expect("let out = (2 * c.rows - 1) + c.sram_latency + c.lane_latency;" in vpu, "col_reduce timing changed")
    t["kVpuLoadImmPairTiming"] = ((0, 0, 1), (vl, vl + R, 1), 0, vl + 2 * R)
    t["kVpuLoadImmSingleTiming"] = ((0, 0, 1), (vl, 0, 1), 0, vl + R)
    slots = re.search(r"fn either_slot.*?\(0\.\.(\d+)\)", vpu, re.S)
    expect(slots is not None, "either_slot moved")
    t["kVpuIssueSlots"] = int(slots.group(1))
    # op classes and lane boxes from VectorUnit::plan
    plan = vpu[vpu.find("impl ExecutionUnit for VectorUnit"):]
    kinds, boxes = {}, {}
    for arm in re.finditer(r"((?:I::\w+ \{[^}]*\}\s*\|?\s*)+)=>\s*\{?\s*self\.(\w+)\(([^)]*\)?)", plan):
        names = [camel_to_mnemonic(v) for v in re.findall(r"I::(\w+)", arm.group(1))]
        fn, args = arm.group(2), arm.group(3)
        box = re.search(r"L::(\w+)", args)
        for n in names:
            kinds[n] = fn if fn != "vli" else ("vli_pair" if "pair(" in args else "vli_single")
            boxes[n] = box.group(1) if box else {"pack": "Pack", "unpack": "Unpack"}.get(fn, "Vli")
    cls_of = {"binary": "TwoInput", "unary": "SingleInput", "row_reduce": "RowReduce", "col_reduce": "ColReduce",
              "vli_pair": "LoadImmPair", "vli_single": "LoadImmSingle"}
    for fn, cls in cls_of.items():
        t[f"kVpu{cls}Ops"] = sorted(n for n, k in kinds.items() if k == fn)
    expect(kinds.get("vpack.bf16.fp8") == "pack" and kinds.get("vunpack.fp8.bf16") == "unpack", "pack/unpack moved")
    t["vpuClass"] = kinds
    order = re.findall(r"^\s{4}(\w+),", vpu[vpu.find("pub enum LaneBox"):vpu.find("}", vpu.find("pub enum LaneBox"))],
                       re.M)
    shared = [b for b in order if sum(1 for v in boxes.values() if v == b) > 1]
    t["kVpuLogicGroups"] = [(n, shared.index(b)) for b in shared for n in sorted(k for k, v in boxes.items() if v == b)]
    t["laneBoxes"] = boxes
    # XLU (XluConfig::default)
    xr, xs = field(xlu, "Self { rows, read_at", "read_at", R), field(xlu, "Self { rows, read_at", "sram_latency", R)
    first_in, xout = xr + xs, xr + xs + R
    t["kXluTiming"] = (xr, xout, xr + R - 1, xout + R, (first_in, xout + R - 1))
    # atlas-npu eee27e2 issue rules; each only adds delay to penguin's timing.
    expect(all(t[k][3][1] <= 34 for k in ("kVloadTiming", "kVstoreTiming")) and t["kXluTiming"][4][1] <= 65 and
           t["kVpuColReduceTiming"][3] <= 130 and t["kVstoreTiming"][2] <= 34 and t["kXluTiming"][2] <= 33,
           "an RTL floor is looser than penguin")
    # LSU.scala:193-194: a vector path is busy from issue through +34, so the next same-path command issues at +35.
    for k in ("kVloadTiming", "kVstoreTiming"):
        t[k] = (*t[k][:3], (0, 34), t[k][4])
    # LSU.scala:194,322-323: a vstore reports its source register as read while its path is busy, and ScalarCore.scala:
    # 150-171 asserts that no pop, transpose, or VPU op that writes the register issues before +35.
    t["kVstoreTiming"] = (*t["kVstoreTiming"][:2], 34, *t["kVstoreTiming"][3:])
    # vector/VectorFSM.scala:200-205,410-414: a column reduction reads its source twice and writes rows +66 to +129;
    # its slot takes no two-input or same-box op before +129 (:223-235).
    t["kVpuColReduceTiming"] = ((0, R, 1), (66, 66 + R, 1), 4 * R - 1, 130)
    t["kVpuColReducePassInterval"] = 2 * R
    # xlu/XLU.scala:137-188: the XLU takes a command only when idle, busy from issue through +65.
    # XLU.scala:124,163-166: it reports its source register as read until the last row has arrived at +33.
    t["kXluTiming"] = (*t["kXluTiming"][:2], 33, t["kXluTiming"][3], (0, 65))
    return t


def check_releases(t) -> None:
    ages = {name: t[name][2:2 + len(RELEASES[name])] for name in RELEASES}
    ages |= {f"kMxuTiming[{unit}]": (m[2], m[0][1]) for unit, m in enumerate(t["kMxuTiming"])}
    for name, age in ages.items():
        rtl = RELEASES.get(name, MXU_RELEASE)
        expect(age == rtl, f"{name} releases its registers at {age} and the RTL at {rtl}")


def verify(t) -> None:
    check_releases(t)
    expect(t["geometry"]["rows"] == 32, "the compiler assumes 32-row tensor registers")
    expect(all(m[3] >= 1 for m in t["kMxuTiming"]) and t["kVpuIssueSlots"] >= 1, "capacities must be positive")
    expect(all(m[5][0][0] == 0 for m in t["kMxuTiming"]), "MXU source ports must be taken from issue")
    ops = sum((t[f"kVpu{c}Ops"] for c in ("TwoInput", "SingleInput", "RowReduce", "ColReduce", "LoadImmPair",
                                           "LoadImmSingle")), [])
    expect(len(ops) == len(set(ops)) and len(ops) + 2 == len(t["vpuClass"]), "VPU op classes overlap or are missing")
    expect(len({n for n, _ in t["kVpuLogicGroups"]}) == len(t["kVpuLogicGroups"]), "an op is in two lane boxes")


def c(v):
    if isinstance(v, (tuple, list)):
        return "{" + ", ".join(map(c, v)) + "}"
    return f'"{v}"' if isinstance(v, str) else str(v)


def render(t, digest, revision):
    g = t["geometry"]
    lines = ["// Generated by tools/atlas_issue_rules_table.py; do not edit.",
             f"// Source: penguin-perfmodel revision {revision} baseline plus atlas-npu eee27e2 issue floors.",
             f"// {','.join(SOURCES)} sha256 {digest}.",
             "// Regenerate: python3 tools/atlas_issue_rules_table.py --penguin <checkout> --revision <commit>",
             f'static_assert(kLineBytes == {g["line_bytes"]} && kVmemBankBytes == {g["bank_bytes"]}, '
             '"issue-rules VMEM geometry changed");',
    ]
    for cls in ("Scalar", "ScalarLsu", "Vload", "Vstore"):
        lines.append(f"constexpr {cls}Timing k{cls}Timing = {c(t[f'k{cls}Timing'])};")
    lines += ["constexpr MxuTiming kMxuTiming[] = {",
              "    // {accumulatorRow0, poppedMreg}, weightReadAge, sourceReadRelease, computeCapacity, "
              "weightOverwriteAfterCompute,",
              "    // {sourcePorts, resultPorts, pushStream, accumulatorRead}"]
    for u in (0, 1):
        lines.append(f"    {c(t['kMxuTiming'][u])}, {' ' if u else ''}// MXU{u}")
    lines += ["};", "constexpr int " + ", ".join(f"{n} = {t[n]}" for n in
              ("kMxuSourceReadAge", "kMxuPushResultAge", "kMxuPopResultAge")) + ";",
              "// Earliest matmul or push on an MXU1 weight slot or accumulator after a push into it (RAW and port holds).",
              "constexpr int " + ", ".join(f"{n} = {t[n]}" for n in
              ("kMxu1WeightUseAfterPush", "kMxu1AccumulatorUseAfterPush")) + ";"]
    for cls in ("Elementwise", "Pack", "Unpack", "RowSum", "RowMinMax", "ColReduce", "LoadImmPair", "LoadImmSingle"):
        lines.append(f"constexpr VpuTiming kVpu{cls}Timing = {c(t[f'kVpu{cls}Timing'])};")
    lines += ["// the RTL reads a column reduction's source twice, the second pass this many cycles after the first.",
              f'constexpr int kVpuColReducePassInterval = {t["kVpuColReducePassInterval"]};',
              f'constexpr unsigned kVpuIssueSlots = {t["kVpuIssueSlots"]};']
    for declaration, values in [
            (f"const char *kVpu{cls}Ops", t[f"kVpu{cls}Ops"])
            for cls in ("TwoInput", "SingleInput", "RowReduce", "ColReduce", "LoadImmPair", "LoadImmSingle")
    ] + [("std::pair<const char *, int> kVpuLogicGroups", t["kVpuLogicGroups"])]:
        expect(values, f"{declaration}: the compiler requires a nonempty array")
        lines.append(f"constexpr {declaration}[] = {{")
        for i, value in enumerate(values):
            item = c(value) + ("," if i + 1 < len(values) else "};")
            space = "" if lines[-1].endswith("{") else " "
            if len(lines[-1] + space + item) > 120:
                lines.append("    " + item)
            else:
                lines[-1] += space + item
    lines.append(f"constexpr XluTiming kXluTiming = {c(t['kXluTiming'])};")
    return "\n".join(lines) + "\n"


def read_table(path=OUTPUT):
    """Read only the generator's canonical syntax and fixed C++ record shapes."""
    import ast

    text = Path(path).read_text()
    revision = re.search(r"revision ([0-9a-f]{40})\b", text)
    digest = re.search(r"sha256 ([0-9a-f]{64})\.", text)
    geometry = re.search(r"kLineBytes == (\d+) && kVmemBankBytes == (\d+)", text)
    if not (revision and digest and geometry):
        raise ValueError("missing issue table provenance or geometry")
    line, bank = map(int, geometry.groups())
    t = {"geometry": {"line_bytes": line, "bank_bytes": bank},
         "revision": revision[1], "digest": digest[1]}
    window, stream = (int, int), (int, int, int)
    mxu = (window, int, int, int, int, (window, window, window, window))
    shapes = {"ScalarTiming": (int, window), "ScalarLsuTiming": (int, int, window, int, window, window),
              "VloadTiming": (int, int, int, window, window), "VstoreTiming": (int, int, int, window, window),
              "MxuTiming": (mxu, mxu), "VpuTiming": (stream, stream, int, int),
              "XluTiming": (int, int, int, int, window)}

    def matches(value, shape):
        if isinstance(shape, tuple):
            return (isinstance(value, tuple) and len(value) == len(shape)
                    and all(matches(v, s) for v, s in zip(value, shape)))
        return type(value) is shape and (shape != int or value >= 0)

    for kind, body in re.findall(r"constexpr (.+?) (\*?k[^;]+);", re.sub(r"//.*", "", text)):
        if kind in ("int", "unsigned"):
            for name, value in re.findall(r"(k\w+) = (\d+)", body):
                t[name] = int(value)
            continue
        name, data = body.split(" = ")
        name = name.strip("*[]")
        try:
            values = ast.literal_eval(data.replace("{", "(").replace("}", ")"))
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"invalid initializer for {name}") from error
        if kind in shapes:
            valid = matches(values, shapes[kind])
        else:
            shape = (str, int) if name == "kVpuLogicGroups" else str
            valid = isinstance(values, tuple) and values and all(matches(v, shape) for v in values)
        if not valid:
            raise ValueError(f"wrong fields for {name}")
        t[name] = values
    try:
        rendered = render(t, t["digest"], t["revision"])
    except KeyError as error:
        raise ValueError(f"missing issue table field {error}") from error
    if rendered != text:
        raise ValueError("issue table differs from canonical rendering")
    return t


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--penguin", type=Path, required=True, help="penguin-perfmodel checkout")
    parser.add_argument("--revision", help="source revision to record; otherwise reuse one with the same digest")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="fail if the generated include is stale")
    args = parser.parse_args()
    texts, digest = load(args.penguin)
    t = derive(texts)
    verify(t)
    old = args.output.read_text() if args.output.exists() else ""
    recorded = re.search(r"revision (\S+)[ .][^\n]*\n// \S+ sha256 (\S+)\.", old)
    revision = args.revision or (recorded.group(1) if recorded and recorded.group(2) == digest else None)
    if revision is None and not args.check:
        fail("pass --revision to record the source revision")
    if args.check and (revision is None or render(t, digest, revision) != old):
        print(f"{args.output} is stale; rerun {Path(__file__).name}", file=sys.stderr)
        return 1
    if not args.check:
        args.output.write_text(render(t, digest, revision))
    return 0


if __name__ == "__main__":
    sys.exit(main())
