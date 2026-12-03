// Observation adapter for the unmodified penguin-perfmodel library. Timing,
// numerical execution, and hazard checking are all delegated to that library.
use npu_model_rs::configs::{self, HardwareConfig, Selected};
use npu_model_rs::hardware::core::{Core, Interlocks, Run, Stop};
use npu_model_rs::hardware::exu::FunctionalModel;
use npu_model_rs::isa::arch_state::{Fault, HaltCause};
use npu_model_rs::isa::{Exu, Instruction, XReg, numerics};
use serde_json::json;
use std::{collections::BTreeMap, env, fs, process::ExitCode};
use std::io::{self, BufRead, Write};

type State = <Selected as HardwareConfig>::State;

struct Observed {
    arch: State,
    read_bytes: u64,
    write_bytes: u64,
    memory_start: u64,
    memory_end: u64,
    image_frame: Option<(u32, u32)>,
    entry_visits: u32,
}

impl FunctionalModel for Observed {
    fn xreg(&self, r: XReg) -> u32 { self.arch.xreg(r) }
    fn dma_base(&self) -> u32 { self.arch.dma_base() }
    fn pc(&self) -> u32 { self.arch.pc() }
    fn fetch(&mut self) -> Option<Instruction> { self.arch.fetch() }
    fn set_pc(&mut self, pc: u32) { self.arch.set_pc(pc); }
    fn execute(&mut self, insn: &Instruction, pc: u32) -> Result<Option<u32>, Fault> {
        if let Some((start, end)) = self.image_frame {
            // Execute the entry JAL and its delay slot exactly once, then
            // confine every issued instruction (including ECALL) to this image.
            let allowed = if self.entry_visits < 2 {
                pc == self.entry_visits
            } else {
                start <= pc && pc < end
            };
            if !allowed { return Err(Fault::Imem { start: u64::from(pc) * 4, len: 4 }); }
            if self.entry_visits < 2 { self.entry_visits += 1; }
        }
        let transfer = match *insn {
            Instruction::DmaLoad { rs1, rs2, .. } => Some((true, rs1, u64::from(self.arch.xreg(rs2)))),
            Instruction::DmaStore { rd, rs2, .. } => Some((false, rd, u64::from(self.arch.xreg(rs2)))),
            _ => None,
        };
        // Upstream sparse DRAM also admits bytes outside the returned image.
        // Refuse those accesses so a write beyond our sentinels cannot disappear
        // from the audit, and an undeclared read cannot silently supply zeros.
        if let Some((_, register, len)) = transfer {
            let address = (u64::from(self.arch.dma_base()) << 32) | u64::from(self.arch.xreg(register));
            if address < self.memory_start
                || address.checked_add(len).is_none_or(|end| end > self.memory_end) {
                return Err(Fault::Dram { address, len });
            }
        }
        let result = self.arch.execute(insn, pc)?;
        if let Some((load, _, bytes)) = transfer {
            if load { self.read_bytes += bytes; } else { self.write_bytes += bytes; }
        }
        Ok(result)
    }
}

// Match upstream stats.rs: union of inclusive issue-to-done intervals for all
// operations on each unit. These model events are not RTL computeBusy signals.
fn activity_bins(run: &Run) -> [u64; 8] {
    let mut edges: BTreeMap<u64, [i64; 3]> = BTreeMap::new();
    for issued in &run.issued {
        let unit = match issued.insn.spec().exu {
            Exu::MatrixSystolic => 0,
            Exu::MatrixInner => 1,
            Exu::Vector => 2,
            _ => continue,
        };
        edges.entry(issued.at).or_default()[unit] += 1;
        edges.entry(issued.done + 1).or_default()[unit] -= 1;
    }
    let (mut bins, mut active, mut cursor) = ([0u64; 8], [0i64; 3], 0);
    let mask = |state: &[i64; 3]| state.iter().enumerate()
        .fold(0usize, |m, (i, &count)| m | (usize::from(count > 0) << i));
    for (at, delta) in edges {
        assert!(cursor <= at && at <= run.cycles);
        bins[mask(&active)] += at - cursor;
        for i in 0..3 {
            active[i] += delta[i];
            assert!(active[i] >= 0);
        }
        cursor = at;
    }
    bins[mask(&active)] += run.cycles - cursor;
    bins
}

fn run(args: &[String]) -> Result<bool, Box<dyn std::error::Error>> {
    if args.len() != 8 && args.len() != 10 {
        return Err("usage: atlas-penguin-runner PROGRAM INPUT BASE OUTPUT REPORT MAX_CYCLES TRACE [ENTRY_WORD END_WORD]".into());
    }
    if numerics::NAME != "rtl" || configs::NAME != "atlas" {
        return Err("benchmark requires the atlas hardware configuration and rtl-numerics feature".into());
    }
    let program = fs::read(&args[1])?;
    let memory = fs::read(&args[2])?;
    let base: u64 = args[3].parse()?;
    let max_cycles: u64 = args[6].parse()?;
    if program.is_empty() || !program.len().is_multiple_of(4) || max_cycles == 0 {
        return Err("nonempty instruction words and a positive cycle limit are required".into());
    }
    let image_frame = if args.len() == 10 {
        let (start, end): (u32, u32) = (args[8].parse()?, args[9].parse()?);
        if start < 2 || start >= end || end as usize > program.len() / 4 || start > 0x7ffff {
            return Err("resident image frame exceeds the supplied program".into());
        }
        // Atlas uses an instruction-indexed PC and JAL's encoded offset / 2.
        let imm = start * 2;
        let jump = ((imm >> 20) << 31) | (((imm >> 1) & 0x3ff) << 21)
            | (((imm >> 11) & 1) << 20) | (imm & 0xff000) | 0x6f;
        if program[..4] != jump.to_le_bytes() || program[4..8] != 0x13u32.to_le_bytes() {
            return Err("resident entry must be JAL x0 to the image followed by NOP".into());
        }
        Some((start, end))
    } else { None };
    let mut state = Selected::state();
    state.write_imem(0, &program).map_err(|e| format!("program: {e:?}"))?;
    state.write_dram(base, &memory).map_err(|e| format!("input: {e:?}"))?;
    let observed = Observed { arch: state, read_bytes: 0, write_bytes: 0,
        image_frame, entry_visits: 0,
        memory_start: base, memory_end: base.checked_add(memory.len() as u64).ok_or("memory range overflow")? };
    let mut cfg = Selected::core();
    cfg.interlocks = Interlocks::NONE;
    cfg.max_cycles = Some(max_cycles);
    cfg.trace = true;
    let clock_ghz = cfg.clock_ghz;
    let dram = format!("{:?}", cfg.dma.dram);
    let mut core = Core::new(cfg, observed);
    let run = core.run();
    let stats = run.stats();
    let completed = matches!(run.stop, Stop::Halt(HaltCause::Ecall));
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    for issued in &run.issued {
        *counts.entry(issued.insn.spec().mnemonic).or_default() += 1;
    }
    let count = |name| *counts.get(name).unwrap_or(&0);
    let tile_macs = (State::WIDTH as u64).pow(3);
    let issued_macs = [
        (count("vmatmul.mxu0") + count("vmatmul.acc.mxu0")) * tile_macs,
        (count("vmatmul.mxu1") + count("vmatmul.acc.mxu1")) * tile_macs,
    ];
    let bins = activity_bins(&run);
    let output = core.state().arch.read_dram(base, memory.len())
        .map_err(|e| format!("output: {e:?}"))?;
    fs::write(&args[4], output)?;
    fs::write(&args[7], npu_model_rs::hardware::trace::kanata(core.trace()))?;
    let units: Vec<_> = stats.units.iter().map(|u| json!({
        "name": u.name, "instructions": u.instructions, "busy_cycles": u.busy_cycles,
        "utilization": u.utilization,
    })).collect();
    let record = json!({
        "schema": "atlas.penguin-run.v1", "hardware": configs::NAME,
        "numerics": numerics::NAME, "tile": State::WIDTH, "clock_ghz": clock_ghz,
        "dram_model": dram, "interlocks": "none", "max_cycles": max_cycles,
        "completed": completed, "stop": format!("{:?}", run.stop),
        "image_frame": image_frame.map(|(start, end)| json!({
            "entry_word": start, "end_word": end, "entry_instructions": core.state().entry_visits,
        })),
        "cycles": stats.cycles, "total_instructions": stats.instructions,
        "dram_read_bytes": core.state().read_bytes, "dram_write_bytes": core.state().write_bytes,
        "dma_commands": {"read": count("dma.load"), "write": count("dma.store")},
        "issued_macs": {"mxu0": issued_macs[0], "mxu1": issued_macs[1]},
        "instruction_counts": counts,
        "engine_activity": {
            "definition": "model all-operation inclusive issue-to-done union; not RTL computeBusy",
            "bit_order": ["MXU0", "MXU1", "VPU"], "cycles_by_mask": bins,
            "interval_cycles": run.cycles,
        },
        "units": units,
    });
    fs::write(&args[5], serde_json::to_vec_pretty(&record)?)?;
    if !completed { eprintln!("Penguin rejected or did not finish the program: {:?}", run.stop); }
    Ok(completed)
}

fn serve() -> Result<bool, Box<dyn std::error::Error>> {
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let request = line?;
        let result = serde_json::from_str::<Vec<String>>(&request)
            .map_err(|error| Box::<dyn std::error::Error>::from(error))
            .and_then(|args| run(&args));
        // run constructs a new State, Core, memory and counters for every
        // request. Only library/process startup is shared between launches.
        let reply = match result {
            Ok(ok) => json!({"ok": ok, "error": if ok { "" } else { "device execution failed; inspect stats.json" }}),
            Err(error) => json!({"ok": false, "error": error.to_string()}),
        };
        writeln!(output, "{reply}")?;
        output.flush()?;
    }
    Ok(true)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let result = if args.len() == 2 && args[1] == "--server" { serve() } else { run(&args) };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => { eprintln!("{error}"); ExitCode::FAILURE }
    }
}
