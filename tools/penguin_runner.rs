// Observation adapter for the unmodified penguin-perfmodel library. Timing,
// numerical execution, and hazard checking are all delegated to that library.
use npu_model_rs::configs::{self, HardwareConfig, Selected};
use npu_model_rs::hardware::core::{Core, Interlocks, Stop};
use npu_model_rs::hardware::exu::FunctionalModel;
use npu_model_rs::isa::arch_state::{Fault, HaltCause};
use npu_model_rs::isa::{Instruction, XReg, numerics};
use serde_json::json;
use std::{env, fs, process::ExitCode};

type State = <Selected as HardwareConfig>::State;

struct Observed {
    arch: State,
    read_bytes: u64,
    write_bytes: u64,
}

impl FunctionalModel for Observed {
    fn xreg(&self, r: XReg) -> u32 { self.arch.xreg(r) }
    fn dma_base(&self) -> u32 { self.arch.dma_base() }
    fn pc(&self) -> u32 { self.arch.pc() }
    fn fetch(&mut self) -> Option<Instruction> { self.arch.fetch() }
    fn set_pc(&mut self, pc: u32) { self.arch.set_pc(pc); }
    fn execute(&mut self, insn: &Instruction, pc: u32) -> Result<Option<u32>, Fault> {
        let transfer = match *insn {
            Instruction::DmaLoad { rs2, .. } => Some((true, u64::from(self.arch.xreg(rs2)))),
            Instruction::DmaStore { rs2, .. } => Some((false, u64::from(self.arch.xreg(rs2)))),
            _ => None,
        };
        let result = self.arch.execute(insn, pc)?;
        if let Some((load, bytes)) = transfer {
            if load { self.read_bytes += bytes; } else { self.write_bytes += bytes; }
        }
        Ok(result)
    }
}

fn run() -> Result<bool, Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 8 {
        return Err("usage: atlas-penguin-runner PROGRAM INPUT BASE OUTPUT REPORT MAX_CYCLES TRACE".into());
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
    let mut state = Selected::state();
    state.write_imem(0, &program).map_err(|e| format!("program: {e:?}"))?;
    state.write_dram(base, &memory).map_err(|e| format!("input: {e:?}"))?;
    let observed = Observed { arch: state, read_bytes: 0, write_bytes: 0 };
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
        "cycles": stats.cycles, "total_instructions": stats.instructions,
        "dram_read_bytes": core.state().read_bytes, "dram_write_bytes": core.state().write_bytes,
        "units": units,
    });
    fs::write(&args[5], serde_json::to_vec_pretty(&record)?)?;
    if !completed { eprintln!("Penguin rejected or did not finish the program: {:?}", run.stop); }
    Ok(completed)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => { eprintln!("{error}"); ExitCode::FAILURE }
    }
}
