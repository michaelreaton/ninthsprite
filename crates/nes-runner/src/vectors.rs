//! Bounded runner for the pinned SingleStepTests 6502 JSON vectors.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use nes_core::{Cpu, CpuBus, CpuState, CpuVariant};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct CpuVector {
    name: String,
    initial: VectorState,
    #[serde(rename = "final")]
    final_state: VectorState,
    cycles: Vec<(u16, u8, String)>,
}

#[derive(Debug, Deserialize)]
struct VectorState {
    pc: u16,
    s: u8,
    a: u8,
    x: u8,
    y: u8,
    p: u8,
    ram: Vec<(u16, u8)>,
}

/// Bounded result from checking one vector file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorReport {
    /// Number of vectors consumed before the limit or EOF.
    pub checked: usize,
    /// Number of vectors whose final CPU/RAM state matched.
    pub passed: usize,
    /// First mismatch, if any.
    pub first_failure: Option<String>,
    /// Number of vectors whose expected bus-cycle count matched the decoded
    /// instruction cycle count.
    pub cycle_count_matches: usize,
    /// Number of vectors whose complete expected bus operation sequence
    /// matched, including address, value, and read/write direction.
    pub bus_operation_matches: usize,
    /// First bus mismatch, if any.
    pub first_bus_failure: Option<String>,
}

/// Run at most `limit` vectors from one SingleStepTests JSON file.
pub fn run_vectors<P: AsRef<Path>>(
    path: P,
    limit: usize,
) -> Result<VectorReport, Box<dyn std::error::Error>> {
    let reader = BufReader::new(File::open(path)?);
    let vectors: Vec<CpuVector> = serde_json::from_reader(reader)?;
    let mut report = VectorReport {
        checked: 0,
        passed: 0,
        first_failure: None,
        cycle_count_matches: 0,
        bus_operation_matches: 0,
        first_bus_failure: None,
    };

    for vector in vectors.into_iter().take(limit) {
        report.checked += 1;
        let (state, bus, step) = execute_vector(&vector.initial);
        let expected = &vector.final_state;
        let mut mismatch = None;
        if state.pc != expected.pc {
            mismatch = Some(format!("PC {:04X} != {:04X}", state.pc, expected.pc));
        } else if state.sp != expected.s {
            mismatch = Some(format!("SP {:02X} != {:02X}", state.sp, expected.s));
        } else if state.a != expected.a {
            mismatch = Some(format!("A {:02X} != {:02X}", state.a, expected.a));
        } else if state.x != expected.x {
            mismatch = Some(format!("X {:02X} != {:02X}", state.x, expected.x));
        } else if state.y != expected.y {
            mismatch = Some(format!("Y {:02X} != {:02X}", state.y, expected.y));
        } else if state.status != expected.p {
            mismatch = Some(format!("P {:02X} != {:02X}", state.status, expected.p));
        } else {
            for (address, value) in &expected.ram {
                if bus.memory[usize::from(*address)] != *value {
                    mismatch = Some(format!(
                        "RAM {:04X} {:02X} != {:02X}",
                        address,
                        bus.memory[usize::from(*address)],
                        value
                    ));
                    break;
                }
            }
        }
        if let Some(mismatch) = mismatch {
            if report.first_failure.is_none() {
                report.first_failure = Some(format!("{}: {mismatch}", vector.name));
            }
        } else {
            report.passed += 1;
        }
        if usize::from(step.cycles) == vector.cycles.len() {
            report.cycle_count_matches += 1;
        }
        let bus_mismatch = compare_bus_operations(&bus.accesses, &vector.cycles);
        if let Some(mismatch) = bus_mismatch {
            if report.first_bus_failure.is_none() {
                report.first_bus_failure = Some(format!("{}: {mismatch}", vector.name));
            }
        } else {
            report.bus_operation_matches += 1;
        }
    }
    Ok(report)
}

fn execute_vector(initial: &VectorState) -> (CpuState, FlatBus, nes_core::CpuStep) {
    let mut state = CpuState::power_on();
    state.pc = initial.pc;
    state.sp = initial.s;
    state.a = initial.a;
    state.x = initial.x;
    state.y = initial.y;
    state.status = initial.p;
    let mut bus = FlatBus::default();
    for (address, value) in &initial.ram {
        bus.memory[usize::from(*address)] = *value;
    }
    let step = Cpu::step_with_variant(&mut state, &mut bus, CpuVariant::Nmos6502);
    (state, bus, step)
}

fn compare_bus_operations(
    actual: &[(u16, u8, bool)],
    expected: &[(u16, u8, String)],
) -> Option<String> {
    if actual.len() != expected.len() {
        return Some(format!("bus length {} != {}", actual.len(), expected.len()));
    }
    for (
        index,
        (
            (actual_address, actual_value, actual_write),
            (expected_address, expected_value, expected_kind),
        ),
    ) in actual.iter().zip(expected).enumerate()
    {
        let expected_write = match expected_kind.as_str() {
            "read" => false,
            "write" => true,
            other => return Some(format!("cycle {index} has unknown kind {other:?}")),
        };
        if actual_address != expected_address
            || actual_value != expected_value
            || actual_write != &expected_write
        {
            return Some(format!(
                "cycle {index} ({actual_address:04X}, {actual_value:02X}, {}) != ({expected_address:04X}, {expected_value:02X}, {})",
                if *actual_write { "write" } else { "read" },
                expected_kind
            ));
        }
    }
    None
}

#[derive(Debug)]
struct FlatBus {
    memory: Box<[u8]>,
    accesses: Vec<(u16, u8, bool)>,
}

impl Default for FlatBus {
    fn default() -> Self {
        Self {
            memory: vec![0; 0x1_0000].into_boxed_slice(),
            accesses: Vec::with_capacity(8),
        }
    }
}

impl CpuBus for FlatBus {
    fn read(&mut self, address: u16) -> u8 {
        let value = self.memory[usize::from(address)];
        self.accesses.push((address, value, false));
        value
    }

    fn write(&mut self, address: u16, value: u8) {
        self.memory[usize::from(address)] = value;
        self.accesses.push((address, value, true));
    }

    fn tick(&mut self, _cycles: u16) {}
}
