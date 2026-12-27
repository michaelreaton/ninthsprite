//! Trace-backed DMC conformance fixtures.

use std::path::Path;

use nes_core::{DmcTraceEvent, DmcTraceKind, ExecutionEngine, NesMachine};

/// Result of a trace-backed DMC fixture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DmcFixtureResult {
    /// Whether the fixture's behavioural assertions and terminal loop passed.
    pub passed: bool,
    /// Human-readable evidence for the assertion decisions.
    pub evidence: String,
    /// CPU cycles consumed before the fixture stopped.
    pub cpu_cycles: u64,
    /// Number of bounded trace events retained.
    pub event_count: usize,
    /// The bounded trace, retained for the explicit `--dump` diagnostic.
    pub events: Vec<DmcTraceEvent>,
}

/// Run one of the trace-backed DMC fixtures.
pub fn run_dmc_fixture<P: AsRef<Path>>(
    path: P,
    max_cycles: u64,
) -> Result<DmcFixtureResult, String> {
    run_dmc_fixture_with_engine(path, max_cycles, ExecutionEngine::Interpreter)
}

/// Run one trace-backed DMC fixture with a selected CPU engine.
pub fn run_dmc_fixture_with_engine<P: AsRef<Path>>(
    path: P,
    max_cycles: u64,
    execution_engine: ExecutionEngine,
) -> Result<DmcFixtureResult, String> {
    let path = path.as_ref();
    let mut machine = NesMachine::from_file(path).map_err(|error| error.to_string())?;
    machine
        .set_execution_engine(execution_engine)
        .map_err(|error| error.to_string())?;
    machine.enable_dmc_trace(100_000);
    machine.reset();

    let mut terminal_loop = false;
    while machine.state.cpu.cycles < max_cycles && !machine.state.cpu.halted {
        if dmc_terminal_loop(&machine) {
            terminal_loop = true;
            break;
        }
        machine.step_instruction();
    }
    terminal_loop |= dmc_terminal_loop(&machine);

    let events = machine.dmc_trace().unwrap_or_default().to_vec();
    let test_name = path
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let (assertions_passed, evidence) = match test_name {
        "buffer_retained" => check_dmc_buffer_retained(&events),
        "latency" => check_dmc_latency(&events),
        "status" => check_dmc_status(&events, false),
        "status_irq" => check_dmc_status(&events, true),
        _ => {
            return Err(format!(
                "unsupported DMC fixture '{test_name}'; expected buffer_retained, latency, status, or status_irq"
            ));
        }
    };

    Ok(DmcFixtureResult {
        passed: assertions_passed && terminal_loop,
        evidence: format!("{evidence},terminal_loop={terminal_loop}"),
        cpu_cycles: machine.state.cpu.cycles,
        event_count: events.len(),
        events,
    })
}

fn dmc_terminal_loop(machine: &NesMachine) -> bool {
    let pc = machine.state.cpu.pc;
    machine.peek_cpu(pc) == 0x4C
        && machine.peek_cpu(pc.wrapping_add(1)) == pc.to_le_bytes()[0]
        && machine.peek_cpu(pc.wrapping_add(2)) == pc.to_le_bytes()[1]
}

fn dmc_write(event: &DmcTraceEvent, address: u16, mask: u8, value: u8) -> bool {
    event.kind == DmcTraceKind::RegisterWrite
        && event.address == address
        && event.value & mask == value
}

fn check_dmc_buffer_retained(events: &[DmcTraceEvent]) -> (bool, String) {
    let Some(start) = events
        .iter()
        .position(|event| dmc_write(event, 0x4015, 0x10, 0x10))
    else {
        return (false, "missing_enable_write".to_string());
    };
    let Some(stop) = events
        .iter()
        .skip(start + 1)
        .position(|event| dmc_write(event, 0x4015, 0x10, 0))
        .map(|offset| start + 1 + offset)
    else {
        return (false, "missing_immediate_disable_write".to_string());
    };
    let dma_before_stop = events[start..stop]
        .iter()
        .filter(|event| event.kind == DmcTraceKind::DmaRead)
        .count();
    let output_after_stop = events[stop..]
        .iter()
        .any(|event| event.kind == DmcTraceKind::Output && !event.silence);
    let passed = dma_before_stop > 0 && output_after_stop;
    (
        passed,
        format!("dma_before_stop={dma_before_stop},output_after_stop={output_after_stop}"),
    )
}

fn check_dmc_latency(events: &[DmcTraceEvent]) -> (bool, String) {
    let markers = events
        .iter()
        .filter(|event| {
            event.kind == DmcTraceKind::RegisterWrite
                && event.address == 0x4011
                && matches!(event.value, 0x20 | 0x24)
        })
        .count();
    let dma_reads = events
        .iter()
        .filter(|event| event.kind == DmcTraceKind::DmaRead)
        .count();
    let output_events = events
        .iter()
        .filter(|event| event.kind == DmcTraceKind::Output)
        .count();
    let passed = markers >= 8 && dma_reads >= 4 && output_events > 0;
    (
        passed,
        format!("markers={markers},dma_reads={dma_reads},output_events={output_events}"),
    )
}

fn check_dmc_status(events: &[DmcTraceEvent], require_irq: bool) -> (bool, String) {
    let dma_reads = events
        .iter()
        .filter(|event| event.kind == DmcTraceKind::DmaRead)
        .count();
    let status_clear = events
        .iter()
        .any(|event| event.kind == DmcTraceKind::StatusRead && event.value & 0x10 == 0);
    let mark_after_clear = events.iter().enumerate().any(|(index, event)| {
        event.kind == DmcTraceKind::RegisterWrite
            && event.address == 0x4011
            && event.value == 0
            && events[..index].iter().any(|previous| {
                previous.kind == DmcTraceKind::StatusRead && previous.value & 0x10 == 0
            })
    });
    let irq = events.iter().any(|event| {
        (event.kind == DmcTraceKind::Irq && event.irq)
            || (event.kind == DmcTraceKind::StatusRead && event.value & 0x80 != 0)
    });
    let irq_index = events.iter().position(|event| {
        (event.kind == DmcTraceKind::Irq && event.irq)
            || (event.kind == DmcTraceKind::StatusRead && event.value & 0x80 != 0)
    });
    let irq_handler_cleared = irq_index.is_some_and(|index| {
        let mut cleared_control = false;
        let mut cleared_output = false;
        for event in events.iter().skip(index + 1) {
            if dmc_write(event, 0x4010, 0xFF, 0) {
                cleared_control = true;
            }
            if dmc_write(event, 0x4011, 0xFF, 0) {
                cleared_output = true;
            }
            if cleared_control && cleared_output {
                return true;
            }
        }
        false
    });
    let passed = if require_irq {
        dma_reads >= 17 && irq && irq_handler_cleared
    } else {
        dma_reads >= 17 && status_clear && mark_after_clear
    };
    (
        passed,
        format!(
            "dma_reads={dma_reads},status_clear={status_clear},mark_after_clear={mark_after_clear},irq={irq},irq_handler_cleared={irq_handler_cleared}"
        ),
    )
}
