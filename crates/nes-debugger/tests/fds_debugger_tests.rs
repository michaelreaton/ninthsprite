//! Integration checks for FDS internal-state tracing.

use nes_core::{FdsAddressRegion, FdsEntryState, FdsMachine};
use nes_debugger::{
    trace_fds_execution_surface, FdsExecutionSurfaceTermination,
    FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY,
};

#[test]
fn fds_trace_reports_writable_code_bios_escape_and_oam_timing() {
    let mut machine = FdsMachine::new([0; 0x2000]);
    machine
        .load_program(0x6000, &[0xAD, 0x64, 0x20, 0x4C, 0x00, 0xE0])
        .expect("program fits FDS PRG-RAM");
    machine.ppu.oam[4] = 0x9C;
    let mut entry = FdsEntryState::at(0x6000);
    entry.oam_addr = 4;
    machine.set_entry_state(entry);

    let report = trace_fds_execution_surface(&mut machine, 2);

    assert_eq!(
        report.termination,
        FdsExecutionSurfaceTermination::LimitReached
    );
    assert_eq!(report.instructions_executed, 2);
    assert_eq!(
        report.region_instruction_counts[FdsAddressRegion::PrgRam.index()],
        2
    );
    let writable = report
        .first_writable_execution
        .expect("entry executes from writable FDS PRG-RAM");
    assert_eq!(writable.source_pc, 0x6000);
    let escape = report.first_pc_escape.expect("JMP should enter BIOS");
    assert_eq!(escape.target_pc, 0xE000);
    assert_eq!(escape.target_region, FdsAddressRegion::Bios);
    assert_eq!(report.first_ppu_read.unwrap().oam_address, 4);
    assert_eq!(report.first_ppu_read.unwrap().dot, 12);
    assert!(report.samples.len() <= FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY);
}

#[test]
fn fds_trace_reports_writable_code_mutation_as_bus_evidence() {
    let mut machine = FdsMachine::new([0; 0x2000]);
    machine
        .load_program(0x6000, &[0xA9, 0x08, 0x8D, 0x9D, 0x9C])
        .expect("program fits FDS PRG-RAM");
    machine.set_entry_state(FdsEntryState::at(0x6000));

    let report = trace_fds_execution_surface(&mut machine, 2);

    let write = report.first_write.expect("STA should write to $9C9D");
    assert_eq!(write.address, 0x9C9D);
    assert_eq!(write.value, 0x08);
    assert_eq!(write.kind, nes_core::BusAccessKind::Write);
}
