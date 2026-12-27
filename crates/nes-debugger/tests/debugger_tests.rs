//! Integration checks for debugger stepping, breakpoints, watchpoints, and conditions.

use nes_cartridge::Cartridge;
use nes_core::{
    ControllerButton, FrameInput, LegalityMode, NesMachine, NromAceSeed, Replay, ReplayError,
    ReplayHeader,
};
use nes_debugger::{
    trace_execution_surface, trace_replay_execution_surface, BreakpointKind, Condition,
    ControlFlowTransferKind, CpuAddressRegion, Debugger, ExecutionSurfaceTermination,
    MapperTraceState, Register, ReplayExecutionSurfaceError, ReplayExecutionSurfaceTermination,
    StackTableControllerLineage, StackTableDispatchObserver, StackTableSelectorSourceKind,
    StackTableTargetKind, StepUnit, StopReason, EXECUTION_SURFACE_SAMPLE_CAPACITY,
    REPLAY_EXECUTION_SURFACE_ACCESS_CAPACITY, REPLAY_EXECUTION_SURFACE_SAMPLE_CAPACITY,
};
use nes_disasm::{StackDispatcher, StackDispatcherPointers};

fn nestest_debugger() -> Debugger {
    let mut machine = NesMachine::from_file(rom_paths::test_rom("other/nestest.nes")).unwrap();
    machine.reset();
    machine.state.cpu.pc = 0xC000;
    Debugger::new(machine)
}

fn synthetic_nrom_bytes(program: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0_u8; 16 + 0x4000 + 0x2000];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 1;
    bytes[5] = 1;
    bytes[16..16 + program.len()].copy_from_slice(program);
    let prg_start = 16;
    bytes[prg_start + 0x3FFC] = 0x00;
    bytes[prg_start + 0x3FFD] = 0x80;
    bytes
}

fn synthetic_nrom(program: &[u8]) -> NesMachine {
    let cartridge = Cartridge::from_bytes(&synthetic_nrom_bytes(program)).unwrap();
    NesMachine::new(cartridge).unwrap()
}

fn synthetic_jump_engine_bytes(selector: u8) -> Vec<u8> {
    let mut bytes = synthetic_nrom_bytes(&[0; 0x100]);
    let write_program = |bytes: &mut [u8], address: u16, program: &[u8]| {
        let offset = 16 + usize::from(address - 0x8000);
        bytes[offset..offset + program.len()].copy_from_slice(program);
    };

    write_program(&mut bytes, 0x8000, &[0xA9, selector, 0x20, 0x20, 0x80]);
    write_program(
        &mut bytes,
        0x8005,
        &[
            0x40, 0x80, // entry 0 -> $8040
            0x50, 0x80, // entry 1 -> $8050
            0x00, 0x50, // entry 2 -> unmapped $5000
        ],
    );
    write_program(
        &mut bytes,
        0x8020,
        &StackDispatcher::TWO_POINTERS.assemble(StackDispatcherPointers::new(0x04, 0x06)),
    );
    write_program(&mut bytes, 0x8040, &[0x4C, 0x40, 0x80]);
    write_program(&mut bytes, 0x8050, &[0x4C, 0x50, 0x80]);
    bytes
}

fn synthetic_jump_engine(selector: u8) -> (Vec<u8>, NesMachine) {
    let bytes = synthetic_jump_engine_bytes(selector);
    let machine = NesMachine::new(Cartridge::from_bytes(&bytes).unwrap()).unwrap();
    (bytes, machine)
}

fn synthetic_mmc1_jump_engine_bytes(selector: u8) -> Vec<u8> {
    let mut bytes = vec![0_u8; 16 + 8 * 0x4000];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 8;
    bytes[5] = 0;
    bytes[6] = 0x11; // MMC1 with battery-backed PRG-NVRAM.

    let bank0 = 16;
    bytes[bank0..bank0 + 9].copy_from_slice(&[
        0xA9, selector, // select a pointer-table entry
        0x20, 0x78, 0xC1, // JSR $C178 in the fixed MMC1 bank
        0x50, 0x80, // entry 0 -> $8050
        0x60, 0x80, // entry 1 -> $8060
    ]);
    bytes[bank0 + 0x50..bank0 + 0x53].copy_from_slice(&[0x4C, 0x50, 0x80]);
    bytes[bank0 + 0x60..bank0 + 0x63].copy_from_slice(&[0x4C, 0x60, 0x80]);

    let helper = StackDispatcher::ONE_POINTER.assemble(StackDispatcherPointers::new(0x35, 0x35));
    let bank7 = 16 + 7 * 0x4000;
    bytes[bank7 + 0x0178..bank7 + 0x0178 + helper.len()].copy_from_slice(&helper);
    bytes[bank7 + 0x3FFC..bank7 + 0x3FFE].copy_from_slice(&[0x00, 0x80]);
    bytes
}

#[test]
fn execution_surface_reports_mmc1_one_pointer_selection() {
    let bytes = synthetic_mmc1_jump_engine_bytes(1);
    let mut machine = NesMachine::new(Cartridge::from_bytes(&bytes).unwrap()).unwrap();
    machine.reset_pristine();

    let report = trace_execution_surface(&mut machine, 32);

    assert_eq!(report.stack_table_dispatches.total_dispatches, 1);
    let event = report
        .stack_table_dispatches
        .samples
        .first()
        .copied()
        .expect("MMC1 helper should dispatch once");
    assert_eq!(event.call_address, 0x8002);
    assert_eq!(event.helper_address, 0xC178);
    assert_eq!(event.table_address, 0x8005);
    assert_eq!(event.selector_a, 1);
    assert_eq!(event.table_index, 1);
    assert_eq!(event.target_pc, 0x8060);
    assert_eq!(event.target_region, CpuAddressRegion::CartridgePrg);
    assert_eq!(event.target_kind, StackTableTargetKind::StaticPrg);
}

fn synthetic_controller_lineage_jump_engine() -> NesMachine {
    let mut bytes = synthetic_nrom_bytes(&[0; 0x100]);
    let write_program = |bytes: &mut [u8], address: u16, program: &[u8]| {
        let offset = 16 + usize::from(address - 0x8000);
        bytes[offset..offset + program.len()].copy_from_slice(program);
    };
    write_program(
        &mut bytes,
        0x8000,
        &[
            0xA9, 0x00, // LDA #$00: establish a known buffer value.
            0x8D, 0x4A, 0x07, // STA $074A.
            0xAD, 0x16, 0x40, // LDA $4016.
            0x4A, // LSR A: move the serial bit to carry.
            0x2E, 0x4A, 0x07, // ROL $074A: accumulate the input bit.
            0xAD, 0x4A, 0x07, // LDA $074A.
            0x20, 0x20, 0x80, // JSR $8020.
            0x40, 0x80, // entry 0 -> $8040.
            0x50, 0x80, // entry 1 -> $8050.
            0x60, 0x80, // entry 2 -> $8060.
            0x70, 0x80, // entry 3 -> $8070.
        ],
    );
    write_program(
        &mut bytes,
        0x8020,
        &StackDispatcher::TWO_POINTERS.assemble(StackDispatcherPointers::new(0x04, 0x06)),
    );
    write_program(&mut bytes, 0x8040, &[0x4C, 0x40, 0x80]);
    write_program(&mut bytes, 0x8050, &[0x4C, 0x50, 0x80]);
    write_program(&mut bytes, 0x8060, &[0x4C, 0x60, 0x80]);
    write_program(&mut bytes, 0x8070, &[0x4C, 0x70, 0x80]);
    let mut machine = NesMachine::new(Cartridge::from_bytes(&bytes).unwrap()).unwrap();
    machine.reset_pristine();
    machine.state.cpu.pc = 0x8000;
    machine
}

fn synthetic_stack_lineage_jump_engine() -> NesMachine {
    let mut bytes = synthetic_nrom_bytes(&[0; 0x100]);
    let write_program = |bytes: &mut [u8], address: u16, program: &[u8]| {
        let offset = 16 + usize::from(address - 0x8000);
        bytes[offset..offset + program.len()].copy_from_slice(program);
    };
    write_program(
        &mut bytes,
        0x8000,
        &[
            0xA9, 0x01, // LDA #$01.
            0x48, // PHA.
            0xA9, 0x00, // LDA #$00.
            0x68, // PLA: restore the saved selector.
            0x20, 0x20, 0x80, // JSR $8020.
            0x40, 0x80, // entry 0 -> $8040.
        ],
    );
    write_program(
        &mut bytes,
        0x8020,
        &StackDispatcher::TWO_POINTERS.assemble(StackDispatcherPointers::new(0x04, 0x06)),
    );
    write_program(&mut bytes, 0x8040, &[0x4C, 0x40, 0x80]);
    let mut machine = NesMachine::new(Cartridge::from_bytes(&bytes).unwrap()).unwrap();
    machine.reset_pristine();
    machine.state.cpu.pc = 0x8000;
    machine
}

fn synthetic_mapper40() -> NesMachine {
    let mut bytes = vec![0_u8; 16 + 4 * 16 * 1024 + 8 * 1024];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 4;
    bytes[5] = 1;
    bytes[6] = 0x80;
    bytes[7] = 0x20;
    let prg_start = 16;
    for bank in 0..8 {
        let start = prg_start + bank * 0x2000;
        bytes[start..start + 0x2000].fill(u8::try_from(bank).unwrap_or_default());
    }
    let bank4 = prg_start + 4 * 0x2000;
    bytes[bank4..bank4 + 3].copy_from_slice(&[0x4C, 0x00, 0x60]);
    let bank7_vector = prg_start + 7 * 0x2000 + 0x1FFC;
    bytes[bank7_vector..bank7_vector + 2].copy_from_slice(&[0x00, 0x80]);
    NesMachine::new(Cartridge::from_bytes(&bytes).unwrap()).unwrap()
}

fn strict_replay(rom_bytes: &[u8], inputs: Vec<FrameInput>) -> Replay {
    let header = ReplayHeader {
        rom_sha256: nes_cartridge::sha256::sha256(rom_bytes),
        legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
        ..ReplayHeader::default()
    };
    Replay::new(header, inputs)
}

#[test]
fn jump_engine_observer_tracks_serial_joypad_lineage_into_buffer() {
    let mut machine = synthetic_controller_lineage_jump_engine();
    let mut observer = StackTableDispatchObserver::new(&machine);
    let mut dispatch = None;
    for instruction_index in 0..32_u64 {
        let step = machine.step_instruction();
        dispatch = observer.observe_with_origin(&machine, step, instruction_index, Some(0));
        if dispatch.is_some() {
            break;
        }
    }
    let (event, _origin) = dispatch.expect("serial joypad path reaches JumpEngine");
    assert_eq!(event.selector_origin.source_address, Some(0x074A));
    assert_eq!(
        event.selector_origin.controller_lineage,
        StackTableControllerLineage::InputDerivedState
    );
}

#[test]
fn jump_engine_observer_preserves_selector_lineage_through_stack_roundtrip() {
    let mut machine = synthetic_stack_lineage_jump_engine();
    let mut observer = StackTableDispatchObserver::new(&machine);
    let mut dispatch = None;
    for instruction_index in 0..24_u64 {
        let step = machine.step_instruction();
        dispatch = observer.observe_with_origin(&machine, step, instruction_index, Some(0));
        if dispatch.is_some() {
            break;
        }
    }
    let (event, _origin) = dispatch.expect("stack roundtrip reaches JumpEngine");
    assert_eq!(
        event.selector_origin.source_kind,
        StackTableSelectorSourceKind::StackPull
    );
    assert_eq!(
        event.selector_origin.controller_lineage,
        StackTableControllerLineage::AutonomousState
    );
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn instruction_breakpoint_and_trace_are_deterministic_with_test_roms() {
    let mut debugger = nestest_debugger();
    let id = debugger
        .add_breakpoint(0xC5F5, BreakpointKind::Execute, None)
        .unwrap();
    let stop = debugger.run(10);

    assert_eq!(stop.reason, StopReason::Breakpoint(id));
    assert_eq!(stop.state.cpu.pc, 0xC5F5);
    assert_eq!(debugger.trace().count(), 1);
    assert_eq!(debugger.breakpoints()[0].hit_count, 1);
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn write_watchpoint_and_memory_condition_stop_on_real_bus_access_with_test_roms() {
    let mut debugger = nestest_debugger();
    let id = debugger
        .add_breakpoint(0x0000, BreakpointKind::Write, Some("A == 0"))
        .unwrap();
    let stop = debugger.run(20);

    assert_eq!(stop.reason, StopReason::Breakpoint(id));
    assert!(stop.accesses.iter().any(|access| access.address == 0x0000));
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn snapshots_and_exact_step_units_round_trip_with_test_roms() {
    let mut debugger = nestest_debugger();
    let snapshot = debugger.snapshot();
    let initial_dot = debugger.machine.state.ppu.dot;
    let initial_cycles = debugger.machine.state.cpu.cycles;

    let _ = debugger.step(StepUnit::PpuDot);
    assert_eq!(debugger.machine.state.ppu.dot, initial_dot + 1);
    let _ = debugger.step(StepUnit::CpuCycle);
    assert_eq!(debugger.machine.state.cpu.cycles, initial_cycles + 1);

    debugger.restore(snapshot);
    assert_eq!(debugger.machine.state.ppu.dot, initial_dot);
    assert_eq!(debugger.machine.state.cpu.cycles, initial_cycles);
}

#[test]
fn conditions_parse_registers_memory_and_literals() {
    let condition = Condition::parse("PC >= $C000").unwrap();
    assert_eq!(condition, Condition::parse("PC >= 0xC000").unwrap());
    assert_eq!(nes_debugger::Register::Pc, Register::Pc);
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn execution_below_cartridge_is_a_fail_closed_debugger_stop_with_test_roms() {
    let mut debugger = nestest_debugger();
    debugger.machine.state.cpu.pc = 0x1181;

    let stop = debugger.run(1);

    assert_eq!(stop.reason, StopReason::ExecutionOutsideCartridge);
    assert_eq!(stop.state.cpu.pc, 0x1181);
    assert!(stop.instruction.is_none());
}

#[test]
fn execution_surface_trace_distinguishes_writable_ram_from_prg() {
    let mut machine = synthetic_nrom(&[0x4C, 0x00, 0x02]);
    machine.reset_pristine();
    machine.state.ram[0x0200] = 0xEA;

    let report = trace_execution_surface(&mut machine, 2);

    assert_eq!(
        report.termination,
        ExecutionSurfaceTermination::LimitReached
    );
    assert_eq!(report.instructions_executed, 2);
    let escape = report.first_pc_escape.expect("JMP should enter RAM");
    assert_eq!(escape.target_pc, 0x0200);
    assert_eq!(escape.target_region, CpuAddressRegion::InternalRam);
    assert_eq!(escape.mapper.mapper_id, 0);
    let writable = report
        .first_writable_execution
        .expect("the second instruction should fetch from RAM");
    assert_eq!(writable.source_pc, 0x0200);
    assert_eq!(
        report.region_instruction_counts[CpuAddressRegion::InternalRam.index()],
        1
    );
}

#[test]
fn execution_surface_trace_distinguishes_unmapped_open_bus() {
    let mut machine = synthetic_nrom(&[0x4C, 0x00, 0x50]);
    machine.reset_pristine();

    let report = trace_execution_surface(&mut machine, 2);

    let escape = report.first_pc_escape.expect("JMP should leave PRG");
    assert_eq!(escape.target_pc, 0x5000);
    assert_eq!(escape.target_region, CpuAddressRegion::Unmapped);
    assert!(report.first_open_bus_execution.is_some());
    assert_eq!(
        report.region_instruction_counts[CpuAddressRegion::Unmapped.index()],
        1
    );
    assert!(report.first_writable_execution.is_none());
}

#[test]
fn execution_surface_reports_indirect_jump_pointer_and_ram_target() {
    let mut machine = synthetic_nrom(&[0x6C, 0x00, 0x02]);
    machine.reset_pristine();
    machine.state.ram[0x0200] = 0x00;
    machine.state.ram[0x0201] = 0x02;
    machine.state.ram[0x0202] = 0xEA;

    let report = trace_execution_surface(&mut machine, 2);

    let event = report
        .control_flow_transfers
        .first_writable
        .expect("indirect JMP should target internal RAM");
    assert_eq!(event.kind, ControlFlowTransferKind::IndirectJump);
    assert_eq!(event.source_pc, 0x8000);
    assert_eq!(event.target_pc, 0x0200);
    assert_eq!(event.boundary_pc, 0x0200);
    assert_eq!(event.indirect_pointer, Some(0x0200));
    assert_eq!(event.source_region, CpuAddressRegion::CartridgePrg);
    assert_eq!(event.target_region, CpuAddressRegion::InternalRam);
    assert_eq!(report.control_flow_transfers.writable_transfers, 1);
}

#[test]
fn execution_surface_reports_rts_and_rti_stack_destinations() {
    let mut rts_machine = synthetic_nrom(&[0x60]);
    rts_machine.reset_pristine();
    rts_machine.state.ram[0x01FE] = 0xFF;
    rts_machine.state.ram[0x01FF] = 0x01;
    let rts_report = trace_execution_surface(&mut rts_machine, 1);
    let rts = rts_report
        .control_flow_transfers
        .first_writable
        .expect("RTS should target internal RAM");
    assert_eq!(rts.kind, ControlFlowTransferKind::ReturnFromSubroutine);
    assert_eq!(rts.target_pc, 0x0200);
    assert_eq!(rts.boundary_pc, 0x0200);

    let mut interrupt_return_machine = synthetic_nrom(&[0x40]);
    interrupt_return_machine.reset_pristine();
    interrupt_return_machine.state.ram[0x01FE] = 0x20;
    interrupt_return_machine.state.ram[0x01FF] = 0x00;
    interrupt_return_machine.state.ram[0x0100] = 0x02;
    let interrupt_return_report = trace_execution_surface(&mut interrupt_return_machine, 1);
    let interrupt_return = interrupt_return_report
        .control_flow_transfers
        .first_writable
        .expect("RTI should target internal RAM");
    assert_eq!(
        interrupt_return.kind,
        ControlFlowTransferKind::ReturnFromInterrupt
    );
    assert_eq!(interrupt_return.target_pc, 0x0200);
    assert_eq!(interrupt_return.boundary_pc, 0x0200);
}

#[test]
fn execution_surface_reports_dynamic_jump_engine_selection() {
    let (_rom_bytes, mut machine) = synthetic_jump_engine(1);
    machine.reset_pristine();

    let report = trace_execution_surface(&mut machine, 32);

    assert_eq!(report.stack_table_dispatches.total_dispatches, 1);
    assert_eq!(report.stack_table_dispatches.static_prg_dispatches, 1);
    assert_eq!(
        report.stack_table_dispatches.prg_outside_static_dispatches,
        0
    );
    assert_eq!(report.stack_table_dispatches.non_prg_dispatches, 0);
    let event = report
        .stack_table_dispatches
        .samples
        .first()
        .copied()
        .expect("synthetic JumpEngine should dispatch once");
    assert_eq!(event.input_frame, None);
    assert_eq!(event.call_address, 0x8002);
    assert_eq!(event.helper_address, 0x8020);
    assert_eq!(event.table_address, 0x8005);
    assert_eq!(event.selector_a, 1);
    assert_eq!(event.table_index, 1);
    assert_eq!(event.target_pc, 0x8050);
    assert_eq!(event.target_region, CpuAddressRegion::CartridgePrg);
    assert_eq!(event.target_kind, StackTableTargetKind::StaticPrg);
    assert_eq!(event.static_target, Some(0x8050));
    assert_eq!(event.raw_target, Some(0x8050));
}

#[test]
fn execution_surface_reports_jump_engine_open_bus_selection() {
    let (_rom_bytes, mut machine) = synthetic_jump_engine(2);
    machine.reset_pristine();

    let report = trace_execution_surface(&mut machine, 32);

    assert_eq!(report.stack_table_dispatches.total_dispatches, 1);
    assert_eq!(report.stack_table_dispatches.static_prg_dispatches, 0);
    assert_eq!(
        report.stack_table_dispatches.prg_outside_static_dispatches,
        0
    );
    assert_eq!(report.stack_table_dispatches.non_prg_dispatches, 1);
    assert_eq!(report.stack_table_dispatches.open_bus_dispatches, 1);
    let event = report
        .stack_table_dispatches
        .first_open_bus
        .expect("open-bus dispatch should be retained");
    assert_eq!(event.target_pc, 0x5000);
    assert_eq!(event.target_region, CpuAddressRegion::Unmapped);
    assert_eq!(event.target_kind, StackTableTargetKind::UnmappedOpenBus);
    assert_eq!(event.static_target, None);
    assert_eq!(event.raw_target, Some(0x5000));
}

#[test]
fn replay_execution_surface_preserves_input_frame_for_dynamic_dispatch() {
    let (rom_bytes, mut machine) = synthetic_jump_engine(1);
    let replay = strict_replay(&rom_bytes, vec![FrameInput::new(0, 0)]);

    let report = trace_replay_execution_surface(
        &mut machine,
        &replay,
        &nes_cartridge::sha256::sha256(&rom_bytes),
        100_000,
        Some(1),
    )
    .expect("strict synthetic replay should validate");

    assert!(!report.stack_table_dispatches.samples.is_empty());
    assert!(report
        .stack_table_dispatches
        .samples
        .iter()
        .all(|event| event.input_frame == Some(0)));
    assert!(report
        .control_flow_transfers
        .samples
        .iter()
        .all(|event| event.input_frame == Some(0)));
}

#[test]
fn execution_surface_treats_mapper40_dollar6000_as_cartridge_prg() {
    let mut machine = synthetic_mapper40();
    machine.reset_pristine();

    let report = trace_execution_surface(&mut machine, 2);

    assert!(report.first_pc_escape.is_none());
    assert!(report.first_writable_execution.is_none());
    assert_eq!(
        report.region_instruction_counts[CpuAddressRegion::CartridgePrg.index()],
        2
    );
}

#[test]
fn ordinary_debugger_disassembly_follows_mapper40_bank_switches() {
    let mut machine = synthetic_mapper40();
    let bank0 = 0;
    let bank2 = 2 * 0x2000;
    machine.cartridge.prg_rom[bank0..bank0 + 3].copy_from_slice(&[0xA9, 0x00, 0x60]);
    machine.cartridge.prg_rom[bank2..bank2 + 3].copy_from_slice(&[0xA9, 0x02, 0x60]);
    machine.reset_pristine();
    machine.state.cpu.pc = 0xC000;
    machine.write_cpu(0xE000, 2);

    let mut debugger = Debugger::new(machine);
    let mapper = MapperTraceState::from_machine(&debugger.machine);
    assert_eq!(mapper.mapper_id, 40);
    assert_eq!(mapper.prg_bank, Some(2));
    let stop = debugger.run(1);

    assert_eq!(stop.reason, StopReason::Limit);
    assert_eq!(
        debugger
            .trace()
            .next()
            .unwrap()
            .instruction
            .as_ref()
            .unwrap()
            .text,
        "LDA #0x02"
    );
}

#[test]
fn execution_surface_trace_is_bounded_at_the_instruction_limit() {
    let mut machine = synthetic_nrom(&[0x4C, 0x00, 0x80]);
    machine.reset_pristine();

    let report = trace_execution_surface(&mut machine, 100);

    assert_eq!(
        report.termination,
        ExecutionSurfaceTermination::LimitReached
    );
    assert_eq!(report.instructions_executed, 100);
    assert_eq!(
        report.region_instruction_counts[CpuAddressRegion::CartridgePrg.index()],
        100
    );
    assert!(report.samples.is_empty());
    assert!(report.samples.len() <= EXECUTION_SURFACE_SAMPLE_CAPACITY);
}

#[test]
fn execution_surface_samples_have_a_fixed_capacity() {
    let mut machine = synthetic_nrom(&[0x4C, 0x00, 0x02]);
    machine.reset_pristine();
    machine.state.ram[0x0200] = 0x4C;
    machine.state.ram[0x0201] = 0x00;
    machine.state.ram[0x0202] = 0x02;

    let report = trace_execution_surface(&mut machine, 1_000);

    assert_eq!(report.samples.len(), EXECUTION_SURFACE_SAMPLE_CAPACITY);
    assert_eq!(report.first_writable_execution.unwrap().source_pc, 0x0200);
}

#[test]
fn ordinary_debugger_remains_fail_closed_for_a_seeded_ace_state() {
    let mut machine = synthetic_nrom(&[0xEA]);
    machine.reset_pristine();
    let seed = NromAceSeed::preseeded(0x0181, 0x0181, vec![0xEA]);
    machine
        .apply_nrom_ace_seed(&seed)
        .expect("diagnostic seed fits internal RAM");

    let mut debugger = Debugger::new(machine);
    let stop = debugger.run(1);

    assert_eq!(stop.reason, StopReason::ExecutionOutsideCartridge);
    assert_eq!(stop.state.cpu.pc, 0x0181);
}

#[test]
fn execution_surface_reports_seeded_payload_writes() {
    let mut machine = synthetic_nrom(&[0xEA]);
    machine.reset_pristine();
    let seed = NromAceSeed::preseeded(0x0200, 0x0200, vec![0xA9, 0x37, 0x85, 0x0A]);
    machine
        .apply_nrom_ace_seed(&seed)
        .expect("diagnostic seed fits internal RAM");

    let report = trace_execution_surface(&mut machine, 3);
    let write = report.first_write.expect("STA should write to $000A");
    assert_eq!(write.address, 0x000A);
    assert_eq!(write.value, 0x37);
    assert_eq!(write.kind, nes_core::BusAccessKind::Write);
}

#[test]
fn replay_execution_surface_reports_writable_ram_escape() {
    let rom_bytes = synthetic_nrom_bytes(&[0x4C, 0x00, 0x02]);
    let mut machine = NesMachine::new(Cartridge::from_bytes(&rom_bytes).unwrap()).unwrap();
    machine.reset_pristine();
    machine.state.ram[0x0200] = 0x4C;
    machine.state.ram[0x0201] = 0x00;
    machine.state.ram[0x0202] = 0x02;
    let replay = strict_replay(&rom_bytes, vec![FrameInput::new(0, 0)]);

    let report = trace_replay_execution_surface(
        &mut machine,
        &replay,
        &nes_cartridge::sha256::sha256(&rom_bytes),
        20_000,
        None,
    )
    .expect("strict synthetic replay should validate");

    assert_eq!(report.input_frames_executed, 1);
    assert_eq!(
        report.termination,
        ReplayExecutionSurfaceTermination::InputExhausted
    );
    let escape = report
        .first_pc_escape
        .expect("JMP should enter internal RAM");
    assert_eq!(escape.input_frame, 0);
    assert_eq!(escape.target_pc, 0x0200);
    assert_eq!(escape.target_region, CpuAddressRegion::InternalRam);
    assert!(report.first_writable_execution.is_some());
    assert_eq!(
        report.region_instruction_counts[CpuAddressRegion::CartridgePrg.index()],
        1
    );
    assert!(report.samples.len() <= REPLAY_EXECUTION_SURFACE_SAMPLE_CAPACITY);
    assert!(report.bus_accesses.len() <= REPLAY_EXECUTION_SURFACE_ACCESS_CAPACITY);
}

#[test]
fn replay_execution_surface_negative_prg_loop_stays_bounded() {
    let rom_bytes = synthetic_nrom_bytes(&[0x4C, 0x00, 0x80]);
    let mut machine = NesMachine::new(Cartridge::from_bytes(&rom_bytes).unwrap()).unwrap();
    let replay = strict_replay(&rom_bytes, vec![FrameInput::new(0, 0)]);

    let report = trace_replay_execution_surface(
        &mut machine,
        &replay,
        &nes_cartridge::sha256::sha256(&rom_bytes),
        20_000,
        None,
    )
    .expect("strict synthetic replay should validate");

    assert_eq!(report.input_frames_executed, 1);
    assert_eq!(
        report.termination,
        ReplayExecutionSurfaceTermination::InputExhausted
    );
    assert!(report.first_pc_escape.is_none());
    assert!(report.first_writable_execution.is_none());
    assert!(report.first_open_bus_execution.is_none());
    assert_eq!(
        report.region_instruction_counts[CpuAddressRegion::CartridgePrg.index()],
        report.instructions_executed
    );
}

#[test]
fn replay_execution_surface_rejects_contradictory_direction_input() {
    let rom_bytes = synthetic_nrom_bytes(&[0xEA]);
    let replay = strict_replay(
        &rom_bytes,
        vec![FrameInput::new(
            ControllerButton::LEFT | ControllerButton::RIGHT,
            0,
        )],
    );
    let mut machine = NesMachine::new(Cartridge::from_bytes(&rom_bytes).unwrap()).unwrap();

    let error = trace_replay_execution_surface(
        &mut machine,
        &replay,
        &nes_cartridge::sha256::sha256(&rom_bytes),
        1,
        None,
    )
    .expect_err("strict replay must reject L+R before execution");

    assert!(matches!(
        error,
        ReplayExecutionSurfaceError::Replay(ReplayError::IllegalInput { frame: 0, port: 1 })
    ));
}

fn bundled_game() -> Debugger {
    let rom =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../game/eight-is-a-crowd.nes");
    let mut machine = NesMachine::from_file(rom).expect("bundled game");
    machine.reset_pristine();
    Debugger::new(machine)
}

#[test]
fn running_again_continues_past_an_execute_breakpoint() {
    let mut debugger = bundled_game();
    // The raster code, which the game enters once per frame.
    let id = debugger
        .add_breakpoint(0xC000, BreakpointKind::Execute, Some("Y < 100"))
        .unwrap();
    let first = debugger.run(1_000_000);
    assert_eq!(first.reason, StopReason::Breakpoint(id));

    let step = debugger.step(StepUnit::Instruction);
    assert_eq!(step.reason, StopReason::Completed);
    assert_eq!(step.state.cpu.pc, 0xC002);

    assert!(debugger.remove_breakpoint(id));
    let id = debugger
        .add_breakpoint(0xC000, BreakpointKind::Execute, None)
        .unwrap();
    let frame = debugger.machine.state.ppu.frame;
    for _ in 0..3 {
        assert_eq!(debugger.run(1_000_000).reason, StopReason::Breakpoint(id));
    }
    assert!(debugger.machine.state.ppu.frame > frame);
}

#[test]
fn stepping_a_scanline_or_a_frame_keeps_the_cpu_in_step_with_the_picture() {
    let mut debugger = bundled_game();
    let before = debugger.machine.state;
    let stop = debugger.step(StepUnit::Frame);
    assert_eq!(stop.reason, StopReason::Completed);
    let after = &debugger.machine.state;
    assert_eq!(after.ppu.frame, before.ppu.frame + 1);
    // Three dots per CPU cycle, 341 dots per line, 262 lines.
    let cycles = after.cpu.cycles - before.cpu.cycles;
    assert!((29_770..=29_790).contains(&cycles), "{cycles} cycles");

    let before = debugger.machine.state;
    debugger.step(StepUnit::Scanline);
    let after = &debugger.machine.state;
    assert_eq!(after.ppu.scanline, before.ppu.scanline + 1);
    let cycles = after.cpu.cycles - before.cpu.cycles;
    assert!((106..=121).contains(&cycles), "{cycles} cycles");
}
