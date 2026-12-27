//! Unit tests for fixed-layout core state, timing ratios, and controller latches.

use nes_core::{
    ApuState, ControllerButton, ControllerState, FrameBuffer, FrameInput, InputAudit, LegalityMode,
    NesState, Replay, ReplayHeader, TimingState, MASTER_CYCLES_PER_CPU, MASTER_CYCLES_PER_PPU,
    PPU_DOTS_PER_CPU_CYCLE, REPLAY_MAGIC, REPLAY_VERSION,
};

#[test]
fn test_state_layout_and_zero_cost_cloning() {
    let mut state1 = NesState::power_on();
    assert_eq!(state1.ram.len(), 0x0800);
    assert_eq!(state1.ppu_ram.len(), 0x1000);
    assert_eq!(state1.prg_ram.len(), 0x2000);
    assert_eq!(state1.cpu.status, 0x24);
    assert_eq!(state1.cpu.sp, 0xFD);

    // Modify state
    state1.ram[0x0042] = 0xAA;
    state1.cpu.a = 0x10;

    // Fast copy value
    let mut state2 = state1;
    assert_eq!(state2.ram[0x0042], 0xAA);
    assert_eq!(state2.cpu.a, 0x10);

    state2.ram[0x0042] = 0xBB;
    assert_eq!(state2.ram[0x0042], 0xBB);
    assert_eq!(state1.ram[0x0042], 0xAA, "state1 must remain unmodified");
}

#[test]
fn test_timing_ratios() {
    assert_eq!(MASTER_CYCLES_PER_CPU, 12);
    assert_eq!(MASTER_CYCLES_PER_PPU, 4);
    assert_eq!(PPU_DOTS_PER_CPU_CYCLE, 3);

    let timing = TimingState::power_on();
    assert_eq!(timing.cpu_cycles, 0);
    assert_eq!(timing.ppu_dots, 0);
    assert_eq!(timing.frame_count, 0);
}

#[test]
fn test_frame_buffer_snapshots_only_when_tv_capture_is_enabled() {
    let mut frame = FrameBuffer::new();
    frame.set_pixel(0, 0x12, 0x34);
    frame.complete_frame();
    assert!(frame.completed_tv_pixels().is_none());

    frame.enable_tv_capture();
    frame.set_pixel(0, 0x21, 0x41);
    frame.complete_frame();
    assert_eq!(frame.tv_pixels().expect("live TV buffer")[0], 0x41);
    assert_eq!(
        frame.completed_tv_pixels().expect("completed TV frame")[0],
        0x41
    );

    frame.set_pixel(0, 0x22, 0x42);
    assert_eq!(frame.tv_pixels().expect("live TV buffer")[0], 0x42);
    assert_eq!(
        frame.completed_tv_pixels().expect("completed TV frame")[0],
        0x41
    );
}

#[test]
fn test_controller_strobe_and_shift() {
    let mut ctrl = ControllerState::power_on();

    // Set buttons: A (0x01) and Start (0x08)
    ctrl.set_port1_buttons(ControllerButton::A | ControllerButton::START);

    // Strobe high -> low to latch inputs
    ctrl.write_strobe(1);
    ctrl.write_strobe(0);

    // Read sequence: A, B, Select, Start, Up, Down, Left, Right
    assert_eq!(ctrl.read_port1(), 1, "Button A should be 1");
    assert_eq!(ctrl.read_port1(), 0, "Button B should be 0");
    assert_eq!(ctrl.read_port1(), 0, "Button Select should be 0");
    assert_eq!(ctrl.read_port1(), 1, "Button Start should be 1");
    assert_eq!(ctrl.read_port1(), 0, "Button Up should be 0");
    assert_eq!(ctrl.read_port1(), 0, "Button Down should be 0");
    assert_eq!(ctrl.read_port1(), 0, "Button Left should be 0");
    assert_eq!(ctrl.read_port1(), 0, "Button Right should be 0");

    // Subsequent reads return 1s on real hardware
    assert_eq!(ctrl.read_port1(), 1);
}

#[test]
fn test_controller_queued_strobe_uses_cpu_parity_delay() {
    let mut ctrl = ControllerState::power_on();
    ctrl.set_port1_buttons(ControllerButton::A | ControllerButton::START);

    // The OUT pins change at the start of a put cycle: one clock after an
    // odd-cycle write and two clocks after an even-cycle write.
    ctrl.queue_strobe(1, 0);
    assert!(!ctrl.strobe);
    ctrl.clock_cpu_cycle();
    assert!(!ctrl.strobe, "an even-cycle write must wait two clocks");
    ctrl.clock_cpu_cycle();
    assert!(ctrl.strobe);

    ctrl.queue_strobe(0, 1);
    assert!(ctrl.strobe);
    ctrl.clock_cpu_cycle();
    assert!(
        !ctrl.strobe,
        "an odd-cycle write must commit after one clock"
    );

    // The high-to-low edge latches the serial shift register.
    assert_eq!(ctrl.read_port1(), 1);
    assert_eq!(ctrl.read_port1(), 0);
    assert_eq!(ctrl.read_port1(), 0);
    assert_eq!(ctrl.read_port1(), 1);
}

#[test]
fn physical_controller_legality_is_the_default_policy() {
    assert_eq!(LegalityMode::default(), LegalityMode::PHYSICAL_CONTROLLER);
    assert!(!LegalityMode::default().is_valid(ControllerButton::LEFT | ControllerButton::RIGHT));
}

#[test]
fn replay_audit_preserves_impossible_masks_without_blocking_replay_validation() {
    let input = FrameInput::new(ControllerButton::LEFT | ControllerButton::RIGHT, 0);
    let replay = Replay::new(
        ReplayHeader {
            rom_sha256: [0x11; 32],
            ..ReplayHeader::default()
        },
        vec![input],
    );

    let audit = replay
        .validate_for_replay(&[0x11; 32])
        .expect("container and ROM remain valid");
    assert_eq!(audit, InputAudit::from_inputs(&[input]));
    assert_eq!(audit.violation_count(), 1);
    assert!(audit.contains_frame(0));
    assert!(replay.validate(&[0x11; 32]).is_err());
}

#[test]
fn test_controller_pending_write_is_serialized_and_latest_write_wins() {
    let mut ctrl = ControllerState::power_on();
    ctrl.set_port1_buttons(ControllerButton::A);

    ctrl.queue_strobe(1, 0);
    ctrl.queue_strobe(0, 0);
    ctrl.clock_cpu_cycle();
    ctrl.clock_cpu_cycle();

    assert!(!ctrl.strobe);
    assert_eq!(ctrl.pending_strobe_delay, 0);
    assert_eq!(ctrl.pending_strobe_value, 0);
}

#[test]
fn test_controller_legality_policy() {
    let mode = LegalityMode::StrictNoContradictoryDirections;

    // Single directions are valid
    assert!(mode.is_valid(ControllerButton::LEFT | ControllerButton::A));
    assert!(mode.is_valid(ControllerButton::RIGHT | ControllerButton::B));
    assert!(mode.is_valid(ControllerButton::UP));
    assert!(mode.is_valid(ControllerButton::DOWN));

    // Contradictory directions are rejected
    assert!(!mode.is_valid(ControllerButton::LEFT | ControllerButton::RIGHT));
    assert!(!mode.is_valid(ControllerButton::UP | ControllerButton::DOWN));
    assert!(!mode.is_valid(
        ControllerButton::LEFT
            | ControllerButton::RIGHT
            | ControllerButton::UP
            | ControllerButton::DOWN
    ));

    // Permissive mode allows anything
    assert!(LegalityMode::Permissive.is_valid(ControllerButton::LEFT | ControllerButton::RIGHT));
}

#[test]
fn test_replay_header_metadata() {
    let dummy_sha = [0x42u8; 32];
    let replay = ReplayHeader {
        version: REPLAY_VERSION,
        rom_sha256: dummy_sha,
        legality_mode: LegalityMode::StrictNoContradictoryDirections,
        initial_seed: 0x1234_5678,
        frame_count: 1000,
        author: "SpeedrunSearchWorker-0".to_string(),
        ..ReplayHeader::default()
    };

    assert!(replay.matches_rom_sha256(&dummy_sha));
    assert!(!replay.matches_rom_sha256(&[0u8; 32]));
    assert_eq!(REPLAY_MAGIC, *b"NESRPLY\0");

    let frame = FrameInput::new(ControllerButton::A, 0);
    assert_eq!(frame.port1, 1);
    assert_eq!(frame.port2, 0);
}

#[test]
fn test_apu_register_status_and_frame_irq() {
    let mut apu = ApuState::power_on();
    apu.write_register(0x4000, 0x3F);
    apu.write_register(0x4015, 0x01);
    apu.write_register(0x4003, 0x08);
    assert_eq!(apu.registers[0], 0x3F);
    assert_eq!(apu.read_status() & 0x01, 0x01);

    // Power-on starts with the reset-time `$4017` write still settling. The
    // CPU reset sequence consumes those first three APU cycles before the
    // first program instruction begins.
    apu.clock(3);
    apu.clock(29_830);
    assert!(
        apu.frame_irq,
        "frame IRQ status latch should set on the final tick"
    );
    assert!(apu.irq_pending());
    assert_ne!(apu.read_status() & 0x40, 0);
    assert!(!apu.irq_pending());

    apu.write_register(0x4017, 0x40);
    apu.clock(14_915);
    assert!(
        !apu.irq_pending(),
        "frame IRQ must be inhibited by $4017 bit 6"
    );
}

#[test]
fn test_apu_channel_state_and_dmc_bus_request() {
    let mut apu = ApuState::power_on();
    apu.write_register(0x4000, 0xD7);
    apu.write_register(0x4002, 0x20);
    apu.write_register(0x4003, 0x08);
    apu.write_register(0x4010, 0x8F);
    apu.write_register(0x4012, 0x10);
    apu.write_register(0x4013, 0x00);
    apu.write_register(0x4015, 0x11);

    assert_eq!(apu.pulse1.duty, 3);
    assert_eq!(apu.pulse1.volume, 7);
    assert!(apu.dmc.irq_enabled);
    // A standalone write counts as an even (put) cycle, so the first fetch
    // may halt the CPU on the third cycle after it.
    apu.clock(1);
    assert_eq!(apu.take_dmc_request(), None);
    apu.clock(1);
    assert_eq!(apu.take_dmc_request(), Some(nes_core::DmcRequest::Fetch));
    assert_eq!(apu.dmc.current_address, 0xC400);
    apu.supply_dmc_byte(0xA5);
    assert_eq!(apu.dmc.sample_buffer, 0xA5);
    assert!(!apu.dmc.sample_buffer_empty);
    assert!(apu.irq_pending());
}

#[test]
fn test_replay_binary_round_trip_and_legality() {
    let header = ReplayHeader {
        version: REPLAY_VERSION,
        rom_sha256: [0x11; 32],
        legality_mode: LegalityMode::StrictNoContradictoryDirections,
        initial_seed: 7,
        frame_count: 0,
        author: "test".to_string(),
        ..ReplayHeader::default()
    };
    let replay = Replay::new(header, vec![FrameInput::new(ControllerButton::RIGHT, 0); 3]);
    let decoded = Replay::decode(&replay.encode()).expect("decode replay");
    assert_eq!(decoded, replay);
    assert!(decoded.validate(&[0x11; 32]).is_ok());

    let illegal = Replay::new(
        decoded.header.clone(),
        vec![FrameInput::new(
            ControllerButton::LEFT | ControllerButton::RIGHT,
            0,
        )],
    );
    assert!(illegal.validate(&[0x11; 32]).is_err());
}

#[test]
fn test_replay_startup_prelude_round_trip_and_bounds() {
    let mut header = ReplayHeader {
        rom_sha256: [0x22; 32],
        startup_frame_count: 2,
        ..ReplayHeader::default()
    };
    let replay = Replay::new(header.clone(), vec![FrameInput::new(0, 0); 3]);
    let decoded = Replay::decode(&replay.encode()).expect("decode startup replay");
    assert_eq!(decoded, replay);
    assert!(decoded.validate(&[0x22; 32]).is_ok());

    header.startup_frame_count = 4;
    let invalid = Replay::new(header, vec![FrameInput::new(0, 0); 3]);
    assert!(matches!(
        invalid.validate(&[0x22; 32]),
        Err(nes_core::ReplayError::StartupFrameCountMismatch)
    ));
}
