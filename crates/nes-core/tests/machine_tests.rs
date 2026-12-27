//! Deterministic machine and CPU integration checks using the pinned fixtures.

use std::fs;

use nes_cartridge::Cartridge;
#[cfg(not(feature = "jit"))]
use nes_core::ExecutionEngineError;
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
use nes_core::{jit_stats, reset_jit_stats};
use nes_core::{ExecutionEngine, FrameInput, NesMachine};

#[test]
fn machine_defaults_to_the_interpreter() {
    let machine = synthetic_chr_ram_machine();

    assert_eq!(machine.execution_engine(), ExecutionEngine::Interpreter);
    assert_eq!(
        machine.clone().execution_engine(),
        ExecutionEngine::Interpreter
    );
}

#[test]
fn headless_blank_ppu_fast_forward_preserves_machine_state() {
    let mut rendered = synthetic_chr_ram_machine();
    let mut headless = rendered.clone();
    headless.set_video_output_enabled(false);
    rendered.reset();
    headless.reset();

    for frame in 1..=10 {
        rendered
            .run_frame(FrameInput::new(0, 0), 2_000_000)
            .expect("rendered frame");
        headless
            .run_frame(FrameInput::new(0, 0), 2_000_000)
            .expect("headless frame");
        headless.set_video_output_enabled(true);
        headless.frame_buffer = rendered.frame_buffer.clone();
        assert_eq!(headless, rendered, "machine mismatch after frame {frame}");
        headless.set_video_output_enabled(false);
    }
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn machine_clone_preserves_jit_selection() {
    let mut machine = synthetic_chr_ram_machine();

    machine
        .set_execution_engine(ExecutionEngine::Jit)
        .expect("JIT is available");

    assert_eq!(machine.execution_engine(), ExecutionEngine::Jit);
    assert_eq!(machine.clone().execution_engine(), ExecutionEngine::Jit);
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn jit_blocks_match_interpreter_across_complete_frames() {
    let mut interpreter = synthetic_jit_trace_machine();
    let mut jit = interpreter.clone();
    jit.set_execution_engine(ExecutionEngine::Jit)
        .expect("JIT is available");
    interpreter.reset();
    jit.reset();
    interpreter.set_video_output_enabled(false);
    jit.set_video_output_enabled(false);
    for machine in [&mut interpreter, &mut jit] {
        machine.state.ppu.mask = 0x18;
        machine.state.ppu.rendering_enabled = true;
        machine.state.ppu.previous_rendering_enabled = true;
    }
    reset_jit_stats();

    for frame in 1..=10 {
        interpreter
            .run_frame(FrameInput::new(0, 0), 2_000_000)
            .expect("interpreter frame");
        jit.run_frame(FrameInput::new(0, 0), 2_000_000)
            .expect("JIT frame");
        jit.set_execution_engine(ExecutionEngine::Interpreter)
            .expect("interpreter is available");
        assert_eq!(jit, interpreter, "machine mismatch after frame {frame}");
        jit.set_execution_engine(ExecutionEngine::Jit)
            .expect("JIT is available");
    }

    let stats = jit_stats();
    assert!(
        stats.batched_visible_ppu_runs > 0,
        "the JIT headless visible-PPU batching path did not run"
    );
    assert!(
        stats.batched_visible_ppu_dots >= 800_000,
        "expected ten frames of visible PPU batching, got {} dots",
        stats.batched_visible_ppu_dots
    );
    assert!(
        stats.batched_sprite_evaluation_pairs >= 200_000,
        "expected evaluator-pair batching, got {} pairs",
        stats.batched_sprite_evaluation_pairs
    );
    assert!(
        stats.batched_visible_ppu_tiles >= 30_000,
        "expected visible-tile batching, got {} tiles",
        stats.batched_visible_ppu_tiles
    );
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn jit_headless_ppu_batching_matches_varied_scalar_beam_states() {
    for seed in 0u8..8 {
        let mut interpreter = synthetic_jit_trace_machine();
        interpreter.reset();
        interpreter.set_video_output_enabled(false);
        interpreter.state.ppu.mask = 0x1e;
        interpreter.state.ppu.rendering_enabled = true;
        interpreter.state.ppu.previous_rendering_enabled = true;
        interpreter.state.ppu.ctrl = seed.rotate_left(2) & 0x38;
        interpreter.state.ppu.status = (seed & 0x03) << 5;
        interpreter.state.ppu.v = u16::from(seed).wrapping_mul(0x421) & 0x7fff;
        interpreter.state.ppu.t = u16::from(seed).wrapping_mul(0x913) & 0x7fff;
        interpreter.state.ppu.fine_x = seed & 0x07;
        interpreter.state.ppu.render_line_v = interpreter.state.ppu.v;
        interpreter.state.ppu.scanline = u16::from(seed).wrapping_mul(29) % 240;
        interpreter.state.ppu.dot = u16::from(seed).wrapping_mul(43) % 341;
        interpreter.state.timing.scanline = interpreter.state.ppu.scanline;
        interpreter.state.timing.dot = interpreter.state.ppu.dot;
        interpreter.state.ppu.sprite_zero_visible = seed & 1 != 0;
        interpreter.state.ppu.sprite_render_zero_visible = seed & 2 != 0;
        interpreter.state.ppu.sprite_count = seed.min(9);
        interpreter.state.ppu.sprite_render_count = seed.min(8);
        for (index, value) in interpreter.state.ppu.oam.iter_mut().enumerate() {
            *value = varied_test_byte(seed, index);
        }
        for (index, value) in interpreter
            .state
            .ppu
            .sprite_render_oam
            .iter_mut()
            .enumerate()
        {
            *value = varied_test_byte(seed ^ 0xa5, index);
        }

        let mut jit = interpreter.clone();
        jit.set_execution_engine(ExecutionEngine::Jit)
            .expect("JIT is available");

        interpreter
            .run_frame(FrameInput::new(seed, 0), 2_000_000)
            .expect("interpreter frame");
        jit.run_frame(FrameInput::new(seed, 0), 2_000_000)
            .expect("JIT frame");
        jit.set_execution_engine(ExecutionEngine::Interpreter)
            .expect("interpreter is available");

        assert_eq!(jit, interpreter, "machine mismatch for varied seed {seed}");
    }
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn jit_block_cache_isolated_between_roms_with_matching_code() {
    for prg_value in [0x11, 0x77] {
        let mut interpreter = synthetic_jit_prg_data_machine(prg_value);
        let mut jit = interpreter.clone();
        jit.set_execution_engine(ExecutionEngine::Jit)
            .expect("JIT is available");
        interpreter.reset();
        jit.reset();

        interpreter
            .run_frame(FrameInput::new(0, 0), 2_000_000)
            .expect("interpreter frame");
        jit.run_frame(FrameInput::new(0, 0), 2_000_000)
            .expect("JIT frame");
        jit.set_execution_engine(ExecutionEngine::Interpreter)
            .expect("interpreter is available");

        assert_eq!(
            jit, interpreter,
            "machine mismatch for PRG byte {prg_value:#04x}"
        );
    }
}

#[cfg(not(feature = "jit"))]
#[test]
fn machine_rejects_jit_when_feature_is_disabled() {
    let mut machine = synthetic_chr_ram_machine();

    assert_eq!(
        machine.set_execution_engine(ExecutionEngine::Jit),
        Err(ExecutionEngineError::FeatureDisabled)
    );
    assert_eq!(machine.execution_engine(), ExecutionEngine::Interpreter);
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn nestest_prefix_matches_reset_and_control_flow_with_test_roms() {
    let path = rom_paths::test_rom("other/nestest.nes");
    let mut machine = NesMachine::from_file(path).expect("load nestest");
    machine.reset();

    assert_eq!(machine.state.cpu.pc, 0xC004);
    assert_eq!(machine.state.cpu.sp, 0xFD);
    assert_eq!(machine.state.cpu.status, 0x24);
    assert_eq!(machine.state.timing.cpu_cycles, 7);
    assert_eq!(machine.state.timing.scanline, 0);
    assert_eq!(machine.state.timing.dot, 26);
    machine.state.cpu.pc = 0xC000;

    let expected = [
        (0xC000, 0x4C, 3, 0xC5F5),
        (0xC5F5, 0xA2, 2, 0xC5F7),
        (0xC5F7, 0x86, 3, 0xC5F9),
        (0xC5F9, 0x86, 3, 0xC5FB),
        (0xC5FB, 0x86, 3, 0xC5FD),
        (0xC5FD, 0x20, 6, 0xC72D),
        (0xC72D, 0xEA, 2, 0xC72E),
        (0xC72E, 0x38, 2, 0xC72F),
        (0xC72F, 0xB0, 3, 0xC735),
    ];

    for (pc, opcode, cycles, next_pc) in expected {
        let step = machine.step_instruction();
        assert_eq!(step.pc_before, pc);
        assert_eq!(step.opcode, opcode);
        assert_eq!(
            step.cycles, cycles,
            "cycle mismatch at {pc:04X} opcode {opcode:02X}"
        );
        assert_eq!(step.pc_after, next_pc);
    }

    assert_eq!(machine.state.ram[0], 0);
    assert_eq!(machine.state.ram[0x10], 0);
    assert_eq!(machine.state.cpu.x, 0);
}

fn field_value(tokens: &[&str], prefix: &str) -> u64 {
    let token = tokens
        .iter()
        .find(|token| token.starts_with(prefix))
        .unwrap_or_else(|| panic!("missing field {prefix} in {tokens:?}"));
    u64::from_str_radix(token.trim_start_matches(prefix), 16)
        .unwrap_or_else(|error| panic!("invalid field {token}: {error}"))
}

fn decimal_field_value(tokens: &[&str], prefix: &str) -> u64 {
    let token = tokens
        .iter()
        .find(|token| token.starts_with(prefix))
        .unwrap_or_else(|| panic!("missing field {prefix} in {tokens:?}"));
    token
        .trim_start_matches(prefix)
        .parse()
        .unwrap_or_else(|error| panic!("invalid field {token}: {error}"))
}

fn byte_field(tokens: &[&str], prefix: &str) -> u8 {
    u8::try_from(field_value(tokens, prefix))
        .unwrap_or_else(|error| panic!("field {prefix} is not a byte: {error}"))
}

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn nestest_golden_trace_matches_all_instructions_with_test_roms() {
    let rom_path = rom_paths::test_rom("other/nestest.nes");
    let log_path = rom_paths::test_rom("other/nestest.log");
    let mut machine = NesMachine::from_file(rom_path).expect("load nestest");
    machine.reset();
    machine.state.cpu.pc = 0xC000;

    for (line_number, line) in fs::read_to_string(log_path)
        .expect("read nestest log")
        .lines()
        .enumerate()
    {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 5 {
            continue;
        }
        let pc = u16::from_str_radix(tokens[0], 16).expect("log PC");
        let opcode = u8::from_str_radix(tokens[1], 16).expect("log opcode");
        let expected_cycles = decimal_field_value(&tokens, "CYC:");
        let expected_a = byte_field(&tokens, "A:");
        let expected_x = byte_field(&tokens, "X:");
        let expected_y = byte_field(&tokens, "Y:");
        let expected_status = byte_field(&tokens, "P:");
        let expected_sp = byte_field(&tokens, "SP:");

        assert_eq!(
            machine.state.cpu.pc, pc,
            "PC mismatch at log line {line_number}"
        );
        assert_eq!(
            machine.state.cpu.a, expected_a,
            "A mismatch at log line {line_number}"
        );
        assert_eq!(
            machine.state.cpu.x, expected_x,
            "X mismatch at log line {line_number}"
        );
        assert_eq!(
            machine.state.cpu.y, expected_y,
            "Y mismatch at log line {line_number}"
        );
        assert_eq!(
            machine.state.cpu.status, expected_status,
            "P mismatch at log line {line_number}"
        );
        assert_eq!(
            machine.state.cpu.sp, expected_sp,
            "SP mismatch at log line {line_number}"
        );
        assert_eq!(
            machine.state.timing.cpu_cycles, expected_cycles,
            "cycle mismatch at log line {line_number}"
        );

        let step = machine.step_instruction();
        assert_eq!(
            step.opcode, opcode,
            "opcode mismatch at log line {line_number}"
        );
    }
}

fn synthetic_chr_ram_machine() -> NesMachine {
    let mut bytes = vec![0u8; 16 + 32 * 1024];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 2;
    bytes[5] = 0;
    let reset_offset = 16 + 0x7FFC;
    bytes[reset_offset] = 0x00;
    bytes[reset_offset + 1] = 0x80;
    NesMachine::new(Cartridge::from_bytes(&bytes).expect("synthetic cartridge"))
        .expect("NROM machine")
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn synthetic_jit_trace_machine() -> NesMachine {
    const PRG_BYTES: usize = 32 * 1024;
    const CHR_BYTES: usize = 8 * 1024;
    let mut bytes = vec![0u8; 16 + PRG_BYTES + CHR_BYTES];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 2;
    bytes[5] = 1;
    let program = [
        0xA2, 0x1F, // LDX #$1F
        0xA9, 0x00, // LDA #$00
        0x69, 0x03, // ADC #$03
        0x95, 0x20, // STA $20,X
        0x76, 0x20, // ROR $20,X
        0xCA, // DEX
        0xD0, 0xF7, // BNE $8004
        0x20, 0x14, 0x80, // JSR $8014
        0x4C, 0x00, 0x80, // JMP $8000
        0xEA, // padding
        0x48, // PHA
        0xA9, 0x5A, // LDA #$5A
        0x68, // PLA
        0x60, // RTS
    ];
    bytes[16..16 + program.len()].copy_from_slice(&program);
    for (index, value) in bytes[16 + PRG_BYTES..].iter_mut().enumerate() {
        *value = u8::try_from((index * 37 + index / 17) & 0xff).expect("CHR pattern byte");
    }
    let reset_offset = 16 + 0x7FFC;
    bytes[reset_offset] = 0x00;
    bytes[reset_offset + 1] = 0x80;
    NesMachine::new(Cartridge::from_bytes(&bytes).expect("synthetic JIT cartridge"))
        .expect("NROM JIT machine")
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn varied_test_byte(seed: u8, index: usize) -> u8 {
    let index = u8::try_from(index & 0xff).expect("bounded test index");
    seed.wrapping_mul(73)
        .wrapping_add(index.wrapping_mul(37))
        .rotate_left(u32::from(seed & 0x07))
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn synthetic_jit_prg_data_machine(prg_value: u8) -> NesMachine {
    let mut bytes = vec![0u8; 16 + 32 * 1024];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 2;
    let program = [
        0xAD, 0x00, 0x90, // LDA $9000
        0x85, 0x20, // STA $20
        0x4C, 0x00, 0x80, // JMP $8000
    ];
    bytes[16..16 + program.len()].copy_from_slice(&program);
    bytes[16 + 0x1000] = prg_value;
    let reset_offset = 16 + 0x7FFC;
    bytes[reset_offset] = 0x00;
    bytes[reset_offset + 1] = 0x80;
    NesMachine::new(Cartridge::from_bytes(&bytes).expect("synthetic PRG-data cartridge"))
        .expect("NROM PRG-data machine")
}

/// A CNROM board whose program re-banks CHR while the beam is rendering.
///
/// CNROM has no PPU-address hook, so its dots are eligible for deferral, and
/// its CHR bank changes on a plain cartridge write. That makes it the exact
/// shape that a deferred run must not let a later write reach first. The
/// program loads a palette with four distinct colors so a fetch from the wrong
/// bank shows up as a different pixel.
fn synthetic_chr_banking_machine() -> NesMachine {
    let prg_size = 16 * 1024;
    let chr_size = 2 * 8 * 1024;
    let mut bytes = vec![0u8; 16 + prg_size + chr_size];
    bytes[0..4].copy_from_slice(b"NES\x1A");
    bytes[4] = 1;
    bytes[5] = 2;
    // Mapper 3, vertical mirroring.
    bytes[6] = 0x31;
    let prg_start = 16;
    // The PPU ignores mask writes during its power-on warm-up, so the program
    // waits for two vblanks before it loads a palette, enables rendering, and
    // then, on every pass, re-banks CHR and starts an OAM DMA. The DMA matters
    // because it advances the beam eagerly in the middle of a deferral window.
    let mut program: Vec<u8> = vec![
        0xAD, 0x02, 0x20, // LDA $2002
        0x10, 0xFB, // BPL -5
        0xAD, 0x02, 0x20, // LDA $2002
        0x10, 0xFB, // BPL -5
        0xA9, 0x3F, // LDA #$3F
        0x8D, 0x06, 0x20, // STA $2006
        0xA9, 0x00, // LDA #$00
        0x8D, 0x06, 0x20, // STA $2006
        0xA9, 0x21, // LDA #$21
        0x8D, 0x07, 0x20, // STA $2007: backdrop
        0xA9, 0x11, // LDA #$11
        0x8D, 0x07, 0x20, // STA $2007
        0xA9, 0x22, // LDA #$22
        0x8D, 0x07, 0x20, // STA $2007
        0xA9, 0x33, // LDA #$33
        0x8D, 0x07, 0x20, // STA $2007
        0xA9, 0x1E, // LDA #$1E
        0x8D, 0x01, 0x20, // STA $2001: enable background and sprites
    ];
    let loop_address = 0x8000_u16 + u16::try_from(program.len()).expect("program fits");
    program.extend_from_slice(&[
        0xA9, 0x01, // LDA #$01
        0x8D, 0x00, 0x80, // STA $8000: select CHR bank 1
        0xA9, 0x02, // LDA #$02
        0x8D, 0x14, 0x40, // STA $4014: start OAM DMA, which runs eagerly
        // Then work that touches neither the PPU nor the cartridge, so the
        // dots after the transfer stay deferred across a beam event.
        0xA2, 0xFF, // LDX #$FF
        0xCA, // DEX
        0xD0, 0xFD, // BNE -3
        0xA9, 0x00, // LDA #$00
        0x8D, 0x00, 0x80, // STA $8000: select CHR bank 0
        0x4C, // JMP
    ]);
    program.extend_from_slice(&loop_address.to_le_bytes());
    bytes[prg_start..prg_start + program.len()].copy_from_slice(&program);
    let reset_vector = prg_start + 0x3FFC;
    bytes[reset_vector..reset_vector + 2].copy_from_slice(&[0x00, 0x80]);
    let chr_start = prg_start + prg_size;
    bytes[chr_start..chr_start + 8 * 1024].fill(0x0F);
    bytes[chr_start + 8 * 1024..chr_start + chr_size].fill(0xF0);
    NesMachine::new(Cartridge::from_bytes(&bytes).expect("synthetic CNROM cartridge"))
        .expect("CNROM machine")
}

/// Deferred and eager execution must leave the machine in the same state.
///
/// `run_frame` defers the PPU's dots and runs them in long batches, while a
/// loop of `step_instruction` brings the PPU current at every instruction.
/// Both are public entry points, so they have to agree exactly, including on a
/// board that re-banks CHR from a cartridge write in the middle of the beam.
#[test]
fn deferred_and_eager_frames_leave_identical_state() {
    let mut deferred = synthetic_chr_banking_machine();
    deferred.reset();
    let mut eager = deferred.clone();

    for frame in 0..6 {
        deferred
            .run_frame(FrameInput::new(0, 0), 200_000)
            .expect("deferred frame");

        eager.set_controller_buttons(0, 0);
        let target_frame = eager.state.ppu.frame.saturating_add(1);
        while eager.state.ppu.frame < target_frame {
            eager.step_instruction();
        }

        assert_eq!(
            deferred.state, eager.state,
            "deferred and eager execution disagree on machine state after frame {frame}"
        );
        assert_eq!(
            deferred.frame_buffer().as_pixels(),
            eager.frame_buffer().as_pixels(),
            "deferred and eager execution disagree on rendered pixels after frame {frame}"
        );
    }

    // The comparison is only meaningful if the beam actually rendered pattern
    // data, so require more than one distinct color in the finished frame.
    let first = eager.frame_buffer().as_pixels()[0];
    assert!(
        eager
            .frame_buffer()
            .as_pixels()
            .iter()
            .any(|pixel| *pixel != first),
        "the re-banking program produced a uniform frame, so the check is vacuous"
    );
}

/// The mutable observer must expose the same completed-instruction boundary as
/// the existing read-only observer when it leaves the machine untouched.
#[test]
fn mutable_observer_matches_read_only_observer() {
    let mut read_only = synthetic_chr_ram_machine();
    read_only.reset();
    let mut mutable = read_only.clone();
    let mut read_only_steps = 0_u64;
    let mut mutable_steps = 0_u64;

    for frame in 0..3 {
        read_only
            .run_frame_with_observer(FrameInput::new(0, 0), 2_000_000, |_, _| {
                read_only_steps += 1;
            })
            .expect("read-only observer frame");
        mutable
            .run_frame_with_mutable_observer(FrameInput::new(0, 0), 2_000_000, |_, _| {
                mutable_steps += 1;
            })
            .expect("mutable observer frame");
        assert_eq!(
            mutable, read_only,
            "observer paths diverged after frame {frame}"
        );
    }
    assert_eq!(mutable_steps, read_only_steps);
    assert!(mutable_steps > 0);
}

/// A reset must run owed PPU dots rather than discard them.
///
/// Dots owed to the PPU are CPU time that has already elapsed. A caller that
/// queued them through the deferring step API and then reset must land in the
/// same state as one that never deferred.
#[test]
fn a_reset_runs_owed_dots_before_replacing_state() {
    let mut deferred = synthetic_chr_banking_machine();
    deferred.reset();
    let mut eager = deferred.clone();

    deferred.set_ppu_deferral_enabled(true);
    for _ in 0..64 {
        deferred.step_instruction_deferring();
        eager.step_instruction();
    }

    deferred.soft_reset();
    eager.soft_reset();
    assert_eq!(
        deferred.state, eager.state,
        "a soft reset dropped PPU time the CPU had already produced"
    );
    assert_eq!(
        deferred.frame_buffer().as_pixels(),
        eager.frame_buffer().as_pixels(),
        "a soft reset dropped rendered output the CPU had already produced"
    );

    deferred.reset();
    eager.reset();
    assert_eq!(
        deferred.state, eager.state,
        "a reset dropped PPU time the CPU had already produced"
    );
}

fn synthetic_mapper40_machine() -> NesMachine {
    let mut bytes = vec![0u8; 16 + 4 * 16 * 1024 + 8 * 1024];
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
    let code_start = prg_start + 4 * 0x2000;
    bytes[code_start..code_start + 8].copy_from_slice(&[
        0xA9, 0x00, // LDA #$00
        0x8D, 0x00, 0xA0, // STA $A000: enable mapper IRQ
        0x4C, 0x05, 0x80, // JMP $8005: count without re-enabling
    ]);
    let vector_start = prg_start + 7 * 0x2000 + 0x1FFC;
    bytes[vector_start..vector_start + 2].copy_from_slice(&[0x00, 0x80]);
    NesMachine::new(Cartridge::from_bytes(&bytes).expect("synthetic Mapper 40 cartridge"))
        .expect("Mapper 40 machine")
}

#[test]
fn mapper40_cpu_tick_reaches_irq_after_enable() {
    let mut machine = synthetic_mapper40_machine();
    machine.reset();

    assert_eq!(machine.state.cpu.pc, 0x8000);
    assert!(!machine.state.mapper.irq_pending());
    for _ in 0..2_000 {
        machine.step_instruction();
        if machine.state.mapper.irq_pending() {
            break;
        }
    }
    assert!(
        machine.state.mapper.irq_pending(),
        "pc={:04X} cycles={} instructions={} halted={}",
        machine.state.cpu.pc,
        machine.state.cpu.cycles,
        machine.state.cpu.instructions,
        machine.state.cpu.halted
    );
}

#[test]
fn ppu_renders_background_and_sprite_zero_hit() {
    let mut machine = synthetic_chr_ram_machine();
    for address in 0x0010..0x0018 {
        machine.write_ppu(address, 0xFF);
    }
    machine.write_ppu(0x2000, 1);
    machine.write_ppu(0x3F00, 0x0F);
    machine.write_ppu(0x3F01, 0x21);
    machine.state.ppu.mask = 0x0A;
    machine.state.ppu.scanline = 0;
    machine.state.ppu.dot = 1;
    machine.state.ppu.v = 0;
    machine.state.ppu.t = 0;
    machine.state.ppu.background_pattern_shift_low = 0x8000;
    machine.clock_ppu_dots(1);
    assert_eq!(machine.frame_buffer().pixel(0, 0), Some(0x21));

    machine.state.ppu.mask = 0x1E;
    machine.state.ppu.scanline = 1;
    machine.state.ppu.dot = 1;
    machine.state.ppu.status = 0;
    machine.state.ppu.oam[0..4].copy_from_slice(&[0, 1, 0, 0]);
    // Sprite pixels are driven by the list latched during the preceding
    // scanline's tile-load phase, rather than by primary OAM directly.
    machine.state.ppu.sprite_render_oam[0..4].copy_from_slice(&[0, 1, 0, 0]);
    machine.state.ppu.sprite_render_count = 1;
    machine.state.ppu.sprite_render_zero_visible = true;
    machine.write_ppu(0x3F11, 0x2A);
    machine.state.ppu.background_pattern_shift_low = 0x8000;
    machine.clock_ppu_dots(1);
    assert_ne!(machine.state.ppu.status & 0x40, 0);
    assert_eq!(machine.frame_buffer().pixel(0, 1), Some(0x2A));
}

#[test]
fn ppu_data_bus_bits_decay_independently() {
    let mut machine = synthetic_chr_ram_machine();
    machine.state.ppu.open_bus = 0xC0;
    machine.state.ppu.open_bus_decay = [2, 2, 2, 2, 2, 2, 1, 5];
    machine.clock_ppu_dots(1);
    assert_eq!(machine.state.ppu.open_bus, 0x80);
    machine.clock_ppu_dots(4);
    assert_eq!(machine.state.ppu.open_bus, 0);
    assert_eq!(machine.state.ppu.open_bus_decay, [0; 8]);
}

#[test]
fn sprite_zero_hit_does_not_depend_on_video_output() {
    // Sprite 0 covers columns 4-11, left of the point where the next line's
    // sprite evaluation starts, and only its last row is opaque.
    let hit_position = |video: bool| {
        let mut machine = synthetic_chr_ram_machine();
        machine.set_video_output_enabled(video);
        for row in 0..8 {
            machine.write_ppu(row, 0xFF);
            machine.write_ppu(0x0010 + row, if row == 7 { 0xFF } else { 0 });
        }
        machine.state.ppu.oam = [0xFF; 256];
        machine.state.ppu.oam[..4].copy_from_slice(&[20, 1, 0, 4]);
        machine.state.ppu.mask = 0x1E;
        machine.state.ppu.scanline = 0;
        machine.state.ppu.dot = 0;
        while machine.state.ppu.status & 0x40 == 0 && machine.state.ppu.scanline < 240 {
            machine.clock_ppu_dots(1);
        }
        (machine.state.ppu.scanline, machine.state.ppu.dot)
    };
    let (scanline, dot) = hit_position(true);
    assert_eq!(scanline, 28);
    assert!((5..=7).contains(&dot), "dot {dot}");
    assert_eq!(hit_position(false), (scanline, dot));
}

#[test]
fn ppu_sets_sprite_overflow_and_vblank_nmi_edges() {
    let mut machine = synthetic_chr_ram_machine();
    machine.state.ppu.mask = 0x18;
    machine.state.ppu.scanline = 1;
    machine.state.ppu.dot = 0;
    for sprite in 0..9 {
        machine.state.ppu.oam[sprite * 4] = 0;
    }
    machine.clock_ppu_dots(256);
    assert_ne!(machine.state.ppu.status & 0x20, 0);

    machine.reset();
    machine.state.ppu.ctrl = 0x80;
    for _ in 0..241 {
        machine.clock_ppu_dots(341);
    }
    machine.clock_ppu_dots(2);
    assert_ne!(machine.state.ppu.status & 0x80, 0);
    assert!(machine.state.ppu.nmi_pending);
    let status = machine.read_cpu(0x2002);
    assert_ne!(status & 0x80, 0);
    assert_eq!(machine.state.ppu.status & 0x80, 0);
    assert!(!machine.state.ppu.nmi_pending);
}

#[test]
fn ppu_address_write_latch_survives_pre_render_dot() {
    let mut machine = synthetic_chr_ram_machine();

    machine.write_cpu(0x2006, 0x3F);
    machine.state.ppu.scanline = 261;
    machine.state.ppu.dot = 0;
    machine.clock_ppu_dots(2);

    assert!(machine.state.ppu.write_latch);
    machine.write_cpu(0x2006, 0x4E);
    assert_eq!(machine.state.ppu.v, 0x0000);
    machine.clock_ppu_dots(3);
    assert_eq!(machine.state.ppu.v, 0x3F4E);
    assert!(!machine.state.ppu.write_latch);
}

#[test]
fn ppu_2007_increments_both_scroll_axes_while_rendering() {
    let mut machine = synthetic_chr_ram_machine();
    machine.state.ppu.mask = 0x18;
    machine.state.ppu.rendering_enabled = true;
    machine.state.ppu.scanline = 10;
    machine.state.ppu.dot = 100;
    machine.state.ppu.v = 0x73A0;
    machine.state.ppu.ctrl = 0x04;

    machine.write_cpu(0x2007, 0x5A);

    // Coarse X steps by one. Fine Y overflows at coarse Y 29, which clears
    // coarse Y and flips the vertical nametable bit. The +32 mode is unused.
    assert_eq!(machine.state.ppu.v, 0x0801);
}

#[test]
fn rendering_oam_data_reads_copy_bus_without_primary_attribute_mask() {
    let mut machine = synthetic_chr_ram_machine();
    machine.state.ppu.scanline = 1;
    machine.state.ppu.dot = 100;
    machine.state.ppu.rendering_enabled = true;
    machine.state.ppu.oam_addr = 2;
    machine.state.ppu.oam_copy_buffer = 0xFF;

    assert_eq!(machine.read_cpu(0x2004), 0xFF);

    machine.state.ppu.rendering_enabled = false;
    machine.state.ppu.oam[2] = 0xFF;
    assert_eq!(machine.read_cpu(0x2004), 0xE3);
}

#[test]
fn controller_reads_preserve_cpu_open_bus_bits() {
    let mut machine = synthetic_chr_ram_machine();
    machine.state.cpu_open_bus = 0x40;
    machine.set_controller_buttons(0, 0);

    assert_eq!(machine.read_cpu(0x4016), 0x40);
    machine.state.cpu_open_bus = 0x4C;
    assert_eq!(machine.read_cpu(0x4017), 0x4C);
}

#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
#[ignore = "needs NES_SMB1_ROM"]
fn jit_headless_smb1_frames_match_the_interpreter_with_smb1() {
    let rom_path = rom_paths::smb1();
    if !rom_path.exists() {
        return;
    }
    let mut interpreter = NesMachine::from_file(&rom_path).expect("SMB1 loads");
    let mut jit = interpreter.clone();
    jit.set_execution_engine(ExecutionEngine::Jit)
        .expect("JIT is available");
    interpreter.reset();
    jit.reset();
    interpreter.set_video_output_enabled(false);
    jit.set_video_output_enabled(false);

    // Frame 200 onward is past the title screen's first attract-mode demo, so
    // the window covers blank, rendering, scrolling, and sprite-zero frames.
    for frame in 1..=260 {
        let input = FrameInput::new(if frame == 150 { 0x10 } else { 0 }, 0);
        interpreter
            .run_frame(input, 2_000_000)
            .expect("interpreter frame");
        jit.run_frame(input, 2_000_000).expect("JIT frame");
        jit.set_execution_engine(ExecutionEngine::Interpreter)
            .expect("interpreter is available");
        assert_eq!(jit, interpreter, "machine mismatch after frame {frame}");
        jit.set_execution_engine(ExecutionEngine::Jit)
            .expect("JIT is available");
    }
}

/// Build an NROM machine that runs `program` from `$8000`.
fn program_machine(program: &[u8]) -> NesMachine {
    let mut bytes = vec![0xEA_u8; 16 + 32 * 1024];
    bytes[0..16].copy_from_slice(b"NES\x1A\x02\0\0\0\0\0\0\0\0\0\0\0");
    bytes[16..16 + program.len()].copy_from_slice(program);
    bytes[16 + 0x7FFC] = 0x00;
    bytes[16 + 0x7FFD] = 0x80;
    // IRQs return at once.
    bytes[16 + 0x7FFE] = 0x40;
    bytes[16 + 0x7FFF] = 0x80;
    bytes[16 + 0x40] = 0x40;
    let mut machine = NesMachine::new(Cartridge::from_bytes(&bytes).expect("synthetic cartridge"))
        .expect("NROM machine");
    machine.reset();
    machine
}

fn step_cycles(machine: &mut NesMachine) -> u64 {
    let before = machine.state.timing.cpu_cycles;
    machine.step_instruction();
    machine.state.timing.cpu_cycles - before
}

#[test]
fn sprite_dma_costs_513_or_514_cycles_by_alignment() {
    // LDA #2; [NOP $00;] STA $4014; NOP. The three-cycle NOP flips alignment.
    let mut costs = Vec::new();
    for program in [
        &[0xA9, 0x02, 0x8D, 0x14, 0x40, 0xEA][..],
        &[0xA9, 0x02, 0x04, 0x00, 0x8D, 0x14, 0x40, 0xEA][..],
    ] {
        let mut machine = program_machine(program);
        for index in 0..256_usize {
            machine.state.ram[0x200 + index] = index.to_le_bytes()[0];
        }
        while machine.peek_cpu(machine.state.cpu.pc) != 0x8D {
            machine.step_instruction();
        }
        assert_eq!(step_cycles(&mut machine), 4, "the store itself is not held");
        costs.push(step_cycles(&mut machine) - 2);
        for (index, &byte) in machine.state.ppu.oam.iter().enumerate() {
            // Attribute bytes have no bits 2 to 4.
            let stored = if index % 4 == 2 { 0xE3 } else { 0xFF };
            assert_eq!(byte, index.to_le_bytes()[0] & stored);
        }
    }
    costs.sort_unstable();
    assert_eq!(costs, [513, 514]);
}

#[test]
fn sample_dma_costs_three_or_four_cycles() {
    // Start a one-byte sample, then count what the following NOPs lose.
    let mut costs = Vec::new();
    for program in [
        &[0xA9, 0x10, 0x8D, 0x15, 0x40][..],
        &[0xA9, 0x10, 0x04, 0x00, 0x8D, 0x15, 0x40][..],
    ] {
        let mut machine = program_machine(program);
        while machine.peek_cpu(machine.state.cpu.pc) != 0x8D {
            machine.step_instruction();
        }
        machine.step_instruction();
        let total: u64 = (0..6).map(|_| step_cycles(&mut machine)).sum();
        costs.push(total - 12);
        assert!(!machine.state.apu.dmc.sample_buffer_empty);
    }
    for cost in costs {
        assert!((3..=4).contains(&cost), "sample DMA took {cost} cycles");
    }
}

#[test]
fn apu_events_do_not_depend_on_deferral() {
    // Frame IRQs and sample DMA must land on the same cycle whether the APU
    // runs cycle by cycle (observed frames) or in batches (plain frames).
    let program = [
        0x58, // CLI
        0xA9, 0x00, 0x8D, 0x17, 0x40, // LDA #0; STA $4017
        0xA9, 0x8F, 0x8D, 0x10, 0x40, // LDA #$8F; STA $4010
        0xA9, 0x01, 0x8D, 0x13, 0x40, // LDA #1; STA $4013
        0xA9, 0x10, 0x8D, 0x15, 0x40, // loop: LDA #$10; STA $4015
        0xAD, 0x15, 0x40, // LDA $4015
        0xE6, 0x10, // INC $10
        0xD0, 0xFC, // BNE *-2
        0x4C, 0x10, 0x80, // JMP loop
    ];
    let mut plain = program_machine(&program);
    let mut observed = plain.clone();
    for frame in 0..30 {
        plain
            .run_frame(FrameInput::new(0, 0), 1_000_000)
            .expect("plain frame");
        observed
            .run_frame_with_observer(FrameInput::new(0, 0), 1_000_000, |_, _| {})
            .expect("observed frame");
        assert_eq!(plain.state, observed.state, "frame {frame}");
    }
}
