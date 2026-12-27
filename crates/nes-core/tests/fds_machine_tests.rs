//! Deterministic FDS research-machine execution tests.

use nes_core::{FdsAddressRegion, FdsEntryState, FdsMachine, FdsMachineError, FdsPpuReadEvidence};

#[test]
fn executes_code_from_writable_fds_prg_ram() {
    let mut bios = [0_u8; 0x2000];
    bios[0x1FFC] = 0x00;
    bios[0x1FFD] = 0x60;
    let mut machine = FdsMachine::new(bios);
    machine
        .load_program(0x6000, &[0xA9, 0x42, 0x85, 0x10, 0xEA])
        .expect("program fits FDS PRG-RAM");
    machine.reset();
    assert_eq!(machine.cpu.pc, 0x6000);

    machine.step_instruction();
    machine.step_instruction();

    assert_eq!(machine.ram[0x10], 0x42);
    assert_eq!(
        FdsAddressRegion::from_address(0x6000),
        FdsAddressRegion::PrgRam
    );
    assert_eq!(
        FdsAddressRegion::from_address(0xE000),
        FdsAddressRegion::Bios
    );
    assert!(machine.timing.cpu_cycles >= 7);
}

#[test]
fn diagnostic_step_separates_instruction_state_from_nmi_service() {
    let mut bios = [0_u8; 0x2000];
    bios[0] = 0xEA; // NOP at $E000.
    bios[0x1FFA..0x1FFC].copy_from_slice(&0xE100_u16.to_le_bytes());
    let mut machine = FdsMachine::new(bios);
    machine.cpu.pc = 0xE000;
    machine.nmi_pending = true;

    let result = machine.step_instruction_with_diagnostics();

    assert_eq!(result.step.pc_after, 0xE001);
    assert_eq!(result.cpu_after_instruction.pc, 0xE001);
    assert_eq!(machine.cpu.pc, 0xE100);
    assert!(result.instruction_access_count > 0);
    assert!(machine.last_accesses.len() > result.instruction_access_count);
}

#[test]
fn records_oam_read_with_mirror_and_alignment_context() {
    let mut machine = FdsMachine::new([0; 0x2000]);
    machine
        .load_program(0x6000, &[0xAD, 0x64, 0x20])
        .expect("program fits FDS PRG-RAM");
    machine.ppu.oam[4] = 0x9C;
    let mut entry = FdsEntryState::at(0x6000);
    entry.oam_addr = 4;
    machine.set_entry_state(entry);

    machine.step_instruction();

    let evidence = machine
        .last_ppu_reads
        .first()
        .copied()
        .expect("OAM read evidence");
    assert_eq!(
        evidence,
        FdsPpuReadEvidence {
            address: 0x2064,
            frame: 0,
            scanline: 0,
            dot: 12,
            cpu_cycles: 4,
            oam_address: 4,
            raw_value: 0x9C,
            returned_value: 0x9C,
            ppu_open_bus: 0x9C,
        }
    );
}

#[test]
fn rejects_program_outside_writable_fds_ram() {
    let mut machine = FdsMachine::new([0; 0x2000]);
    let error = machine
        .load_program(0xE000, &[0xEA])
        .expect_err("BIOS is not writable");
    assert!(matches!(
        error,
        FdsMachineError::FileOutsideMemory {
            address: 0xE000,
            size: 1,
            file_type: 0
        }
    ));
}

#[test]
#[ignore = "needs NES_SMB1_FDS"]
fn the_drive_delivers_the_disk_header_bytes_with_smb1() {
    // The smallest honest proof that disk I/O works: turn the motor on and
    // read $4031 until the drive has handed over enough bytes to spell the
    // verification string every FDS disk starts with. If the stream, the
    // timing accumulator and the status handshake are wrong, this cannot pass.
    // Anchor the tracked fixture to the crate so the test is independent of
    // the caller's working directory.
    let image = std::fs::read(rom_paths::smb1_fds()).expect("disk image");
    let mut machine = nes_core::fds::FdsMachine::new([0; 0x2000]);
    machine.insert_disk(&image);

    // Master I/O first, as the BIOS does: with $4023 clear the drive and its
    // timer are off, so nothing turns.
    machine.drive.write_register_for_test(0x4023, 0x01);
    // Motor on, transfer out of reset, read mode, and bit 6 set: that bit is
    // the read/write start gate, and without it the head does not turn.
    machine.drive.write_register_for_test(0x4025, 0x45);

    let mut seen = Vec::new();
    for _ in 0..4_000 {
        if machine.drive.tick(nes_core::fds::FDS_CYCLES_PER_BYTE) {
            // No IRQ is enabled here; ticking only advances the head.
        }
        if machine.drive.byte_ready_for_test() {
            seen.push(machine.drive.read_data_for_test());
        }
        if seen.len() >= 64 {
            break;
        }
    }
    let text: Vec<u8> = seen.iter().copied().filter(u8::is_ascii_graphic).collect();
    let text = String::from_utf8_lossy(&text);
    assert!(
        text.contains("NINTENDO-HVC"),
        "the drive did not deliver the disk's verification string; saw {text:?}"
    );
}

#[test]
fn drive_reports_raw_source_for_data_and_none_for_inserted_crc() {
    let mut drive = nes_core::fds::FdsDrive::default();
    drive.insert(&[0x01]);
    drive.write_register_for_test(0x4023, 0x01);
    drive.write_register_for_test(0x4025, 0x45);

    drive.tick(nes_core::fds::FDS_CYCLES_PER_BYTE);
    assert!(drive.byte_ready_for_test());
    assert_eq!(drive.read_data_for_test(), 0x01);
    assert_eq!(drive.last_read_source_for_diagnostics(), Some((0, Some(0))));

    drive.tick(nes_core::fds::FDS_CYCLES_PER_BYTE);
    assert!(drive.byte_ready_for_test());
    assert_eq!(drive.read_data_for_test(), 0x00);
    assert_eq!(
        drive.last_read_source_for_diagnostics(),
        Some((1, None)),
        "CRC bytes must not be attributed to a raw image offset"
    );
}

#[test]
fn drive_reports_container_offset_for_a_headered_side() {
    let mut drive = nes_core::fds::FdsDrive::default();
    drive.insert_with_raw_base(&[0x01], 16);
    drive.write_register_for_test(0x4023, 0x01);
    drive.write_register_for_test(0x4025, 0x45);

    drive.tick(nes_core::fds::FDS_CYCLES_PER_BYTE);
    assert!(drive.byte_ready_for_test());
    assert_eq!(drive.read_data_for_test(), 0x01);
    assert_eq!(
        drive.last_read_source_for_diagnostics(),
        Some((0, Some(16))),
        "headered-side reads must retain offsets in the containing image"
    );
}

/// The disk boots: the BIOS loads both program files byte-for-byte and then
/// hands control to the game's own code.
///
/// This is a regression test for a `$2007` read that never advanced the VRAM
/// address. The BIOS verifies the copyright nametable it loads into VRAM by
/// reading it back, and a read that does not advance returned the same blank
/// tile every time. That failed on the first real tile, so the BIOS wiped the
/// 32 KiB it had just loaded correctly and retried until it gave up. Nothing
/// about the disk path was wrong, which is why the fault was worth locking down
/// here rather than in the drive.
#[test]
#[ignore = "needs NES_SMB1_FDS, NES_FDS_BIOS"]
fn the_bios_loads_the_disk_and_starts_the_game_with_smb1() {
    let image = std::fs::read(rom_paths::smb1_fds()).expect("disk image");
    let bios_bytes = std::fs::read(rom_paths::fds_bios()).expect("BIOS image");

    let mut bios = [0_u8; 0x2000];
    let take = bios_bytes.len().min(0x2000);
    bios[..take].copy_from_slice(&bios_bytes[..take]);
    let mut machine = FdsMachine::new(bios);
    machine.insert_disk(&image);
    machine.cpu.pc = u16::from(bios[0x1FFC]) | (u16::from(bios[0x1FFD]) << 8);

    // The BIOS hands over at 6,417,371 instructions; stop as soon as it does.
    let mut ran_game_code = false;
    for _ in 0..8_000_000_u32 {
        if (0x6000..=0xDFFF).contains(&machine.cpu.pc) {
            ran_game_code = true;
            break;
        }
        machine.step_instruction();
    }

    // The two 16 KiB program files, at their declared load addresses.
    for (address, payload) in [(0x6000_usize, 0x0214C_usize), (0xA000, 0x0615D)] {
        let base = address - 0x6000;
        let want = &image[payload + 1..payload + 1 + 0x4000];
        let got = &machine.prg_ram[base..base + 0x4000];
        let matched = want.iter().zip(got).filter(|(a, b)| a == b).count();
        assert_eq!(
            matched, 0x4000,
            "the file at ${address:04X} did not survive the boot: {matched} of 16384 bytes match the disk"
        );
    }
    assert!(
        ran_game_code,
        "the BIOS never handed control to the disk's own code"
    );
}

/// Vblank must deliver an NMI once the game enables it in `$2000`.
///
/// SMB1 runs everything from its NMI handler and idles in a `JMP` self-loop
/// meanwhile, so an NMI that is flagged but never taken leaves the game
/// running forever without advancing a frame.
#[test]
fn vblank_delivers_an_nmi_when_the_game_enables_it() {
    let mut bios = [0_u8; 0x2000];
    // Reset vector -> $6000, NMI vector -> $E100.
    bios[0x1FFC] = 0x00;
    bios[0x1FFD] = 0x60;
    bios[0x1FFA] = 0x00;
    bios[0x1FFB] = 0xE1;
    bios[0x0100] = 0xEA; // NOP, so landing there is observable by PC alone.

    let mut machine = FdsMachine::new(bios);
    machine
        // LDA #$80 / STA $2000 / JMP $6005  — enable NMI, then idle.
        .load_program(0x6000, &[0xA9, 0x80, 0x8D, 0x00, 0x20, 0x4C, 0x05, 0x60])
        .expect("program fits FDS PRG-RAM");
    machine.reset();

    let mut reached_handler = false;
    for _ in 0..200_000 {
        machine.step_instruction();
        if (0xE100..0xE110).contains(&machine.cpu.pc) {
            reached_handler = true;
            break;
        }
    }
    assert!(
        reached_handler,
        "vblank never delivered an NMI; the cpu stayed at ${:04X} with ctrl ${:02X}",
        machine.cpu.pc, machine.ppu.ctrl
    );
}

/// The game keeps running long after the BIOS hands over.
///
/// It used to deadlock at about 14 million instructions: the nametable
/// selection gave it four independent screens, so it drew the status bar into
/// one and displayed another, found no opaque background under sprite 0, and
/// waited forever for a sprite 0 hit — in the very routine that would have
/// restored NMI. Nothing downstream could break that cycle, so this asserts
/// the game is still taking vblanks well past where it used to stop.
#[test]
#[ignore = "needs NES_SMB1_FDS, NES_FDS_BIOS"]
fn the_game_keeps_running_past_the_old_deadlock_with_smb1() {
    let image = std::fs::read(rom_paths::smb1_fds()).expect("disk image");
    let bios_bytes = std::fs::read(rom_paths::fds_bios()).expect("BIOS image");
    let mut bios = [0_u8; 0x2000];
    let take = bios_bytes.len().min(0x2000);
    bios[..take].copy_from_slice(&bios_bytes[..take]);
    let mut machine = FdsMachine::new(bios);
    machine.insert_disk(&image);
    machine.cpu.pc = u16::from(bios[0x1FFC]) | (u16::from(bios[0x1FFD]) << 8);

    // The old deadlock began at ~14.05M; count activity strictly after it.
    let mut hits_after = 0_u32;
    let mut last_line = 0_u16;
    let mut vblanks_after = 0_u32;
    for index in 0..18_000_000_u32 {
        let before = machine.ppu.status & 0x40;
        machine.step_instruction();
        if index > 15_000_000 {
            if before == 0 && machine.ppu.status & 0x40 != 0 {
                hits_after += 1;
            }
            if machine.ppu.scanline == 241 && last_line != 241 && machine.ppu.ctrl & 0x80 != 0 {
                vblanks_after += 1;
            }
        }
        last_line = machine.ppu.scanline;
    }
    assert!(
        hits_after > 0 && vblanks_after > 0,
        "the game stalled after the handover: {hits_after} sprite 0 hits and \
         {vblanks_after} NMI-enabled vblanks after 15M instructions"
    );
}

/// Pressing START from the title screen starts the game.
///
/// This is the whole disk path end to end: the BIOS loads both files, hands
/// control to the game, the game runs frames, reads the controller, and enters
/// GameMode at World 1-1 with the player at its starting position. The input
/// must be tapped while the machine is running — pressing a button only after
/// a measurement loop gives the game no edge to see, which is what made input
/// look broken for a long time.
#[test]
#[ignore = "needs NES_SMB1_FDS, NES_FDS_BIOS"]
fn pressing_start_begins_the_game_with_smb1() {
    let image = std::fs::read(rom_paths::smb1_fds()).expect("disk image");
    let bios_bytes = std::fs::read(rom_paths::fds_bios()).expect("BIOS image");
    let mut bios = [0_u8; 0x2000];
    let take = bios_bytes.len().min(0x2000);
    bios[..take].copy_from_slice(&bios_bytes[..take]);
    let mut machine = FdsMachine::new(bios);
    machine.insert_disk(&image);
    machine.cpu.pc = u16::from(bios[0x1FFC]) | (u16::from(bios[0x1FFD]) << 8);

    let mut began = false;
    for index in 0..40_000_000_u32 {
        if index > 7_000_000 && index % 400_000 == 0 {
            let pressed = (index / 400_000) % 2 == 1;
            machine
                .controller
                .set_port1_buttons(if pressed { 1 << 3 } else { 0 }); // START
        }
        machine.step_instruction();
        if machine.ram[0x0770] != 0 {
            began = true;
            break;
        }
    }
    assert!(began, "the game never left the title screen");
    assert_eq!(machine.ram[0x0770], 0x01, "expected GameMode");
}
