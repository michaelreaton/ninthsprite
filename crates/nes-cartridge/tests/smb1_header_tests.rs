//! Unit and integration tests verifying SMB1 ROM header facts without embedding or modifying ROM files.

use std::fs;

use nes_cartridge::{Cartridge, INesHeader, Mirroring};

#[test]
fn test_smb1_header_facts_from_synthetic_bytes() {
    // Exact 16-byte iNES header for Super Mario Bros. (World)
    // Magic: NES\x1A (4 bytes)
    // PRG units: 2 (32 KiB)
    // CHR units: 1 (8 KiB)
    // Flags 6: 0x01 (Vertical mirroring, Mapper 0 lower nibble = 0)
    // Flags 7: 0x08 (NES 2.0 identifier bit set in standard dump, Mapper 0 upper nibble = 0)
    let raw_header: [u8; 16] = [
        0x4E, 0x45, 0x53, 0x1A, // Magic "NES\x1A"
        0x02, // 2 x 16 KiB = 32 KiB PRG ROM
        0x01, // 1 x 8 KiB = 8 KiB CHR ROM
        0x01, // Vertical mirroring, no battery, no trainer, mapper 0 low
        0x08, // Mapper 0 high
        0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x01, // Padding / format metadata
    ];

    let header = INesHeader::from_bytes(&raw_header).expect("valid header parse");

    assert_eq!(
        header.prg_rom_size,
        32 * 1024,
        "SMB1 must have 32 KiB PRG ROM"
    );
    assert_eq!(
        header.chr_rom_size,
        8 * 1024,
        "SMB1 must have 8 KiB CHR ROM"
    );
    assert_eq!(header.mapper, 0, "SMB1 must use Mapper 0 (NROM)");
    assert_eq!(
        header.mirroring,
        Mirroring::Vertical,
        "SMB1 must use Vertical mirroring"
    );
    assert!(!header.has_battery, "SMB1 has no battery-backed RAM");
    assert!(!header.has_trainer, "SMB1 has no 512-byte trainer");
    assert_eq!(header.expected_file_size(), 16 + 32768 + 8192);
}

#[test]
#[ignore = "needs NES_SMB1_ROM"]
fn local_smb1_rom_facts_with_smb1() {
    let rom_path = rom_paths::smb1();
    let bytes = fs::read(&rom_path).expect("read local ROM file without modifying");

    // 1. Assert total file size matches (16-byte header + 32 KiB PRG + 8 KiB CHR = 40976 bytes)
    assert_eq!(
        bytes.len(),
        40976,
        "SMB1 file size must be exactly 40976 bytes"
    );

    // 2. Assert SHA-256 fingerprint matches verified cartridge dump
    let sha256 = Cartridge::compute_sha256(&bytes);
    assert_eq!(
        sha256, "0b3d9e1f01ed1668205bab34d6c82b0e281456e137352e4f36a9b2cfa3b66dea",
        "SMB1 SHA-256 mismatch"
    );

    // 3. Assert header parsing
    let header = INesHeader::from_bytes(&bytes).expect("parse header from file bytes");
    assert_eq!(header.prg_rom_size, 32768);
    assert_eq!(header.chr_rom_size, 8192);
    assert_eq!(header.mapper, 0);
    assert_eq!(header.mirroring, Mirroring::Vertical);
    assert!(!header.has_battery);
    assert!(!header.has_trainer);

    // 4. Assert full cartridge object loading
    let cart = Cartridge::from_bytes(&bytes).expect("parse Cartridge from file bytes");
    assert_eq!(cart.prg_rom.len(), 32768);
    assert_eq!(cart.chr_rom.len(), 8192);
    assert!(cart.trainer.is_none());
}
