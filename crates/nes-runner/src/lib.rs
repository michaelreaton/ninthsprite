//! `nes-runner`
//!
//! Runner library for ROM inspection and headless execution orchestration.

pub mod ace_probe;
pub mod benchmark;
pub mod blargg;
pub mod dmc;
pub mod test_suite;
pub mod vectors;

use std::fs::File;
use std::io::Read;
use std::path::Path;

use nes_cartridge::{Cartridge, INesHeader, Mirroring};

/// Diagnostic summary report from inspecting an NES ROM image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomInspectionReport {
    /// PRG ROM size in bytes.
    pub prg_rom_size: usize,
    /// CHR ROM size in bytes (0 for CHR-RAM).
    pub chr_rom_size: usize,
    /// Mapper ID.
    pub mapper: u16,
    /// Mirroring configuration.
    pub mirroring: Mirroring,
    /// Battery-backed RAM presence.
    pub has_battery: bool,
    /// Trainer presence.
    pub has_trainer: bool,
    /// Total file byte length.
    pub total_file_size: usize,
    /// Full-file SHA-256 hex string.
    pub sha256: String,
}

/// Inspect a ROM file and generate a structured fact report.
pub fn inspect_rom_file<P: AsRef<Path>>(
    path: P,
) -> Result<RomInspectionReport, Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;

    let header = INesHeader::from_bytes(&bytes)?;
    let sha256 = Cartridge::compute_sha256(&bytes);

    Ok(RomInspectionReport {
        prg_rom_size: header.prg_rom_size,
        chr_rom_size: header.chr_rom_size,
        mapper: header.mapper,
        mirroring: header.mirroring,
        has_battery: header.has_battery,
        has_trainer: header.has_trainer,
        total_file_size: bytes.len(),
        sha256,
    })
}
