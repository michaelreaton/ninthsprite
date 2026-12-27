//! Cartridge container and data parsing.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::CartridgeError;
use crate::header::{INesHeader, Mirroring, TvSystem, HEADER_SIZE, TRAINER_SIZE};

/// Standard UNIF container magic (`UNIF`).
pub const UNIF_MAGIC: [u8; 4] = *b"UNIF";

/// Loaded NES cartridge containing parsed header and raw PRG/CHR ROM images.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cartridge {
    /// Parsed iNES header metadata.
    pub header: INesHeader,
    /// Immutable PRG ROM code and data bytes.
    pub prg_rom: Vec<u8>,
    /// CHR ROM pattern data (or empty if board uses CHR-RAM).
    pub chr_rom: Vec<u8>,
    /// Optional 512-byte trainer payload.
    pub trainer: Option<Vec<u8>>,
}

impl Cartridge {
    /// Parse a complete cartridge from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CartridgeError> {
        if bytes.starts_with(&UNIF_MAGIC) {
            return Self::from_unif_bytes(bytes);
        }
        let header = INesHeader::from_bytes(bytes)?;
        let expected_size = header.expected_file_size();

        if bytes.len() < expected_size {
            return Err(CartridgeError::UnexpectedFileSize {
                expected: expected_size,
                actual: bytes.len(),
            });
        }

        let mut offset = HEADER_SIZE;

        let trainer = if header.has_trainer {
            let t = bytes[offset..offset + TRAINER_SIZE].to_vec();
            offset += TRAINER_SIZE;
            Some(t)
        } else {
            None
        };

        let prg_rom = bytes[offset..offset + header.prg_rom_size].to_vec();
        offset += header.prg_rom_size;

        let chr_rom = if header.chr_rom_size > 0 {
            bytes[offset..offset + header.chr_rom_size].to_vec()
        } else {
            Vec::new()
        };

        Ok(Self {
            header,
            prg_rom,
            chr_rom,
            trainer,
        })
    }

    // Keep the container parser as one bounded state machine so malformed
    // chunk handling and the normalized header stay reviewable together.
    #[allow(clippy::too_many_lines)]
    fn from_unif_bytes(bytes: &[u8]) -> Result<Self, CartridgeError> {
        if bytes.len() < 32 {
            return Err(CartridgeError::CorruptedData(
                "UNIF container is shorter than its 32-byte header".to_string(),
            ));
        }

        let mut offset = 32;
        let mut board = None;
        let mut mirroring = Mirroring::Horizontal;
        let mut has_battery = false;
        let mut tv_system = TvSystem::Ntsc;
        let mut prg_chunks: Vec<Vec<u8>> = (0..16).map(|_| Vec::new()).collect();
        let mut chr_chunks: Vec<Vec<u8>> = (0..16).map(|_| Vec::new()).collect();

        while offset < bytes.len() {
            if bytes.len() - offset < 8 {
                return Err(CartridgeError::CorruptedData(
                    "UNIF chunk header is truncated".to_string(),
                ));
            }
            let four_cc = &bytes[offset..offset + 4];
            offset += 4;
            let length = u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            offset += 4;
            let end = offset.checked_add(length).ok_or_else(|| {
                CartridgeError::CorruptedData("UNIF chunk length overflow".to_string())
            })?;
            if end > bytes.len() {
                return Err(CartridgeError::CorruptedData(
                    "UNIF chunk extends past the end of the file".to_string(),
                ));
            }
            let chunk = &bytes[offset..end];
            match four_cc {
                b"MAPR" => {
                    let nul = chunk
                        .iter()
                        .position(|byte| *byte == 0)
                        .unwrap_or(chunk.len());
                    board = Some(String::from_utf8_lossy(&chunk[..nul]).trim().to_string());
                }
                b"MIRR" if !chunk.is_empty() => {
                    mirroring = match chunk[0] {
                        1 => Mirroring::Vertical,
                        2 => Mirroring::SingleScreenLower,
                        3 => Mirroring::SingleScreenUpper,
                        4 => Mirroring::FourScreen,
                        _ => Mirroring::Horizontal,
                    };
                }
                b"BATR" if !chunk.is_empty() => has_battery = chunk[0] != 0,
                b"TVCI" if !chunk.is_empty() => {
                    tv_system = if chunk[0] == 1 {
                        TvSystem::Pal
                    } else {
                        TvSystem::Ntsc
                    };
                }
                id if id.starts_with(b"PRG") => {
                    let index = hex_chunk_index(id[3])?;
                    prg_chunks[index] = chunk.to_vec();
                }
                id if id.starts_with(b"CHR") => {
                    let index = hex_chunk_index(id[3])?;
                    chr_chunks[index] = chunk.to_vec();
                }
                _ => {}
            }
            offset = end;
        }

        let board = board.ok_or_else(|| {
            CartridgeError::CorruptedData("UNIF container has no MAPR chunk".to_string())
        })?;
        let board_name = board
            .strip_prefix("NES-")
            .or_else(|| board.strip_prefix("HVC-"))
            .or_else(|| board.strip_prefix("UNL-"))
            .unwrap_or(&board);
        let mapper = if matches!(board_name, "NROM-128" | "NROM-256") {
            0
        } else if matches!(board_name, "TLROM" | "HKROM") {
            4
        } else {
            return Err(CartridgeError::UnsupportedUnifBoard(board));
        };

        let prg_rom = prg_chunks.into_iter().flatten().collect::<Vec<_>>();
        let chr_rom = chr_chunks.into_iter().flatten().collect::<Vec<_>>();
        if prg_rom.is_empty() {
            return Err(CartridgeError::CorruptedData(
                "UNIF container has no PRG chunks".to_string(),
            ));
        }
        let header = INesHeader {
            prg_rom_size: prg_rom.len(),
            chr_rom_size: chr_rom.len(),
            prg_ram_size: 8 * 1024,
            prg_nvram_size: 0,
            chr_ram_size: if chr_rom.is_empty() { 8 * 1024 } else { 0 },
            chr_nvram_size: 0,
            mapper,
            submapper: 0,
            mirroring,
            has_battery,
            has_trainer: false,
            is_nes_2_0: false,
            tv_system,
        };
        Ok(Self {
            header,
            prg_rom,
            chr_rom,
            trainer: None,
        })
    }

    /// Load and parse an iNES cartridge from a local filesystem path.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, CartridgeError> {
        let mut file = File::open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    /// Compute standard SHA-256 digest of the entire raw cartridge file.
    #[must_use]
    pub fn compute_sha256(bytes: &[u8]) -> String {
        crate::sha256::sha256_hex(bytes)
    }
}

fn hex_chunk_index(value: u8) -> Result<usize, CartridgeError> {
    match value {
        b'0'..=b'9' => Ok(usize::from(value - b'0')),
        b'A'..=b'F' => Ok(usize::from(value - b'A' + 10)),
        b'a'..=b'f' => Ok(usize::from(value - b'a' + 10)),
        _ => Err(CartridgeError::CorruptedData(format!(
            "invalid UNIF ROM chunk suffix: 0x{value:02X}"
        ))),
    }
}
