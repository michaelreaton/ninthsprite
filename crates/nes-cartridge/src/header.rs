//! iNES 1.0 and NES 2.0 cartridge header parsing and validation.

use crate::error::CartridgeError;

/// Standard magic signature for iNES files (`NES\x1A`).
pub const INES_MAGIC: [u8; 4] = [0x4E, 0x45, 0x53, 0x1A];

/// Size of the standard iNES header in bytes.
pub const HEADER_SIZE: usize = 16;

/// 16 KiB unit size for PRG ROM allocation in iNES.
pub const PRG_ROM_UNIT_SIZE: usize = 16 * 1024;

/// 8 KiB unit size for CHR ROM allocation in iNES.
pub const CHR_ROM_UNIT_SIZE: usize = 8 * 1024;

/// 512-byte trainer size when trainer flag is set.
pub const TRAINER_SIZE: usize = 512;

/// Video timing region declared by an iNES/NES 2.0 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TvSystem {
    /// NTSC-compatible timing.
    Ntsc,
    /// PAL-compatible timing.
    Pal,
    /// Header does not distinguish a single region.
    DualCompatible,
}

/// Nametable mirroring mode configured by the cartridge hardware or solder pads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mirroring {
    /// Horizontal mirroring (vertical arrangement / CIRAM A10 = PPU A11).
    Horizontal,
    /// Vertical mirroring (horizontal arrangement / CIRAM A10 = PPU A10).
    Vertical,
    /// Hardwired four-screen VRAM.
    FourScreen,
    /// Single-screen mirroring using the lower bank ($2000).
    SingleScreenLower,
    /// Single-screen mirroring using the upper bank ($2400).
    SingleScreenUpper,
}

/// Parsed metadata from the 16-byte iNES cartridge header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct INesHeader {
    /// PRG ROM size in bytes.
    pub prg_rom_size: usize,
    /// CHR ROM size in bytes (0 indicates cartridge provides CHR-RAM).
    pub chr_rom_size: usize,
    /// Volatile PRG RAM size in bytes.
    pub prg_ram_size: usize,
    /// Non-volatile PRG RAM size in bytes.
    pub prg_nvram_size: usize,
    /// Volatile CHR RAM size in bytes.
    pub chr_ram_size: usize,
    /// Non-volatile CHR RAM size in bytes.
    pub chr_nvram_size: usize,
    /// Assigned mapper number (e.g., 0 for NROM).
    pub mapper: u16,
    /// Mapper submapper number from NES 2.0 headers.
    pub submapper: u8,
    /// Initial hardware mirroring mode.
    pub mirroring: Mirroring,
    /// True if battery-backed PRG RAM is present at $6000-$7FFF.
    pub has_battery: bool,
    /// True if a 512-byte trainer precedes PRG-ROM data.
    pub has_trainer: bool,
    /// True if header follows the NES 2.0 specification.
    pub is_nes_2_0: bool,
    /// Declared timing region.
    pub tv_system: TvSystem,
}

impl INesHeader {
    /// Parse an iNES header from a 16-byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CartridgeError> {
        if bytes.len() < HEADER_SIZE {
            return Err(CartridgeError::TruncatedHeader);
        }

        let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != INES_MAGIC {
            return Err(CartridgeError::InvalidMagic(magic));
        }

        let flags6 = bytes[6];
        let flags7 = bytes[7];

        let has_trainer = (flags6 & 0x04) != 0;
        let has_battery = (flags6 & 0x02) != 0;

        let mirroring = if (flags6 & 0x08) != 0 {
            Mirroring::FourScreen
        } else if (flags6 & 0x01) != 0 {
            Mirroring::Vertical
        } else {
            Mirroring::Horizontal
        };

        let is_nes_2_0 = (flags7 & 0x0C) == 0x08;

        let sizes = decode_sizes(bytes, flags6, flags7, is_nes_2_0)?;

        if sizes.prg_rom == 0 {
            return Err(CartridgeError::InvalidPrgRomSize(0));
        }

        Ok(Self {
            prg_rom_size: sizes.prg_rom,
            chr_rom_size: sizes.chr_rom,
            prg_ram_size: sizes.prg_ram,
            prg_nvram_size: sizes.prg_nvram,
            chr_ram_size: sizes.chr_ram,
            chr_nvram_size: sizes.chr_nvram,
            mapper: sizes.mapper,
            submapper: sizes.submapper,
            mirroring,
            has_battery,
            has_trainer,
            is_nes_2_0,
            tv_system: sizes.tv_system,
        })
    }

    /// Calculate total expected file size in bytes based on header declarations.
    #[must_use]
    pub fn expected_file_size(&self) -> usize {
        HEADER_SIZE
            + if self.has_trainer { TRAINER_SIZE } else { 0 }
            + self.prg_rom_size
            + self.chr_rom_size
    }
}

#[derive(Debug, Clone, Copy)]
struct DecodedSizes {
    prg_rom: usize,
    chr_rom: usize,
    prg_ram: usize,
    prg_nvram: usize,
    chr_ram: usize,
    chr_nvram: usize,
    mapper: u16,
    submapper: u8,
    tv_system: TvSystem,
}

fn decode_sizes(
    bytes: &[u8],
    flags6: u8,
    flags7: u8,
    is_nes_2_0: bool,
) -> Result<DecodedSizes, CartridgeError> {
    if is_nes_2_0 {
        decode_nes2_sizes(bytes, flags6, flags7)
    } else {
        decode_ines1_sizes(bytes, flags6, flags7)
    }
}

fn decode_nes2_sizes(bytes: &[u8], flags6: u8, flags7: u8) -> Result<DecodedSizes, CartridgeError> {
    let prg_rom_bytes =
        decode_nes2_rom_size(usize::from(bytes[4]), usize::from(bytes[9] & 0x0F), "PRG")?;
    let chr_rom_bytes =
        decode_nes2_rom_size(usize::from(bytes[5]), usize::from(bytes[9] >> 4), "CHR")?;
    let mapper =
        u16::from(flags6 >> 4) | u16::from(flags7 & 0xF0) | (u16::from(bytes[8] & 0x0F) << 8);
    let prg_working_ram = decode_nes2_ram_size(bytes[10] & 0x0F);
    let prg_nvram = decode_nes2_ram_size(bytes[10] >> 4);
    let chr_working_ram = if chr_rom_bytes == 0 {
        decode_nes2_ram_size(bytes[11] & 0x0F)
    } else {
        0
    };
    let chr_nvram = if chr_rom_bytes == 0 {
        decode_nes2_ram_size(bytes[11] >> 4)
    } else {
        0
    };
    let tv_system = match bytes[12] & 0x03 {
        0 => TvSystem::Ntsc,
        1 => TvSystem::Pal,
        _ => TvSystem::DualCompatible,
    };
    Ok(DecodedSizes {
        prg_rom: prg_rom_bytes,
        chr_rom: chr_rom_bytes,
        prg_ram: prg_working_ram,
        prg_nvram,
        chr_ram: chr_working_ram,
        chr_nvram,
        mapper,
        submapper: bytes[8] >> 4,
        tv_system,
    })
}

fn decode_ines1_sizes(
    bytes: &[u8],
    flags6: u8,
    flags7: u8,
) -> Result<DecodedSizes, CartridgeError> {
    let prg_rom_bytes = usize::from(bytes[4])
        .checked_mul(PRG_ROM_UNIT_SIZE)
        .ok_or_else(|| CartridgeError::CorruptedData("PRG ROM size overflow".into()))?;
    let chr_rom_bytes = usize::from(bytes[5])
        .checked_mul(CHR_ROM_UNIT_SIZE)
        .ok_or_else(|| CartridgeError::CorruptedData("CHR ROM size overflow".into()))?;
    let prg_working_ram = if bytes[8] == 0 {
        8 * 1024
    } else {
        usize::from(bytes[8]) * 8 * 1024
    };
    Ok(DecodedSizes {
        prg_rom: prg_rom_bytes,
        chr_rom: chr_rom_bytes,
        prg_ram: prg_working_ram,
        prg_nvram: 0,
        chr_ram: if chr_rom_bytes == 0 { 8 * 1024 } else { 0 },
        chr_nvram: 0,
        mapper: u16::from(flags6 >> 4) | u16::from(flags7 & 0xF0),
        submapper: 0,
        tv_system: if bytes[9] & 0x01 == 0 {
            TvSystem::Ntsc
        } else {
            TvSystem::Pal
        },
    })
}

fn decode_nes2_rom_size(
    low_byte: usize,
    high_nibble: usize,
    name: &str,
) -> Result<usize, CartridgeError> {
    if high_nibble != 0x0F {
        return low_byte
            .checked_add(high_nibble << 8)
            .and_then(|units| {
                units.checked_mul(if name == "PRG" {
                    PRG_ROM_UNIT_SIZE
                } else {
                    CHR_ROM_UNIT_SIZE
                })
            })
            .ok_or_else(|| CartridgeError::CorruptedData(format!("{name} ROM size overflow")));
    }

    let exponent = low_byte >> 2;
    let multiplier = low_byte & 0x03;
    if exponent >= usize::BITS as usize {
        return Err(CartridgeError::CorruptedData(format!(
            "{name} ROM exponent is too large"
        )));
    }
    (1usize << exponent)
        .checked_mul(multiplier * 2 + 1)
        .ok_or_else(|| CartridgeError::CorruptedData(format!("{name} ROM size overflow")))
}

fn decode_nes2_ram_size(nibble: u8) -> usize {
    if nibble == 0 {
        0
    } else {
        64usize << usize::from(nibble)
    }
}
