//! `nes-cartridge`
//!
//! Cartridge parsing, iNES 1.0/NES 2.0 header decoding, ROM extraction, and mapper contracts.

pub mod cartridge;
pub mod error;
pub mod fds;
pub mod header;
pub mod mapper;
pub mod sha256;

pub use cartridge::{Cartridge, UNIF_MAGIC};
pub use error::CartridgeError;
pub use fds::{
    FdsBlock, FdsDiskInfo, FdsError, FdsFileHeader, FdsFileRef, FdsHeader, FdsImage, FdsSide,
    FDS_DISK_INFO_BLOCK_SIZE, FDS_FILE_COUNT_BLOCK_SIZE, FDS_FILE_HEADER_BLOCK_SIZE,
    FDS_HEADER_SIZE, FDS_MAGIC, FDS_SIDE_SIZE,
};
pub use header::{
    INesHeader, Mirroring, TvSystem, CHR_ROM_UNIT_SIZE, HEADER_SIZE, INES_MAGIC, PRG_ROM_UNIT_SIZE,
    TRAINER_SIZE,
};
pub use mapper::{
    mapper40_prg_index, mmc1_prg_index, Mapper, Mapper0, MapperProfile, MapperState, MapperType,
};
