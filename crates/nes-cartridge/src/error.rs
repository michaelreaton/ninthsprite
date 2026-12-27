//! Error types for cartridge parsing and mapper operations.

use std::fmt;
use std::io;

/// Errors that can occur when parsing or loading an NES cartridge image.
#[derive(Debug)]
pub enum CartridgeError {
    /// File header does not start with the standard iNES magic bytes (`NES\x1A`).
    InvalidMagic([u8; 4]),
    /// File is smaller than the minimum 16-byte iNES header.
    TruncatedHeader,
    /// Total file size does not match the header's declared PRG/CHR/trainer dimensions.
    UnexpectedFileSize {
        /// Expected byte length computed from header.
        expected: usize,
        /// Actual byte length received.
        actual: usize,
    },
    /// PRG ROM unit count is invalid or unsupported.
    InvalidPrgRomSize(usize),
    /// CHR ROM unit count is invalid or unsupported.
    InvalidChrRomSize(usize),
    /// Cartridge requests an unsupported mapper id.
    UnsupportedMapper(u16),
    /// A UNIF container names a board that this compact core does not know.
    UnsupportedUnifBoard(String),
    /// An I/O error occurred while reading the cartridge data.
    Io(io::Error),
    /// General corrupt data encountered during parsing.
    CorruptedData(String),
}

impl fmt::Display for CartridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic(magic) => {
                write!(
                    f,
                    "invalid iNES magic bytes: {:02X} {:02X} {:02X} {:02X} (expected 'NES\\x1A')",
                    magic[0], magic[1], magic[2], magic[3]
                )
            }
            Self::TruncatedHeader => write!(f, "truncated header: expected at least 16 bytes"),
            Self::UnexpectedFileSize { expected, actual } => {
                write!(
                    f,
                    "unexpected file size: header expects {expected} bytes, but file has {actual} bytes"
                )
            }
            Self::InvalidPrgRomSize(size) => write!(f, "invalid PRG ROM size: {size} bytes"),
            Self::InvalidChrRomSize(size) => write!(f, "invalid CHR ROM size: {size} bytes"),
            Self::UnsupportedMapper(mapper) => {
                write!(f, "unsupported mapper number: {mapper}")
            }
            Self::UnsupportedUnifBoard(board) => {
                write!(f, "unsupported UNIF board: {board}")
            }
            Self::Io(err) => write!(f, "cartridge I/O error: {err}"),
            Self::CorruptedData(msg) => write!(f, "corrupted cartridge data: {msg}"),
        }
    }
}

impl std::error::Error for CartridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for CartridgeError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}
