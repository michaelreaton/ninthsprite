//! Famicom Disk System image parsing and typed disk-side blocks.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::sha256::sha256_hex;

/// FDS container magic (`FDS` followed by DOS end-of-file).
pub const FDS_MAGIC: [u8; 4] = *b"FDS\x1A";
/// Header size for the common headered `.fds` container.
pub const FDS_HEADER_SIZE: usize = 16;
/// Serialized bytes occupied by one headerless FDS disk side.
pub const FDS_SIDE_SIZE: usize = 65_500;
/// Length of the disk-info block without its omitted CRC.
pub const FDS_DISK_INFO_BLOCK_SIZE: usize = 0x38;
/// Length of the file-count block without its omitted CRC.
pub const FDS_FILE_COUNT_BLOCK_SIZE: usize = 0x02;
/// Length of a file-header block without its omitted CRC.
pub const FDS_FILE_HEADER_BLOCK_SIZE: usize = 0x10;

/// Errors produced while parsing an FDS image or one of its sides.
#[derive(Debug)]
pub enum FdsError {
    /// The header magic was present but did not match `FDS\x1A`.
    InvalidMagic([u8; 4]),
    /// A headered image was shorter than its 16-byte container header.
    TruncatedHeader,
    /// Header padding or a required metadata field was invalid.
    InvalidHeader(String),
    /// The header declared no disk sides.
    InvalidSideCount,
    /// The image length is not a header plus an integral number of sides.
    UnexpectedFileSize {
        /// Length implied by the container or side-size contract.
        expected: usize,
        /// Actual input length.
        actual: usize,
    },
    /// A side did not contain the exact fixed side length.
    InvalidSideSize {
        /// Zero-based side index.
        side: usize,
        /// Actual side length.
        actual: usize,
    },
    /// A block code was not recognized at the reported side offset.
    InvalidBlockCode {
        /// Zero-based side index.
        side: usize,
        /// Byte offset within the side.
        offset: usize,
        /// Unrecognized block code.
        code: u8,
    },
    /// A block ended before its fixed or metadata-derived length.
    TruncatedBlock {
        /// Zero-based side index.
        side: usize,
        /// Byte offset within the side.
        offset: usize,
        /// Required bytes including the block code.
        expected: usize,
        /// Bytes remaining in the side.
        actual: usize,
    },
    /// A block sequence violated the required 1,2,(3,4)* structure.
    InvalidBlockSequence {
        /// Zero-based side index.
        side: usize,
        /// Byte offset within the side.
        offset: usize,
        /// Expected block code.
        expected: u8,
        /// Actual block code.
        actual: u8,
    },
    /// A file header declared a file size that disagreed with its data block.
    InvalidFileSize {
        /// Zero-based side index.
        side: usize,
        /// File identifier from the header.
        file_id: u8,
        /// Declared file length.
        declared: usize,
        /// Bytes available in the data block.
        actual: usize,
    },
    /// A file read failed.
    Io(std::io::Error),
}

impl std::fmt::Display for FdsError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidMagic(magic) => write!(
                formatter,
                "invalid FDS magic: {:02X} {:02X} {:02X} {:02X}",
                magic[0], magic[1], magic[2], magic[3]
            ),
            Self::TruncatedHeader => formatter.write_str("truncated FDS header"),
            Self::InvalidHeader(message) => write!(formatter, "invalid FDS header: {message}"),
            Self::InvalidSideCount => formatter.write_str("FDS image declares no sides"),
            Self::UnexpectedFileSize { expected, actual } => write!(
                formatter,
                "unexpected FDS file size: expected {expected} bytes, got {actual}"
            ),
            Self::InvalidSideSize { side, actual } => write!(
                formatter,
                "FDS side {side} has {actual} bytes instead of {FDS_SIDE_SIZE}"
            ),
            Self::InvalidBlockCode { side, offset, code } => write!(
                formatter,
                "invalid FDS block code {code:02X} at side {side} offset {offset:#X}"
            ),
            Self::TruncatedBlock {
                side,
                offset,
                expected,
                actual,
            } => write!(
                formatter,
                "truncated FDS block at side {side} offset {offset:#X}: expected {expected} bytes, got {actual}"
            ),
            Self::InvalidBlockSequence {
                side,
                offset,
                expected,
                actual,
            } => write!(
                formatter,
                "invalid FDS block sequence at side {side} offset {offset:#X}: expected {expected:02X}, got {actual:02X}"
            ),
            Self::InvalidFileSize {
                side,
                file_id,
                declared,
                actual,
            } => write!(
                formatter,
                "FDS side {side} file {file_id} declares {declared} bytes, data block has {actual}"
            ),
            Self::Io(error) => write!(formatter, "FDS I/O error: {error}"),
        }
    }
}

impl std::error::Error for FdsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for FdsError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Common header metadata for a headered `.fds` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FdsHeader {
    /// Number of fixed-size disk sides following the header.
    pub side_count: u8,
}

/// The parsed FDS container and all of its disk-side blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdsImage {
    /// Header metadata, or `None` for a headerless raw-side image.
    pub header: Option<FdsHeader>,
    /// Parsed sides in serialized order.
    pub sides: Vec<FdsSide>,
    /// SHA-256 of the exact input bytes, including an optional container header.
    pub raw_sha256: String,
}

impl FdsImage {
    /// Parse either a headered `.fds` container or headerless raw sides.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FdsError> {
        let (header, side_bytes) = if bytes.starts_with(&FDS_MAGIC) {
            if bytes.len() < FDS_HEADER_SIZE {
                return Err(FdsError::TruncatedHeader);
            }
            let side_count = bytes[4];
            if side_count == 0 {
                return Err(FdsError::InvalidSideCount);
            }
            if bytes[5..FDS_HEADER_SIZE].iter().any(|byte| *byte != 0) {
                return Err(FdsError::InvalidHeader(
                    "header padding must be zero".to_string(),
                ));
            }
            let expected = FDS_HEADER_SIZE + usize::from(side_count) * FDS_SIDE_SIZE;
            if bytes.len() != expected {
                return Err(FdsError::UnexpectedFileSize {
                    expected,
                    actual: bytes.len(),
                });
            }
            (Some(FdsHeader { side_count }), &bytes[FDS_HEADER_SIZE..])
        } else {
            if bytes.is_empty() || bytes.len() % FDS_SIDE_SIZE != 0 {
                return Err(FdsError::UnexpectedFileSize {
                    expected: bytes.len() / FDS_SIDE_SIZE * FDS_SIDE_SIZE,
                    actual: bytes.len(),
                });
            }
            (None, bytes)
        };

        let side_count = side_bytes.len() / FDS_SIDE_SIZE;
        if side_count == 0 || side_count > usize::from(u8::MAX) {
            return Err(FdsError::InvalidSideCount);
        }
        if let Some(header) = header {
            debug_assert_eq!(usize::from(header.side_count), side_count);
        }
        let mut sides = Vec::with_capacity(side_count);
        for (index, side) in side_bytes.chunks_exact(FDS_SIDE_SIZE).enumerate() {
            sides.push(parse_side(index, side)?);
        }
        Ok(Self {
            header,
            sides,
            raw_sha256: sha256_hex(bytes),
        })
    }

    /// Load and parse an FDS image from a local path.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, FdsError> {
        let mut file = File::open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    /// Return the first file with the requested FDS file ID on a side.
    #[must_use]
    pub fn file(&self, side: usize, file_id: u8) -> Option<FdsFileRef<'_>> {
        self.sides.get(side)?.file(file_id)
    }
}

/// One parsed disk side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdsSide {
    /// Zero-based side index in the container.
    pub index: usize,
    /// Typed blocks in serialized order. Trailing zero fill is omitted.
    pub blocks: Vec<FdsBlock>,
    /// File count declared by block 2.
    pub declared_file_count: u8,
}

impl FdsSide {
    /// Find one file by its FDS file ID and return borrowed header/data blocks.
    #[must_use]
    pub fn file(&self, file_id: u8) -> Option<FdsFileRef<'_>> {
        let mut blocks = self.blocks.windows(2);
        while let Some([header, data]) = blocks.next() {
            if let (FdsBlock::FileHeader(header), FdsBlock::FileData(bytes)) = (header, data) {
                if header.file_id == file_id {
                    return Some(FdsFileRef {
                        header,
                        data: bytes,
                    });
                }
            }
        }
        None
    }
}

/// Borrowed file header/data pair from a parsed side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdsFileRef<'a> {
    /// File metadata block.
    pub header: &'a FdsFileHeader,
    /// File payload block.
    pub data: &'a [u8],
}

/// One typed block in the `.fds` side representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FdsBlock {
    /// Disk metadata block (block 1).
    DiskInfo(FdsDiskInfo),
    /// Declared file-count block (block 2).
    FileAmount {
        /// Number of files declared by the block.
        count: u8,
    },
    /// File metadata block (block 3).
    FileHeader(FdsFileHeader),
    /// File payload block (block 4).
    FileData(Vec<u8>),
    /// Optional formatter/test block (block 5) consuming the remaining data.
    TestData(Vec<u8>),
}

/// Disk metadata stored in block 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FdsDiskInfo {
    /// Verification string, normally `*NINTENDO-HVC*`.
    pub verification: [u8; 14],
    /// Licensee code.
    pub licensee_code: u8,
    /// Three-byte game code.
    pub game_name: [u8; 3],
    /// Game type marker.
    pub game_type: u8,
    /// Game revision.
    pub game_version: u8,
    /// Side number from disk metadata.
    pub side_number: u8,
    /// Disk number from disk metadata.
    pub disk_number: u8,
    /// Disk type marker.
    pub disk_type: u8,
    /// File ID loaded during boot.
    pub boot_read_file_code: u8,
    /// Actual side marker.
    pub actual_side: u8,
}

/// File metadata stored in block 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FdsFileHeader {
    /// File number in serialized order.
    pub file_number: u8,
    /// File ID used by BIOS read calls.
    pub file_id: u8,
    /// Eight-byte file name, usually uppercase ASCII.
    pub name: [u8; 8],
    /// CPU/PPU destination address.
    pub address: u16,
    /// Declared payload length.
    pub size: u16,
    /// File type: 0 PRG-RAM, 1 CHR-RAM, 2 VRAM.
    pub file_type: u8,
}

fn parse_side(index: usize, bytes: &[u8]) -> Result<FdsSide, FdsError> {
    if bytes.len() != FDS_SIDE_SIZE {
        return Err(FdsError::InvalidSideSize {
            side: index,
            actual: bytes.len(),
        });
    }
    let mut offset = 0_usize;
    let mut blocks = Vec::new();
    let mut declared_file_count = None;

    while offset < bytes.len() {
        if bytes[offset..].iter().all(|byte| *byte == 0) {
            break;
        }
        let code = bytes[offset];
        match code {
            0x01 => {
                blocks.push(parse_disk_info_block(index, offset, bytes)?);
                offset += FDS_DISK_INFO_BLOCK_SIZE;
            }
            0x02 => {
                let count = parse_file_count_block(index, offset, bytes, &blocks)?;
                declared_file_count = Some(count);
                blocks.push(FdsBlock::FileAmount { count });
                offset += FDS_FILE_COUNT_BLOCK_SIZE;
            }
            0x03 => {
                if declared_file_count.is_none() {
                    return Err(FdsError::InvalidBlockSequence {
                        side: index,
                        offset,
                        expected: 0x02,
                        actual: code,
                    });
                }
                let (header, data, next_offset) = parse_file_pair(index, offset, bytes)?;
                blocks.push(FdsBlock::FileHeader(header));
                blocks.push(FdsBlock::FileData(data));
                offset = next_offset;
            }
            0x04 => {
                return Err(FdsError::InvalidBlockSequence {
                    side: index,
                    offset,
                    expected: 0x03,
                    actual: code,
                });
            }
            0x05 => {
                blocks.push(FdsBlock::TestData(bytes[offset + 1..].to_vec()));
                offset = bytes.len();
            }
            other => {
                return Err(FdsError::InvalidBlockCode {
                    side: index,
                    offset,
                    code: other,
                });
            }
        }
    }

    if !matches!(blocks.first(), Some(FdsBlock::DiskInfo(_))) {
        return Err(FdsError::InvalidBlockSequence {
            side: index,
            offset: 0,
            expected: 0x01,
            actual: bytes.first().copied().unwrap_or(0),
        });
    }
    let Some(count) = declared_file_count else {
        return Err(FdsError::InvalidBlockSequence {
            side: index,
            offset,
            expected: 0x02,
            actual: 0,
        });
    };
    Ok(FdsSide {
        index,
        blocks,
        declared_file_count: count,
    })
}

fn parse_disk_info_block(side: usize, offset: usize, bytes: &[u8]) -> Result<FdsBlock, FdsError> {
    require_bytes(side, offset, bytes.len() - offset, FDS_DISK_INFO_BLOCK_SIZE)?;
    Ok(FdsBlock::DiskInfo(parse_disk_info(
        side,
        &bytes[offset..offset + FDS_DISK_INFO_BLOCK_SIZE],
    )?))
}

fn parse_file_count_block(
    side: usize,
    offset: usize,
    bytes: &[u8],
    blocks: &[FdsBlock],
) -> Result<u8, FdsError> {
    require_bytes(
        side,
        offset,
        bytes.len() - offset,
        FDS_FILE_COUNT_BLOCK_SIZE,
    )?;
    if !blocks.is_empty() && !matches!(blocks.first(), Some(FdsBlock::DiskInfo(_))) {
        return Err(FdsError::InvalidBlockSequence {
            side,
            offset,
            expected: 0x01,
            actual: 0x02,
        });
    }
    Ok(bytes[offset + 1])
}

fn parse_file_pair(
    side: usize,
    offset: usize,
    bytes: &[u8],
) -> Result<(FdsFileHeader, Vec<u8>, usize), FdsError> {
    require_bytes(
        side,
        offset,
        bytes.len() - offset,
        FDS_FILE_HEADER_BLOCK_SIZE,
    )?;
    let header = parse_file_header(&bytes[offset..offset + FDS_FILE_HEADER_BLOCK_SIZE]);
    let data_offset = offset + FDS_FILE_HEADER_BLOCK_SIZE;
    if data_offset >= bytes.len() || bytes[data_offset] != 0x04 {
        return Err(FdsError::InvalidBlockSequence {
            side,
            offset: data_offset,
            expected: 0x04,
            actual: bytes.get(data_offset).copied().unwrap_or(0),
        });
    }
    let payload_size = usize::from(header.size);
    let total = 1_usize.saturating_add(payload_size);
    require_bytes(side, data_offset, bytes.len() - data_offset, total)?;
    let data = bytes[data_offset + 1..data_offset + total].to_vec();
    if data.len() != payload_size {
        return Err(FdsError::InvalidFileSize {
            side,
            file_id: header.file_id,
            declared: payload_size,
            actual: data.len(),
        });
    }
    Ok((header, data, data_offset + total))
}

fn require_bytes(
    side: usize,
    offset: usize,
    actual: usize,
    expected: usize,
) -> Result<(), FdsError> {
    if actual < expected {
        return Err(FdsError::TruncatedBlock {
            side,
            offset,
            expected,
            actual,
        });
    }
    Ok(())
}

fn parse_disk_info(side: usize, bytes: &[u8]) -> Result<FdsDiskInfo, FdsError> {
    let mut verification = [0_u8; 14];
    verification.copy_from_slice(&bytes[1..15]);
    if verification != *b"*NINTENDO-HVC*" {
        return Err(FdsError::InvalidHeader(format!(
            "side {side} has invalid disk verification bytes"
        )));
    }
    let mut game_name = [0_u8; 3];
    game_name.copy_from_slice(&bytes[0x10..0x13]);
    Ok(FdsDiskInfo {
        verification,
        licensee_code: bytes[0x0F],
        game_name,
        game_type: bytes[0x13],
        game_version: bytes[0x14],
        side_number: bytes[0x15],
        disk_number: bytes[0x16],
        disk_type: bytes[0x17],
        boot_read_file_code: bytes[0x19],
        actual_side: bytes[0x35],
    })
}

fn parse_file_header(bytes: &[u8]) -> FdsFileHeader {
    let mut name = [0_u8; 8];
    name.copy_from_slice(&bytes[3..11]);
    FdsFileHeader {
        file_number: bytes[1],
        file_id: bytes[2],
        name,
        address: u16::from_le_bytes([bytes[0x0B], bytes[0x0C]]),
        size: u16::from_le_bytes([bytes[0x0D], bytes[0x0E]]),
        file_type: bytes[0x0F],
    }
}
