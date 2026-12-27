//! Deterministic speedrun input stream and replay header specification.

use crate::controller::LegalityMode;

/// 8-byte magic identifier for deterministic NES replay recordings (`NESRPLY\0`).
pub const REPLAY_MAGIC: [u8; 8] = *b"NESRPLY\0";

/// Current replay container schema version.
pub const REPLAY_VERSION: u32 = 1;

/// Optional metadata extension marker appended to newly encoded replays.
pub const REPLAY_CONFIG_MAGIC: [u8; 8] = *b"NESCFG\0\0";

/// Number of source input frames used by FCEUX's reset/power-on prelude before
/// the CPU begins executing the movie. The PPU advances for these frames while
/// the CPU remains at reset, and the corresponding input records are consumed
/// but not presented to the CPU.
pub const FCEUX_RESET_STARTUP_FRAMES: u16 = 2;

/// Initial internal-RAM policy used before a replay's reset/startup prelude.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RamInitMode {
    /// Clear internal RAM to zeroes.
    #[default]
    Zero,
    /// Use FCEUX's historical default `00 00 00 00 FF FF FF FF` pattern.
    FceuxDefaultPattern,
}

impl RamInitMode {
    const fn to_byte(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::FceuxDefaultPattern => 1,
        }
    }

    fn from_byte(value: u8) -> Result<Self, ReplayError> {
        match value {
            0 => Ok(Self::Zero),
            1 => Ok(Self::FceuxDefaultPattern),
            _ => Err(ReplayError::InvalidHeader),
        }
    }
}

/// Input buttons for a single frame of emulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FrameInput {
    /// Controller 1 button bitmask.
    pub port1: u8,
    /// Controller 2 button bitmask.
    pub port2: u8,
}

impl FrameInput {
    /// Create new frame input pair.
    #[must_use]
    pub const fn new(port1: u8, port2: u8) -> Self {
        Self { port1, port2 }
    }
}

/// One physically contradictory controller sample found during replay
/// auditing.  The raw mask is retained so a replay can be reproduced exactly
/// even when the source used an impossible combination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InputViolation {
    /// Zero-based input-frame index.
    pub frame: usize,
    /// Controller port containing the contradictory mask (one or two).
    pub port: u8,
    /// Raw eight-bit controller mask supplied by the source.
    pub buttons: u8,
}

/// Non-blocking physical-input audit for a replay stream.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InputAudit {
    /// Every contradictory port sample, in source frame order.
    pub violations: Vec<InputViolation>,
}

impl InputAudit {
    /// Audit both controller ports without changing any input bits.
    #[must_use]
    pub fn from_inputs(inputs: &[FrameInput]) -> Self {
        let mut violations = Vec::new();
        for (frame, input) in inputs.iter().copied().enumerate() {
            if !LegalityMode::PHYSICAL_CONTROLLER.is_valid(input.port1) {
                violations.push(InputViolation {
                    frame,
                    port: 1,
                    buttons: input.port1,
                });
            }
            if !LegalityMode::PHYSICAL_CONTROLLER.is_valid(input.port2) {
                violations.push(InputViolation {
                    frame,
                    port: 2,
                    buttons: input.port2,
                });
            }
        }
        Self { violations }
    }

    /// Return the number of contradictory port samples.
    #[must_use]
    pub fn violation_count(&self) -> usize {
        self.violations.len()
    }

    /// Return whether the stream contains no physically contradictory masks.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.violations.is_empty()
    }

    /// Return whether a particular source frame contains a violation.
    #[must_use]
    pub fn contains_frame(&self, frame: usize) -> bool {
        self.violations
            .iter()
            .any(|violation| violation.frame == frame)
    }
}

/// Metadata header describing a recorded deterministic input run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayHeader {
    /// Format schema version.
    pub version: u32,
    /// Exact SHA-256 fingerprint of the target cartridge image.
    pub rom_sha256: [u8; 32],
    /// Legality mode applied when recording or validating the run.
    pub legality_mode: LegalityMode,
    /// Initial random/emulator seed.
    pub initial_seed: u64,
    /// Total number of frame input entries in the sequence.
    pub frame_count: u64,
    /// Human-readable author or search-worker identifier.
    pub author: String,
    /// Mapper ID bound to the replay, or zero for a legacy unbound header.
    pub mapper: u16,
    /// NES 2.0 submapper ID when known.
    pub submapper: u8,
    /// Region code: zero for NTSC/unknown, one for PAL.
    pub tv_system: u8,
    /// Core configuration revision used by the producer.
    pub core_config: u32,
    /// Optional hash of the serialized initial machine state.
    pub initial_state_sha256: [u8; 32],
    /// Number of leading input records consumed during the startup prelude.
    /// Those records advance the PPU with the CPU held at reset.
    pub startup_frame_count: u16,
    /// Internal-RAM initialization policy used before the startup prelude.
    pub ram_init_mode: RamInitMode,
}

impl ReplayHeader {
    /// Validate that the replay matches a given ROM SHA-256 digest.
    #[must_use]
    pub fn matches_rom_sha256(&self, sha256_bytes: &[u8; 32]) -> bool {
        self.rom_sha256 == *sha256_bytes
    }

    /// Bind mapper, region, and schema metadata from a parsed cartridge.
    pub fn bind_cartridge(&mut self, cartridge: &nes_cartridge::Cartridge) {
        self.mapper = cartridge.header.mapper;
        self.submapper = cartridge.header.submapper;
        self.tv_system = u8::from(matches!(
            cartridge.header.tv_system,
            nes_cartridge::TvSystem::Pal
        ));
    }
}

impl Default for ReplayHeader {
    fn default() -> Self {
        Self {
            version: REPLAY_VERSION,
            rom_sha256: [0; 32],
            legality_mode: LegalityMode::StrictNoContradictoryDirections,
            initial_seed: 0,
            frame_count: 0,
            author: String::new(),
            mapper: 0,
            submapper: 0,
            tv_system: 0,
            core_config: 1,
            initial_state_sha256: [0; 32],
            startup_frame_count: 0,
            ram_init_mode: RamInitMode::Zero,
        }
    }
}

/// Complete deterministic replay file: metadata plus one input pair per frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replay {
    /// Replay metadata and cartridge fingerprint.
    pub header: ReplayHeader,
    /// Controller inputs in frame order.
    pub inputs: Vec<FrameInput>,
}

/// Errors returned while encoding or decoding a replay container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplayError {
    /// The byte stream is shorter than the requested field.
    Truncated,
    /// The magic or schema version is unsupported.
    InvalidHeader,
    /// The serialized author is not UTF-8.
    InvalidAuthor,
    /// A replay declares a different frame count than its payload.
    FrameCountMismatch,
    /// The replay violates its declared input legality policy.
    IllegalInput {
        /// Zero-based frame index.
        frame: usize,
        /// Controller port number, one or two.
        port: u8,
    },
    /// The replay targets another cartridge or schema.
    RomMismatch,
    /// The replay records a mapper that differs from the loaded machine.
    MapperMismatch {
        /// Mapper recorded by the replay.
        expected: u16,
        /// Mapper selected by the loaded cartridge.
        actual: u16,
    },
    /// A replay startup prelude is longer than its input stream.
    StartupFrameCountMismatch,
}

impl std::fmt::Display for ReplayError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => formatter.write_str("replay is truncated"),
            Self::InvalidHeader => formatter.write_str("replay header is invalid"),
            Self::InvalidAuthor => formatter.write_str("replay author is not UTF-8"),
            Self::FrameCountMismatch => {
                formatter.write_str("replay frame count does not match payload")
            }
            Self::IllegalInput { frame, port } => {
                write!(
                    formatter,
                    "illegal controller input on frame {frame}, port {port}"
                )
            }
            Self::RomMismatch => formatter.write_str("replay cartridge fingerprint does not match"),
            Self::MapperMismatch { expected, actual } => write!(
                formatter,
                "replay mapper mismatch: expected {expected}, loaded cartridge uses {actual}"
            ),
            Self::StartupFrameCountMismatch => {
                formatter.write_str("replay startup prelude exceeds input frame count")
            }
        }
    }
}

impl std::error::Error for ReplayError {}

impl Replay {
    /// Construct a replay and synchronize its header frame count with inputs.
    #[must_use]
    pub fn new(mut header: ReplayHeader, inputs: Vec<FrameInput>) -> Self {
        header.frame_count = inputs.len() as u64;
        Self { header, inputs }
    }

    /// Validate input legality and cartridge identity before execution.
    pub fn validate(&self, rom_sha256: &[u8; 32]) -> Result<(), ReplayError> {
        self.validate_metadata(rom_sha256)?;
        for (frame, input) in self.inputs.iter().enumerate() {
            if !self.header.legality_mode.is_valid(input.port1) {
                return Err(ReplayError::IllegalInput { frame, port: 1 });
            }
            if !self.header.legality_mode.is_valid(input.port2) {
                return Err(ReplayError::IllegalInput { frame, port: 2 });
            }
        }
        Ok(())
    }

    /// Validate only the replay container and ROM identity, then return a
    /// non-blocking physical-input audit.  This is the execution path for
    /// imported/reference movies: the own core must replay the source bits,
    /// while search and promotion callers use [`Self::validate`] or an
    /// explicit `validate_inputs` gate.
    pub fn validate_for_replay(&self, rom_sha256: &[u8; 32]) -> Result<InputAudit, ReplayError> {
        self.validate_metadata(rom_sha256)?;
        Ok(self.audit_inputs())
    }

    /// Audit physical-controller legality without changing or rejecting the
    /// input stream.
    #[must_use]
    pub fn audit_inputs(&self) -> InputAudit {
        InputAudit::from_inputs(&self.inputs)
    }

    fn validate_metadata(&self, rom_sha256: &[u8; 32]) -> Result<(), ReplayError> {
        if self.header.version != REPLAY_VERSION
            || self.header.frame_count != self.inputs.len() as u64
            || !self.header.matches_rom_sha256(rom_sha256)
        {
            return Err(if !self.header.matches_rom_sha256(rom_sha256) {
                ReplayError::RomMismatch
            } else if self.header.frame_count != self.inputs.len() as u64 {
                ReplayError::FrameCountMismatch
            } else {
                ReplayError::InvalidHeader
            });
        }
        if usize::from(self.header.startup_frame_count) > self.inputs.len() {
            return Err(ReplayError::StartupFrameCountMismatch);
        }
        Ok(())
    }

    /// Encode a replay into a small dependency-free binary container.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let author = self.header.author.as_bytes();
        let author_len = u16::try_from(author.len()).unwrap_or(u16::MAX);
        let mut bytes =
            Vec::with_capacity(8 + 4 + 32 + 1 + 8 + 8 + 2 + author.len() + self.inputs.len() * 2);
        bytes.extend_from_slice(&REPLAY_MAGIC);
        bytes.extend_from_slice(&self.header.version.to_le_bytes());
        bytes.extend_from_slice(&self.header.rom_sha256);
        bytes.push(match self.header.legality_mode {
            LegalityMode::StrictNoContradictoryDirections => 0,
            LegalityMode::Permissive => 1,
        });
        bytes.extend_from_slice(&self.header.initial_seed.to_le_bytes());
        bytes.extend_from_slice(&self.header.frame_count.to_le_bytes());
        bytes.extend_from_slice(&author_len.to_le_bytes());
        bytes.extend_from_slice(&author[..usize::from(author_len)]);
        for input in &self.inputs {
            bytes.push(input.port1);
            bytes.push(input.port2);
        }
        bytes.extend_from_slice(&REPLAY_CONFIG_MAGIC);
        bytes.extend_from_slice(&self.header.mapper.to_le_bytes());
        bytes.push(self.header.submapper);
        bytes.push(self.header.tv_system);
        bytes.extend_from_slice(&self.header.core_config.to_le_bytes());
        bytes.extend_from_slice(&self.header.initial_state_sha256);
        bytes.extend_from_slice(&self.header.startup_frame_count.to_le_bytes());
        bytes.push(self.header.ram_init_mode.to_byte());
        bytes
    }

    /// Decode a replay container without applying ROM-specific policy.
    pub fn decode(bytes: &[u8]) -> Result<Self, ReplayError> {
        let mut cursor = 0;
        let magic = take(bytes, &mut cursor, 8)?;
        if magic != REPLAY_MAGIC {
            return Err(ReplayError::InvalidHeader);
        }
        let version = u32::from_le_bytes(take_array(bytes, &mut cursor)?);
        let rom_sha256 = take_array(bytes, &mut cursor)?;
        let legality_mode = match take(bytes, &mut cursor, 1)?[0] {
            0 => LegalityMode::StrictNoContradictoryDirections,
            1 => LegalityMode::Permissive,
            _ => return Err(ReplayError::InvalidHeader),
        };
        let initial_seed = u64::from_le_bytes(take_array(bytes, &mut cursor)?);
        let frame_count = u64::from_le_bytes(take_array(bytes, &mut cursor)?);
        let author_len = usize::from(u16::from_le_bytes(take_array(bytes, &mut cursor)?));
        let author = std::str::from_utf8(take(bytes, &mut cursor, author_len)?)
            .map_err(|_| ReplayError::InvalidAuthor)?
            .to_string();
        let frame_count_usize =
            usize::try_from(frame_count).map_err(|_| ReplayError::FrameCountMismatch)?;
        let mut inputs = Vec::with_capacity(frame_count_usize);
        for _ in 0..frame_count_usize {
            let values = take(bytes, &mut cursor, 2)?;
            inputs.push(FrameInput::new(values[0], values[1]));
        }
        let mut config = ReplayHeader::default();
        if cursor < bytes.len() {
            if take(bytes, &mut cursor, REPLAY_CONFIG_MAGIC.len())? != REPLAY_CONFIG_MAGIC {
                return Err(ReplayError::InvalidHeader);
            }
            config.mapper = u16::from_le_bytes(take_array(bytes, &mut cursor)?);
            config.submapper = take(bytes, &mut cursor, 1)?[0];
            config.tv_system = take(bytes, &mut cursor, 1)?[0];
            config.core_config = u32::from_le_bytes(take_array(bytes, &mut cursor)?);
            config.initial_state_sha256 = take_array(bytes, &mut cursor)?;
            if cursor < bytes.len() {
                config.startup_frame_count = u16::from_le_bytes(take_array(bytes, &mut cursor)?);
            }
            if cursor < bytes.len() {
                config.ram_init_mode = RamInitMode::from_byte(take(bytes, &mut cursor, 1)?[0])?;
            }
        }
        if cursor != bytes.len() {
            return Err(ReplayError::InvalidHeader);
        }
        Ok(Self {
            header: ReplayHeader {
                version,
                rom_sha256,
                legality_mode,
                initial_seed,
                frame_count,
                author,
                mapper: config.mapper,
                submapper: config.submapper,
                tv_system: config.tv_system,
                core_config: config.core_config,
                initial_state_sha256: config.initial_state_sha256,
                startup_frame_count: config.startup_frame_count,
                ram_init_mode: config.ram_init_mode,
            },
            inputs,
        })
    }
}

fn take<'a>(bytes: &'a [u8], cursor: &mut usize, length: usize) -> Result<&'a [u8], ReplayError> {
    let end = cursor.checked_add(length).ok_or(ReplayError::Truncated)?;
    let value = bytes.get(*cursor..end).ok_or(ReplayError::Truncated)?;
    *cursor = end;
    Ok(value)
}

fn take_array<const N: usize>(bytes: &[u8], cursor: &mut usize) -> Result<[u8; N], ReplayError> {
    take(bytes, cursor, N)?
        .try_into()
        .map_err(|_| ReplayError::Truncated)
}
