//! FCE-Ultra FCM movie decoding.
//!
//! FCM is the binary predecessor to FCEUX's text FM2 format. The decoder only
//! consumes the controller stream; an embedded quicksave is deliberately not
//! used because the canonical replay contract always starts from a reset
//! machine and binds to the supplied ROM hash.

use md5::{Digest, Md5};
use nes_core::{
    ControllerButton, FrameInput, LegalityMode, RamInitMode, Replay, ReplayError, ReplayHeader,
};
use std::fmt::Write as _;

use crate::validate_inputs;

const FCM_MAGIC: [u8; 4] = *b"FCM\x1A";
const FCM_VERSION: u32 = 2;
const FCM_HEADER_SIZE: usize = 52;

/// Parsed FCM metadata needed for reproducible imports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FcmMetadata {
    /// FCM schema version.
    pub version: u32,
    /// Raw FCM flags byte.
    pub flags: u8,
    /// Number of frame records declared by the source.
    pub frame_count: usize,
    /// Source rerecord count.
    pub rerecord_count: u32,
    /// ROM payload MD5 recorded by FCE-Ultra.
    pub rom_checksum_md5: Option<[u8; 16]>,
    /// FCE-Ultra emulator version number.
    pub emulator_version: u32,
    /// ROM name recorded by the source movie.
    pub rom_filename: String,
    /// Source author/metadata string when present.
    pub author: Option<String>,
    /// Whether the source declares reset/power-on startup.
    pub starts_from_reset: bool,
    /// SHA-256 of the embedded FCE-Ultra savestate, when present.
    ///
    /// FCE-Ultra FCM files can carry a savestate even when the header claims
    /// reset startup. The canonical replay currently records this provenance
    /// but does not apply the legacy emulator state to the own-core machine.
    pub embedded_savestate_sha256: Option<[u8; 32]>,
    /// Non-invasive structural inspection of the embedded legacy FCS state.
    ///
    /// The own-core replay path deliberately does not apply this foreign
    /// emulator state. Keeping its chunk inventory available makes that
    /// compatibility boundary explicit to diagnostic and AI consumers.
    pub embedded_savestate: Option<FcmSavestateMetadata>,
    /// Whether the source declares PAL timing.
    pub pal: bool,
    /// Proven initial-RAM policy from the embedded legacy savestate, when recognized.
    pub ram_init_mode: RamInitMode,
}

/// Structural metadata for one embedded legacy FCE-Ultra/FCEUX savestate.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FcmSavestateMetadata {
    /// FCE-Ultra state format version recorded in the FCS header.
    pub state_version: u32,
    /// Total payload size declared by the FCS header, excluding its 16-byte header.
    pub total_size: usize,
    /// Ordered top-level state chunks.
    pub sections: Vec<FcmSavestateSection>,
}

/// One top-level chunk in an embedded legacy FCS savestate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FcmSavestateSection {
    /// FCE-Ultra chunk type identifier.
    pub kind: u8,
    /// Chunk payload size, excluding the five-byte type/size prefix.
    pub size: usize,
    /// Tagged fields when the chunk uses FCE-Ultra's SFORMAT encoding.
    pub fields: Vec<FcmSavestateField>,
}

impl FcmSavestateSection {
    /// Return the stable FCE-Ultra name for a known chunk type.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self.kind {
            1 => "cpu",
            2 => "cpu_auxiliary",
            3 => "ppu",
            4 => "controller",
            5 => "sound",
            6 => "movie_counter",
            7 => "movie_input",
            8 => "back_buffer",
            0x10 => "mapper",
            31 => "new_ppu",
            _ => "unknown",
        }
    }
}

/// One tagged field in an SFORMAT-encoded FCS chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FcmSavestateField {
    /// Four-byte FCE-Ultra field label with trailing NUL bytes removed.
    pub name: String,
    /// Field payload size in bytes.
    pub size: usize,
}

/// A parsed FCM stream before it is bound to a ROM image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FcmMovie {
    /// Parsed source metadata.
    pub metadata: FcmMetadata,
    /// One pair of controller masks per declared FCM frame. A leading
    /// frame-zero reset/power command leaves the controller state idle for
    /// that source frame, preserving the legacy FCE-Ultra timing contract.
    pub inputs: Vec<FrameInput>,
}

/// Errors returned while parsing or importing an FCM movie.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FcmError {
    /// The binary header or an offset is invalid.
    InvalidHeader(String),
    /// The source ended before a declared field or delta was complete.
    Truncated {
        /// Byte offset where the missing data was expected.
        offset: usize,
    },
    /// The movie starts from a quicksave, which the reset-bound replay cannot represent.
    StartFromSavestate,
    /// A control command other than an initial reset/power-on marker was found.
    UnsupportedCommand {
        /// Frame at which the command was found.
        frame: usize,
        /// Raw FCM command value.
        command: u8,
    },
    /// Input on a controller beyond the two NES ports is not supported.
    UnsupportedController {
        /// Frame at which the controller update was found.
        frame: usize,
        /// Zero-based FCM controller index.
        controller: usize,
    },
    /// The declared frame count cannot be represented by the host.
    FrameCountOverflow,
    /// The FCM ROM checksum does not match the supplied ROM payload.
    RomChecksumMismatch {
        /// MD5 recorded in the FCM header.
        expected: [u8; 16],
        /// MD5 computed from the supplied cartridge payload.
        actual: [u8; 16],
    },
    /// The converted input stream violates the requested legality policy.
    Replay(ReplayError),
    /// The referenced ROM could not be parsed.
    Rom(String),
}

impl std::fmt::Display for FcmError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidHeader(detail) => write!(formatter, "invalid FCM header: {detail}"),
            Self::Truncated { offset } => write!(formatter, "truncated FCM data at byte {offset}"),
            Self::StartFromSavestate => {
                formatter.write_str("FCM movie starts from an embedded savestate")
            }
            Self::UnsupportedCommand { frame, command } => write!(
                formatter,
                "unsupported FCM control command {command} at frame {frame}"
            ),
            Self::UnsupportedController { frame, controller } => write!(
                formatter,
                "unsupported FCM controller {controller} at frame {frame}"
            ),
            Self::FrameCountOverflow => formatter.write_str("FCM frame count is too large"),
            Self::RomChecksumMismatch { expected, actual } => write!(
                formatter,
                "FCM ROM checksum mismatch: expected {}, supplied ROM has {}",
                hex_bytes(expected),
                hex_bytes(actual)
            ),
            Self::Replay(error) => write!(formatter, "FCM replay validation failed: {error}"),
            Self::Rom(error) => write!(formatter, "ROM parse failed during FCM import: {error}"),
        }
    }
}

impl std::error::Error for FcmError {}

impl From<nes_cartridge::CartridgeError> for FcmError {
    fn from(error: nes_cartridge::CartridgeError) -> Self {
        Self::Rom(error.to_string())
    }
}

/// Parse an FCE-Ultra version-2 FCM movie.
pub fn parse_fcm(bytes: &[u8]) -> Result<FcmMovie, FcmError> {
    if bytes.len() < FCM_HEADER_SIZE || bytes[..4] != FCM_MAGIC {
        return Err(FcmError::InvalidHeader(
            "signature or minimum size".to_string(),
        ));
    }
    let version = read_u32(bytes, 4)?;
    if version != FCM_VERSION {
        return Err(FcmError::InvalidHeader(format!(
            "unsupported version {version}, expected {FCM_VERSION}"
        )));
    }
    let flags = bytes[8];
    if flags & 0x02 == 0 {
        return Err(FcmError::StartFromSavestate);
    }
    let frame_count =
        usize::try_from(read_u32(bytes, 0x0C)?).map_err(|_| FcmError::FrameCountOverflow)?;
    let rerecord_count = read_u32(bytes, 0x10)?;
    let movie_data_size =
        usize::try_from(read_u32(bytes, 0x14)?).map_err(|_| FcmError::FrameCountOverflow)?;
    let movie_data_offset =
        usize::try_from(read_u32(bytes, 0x1C)?).map_err(|_| FcmError::FrameCountOverflow)?;
    let movie_data_end = movie_data_offset
        .checked_add(movie_data_size)
        .ok_or_else(|| FcmError::InvalidHeader("controller data range overflows".to_string()))?;
    if movie_data_offset < FCM_HEADER_SIZE || movie_data_end > bytes.len() {
        return Err(FcmError::InvalidHeader(
            "controller data range is outside the file".to_string(),
        ));
    }

    let savestate_offset =
        usize::try_from(read_u32(bytes, 0x18)?).map_err(|_| FcmError::FrameCountOverflow)?;
    let embedded_state = embedded_savestate(bytes, savestate_offset, movie_data_offset)?;
    let embedded_savestate_sha256 = embedded_state.map(nes_cartridge::sha256::sha256);
    let embedded_savestate = embedded_state.map(fcs_metadata).transpose()?;
    let ram_init_mode = embedded_fcs_ram_init_mode(bytes, savestate_offset, movie_data_offset)?;

    let rom_filename = read_c_string(bytes, 0x34)?;
    let author_offset = 0x34usize
        .checked_add(rom_filename.len())
        .and_then(|offset| offset.checked_add(1))
        .ok_or_else(|| FcmError::InvalidHeader("ROM name offset overflows".to_string()))?;
    let author = if author_offset < movie_data_offset {
        let value = read_c_string(bytes, author_offset)?;
        (!value.is_empty()).then_some(value)
    } else {
        None
    };
    let rom_checksum_md5 = bytes[0x20..0x30].try_into().ok();
    let metadata = FcmMetadata {
        version,
        flags,
        frame_count,
        rerecord_count,
        rom_checksum_md5,
        emulator_version: read_u32(bytes, 0x30)?,
        rom_filename,
        author,
        starts_from_reset: flags & 0x02 != 0,
        embedded_savestate_sha256,
        embedded_savestate,
        pal: flags & 0x04 != 0,
        ram_init_mode,
    };
    let inputs = decode_controller_data(&bytes[movie_data_offset..movie_data_end], frame_count)?;
    Ok(FcmMovie { metadata, inputs })
}

impl FcmMovie {
    /// Convert the FCM input stream into a ROM-bound canonical replay.
    pub fn to_replay(
        &self,
        rom_bytes: &[u8],
        legality_mode: LegalityMode,
    ) -> Result<Replay, FcmError> {
        let cartridge = nes_cartridge::Cartridge::from_bytes(rom_bytes)?;
        if let Some(expected) = self.metadata.rom_checksum_md5 {
            let actual = cartridge_payload_md5(&cartridge);
            if expected != actual {
                return Err(FcmError::RomChecksumMismatch { expected, actual });
            }
        }
        validate_inputs(&self.inputs, legality_mode).map_err(FcmError::Replay)?;
        let mut header = ReplayHeader {
            version: nes_core::REPLAY_VERSION,
            rom_sha256: nes_cartridge::sha256::sha256(rom_bytes),
            legality_mode,
            initial_seed: 0,
            frame_count: 0,
            author: self
                .metadata
                .author
                .clone()
                .unwrap_or_else(|| "FCE-Ultra FCM import".to_string()),
            startup_frame_count: if self.metadata.starts_from_reset {
                nes_core::FCEUX_RESET_STARTUP_FRAMES
            } else {
                0
            },
            initial_state_sha256: self.metadata.embedded_savestate_sha256.unwrap_or_default(),
            ram_init_mode: self.metadata.ram_init_mode,
            ..ReplayHeader::default()
        };
        header.bind_cartridge(&cartridge);
        Ok(Replay::new(header, self.inputs.clone()))
    }
}

fn embedded_savestate(
    bytes: &[u8],
    savestate_offset: usize,
    controller_offset: usize,
) -> Result<Option<&[u8]>, FcmError> {
    if savestate_offset == 0 {
        return Ok(None);
    }
    let header_end = savestate_offset
        .checked_add(16)
        .ok_or_else(|| FcmError::InvalidHeader("savestate header offset overflows".to_string()))?;
    if savestate_offset < FCM_HEADER_SIZE
        || header_end > controller_offset
        || header_end > bytes.len()
        || bytes.get(savestate_offset..savestate_offset + 3) != Some(b"FCS")
    {
        return Err(FcmError::InvalidHeader(
            "embedded savestate is not a bounded FCS chunk".to_string(),
        ));
    }
    let total_size = usize::try_from(read_u32(bytes, savestate_offset + 4)?)
        .map_err(|_| FcmError::FrameCountOverflow)?;
    let savestate_end = header_end
        .checked_add(total_size)
        .ok_or_else(|| FcmError::InvalidHeader("embedded savestate size overflows".to_string()))?;
    if savestate_end > controller_offset || savestate_end > bytes.len() {
        return Err(FcmError::InvalidHeader(
            "embedded savestate extends into controller data".to_string(),
        ));
    }
    Ok(Some(&bytes[savestate_offset..savestate_end]))
}

fn fcs_metadata(bytes: &[u8]) -> Result<FcmSavestateMetadata, FcmError> {
    if bytes.len() < 16 || bytes.get(..3) != Some(b"FCS") {
        return Err(FcmError::InvalidHeader(
            "embedded savestate is not an FCS stream".to_string(),
        ));
    }
    let total_size =
        usize::try_from(read_u32(bytes, 4)?).map_err(|_| FcmError::FrameCountOverflow)?;
    let end = 16usize
        .checked_add(total_size)
        .ok_or_else(|| FcmError::InvalidHeader("FCS size overflows".to_string()))?;
    if end > bytes.len() {
        return Err(FcmError::InvalidHeader(
            "FCS payload extends beyond the supplied state".to_string(),
        ));
    }
    let state_version = if bytes[3] == 0xFF {
        read_u32(bytes, 8)?
    } else {
        u32::from(bytes[3]).saturating_mul(100)
    };
    let mut sections = Vec::new();
    let mut cursor = 16usize;
    while cursor < end {
        let header_end = cursor
            .checked_add(5)
            .ok_or_else(|| FcmError::InvalidHeader("FCS section header overflows".to_string()))?;
        if header_end > end {
            return Err(FcmError::InvalidHeader(
                "FCS section header is truncated".to_string(),
            ));
        }
        let kind = bytes[cursor];
        let size = usize::try_from(read_u32(bytes, cursor + 1)?)
            .map_err(|_| FcmError::FrameCountOverflow)?;
        let section_end = header_end
            .checked_add(size)
            .ok_or_else(|| FcmError::InvalidHeader("FCS section size overflows".to_string()))?;
        if section_end > end {
            return Err(FcmError::InvalidHeader(
                "FCS section extends beyond the declared state".to_string(),
            ));
        }
        let fields = if fcs_section_is_tagged(kind) {
            parse_fcs_fields(&bytes[header_end..section_end])?
        } else {
            Vec::new()
        };
        sections.push(FcmSavestateSection { kind, size, fields });
        cursor = section_end;
    }
    Ok(FcmSavestateMetadata {
        state_version,
        total_size,
        sections,
    })
}

fn fcs_section_is_tagged(kind: u8) -> bool {
    matches!(kind, 1 | 2 | 3 | 4 | 5 | 6 | 0x10 | 31)
}

fn parse_fcs_fields(bytes: &[u8]) -> Result<Vec<FcmSavestateField>, FcmError> {
    let mut fields = Vec::new();
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let header_end = cursor
            .checked_add(8)
            .ok_or_else(|| FcmError::InvalidHeader("FCS field header overflows".to_string()))?;
        if header_end > bytes.len() {
            return Err(FcmError::InvalidHeader(
                "FCS field header is truncated".to_string(),
            ));
        }
        let name = fcs_field_name(&bytes[cursor..cursor + 4]);
        let size = usize::try_from(read_u32(bytes, cursor + 4)?)
            .map_err(|_| FcmError::FrameCountOverflow)?;
        let field_end = header_end
            .checked_add(size)
            .ok_or_else(|| FcmError::InvalidHeader("FCS field size overflows".to_string()))?;
        if field_end > bytes.len() {
            return Err(FcmError::InvalidHeader(
                "FCS field extends beyond its section".to_string(),
            ));
        }
        fields.push(FcmSavestateField { name, size });
        cursor = field_end;
    }
    Ok(fields)
}

fn fcs_field_name(bytes: &[u8]) -> String {
    let end = bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn embedded_fcs_ram_init_mode(
    bytes: &[u8],
    savestate_offset: usize,
    controller_offset: usize,
) -> Result<RamInitMode, FcmError> {
    let Some(savestate) = embedded_savestate(bytes, savestate_offset, controller_offset)? else {
        return Ok(RamInitMode::Zero);
    };
    Ok(fcs_ram_init_mode(savestate).unwrap_or(RamInitMode::Zero))
}

fn fcs_ram_init_mode(bytes: &[u8]) -> Option<RamInitMode> {
    if bytes.len() < 16 || bytes.get(..3) != Some(b"FCS") {
        return None;
    }
    let total_size = usize::try_from(u32::from_le_bytes(bytes[4..8].try_into().ok()?)).ok()?;
    let end = 16usize.checked_add(total_size)?.min(bytes.len());
    let mut cursor = 16usize;
    while cursor.checked_add(5)? <= end {
        let section = bytes[cursor];
        let section_size = usize::try_from(u32::from_le_bytes(
            bytes[cursor + 1..cursor + 5].try_into().ok()?,
        ))
        .ok()?;
        let section_end = cursor.checked_add(5)?.checked_add(section_size)?;
        if section_end > end {
            return None;
        }
        if section == 1 {
            let mut subsection = cursor + 5;
            while subsection.checked_add(8)? <= section_end {
                let name = &bytes[subsection..subsection + 4];
                let data_size = usize::try_from(u32::from_le_bytes(
                    bytes[subsection + 4..subsection + 8].try_into().ok()?,
                ))
                .ok()?;
                let data_start = subsection + 8;
                let data_end = data_start.checked_add(data_size)?;
                if data_end > section_end {
                    return None;
                }
                if name == b"RAM\0" && data_size == 0x800 {
                    let matches_fceux_pattern = bytes[data_start..data_end]
                        .iter()
                        .enumerate()
                        .all(|(index, byte)| *byte == if index & 4 == 0 { 0 } else { u8::MAX });
                    return matches_fceux_pattern.then_some(RamInitMode::FceuxDefaultPattern);
                }
                subsection = data_end;
            }
            return None;
        }
        cursor = section_end;
    }
    None
}

fn decode_controller_data(data: &[u8], frame_count: usize) -> Result<Vec<FrameInput>, FcmError> {
    let mut inputs = Vec::with_capacity(frame_count);
    let mut controller_state = [0u8; 4];
    let mut cursor = 0usize;
    let mut event_frame = 0u64;
    let mut first_event = true;

    while cursor < data.len() && event_frame <= frame_count as u64 {
        let update = data[cursor];
        cursor += 1;
        let delta_length = usize::from((update >> 5) & 0x03);
        if cursor + delta_length > data.len() {
            return Err(FcmError::Truncated { offset: cursor });
        }
        let mut delta = 0u32;
        for byte_index in 0..delta_length {
            delta |= u32::from(data[cursor + byte_index]) << (byte_index * 8);
        }
        cursor += delta_length;

        let is_first_event = first_event;
        if is_first_event {
            event_frame = u64::from(delta);
            first_event = false;
        } else {
            event_frame = event_frame.saturating_add(u64::from(delta));
        }
        while inputs.len() < usize::try_from(event_frame).unwrap_or(usize::MAX) {
            inputs.push(FrameInput::new(controller_state[0], controller_state[1]));
        }

        let command = update & 0x1F;
        if update & 0x80 != 0 {
            if command != 0 && (event_frame != 0 || (command != 1 && command != 2)) {
                return Err(FcmError::UnsupportedCommand {
                    frame: usize::try_from(event_frame).unwrap_or(usize::MAX),
                    command,
                });
            }
            // FCM command 1 is reset and command 2 is power-on. Both map to
            // the canonical replay's reset-before-input contract.
        } else {
            let controller = usize::from((update >> 3) & 0x03);
            if controller >= 2 {
                return Err(FcmError::UnsupportedController {
                    frame: usize::try_from(event_frame).unwrap_or(usize::MAX),
                    controller,
                });
            }
            controller_state[controller] ^= match update & 0x07 {
                0 => ControllerButton::A,
                1 => ControllerButton::B,
                2 => ControllerButton::SELECT,
                3 => ControllerButton::START,
                4 => ControllerButton::UP,
                5 => ControllerButton::DOWN,
                6 => ControllerButton::LEFT,
                7 => ControllerButton::RIGHT,
                _ => unreachable!(),
            };
        }
    }

    while inputs.len() < frame_count {
        inputs.push(FrameInput::new(controller_state[0], controller_state[1]));
    }
    if inputs.len() != frame_count {
        return Err(FcmError::InvalidHeader(
            "decoded frame count does not match header".to_string(),
        ));
    }
    Ok(inputs)
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, FcmError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| FcmError::InvalidHeader("field offset overflows".to_string()))?;
    let value = bytes
        .get(offset..end)
        .ok_or(FcmError::Truncated { offset })?;
    let value = value
        .try_into()
        .map_err(|_| FcmError::Truncated { offset })?;
    Ok(u32::from_le_bytes(value))
}

fn read_c_string(bytes: &[u8], offset: usize) -> Result<String, FcmError> {
    let tail = bytes.get(offset..).ok_or(FcmError::Truncated { offset })?;
    let end = tail
        .iter()
        .position(|byte| *byte == 0)
        .ok_or(FcmError::InvalidHeader(
            "unterminated text field".to_string(),
        ))?;
    String::from_utf8(tail[..end].to_vec())
        .map_err(|_| FcmError::InvalidHeader("text field is not UTF-8".to_string()))
}

fn cartridge_payload_md5(cartridge: &nes_cartridge::Cartridge) -> [u8; 16] {
    let mut digest = Md5::new();
    digest.update(&cartridge.prg_rom);
    digest.update(&cartridge.chr_rom);
    digest.finalize().into()
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::{fcs_metadata, parse_fcm, FcmError};

    fn synthetic_fcm(data: &[u8], frame_count: u32) -> Vec<u8> {
        let offset = 53usize;
        let mut bytes = vec![0; offset];
        bytes[..4].copy_from_slice(b"FCM\x1A");
        bytes[4..8].copy_from_slice(&2_u32.to_le_bytes());
        bytes[8] = 0x12;
        bytes[0x0C..0x10].copy_from_slice(&frame_count.to_le_bytes());
        bytes[0x14..0x18].copy_from_slice(
            &u32::try_from(data.len())
                .expect("synthetic FCM payload length fits u32")
                .to_le_bytes(),
        );
        bytes[0x1C..0x20].copy_from_slice(
            &u32::try_from(offset)
                .expect("synthetic FCM offset fits u32")
                .to_le_bytes(),
        );
        bytes[0x34] = 0;
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn decodes_toggle_events_and_delta_frames() {
        // Press right at frame 0, release it after two frames.
        let movie = synthetic_fcm(&[0x07, 0x27, 0x02], 3);
        let parsed = parse_fcm(&movie).expect("synthetic FCM parses");
        assert_eq!(parsed.inputs.len(), 3);
        assert_eq!(parsed.inputs[0].port1, nes_core::ControllerButton::RIGHT);
        assert_eq!(parsed.inputs[1].port1, nes_core::ControllerButton::RIGHT);
        assert_eq!(parsed.inputs[2].port1, 0);
    }

    #[test]
    fn retains_initial_power_command_frame_in_legacy_timing() {
        // FCM's declared frame count includes the initial power-command slot.
        // The converted FM2 stream omits that command and may require an
        // explicit empty boot frame to retain the old FCE-Ultra timing.
        let movie = synthetic_fcm(&[0x82, 0x27, 0x01], 3);
        let parsed = parse_fcm(&movie).expect("synthetic startup FCM parses");
        assert_eq!(parsed.inputs.len(), 3);
        assert_eq!(parsed.inputs[0].port1, 0);
        assert_eq!(parsed.inputs[1].port1, nes_core::ControllerButton::RIGHT);
        assert_eq!(parsed.inputs[2].port1, nes_core::ControllerButton::RIGHT);
    }

    #[test]
    fn rejects_savestate_start() {
        let mut movie = synthetic_fcm(&[], 0);
        movie[8] = 0;
        assert!(matches!(
            parse_fcm(&movie),
            Err(FcmError::StartFromSavestate)
        ));
    }

    #[test]
    fn inspects_legacy_fcs_sections_without_applying_them() {
        let mut section = vec![1_u8];
        let fields = [
            (b"PC\0\0".as_slice(), vec![0, 0]),
            (b"RAM\0".as_slice(), vec![0; 8]),
        ];
        let section_size = fields.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
        section.extend_from_slice(
            &u32::try_from(section_size)
                .expect("synthetic FCS section size fits u32")
                .to_le_bytes(),
        );
        for (name, data) in fields {
            section.extend_from_slice(name);
            section.extend_from_slice(
                &u32::try_from(data.len())
                    .expect("synthetic FCS field size fits u32")
                    .to_le_bytes(),
            );
            section.extend_from_slice(&data);
        }
        let total_size = section.len();
        let mut fcs = vec![0; 16];
        fcs[..4].copy_from_slice(b"FCS\xFF");
        fcs[4..8].copy_from_slice(
            &u32::try_from(total_size)
                .expect("synthetic FCS size fits u32")
                .to_le_bytes(),
        );
        fcs[8..12].copy_from_slice(&9_828_u32.to_le_bytes());
        fcs.extend_from_slice(&section);

        let metadata = fcs_metadata(&fcs).expect("synthetic FCS metadata parses");
        assert_eq!(metadata.state_version, 9_828);
        assert_eq!(metadata.total_size, total_size);
        assert_eq!(metadata.sections.len(), 1);
        assert_eq!(metadata.sections[0].kind_name(), "cpu");
        assert_eq!(metadata.sections[0].size, section_size);
        assert_eq!(
            metadata.sections[0]
                .fields
                .iter()
                .map(|field| (field.name.as_str(), field.size))
                .collect::<Vec<_>>(),
            vec![("PC", 2), ("RAM", 8)]
        );
    }
}
