//! FCEUX FM2 movie import and ROM-identity validation.

use md5::{Digest, Md5};
use nes_core::{ControllerButton, FrameInput, LegalityMode, Replay, ReplayError, ReplayHeader};

use crate::validate_inputs;

/// The eight FCEUX button columns, from left to right in an FM2 controller field.
pub const FM2_BUTTON_ORDER: &str = "RLDUTSBA";

/// Parsed FCEUX movie metadata needed for reproducible imports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Fm2Metadata {
    /// FM2 schema version.
    pub version: u32,
    /// FCEUX emulator version recorded by the movie.
    pub emulator_version: Option<String>,
    /// Rerecord count recorded by FCEUX, when present.
    pub rerecord_count: Option<u64>,
    /// Whether the source movie was recorded in PAL mode.
    pub pal: bool,
    /// ROM name recorded by FCEUX, when present.
    pub rom_filename: Option<String>,
    /// MD5 of the PRG/CHR payload recorded by FCEUX, when present.
    pub rom_checksum_md5: Option<[u8; 16]>,
    /// Source comment, when present.
    pub comment: Option<String>,
    /// Configured FCEUX controller type for port 0.
    pub port0: u8,
    /// Configured FCEUX controller type for port 1.
    pub port1: u8,
    /// Configured FCEUX controller type for port 2.
    pub port2: u8,
    /// FCEUX RAM initialization option carried by newer FM2 producers.
    ///
    /// The own core retains unknown options as provenance instead of
    /// silently mapping them to a local RAM policy.
    pub ram_init_option: Option<i64>,
    /// FCEUX RAM initialization seed carried by newer FM2 producers.
    pub ram_init_seed: Option<i64>,
    /// Number of frame records in the movie.
    pub frame_count: usize,
    /// Whether the source contains FCEUX's leading reset command.
    pub starts_from_reset: bool,
}

/// A parsed FM2 input stream before it is bound to a specific ROM image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fm2Movie {
    /// Parsed source metadata.
    pub metadata: Fm2Metadata,
    /// One pair of controller masks per FM2 frame.
    pub inputs: Vec<FrameInput>,
}

/// A validated baseline run that can seed replay or branching search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaselineRun {
    /// SHA-256 digest of the original movie file.
    pub source_sha256: [u8; 32],
    /// Parsed source movie and metadata.
    pub movie: Fm2Movie,
    /// Internal replay with the target ROM fingerprint embedded in its header.
    pub replay: Replay,
}

/// Errors returned while parsing or importing FM2 movies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fm2Error {
    /// The FM2 stream is not valid UTF-8 text.
    InvalidUtf8,
    /// A required or malformed metadata field was encountered.
    InvalidMetadata {
        /// One-based source line number.
        line: usize,
        /// Human-readable parse detail.
        detail: String,
    },
    /// A frame record could not be decoded.
    InvalidFrame {
        /// One-based source line number.
        line: usize,
        /// Human-readable parse detail.
        detail: String,
    },
    /// FM2 contains a non-leading reset/power command that the frame-only
    /// replay format cannot represent.
    UnsupportedCommand {
        /// One-based source line number.
        line: usize,
        /// Command token that cannot be represented in a frame-only replay.
        command: String,
    },
    /// FM2 has a non-empty controller column beyond the two NES ports we model.
    UnsupportedController {
        /// One-based source line number.
        line: usize,
        /// Zero-based controller field index.
        port: usize,
    },
    /// The referenced ROM could not be parsed.
    Rom(String),
    /// The FM2 ROM checksum does not match the supplied ROM's PRG/CHR payload.
    RomChecksumMismatch {
        /// MD5 recorded by FCEUX.
        expected: [u8; 16],
        /// MD5 computed from the supplied ROM PRG/CHR payload.
        actual: [u8; 16],
    },
    /// The converted input stream violates the requested legality policy.
    Replay(ReplayError),
}

impl std::fmt::Display for Fm2Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidUtf8 => formatter.write_str("FM2 movie is not valid UTF-8"),
            Self::InvalidMetadata { line, detail } => {
                write!(formatter, "invalid FM2 metadata on line {line}: {detail}")
            }
            Self::InvalidFrame { line, detail } => {
                write!(formatter, "invalid FM2 frame on line {line}: {detail}")
            }
            Self::UnsupportedCommand { line, command } => {
                write!(
                    formatter,
                    "unsupported FM2 command on line {line}: {command}"
                )
            }
            Self::UnsupportedController { line, port } => {
                write!(
                    formatter,
                    "unsupported FM2 controller port {port} on line {line}"
                )
            }
            Self::Rom(error) => write!(formatter, "ROM parse failed during FM2 import: {error}"),
            Self::RomChecksumMismatch { expected, actual } => write!(
                formatter,
                "FM2 ROM checksum mismatch: expected {}, supplied ROM has {}",
                hex_bytes(expected),
                hex_bytes(actual)
            ),
            Self::Replay(error) => write!(formatter, "FM2 replay validation failed: {error}"),
        }
    }
}

impl std::error::Error for Fm2Error {}

impl From<nes_cartridge::CartridgeError> for Fm2Error {
    fn from(error: nes_cartridge::CartridgeError) -> Self {
        Self::Rom(error.to_string())
    }
}

/// Parse a complete FCEUX FM2 text movie.
pub fn parse_fm2(bytes: &[u8]) -> Result<Fm2Movie, Fm2Error> {
    let text = std::str::from_utf8(bytes).map_err(|_| Fm2Error::InvalidUtf8)?;
    let mut metadata = Fm2Metadata::default();
    let mut inputs = Vec::new();

    let mut initial_startup_seen = false;
    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        if line.starts_with('|') {
            match parse_frame(line, line_number)? {
                ParsedFm2Frame::Input(input) => inputs.push(input),
                ParsedFm2Frame::StartupCommand(command) => {
                    if initial_startup_seen || !inputs.is_empty() {
                        return Err(Fm2Error::UnsupportedCommand {
                            line: line_number,
                            command: command.to_string(),
                        });
                    }
                    initial_startup_seen = true;
                    metadata.starts_from_reset = true;
                    // FCEUX's leading reset/power command occupies the
                    // source frame that the canonical replay consumes while
                    // the CPU is held at reset. Keep that slot so the
                    // following FM2 input records retain their source-frame
                    // indexes and align with FCM imports.
                    inputs.push(FrameInput::new(0, 0));
                }
            }
            continue;
        }
        parse_metadata_line(line, line_number, &mut metadata)?;
    }

    if metadata.version != 3 {
        return Err(Fm2Error::InvalidMetadata {
            line: 1,
            detail: format!("expected FM2 version 3, got {}", metadata.version),
        });
    }
    // FM2 has no savestate-start mode. A valid movie is a power-on/reset
    // recording even when FCEUX omits the optional leading reset command.
    metadata.starts_from_reset = true;
    metadata.frame_count = inputs.len();
    Ok(Fm2Movie { metadata, inputs })
}

impl Fm2Movie {
    /// Convert the movie into a ROM-bound replay, checking FCEUX's payload MD5 and input legality.
    pub fn to_replay(
        &self,
        rom_bytes: &[u8],
        legality_mode: LegalityMode,
    ) -> Result<Replay, Fm2Error> {
        let cartridge = nes_cartridge::Cartridge::from_bytes(rom_bytes)?;
        if let Some(expected) = self.metadata.rom_checksum_md5 {
            let actual = cartridge_payload_md5(&cartridge);
            if expected != actual {
                return Err(Fm2Error::RomChecksumMismatch { expected, actual });
            }
        }
        validate_inputs(&self.inputs, legality_mode).map_err(Fm2Error::Replay)?;
        let author = self
            .metadata
            .comment
            .as_deref()
            .map_or_else(|| "FCEUX FM2 import".to_string(), ToString::to_string);
        let mut header = ReplayHeader {
            version: nes_core::REPLAY_VERSION,
            rom_sha256: nes_cartridge::sha256::sha256(rom_bytes),
            legality_mode,
            initial_seed: 0,
            frame_count: 0,
            author,
            startup_frame_count: if self.metadata.starts_from_reset {
                nes_core::FCEUX_RESET_STARTUP_FRAMES
            } else {
                0
            },
            ..ReplayHeader::default()
        };
        header.bind_cartridge(&cartridge);
        Ok(Replay::new(header, self.inputs.clone()))
    }
}

/// Parse and ROM-bind an FM2 movie into the replay representation used by search.
pub fn import_fm2(
    fm2_bytes: &[u8],
    rom_bytes: &[u8],
    legality_mode: LegalityMode,
) -> Result<BaselineRun, Fm2Error> {
    let movie = parse_fm2(fm2_bytes)?;
    let replay = movie.to_replay(rom_bytes, legality_mode)?;
    Ok(BaselineRun {
        source_sha256: nes_cartridge::sha256::sha256(fm2_bytes),
        movie,
        replay,
    })
}

fn parse_metadata_line(
    line: &str,
    line_number: usize,
    metadata: &mut Fm2Metadata,
) -> Result<(), Fm2Error> {
    let mut parts = line.splitn(2, char::is_whitespace);
    let key = parts.next().unwrap_or_default();
    let value = parts.next().unwrap_or_default().trim();
    let invalid = |detail: &str| Fm2Error::InvalidMetadata {
        line: line_number,
        detail: detail.to_string(),
    };
    match key {
        "version" => {
            metadata.version = value
                .parse()
                .map_err(|_| invalid("version is not a number"))?;
        }
        "emuVersion" => metadata.emulator_version = Some(value.to_string()),
        "rerecordCount" => {
            metadata.rerecord_count = Some(
                value
                    .parse()
                    .map_err(|_| invalid("rerecordCount is not a number"))?,
            );
        }
        "palFlag" => metadata.pal = parse_binary_flag(value).map_err(|detail| invalid(&detail))?,
        "romFilename" => metadata.rom_filename = Some(value.to_string()),
        "romChecksum" => {
            let encoded = value
                .strip_prefix("base64:")
                .ok_or_else(|| invalid("romChecksum must use base64 encoding"))?;
            let decoded = decode_base64(encoded).map_err(|detail| invalid(&detail))?;
            let checksum: [u8; 16] = decoded
                .try_into()
                .map_err(|_| invalid("romChecksum must decode to 16 bytes"))?;
            metadata.rom_checksum_md5 = Some(checksum);
        }
        "comment" => metadata.comment = Some(value.to_string()),
        "port0" => metadata.port0 = parse_number(value, "port0", line_number)?,
        "port1" => metadata.port1 = parse_number(value, "port1", line_number)?,
        "port2" => metadata.port2 = parse_number(value, "port2", line_number)?,
        "RAMInitOption" => {
            metadata.ram_init_option = Some(parse_i64(value, "RAMInitOption", line_number)?);
        }
        "RAMInitSeed" => {
            metadata.ram_init_seed = Some(parse_i64(value, "RAMInitSeed", line_number)?);
        }
        _ => {}
    }
    Ok(())
}

enum ParsedFm2Frame {
    Input(FrameInput),
    StartupCommand(u8),
}

fn parse_frame(line: &str, line_number: usize) -> Result<ParsedFm2Frame, Fm2Error> {
    let fields: Vec<&str> = line.split('|').collect();
    if fields.len() < 4 || fields.first() != Some(&"") {
        return Err(Fm2Error::InvalidFrame {
            line: line_number,
            detail: "expected |command|port0|port1|port2|".to_string(),
        });
    }
    let command = fields[1];
    if command == "1" || command == "2" {
        if fields[2..]
            .iter()
            .any(|field| !field.is_empty() && field.chars().any(|value| value != '.'))
        {
            return Err(Fm2Error::UnsupportedCommand {
                line: line_number,
                command: command.to_string(),
            });
        }
        return Ok(ParsedFm2Frame::StartupCommand(if command == "1" {
            1
        } else {
            2
        }));
    }
    if command != "0" {
        return Err(Fm2Error::UnsupportedCommand {
            line: line_number,
            command: command.to_string(),
        });
    }
    let port1 = parse_buttons(fields[2], line_number, 0)?;
    let port2 = parse_buttons(fields[3], line_number, 1)?;
    for (port, field) in fields.iter().enumerate().skip(4) {
        if !field.is_empty() {
            return Err(Fm2Error::UnsupportedController {
                line: line_number,
                port: port - 1,
            });
        }
    }
    Ok(ParsedFm2Frame::Input(FrameInput::new(port1, port2)))
}

fn parse_buttons(field: &str, line_number: usize, port: usize) -> Result<u8, Fm2Error> {
    if field.is_empty() {
        return Ok(0);
    }
    if field.len() != FM2_BUTTON_ORDER.len() {
        return Err(Fm2Error::InvalidFrame {
            line: line_number,
            detail: format!("port {port} field must contain eight columns"),
        });
    }
    let mut buttons = 0;
    for (index, character) in field.chars().enumerate() {
        if character == '.' {
            continue;
        }
        let mask = match character {
            'R' => ControllerButton::RIGHT,
            'L' => ControllerButton::LEFT,
            'D' => ControllerButton::DOWN,
            'U' => ControllerButton::UP,
            'T' => ControllerButton::START,
            'S' => ControllerButton::SELECT,
            'B' => ControllerButton::B,
            'A' => ControllerButton::A,
            _ => {
                return Err(Fm2Error::InvalidFrame {
                    line: line_number,
                    detail: format!("unknown button {character:?} in port {port}"),
                })
            }
        };
        let expected = FM2_BUTTON_ORDER.as_bytes()[index] as char;
        if character != expected {
            return Err(Fm2Error::InvalidFrame {
                line: line_number,
                detail: format!("button {character:?} is in the wrong FM2 column"),
            });
        }
        buttons |= mask;
    }
    Ok(buttons)
}

fn parse_number(value: &str, key: &str, line_number: usize) -> Result<u8, Fm2Error> {
    value.parse().map_err(|_| Fm2Error::InvalidMetadata {
        line: line_number,
        detail: format!("{key} is not a number"),
    })
}

fn parse_i64(value: &str, key: &str, line_number: usize) -> Result<i64, Fm2Error> {
    value.parse().map_err(|_| Fm2Error::InvalidMetadata {
        line: line_number,
        detail: format!("{key} is not a signed integer"),
    })
}

fn parse_binary_flag(value: &str) -> Result<bool, String> {
    match value {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("flag must be 0 or 1".to_string()),
    }
}

fn decode_base64(value: &str) -> Result<Vec<u8>, String> {
    let mut output = Vec::new();
    let mut accumulator = 0u32;
    let mut bits = 0u8;
    let mut padding = false;
    for character in value.bytes() {
        if character == b'=' {
            padding = true;
            continue;
        }
        if padding {
            return Err("base64 data appears after padding".to_string());
        }
        let digit = match character {
            b'A'..=b'Z' => character - b'A',
            b'a'..=b'z' => character - b'a' + 26,
            b'0'..=b'9' => character - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err("romChecksum contains an invalid base64 character".to_string()),
        };
        accumulator = (accumulator << 6) | u32::from(digit);
        bits += 6;
        while bits >= 8 {
            bits -= 8;
            output.push(
                u8::try_from(accumulator >> bits)
                    .map_err(|_| "base64 decoded byte is out of range".to_string())?,
            );
            if bits == 0 {
                accumulator = 0;
            } else {
                accumulator &= (1 << bits) - 1;
            }
        }
    }
    Ok(output)
}

fn cartridge_payload_md5(cartridge: &nes_cartridge::Cartridge) -> [u8; 16] {
    let mut digest = Md5::new();
    digest.update(&cartridge.prg_rom);
    digest.update(&cartridge.chr_rom);
    digest.finalize().into()
}

fn hex_bytes(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0F)]));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::{import_fm2, parse_fm2};
    use nes_core::{ControllerButton, LegalityMode};

    fn test_rom() -> Vec<u8> {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;
        rom[6] = 1;
        rom[7] = 0;
        rom
    }

    #[test]
    fn parses_fm2_button_columns_and_metadata() {
        let movie = parse_fm2(
            b"version 3\nromFilename test\ncomment sample\nport0 1\nRAMInitOption 0\nRAMInitSeed 1093575532\n|0|RLDUTSBA|||\n|0|........|||\n",
        )
        .expect("FM2 parses");
        assert_eq!(movie.metadata.frame_count, 2);
        assert_eq!(movie.metadata.comment.as_deref(), Some("sample"));
        assert_eq!(movie.metadata.ram_init_option, Some(0));
        assert_eq!(movie.metadata.ram_init_seed, Some(1_093_575_532));
        assert_eq!(movie.inputs[0].port1, 0xFF);
        assert_eq!(movie.inputs[1].port1, 0);
    }

    #[test]
    fn preserves_signed_fceux_ram_init_seed() {
        let movie =
            parse_fm2(b"version 3\nRAMInitOption 0\nRAMInitSeed -2035844826\n|0|........|||\n")
                .expect("FM2 with signed RAM-init seed parses");
        assert_eq!(movie.metadata.ram_init_option, Some(0));
        assert_eq!(movie.metadata.ram_init_seed, Some(-2_035_844_826));
    }

    #[test]
    fn accepts_reset_with_dot_only_controller_fields() {
        let movie = parse_fm2(b"version 3\n|1|........|........||\n|0|........|........||\n")
            .expect("FM2 reset line with dot-only fields parses");
        assert_eq!(movie.metadata.frame_count, 2);
        assert!(movie.metadata.starts_from_reset);
        assert_eq!(movie.inputs[0].port1, 0);
        assert_eq!(movie.inputs[0].port2, 0);
        assert_eq!(movie.inputs[1].port1, 0);
    }

    #[test]
    fn accepts_fceux_power_command_as_initial_startup() {
        let movie = parse_fm2(b"version 3\n|2|........|........||\n|0|........|........||\n")
            .expect("FM2 power line with dot-only fields parses");
        assert_eq!(movie.metadata.frame_count, 2);
        assert!(movie.metadata.starts_from_reset);
        assert_eq!(movie.inputs[0].port1, 0);
        assert_eq!(movie.inputs[0].port2, 0);
        assert_eq!(movie.inputs[1].port1, 0);
    }

    #[test]
    fn rejects_nonleading_fceux_power_command() {
        let error = parse_fm2(b"version 3\n|0|........|........||\n|2|........|........||\n")
            .expect_err("non-leading power must fail closed");
        assert!(matches!(
            error,
            super::Fm2Error::UnsupportedCommand { command, .. } if command == "2"
        ));
    }

    #[test]
    fn imports_and_checks_rom_payload() {
        let rom = test_rom();
        let movie = parse_fm2(b"version 3\n|0|R.......|||\n").expect("FM2 parses");
        let replay = movie
            .to_replay(&rom, LegalityMode::StrictNoContradictoryDirections)
            .expect("ROM-bound replay");
        assert_eq!(replay.inputs[0].port1, ControllerButton::RIGHT);
        assert_eq!(replay.header.startup_frame_count, 2);
        let baseline = import_fm2(
            b"version 3\n|0|R.......|||\n",
            &rom,
            LegalityMode::StrictNoContradictoryDirections,
        )
        .expect("baseline import");
        assert_eq!(baseline.replay.inputs, replay.inputs);
        assert_eq!(baseline.source_sha256.len(), 32);
    }

    #[test]
    fn rejects_opposing_directions_under_strict_policy() {
        let movie = parse_fm2(b"version 3\n|0|RL......|||\n").expect("FM2 parses");
        let error = movie
            .to_replay(&test_rom(), LegalityMode::StrictNoContradictoryDirections)
            .expect_err("opposing directions rejected");
        assert!(error.to_string().contains("illegal controller input"));
    }
}
