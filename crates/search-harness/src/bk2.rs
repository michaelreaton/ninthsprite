//! BizHawk BK2 movie input-log import.
//!
//! BK2 is a ZIP container. This module intentionally imports only power-on
//! input logs; a BK2 that contains a savestate anchor is reported instead of
//! silently pretending it is a power-on replay.

use std::collections::BTreeMap;
use std::io::{Cursor, Read};

use md5::{Digest, Md5};
use nes_core::{ControllerButton, FrameInput, LegalityMode, Replay, ReplayError, ReplayHeader};
use sha1::Sha1;
use zip::ZipArchive;

use crate::validate_inputs;

/// Parsed BizHawk header and input-log metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bk2Metadata {
    /// Header key/value pairs as written by BizHawk.
    pub header: BTreeMap<String, String>,
    /// Input log key describing the order and grouping of controls.
    pub log_key: String,
    /// Number of frame records in the input log.
    pub frame_count: usize,
    /// Whether the archive contains a savestate anchor.
    pub has_core_state: bool,
}

/// A parsed, portable subset of a BizHawk NES movie.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bk2Movie {
    /// Parsed movie metadata.
    pub metadata: Bk2Metadata,
    /// One pair of controller masks per input-log frame.
    pub inputs: Vec<FrameInput>,
}

/// Errors returned while reading or importing BK2 movies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bk2Error {
    /// The BK2 archive could not be opened.
    Archive(String),
    /// An expected archive member is absent.
    MissingEntry(String),
    /// An archive member is not valid UTF-8 text.
    InvalidUtf8(String),
    /// Header or input-log syntax is malformed.
    InvalidFormat(String),
    /// A savestate-anchored movie cannot be represented by a power-on replay.
    UnsupportedSavestate,
    /// A non-NES or non-standard active input was encountered.
    UnsupportedInput(String),
    /// The BK2 ROM fingerprint does not match the supplied ROM.
    RomFingerprintMismatch {
        /// Fingerprint recorded in Header.txt.
        expected: String,
        /// Fingerprint computed for the supplied ROM.
        actual: String,
    },
    /// The converted input stream violates the requested legality policy.
    Replay(ReplayError),
}

impl std::fmt::Display for Bk2Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Archive(error) => write!(formatter, "BK2 ZIP archive error: {error}"),
            Self::MissingEntry(entry) => write!(formatter, "BK2 archive is missing {entry:?}"),
            Self::InvalidUtf8(entry) => write!(formatter, "BK2 entry {entry:?} is not UTF-8"),
            Self::InvalidFormat(detail) => write!(formatter, "invalid BK2 format: {detail}"),
            Self::UnsupportedSavestate => formatter.write_str(
                "BK2 contains CoreState; savestate-anchored movies need a state adapter before replay",
            ),
            Self::UnsupportedInput(detail) => write!(formatter, "unsupported BK2 input: {detail}"),
            Self::RomFingerprintMismatch { expected, actual } => write!(
                formatter,
                "BK2 ROM fingerprint mismatch: expected {expected}, supplied ROM has {actual}"
            ),
            Self::Replay(error) => write!(formatter, "BK2 replay validation failed: {error}"),
        }
    }
}

impl std::error::Error for Bk2Error {}

/// Parse a BizHawk BK2 ZIP archive into NES controller inputs.
pub fn parse_bk2(bytes: &[u8]) -> Result<Bk2Movie, Bk2Error> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))
        .map_err(|error| Bk2Error::Archive(error.to_string()))?;
    let names: Vec<String> = archive.file_names().map(ToString::to_string).collect();
    let has_core_state = names.iter().any(|name| {
        name.eq_ignore_ascii_case("CoreState")
            || name.eq_ignore_ascii_case("CoreState.bin")
            || name.eq_ignore_ascii_case("Core.bin")
    });
    if has_core_state {
        return Err(Bk2Error::UnsupportedSavestate);
    }
    let header_text = read_entry(&mut archive, "Header.txt")?;
    let input_text = read_entry(&mut archive, "Input Log.txt")?;
    let header = parse_header(&header_text)?;
    let (log_key, inputs) = parse_input_log(&input_text)?;
    Ok(Bk2Movie {
        metadata: Bk2Metadata {
            header,
            log_key,
            frame_count: inputs.len(),
            has_core_state,
        },
        inputs,
    })
}

impl Bk2Movie {
    /// Whether the log was recorded per controller poll (SubNESHawk) rather
    /// than per frame.
    ///
    /// Each line of a per-poll log is a segment that ends at the next
    /// controller latch or frame boundary, whichever comes first, so feeding
    /// one line per frame to a replay would be wrong by construction.
    #[must_use]
    pub fn is_per_poll(&self) -> bool {
        self.metadata
            .header
            .get("Core")
            .is_some_and(|core| core.eq_ignore_ascii_case("SubNESHawk"))
    }

    /// Convert a BK2 input log into a ROM-bound replay.
    pub fn to_replay(
        &self,
        rom_bytes: &[u8],
        legality_mode: LegalityMode,
    ) -> Result<Replay, Bk2Error> {
        verify_rom_fingerprint(&self.metadata.header, rom_bytes)?;
        validate_inputs(&self.inputs, legality_mode).map_err(Bk2Error::Replay)?;
        let cartridge = nes_cartridge::Cartridge::from_bytes(rom_bytes)
            .map_err(|error| Bk2Error::InvalidFormat(error.to_string()))?;
        let author = self
            .metadata
            .header
            .get("Author")
            .cloned()
            .unwrap_or_else(|| "BizHawk BK2 import".to_string());
        let mut header = ReplayHeader {
            version: nes_core::REPLAY_VERSION,
            rom_sha256: nes_cartridge::sha256::sha256(rom_bytes),
            legality_mode,
            initial_seed: 0,
            frame_count: 0,
            author,
            ..ReplayHeader::default()
        };
        header.bind_cartridge(&cartridge);
        Ok(Replay::new(header, self.inputs.clone()))
    }
}

fn read_entry(
    archive: &mut ZipArchive<Cursor<&[u8]>>,
    requested_name: &str,
) -> Result<String, Bk2Error> {
    let mut entry = archive
        .by_name(requested_name)
        .map_err(|_| Bk2Error::MissingEntry(requested_name.to_string()))?;
    let mut bytes = Vec::new();
    entry
        .read_to_end(&mut bytes)
        .map_err(|error| Bk2Error::Archive(error.to_string()))?;
    String::from_utf8(bytes).map_err(|_| Bk2Error::InvalidUtf8(requested_name.to_string()))
}

fn parse_header(text: &str) -> Result<BTreeMap<String, String>, Bk2Error> {
    let mut header = BTreeMap::new();
    for line in text.lines().map(|line| line.trim_end_matches('\r')) {
        if line.is_empty() {
            continue;
        }
        let (key, value) = line.split_once(' ').ok_or_else(|| {
            Bk2Error::InvalidFormat(format!("header line has no value: {line:?}"))
        })?;
        header.insert(key.to_string(), value.trim().to_string());
    }
    Ok(header)
}

fn parse_input_log(text: &str) -> Result<(String, Vec<FrameInput>), Bk2Error> {
    let mut log_key = None;
    let mut inputs = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(value) = line.strip_prefix("LogKey:") {
            log_key = Some(value.to_string());
        }
        if line.starts_with('|') {
            let key = log_key.as_deref().ok_or_else(|| {
                Bk2Error::InvalidFormat("input log frame appeared before LogKey".to_string())
            })?;
            inputs.push(parse_frame(line, key)?);
        }
    }
    let log_key = log_key.ok_or_else(|| Bk2Error::InvalidFormat("missing LogKey".to_string()))?;
    Ok((log_key, inputs))
}

fn parse_frame(line: &str, log_key: &str) -> Result<FrameInput, Bk2Error> {
    let groups = parse_log_groups(log_key)?;
    let mut fields: Vec<&str> = line.split('|').collect();
    if fields.first() == Some(&"") {
        fields.remove(0);
    }
    if fields.last() == Some(&"") {
        fields.pop();
    }
    if fields.len() != groups.len() {
        return Err(Bk2Error::InvalidFormat(format!(
            "frame has {} fields but LogKey describes {} groups",
            fields.len(),
            groups.len()
        )));
    }
    let mut port1 = 0;
    let mut port2 = 0;
    for (field, labels) in fields.iter().zip(groups.iter()) {
        let mut rest: &str = field;
        for label in labels {
            // BizHawk writes an axis control as a right-aligned number
            // terminated by a comma, not as a single column. SubNESHawk's
            // per-poll logs carry one (`Reset Cycle`) in the console group,
            // and a log with a non-zero value asks for a mid-frame reset this
            // importer does not model.
            if is_axis_label(label) {
                let Some((value, tail)) = rest.split_once(',') else {
                    return Err(Bk2Error::InvalidFormat(format!(
                        "frame field {field:?} has no comma-terminated value for axis {label:?}"
                    )));
                };
                if value.trim() != "0" {
                    return Err(Bk2Error::UnsupportedInput(format!(
                        "axis {label:?} holds {:?}; only 0 is supported",
                        value.trim()
                    )));
                }
                rest = tail;
                continue;
            }
            let Some(value) = rest.chars().next() else {
                return Err(Bk2Error::InvalidFormat(format!(
                    "frame field {field:?} has fewer columns than the {} controls LogKey describes",
                    labels.len()
                )));
            };
            rest = &rest[value.len_utf8()..];
            if value == '.' {
                continue;
            }
            match button_for_label(label)? {
                Bk2Button::Port1(button) => port1 |= button,
                Bk2Button::Port2(button) => port2 |= button,
            }
        }
        if !rest.is_empty() {
            return Err(Bk2Error::InvalidFormat(format!(
                "frame field {field:?} has more columns than the {} controls LogKey describes",
                labels.len()
            )));
        }
    }
    Ok(FrameInput::new(port1, port2))
}

/// Whether a LogKey control is a numeric axis rather than a one-column button.
fn is_axis_label(label: &str) -> bool {
    label.trim().eq_ignore_ascii_case("reset cycle")
}

fn parse_log_groups(log_key: &str) -> Result<Vec<Vec<String>>, Bk2Error> {
    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut current = Vec::new();
    for raw_label in log_key.split('|').filter(|label| !label.is_empty()) {
        let starts_group = raw_label.starts_with('#');
        let label = raw_label.trim_start_matches('#').trim();
        if starts_group && !current.is_empty() {
            groups.push(current);
            current = Vec::new();
        }
        current.push(label.to_string());
    }
    if !current.is_empty() {
        groups.push(current);
    }
    if groups.is_empty() {
        return Err(Bk2Error::InvalidFormat(
            "LogKey contains no controls".to_string(),
        ));
    }
    Ok(groups)
}

enum Bk2Button {
    Port1(u8),
    Port2(u8),
}

fn button_for_label(label: &str) -> Result<Bk2Button, Bk2Error> {
    let normalized = label.trim().to_ascii_lowercase();
    if normalized == "power" || normalized == "reset" {
        return Err(Bk2Error::UnsupportedInput(format!(
            "{label:?} is active in a frame; power/reset events are not frame buttons"
        )));
    }
    let (port, button_name) = if let Some(value) = normalized.strip_prefix("p1 ") {
        (1, value)
    } else if let Some(value) = normalized.strip_prefix("p2 ") {
        (2, value)
    } else {
        return Err(Bk2Error::UnsupportedInput(format!(
            "active control {label:?}"
        )));
    };
    let button = match button_name {
        "up" => ControllerButton::UP,
        "down" => ControllerButton::DOWN,
        "left" => ControllerButton::LEFT,
        "right" => ControllerButton::RIGHT,
        "start" => ControllerButton::START,
        "select" => ControllerButton::SELECT,
        "b" => ControllerButton::B,
        "a" => ControllerButton::A,
        _ => {
            return Err(Bk2Error::UnsupportedInput(format!(
                "active control {label:?}"
            )))
        }
    };
    Ok(if port == 1 {
        Bk2Button::Port1(button)
    } else {
        Bk2Button::Port2(button)
    })
}

fn verify_rom_fingerprint(
    header: &BTreeMap<String, String>,
    rom_bytes: &[u8],
) -> Result<(), Bk2Error> {
    let Some(expected) = header.get("SHA1") else {
        return Ok(());
    };
    let expected = expected.trim().to_ascii_uppercase();
    let actual = match expected.len() {
        40 => hex_digest::<20>(Sha1::digest(rom_bytes).as_slice()),
        32 => hex_digest::<16>(Md5::digest(rom_bytes).as_slice()),
        8 => return Ok(()),
        _ => {
            return Err(Bk2Error::InvalidFormat(
                "Header SHA1 must be 8, 32, or 40 hex digits".to_string(),
            ))
        }
    };
    if expected != actual {
        return Err(Bk2Error::RomFingerprintMismatch { expected, actual });
    }
    Ok(())
}

fn hex_digest<const N: usize>(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    debug_assert_eq!(bytes.len(), N);
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0F)]));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::parse_bk2;
    use nes_core::ControllerButton;

    #[test]
    fn parses_standard_nes_bk2_input_log() {
        let bytes = make_zip(
            "MovieVersion BizHawk v2.0\nAuthor test\nPlatform NES\n",
            "[Input]\nLogKey:#Power|Reset|#P1 Up|P1 Down|P1 Left|P1 Right|P1 Start|P1 Select|P1 B|P1 A|\n|..|........|\n|..|...R....|\n",
        );
        let movie = parse_bk2(&bytes).expect("BK2 parses");
        assert_eq!(movie.inputs.len(), 2);
        assert_eq!(movie.inputs[1].port1, 0x80);
        assert_eq!(movie.metadata.frame_count, 2);
    }

    #[test]
    fn parses_subneshawk_per_poll_log_with_reset_cycle_axis() {
        let bytes = make_zip(
            "MovieVersion BizHawk v2.0\nPlatform NES\nCore SubNESHawk\n",
            "[Input]\nLogKey:#Reset Cycle|Power|Reset|#P1 Up|P1 Down|P1 Left|P1 Right|P1 Start|P1 Select|P1 B|P1 A|#P2 Up|P2 Down|P2 Left|P2 Right|P2 Start|P2 Select|P2 B|P2 A|\n|    0,..|........|.......A|\n|    0,..|.....s..|........|\n",
        );
        let movie = parse_bk2(&bytes).expect("per-poll BK2 parses");
        assert!(movie.is_per_poll());
        assert_eq!(movie.inputs.len(), 2);
        assert_eq!(movie.inputs[0].port2, ControllerButton::A);
        assert_eq!(movie.inputs[1].port1, ControllerButton::SELECT);
    }

    #[test]
    fn rejects_nonzero_reset_cycle() {
        let bytes = make_zip(
            "Platform NES\nCore SubNESHawk\n",
            "[Input]\nLogKey:#Reset Cycle|Power|Reset|#P1 Up|P1 Down|P1 Left|P1 Right|P1 Start|P1 Select|P1 B|P1 A|\n|  100,..|........|\n",
        );
        assert!(parse_bk2(&bytes).is_err());
    }

    fn make_zip(header: &str, input_log: &str) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        writer
            .start_file("Header.txt", options)
            .expect("header entry");
        std::io::Write::write_all(&mut writer, header.as_bytes()).expect("header bytes");
        writer
            .start_file("Input Log.txt", options)
            .expect("input entry");
        std::io::Write::write_all(&mut writer, input_log.as_bytes()).expect("input bytes");
        writer.finish().expect("zip finishes").into_inner()
    }
}
