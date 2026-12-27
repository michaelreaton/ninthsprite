//! Manifest-driven conformance execution for the nes-test-roms collection.
//!
//! The upstream `test_roms.xml` file is intentionally treated as input data,
//! not as an authority on whether this emulator passed.  The runner executes
//! each ROM, records the ROM's own status/serial/screen result, and optionally
//! compares captured indexed frames against the manifest's video hash. The
//! historical any-frame result and the stricter final-frame result are both
//! reported explicitly.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use base64::{engine::general_purpose, Engine as _};
use nes_core::{
    ApuRegion, ExecutionEngine, FrameBuffer, LegalityMode, MapperProfile, NesMachine,
    PpuPowerOnProfile,
};
use serde::Serialize;
use sha1::{Digest, Sha1};

use crate::blargg::{run_blargg_with_input, BlarggOutcome};
use crate::dmc::run_dmc_fixture_with_engine;

const FRAME_CYCLES_NTSC: u64 = 29_780;
const FRAME_CYCLES_PAL: u64 = 33_247;
const STATUS_RUN_MARGIN: u64 = 1_000_000;
const LONG_STATUS_BUDGETS: &[u64] = &[10_000_000, 60_000_000, 120_000_000];
const DMC_FIXTURE_BUDGET: u64 = 12_000_000;
const MAX_TEXT_LENGTH: usize = 512;

/// One `<test>` entry from `test_roms.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestTestCase {
    /// Optional human-readable input/profile description.
    pub testnotes: String,
    /// ROM path relative to the manifest directory.
    pub filename: String,
    /// `ntsc` or `pal`.
    pub system: String,
    /// Number of frames used by the manifest's video oracle.
    pub runframes: u64,
    /// Historical upstream result; never used as this emulator's result.
    pub declared_result: String,
    /// Historical upstream failure description.
    pub failcomment: String,
    /// Expected upstream video hash, if present.
    pub tvsha1: Option<String>,
    /// Base64-encoded timestamped controller records.
    pub recordedinput: RecordedInput,
}

/// A timestamped controller input record from the manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordedInputEvent {
    /// Absolute machine CPU-cycle timestamp from the manifest record.
    pub cpu_cycle: u32,
    /// Raw port-1 button mask.
    pub port1: u8,
}

/// Decoded `recordedinput` data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedInput {
    events: Vec<RecordedInputEvent>,
    next_event: usize,
    illegal_events: Vec<(usize, u8)>,
}

impl RecordedInput {
    /// Decode the five-byte `(u32 little-endian timestamp, port-1 mask)`
    /// records used by the manifest.
    pub fn decode(encoded: &str) -> Result<Self, SuiteError> {
        let encoded = encoded.trim();
        if encoded.is_empty() {
            return Ok(Self {
                events: Vec::new(),
                next_event: 0,
                illegal_events: Vec::new(),
            });
        }

        let bytes = general_purpose::STANDARD
            .decode(encoded)
            .map_err(|error| SuiteError::InvalidRecordedInput(error.to_string()))?;
        if bytes.len() % 5 != 0 {
            return Err(SuiteError::InvalidRecordedInput(format!(
                "decoded length {} is not a multiple of five",
                bytes.len()
            )));
        }

        let mut events = Vec::with_capacity(bytes.len() / 5);
        let mut illegal_events = Vec::new();
        let mut previous_cycle = None;
        for (index, record) in bytes.chunks_exact(5).enumerate() {
            let cpu_cycle = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
            if previous_cycle.is_some_and(|previous| cpu_cycle < previous) {
                return Err(SuiteError::InvalidRecordedInput(format!(
                    "timestamp decreases at record {index}: {} after {}",
                    cpu_cycle,
                    previous_cycle.unwrap_or_default()
                )));
            }
            previous_cycle = Some(cpu_cycle);
            let port1 = record[4];
            if !LegalityMode::PHYSICAL_CONTROLLER.is_valid(port1) {
                illegal_events.push((index, port1));
            }
            events.push(RecordedInputEvent { cpu_cycle, port1 });
        }

        Ok(Self {
            events,
            next_event: 0,
            illegal_events,
        })
    }

    /// Return all decoded events.
    #[must_use]
    pub fn events(&self) -> &[RecordedInputEvent] {
        &self.events
    }

    /// Return the raw masks that violate the physical controller policy.
    #[must_use]
    pub fn illegal_events(&self) -> &[(usize, u8)] {
        &self.illegal_events
    }

    /// Reset the replay cursor for a fresh machine power-on.
    pub fn reset(&mut self) {
        self.next_event = 0;
    }

    /// Apply every input event whose timestamp has been reached at the next
    /// CPU instruction boundary. The core remains deterministic and the
    /// callback path is absent from ordinary emulation runs.
    pub fn apply_due(&mut self, machine: &mut NesMachine) {
        let cycle = machine.state.timing.cpu_cycles;
        while let Some(event) = self.events.get(self.next_event) {
            if u64::from(event.cpu_cycle) > cycle {
                break;
            }
            machine.set_controller_buttons(event.port1, 0);
            self.next_event += 1;
        }
    }
}

/// Run options for a manifest conformance pass.
#[derive(Debug, Clone, Default)]
// These independent switches intentionally form the narrow CLI/report
// contract: callers can request capture, final-frame matching, historical
// manifest matching, and strict input policy in any combination.
#[allow(clippy::struct_excessive_bools)]
pub struct SuiteOptions {
    /// CPU execution engine used for every NES case.
    pub execution_engine: ExecutionEngine,
    /// Only run cases whose filename or test notes contain this string.
    pub only: Option<String>,
    /// Capture frames and compare them to the manifest's `tvsha1` when present.
    pub video: bool,
    /// Require the final indexed frame to match `tvsha1` in addition to the
    /// ROM protocol. This is deliberately stricter than the historical
    /// manifest contract and is useful for detecting late-frame drift.
    pub require_video: bool,
    /// Require the manifest's `tvsha1` to occur in at least one captured frame.
    /// This is the historical upstream contract: `runframes` is a search
    /// window, not necessarily a promise that the final frame is the one that
    /// was hashed when the manifest was generated.
    pub require_manifest_video: bool,
    /// Optional directory for one JSON evidence file per captured case.
    pub video_report: Option<PathBuf>,
    /// Optional directory for raw RGB PPM frames from captured cases.
    pub video_dump: Option<PathBuf>,
}

/// Per-case result returned by a manifest run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuiteCaseReport {
    /// Case identity, including notes when duplicate filenames exist.
    pub name: String,
    /// ROM path.
    pub filename: String,
    /// Result classification.
    pub result: SuiteCaseResult,
    /// ROM protocol outcome summary.
    pub protocol: String,
    /// Actual indexed-frame SHA-1 when video execution was requested.
    pub actual_video_sha1: Option<String>,
    /// Expected manifest SHA-1, when present.
    pub expected_video_sha1: Option<String>,
    /// Number of decoded input records.
    pub input_events: usize,
    /// Number of physically impossible input records.
    pub illegal_input_events: usize,
}

/// Case-level result classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuiteCaseResult {
    /// The ROM reported success.
    Passed,
    /// The ROM reported a failure, could not run, or missed a picture the
    /// caller required.
    Failed,
    /// The ROM reports nothing and only draws a picture. The manifest has a
    /// hash of another emulator's picture, which is a comparison rather than
    /// a verdict: a difference of one pixel, or of one animation frame,
    /// changes the hash.
    PictureOnly {
        /// Whether any captured frame was identical to the recorded one.
        matches: bool,
    },
}

impl SuiteCaseResult {
    /// Whether the case is a passing conformance result.
    #[must_use]
    pub const fn passed(self) -> bool {
        matches!(self, Self::Passed)
    }
}

/// Aggregate manifest result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuiteReport {
    /// All executed/blocked case reports.
    pub cases: Vec<SuiteCaseReport>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProtocolReport {
    passed: bool,
    supported: bool,
    summary: String,
}

impl SuiteReport {
    /// Number of passing cases.
    #[must_use]
    pub fn passed_count(&self) -> usize {
        self.cases
            .iter()
            .filter(|case| case.result.passed())
            .count()
    }

    /// Number of failing cases.
    #[must_use]
    pub fn failed_count(&self) -> usize {
        self.count(SuiteCaseResult::Failed)
    }

    /// Number of picture-only cases that do or do not match the recording.
    #[must_use]
    pub fn picture_count(&self, matches: bool) -> usize {
        self.count(SuiteCaseResult::PictureOnly { matches })
    }

    fn count(&self, result: SuiteCaseResult) -> usize {
        self.cases
            .iter()
            .filter(|case| case.result == result)
            .count()
    }
}

/// Errors from parsing or executing the conformance manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SuiteError {
    /// Filesystem error.
    Io(String),
    /// XML/manifest structure error.
    InvalidManifest(String),
    /// Base64/input record error.
    InvalidRecordedInput(String),
    /// ROM loading or profile error.
    Rom(String),
}

impl fmt::Display for SuiteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "manifest I/O error: {error}"),
            Self::InvalidManifest(error) => write!(formatter, "invalid manifest: {error}"),
            Self::InvalidRecordedInput(error) => {
                write!(formatter, "invalid recorded input: {error}")
            }
            Self::Rom(error) => write!(formatter, "ROM execution error: {error}"),
        }
    }
}

impl std::error::Error for SuiteError {}

/// Load the compact XML schema used by the test-ROM manifest.
pub fn load_manifest<P: AsRef<Path>>(path: P) -> Result<Vec<ManifestTestCase>, SuiteError> {
    let path = path.as_ref();
    let xml = fs::read_to_string(path).map_err(|error| SuiteError::Io(error.to_string()))?;
    let mut cases = Vec::new();
    let mut cursor = 0;
    while let Some(relative_start) = xml[cursor..].find("<test ") {
        let start = cursor + relative_start;
        let open_end = xml[start..]
            .find('>')
            .map(|offset| start + offset)
            .ok_or_else(|| SuiteError::InvalidManifest("unterminated <test> tag".to_string()))?;
        let close_tag = "</test>";
        let close_start = xml[open_end + 1..]
            .find(close_tag)
            .map(|offset| open_end + 1 + offset)
            .ok_or_else(|| SuiteError::InvalidManifest("missing </test>".to_string()))?;
        let attributes = &xml[start..=open_end];
        let body = &xml[open_end + 1..close_start];

        let filename = required_attribute(attributes, "filename")?;
        let system = required_attribute(attributes, "system")?.to_ascii_lowercase();
        if system != "ntsc" && system != "pal" {
            return Err(SuiteError::InvalidManifest(format!(
                "{filename}: unsupported system {system}"
            )));
        }
        let runframes = required_attribute(attributes, "runframes")?
            .parse::<u64>()
            .map_err(|error| {
                SuiteError::InvalidManifest(format!("{filename}: invalid runframes: {error}"))
            })?;
        if runframes == 0 {
            return Err(SuiteError::InvalidManifest(format!(
                "{filename}: runframes must be positive"
            )));
        }

        let recordedinput =
            RecordedInput::decode(child_text(body, "recordedinput")?.as_deref().unwrap_or(""))?;
        cases.push(ManifestTestCase {
            testnotes: attribute(attributes, "testnotes").unwrap_or_default(),
            filename,
            system,
            runframes,
            declared_result: attribute(attributes, "testresult").unwrap_or_default(),
            failcomment: attribute(attributes, "failcomment").unwrap_or_default(),
            tvsha1: child_text(body, "tvsha1")?.filter(|text| !text.is_empty()),
            recordedinput,
        });
        cursor = close_start + close_tag.len();
    }

    if cases.is_empty() {
        return Err(SuiteError::InvalidManifest(
            "manifest contains no <test> cases".to_string(),
        ));
    }
    Ok(cases)
}

/// Execute all selected manifest cases.
// Keep case selection, protocol execution, video-oracle policy, and report
// construction together so the pass/fail precedence remains auditable.
#[allow(clippy::too_many_lines)]
pub fn run_manifest<P: AsRef<Path>>(
    manifest_path: P,
    options: &SuiteOptions,
) -> Result<SuiteReport, SuiteError> {
    let manifest_path = manifest_path.as_ref();
    let cases = load_manifest(manifest_path)?;
    let root = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut reports = Vec::new();
    if let Some(report_dir) = &options.video_report {
        fs::create_dir_all(report_dir).map_err(|error| SuiteError::Io(error.to_string()))?;
    }
    if let Some(dump_dir) = &options.video_dump {
        fs::create_dir_all(dump_dir).map_err(|error| SuiteError::Io(error.to_string()))?;
    }

    for (case_index, case) in cases.into_iter().enumerate() {
        if options
            .only
            .as_ref()
            .is_some_and(|only| !case.filename.contains(only) && !case.testnotes.contains(only))
        {
            continue;
        }

        let case_name = if case.testnotes.is_empty() {
            case.filename.clone()
        } else {
            format!("{} [{}]", case.filename, case.testnotes)
        };
        let input_events = case.recordedinput.events().len();
        let illegal_input_events = case.recordedinput.illegal_events().len();
        let Some(rom_path) = resolve_rom_path(root, &case.filename) else {
            reports.push(SuiteCaseReport {
                name: case_name,
                filename: case.filename,
                result: SuiteCaseResult::Failed,
                protocol: "missing ROM file".to_string(),
                actual_video_sha1: None,
                expected_video_sha1: case.tvsha1,
                input_events,
                illegal_input_events,
            });
            continue;
        };
        let protocol_report = match run_protocol(&rom_path, &case, options.execution_engine) {
            Ok(report) => report,
            Err(error) => {
                reports.push(SuiteCaseReport {
                    name: case_name,
                    filename: case.filename,
                    result: SuiteCaseResult::Failed,
                    protocol: error.to_string(),
                    actual_video_sha1: None,
                    expected_video_sha1: case.tvsha1,
                    input_events,
                    illegal_input_events,
                });
                continue;
            }
        };
        let protocol_passed = protocol_report.passed;
        let protocol_supported = protocol_report.supported;
        let protocol = protocol_report.summary;

        // The upstream suite uses the video oracle for ROMs that do not expose
        // a machine-readable status protocol. Keep it opt-in for ordinary
        // protocol cases because it is an additional full-frame pass, but do
        // not allow a protocol-less ROM to remain "unsupported" when it has a
        // declared frame oracle. Explicit video gates always force capture.
        let should_run_video = options.video
            || options.require_video
            || options.require_manifest_video
            || !protocol_supported;
        let (actual_video_sha1, final_video_match, matching_frame) = if should_run_video {
            let mut video_machine = build_machine(&rom_path, &case, options.execution_engine)?;
            // The recorded frames start from the palette a real console was
            // seen to power on with.
            video_machine.ppu_power_on_profile = PpuPowerOnProfile::BlarggPalette;
            video_machine.frame_buffer.enable_tv_capture();
            let mut video_input = case.recordedinput.clone();
            video_input.reset();
            let video = run_video_frames(
                &mut video_machine,
                case.runframes,
                &mut video_input,
                case.tvsha1.as_deref(),
                options.video_dump.as_deref(),
                case_index,
                &case.filename,
            )
            .map_err(|error| SuiteError::Rom(format!("{}: {error}", rom_path.display())))?;
            if let Some(report_dir) = &options.video_report {
                write_video_report(
                    report_dir,
                    case_index,
                    &case_name,
                    &case.filename,
                    case.tvsha1.as_deref(),
                    &video,
                )?;
            }
            let final_match = case.tvsha1.as_deref() == Some(video.final_sha1.as_str());
            (
                Some(video.final_sha1),
                Some(final_match),
                video.matching_frame,
            )
        } else {
            (None, None, None)
        };
        let manifest_video_match = matching_frame.is_some();

        let result = if (options.require_video && final_video_match != Some(true))
            || (options.require_manifest_video && !manifest_video_match)
        {
            SuiteCaseResult::Failed
        } else if !protocol_supported {
            SuiteCaseResult::PictureOnly {
                matches: manifest_video_match,
            }
        } else if protocol_passed {
            SuiteCaseResult::Passed
        } else {
            SuiteCaseResult::Failed
        };
        let protocol = if final_video_match == Some(true) {
            if let Some(frame) = matching_frame {
                format!("{protocol}; tvsha1_final_match; tvsha1_match_frame={frame}")
            } else {
                format!("{protocol}; tvsha1_final_match")
            }
        } else if let Some(frame) = matching_frame {
            // Keep the stronger final-frame evidence visible even when the
            // historical any-frame manifest oracle matches.
            format!("{protocol}; tvsha1_intermediate_match_frame={frame}; tvsha1_final_mismatch")
        } else if should_run_video && case.tvsha1.is_some() {
            format!("{protocol}; tvsha1_final_mismatch")
        } else {
            protocol
        };
        reports.push(SuiteCaseReport {
            name: case_name,
            filename: case.filename,
            result,
            protocol,
            actual_video_sha1,
            expected_video_sha1: case.tvsha1,
            input_events,
            illegal_input_events,
        });
    }

    if reports.is_empty() {
        return Err(SuiteError::InvalidManifest(
            "selection matched no test cases".to_string(),
        ));
    }
    Ok(SuiteReport { cases: reports })
}

fn resolve_rom_path(root: &Path, filename: &str) -> Option<PathBuf> {
    let direct = root.join(filename);
    if direct.is_file() {
        return Some(direct);
    }

    // The upstream manifest was written on a case-insensitive filesystem.
    let upper_extension = direct.with_extension("NES");
    if upper_extension.is_file() {
        return Some(upper_extension);
    }

    // It also names this ROM by a directory it no longer lives in.
    if filename == "other/litewall5.nes" {
        let moved = root.join("blargg_litewall/litewall5.nes");
        if moved.is_file() {
            return Some(moved);
        }
    }
    None
}

fn run_protocol(
    rom_path: &Path,
    case: &ManifestTestCase,
    execution_engine: ExecutionEngine,
) -> Result<ProtocolReport, SuiteError> {
    if case.filename.starts_with("dmc_tests/") {
        let result = run_dmc_fixture_with_engine(rom_path, DMC_FIXTURE_BUDGET, execution_engine)
            .map_err(|error| SuiteError::Rom(format!("{}: {error}", rom_path.display())))?;
        return Ok(ProtocolReport {
            passed: result.passed,
            supported: true,
            summary: format!(
                "dmc_status={} cycles={} events={} evidence={}",
                if result.passed { "00" } else { "01" },
                result.cpu_cycles,
                result.event_count,
                result.evidence
            ),
        });
    }

    if case.filename == "other/nestest.nes" {
        let mut input = case.recordedinput.clone();
        let trace = run_nestest_trace(
            rom_path,
            &rom_path.with_extension("log"),
            &mut input,
            execution_engine,
        )?;
        return Ok(ProtocolReport {
            passed: trace.passed,
            supported: true,
            summary: format!(
                "nestest_trace={} instructions={} evidence={}",
                if trace.passed { "passed" } else { "failed" },
                trace.instructions,
                trace.evidence
            ),
        });
    }

    let base_budget = case
        .runframes
        .saturating_mul(if case.system == "pal" {
            FRAME_CYCLES_PAL
        } else {
            FRAME_CYCLES_NTSC
        })
        .saturating_add(STATUS_RUN_MARGIN);
    let budgets = protocol_budgets(&case.filename, base_budget);
    let mut last_outcome = None;
    for max_cpu_cycles in budgets {
        let mut machine = build_machine(rom_path, case, execution_engine)?;
        let mut input = case.recordedinput.clone();
        input.reset();
        let outcome = run_blargg_with_input(&mut machine, max_cpu_cycles, |machine| {
            input.apply_due(machine);
        });
        let retry = matches!(
            outcome,
            BlarggOutcome::TimedOut { .. } | BlarggOutcome::SignatureMissing { .. }
        );
        last_outcome = Some(outcome);
        if !retry {
            break;
        }
    }

    let outcome = last_outcome.ok_or_else(|| {
        SuiteError::Rom(format!(
            "{}: no protocol budget was attempted",
            rom_path.display()
        ))
    })?;
    Ok(ProtocolReport {
        passed: outcome.passed(),
        supported: !matches!(outcome, BlarggOutcome::SignatureMissing { .. }),
        summary: summarize_outcome(&outcome),
    })
}

fn protocol_budgets(filename: &str, base_budget: u64) -> Vec<u64> {
    let mut budgets = vec![base_budget.max(1)];
    if !needs_long_status_budget(filename) {
        return budgets;
    }
    for budget in LONG_STATUS_BUDGETS {
        if *budget > budgets.last().copied().unwrap_or_default() {
            budgets.push(*budget);
        }
    }
    budgets
}

fn needs_long_status_budget(filename: &str) -> bool {
    !matches!(
        filename.split('/').next(),
        Some(
            "dpcmletterbox"
                | "exram"
                | "full_palette"
                | "other"
                | "scanline"
                | "scrolltest"
                | "stomper"
                | "stress"
        )
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NestestTraceReport {
    passed: bool,
    instructions: usize,
    evidence: String,
}

fn run_nestest_trace(
    rom_path: &Path,
    log_path: &Path,
    input: &mut RecordedInput,
    execution_engine: ExecutionEngine,
) -> Result<NestestTraceReport, SuiteError> {
    let log = fs::read_to_string(log_path)
        .map_err(|error| SuiteError::Io(format!("{}: {error}", log_path.display())))?;
    let mut machine = NesMachine::from_file(rom_path)
        .map_err(|error| SuiteError::Rom(format!("{}: {error}", rom_path.display())))?;
    machine
        .set_execution_engine(execution_engine)
        .map_err(|error| SuiteError::Rom(error.to_string()))?;
    machine.reset();
    machine.state.cpu.pc = 0xC000;
    input.reset();

    let mut instructions = 0_usize;
    for (line_number, line) in log.lines().enumerate() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 5 {
            continue;
        }
        let expected_pc = parse_trace_hex(&tokens, 0, line_number, "PC")?;
        let expected_opcode = u8::try_from(parse_trace_hex(&tokens, 1, line_number, "opcode")?)
            .map_err(|error| {
                SuiteError::InvalidManifest(format!(
                    "nestest line {} opcode is not a byte: {error}",
                    line_number + 1
                ))
            })?;
        let expected_cycles = parse_trace_decimal(&tokens, "CYC:", line_number)?;
        let expected_a = parse_trace_field(&tokens, "A:", line_number)?;
        let expected_x = parse_trace_field(&tokens, "X:", line_number)?;
        let expected_y = parse_trace_field(&tokens, "Y:", line_number)?;
        let expected_status = parse_trace_field(&tokens, "P:", line_number)?;
        let expected_sp = parse_trace_field(&tokens, "SP:", line_number)?;

        input.apply_due(&mut machine);
        let actual = (
            machine.state.cpu.pc,
            machine.state.cpu.a,
            machine.state.cpu.x,
            machine.state.cpu.y,
            machine.state.cpu.status,
            machine.state.cpu.sp,
            machine.state.timing.cpu_cycles,
        );
        let expected = (
            expected_pc,
            expected_a,
            expected_x,
            expected_y,
            expected_status,
            expected_sp,
            expected_cycles,
        );
        if actual != expected {
            return Ok(NestestTraceReport {
                passed: false,
                instructions,
                evidence: format!(
                    "line={} expected={expected:?} actual={actual:?}",
                    line_number + 1
                ),
            });
        }

        let step = machine.step_instruction();
        if step.opcode != expected_opcode {
            return Ok(NestestTraceReport {
                passed: false,
                instructions,
                evidence: format!(
                    "line={} expected_opcode={expected_opcode:02X} actual_opcode={:02X}",
                    line_number + 1,
                    step.opcode
                ),
            });
        }
        instructions += 1;
    }

    Ok(NestestTraceReport {
        passed: true,
        instructions,
        evidence: "every logged register, cycle, PC, and opcode matched".to_string(),
    })
}

fn parse_trace_hex(
    tokens: &[&str],
    index: usize,
    line_number: usize,
    field: &str,
) -> Result<u16, SuiteError> {
    let token = tokens.get(index).ok_or_else(|| {
        SuiteError::InvalidManifest(format!("nestest line {} missing {field}", line_number + 1))
    })?;
    u16::from_str_radix(token, 16).map_err(|error| {
        SuiteError::InvalidManifest(format!(
            "nestest line {} invalid {field} {token}: {error}",
            line_number + 1
        ))
    })
}

fn parse_trace_field(tokens: &[&str], prefix: &str, line_number: usize) -> Result<u8, SuiteError> {
    let token = tokens
        .iter()
        .find(|token| token.starts_with(prefix))
        .ok_or_else(|| {
            SuiteError::InvalidManifest(format!(
                "nestest line {} missing {prefix}",
                line_number + 1
            ))
        })?;
    let value = token.trim_start_matches(prefix);
    u8::from_str_radix(value, 16).map_err(|error| {
        SuiteError::InvalidManifest(format!(
            "nestest line {} invalid {prefix}{value}: {error}",
            line_number + 1
        ))
    })
}

fn parse_trace_decimal(
    tokens: &[&str],
    prefix: &str,
    line_number: usize,
) -> Result<u64, SuiteError> {
    let token = tokens
        .iter()
        .find(|token| token.starts_with(prefix))
        .ok_or_else(|| {
            SuiteError::InvalidManifest(format!(
                "nestest line {} missing {prefix}",
                line_number + 1
            ))
        })?;
    let value = token.trim_start_matches(prefix);
    value.parse::<u64>().map_err(|error| {
        SuiteError::InvalidManifest(format!(
            "nestest line {} invalid {prefix}{value}: {error}",
            line_number + 1
        ))
    })
}

fn build_machine(
    path: &Path,
    case: &ManifestTestCase,
    execution_engine: ExecutionEngine,
) -> Result<NesMachine, SuiteError> {
    let mapper_profile = mapper_profile(&case.filename);
    let region = if case.system == "pal" {
        ApuRegion::Pal
    } else {
        ApuRegion::Ntsc
    };
    let ppu_profile = if case.filename.contains("power_up_palette") {
        PpuPowerOnProfile::BlarggPalette
    } else {
        PpuPowerOnProfile::Generic
    };
    let mut machine =
        NesMachine::from_file_with_profiles(path, mapper_profile, region, ppu_profile)
            .map_err(|error| SuiteError::Rom(format!("{}: {error}", path.display())))?;
    machine
        .set_execution_engine(execution_engine)
        .map_err(|error| SuiteError::Rom(error.to_string()))?;
    Ok(machine)
}

fn mapper_profile(filename: &str) -> MapperProfile {
    if filename.contains("mmc3_irq_tests/5.") {
        MapperProfile::Mmc3RevisionA
    } else if filename.contains("mmc3_irq_tests/6.") {
        MapperProfile::Mmc3RevisionB
    } else if filename.contains("mmc3_test/6-") {
        MapperProfile::Mmc6
    } else {
        MapperProfile::Auto
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VideoRunReport {
    final_sha1: String,
    matching_frame: Option<u64>,
    frame_hashes: Vec<VideoFrameHash>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct VideoFrameHash {
    frame: u64,
    sha1: String,
}

#[derive(Debug, Serialize)]
struct VideoEvidence<'a> {
    case_index: usize,
    name: &'a str,
    filename: &'a str,
    expected_sha1: Option<&'a str>,
    final_sha1: &'a str,
    matching_frame: Option<u64>,
    frames: &'a [VideoFrameHash],
}

/// Run a case for its manifest frame count and hash every completed frame.
///
/// The manifest's hashes were recorded from another emulator's output, so a
/// match is good evidence and a mismatch is not proof of an error.
fn run_video_frames(
    machine: &mut NesMachine,
    frames: u64,
    input: &mut RecordedInput,
    expected_sha1: Option<&str>,
    video_dump: Option<&Path>,
    case_index: usize,
    filename: &str,
) -> Result<VideoRunReport, String> {
    machine.reset();
    input.reset();
    let mut final_sha1 = None;
    let mut matching_frame = None;
    let mut frame_hashes = Vec::with_capacity(usize::try_from(frames).unwrap_or(0));
    for _ in 0..frames {
        let target_frame = machine.state.ppu.frame.saturating_add(1);
        while machine.state.ppu.frame < target_frame && !machine.state.cpu.halted {
            input.apply_due(machine);
            machine.step_instruction();
        }
        if machine.state.cpu.halted {
            return Err(format!(
                "CPU halted before frame {} (PC={:04X})",
                target_frame, machine.state.cpu.pc
            ));
        }
        let hash = tv_sha1_completed(machine.frame_buffer());
        if let Some(dump_dir) = video_dump {
            let pixels = machine
                .frame_buffer()
                .completed_tv_pixels()
                .ok_or_else(|| "video dump requested without TV capture".to_string())?;
            write_video_dump_frame(dump_dir, case_index, filename, target_frame, pixels)?;
        }
        frame_hashes.push(VideoFrameHash {
            frame: target_frame,
            sha1: hash.clone(),
        });
        if expected_sha1.is_some_and(|expected| expected == hash) && matching_frame.is_none() {
            matching_frame = Some(target_frame);
        }
        final_sha1 = Some(hash);
    }
    Ok(VideoRunReport {
        final_sha1: final_sha1.unwrap_or_else(|| tv_sha1_completed(machine.frame_buffer())),
        matching_frame,
        frame_hashes,
    })
}

fn write_video_dump_frame(
    dump_dir: &Path,
    case_index: usize,
    filename: &str,
    frame: u64,
    pixels: &[u16],
) -> Result<(), String> {
    let mut ppm = Vec::with_capacity(15 + pixels.len() * 3);
    ppm.extend_from_slice(b"P6\n256 240\n255\n");
    for &tv_color in pixels {
        ppm.extend_from_slice(&tv_rgb(tv_color));
    }
    let stem = filename
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .collect::<String>();
    let path = dump_dir.join(format!("{case_index:03}-{stem}-frame-{frame:04}.ppm"));
    fs::write(path, ppm).map_err(|error| error.to_string())
}

fn write_video_report(
    report_dir: &Path,
    case_index: usize,
    name: &str,
    filename: &str,
    expected_sha1: Option<&str>,
    video: &VideoRunReport,
) -> Result<(), SuiteError> {
    let evidence = VideoEvidence {
        case_index,
        name,
        filename,
        expected_sha1,
        final_sha1: &video.final_sha1,
        matching_frame: video.matching_frame,
        frames: &video.frame_hashes,
    };
    let json = serde_json::to_vec_pretty(&evidence)
        .map_err(|error| SuiteError::Io(format!("video report serialization failed: {error}")))?;
    let stem = filename
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .collect::<String>();
    let path = report_dir.join(format!("{case_index:03}-{stem}.json"));
    fs::write(path, json).map_err(|error| SuiteError::Io(error.to_string()))
}

fn summarize_outcome(outcome: &BlarggOutcome) -> String {
    let summary = match outcome {
        BlarggOutcome::Completed {
            status,
            text,
            cpu_cycles,
            resets,
        } => format!("status={status:02X} cycles={cpu_cycles} resets={resets} text={text}"),
        BlarggOutcome::LegacyCompleted {
            result,
            cpu_cycles,
        } => format!("legacy={result:02X} cycles={cpu_cycles}"),
        BlarggOutcome::SerialCompleted {
            status,
            text,
            cpu_cycles,
        } => format!("serial={status:02X} cycles={cpu_cycles} text={text}"),
        BlarggOutcome::ScreenCompleted {
            status,
            text,
            cpu_cycles,
        } => format!("screen={status:02X} cycles={cpu_cycles} text={text}"),
        BlarggOutcome::SignatureMissing {
            cpu_cycles,
            pc,
            serial_text,
            screen_text,
        } => format!(
            "signature-missing cycles={cpu_cycles} pc={pc:04X} serial={serial_text} screen={screen_text}"
        ),
        BlarggOutcome::TimedOut {
            status,
            text,
            cpu_cycles,
        } => format!("timed-out status={status:02X} cycles={cpu_cycles} text={text}"),
    };
    truncate(&summary, MAX_TEXT_LENGTH)
}

fn sha1_base64(bytes: &[u8]) -> String {
    general_purpose::STANDARD.encode(Sha1::digest(bytes))
}

/// Return the video hash used by the historical `test_roms.xml` oracle.
///
/// The upstream runner hashes every 256x240 frame as RGBA8888 and accepts a
/// match on any frame through `runframes`. Its default palette is the
/// long-standing "de facto" 2C02 palette rather than this emulator's compact
/// indexed presentation palette, so the conversion is kept local to the
/// conformance oracle and never changes normal rendering or replay state.
fn tv_sha1(frame: &FrameBuffer) -> String {
    if let Some(tv_pixels) = frame.tv_pixels() {
        return tv_sha1_pixels(tv_pixels);
    }
    let mut rgba = Vec::with_capacity(frame.as_pixels().len() * 4);
    for &color in frame.as_pixels() {
        let [red, green, blue] = tv_rgb(u16::from(color & 0x3F));
        rgba.extend_from_slice(&[red, green, blue, 0xFF]);
    }
    sha1_base64(&rgba)
}

fn tv_sha1_completed(frame: &FrameBuffer) -> String {
    frame
        .completed_tv_pixels()
        .map_or_else(|| tv_sha1(frame), tv_sha1_pixels)
}

fn tv_sha1_pixels(tv_pixels: &[u16]) -> String {
    let mut rgba = Vec::with_capacity(tv_pixels.len() * 4);
    for &tv_color in tv_pixels {
        let [red, green, blue] = tv_rgb(tv_color);
        rgba.extend_from_slice(&[red, green, blue, 0xFF]);
    }
    sha1_base64(&rgba)
}

fn tv_rgb(tv_color: u16) -> [u8; 3] {
    let [red, green, blue] = TV_BASE_PALETTE[usize::from(tv_color & 0x3F)];
    let [red_factor, green_factor, blue_factor] =
        TV_EMPHASIS_FACTORS[usize::from((tv_color >> 6) & 0x07)];
    [
        u16::from(red).saturating_mul(red_factor).min(25_500) / 100,
        u16::from(green).saturating_mul(green_factor).min(25_500) / 100,
        u16::from(blue).saturating_mul(blue_factor).min(25_500) / 100,
    ]
    .map(|value| u8::try_from(value).unwrap_or(u8::MAX))
}

/// Optcarrot's default palette, which the manifest's `tvsha1` values were made
/// with. MIT License, copyright (c) 2016 Yusuke Endoh; see THIRD-PARTY.md.
const TV_BASE_PALETTE: [[u8; 3]; 64] = [
    [0x66, 0x66, 0x66],
    [0x00, 0x2A, 0x88],
    [0x14, 0x12, 0xA7],
    [0x3B, 0x00, 0xA4],
    [0x5C, 0x00, 0x7E],
    [0x6E, 0x00, 0x40],
    [0x6C, 0x06, 0x00],
    [0x56, 0x1D, 0x00],
    [0x33, 0x35, 0x00],
    [0x0B, 0x48, 0x00],
    [0x00, 0x52, 0x00],
    [0x00, 0x4F, 0x08],
    [0x00, 0x40, 0x4D],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0xAD, 0xAD, 0xAD],
    [0x15, 0x5F, 0xD9],
    [0x42, 0x40, 0xFF],
    [0x75, 0x27, 0xFE],
    [0xA0, 0x1A, 0xCC],
    [0xB7, 0x1E, 0x7B],
    [0xB5, 0x31, 0x20],
    [0x99, 0x4E, 0x00],
    [0x6B, 0x6D, 0x00],
    [0x38, 0x87, 0x00],
    [0x0C, 0x93, 0x00],
    [0x00, 0x8F, 0x32],
    [0x00, 0x7C, 0x8D],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0xFF, 0xFE, 0xFF],
    [0x64, 0xB0, 0xFF],
    [0x92, 0x90, 0xFF],
    [0xC6, 0x76, 0xFF],
    [0xF3, 0x6A, 0xFF],
    [0xFE, 0x6E, 0xCC],
    [0xFE, 0x81, 0x70],
    [0xEA, 0x9E, 0x22],
    [0xBC, 0xBE, 0x00],
    [0x88, 0xD8, 0x00],
    [0x5C, 0xE4, 0x30],
    [0x45, 0xE0, 0x82],
    [0x48, 0xCD, 0xDE],
    [0x4F, 0x4F, 0x4F],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0xFF, 0xFE, 0xFF],
    [0xC0, 0xDF, 0xFF],
    [0xD3, 0xD2, 0xFF],
    [0xE8, 0xC8, 0xFF],
    [0xFB, 0xC2, 0xFF],
    [0xFE, 0xC4, 0xEA],
    [0xFE, 0xCC, 0xC5],
    [0xF7, 0xD8, 0xA5],
    [0xE4, 0xE5, 0x94],
    [0xCF, 0xEF, 0x96],
    [0xBD, 0xF4, 0xAB],
    [0xB3, 0xF3, 0xCC],
    [0xB5, 0xEB, 0xF2],
    [0xB8, 0xB8, 0xB8],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
];

const TV_EMPHASIS_FACTORS: [[u16; 3]; 8] = [
    [100, 100, 100],
    [100, 80, 81],
    [78, 94, 66],
    [79, 77, 63],
    [82, 83, 112],
    [81, 71, 87],
    [68, 79, 79],
    [70, 70, 70],
];

fn truncate(text: &str, max_length: usize) -> String {
    if text.len() <= max_length {
        return text.to_string();
    }
    let mut result = text[..max_length].to_string();
    result.push('…');
    result
}

fn required_attribute(tag: &str, name: &str) -> Result<String, SuiteError> {
    attribute(tag, name).ok_or_else(|| {
        SuiteError::InvalidManifest(format!("<test> is missing required attribute {name}"))
    })
}

fn attribute(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=");
    let start = tag.find(&needle)? + needle.len();
    let quote = tag.as_bytes().get(start).copied()?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let value_start = start + 1;
    let end = tag.as_bytes()[value_start..]
        .iter()
        .position(|byte| *byte == quote)
        .map(|offset| value_start + offset)?;
    Some(xml_unescape(&tag[value_start..end]))
}

fn child_text(body: &str, name: &str) -> Result<Option<String>, SuiteError> {
    let open = format!("<{name}>");
    let close = format!("</{name}>");
    let Some(start) = body.find(&open) else {
        return Ok(None);
    };
    let content_start = start + open.len();
    let end = body[content_start..]
        .find(&close)
        .map(|offset| content_start + offset)
        .ok_or_else(|| SuiteError::InvalidManifest(format!("missing </{name}>")))?;
    let mut text = body[content_start..end].trim().to_string();
    if text.starts_with("<![CDATA[") && text.ends_with("]]>") {
        text = text[9..text.len() - 3].to_string();
    } else {
        text = xml_unescape(&text);
    }
    Ok(Some(text))
}

fn xml_unescape(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::{load_manifest, run_manifest, RecordedInput, SuiteCaseResult, SuiteOptions};

    #[test]
    fn decodes_timestamp_then_port_mask() {
        let input = RecordedInput::decode("CAAAAABUdAAAAA==").expect("valid base64");
        assert_eq!(
            input.events(),
            &[
                super::RecordedInputEvent {
                    cpu_cycle: 8,
                    port1: 0,
                },
                super::RecordedInputEvent {
                    cpu_cycle: 29780,
                    port1: 0,
                },
            ]
        );
    }

    #[test]
    fn records_illegal_opposing_directions_without_rewriting_them() {
        let input = RecordedInput::decode("CAAAAMA=").expect("valid base64");
        assert_eq!(input.events()[0].port1, 0xC0);
        assert_eq!(input.illegal_events(), &[(0, 0xC0)]);
    }

    #[test]
    #[ignore = "needs tools/fetch-test-roms.sh"]
    fn loads_the_checked_in_manifest_and_keeps_duplicate_profiles_with_test_roms() {
        let cases = load_manifest(rom_paths::test_rom("test_roms.xml")).expect("manifest");
        assert_eq!(cases.len(), 180);
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.filename == "cpu_timing_test6/cpu_timing_test.nes")
                .count(),
            3
        );
    }

    #[test]
    fn suite_result_has_a_closed_pass_predicate() {
        assert!(SuiteCaseResult::Passed.passed());
        assert!(!SuiteCaseResult::PictureOnly { matches: true }.passed());
    }

    fn run_one(filename: &str) -> SuiteCaseResult {
        let report = run_manifest(
            rom_paths::test_rom("test_roms.xml"),
            &SuiteOptions {
                only: Some(filename.to_string()),
                ..SuiteOptions::default()
            },
        )
        .expect("run one case");
        assert_eq!(report.cases.len(), 1);
        report.cases[0].result
    }

    #[test]
    #[ignore = "needs tools/fetch-test-roms.sh"]
    fn a_rom_that_reports_success_passes_with_test_roms() {
        assert_eq!(
            run_one("cpu_interrupts_v2/rom_singles/1-cli_latency.nes"),
            SuiteCaseResult::Passed
        );
    }

    #[test]
    #[ignore = "needs tools/fetch-test-roms.sh"]
    fn a_rom_that_only_draws_is_a_comparison_and_not_a_pass_with_test_roms() {
        assert_eq!(
            run_one("scrolltest/scroll.nes"),
            SuiteCaseResult::PictureOnly { matches: true }
        );
    }
}
