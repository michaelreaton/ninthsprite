//! Bounded own-core SMB1 replay divergence diagnostics.
//!
//! The trace compares two independently reset machines at equal absolute PPU
//! frame boundaries. It intentionally reports compact internal state and
//! fingerprints rather than rendered pixels, so a search worker or AI can
//! locate the first meaningful divergence without decoding a picture stream.

use std::fmt::{self, Write as _};
use std::hash::{Hash, Hasher};

use nes_core::{FrameInput, FrameRunError, NesMachine, Replay, ReplayError};
use serde::{ser::SerializeStruct, Serialize, Serializer};

use crate::smb1::{
    smb1_fish_hit_evidence, smb1_hotspot_signature_from_evidence, Smb1FishHitEvidence,
    Smb1FrameState, Smb1HotspotSignature, Smb1InitialStateProvenance, Smb1ObjectEvidence,
    AREA_POINTER, PLAYER_RELATIVE_X, SCREEN_LEFT_PAGE, SCROLL_LOCK, SMB1_TIMING_PROFILE_VERSION,
};
use crate::{
    run_frame_with_phase_ram_write_observer, run_frame_with_phase_unobserved, FrameDriverConfig,
    FramePhaseSummary,
};

/// Maximum number of absolute frame boundaries retained in one comparison
/// window. The prefix needed to reach a later window is still executed, but
/// only this bounded slice is retained.
pub const MAX_SMB1_TRACE_FRAMES: usize = 4_096;

/// Maximum absolute frame accepted by the diagnostic command. This permits a
/// complete current SMB1 source run while keeping accidental unbounded scans
/// out of the CLI contract.
pub const MAX_SMB1_TRACE_END_FRAME: u64 = 65_535;

/// Maximum number of samples retained on either side of the first divergence.
pub const MAX_SMB1_TRACE_CONTEXT_RADIUS: usize = 32;

/// Stable report schema for an own-core dual-replay trace comparison.
pub const SMB1_TRACE_SCHEMA: &str = "nes-smb1-trace-comparison";

/// Stable report schema for one own-core replay trace.
pub const SMB1_SINGLE_TRACE_SCHEMA: &str = "nes-smb1-single-trace";

const SCREEN_RIGHT_PAGE: u16 = 0x071b;
const SCREEN_RIGHT_X: u16 = 0x071d;
const PLAYER_OFFSCREEN_BITS: u16 = 0x03d0;

/// Versioned options for a bounded trace comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1TraceOptions {
    /// First absolute PPU frame to retain, inclusive.
    pub start_frame: u64,
    /// Last absolute PPU frame to retain, inclusive.
    pub end_frame: u64,
    /// Number of context samples to retain around the first divergence.
    pub context_radius: usize,
}

impl Default for Smb1TraceOptions {
    fn default() -> Self {
        Self {
            start_frame: 0,
            end_frame: (MAX_SMB1_TRACE_FRAMES - 1) as u64,
            context_radius: 4,
        }
    }
}

/// Errors returned by the bounded trace comparator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Smb1TraceError {
    /// The requested inclusive frame range is invalid.
    InvalidWindow {
        /// First requested absolute frame.
        start_frame: u64,
        /// Last requested absolute frame.
        end_frame: u64,
    },
    /// The requested retained range exceeds the fixed memory bound.
    WindowTooLarge {
        /// Number of requested frame boundaries.
        requested: u64,
        /// Maximum retained frame boundaries.
        maximum: usize,
    },
    /// The requested absolute endpoint exceeds the command's execution bound.
    EndFrameTooLarge {
        /// Requested absolute endpoint.
        requested: u64,
        /// Maximum accepted absolute endpoint.
        maximum: u64,
    },
    /// The supplied checkpoint does not represent the requested start frame.
    CheckpointFrameMismatch {
        /// Requested absolute checkpoint frame.
        expected: u64,
        /// Actual absolute frame in the checkpoint.
        actual: u64,
    },
    /// The replay failed canonical validation.
    Replay(ReplayError),
    /// The own core could not reach a frame boundary within its instruction limit.
    Frame(FrameRunError),
    /// The configured frame handoff phase could not be reached.
    FrameDriver(crate::FrameDriverError),
}

impl fmt::Display for Smb1TraceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWindow {
                start_frame,
                end_frame,
            } => write!(
                formatter,
                "trace window is invalid: start frame {start_frame} is after end frame {end_frame}"
            ),
            Self::WindowTooLarge { requested, maximum } => write!(
                formatter,
                "trace window requests {requested} frames but the maximum is {maximum}"
            ),
            Self::EndFrameTooLarge { requested, maximum } => write!(
                formatter,
                "trace end frame {requested} exceeds the maximum {maximum}"
            ),
            Self::CheckpointFrameMismatch { expected, actual } => write!(
                formatter,
                "trace checkpoint frame mismatch: expected {expected}, observed {actual}"
            ),
            Self::Replay(error) => write!(formatter, "replay error: {error}"),
            Self::Frame(error) => write!(formatter, "frame error: {error}"),
            Self::FrameDriver(error) => write!(formatter, "frame driver error: {error}"),
        }
    }
}

impl std::error::Error for Smb1TraceError {}

impl From<ReplayError> for Smb1TraceError {
    fn from(error: ReplayError) -> Self {
        Self::Replay(error)
    }
}

impl From<FrameRunError> for Smb1TraceError {
    fn from(error: FrameRunError) -> Self {
        Self::Frame(error)
    }
}

impl From<crate::FrameDriverError> for Smb1TraceError {
    fn from(error: crate::FrameDriverError) -> Self {
        Self::FrameDriver(error)
    }
}

/// Compact applied controller input at one trace boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1TraceInput {
    /// Controller-one raw button mask.
    pub port1: u8,
    /// Controller-two raw button mask.
    pub port2: u8,
}

impl From<FrameInput> for Smb1TraceInput {
    fn from(input: FrameInput) -> Self {
        Self {
            port1: input.port1,
            port2: input.port2,
        }
    }
}

/// One comparison tier reported by a trace pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Smb1TraceDifferenceTier {
    /// Source input indices differ at the same absolute frame.
    SourceFrame,
    /// Applied controller masks differ.
    Input,
    /// Typed SMB1 state differs, excluding the RAM fingerprint field.
    Smb1State,
    /// Internal-RAM fingerprints differ.
    Ram,
    /// Complete own-core state fingerprints differ.
    Core,
}

/// Compact bit-mask of the tiers that differ at one absolute frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Smb1TraceDifferenceMask(u8);

impl Smb1TraceDifferenceMask {
    const SOURCE_FRAME: u8 = 1 << 0;
    const INPUT: u8 = 1 << 1;
    const SMB1_STATE: u8 = 1 << 2;
    const RAM: u8 = 1 << 3;
    const CORE: u8 = 1 << 4;

    fn insert(&mut self, tier: Smb1TraceDifferenceTier) {
        self.0 |= Self::bit(tier);
    }

    /// Return whether this pair differs in the requested tier.
    #[must_use]
    pub const fn contains(self, tier: Smb1TraceDifferenceTier) -> bool {
        self.0 & Self::bit(tier) != 0
    }

    /// Return whether any comparison tier differs.
    #[must_use]
    pub const fn any(self) -> bool {
        self.0 != 0
    }

    const fn bit(tier: Smb1TraceDifferenceTier) -> u8 {
        match tier {
            Smb1TraceDifferenceTier::SourceFrame => Self::SOURCE_FRAME,
            Smb1TraceDifferenceTier::Input => Self::INPUT,
            Smb1TraceDifferenceTier::Smb1State => Self::SMB1_STATE,
            Smb1TraceDifferenceTier::Ram => Self::RAM,
            Smb1TraceDifferenceTier::Core => Self::CORE,
        }
    }
}

impl Serialize for Smb1TraceDifferenceMask {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut fields = serializer.serialize_struct("Smb1TraceDifferences", 5)?;
        fields.serialize_field(
            "source_frame",
            &self.contains(Smb1TraceDifferenceTier::SourceFrame),
        )?;
        fields.serialize_field("input", &self.contains(Smb1TraceDifferenceTier::Input))?;
        fields.serialize_field(
            "smb1_state",
            &self.contains(Smb1TraceDifferenceTier::Smb1State),
        )?;
        fields.serialize_field("ram", &self.contains(Smb1TraceDifferenceTier::Ram))?;
        fields.serialize_field("core", &self.contains(Smb1TraceDifferenceTier::Core))?;
        fields.end()
    }
}

/// Provenance and capture bounds for one replay side of the comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1TraceRunMetadata {
    /// Source movie/replay SHA-256.
    pub source_sha256: String,
    /// Applied-versus-embedded startup provenance for this trace side.
    pub initial_state_provenance: Smb1InitialStateProvenance,
    /// Embedded initial-state provenance, when the source carries one.
    /// Retained as a compatibility alias for the nested provenance field.
    pub source_initial_state_sha256: Option<String>,
    /// Number of source input records.
    pub input_frames: usize,
    /// SHA-256 of the normalized source input stream, including startup-held
    /// records and encoding each frame as controller-one then controller-two.
    pub input_stream_sha256: String,
    /// Leading reset-held source records.
    pub startup_frame_count: u16,
    /// Internal-RAM initialization policy used by the own core.
    pub ram_init_mode: String,
    /// Legality policy checked before execution.
    pub legality_mode: String,
    /// Exact or post-boundary frame handoff used for this trace.
    pub frame_phase: FramePhaseSummary,
    /// Number of samples retained in the requested window.
    pub captured_frames: usize,
    /// Whether the source was fully consumed before or at the requested endpoint.
    pub source_exhausted: bool,
    /// Last absolute PPU frame reached by this side.
    pub last_absolute_frame: u64,
}

/// Inputs that bind a trace comparison to its ROM and source artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1TraceRequest {
    /// Target ROM SHA-256.
    pub rom_sha256: [u8; 32],
    /// Maru source-file SHA-256.
    pub maru_source_sha256: [u8; 32],
    /// HappyLee source-file SHA-256.
    pub happylee_source_sha256: [u8; 32],
    /// Bounded frame window and context settings.
    pub options: Smb1TraceOptions,
    /// Per-frame instruction safety limit.
    pub instruction_limit_per_frame: u64,
}

/// Inputs that bind a single-replay trace to its ROM and source artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1SingleTraceRequest {
    /// Target ROM SHA-256.
    pub rom_sha256: [u8; 32],
    /// Source-file SHA-256.
    pub source_sha256: [u8; 32],
    /// Bounded frame window and context settings.
    pub options: Smb1TraceOptions,
    /// Per-frame instruction safety limit.
    pub instruction_limit_per_frame: u64,
}

/// Raw camera-relative state used by SMB1's horizontal offscreen clamp.
///
/// These bytes are intentionally trace-only. They explain discontinuous
/// player relocation without changing the shared timing profile or treating
/// a wrapped 8-bit relative coordinate as an ordinary world-space distance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Smb1ScreenGeometryEvidence {
    /// Camera left-edge page (`ScreenLeft_PageLoc`).
    pub screen_left_page: u8,
    /// Camera right-edge page (`ScreenRight_PageLoc`).
    pub screen_right_page: u8,
    /// Camera right-edge X (`ScreenRight_X_Pos`).
    pub screen_right_x: u8,
    /// Player X relative to the camera after SMB1's wrapping subtraction.
    pub player_relative_x: u8,
    /// Raw horizontal/vertical offscreen classification bits for the player.
    pub player_offscreen_bits: u8,
    /// Raw `ScrollLock` byte; any nonzero value means scrolling is locked.
    pub scroll_lock: u8,
}

impl Smb1ScreenGeometryEvidence {
    fn from_machine(machine: &NesMachine) -> Self {
        Self {
            screen_left_page: machine.peek_cpu(SCREEN_LEFT_PAGE),
            screen_right_page: machine.peek_cpu(SCREEN_RIGHT_PAGE),
            screen_right_x: machine.peek_cpu(SCREEN_RIGHT_X),
            player_relative_x: machine.peek_cpu(PLAYER_RELATIVE_X),
            player_offscreen_bits: machine.peek_cpu(PLAYER_OFFSCREEN_BITS),
            scroll_lock: machine.peek_cpu(SCROLL_LOCK),
        }
    }
}

/// Last instruction that changed either half of Mario's world X coordinate.
///
/// The counters keep repeated writes visible; the PCs identify the final
/// producer whose value survives to this sample boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Smb1PlayerCoordinateWriteEvidence {
    /// Number of instructions that changed `Player_PageLoc` this frame.
    pub player_page_changes: u8,
    /// PC of the first instruction that changed `Player_PageLoc` this frame.
    pub first_player_page_change_pc: Option<u16>,
    /// PC of the final instruction that changed `Player_PageLoc` this frame.
    pub final_player_page_change_pc: Option<u16>,
    /// Number of instructions that changed `Player_X_Position` this frame.
    pub player_x_changes: u8,
    /// PC of the first instruction that changed `Player_X_Position` this frame.
    pub first_player_x_change_pc: Option<u16>,
    /// PC of the final instruction that changed `Player_X_Position` this frame.
    pub final_player_x_change_pc: Option<u16>,
}

impl Smb1PlayerCoordinateWriteEvidence {
    fn observe(
        &mut self,
        machine: &NesMachine,
        step: nes_core::CpuStep,
        previous_page: &mut u8,
        previous_x: &mut u8,
    ) {
        let page = machine.peek_cpu(crate::smb1::PLAYER_PAGE);
        if page != *previous_page {
            self.player_page_changes = self.player_page_changes.saturating_add(1);
            self.first_player_page_change_pc
                .get_or_insert(step.pc_before);
            self.final_player_page_change_pc = Some(step.pc_before);
            *previous_page = page;
        }
        let x = machine.peek_cpu(crate::smb1::PLAYER_X);
        if x != *previous_x {
            self.player_x_changes = self.player_x_changes.saturating_add(1);
            self.first_player_x_change_pc.get_or_insert(step.pc_before);
            self.final_player_x_change_pc = Some(step.pc_before);
            *previous_x = x;
        }
    }
}

/// One compact internal sample from an own-core replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1TraceSample {
    /// Absolute PPU frame at the sample boundary.
    pub absolute_frame: u64,
    /// Source input-record index that produced this boundary. Reset-held
    /// startup records remain indexed even though they have no applied input.
    pub source_frame: Option<usize>,
    /// Applied controller masks, or `None` during the reset-held prelude.
    pub input: Option<Smb1TraceInput>,
    /// Typed SMB1 state; no rendered pixels are included.
    pub state: Smb1FrameState,
    /// Raw SMB1 `AreaPointer` selector at this internal boundary.
    pub area_pointer: u8,
    /// Raw camera-relative bytes that explain SMB1's horizontal edge clamp.
    pub screen_geometry: Smb1ScreenGeometryEvidence,
    /// Coordinate writers observed while executing the preceding input frame;
    /// empty for a reset or checkpoint's initial boundary.
    pub player_coordinate_writes: Smb1PlayerCoordinateWriteEvidence,
    /// Fixed-size object table at this internal boundary; no rendered pixels
    /// are included.
    pub object_evidence: Smb1ObjectEvidence,
    /// Collision transition evidence from the preceding adjacent boundary.
    /// The first retained sample may therefore describe a transition from
    /// just before the requested window; the reset sample has the default
    /// empty value.
    pub fish_hit_evidence: Smb1FishHitEvidence,
    /// Allocation-free signature used by rare-route search retention.
    pub hotspot_signature: Smb1HotspotSignature,
    /// Frame-level internal-RAM fingerprint, repeated because the state field
    /// intentionally skips this diagnostic-only value during serialization.
    pub ram_fingerprint: u64,
    /// Hash of the complete mutable own-core state, excluding the framebuffer
    /// and recent bus-access buffer.
    pub core_state_hash: u64,
}

/// Two equal-absolute-frame samples and their five diagnostic tier results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1TracePair {
    /// Absolute PPU frame shared by both samples.
    pub absolute_frame: u64,
    /// Maru-side sample.
    pub maru: Smb1TraceSample,
    /// HappyLee-side sample.
    pub happylee: Smb1TraceSample,
    /// Compact equality/difference results for source, input, SMB1, RAM, and
    /// full-core tiers. The JSON form expands this to named booleans.
    pub differences: Smb1TraceDifferenceMask,
}

/// Machine-readable bounded trace of one own-core replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1SingleTraceReport {
    /// Stable report schema identifier.
    pub schema: &'static str,
    /// Report schema revision.
    pub schema_version: u32,
    /// SMB1 timing/profile revision used by typed state.
    pub profile_version: u32,
    /// First requested absolute PPU frame, inclusive.
    pub start_frame: u64,
    /// Last requested absolute PPU frame, inclusive.
    pub end_frame: u64,
    /// Number of frame boundaries in the requested inclusive range.
    pub requested_frames: usize,
    /// Source provenance and bounded-capture metadata.
    pub metadata: Smb1TraceRunMetadata,
    /// Compact internal samples without rendered pixels.
    pub samples: Vec<Smb1TraceSample>,
}

impl Smb1TracePair {
    fn new(maru: Smb1TraceSample, happylee: Smb1TraceSample) -> Self {
        let mut differences = Smb1TraceDifferenceMask::default();
        if maru.source_frame != happylee.source_frame {
            differences.insert(Smb1TraceDifferenceTier::SourceFrame);
        }
        if maru.input != happylee.input {
            differences.insert(Smb1TraceDifferenceTier::Input);
        }
        if !typed_state_equal(maru.state, happylee.state) {
            differences.insert(Smb1TraceDifferenceTier::Smb1State);
        }
        if maru.ram_fingerprint != happylee.ram_fingerprint {
            differences.insert(Smb1TraceDifferenceTier::Ram);
        }
        if maru.core_state_hash != happylee.core_state_hash {
            differences.insert(Smb1TraceDifferenceTier::Core);
        }
        Self {
            absolute_frame: maru.absolute_frame,
            maru,
            happylee,
            differences,
        }
    }

    fn differs(&self) -> bool {
        self.differences.any()
    }
}

/// Machine-readable comparison of two own-core traces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1TraceComparison {
    /// Stable report schema identifier.
    pub schema: &'static str,
    /// Report schema revision.
    pub schema_version: u32,
    /// SMB1 timing/profile revision used by typed state.
    pub profile_version: u32,
    /// First requested absolute PPU frame, inclusive.
    pub start_frame: u64,
    /// Last requested absolute PPU frame, inclusive.
    pub end_frame: u64,
    /// Number of frame boundaries in the requested inclusive range.
    pub requested_frames: usize,
    /// Number of boundaries present in both traces at the same absolute frame.
    pub matched_frames: usize,
    /// Number of matched boundaries with the same SMB1 frame-rule phase.
    pub frame_rule_phase_matches: usize,
    /// Whether both sources normalize to the same complete input stream.
    /// This is diagnostic provenance only and does not waive replay gates.
    pub input_stream_sha256_match: bool,
    /// First matched boundary whose SMB1 frame-rule phases differ.
    pub first_frame_rule_phase_difference: Option<Smb1TracePair>,
    /// Maru provenance and bounded-capture metadata.
    pub maru: Smb1TraceRunMetadata,
    /// HappyLee provenance and bounded-capture metadata.
    pub happylee: Smb1TraceRunMetadata,
    /// First source-index alignment difference, when present.
    pub first_source_frame_difference: Option<Smb1TracePair>,
    /// First applied-input difference, when present.
    pub first_input_difference: Option<Smb1TracePair>,
    /// First typed SMB1 state difference, when present.
    pub first_smb1_state_difference: Option<Smb1TracePair>,
    /// First internal-RAM fingerprint difference, when present.
    pub first_ram_difference: Option<Smb1TracePair>,
    /// First complete own-core state fingerprint difference, when present.
    pub first_core_state_difference: Option<Smb1TracePair>,
    /// Compact context around the first difference across any tier.
    pub divergence_window: Vec<Smb1TracePair>,
}

#[derive(Debug, Clone)]
struct TraceRun {
    metadata: Smb1TraceRunMetadata,
    samples: Vec<Smb1TraceSample>,
}

struct TraceReplayConfig<'a> {
    rom_sha256: &'a [u8; 32],
    source_sha256: &'a [u8; 32],
    initial_state_provenance: &'a Smb1InitialStateProvenance,
    options: Smb1TraceOptions,
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
}

/// Compare two replay streams at matching absolute PPU frames.
///
/// Both sides are independently reset and validated by the supplied ROM. A
/// legacy embedded savestate is never applied; its hash remains visible in the
/// returned provenance. The function stores only the bounded requested sample
/// window and compact state/fingerprint data.
pub fn compare_smb1_traces(
    base_machine: &NesMachine,
    maru: &Replay,
    happylee: &Replay,
    request: Smb1TraceRequest,
) -> Result<Smb1TraceComparison, Smb1TraceError> {
    compare_smb1_traces_with_provenance(
        base_machine,
        maru,
        happylee,
        request,
        &Smb1InitialStateProvenance::from_replay(maru),
        &Smb1InitialStateProvenance::from_replay(happylee),
    )
}

/// Compare two replays while preserving loader-provided startup provenance.
pub fn compare_smb1_traces_with_provenance(
    base_machine: &NesMachine,
    maru: &Replay,
    happylee: &Replay,
    request: Smb1TraceRequest,
    maru_initial_state_provenance: &Smb1InitialStateProvenance,
    happylee_initial_state_provenance: &Smb1InitialStateProvenance,
) -> Result<Smb1TraceComparison, Smb1TraceError> {
    validate_options(request.options)?;
    // The two traced sources are independent replays of the same ROM. Trace
    // them concurrently and keep the existing error precedence.
    let (maru_trace, happylee_trace) = crate::parallel::join(
        || {
            trace_replay(
                base_machine.clone(),
                maru,
                &TraceReplayConfig {
                    rom_sha256: &request.rom_sha256,
                    source_sha256: &request.maru_source_sha256,
                    initial_state_provenance: maru_initial_state_provenance,
                    options: request.options,
                    instruction_limit_per_frame: request.instruction_limit_per_frame,
                    frame_driver: FrameDriverConfig::default(),
                },
            )
        },
        || {
            trace_replay(
                base_machine.clone(),
                happylee,
                &TraceReplayConfig {
                    rom_sha256: &request.rom_sha256,
                    source_sha256: &request.happylee_source_sha256,
                    initial_state_provenance: happylee_initial_state_provenance,
                    options: request.options,
                    instruction_limit_per_frame: request.instruction_limit_per_frame,
                    frame_driver: FrameDriverConfig::default(),
                },
            )
        },
    );
    let maru_trace = maru_trace?;
    let happylee_trace = happylee_trace?;

    let pairs = merge_matching_samples(&maru_trace.samples, &happylee_trace.samples);
    let frame_rule_phase_matches = pairs
        .iter()
        .filter(|pair| pair.maru.state.frame_rule == pair.happylee.state.frame_rule)
        .count();
    let first_any_difference = pairs.iter().position(Smb1TracePair::differs);
    let divergence_window = first_any_difference.map_or_else(Vec::new, |index| {
        let radius = request.options.context_radius;
        let start = index.saturating_sub(radius);
        let end = index
            .saturating_add(radius)
            .min(pairs.len().saturating_sub(1));
        pairs[start..=end].to_vec()
    });
    let input_stream_sha256_match =
        maru_trace.metadata.input_stream_sha256 == happylee_trace.metadata.input_stream_sha256;

    Ok(Smb1TraceComparison {
        schema: SMB1_TRACE_SCHEMA,
        schema_version: 7,
        profile_version: SMB1_TIMING_PROFILE_VERSION,
        start_frame: request.options.start_frame,
        end_frame: request.options.end_frame,
        requested_frames: requested_frame_count(request.options),
        matched_frames: pairs.len(),
        frame_rule_phase_matches,
        input_stream_sha256_match,
        first_frame_rule_phase_difference: pairs
            .iter()
            .find(|pair| pair.maru.state.frame_rule != pair.happylee.state.frame_rule)
            .cloned(),
        maru: maru_trace.metadata,
        happylee: happylee_trace.metadata,
        first_source_frame_difference: pairs
            .iter()
            .find(|pair| {
                pair.differences
                    .contains(Smb1TraceDifferenceTier::SourceFrame)
            })
            .cloned(),
        first_input_difference: pairs
            .iter()
            .find(|pair| pair.differences.contains(Smb1TraceDifferenceTier::Input))
            .cloned(),
        first_smb1_state_difference: pairs
            .iter()
            .find(|pair| {
                pair.differences
                    .contains(Smb1TraceDifferenceTier::Smb1State)
            })
            .cloned(),
        first_ram_difference: pairs
            .iter()
            .find(|pair| pair.differences.contains(Smb1TraceDifferenceTier::Ram))
            .cloned(),
        first_core_state_difference: pairs
            .iter()
            .find(|pair| pair.differences.contains(Smb1TraceDifferenceTier::Core))
            .cloned(),
        divergence_window,
    })
}

/// Trace one validated replay at equal absolute PPU-frame boundaries.
///
/// The replay is reset independently, startup-held source records are
/// retained in the source index but do not become applied controller input,
/// and only the requested bounded sample window is serialized.
pub fn trace_smb1_single(
    base_machine: &NesMachine,
    replay: &Replay,
    request: Smb1SingleTraceRequest,
) -> Result<Smb1SingleTraceReport, Smb1TraceError> {
    trace_smb1_single_with_provenance(
        base_machine,
        replay,
        request,
        &Smb1InitialStateProvenance::from_replay(replay),
    )
}

/// Trace one replay while preserving loader-provided startup provenance.
pub fn trace_smb1_single_with_provenance(
    base_machine: &NesMachine,
    replay: &Replay,
    request: Smb1SingleTraceRequest,
    initial_state_provenance: &Smb1InitialStateProvenance,
) -> Result<Smb1SingleTraceReport, Smb1TraceError> {
    trace_smb1_single_with_provenance_and_frame_driver(
        base_machine,
        replay,
        request,
        initial_state_provenance,
        FrameDriverConfig::default(),
    )
}

/// Trace one replay with an explicit frame handoff phase.
pub fn trace_smb1_single_with_provenance_and_frame_driver(
    base_machine: &NesMachine,
    replay: &Replay,
    request: Smb1SingleTraceRequest,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1SingleTraceReport, Smb1TraceError> {
    validate_options(request.options)?;
    let trace = trace_replay(
        base_machine.clone(),
        replay,
        &TraceReplayConfig {
            rom_sha256: &request.rom_sha256,
            source_sha256: &request.source_sha256,
            initial_state_provenance,
            options: request.options,
            instruction_limit_per_frame: request.instruction_limit_per_frame,
            frame_driver,
        },
    )?;
    Ok(Smb1SingleTraceReport {
        schema: SMB1_SINGLE_TRACE_SCHEMA,
        schema_version: 6,
        profile_version: SMB1_TIMING_PROFILE_VERSION,
        start_frame: request.options.start_frame,
        end_frame: request.options.end_frame,
        requested_frames: requested_frame_count(request.options),
        metadata: trace.metadata,
        samples: trace.samples,
    })
}

/// Trace a bounded replay window from an already materialized exact checkpoint.
///
/// The ordinary single-trace API is intentionally clean-reset and therefore
/// replays every source frame before the requested window. Search schedulers
/// already own a phase-consistent checkpoint at their protected start frame;
/// this variant preserves the same sample and provenance contract while
/// executing only the requested suffix.
pub fn trace_smb1_window_from_checkpoint_with_provenance_and_frame_driver(
    checkpoint: &NesMachine,
    replay: &Replay,
    request: Smb1SingleTraceRequest,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1SingleTraceReport, Smb1TraceError> {
    validate_options(request.options)?;
    replay.validate(&request.rom_sha256)?;
    let actual_mapper = checkpoint.state.mapper.mapper_type().id();
    if replay.header.mapper != 0 && replay.header.mapper != actual_mapper {
        return Err(Smb1TraceError::Replay(ReplayError::MapperMismatch {
            expected: replay.header.mapper,
            actual: actual_mapper,
        }));
    }
    let start_frame = usize::try_from(request.options.start_frame)
        .map_err(|_| Smb1TraceError::Replay(ReplayError::FrameCountMismatch))?;
    if start_frame > replay.inputs.len() {
        return Err(Smb1TraceError::Replay(ReplayError::FrameCountMismatch));
    }
    if checkpoint.state.ppu.frame != request.options.start_frame {
        return Err(Smb1TraceError::CheckpointFrameMismatch {
            expected: request.options.start_frame,
            actual: checkpoint.state.ppu.frame,
        });
    }

    let startup_frames = usize::from(replay.header.startup_frame_count);
    let mut machine = checkpoint.clone();
    let mut samples = Vec::with_capacity(requested_frame_count(request.options));
    let previous_source_frame = start_frame.checked_sub(1);
    let previous_input = previous_source_frame
        .filter(|source_frame| *source_frame >= startup_frames)
        .and_then(|source_frame| replay.inputs.get(source_frame).copied())
        .map(Into::into);
    let mut previous = capture_sample(
        &machine,
        previous_source_frame,
        previous_input,
        request.options,
        None,
        Smb1PlayerCoordinateWriteEvidence::default(),
        &mut samples,
    );

    let requested_end = usize::try_from(request.options.end_frame).unwrap_or(usize::MAX);
    let execution_end = requested_end.min(replay.inputs.len());
    for (offset, input) in replay.inputs[start_frame..execution_end]
        .iter()
        .copied()
        .enumerate()
    {
        let source_frame = start_frame.saturating_add(offset);
        let coordinate_writes = run_trace_frame(
            &mut machine,
            input,
            request.instruction_limit_per_frame,
            frame_driver,
            true,
        )?;
        previous = capture_sample(
            &machine,
            Some(source_frame),
            Some(input.into()),
            request.options,
            Some(previous),
            coordinate_writes,
            &mut samples,
        );
    }

    Ok(Smb1SingleTraceReport {
        schema: SMB1_SINGLE_TRACE_SCHEMA,
        schema_version: 6,
        profile_version: SMB1_TIMING_PROFILE_VERSION,
        start_frame: request.options.start_frame,
        end_frame: request.options.end_frame,
        requested_frames: requested_frame_count(request.options),
        metadata: Smb1TraceRunMetadata {
            source_sha256: hex_bytes(&request.source_sha256),
            source_initial_state_sha256: initial_state_provenance
                .embedded_initial_state_sha256
                .clone(),
            initial_state_provenance: initial_state_provenance.clone(),
            input_frames: replay.inputs.len(),
            input_stream_sha256: input_stream_sha256(replay),
            startup_frame_count: replay.header.startup_frame_count,
            ram_init_mode: ram_init_name(replay.header.ram_init_mode).to_string(),
            legality_mode: legality_name(replay.header.legality_mode).to_string(),
            frame_phase: frame_driver.phase_summary(),
            captured_frames: samples.len(),
            source_exhausted: execution_end >= replay.inputs.len(),
            last_absolute_frame: machine.state.ppu.frame,
        },
        samples,
    })
}

fn validate_options(options: Smb1TraceOptions) -> Result<(), Smb1TraceError> {
    if options.start_frame > options.end_frame {
        return Err(Smb1TraceError::InvalidWindow {
            start_frame: options.start_frame,
            end_frame: options.end_frame,
        });
    }
    if options.end_frame > MAX_SMB1_TRACE_END_FRAME {
        return Err(Smb1TraceError::EndFrameTooLarge {
            requested: options.end_frame,
            maximum: MAX_SMB1_TRACE_END_FRAME,
        });
    }
    let requested = options.end_frame - options.start_frame + 1;
    if requested > MAX_SMB1_TRACE_FRAMES as u64 {
        return Err(Smb1TraceError::WindowTooLarge {
            requested,
            maximum: MAX_SMB1_TRACE_FRAMES,
        });
    }
    Ok(())
}

fn requested_frame_count(options: Smb1TraceOptions) -> usize {
    usize::try_from(options.end_frame - options.start_frame + 1).unwrap_or(MAX_SMB1_TRACE_FRAMES)
}

fn trace_replay(
    mut machine: NesMachine,
    replay: &Replay,
    config: &TraceReplayConfig<'_>,
) -> Result<TraceRun, Smb1TraceError> {
    replay.validate(config.rom_sha256)?;
    let actual_mapper = machine.state.mapper.mapper_type().id();
    if replay.header.mapper != 0 && replay.header.mapper != actual_mapper {
        return Err(Smb1TraceError::Replay(ReplayError::MapperMismatch {
            expected: replay.header.mapper,
            actual: actual_mapper,
        }));
    }

    let options = config.options;
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    let mut samples = Vec::with_capacity(requested_frame_count(options));
    let mut previous = capture_sample(
        &machine,
        None,
        None,
        options,
        None,
        Smb1PlayerCoordinateWriteEvidence::default(),
        &mut samples,
    );

    let startup_frames = usize::from(replay.header.startup_frame_count);
    let mut source_exhausted = replay.inputs.is_empty();
    if machine.state.ppu.frame < options.end_frame {
        source_exhausted = true;
        for (source_frame, input) in replay.inputs.iter().copied().enumerate() {
            let applied_input = if source_frame < startup_frames {
                machine.clock_ppu_frame();
                None
            } else {
                let observe_coordinate_writes =
                    machine.state.ppu.frame.saturating_add(1) >= options.start_frame;
                let coordinate_writes = run_trace_frame(
                    &mut machine,
                    input,
                    config.instruction_limit_per_frame,
                    config.frame_driver,
                    observe_coordinate_writes,
                )?;
                Some((input.into(), coordinate_writes))
            };
            let (applied_input, coordinate_writes) = applied_input.map_or(
                (None, Smb1PlayerCoordinateWriteEvidence::default()),
                |(input, writes)| (Some(input), writes),
            );
            previous = capture_sample(
                &machine,
                Some(source_frame),
                applied_input,
                options,
                Some(previous),
                coordinate_writes,
                &mut samples,
            );
            if machine.state.ppu.frame >= options.end_frame {
                source_exhausted = source_frame.saturating_add(1) >= replay.inputs.len();
                break;
            }
        }
    }

    Ok(TraceRun {
        metadata: Smb1TraceRunMetadata {
            source_sha256: hex_bytes(config.source_sha256),
            source_initial_state_sha256: config
                .initial_state_provenance
                .embedded_initial_state_sha256
                .clone(),
            initial_state_provenance: config.initial_state_provenance.clone(),
            input_frames: replay.inputs.len(),
            input_stream_sha256: input_stream_sha256(replay),
            startup_frame_count: replay.header.startup_frame_count,
            ram_init_mode: ram_init_name(replay.header.ram_init_mode).to_string(),
            legality_mode: legality_name(replay.header.legality_mode).to_string(),
            frame_phase: config.frame_driver.phase_summary(),
            captured_frames: samples.len(),
            source_exhausted,
            last_absolute_frame: machine.state.ppu.frame,
        },
        samples,
    })
}

fn run_trace_frame(
    machine: &mut NesMachine,
    input: FrameInput,
    instruction_limit: u64,
    frame_driver: FrameDriverConfig,
    observe_coordinate_writes: bool,
) -> Result<Smb1PlayerCoordinateWriteEvidence, Smb1TraceError> {
    if !observe_coordinate_writes {
        run_frame_with_phase_unobserved(machine, input, instruction_limit, frame_driver)?;
        return Ok(Smb1PlayerCoordinateWriteEvidence::default());
    }
    let mut evidence = Smb1PlayerCoordinateWriteEvidence::default();
    let mut previous_page = machine.peek_cpu(crate::smb1::PLAYER_PAGE);
    let mut previous_x = machine.peek_cpu(crate::smb1::PLAYER_X);
    run_frame_with_phase_ram_write_observer(
        machine,
        input,
        instruction_limit,
        frame_driver,
        |machine, step| {
            evidence.observe(machine, step, &mut previous_page, &mut previous_x);
        },
    )?;
    Ok(evidence)
}

fn input_stream_sha256(replay: &Replay) -> String {
    let mut bytes = Vec::with_capacity(replay.inputs.len().saturating_mul(2));
    for input in &replay.inputs {
        bytes.push(input.port1);
        bytes.push(input.port2);
    }
    hex_bytes(&nes_cartridge::sha256::sha256(&bytes))
}

fn capture_sample(
    machine: &NesMachine,
    source_frame: Option<usize>,
    input: Option<Smb1TraceInput>,
    options: Smb1TraceOptions,
    previous: Option<(Smb1FrameState, Smb1ObjectEvidence)>,
    player_coordinate_writes: Smb1PlayerCoordinateWriteEvidence,
    samples: &mut Vec<Smb1TraceSample>,
) -> (Smb1FrameState, Smb1ObjectEvidence) {
    let absolute_frame = machine.state.ppu.frame;
    let state = Smb1FrameState::from_machine_with_ram_fingerprint(machine);
    let object_evidence = Smb1ObjectEvidence::from_machine(machine);
    if absolute_frame >= options.start_frame && absolute_frame <= options.end_frame {
        let fish_hit_evidence = previous.map_or_else(
            Smb1FishHitEvidence::default,
            |(previous_state, previous_objects)| {
                smb1_fish_hit_evidence(previous_state, previous_objects, state, object_evidence)
            },
        );
        samples.push(Smb1TraceSample {
            absolute_frame,
            source_frame,
            input,
            ram_fingerprint: state.ram_fingerprint.unwrap_or_default(),
            core_state_hash: core_state_hash(machine),
            state,
            area_pointer: machine.peek_cpu(AREA_POINTER),
            screen_geometry: Smb1ScreenGeometryEvidence::from_machine(machine),
            player_coordinate_writes,
            object_evidence,
            fish_hit_evidence,
            hotspot_signature: smb1_hotspot_signature_from_evidence(state, object_evidence),
        });
    }
    (state, object_evidence)
}

fn merge_matching_samples(
    maru: &[Smb1TraceSample],
    happylee: &[Smb1TraceSample],
) -> Vec<Smb1TracePair> {
    let mut pairs = Vec::with_capacity(maru.len().min(happylee.len()));
    let mut maru_index = 0;
    let mut happylee_index = 0;
    while maru_index < maru.len() && happylee_index < happylee.len() {
        let maru_sample = maru[maru_index];
        let happylee_sample = happylee[happylee_index];
        match maru_sample
            .absolute_frame
            .cmp(&happylee_sample.absolute_frame)
        {
            std::cmp::Ordering::Less => maru_index += 1,
            std::cmp::Ordering::Greater => happylee_index += 1,
            std::cmp::Ordering::Equal => {
                pairs.push(Smb1TracePair::new(maru_sample, happylee_sample));
                maru_index += 1;
                happylee_index += 1;
            }
        }
    }
    pairs
}

fn typed_state_equal(mut maru: Smb1FrameState, mut happylee: Smb1FrameState) -> bool {
    maru.ram_fingerprint = None;
    happylee.ram_fingerprint = None;
    maru == happylee
}

fn core_state_hash(machine: &NesMachine) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    machine.state.hash(&mut hasher);
    hasher.finish()
}

fn ram_init_name(mode: nes_core::RamInitMode) -> &'static str {
    match mode {
        nes_core::RamInitMode::Zero => "zero",
        nes_core::RamInitMode::FceuxDefaultPattern => "fceux-default-pattern",
    }
}

fn legality_name(mode: nes_core::LegalityMode) -> &'static str {
    match mode {
        nes_core::LegalityMode::StrictNoContradictoryDirections => {
            "strict-no-contradictory-directions"
        }
        nes_core::LegalityMode::Permissive => "permissive",
    }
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
    use super::{
        compare_smb1_traces, Smb1TraceError, Smb1TraceOptions, Smb1TraceRequest,
        MAX_SMB1_TRACE_FRAMES,
    };
    use crate::{FrameDriverConfig, Smb1InitialStateProvenance};
    use nes_core::{FrameInput, LegalityMode, NesMachine, RamInitMode, Replay, ReplayHeader};

    fn test_machine_and_rom() -> (NesMachine, [u8; 32]) {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;
        rom[6] = 1;
        let cartridge = nes_cartridge::Cartridge::from_bytes(&rom).expect("test ROM parses");
        let rom_sha256 = nes_cartridge::sha256::sha256(&rom);
        (
            NesMachine::new(cartridge).expect("test machine constructs"),
            rom_sha256,
        )
    }

    fn replay(rom_sha256: [u8; 32], inputs: Vec<FrameInput>, startup: u16) -> Replay {
        let header = ReplayHeader {
            rom_sha256,
            startup_frame_count: startup,
            legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
            ram_init_mode: RamInitMode::Zero,
            ..ReplayHeader::default()
        };
        Replay::new(header, inputs)
    }

    #[test]
    fn identical_traces_have_no_divergence_and_serialize_no_pixels() {
        let (machine, rom_sha256) = test_machine_and_rom();
        let inputs = vec![FrameInput::new(0, 0); 4];
        let left = replay(rom_sha256, inputs.clone(), 0);
        let right = replay(rom_sha256, inputs, 0);
        let report = compare_smb1_traces(
            &machine,
            &left,
            &right,
            Smb1TraceRequest {
                rom_sha256,
                maru_source_sha256: [1; 32],
                happylee_source_sha256: [2; 32],
                options: Smb1TraceOptions {
                    start_frame: 0,
                    end_frame: 3,
                    context_radius: 4,
                },
                instruction_limit_per_frame: 2_000_000,
            },
        )
        .expect("identical trace compares");
        assert_eq!(report.schema_version, 7);
        assert_eq!(report.matched_frames, 4);
        assert_eq!(report.frame_rule_phase_matches, 4);
        assert!(report.input_stream_sha256_match);
        assert!(report.first_frame_rule_phase_difference.is_none());
        assert!(report.first_input_difference.is_none());
        assert!(report.first_smb1_state_difference.is_none());
        assert!(report.first_ram_difference.is_none());
        assert!(report.first_core_state_difference.is_none());
        assert!(serde_json::to_string(&report)
            .expect("trace serializes")
            .find("pixels")
            .is_none());
    }

    #[test]
    fn legal_input_difference_is_reported_at_absolute_frame() {
        let (machine, rom_sha256) = test_machine_and_rom();
        let left = replay(rom_sha256, vec![FrameInput::new(0, 0); 4], 0);
        let right = replay(
            rom_sha256,
            vec![
                FrameInput::new(0, 0),
                FrameInput::new(nes_core::ControllerButton::A, 0),
                FrameInput::new(0, 0),
                FrameInput::new(0, 0),
            ],
            0,
        );
        let report = compare_smb1_traces(
            &machine,
            &left,
            &right,
            Smb1TraceRequest {
                rom_sha256,
                maru_source_sha256: [1; 32],
                happylee_source_sha256: [2; 32],
                options: Smb1TraceOptions {
                    start_frame: 0,
                    end_frame: 3,
                    context_radius: 1,
                },
                instruction_limit_per_frame: 2_000_000,
            },
        )
        .expect("legal input difference compares");
        assert_eq!(
            report
                .first_input_difference
                .expect("input difference")
                .absolute_frame,
            2
        );
    }

    #[test]
    fn startup_alignment_is_reported_separately_from_applied_input() {
        let (machine, rom_sha256) = test_machine_and_rom();
        let left = replay(rom_sha256, vec![FrameInput::new(0, 0); 4], 0);
        let right = replay(rom_sha256, vec![FrameInput::new(0, 0); 4], 1);
        let report = compare_smb1_traces(
            &machine,
            &left,
            &right,
            Smb1TraceRequest {
                rom_sha256,
                maru_source_sha256: [1; 32],
                happylee_source_sha256: [2; 32],
                options: Smb1TraceOptions {
                    start_frame: 0,
                    end_frame: 3,
                    context_radius: 1,
                },
                instruction_limit_per_frame: 2_000_000,
            },
        )
        .expect("startup difference compares");
        assert_eq!(report.maru.startup_frame_count, 0);
        assert_eq!(report.happylee.startup_frame_count, 1);
        assert_eq!(
            report
                .first_input_difference
                .expect("startup input alignment difference")
                .absolute_frame,
            1
        );
    }

    #[test]
    fn source_exhaustion_is_reported_even_when_the_window_is_after_the_source() {
        let (machine, rom_sha256) = test_machine_and_rom();
        let left = replay(rom_sha256, vec![FrameInput::new(0, 0); 2], 0);
        let right = replay(rom_sha256, vec![FrameInput::new(0, 0); 2], 0);
        let report = compare_smb1_traces(
            &machine,
            &left,
            &right,
            Smb1TraceRequest {
                rom_sha256,
                maru_source_sha256: [1; 32],
                happylee_source_sha256: [2; 32],
                options: Smb1TraceOptions {
                    start_frame: 5,
                    end_frame: 5,
                    context_radius: 0,
                },
                instruction_limit_per_frame: 2_000_000,
            },
        )
        .expect("post-source trace compares");
        assert_eq!(report.maru.captured_frames, 0);
        assert!(report.maru.source_exhausted);
        assert!(report.happylee.source_exhausted);
        assert_eq!(report.matched_frames, 0);
    }

    #[test]
    fn single_trace_captures_bounded_internal_samples_and_input_provenance() {
        let (machine, rom_sha256) = test_machine_and_rom();
        let replay = replay(rom_sha256, vec![FrameInput::new(0, 0); 6], 2);
        let report = super::trace_smb1_single(
            &machine,
            &replay,
            super::Smb1SingleTraceRequest {
                rom_sha256,
                source_sha256: [3; 32],
                options: Smb1TraceOptions {
                    start_frame: 2,
                    end_frame: 3,
                    context_radius: 0,
                },
                instruction_limit_per_frame: 2_000_000,
            },
        )
        .expect("single trace succeeds");
        assert_eq!(report.schema, super::SMB1_SINGLE_TRACE_SCHEMA);
        assert_eq!(report.schema_version, 6);
        assert_eq!(report.metadata.captured_frames, 2);
        assert_eq!(report.samples[0].absolute_frame, 2);
        assert_eq!(report.samples[0].source_frame, Some(1));
        assert!(report.samples[0].input.is_none());
        assert_eq!(report.samples[1].absolute_frame, 3);
        assert_eq!(report.samples[1].source_frame, Some(2));
        assert!(report.samples[1].input.is_some());
        assert_eq!(report.metadata.input_stream_sha256.len(), 64);
        assert_eq!(report.metadata.frame_phase.mode, "ppu_boundary");
        let serialized = serde_json::to_string(&report).expect("single trace serializes");
        assert!(serialized.find("pixels").is_none());
        assert!(serialized.contains("\"area_pointer\""));
        assert!(serialized.contains("\"screen_geometry\""));
        assert!(serialized.contains("\"player_coordinate_writes\""));
    }

    #[test]
    fn screen_geometry_preserves_raw_wrap_and_clamp_bytes() {
        let (mut machine, _) = test_machine_and_rom();
        machine.write_cpu(super::SCREEN_LEFT_PAGE, 0x0d);
        machine.write_cpu(super::SCREEN_RIGHT_PAGE, 0x0e);
        machine.write_cpu(super::SCREEN_RIGHT_X, 0x16);
        machine.write_cpu(super::PLAYER_RELATIVE_X, 0xf2);
        machine.write_cpu(super::PLAYER_OFFSCREEN_BITS, 0x80);
        machine.write_cpu(super::SCROLL_LOCK, 1);

        let evidence = super::Smb1ScreenGeometryEvidence::from_machine(&machine);
        assert_eq!(evidence.screen_left_page, 0x0d);
        assert_eq!(evidence.screen_right_page, 0x0e);
        assert_eq!(evidence.screen_right_x, 0x16);
        assert_eq!(evidence.player_relative_x, 0xf2);
        assert_eq!(evidence.player_offscreen_bits, 0x80);
        assert_eq!(evidence.scroll_lock, 1);
    }

    #[test]
    fn coordinate_write_evidence_keeps_counts_and_final_producers() {
        let (mut machine, _) = test_machine_and_rom();
        let mut evidence = super::Smb1PlayerCoordinateWriteEvidence::default();
        let mut previous_page = machine.peek_cpu(crate::smb1::PLAYER_PAGE);
        let mut previous_x = machine.peek_cpu(crate::smb1::PLAYER_X);

        let first = machine.step_instruction();
        machine.write_cpu(crate::smb1::PLAYER_PAGE, 0x0d);
        evidence.observe(&machine, first, &mut previous_page, &mut previous_x);
        let second = machine.step_instruction();
        machine.write_cpu(crate::smb1::PLAYER_PAGE, 0x0e);
        machine.write_cpu(crate::smb1::PLAYER_X, 0x16);
        evidence.observe(&machine, second, &mut previous_page, &mut previous_x);

        assert_eq!(evidence.player_page_changes, 2);
        assert_eq!(evidence.first_player_page_change_pc, Some(first.pc_before));
        assert_eq!(evidence.final_player_page_change_pc, Some(second.pc_before));
        assert_eq!(evidence.player_x_changes, 1);
        assert_eq!(evidence.first_player_x_change_pc, Some(second.pc_before));
        assert_eq!(evidence.final_player_x_change_pc, Some(second.pc_before));
    }

    #[test]
    fn checkpoint_trace_matches_clean_reset_window_samples() {
        let (machine, rom_sha256) = test_machine_and_rom();
        let replay = replay(rom_sha256, vec![FrameInput::new(0, 0); 6], 2);
        let options = Smb1TraceOptions {
            start_frame: 2,
            end_frame: 4,
            context_radius: 0,
        };
        let provenance = Smb1InitialStateProvenance::from_replay(&replay);
        let clean_reset = super::trace_smb1_single_with_provenance_and_frame_driver(
            &machine,
            &replay,
            super::Smb1SingleTraceRequest {
                rom_sha256,
                source_sha256: [9; 32],
                options,
                instruction_limit_per_frame: 2_000_000,
            },
            &provenance,
            FrameDriverConfig::default(),
        )
        .expect("clean-reset trace");
        let checkpoint = crate::machine_at_replay_frame_with_frame_driver(
            machine,
            &replay,
            2,
            2_000_000,
            FrameDriverConfig::default(),
        )
        .expect("trace checkpoint");
        let suffix = super::trace_smb1_window_from_checkpoint_with_provenance_and_frame_driver(
            &checkpoint,
            &replay,
            super::Smb1SingleTraceRequest {
                rom_sha256,
                source_sha256: [9; 32],
                options,
                instruction_limit_per_frame: 2_000_000,
            },
            &provenance,
            FrameDriverConfig::default(),
        )
        .expect("checkpoint trace");
        assert_eq!(suffix.samples, clean_reset.samples);
        assert_eq!(suffix.metadata, clean_reset.metadata);
    }

    #[test]
    fn single_trace_reports_source_exhaustion_after_requested_window() {
        let (machine, rom_sha256) = test_machine_and_rom();
        let replay = replay(rom_sha256, vec![FrameInput::new(0, 0); 2], 0);
        let report = super::trace_smb1_single(
            &machine,
            &replay,
            super::Smb1SingleTraceRequest {
                rom_sha256,
                source_sha256: [4; 32],
                options: Smb1TraceOptions {
                    start_frame: 5,
                    end_frame: 5,
                    context_radius: 0,
                },
                instruction_limit_per_frame: 2_000_000,
            },
        )
        .expect("post-source single trace succeeds");
        assert!(report.metadata.source_exhausted);
        assert_eq!(report.metadata.captured_frames, 0);
        assert!(report.samples.is_empty());
    }

    #[test]
    fn single_trace_honors_post_boundary_frame_driver() {
        let (machine, rom_sha256) = test_machine_and_rom();
        let replay = replay(rom_sha256, vec![FrameInput::new(0, 0); 3], 0);
        let report = super::trace_smb1_single_with_provenance_and_frame_driver(
            &machine,
            &replay,
            super::Smb1SingleTraceRequest {
                rom_sha256,
                source_sha256: [5; 32],
                options: Smb1TraceOptions {
                    start_frame: 1,
                    end_frame: 1,
                    context_radius: 0,
                },
                instruction_limit_per_frame: 2_000_000,
            },
            &Smb1InitialStateProvenance::from_replay(&replay),
            FrameDriverConfig::after_boundary(20, 0).expect("valid post-boundary phase"),
        )
        .expect("post-boundary single trace succeeds");
        assert_eq!(report.metadata.captured_frames, 1);
        assert!(report.samples[0].state.ppu_scanline >= 20);
        assert_eq!(report.metadata.frame_phase.mode, "after_boundary");
        assert_eq!(report.metadata.frame_phase.scanline, Some(20));
    }

    #[test]
    fn trace_window_is_hard_bounded() {
        let options = Smb1TraceOptions {
            start_frame: 0,
            end_frame: MAX_SMB1_TRACE_FRAMES as u64,
            context_radius: 0,
        };
        assert!(matches!(
            super::validate_options(options),
            Err(Smb1TraceError::WindowTooLarge { .. })
        ));
    }
}
