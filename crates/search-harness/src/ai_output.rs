//! Stable, machine-readable search evidence for AI route analysis.
//!
//! A scalar objective is useful for pruning, but it is not enough to explain
//! why a route is promising. This module emits ranked candidate input streams,
//! deterministic per-frame observations, sparse exact mutable memory, channel
//! and mapper registers, bus evidence, final machine state, replay identity,
//! and baseline provenance in JSON-friendly structures. The report contains
//! only a framebuffer hash, never a pixel frame; an AI consumer can therefore
//! reason from emulator internals without an image model.

use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use serde::Serialize;

use nes_cartridge::MapperState;
use nes_core::{
    BusAccessKind, ControllerButton, DmcFetch, FrameInput, LegalityMode, NesMachine, NesState,
};

use crate::smb1::{
    Smb1CheckpointIdentity, Smb1FlagpolePostContactOutcome, Smb1InitialStateProvenance,
};
use crate::{
    replay_for_inputs_with_mode, FramePhaseSummary, HarnessError, SearchCandidate, SearchConfig,
    SearchResult,
};

/// A named zero-page or CPU-address-space watch exposed to an AI consumer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchSpec {
    /// Stable field name in JSON output.
    pub name: String,
    /// CPU address observed through a side-effect-free peek.
    pub address: u16,
}

/// Optional branch provenance attached to a search report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaselineOutputOptions {
    /// SHA-256 of the original source movie/replay.
    pub source_sha256: [u8; 32],
    /// Frame at which the search checkpoint was taken.
    pub branch_frame: usize,
    /// Verified baseline frames before the replacement window.
    pub prefix_frames: usize,
    /// Verified baseline frames after the replacement window.
    pub suffix_frames: usize,
    /// Full verified input stream used to generate aligned progress evidence.
    /// This is consumed only when a JSON AI report is requested.
    pub baseline_inputs: Vec<FrameInput>,
}

/// Validation provenance attached to an AI search report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SearchValidationEvidence {
    /// Exact baseline checkpoint identity used for segmented continuation.
    pub checkpoint_identity: Smb1CheckpointIdentity,
    /// Scope used to rank retained candidates.
    pub checkpoint_validation_scope: &'static str,
    /// Scope required for candidate promotion.
    pub clean_reset_validation_scope: &'static str,
    /// Whether the selected candidate was sent through the clean-reset path.
    pub clean_reset_attempted: bool,
    /// Whether the selected candidate completed the clean-reset measurement.
    pub clean_reset_validated: bool,
    /// Stable reason code for promotion, rejection, or a prefilter skip.
    pub promotion_reason: &'static str,
    /// Whether the strict record-candidate gate passed.
    pub record_candidate: bool,
    /// Applied startup state and embedded source metadata for the baseline.
    pub initial_state_provenance: Smb1InitialStateProvenance,
    /// Candidate finish diagnostic retained for AI ranking; this does not
    /// change the strict promotion gate.
    pub candidate_post_contact_outcome: Option<Smb1FlagpolePostContactOutcome>,
}

/// Controls the amount of evidence emitted per retained candidate.
#[derive(Debug, Clone, Default)]
pub struct SearchOutputOptions {
    /// Named memory observations to include on every candidate frame.
    pub watches: Vec<WatchSpec>,
    /// Maximum number of ranked candidates to serialize.
    pub top_k: usize,
    /// Optional baseline-window provenance.
    pub baseline: Option<BaselineOutputOptions>,
    /// Scope of the emitted candidate inputs, such as a full route or branch window.
    pub candidate_scope: String,
    /// Path where the CLI wrote a replay artifact, when one was requested.
    pub artifact_path: Option<String>,
    /// Optional checkpoint and promotion-gate provenance.
    pub validation: Option<SearchValidationEvidence>,
}

/// A controller input in an AI-friendly named object.
#[derive(Debug, Clone, Serialize)]
pub struct AiInput {
    /// Controller 1 raw button mask.
    pub port1: u8,
    /// Controller 2 raw button mask.
    pub port2: u8,
    /// Controller 1 buttons represented by stable names.
    pub port1_buttons: Vec<String>,
    /// Controller 2 buttons represented by stable names.
    pub port2_buttons: Vec<String>,
    /// Whether both ports satisfy the report's legality policy.
    pub legal_under_policy: bool,
}

/// Deterministic machine summary at a frame boundary.
#[derive(Debug, Clone, Serialize)]
pub struct AiStateSummary {
    /// Completed PPU frame.
    pub frame: u64,
    /// CPU program counter.
    pub pc: u16,
    /// CPU registers.
    pub a: u8,
    /// CPU stack pointer.
    pub sp: u8,
    /// CPU X register.
    pub x: u8,
    /// CPU Y register.
    pub y: u8,
    /// CPU status register.
    pub status: u8,
    /// Most recently executed opcode.
    pub current_opcode: u8,
    /// Whether the CPU is halted on a KIL/JAM instruction.
    pub halted: bool,
    /// Total CPU cycles.
    pub cpu_cycles: u64,
    /// Total completed instructions.
    pub instructions: u64,
    /// Current PPU scanline.
    pub scanline: u16,
    /// Current PPU dot.
    pub dot: u16,
    /// Active mapper ID.
    pub mapper: u16,
    /// SHA-256 of the indexed framebuffer.
    pub frame_hash: String,
}

/// One exact byte change between adjacent frame boundaries.
#[derive(Debug, Clone, Serialize)]
pub struct AiMemoryChange {
    /// Mutable memory region containing the byte.
    pub region: &'static str,
    /// Region-relative or CPU-visible address, depending on `region`.
    pub address: u16,
    /// Byte value at the preceding boundary.
    pub before: u8,
    /// Byte value at the current boundary.
    pub after: u8,
}

/// Sparse exact snapshot of mutable memory outside the typed register state.
#[derive(Debug, Clone, Serialize)]
pub struct AiMemorySnapshot {
    /// Nonzero internal CPU RAM bytes at `$0000-$07FF`; absent keys are zero.
    pub ram_nonzero: BTreeMap<String, u8>,
    /// Nonzero physical nametable RAM bytes at `$2000-$2FFF`.
    pub ppu_ram_nonzero: BTreeMap<String, u8>,
    /// Nonzero cartridge PRG-RAM bytes at `$6000-$7FFF`.
    pub prg_ram_nonzero: BTreeMap<String, u8>,
    /// Nonzero CHR-RAM bytes at `$0000-$1FFF`; empty for CHR-ROM cartridges.
    pub chr_ram_nonzero: BTreeMap<String, u8>,
}

/// Compact memory evidence for one frame boundary.
#[derive(Debug, Clone, Serialize)]
pub struct AiMemoryState {
    /// Present only at the report's exact start boundary. Later observations
    /// reconstruct memory from this snapshot and the ordered deltas below.
    pub snapshot: Option<AiMemorySnapshot>,
    /// Exact changes since the previous frame boundary.
    pub changes: Vec<AiMemoryChange>,
}

/// PPU registers and non-pixel rendering state visible to an AI consumer.
#[derive(Debug, Clone, Serialize)]
pub struct AiPpuState {
    /// PPUCTRL register.
    pub ctrl: u8,
    /// PPUMASK register.
    pub mask: u8,
    /// PPUSTATUS register.
    pub status: u8,
    /// OAM address register.
    pub oam_addr: u8,
    /// Current VRAM address.
    pub v: u16,
    /// Temporary VRAM address.
    pub t: u16,
    /// Fine X scroll.
    pub fine_x: u8,
    /// Stable render-line VRAM address.
    pub render_line_v: u16,
    /// First/second write latch.
    pub write_latch: bool,
    /// PPUDATA read buffer.
    pub data_read_buffer: u8,
    /// Remaining PPU-dot window in which a second `$2007` read is ignored.
    pub data_port_recovery_dots: u8,
    /// Current scanline.
    pub scanline: u16,
    /// Current PPU dot.
    pub dot: u16,
    /// Completed frame count.
    pub frame: u64,
    /// PPU open-bus value.
    pub open_bus: u8,
    /// Pending NMI latch.
    pub nmi_pending: bool,
    /// Present only at the report's exact start boundary; absent keys are zero.
    pub oam_snapshot: Option<BTreeMap<String, u8>>,
    /// OAM changes since the previous frame boundary.
    pub oam_changes: Vec<AiMemoryChange>,
    /// Complete palette RAM at the start boundary, including zero entries.
    pub palette_snapshot: Option<Vec<u8>>,
    /// Palette changes since the previous frame boundary.
    pub palette_changes: Vec<AiMemoryChange>,
}

/// Pulse-channel internals, including timers and envelope/sweep latches.
#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct AiPulseState {
    /// Duty sequence selection.
    pub duty: u8,
    /// Current duty sequence position.
    pub duty_step: u8,
    /// Length-counter halt/envelope-loop flag.
    pub halt: bool,
    /// Constant-volume flag.
    pub constant_volume: bool,
    /// Envelope period or constant volume.
    pub volume: u8,
    /// Envelope divider.
    pub envelope_divider: u8,
    /// Envelope decay level.
    pub envelope_decay: u8,
    /// Envelope restart latch.
    pub envelope_start: bool,
    /// Sweep enabled flag.
    pub sweep_enabled: bool,
    /// Sweep period.
    pub sweep_period: u8,
    /// Sweep negate flag.
    pub sweep_negate: bool,
    /// Sweep shift count.
    pub sweep_shift: u8,
    /// Sweep divider.
    pub sweep_divider: u8,
    /// Sweep reload latch.
    pub sweep_reload: bool,
    /// Timer period.
    pub timer_period: u16,
    /// Current timer.
    pub timer: u16,
    /// Remaining length counter.
    pub length_counter: u8,
}

/// Triangle-channel internals.
#[derive(Debug, Clone, Serialize)]
pub struct AiTriangleState {
    /// Control/length-counter halt flag.
    pub control: bool,
    /// Linear-counter reload value.
    pub linear_reload_value: u8,
    /// Current linear-counter value.
    pub linear_counter: u8,
    /// Linear-counter reload latch.
    pub linear_reload: bool,
    /// Timer period.
    pub timer_period: u16,
    /// Current timer.
    pub timer: u16,
    /// Waveform phase.
    pub sequence_step: u8,
    /// Remaining length counter.
    pub length_counter: u8,
}

/// Noise-channel internals.
#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct AiNoiseState {
    /// Envelope-loop/length-counter halt flag.
    pub halt: bool,
    /// Constant-volume flag.
    pub constant_volume: bool,
    /// Envelope period or constant volume.
    pub volume: u8,
    /// Envelope divider.
    pub envelope_divider: u8,
    /// Envelope decay level.
    pub envelope_decay: u8,
    /// Envelope restart latch.
    pub envelope_start: bool,
    /// Short/long feedback tap selection.
    pub mode: bool,
    /// Timer period.
    pub timer_period: u16,
    /// Current timer.
    pub timer: u16,
    /// Fifteen-bit LFSR state.
    pub shift_register: u16,
    /// Remaining length counter.
    pub length_counter: u8,
}

/// DMC internals, including the pending memory request boundary.
#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct AiDmcState {
    /// IRQ enable flag.
    pub irq_enabled: bool,
    /// Loop-at-end flag.
    pub loop_flag: bool,
    /// Rate-table index.
    pub rate_index: u8,
    /// Output level.
    pub output_level: u8,
    /// Current timer.
    pub timer: u16,
    /// Configured sample address.
    pub sample_address: u16,
    /// Configured sample length.
    pub sample_length: u16,
    /// Next sample address.
    pub current_address: u16,
    /// Bytes remaining.
    pub bytes_remaining: u16,
    /// One-byte sample buffer.
    pub sample_buffer: u8,
    /// Whether the sample buffer is empty.
    pub sample_buffer_empty: bool,
    /// Output shift register.
    pub shift_register: u8,
    /// Bits remaining in the shift register.
    pub bits_remaining: u8,
    /// Whether the output unit is currently silent.
    pub silence: bool,
    /// Stage of the current sample fetch: `idle`, `scheduled`, `ready`, or
    /// `aborted`.
    pub fetch: &'static str,
    /// Cycles until a scheduled fetch asks for the CPU bus.
    pub fetch_delay: u8,
    /// CPU cycles since playback last stopped, saturating at three.
    pub cycles_since_stop: u8,
}

/// Complete deterministic APU state used for route analysis.
#[derive(Debug, Clone, Serialize)]
pub struct AiApuState {
    /// Raw CPU-visible `$4000-$4013` register bytes.
    pub registers: Vec<u8>,
    /// Channel-enable status register.
    pub status: u8,
    /// Frame-counter mode and IRQ-inhibit bits.
    pub frame_counter: u8,
    /// Current frame-counter cycle.
    pub frame_cycle: u32,
    /// Frame IRQ latch.
    pub frame_irq: bool,
    /// DMC IRQ latch.
    pub dmc_irq: bool,
    /// First pulse channel.
    pub pulse1: AiPulseState,
    /// Second pulse channel.
    pub pulse2: AiPulseState,
    /// Triangle channel.
    pub triangle: AiTriangleState,
    /// Noise channel.
    pub noise: AiNoiseState,
    /// DMC channel.
    pub dmc: AiDmcState,
    /// Deterministic mixed sample value.
    pub sample: u16,
}

/// Mapper registers and IRQ state used by the current cartridge.
#[derive(Debug, Clone, Serialize)]
pub struct AiMapperState {
    /// Numeric mapper ID.
    pub id: u16,
    /// Current nametable mirroring mode.
    pub mirroring: String,
    /// Whether the mapper currently asserts an IRQ.
    pub irq_pending: bool,
    /// Stable register names and unsigned values.
    pub registers: BTreeMap<String, u64>,
}

/// Controller shift/latch internals in addition to the input mask.
#[derive(Debug, Clone, Serialize)]
pub struct AiControllerState {
    /// Current port 1 button mask.
    pub port1_buttons: u8,
    /// Port 1 serial shift register.
    pub port1_shift: u8,
    /// Current port 2 button mask.
    pub port2_buttons: u8,
    /// Port 2 serial shift register.
    pub port2_shift: u8,
    /// Strobe latch.
    pub strobe: bool,
}

/// Master timing counters at the frame boundary.
#[derive(Debug, Clone, Serialize)]
pub struct AiTimingState {
    /// Cumulative CPU cycles.
    pub cpu_cycles: u64,
    /// Cumulative PPU dots.
    pub ppu_dots: u64,
    /// Cumulative frame count.
    pub frame_count: u64,
    /// Current scanline.
    pub scanline: u16,
    /// Current dot.
    pub dot: u16,
    /// Odd-frame flag.
    pub is_odd_frame: bool,
}

/// One bus access from the most recently completed CPU/DMA operation.
#[derive(Debug, Clone, Serialize)]
pub struct AiBusAccess {
    /// CPU address placed on the bus.
    pub address: u16,
    /// Value transferred.
    pub value: u8,
    /// Lowercase access direction (`read` or `write`).
    pub kind: &'static str,
}

/// Typed emulator internals at a frame boundary.
#[derive(Debug, Clone, Serialize)]
pub struct AiInternalState {
    /// Hash of the complete copyable mutable state, useful for deduplication.
    pub state_hash: String,
    /// Exact sparse memory and frame-to-frame changes.
    pub memory: AiMemoryState,
    /// PPU register, OAM, and palette state.
    pub ppu: AiPpuState,
    /// APU channels, timers, IRQs, and DMC request state.
    pub apu: AiApuState,
    /// Mapper bank registers, mirroring, and IRQ state.
    pub mapper: AiMapperState,
    /// Controller latches and serial shift registers.
    pub controller: AiControllerState,
    /// Master timing counters.
    pub timing: AiTimingState,
    /// CPU open-bus and OAM DMA state.
    pub cpu_open_bus: u8,
    /// OAM DMA source page.
    pub oam_dma_page: u8,
    /// OAM DMA byte index.
    pub oam_dma_index: u16,
    /// Whether OAM DMA is pending.
    pub oam_dma_pending: bool,
    /// Latest bounded bus activity from the operation before this boundary.
    pub last_bus_accesses: Vec<AiBusAccess>,
}

/// Per-frame observation for one candidate route.
#[derive(Debug, Clone, Serialize)]
pub struct AiFrameObservation {
    /// Zero-based frame position within this candidate.
    pub frame_index: usize,
    /// Input applied for the frame.
    pub input: AiInput,
    /// Objective value after the frame.
    pub score: u64,
    /// Machine state summary after the frame.
    pub state: AiStateSummary,
    /// Named side-effect-free memory watches after the frame.
    pub watches: BTreeMap<String, u8>,
    /// Typed emulator internals; no pixel data is included.
    pub internal: AiInternalState,
}

/// One replayable retained candidate in the AI report.
#[derive(Debug, Clone, Serialize)]
pub struct AiCandidate {
    /// Stable rank after score and input tie-breaking.
    pub rank: usize,
    /// Final objective score.
    pub score: u64,
    /// Candidate frame inputs.
    pub inputs: Vec<AiInput>,
    /// Per-frame observations for route comparison.
    pub observations: Vec<AiFrameObservation>,
    /// Compact progress comparison against the verified baseline, when present.
    pub progress: Option<AiProgressComparison>,
    /// Final machine state.
    pub final_state: AiStateSummary,
    /// SHA-256 of the encoded canonical replay artifact.
    pub replay_sha256: String,
    /// Encoded canonical replay length in bytes.
    pub replay_bytes: usize,
}

/// One compact verified-baseline frame used for aligned comparisons.
#[derive(Debug, Clone, Serialize)]
pub struct AiBaselineFrame {
    /// Zero-based frame offset from the branch checkpoint.
    pub frame_index: usize,
    /// Absolute frame in the source replay.
    pub absolute_frame: usize,
    /// Objective score under the current search objective.
    pub score: u64,
    /// Named watch values at this frame.
    pub watches: BTreeMap<String, u8>,
}

/// Baseline evidence shared by all retained candidates.
#[derive(Debug, Clone, Serialize)]
pub struct AiBaselineTrace {
    /// Absolute frame at which the branch checkpoint was taken.
    pub branch_frame: usize,
    /// Only the aligned comparison horizon is emitted.
    pub observations: Vec<AiBaselineFrame>,
}

/// Signed watch and score deltas at one candidate/baseline frame pair.
#[derive(Debug, Clone, Serialize)]
pub struct AiProgressFrame {
    /// Zero-based frame offset from the branch checkpoint.
    pub frame_index: usize,
    /// Absolute candidate frame.
    pub candidate_absolute_frame: usize,
    /// Absolute baseline frame used for alignment.
    pub baseline_absolute_frame: usize,
    /// Candidate score minus baseline score; negative is better for a
    /// lower-is-better objective.
    pub score_delta: i64,
    /// Candidate watch value minus baseline watch value.
    pub watch_deltas: BTreeMap<String, i16>,
    /// Candidate value minus baseline value for the selected progress watch.
    pub progress_delta: i16,
}

/// Summary that detects partial level progress before a complete frame rule.
#[derive(Debug, Clone, Serialize)]
pub struct AiProgressSummary {
    /// Watch used as the progress high-water mark, normally `mario_x`.
    pub progress_watch: String,
    /// Metric definition; this is not a claim of level completion.
    pub metric: &'static str,
    /// Highest selected progress value in the compared candidate window.
    pub candidate_max_value: u8,
    /// Highest selected progress value in the compared baseline window.
    pub baseline_max_value: u8,
    /// Candidate high-water mark minus baseline high-water mark.
    pub max_progress_advantage: i16,
    /// First relative frame where candidate progress is ahead of baseline.
    pub first_ahead_frame: Option<usize>,
    /// First candidate relative frame that reaches the baseline high-water mark.
    pub candidate_reaches_baseline_max_frame: Option<usize>,
    /// First baseline relative frame that reaches its high-water mark.
    pub baseline_reaches_baseline_max_frame: Option<usize>,
    /// Candidate frame minus baseline frame for reaching the same baseline
    /// high-water mark; negative means the candidate reached it sooner.
    pub level_frame_improvement: Option<i64>,
    /// Candidate score minus baseline score at the final compared frame.
    pub final_score_delta: i64,
    /// Candidate watch values minus baseline values at the final compared frame.
    pub final_watch_deltas: BTreeMap<String, i16>,
}

/// Per-candidate aligned progress evidence.
#[derive(Debug, Clone, Serialize)]
pub struct AiProgressComparison {
    /// Frame-by-frame compact deltas; full baseline values live once in the report.
    pub frames: Vec<AiProgressFrame>,
    /// High-water and partial frame-improvement summary.
    pub summary: AiProgressSummary,
}

/// Baseline-window provenance included in a report when branching from a run.
#[derive(Debug, Clone, Serialize)]
pub struct AiBaselineProvenance {
    /// Source movie/replay SHA-256.
    pub source_sha256: String,
    /// Branch checkpoint frame.
    pub branch_frame: usize,
    /// Verified prefix length.
    pub prefix_frames: usize,
    /// Verified suffix length.
    pub suffix_frames: usize,
}

/// Top-level schema consumed by downstream AI search/evaluation tools.
#[derive(Debug, Clone, Serialize)]
pub struct AiSearchReport {
    /// Stable schema identifier.
    pub schema: &'static str,
    /// Schema revision.
    pub schema_version: u32,
    /// Description of the visual payload retained for compatibility checks.
    pub observation_mode: &'static str,
    /// Target ROM SHA-256.
    pub rom_sha256: String,
    /// Mapper selected by the target cartridge.
    pub mapper: u16,
    /// Legality policy applied before simulation.
    pub legality_mode: String,
    /// Whether candidate inputs cover a full route or a replacement window.
    pub candidate_scope: String,
    /// Search configuration used to produce the candidates.
    pub config: AiConfigSummary,
    /// Number of child branches simulated.
    pub expanded: usize,
    /// Branch-generation and pruning accounting.
    pub search_stats: crate::SearchStats,
    /// Optional baseline-window provenance.
    pub baseline: Option<AiBaselineProvenance>,
    /// Explicit checkpoint versus clean-reset validation scope.
    pub validation: Option<SearchValidationEvidence>,
    /// Machine summary at the exact search start/checkpoint.
    pub start_state: AiStateSummary,
    /// Full typed internals at the exact search start/checkpoint.
    pub start_internal: AiInternalState,
    /// Named watches at the exact search start/checkpoint.
    pub start_watches: BTreeMap<String, u8>,
    /// Compact baseline observations shared by all candidate comparisons.
    pub baseline_trace: Option<AiBaselineTrace>,
    /// Replay artifact path supplied by the invoking CLI, if any.
    pub artifact_path: Option<String>,
    /// Ranked retained candidates.
    pub candidates: Vec<AiCandidate>,
}

/// Search settings reproduced in the AI report.
#[derive(Debug, Clone, Serialize)]
pub struct AiConfigSummary {
    /// Search depth in frame boundaries.
    pub depth: usize,
    /// Beam width after deduplication.
    pub beam_width: usize,
    /// Candidate count per expansion.
    pub candidate_count: usize,
    /// Per-frame instruction bound.
    pub instruction_limit_per_frame: u64,
    /// Optional stop score.
    pub target_score: Option<u64>,
    /// Whether a verified baseline input path was protected in the frontier.
    pub baseline_inputs_preserved: bool,
    /// Number of same-width exploratory slots requested for the coarse SMB1
    /// internal-state/hotspot frontier policy.
    pub exploration_slots: usize,
    /// Stable name of the frontier diversity policy.
    pub diversity_policy: &'static str,
    /// Frame handoff phase used while producing candidate observations.
    pub frame_phase: FramePhaseSummary,
}

/// Build deterministic AI evidence from a completed search.
pub fn build_ai_search_report<F>(
    start_machine: &NesMachine,
    result: &SearchResult,
    rom_sha256: [u8; 32],
    config: &SearchConfig,
    options: &SearchOutputOptions,
    objective: F,
) -> Result<AiSearchReport, HarnessError>
where
    F: Fn(&NesMachine) -> u64 + Copy,
{
    let mut candidates = result.ranked_candidates.clone();
    if candidates.is_empty() {
        candidates.push(SearchCandidate {
            machine: result.machine.clone(),
            inputs: result.inputs.clone(),
            score: result.score,
        });
    }
    let top_k = if options.top_k == 0 {
        candidates.len()
    } else {
        options.top_k
    };
    candidates.truncate(top_k);

    let comparison_horizon = candidates
        .iter()
        .map(|candidate| candidate.inputs.len())
        .max()
        .unwrap_or(0);
    let baseline_trace = build_baseline_trace(
        start_machine,
        options.baseline.as_ref(),
        comparison_horizon,
        config,
        &options.watches,
        objective,
    )?;
    let candidates = candidates
        .into_iter()
        .enumerate()
        .map(|(rank, candidate)| {
            let mut report = build_candidate(
                start_machine,
                &candidate,
                rank,
                rom_sha256,
                config,
                options,
                objective,
            )?;
            report.progress = baseline_trace
                .as_ref()
                .and_then(|trace| compare_progress(&report.observations, trace, &options.watches));
            Ok::<AiCandidate, HarnessError>(report)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let baseline = options.baseline.as_ref().map(|value| AiBaselineProvenance {
        source_sha256: hex_bytes(&value.source_sha256),
        branch_frame: value.branch_frame,
        prefix_frames: value.prefix_frames,
        suffix_frames: value.suffix_frames,
    });
    Ok(AiSearchReport {
        schema: "nes-speedrun-search",
        schema_version: 6,
        observation_mode: "internal-state-with-frame-hashes",
        rom_sha256: hex_bytes(&rom_sha256),
        mapper: start_machine.state.mapper.mapper_type().id(),
        legality_mode: legality_name(config.legality_mode).to_string(),
        candidate_scope: options.candidate_scope.clone(),
        config: AiConfigSummary {
            depth: config.depth,
            beam_width: config.beam_width,
            candidate_count: config.candidates.len(),
            instruction_limit_per_frame: config.instruction_limit_per_frame,
            target_score: config.target_score,
            baseline_inputs_preserved: config.baseline_inputs.is_some(),
            exploration_slots: config.exploration_slots,
            diversity_policy: if config.exploration_slots == 0 {
                "disabled"
            } else {
                "smb1-coarse-state+hotspot-signature"
            },
            frame_phase: config.frame_driver.phase_summary(),
        },
        expanded: result.expanded,
        search_stats: result.stats,
        baseline,
        validation: options.validation.clone(),
        start_state: state_summary(start_machine),
        start_internal: internal_state(start_machine, None),
        start_watches: collect_watches(start_machine, &options.watches),
        baseline_trace,
        artifact_path: options.artifact_path.clone(),
        candidates,
    })
}

impl AiSearchReport {
    /// Serialize the report as stable pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

fn build_candidate<F>(
    start_machine: &NesMachine,
    candidate: &SearchCandidate,
    rank: usize,
    rom_sha256: [u8; 32],
    config: &SearchConfig,
    options: &SearchOutputOptions,
    objective: F,
) -> Result<AiCandidate, HarnessError>
where
    F: Fn(&NesMachine) -> u64 + Copy,
{
    let mut replay = replay_for_inputs_with_mode(
        rom_sha256,
        candidate.inputs.clone(),
        "search-harness AI candidate".to_string(),
        config.legality_mode,
    );
    replay.header.bind_cartridge(&start_machine.cartridge);
    let encoded = replay.encode();
    let replay_sha256 = nes_cartridge::sha256::sha256(&encoded);
    let mut machine = start_machine.clone();
    let mut observations = Vec::with_capacity(candidate.inputs.len());
    let mut inputs = Vec::with_capacity(candidate.inputs.len());
    let mut previous_state = start_machine.state;
    for (frame_index, input) in candidate.inputs.iter().copied().enumerate() {
        crate::run_frame_with_phase_unobserved(
            &mut machine,
            input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        let ai_input = ai_input(input, config.legality_mode);
        inputs.push(ai_input.clone());
        observations.push(AiFrameObservation {
            frame_index,
            input: ai_input,
            score: objective(&machine),
            state: state_summary(&machine),
            watches: collect_watches(&machine, &options.watches),
            internal: internal_state(&machine, Some(&previous_state)),
        });
        previous_state = machine.state;
    }
    Ok(AiCandidate {
        rank: rank + 1,
        score: candidate.score,
        inputs,
        observations,
        progress: None,
        final_state: state_summary(&machine),
        replay_sha256: hex_bytes(&replay_sha256),
        replay_bytes: encoded.len(),
    })
}

fn build_baseline_trace<F>(
    start_machine: &NesMachine,
    options: Option<&BaselineOutputOptions>,
    horizon: usize,
    config: &SearchConfig,
    watches: &[WatchSpec],
    objective: F,
) -> Result<Option<AiBaselineTrace>, HarnessError>
where
    F: Fn(&NesMachine) -> u64 + Copy,
{
    let Some(options) = options else {
        return Ok(None);
    };
    let start = options.branch_frame.min(options.baseline_inputs.len());
    let end = start
        .saturating_add(horizon)
        .min(options.baseline_inputs.len());
    let mut machine = start_machine.clone();
    let mut observations = Vec::with_capacity(end.saturating_sub(start));
    for (frame_index, input) in options.baseline_inputs[start..end]
        .iter()
        .copied()
        .enumerate()
    {
        crate::run_frame_with_phase_unobserved(
            &mut machine,
            input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        observations.push(AiBaselineFrame {
            frame_index,
            absolute_frame: options
                .branch_frame
                .saturating_add(frame_index)
                .saturating_add(1),
            score: objective(&machine),
            watches: collect_watches(&machine, watches),
        });
    }
    Ok(Some(AiBaselineTrace {
        branch_frame: options.branch_frame,
        observations,
    }))
}

fn compare_progress(
    candidate: &[AiFrameObservation],
    baseline: &AiBaselineTrace,
    watches: &[WatchSpec],
) -> Option<AiProgressComparison> {
    let progress_watch = watches
        .iter()
        .find(|watch| watch.name == "mario_x")
        .or_else(|| watches.iter().find(|watch| watch.address == 0x006D))?
        .name
        .clone();
    let compared_frames = candidate.len().min(baseline.observations.len());
    if compared_frames == 0 {
        return None;
    }

    let candidate_frames = &candidate[..compared_frames];
    let baseline_frames = &baseline.observations[..compared_frames];
    let mut frame_deltas = Vec::with_capacity(compared_frames);
    let mut candidate_max = 0_u8;
    let mut baseline_max = 0_u8;
    let mut first_ahead_frame = None;
    for (index, (candidate_frame, baseline_frame)) in
        candidate_frames.iter().zip(baseline_frames).enumerate()
    {
        let candidate_progress = *candidate_frame.watches.get(&progress_watch)?;
        let baseline_progress = *baseline_frame.watches.get(&progress_watch)?;
        candidate_max = candidate_max.max(candidate_progress);
        baseline_max = baseline_max.max(baseline_progress);
        if first_ahead_frame.is_none() && candidate_progress > baseline_progress {
            first_ahead_frame = Some(index);
        }
        let watch_deltas = watches
            .iter()
            .filter_map(|watch| {
                let candidate_value = candidate_frame.watches.get(&watch.name)?;
                let baseline_value = baseline_frame.watches.get(&watch.name)?;
                Some((
                    watch.name.clone(),
                    i16::from(*candidate_value) - i16::from(*baseline_value),
                ))
            })
            .collect();
        frame_deltas.push(AiProgressFrame {
            frame_index: index,
            candidate_absolute_frame: usize::try_from(candidate_frame.state.frame)
                .unwrap_or(usize::MAX),
            baseline_absolute_frame: baseline_frame.absolute_frame,
            score_delta: signed_delta(candidate_frame.score, baseline_frame.score),
            watch_deltas,
            progress_delta: i16::from(candidate_progress) - i16::from(baseline_progress),
        });
    }
    let candidate_reaches_baseline_max_frame = candidate_frames
        .iter()
        .position(|frame| frame.watches[&progress_watch] >= baseline_max);
    let baseline_reaches_baseline_max_frame = baseline_frames
        .iter()
        .position(|frame| frame.watches[&progress_watch] >= baseline_max);
    let level_frame_improvement = candidate_reaches_baseline_max_frame
        .zip(baseline_reaches_baseline_max_frame)
        .map(|(candidate_frame, baseline_frame)| {
            signed_delta(
                u64::try_from(candidate_frame).unwrap_or(u64::MAX),
                u64::try_from(baseline_frame).unwrap_or(u64::MAX),
            )
        });
    let final_frame = frame_deltas.last()?;
    let final_score_delta = final_frame.score_delta;
    let final_watch_deltas = final_frame.watch_deltas.clone();
    Some(AiProgressComparison {
        frames: frame_deltas,
        summary: AiProgressSummary {
            progress_watch,
            metric: "progress-high-water-mark-within-compared-window",
            candidate_max_value: candidate_max,
            baseline_max_value: baseline_max,
            max_progress_advantage: i16::from(candidate_max) - i16::from(baseline_max),
            first_ahead_frame,
            candidate_reaches_baseline_max_frame,
            baseline_reaches_baseline_max_frame,
            level_frame_improvement,
            final_score_delta,
            final_watch_deltas,
        },
    })
}

fn signed_delta(candidate: u64, baseline: u64) -> i64 {
    if candidate >= baseline {
        i64::try_from(candidate - baseline).unwrap_or(i64::MAX)
    } else {
        -i64::try_from(baseline - candidate).unwrap_or(i64::MAX)
    }
}

fn ai_input(input: FrameInput, mode: LegalityMode) -> AiInput {
    AiInput {
        port1: input.port1,
        port2: input.port2,
        port1_buttons: button_names(input.port1),
        port2_buttons: button_names(input.port2),
        legal_under_policy: mode.is_valid(input.port1) && mode.is_valid(input.port2),
    }
}

fn button_names(buttons: u8) -> Vec<String> {
    [
        ("A", ControllerButton::A),
        ("B", ControllerButton::B),
        ("Select", ControllerButton::SELECT),
        ("Start", ControllerButton::START),
        ("Up", ControllerButton::UP),
        ("Down", ControllerButton::DOWN),
        ("Left", ControllerButton::LEFT),
        ("Right", ControllerButton::RIGHT),
    ]
    .into_iter()
    .filter(|(_, mask)| buttons & mask != 0)
    .map(|(name, _)| name.to_string())
    .collect()
}

fn state_summary(machine: &NesMachine) -> AiStateSummary {
    let state = &machine.state;
    AiStateSummary {
        frame: state.ppu.frame,
        pc: state.cpu.pc,
        a: state.cpu.a,
        sp: state.cpu.sp,
        x: state.cpu.x,
        y: state.cpu.y,
        status: state.cpu.status,
        current_opcode: state.cpu.current_opcode,
        halted: state.cpu.halted,
        cpu_cycles: state.cpu.cycles,
        instructions: state.cpu.instructions,
        scanline: state.ppu.scanline,
        dot: state.ppu.dot,
        mapper: state.mapper.mapper_type().id(),
        frame_hash: nes_cartridge::Cartridge::compute_sha256(machine.frame_buffer().as_pixels()),
    }
}

fn internal_state(machine: &NesMachine, previous: Option<&NesState>) -> AiInternalState {
    let state = &machine.state;
    let bus_start = machine.last_accesses.len().saturating_sub(64);
    AiInternalState {
        state_hash: state_hash(state),
        memory: memory_state(state, previous),
        ppu: ppu_state(state, previous),
        apu: apu_state(&state.apu),
        mapper: mapper_state(machine),
        controller: AiControllerState {
            port1_buttons: state.controller.port1_buttons,
            port1_shift: state.controller.port1_shift,
            port2_buttons: state.controller.port2_buttons,
            port2_shift: state.controller.port2_shift,
            strobe: state.controller.strobe,
        },
        timing: AiTimingState {
            cpu_cycles: state.timing.cpu_cycles,
            ppu_dots: state.timing.ppu_dots,
            frame_count: state.timing.frame_count,
            scanline: state.timing.scanline,
            dot: state.timing.dot,
            is_odd_frame: state.timing.is_odd_frame,
        },
        cpu_open_bus: state.cpu_open_bus,
        oam_dma_page: state.oam_dma_page,
        oam_dma_index: state.oam_dma_index,
        oam_dma_pending: state.oam_dma_pending,
        last_bus_accesses: machine
            .last_accesses
            .get(bus_start..)
            .unwrap_or_default()
            .iter()
            .map(|access| AiBusAccess {
                address: access.address,
                value: access.value,
                kind: match access.kind {
                    BusAccessKind::Read => "read",
                    BusAccessKind::Write => "write",
                },
            })
            .collect(),
    }
}

fn state_hash(state: &NesState) -> String {
    let mut hasher = DefaultHasher::new();
    state.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn memory_state(state: &NesState, previous: Option<&NesState>) -> AiMemoryState {
    let snapshot = previous.is_none().then(|| AiMemorySnapshot {
        ram_nonzero: sparse_bytes(0x0000, &state.ram),
        ppu_ram_nonzero: sparse_bytes(0x2000, &state.ppu_ram),
        prg_ram_nonzero: sparse_bytes(0x6000, &state.prg_ram),
        chr_ram_nonzero: sparse_bytes(0x0000, &state.chr_ram),
    });
    let mut changes = Vec::new();
    if let Some(previous) = previous {
        append_changes(&mut changes, "ram", 0x0000, &previous.ram, &state.ram);
        append_changes(
            &mut changes,
            "ppu_ram",
            0x2000,
            &previous.ppu_ram,
            &state.ppu_ram,
        );
        append_changes(
            &mut changes,
            "prg_ram",
            0x6000,
            &previous.prg_ram,
            &state.prg_ram,
        );
        append_changes(
            &mut changes,
            "chr_ram",
            0x0000,
            &previous.chr_ram,
            &state.chr_ram,
        );
    }
    AiMemoryState { snapshot, changes }
}

fn sparse_bytes(base: u16, bytes: &[u8]) -> BTreeMap<String, u8> {
    bytes
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, value)| *value != 0)
        .map(|(index, value)| {
            let address = u32::from(base) + u32::try_from(index).unwrap_or(u32::MAX);
            (format!("${address:04X}"), value)
        })
        .collect()
}

fn append_changes(
    changes: &mut Vec<AiMemoryChange>,
    region: &'static str,
    base: u16,
    before: &[u8],
    after: &[u8],
) {
    for (index, (before, after)) in before.iter().zip(after).enumerate() {
        if before != after {
            let offset = u16::try_from(index).unwrap_or(u16::MAX);
            changes.push(AiMemoryChange {
                region,
                address: base.saturating_add(offset),
                before: *before,
                after: *after,
            });
        }
    }
}

fn ppu_state(state: &NesState, previous: Option<&NesState>) -> AiPpuState {
    let oam_snapshot = previous.is_none().then(|| sparse_bytes(0, &state.ppu.oam));
    let palette_snapshot = previous.is_none().then(|| state.ppu.palette_ram.to_vec());
    let mut oam_changes = Vec::new();
    let mut palette_changes = Vec::new();
    if let Some(previous) = previous {
        append_changes(
            &mut oam_changes,
            "oam",
            0,
            &previous.ppu.oam,
            &state.ppu.oam,
        );
        append_changes(
            &mut palette_changes,
            "palette_ram",
            0,
            &previous.ppu.palette_ram,
            &state.ppu.palette_ram,
        );
    }
    AiPpuState {
        ctrl: state.ppu.ctrl,
        mask: state.ppu.mask,
        status: state.ppu.status,
        oam_addr: state.ppu.oam_addr,
        v: state.ppu.v,
        t: state.ppu.t,
        fine_x: state.ppu.fine_x,
        render_line_v: state.ppu.render_line_v,
        write_latch: state.ppu.write_latch,
        data_read_buffer: state.ppu.data_read_buffer,
        data_port_recovery_dots: state.ppu.data_port_recovery_dots,
        scanline: state.ppu.scanline,
        dot: state.ppu.dot,
        frame: state.ppu.frame,
        open_bus: state.ppu.open_bus,
        nmi_pending: state.ppu.nmi_pending,
        oam_snapshot,
        oam_changes,
        palette_snapshot,
        palette_changes,
    }
}

fn apu_state(apu: &nes_core::apu::ApuState) -> AiApuState {
    AiApuState {
        registers: apu.registers.to_vec(),
        status: apu.status,
        frame_counter: apu.frame_counter,
        frame_cycle: apu.frame_cycle,
        frame_irq: apu.frame_irq,
        dmc_irq: apu.dmc_irq,
        pulse1: pulse_state(&apu.pulse1),
        pulse2: pulse_state(&apu.pulse2),
        triangle: triangle_state(&apu.triangle),
        noise: noise_state(&apu.noise),
        dmc: dmc_state(&apu.dmc),
        sample: apu.sample(),
    }
}

fn pulse_state(pulse: &nes_core::apu::PulseState) -> AiPulseState {
    AiPulseState {
        duty: pulse.duty,
        duty_step: pulse.duty_step,
        halt: pulse.halt,
        constant_volume: pulse.constant_volume,
        volume: pulse.volume,
        envelope_divider: pulse.envelope_divider,
        envelope_decay: pulse.envelope_decay,
        envelope_start: pulse.envelope_start,
        sweep_enabled: pulse.sweep_enabled,
        sweep_period: pulse.sweep_period,
        sweep_negate: pulse.sweep_negate,
        sweep_shift: pulse.sweep_shift,
        sweep_divider: pulse.sweep_divider,
        sweep_reload: pulse.sweep_reload,
        timer_period: pulse.timer_period,
        timer: pulse.timer,
        length_counter: pulse.length_counter,
    }
}

fn triangle_state(triangle: &nes_core::apu::TriangleState) -> AiTriangleState {
    AiTriangleState {
        control: triangle.control,
        linear_reload_value: triangle.linear_reload_value,
        linear_counter: triangle.linear_counter,
        linear_reload: triangle.linear_reload,
        timer_period: triangle.timer_period,
        timer: triangle.timer,
        sequence_step: triangle.sequence_step,
        length_counter: triangle.length_counter,
    }
}

fn noise_state(noise: &nes_core::apu::NoiseState) -> AiNoiseState {
    AiNoiseState {
        halt: noise.halt,
        constant_volume: noise.constant_volume,
        volume: noise.volume,
        envelope_divider: noise.envelope_divider,
        envelope_decay: noise.envelope_decay,
        envelope_start: noise.envelope_start,
        mode: noise.mode,
        timer_period: noise.timer_period,
        timer: noise.timer,
        shift_register: noise.shift_register,
        length_counter: noise.length_counter,
    }
}

fn dmc_state(dmc: &nes_core::apu::DmcState) -> AiDmcState {
    AiDmcState {
        irq_enabled: dmc.irq_enabled,
        loop_flag: dmc.loop_flag,
        rate_index: dmc.rate_index,
        output_level: dmc.output_level,
        timer: dmc.timer,
        sample_address: dmc.sample_address,
        sample_length: dmc.sample_length,
        current_address: dmc.current_address,
        bytes_remaining: dmc.bytes_remaining,
        sample_buffer: dmc.sample_buffer,
        sample_buffer_empty: dmc.sample_buffer_empty,
        shift_register: dmc.shift_register,
        bits_remaining: dmc.bits_remaining,
        silence: dmc.silence,
        fetch: match dmc.fetch {
            DmcFetch::Idle => "idle",
            DmcFetch::Scheduled { .. } => "scheduled",
            DmcFetch::Ready => "ready",
            DmcFetch::Aborted => "aborted",
        },
        fetch_delay: match dmc.fetch {
            DmcFetch::Scheduled { cycles } => cycles,
            _ => 0,
        },
        cycles_since_stop: dmc.cycles_since_stop,
    }
}

fn mapper_state(machine: &NesMachine) -> AiMapperState {
    let mapper = machine.state.mapper;
    AiMapperState {
        id: mapper.mapper_type().id(),
        mirroring: format!("{:?}", mapper.mirroring(&machine.cartridge)),
        irq_pending: mapper.irq_pending(),
        registers: mapper_registers(&mapper),
    }
}

fn mapper_registers(mapper: &MapperState) -> BTreeMap<String, u64> {
    let mut registers = BTreeMap::new();
    match mapper {
        MapperState::Nrom => {}
        MapperState::Uxrom { prg_bank } | MapperState::Axrom { prg_bank } => {
            registers.insert("prg_bank".to_string(), u64::from(*prg_bank));
        }
        MapperState::Cnrom { chr_bank } => {
            registers.insert("chr_bank".to_string(), u64::from(*chr_bank));
        }
        MapperState::ColorDreams { prg_bank, chr_bank } => {
            registers.insert("prg_bank".to_string(), u64::from(*prg_bank));
            registers.insert("chr_bank".to_string(), u64::from(*chr_bank));
        }
        MapperState::Mapper34 {
            nina,
            prg_bank,
            chr_bank0,
            chr_bank1,
        } => {
            registers.insert("nina".to_string(), u64::from(u8::from(*nina)));
            registers.insert("prg_bank".to_string(), u64::from(*prg_bank));
            registers.insert("chr_bank0".to_string(), u64::from(*chr_bank0));
            registers.insert("chr_bank1".to_string(), u64::from(*chr_bank1));
        }
        MapperState::Vrc2a { .. } => add_vrc2a_registers(&mut registers, mapper),
        MapperState::Action53 { .. } => add_action53_registers(&mut registers, mapper),
        MapperState::Mmc5 { .. } => add_mmc5_registers(&mut registers, mapper),
        MapperState::Mapper40 {
            prg_bank,
            irq_enabled,
            irq_pending,
            irq_counter,
        } => {
            registers.insert("prg_bank".to_string(), u64::from(*prg_bank));
            registers.insert("irq_enabled".to_string(), u64::from(u8::from(*irq_enabled)));
            registers.insert("irq_pending".to_string(), u64::from(u8::from(*irq_pending)));
            registers.insert("irq_counter".to_string(), u64::from(*irq_counter));
        }
        MapperState::Mmc1 {
            shift,
            control,
            chr_bank0,
            chr_bank1,
            prg_bank,
        } => {
            registers.insert("shift".to_string(), u64::from(*shift));
            registers.insert("control".to_string(), u64::from(*control));
            registers.insert("chr_bank0".to_string(), u64::from(*chr_bank0));
            registers.insert("chr_bank1".to_string(), u64::from(*chr_bank1));
            registers.insert("prg_bank".to_string(), u64::from(*prg_bank));
        }
        MapperState::Mmc3 { .. } => add_mmc3_registers(&mut registers, mapper),
    }
    registers
}

fn add_vrc2a_registers(registers: &mut BTreeMap<String, u64>, mapper: &MapperState) {
    if let MapperState::Vrc2a {
        prg_bank0,
        prg_bank1,
        chr_low,
        chr_high,
        latch,
        ..
    } = mapper
    {
        registers.insert("prg_bank0".to_string(), u64::from(*prg_bank0));
        registers.insert("prg_bank1".to_string(), u64::from(*prg_bank1));
        registers.insert("latch".to_string(), u64::from(*latch));
        for (index, value) in chr_low.iter().copied().enumerate() {
            registers.insert(format!("chr_low_{index}"), u64::from(value));
        }
        for (index, value) in chr_high.iter().copied().enumerate() {
            registers.insert(format!("chr_high_{index}"), u64::from(value));
        }
    }
}

fn add_action53_registers(registers: &mut BTreeMap<String, u64>, mapper: &MapperState) {
    if let MapperState::Action53 {
        selected_register,
        registers: mapper_registers,
        mirroring_bit,
        prg_bank0,
        prg_bank1,
        chr_bank,
        ..
    } = mapper
    {
        registers.insert(
            "selected_register".to_string(),
            u64::from(*selected_register),
        );
        registers.insert("mirroring_bit".to_string(), u64::from(*mirroring_bit));
        registers.insert("prg_bank0".to_string(), u64::from(*prg_bank0));
        registers.insert("prg_bank1".to_string(), u64::from(*prg_bank1));
        registers.insert("chr_bank".to_string(), u64::from(*chr_bank));
        for (index, value) in mapper_registers.iter().copied().enumerate() {
            registers.insert(format!("mapper_register_{index}"), u64::from(value));
        }
    }
}

fn add_mmc5_registers(registers: &mut BTreeMap<String, u64>, mapper: &MapperState) {
    if let MapperState::Mmc5 {
        prg_mode,
        prg_banks,
        chr_mode,
        chr_upper_bits,
        exram_mode,
        irq_counter_target,
        irq_enabled,
        irq_pending,
        scanline_counter,
        multiplier_a,
        multiplier_b,
        ..
    } = mapper
    {
        registers.insert("prg_mode".to_string(), u64::from(*prg_mode));
        for (index, value) in prg_banks.iter().copied().enumerate() {
            registers.insert(format!("prg_bank_{index}"), u64::from(value));
        }
        registers.insert("chr_mode".to_string(), u64::from(*chr_mode));
        registers.insert("chr_upper_bits".to_string(), u64::from(*chr_upper_bits));
        registers.insert("exram_mode".to_string(), u64::from(*exram_mode));
        registers.insert(
            "irq_counter_target".to_string(),
            u64::from(*irq_counter_target),
        );
        registers.insert("irq_enabled".to_string(), u64::from(u8::from(*irq_enabled)));
        registers.insert("irq_pending".to_string(), u64::from(u8::from(*irq_pending)));
        registers.insert("scanline_counter".to_string(), u64::from(*scanline_counter));
        registers.insert("multiplier_a".to_string(), u64::from(*multiplier_a));
        registers.insert("multiplier_b".to_string(), u64::from(*multiplier_b));
    }
}

fn add_mmc3_registers(registers: &mut BTreeMap<String, u64>, mapper: &MapperState) {
    if let MapperState::Mmc3 {
        bank_select,
        bank_registers,
        prg_mode,
        chr_inversion,
        irq_latch,
        irq_counter,
        irq_reload,
        irq_enabled,
        irq_pending,
        a12_high,
        a12_low_m2_edges,
        ..
    } = mapper
    {
        registers.insert("bank_select".to_string(), u64::from(*bank_select));
        for (index, value) in bank_registers.iter().copied().enumerate() {
            registers.insert(format!("bank_register_{index}"), u64::from(value));
        }
        registers.insert("prg_mode".to_string(), u64::from(u8::from(*prg_mode)));
        registers.insert(
            "chr_inversion".to_string(),
            u64::from(u8::from(*chr_inversion)),
        );
        registers.insert("irq_latch".to_string(), u64::from(*irq_latch));
        registers.insert("irq_counter".to_string(), u64::from(*irq_counter));
        registers.insert("irq_reload".to_string(), u64::from(u8::from(*irq_reload)));
        registers.insert("irq_enabled".to_string(), u64::from(u8::from(*irq_enabled)));
        registers.insert("irq_pending".to_string(), u64::from(u8::from(*irq_pending)));
        registers.insert("a12_high".to_string(), u64::from(u8::from(*a12_high)));
        registers.insert("a12_low_m2_edges".to_string(), u64::from(*a12_low_m2_edges));
    }
}

fn collect_watches(machine: &NesMachine, watches: &[WatchSpec]) -> BTreeMap<String, u8> {
    watches
        .iter()
        .map(|watch| (watch.name.clone(), machine.peek_cpu(watch.address)))
        .collect()
}

fn legality_name(mode: LegalityMode) -> &'static str {
    match mode {
        LegalityMode::StrictNoContradictoryDirections => "physical-controller",
        LegalityMode::Permissive => "permissive-raw-bits",
    }
}

fn hex_bytes(bytes: &[u8; 32]) -> String {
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
    use super::*;

    fn test_machine() -> NesMachine {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;
        rom[0x10] = 0x4C;
        rom[0x11] = 0x00;
        rom[0x12] = 0x80;
        rom[16 + 0x7FFC] = 0x00;
        rom[16 + 0x7FFD] = 0x80;
        NesMachine::new(nes_cartridge::Cartridge::from_bytes(&rom).expect("test ROM parses"))
            .expect("test machine constructs")
    }

    fn observation(machine: &NesMachine, frame: usize, progress: u8) -> AiFrameObservation {
        let mut state = state_summary(machine);
        state.frame = u64::try_from(frame + 1).unwrap_or(u64::MAX);
        let mut watches = BTreeMap::new();
        watches.insert("mario_x".to_string(), progress);
        AiFrameObservation {
            frame_index: frame,
            input: ai_input(FrameInput::new(0, 0), LegalityMode::PHYSICAL_CONTROLLER),
            score: 0,
            state,
            watches,
            internal: internal_state(machine, None),
        }
    }

    #[test]
    fn progress_report_detects_partial_frame_improvement() {
        let machine = test_machine();
        let candidate = [1, 5, 6, 7]
            .into_iter()
            .enumerate()
            .map(|(frame, progress)| observation(&machine, frame, progress))
            .collect::<Vec<_>>();
        let baseline = AiBaselineTrace {
            branch_frame: 100,
            observations: [1, 2, 3, 4]
                .into_iter()
                .enumerate()
                .map(|(frame_index, progress)| AiBaselineFrame {
                    frame_index,
                    absolute_frame: 101 + frame_index,
                    score: 0,
                    watches: [("mario_x".to_string(), progress)].into_iter().collect(),
                })
                .collect(),
        };
        let result = compare_progress(
            &candidate,
            &baseline,
            &[WatchSpec {
                name: "mario_x".to_string(),
                address: 0x006D,
            }],
        )
        .expect("progress comparison");
        assert_eq!(result.summary.max_progress_advantage, 3);
        assert_eq!(result.summary.first_ahead_frame, Some(1));
        assert_eq!(result.summary.level_frame_improvement, Some(-2));
    }

    #[test]
    fn memory_evidence_is_sparse_and_delta_based() {
        let mut state = NesState::power_on();
        state.ram[2] = 5;
        let initial = memory_state(&state, None);
        let snapshot = initial.snapshot.expect("initial snapshot");
        assert_eq!(snapshot.ram_nonzero.get("$0002"), Some(&5));
        let previous = state;
        state.ram[2] = 0;
        state.ram[5] = 9;
        let delta = memory_state(&state, Some(&previous));
        assert!(delta.snapshot.is_none());
        assert_eq!(delta.changes.len(), 2);
        assert!(delta.changes.iter().any(|change| change.address == 2));
        assert!(delta.changes.iter().any(|change| change.address == 5));
    }

    #[test]
    fn report_internals_do_not_serialize_pixel_frames() {
        let machine = test_machine();
        let internal = internal_state(&machine, None);
        let json = serde_json::to_string(&internal).expect("internal JSON");
        assert!(!json.contains("pixels"));
        assert!(json.contains("state_hash"));
    }

    #[test]
    fn report_identifies_the_frame_handoff_phase_used_for_candidates() {
        let machine = test_machine();
        let config = SearchConfig {
            candidates: vec![FrameInput::new(0, 0)],
            depth: 1,
            beam_width: 2,
            frame_driver: crate::FrameDriverConfig::after_boundary(20, 0)
                .expect("valid post-boundary phase"),
            ..SearchConfig::default()
        };
        let result = crate::search(machine.clone(), &config, |_| 0).expect("search");
        let report = build_ai_search_report(
            &machine,
            &result,
            [0; 32],
            &config,
            &SearchOutputOptions {
                candidate_scope: "test".to_string(),
                ..SearchOutputOptions::default()
            },
            |_| 0,
        )
        .expect("AI report");

        assert_eq!(report.schema_version, 6);
        assert_eq!(report.config.frame_phase.mode, "after_boundary");
        assert_eq!(report.config.frame_phase.scanline, Some(20));
        assert_eq!(report.config.frame_phase.dot, Some(0));
        let expanded_candidate = report
            .candidates
            .iter()
            .find(|candidate| candidate.inputs.len() == 1)
            .expect("expanded candidate");
        assert!(expanded_candidate.final_state.scanline >= 20);
    }
}
