//! Deterministic replay execution and bounded input search.

use std::collections::HashSet;
use std::fmt;

use nes_core::{
    ControllerButton, FrameInput, FrameRunError, LegalityMode, NesMachine, Replay, ReplayError,
    ReplayHeader,
};
use serde::Serialize;

pub mod ace_lineage;
pub mod ace_replay;
pub mod ace_search;
pub mod ai_output;
pub mod bk2;
pub mod fcm;
pub mod fds_bios;
pub mod fm2;
pub mod frame_driver;
pub mod frame_rule;
pub mod glitch_scan;
pub mod glitch_search;
pub mod movie;
pub mod parallel;
pub mod png;
pub mod prg_decode;
pub mod smb1;
pub mod smb1_catalog;
pub mod smb1_lineage;
pub mod smb1_pathfind;
pub mod smb1_route;
pub mod smb1_scenario;
pub mod smb1_scheduler;
pub mod smb1_sync;
pub mod smb1_trace;
pub mod subframe;
pub mod value_range;
pub mod write_surface;

pub use ace_lineage::{
    build_smb1_lineage_scan_report, build_smb1_lineage_scan_report_with_engine,
    Smb1LineageCourseSummary, Smb1LineageDispatch, Smb1LineageRead, Smb1LineageScanReport,
    Smb1LineageWrite, SMB1_LINEAGE_SCAN_SCHEMA, SMB1_LINEAGE_SCAN_SCHEMA_VERSION,
};
pub use ace_replay::{
    build_ace_replay_report, build_ace_replay_report_with_engine, AceReplayReport,
    ACE_REPLAY_SCHEMA,
};
pub use ace_search::{
    ace_search_objective, index_replay_dispatches, index_replay_dispatches_with_cache, search_ace,
    search_ace_with_targets, search_ace_with_waypoint, validate_ace_baseline,
    AceDispatchIndexCacheStatus, AceDispatchIndexCheckpointStatus, AceDispatchIndexOptions,
    AceLevelCoverage, AceSearchCandidate, AceSearchDispatchAnchorEvent, AceSearchDispatchIndex,
    AceSearchDispatchSite, AceSearchEvent, AceSearchEvidence, AceSearchJumpEngineDispatch,
    AceSearchOperModeTaskWrite, AceSearchResult, AceSearchSelectorOrigin,
    AceSearchSmb1DispatchContext, AceSearchWrite, ACE_SEARCH_DEFAULT_TARGETS,
    ACE_SEARCH_FREQUENCY_STATUS, ACE_SEARCH_RARITY_POLICY, ACE_SEARCH_SCHEMA,
    ACE_SEARCH_SCHEMA_VERSION, DEFAULT_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL,
    MAX_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL, SMB1_ACE_LEVEL_COUNT,
};
pub use ai_output::{
    build_ai_search_report, AiBaselineFrame, AiBaselineTrace, AiCandidate, AiFrameObservation,
    AiInternalState, AiProgressComparison, AiProgressFrame, AiProgressSummary, AiSearchReport,
    BaselineOutputOptions, SearchOutputOptions, SearchValidationEvidence, WatchSpec,
};
pub use bk2::{parse_bk2, Bk2Error, Bk2Metadata, Bk2Movie};
pub use fcm::{
    parse_fcm, FcmError, FcmMetadata, FcmMovie, FcmSavestateField, FcmSavestateMetadata,
    FcmSavestateSection,
};
pub use fm2::{import_fm2, parse_fm2, BaselineRun, Fm2Error, Fm2Metadata, Fm2Movie};
pub use frame_driver::{
    run_frame_with_phase, run_frame_with_phase_ram_write_observer, run_frame_with_phase_unobserved,
    FrameDriverConfig, FrameDriverError, FramePhase, FramePhaseConfigError, FramePhaseSummary,
};
pub use frame_rule::{FrameRuleConfig, FrameRuleDirection, FrameRuleTiming};
pub use movie::{
    load_movie_file, load_movie_file_for_replay, probe_movie_file, AppliedInitialState,
    DecoderStatus, InitialStateProvenance, LoadedMovie, MovieFormat, MovieLoadError, MovieProbe,
    SourceRamInitMetadata,
};
pub use smb1::{
    compare_smb1_runs, compare_smb1_timings, measure_smb1_replay, measure_smb1_replay_for_level,
    measure_smb1_replay_for_level_with_frame_driver,
    measure_smb1_replay_for_level_with_frame_driver_and_provenance,
    measure_smb1_replay_for_level_with_result_boundary_and_provenance,
    measure_smb1_replay_with_frame_driver, measure_smb1_replay_with_frame_driver_and_provenance,
    measure_smb1_run, measure_smb1_run_with_frame_driver,
    measure_smb1_run_with_frame_driver_and_provenance, measure_smb1_segment_from_checkpoint,
    measure_smb1_segment_from_checkpoint_with_frame_driver, smb1_checkpoint_identity,
    smb1_fish_hit_evidence, smb1_hotspot_signature, smb1_hotspot_signature_from_evidence,
    smb1_search_candidates, Smb1AppliedInitialState, Smb1CheckpointIdentity,
    Smb1ComparisonEvidence, Smb1CourseIdentity, Smb1EndpointProfile, Smb1ExitPhaseEvidence,
    Smb1ExitPhaseSnapshot, Smb1FinishEvidence, Smb1FinishVariant, Smb1FishHitEvidence,
    Smb1FishInteractionEvent, Smb1FishInteractionSummary, Smb1FlagpoleGlitchKind,
    Smb1FlagpolePostContactOutcome, Smb1FrameState, Smb1HotspotSignature,
    Smb1InitialStateProvenance, Smb1LevelIdentity, Smb1Milestone, Smb1ObjectEvidence,
    Smb1PostLatchSnapshot, Smb1ResultBoundary, Smb1RoutineTransition, Smb1RunComparison,
    Smb1RunComparisonGates, Smb1RunEvent, Smb1RunEventKind, Smb1RunGate, Smb1RunTermination,
    Smb1RunTimeline, Smb1SearchObjective, Smb1SearchProgress, Smb1SegmentOptions, Smb1TimerEvent,
    Smb1TimerEvents, Smb1TimerTracker, Smb1TimingComparison, Smb1TimingReport, Smb1WaypointHit,
    Smb1WaypointProfile, FLYING_CHEEP_CHEEP_ID, MAX_COMPARISON_INPUT_FRAME_DELTA,
    MAX_SMB1_FISH_INTERACTION_EVENTS, MAX_SMB1_RUN_EVENTS, SMB1_ENEMY_SLOT_COUNT,
    SMB1_FRAME_RULE_CONFIG, SMB1_MOVING_ENEMY_SLOT_COUNT, SMB1_SEARCH_PALETTE_SIZE,
    SMB1_SEARCH_SCORE_RADIX, SMB1_TIMING_PROFILE_VERSION,
};
pub use smb1_catalog::{
    catalog_smb1_rom, Smb1RomBaselineObservation, Smb1RomBaselineSummary, Smb1RomCatalog,
    Smb1RomCatalogError, Smb1RomCatalogTables, Smb1RomCourseCandidate, Smb1RomCourseReference,
    Smb1RomCoverage, Smb1RomDatasetCandidate, Smb1RomRuntimeOnlyCourse, SMB1_ROM_CATALOG_SCHEMA,
    SMB1_ROM_CATALOG_SCHEMA_VERSION, SMB1_TARGET_ROM_SHA256,
};
pub use smb1_lineage::{
    trace_smb1_lineage, trace_smb1_lineage_with_provenance_and_frame_driver,
    Smb1LineageControlFlow, Smb1LineageControlFlowKind, Smb1LineageCourseEvidence,
    Smb1LineageDomain, Smb1LineageDomainCounts, Smb1LineageEvent, Smb1LineageField,
    Smb1LineagePoint, Smb1LineageRunMetadata, Smb1LineageSummary, Smb1LineageTarget,
    Smb1LineageTraceReport, Smb1LineageTraceRequest, MAX_SMB1_LINEAGE_COURSES,
    MAX_SMB1_LINEAGE_EVENTS, MAX_SMB1_LINEAGE_EVENTS_PER_COURSE, SMB1_LINEAGE_TRACE_SCHEMA,
    SMB1_LINEAGE_TRACE_SCHEMA_VERSION,
};
pub use smb1_scheduler::{
    schedule_smb1_windows, scheduled_frame_rule_phases, Smb1HotspotFlags, Smb1ScheduleError,
    Smb1ScheduledWindow, Smb1WindowPolicy, MAX_SMB1_SCHEDULE_SEPARATION, MAX_SMB1_SCHEDULE_WINDOWS,
};
pub use smb1_sync::{
    legalize_smb1_reference_input, smb1_state_sync_progress, Smb1StateSyncMatch,
    Smb1StateSyncProgress, SMB1_STATE_SYNC_SCHEMA, SMB1_STATE_SYNC_SCHEMA_VERSION,
};
pub use smb1_trace::{
    compare_smb1_traces, compare_smb1_traces_with_provenance, trace_smb1_single,
    trace_smb1_single_with_provenance, trace_smb1_single_with_provenance_and_frame_driver,
    Smb1PlayerCoordinateWriteEvidence, Smb1ScreenGeometryEvidence, Smb1SingleTraceReport,
    Smb1SingleTraceRequest, Smb1TraceComparison, Smb1TraceDifferenceMask, Smb1TraceDifferenceTier,
    Smb1TraceError, Smb1TraceInput, Smb1TraceOptions, Smb1TracePair, Smb1TraceRequest,
    Smb1TraceRunMetadata, Smb1TraceSample, MAX_SMB1_TRACE_CONTEXT_RADIUS, MAX_SMB1_TRACE_END_FRAME,
    MAX_SMB1_TRACE_FRAMES, SMB1_SINGLE_TRACE_SCHEMA, SMB1_TRACE_SCHEMA,
};

/// Error returned by replay execution or search.
#[derive(Debug)]
pub enum HarnessError {
    /// Replay metadata or input policy was invalid.
    Replay(ReplayError),
    /// The emulator could not reach a frame boundary.
    Frame(FrameRunError),
    /// The configured harness frame phase could not be reached.
    FrameDriver(FrameDriverError),
    /// A source movie could not be imported.
    Movie(Fm2Error),
    /// A checkpoint continuation failed its deterministic identity contract.
    Smb1Checkpoint(String),
    /// A requested persistent dispatch-index cache could not be read or written.
    Cache(String),
    /// An anomaly's route could not be persisted the moment it was found.
    ///
    /// Fatal by construction: the process is the only thing holding those
    /// inputs, so carrying on having failed to write them loses the evidence
    /// silently, which is the failure the recording exists to prevent.
    Evidence(String),
}

impl fmt::Display for HarnessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Replay(error) => write!(formatter, "replay error: {error}"),
            Self::Frame(error) => write!(formatter, "frame error: {error}"),
            Self::FrameDriver(error) => write!(formatter, "frame driver error: {error}"),
            Self::Movie(error) => write!(formatter, "movie error: {error}"),
            Self::Smb1Checkpoint(error) => write!(formatter, "SMB1 checkpoint error: {error}"),
            Self::Cache(error) => write!(formatter, "dispatch-index cache error: {error}"),
            Self::Evidence(error) => write!(formatter, "evidence error: {error}"),
        }
    }
}

impl std::error::Error for HarnessError {}

impl From<ReplayError> for HarnessError {
    fn from(error: ReplayError) -> Self {
        Self::Replay(error)
    }
}

impl From<FrameRunError> for HarnessError {
    fn from(error: FrameRunError) -> Self {
        Self::Frame(error)
    }
}

impl From<FrameDriverError> for HarnessError {
    fn from(error: FrameDriverError) -> Self {
        Self::FrameDriver(error)
    }
}

impl From<Fm2Error> for HarnessError {
    fn from(error: Fm2Error) -> Self {
        Self::Movie(error)
    }
}

/// Summary of a deterministic replay run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReplayRunReport {
    /// Number of frames executed.
    pub frames: usize,
    /// Total CPU instructions executed.
    pub instructions: u64,
    /// Total CPU cycles executed.
    pub cpu_cycles: u64,
    /// Indexed framebuffer hash after the last frame.
    pub frame_hash: String,
}

/// Execute a replay after checking its ROM fingerprint and legality policy.
pub fn run_replay(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
) -> Result<ReplayRunReport, HarnessError> {
    run_replay_with_frame_driver(
        machine,
        replay,
        rom_sha256,
        instruction_limit_per_frame,
        FrameDriverConfig::default(),
    )
}

/// Execute a replay with an explicit frame handoff phase.
pub fn run_replay_with_frame_driver(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
) -> Result<ReplayRunReport, HarnessError> {
    replay.validate(rom_sha256)?;
    let actual_mapper = machine.state.mapper.mapper_type().id();
    if replay.header.mapper != 0 && replay.header.mapper != actual_mapper {
        return Err(HarnessError::Replay(ReplayError::MapperMismatch {
            expected: replay.header.mapper,
            actual: actual_mapper,
        }));
    }
    let startup_frames = prepare_replay_start(machine, replay)?;
    for input in replay.inputs.iter().skip(startup_frames) {
        run_frame_with_phase_unobserved(
            machine,
            *input,
            instruction_limit_per_frame,
            frame_driver,
        )?;
    }
    Ok(ReplayRunReport {
        frames: replay.inputs.len(),
        instructions: machine.state.cpu.instructions,
        cpu_cycles: machine.state.cpu.cycles,
        frame_hash: nes_cartridge::Cartridge::compute_sha256(machine.frame_buffer().as_pixels()),
    })
}

/// Execute a prefix of a replay from a reset machine and return the checkpoint state.
pub fn machine_at_frame(
    machine: NesMachine,
    inputs: &[FrameInput],
    frame: usize,
    instruction_limit_per_frame: u64,
) -> Result<NesMachine, HarnessError> {
    machine_at_frame_with_frame_driver(
        machine,
        inputs,
        frame,
        instruction_limit_per_frame,
        FrameDriverConfig::default(),
    )
}

/// Execute a replay prefix with an explicit frame handoff phase.
pub fn machine_at_frame_with_frame_driver(
    mut machine: NesMachine,
    inputs: &[FrameInput],
    frame: usize,
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
) -> Result<NesMachine, HarnessError> {
    if frame > inputs.len() {
        return Err(HarnessError::Replay(ReplayError::FrameCountMismatch));
    }
    machine.reset_pristine();
    for input in &inputs[..frame] {
        run_frame_with_phase_unobserved(
            &mut machine,
            *input,
            instruction_limit_per_frame,
            frame_driver,
        )?;
    }
    Ok(machine)
}

/// Execute a replay prefix while honoring its explicit startup prelude.
pub fn machine_at_replay_frame(
    machine: NesMachine,
    replay: &Replay,
    frame: usize,
    instruction_limit_per_frame: u64,
) -> Result<NesMachine, HarnessError> {
    machine_at_replay_frame_with_frame_driver(
        machine,
        replay,
        frame,
        instruction_limit_per_frame,
        FrameDriverConfig::default(),
    )
}

/// Execute a replay prefix with its startup prelude and an explicit frame
/// handoff phase.
pub fn machine_at_replay_frame_with_frame_driver(
    mut machine: NesMachine,
    replay: &Replay,
    frame: usize,
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
) -> Result<NesMachine, HarnessError> {
    if frame > replay.inputs.len() {
        return Err(HarnessError::Replay(ReplayError::FrameCountMismatch));
    }
    let startup_frames = usize::from(replay.header.startup_frame_count);
    if startup_frames > replay.inputs.len() {
        return Err(HarnessError::Replay(ReplayError::StartupFrameCountMismatch));
    }
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    let held_frames = frame.min(startup_frames);
    machine.clock_ppu_frames(u16::try_from(held_frames).unwrap_or(u16::MAX));
    for input in &replay.inputs[startup_frames.min(frame)..frame] {
        run_frame_with_phase_unobserved(
            &mut machine,
            *input,
            instruction_limit_per_frame,
            frame_driver,
        )?;
    }
    Ok(machine)
}

/// Result of replacing a bounded window in a known-good baseline input stream.
#[derive(Debug, Clone)]
pub struct BaselineSearchResult {
    /// Best state at the end of the replacement window.
    pub result: SearchResult,
    /// Unchanged baseline inputs before the branch point.
    pub prefix_inputs: Vec<FrameInput>,
    /// Unchanged baseline inputs after the replacement window.
    pub suffix_inputs: Vec<FrameInput>,
    /// Exact machine checkpoint at the branch frame used by the search.
    pub branch_machine: NesMachine,
    /// Original full input stream used to derive per-candidate suffixes.
    pub baseline_inputs: Vec<FrameInput>,
    /// Input index at which the replacement window begins.
    pub branch_frame: usize,
}

impl BaselineSearchResult {
    /// Return the complete candidate stream, preserving the baseline around the branch.
    #[must_use]
    pub fn candidate_inputs(&self) -> Vec<FrameInput> {
        self.candidate_inputs_for(&self.result.inputs)
    }

    /// Splice one retained replacement window into the verified baseline.
    #[must_use]
    pub fn candidate_inputs_for(&self, replacement_inputs: &[FrameInput]) -> Vec<FrameInput> {
        let replacement_end = self
            .branch_frame
            .saturating_add(replacement_inputs.len())
            .min(self.baseline_inputs.len());
        let suffix_inputs = &self.baseline_inputs[replacement_end..];
        let mut inputs = Vec::with_capacity(
            self.prefix_inputs.len() + replacement_inputs.len() + suffix_inputs.len(),
        );
        inputs.extend_from_slice(&self.prefix_inputs);
        inputs.extend_from_slice(replacement_inputs);
        inputs.extend_from_slice(suffix_inputs);
        inputs
    }
}

/// Branch a deterministic search from a frame in a validated baseline replay.
pub fn search_from_baseline<F>(
    machine: NesMachine,
    baseline: &Replay,
    rom_sha256: &[u8; 32],
    branch_frame: usize,
    config: &SearchConfig,
    objective: F,
) -> Result<BaselineSearchResult, HarnessError>
where
    F: Fn(&NesMachine) -> u64 + Sync,
{
    baseline.validate(rom_sha256)?;
    if branch_frame > baseline.inputs.len() {
        return Err(HarnessError::Replay(ReplayError::FrameCountMismatch));
    }
    let checkpoint = machine_at_replay_frame_with_frame_driver(
        machine,
        baseline,
        branch_frame,
        config.instruction_limit_per_frame,
        config.frame_driver,
    )?;
    search_from_baseline_checkpoint(
        checkpoint,
        baseline,
        rom_sha256,
        branch_frame,
        config,
        objective,
    )
}

/// Search from an already materialized checkpoint in a validated baseline.
///
/// This variant lets a domain-specific caller clone the checkpoint for
/// reference trajectories without replaying the unchanged prefix twice.
pub fn search_from_baseline_checkpoint<F>(
    checkpoint: NesMachine,
    baseline: &Replay,
    rom_sha256: &[u8; 32],
    branch_frame: usize,
    config: &SearchConfig,
    objective: F,
) -> Result<BaselineSearchResult, HarnessError>
where
    F: Fn(&NesMachine) -> u64 + Sync,
{
    baseline.validate(rom_sha256)?;
    if branch_frame > baseline.inputs.len() {
        return Err(HarnessError::Replay(ReplayError::FrameCountMismatch));
    }
    let branch_machine = checkpoint.clone();
    let mut branch_config = config.clone();
    let baseline_end = branch_frame
        .saturating_add(config.depth)
        .min(baseline.inputs.len());
    branch_config.baseline_inputs = Some(baseline.inputs[branch_frame..baseline_end].to_vec());
    let result = search(checkpoint, &branch_config, objective)?;
    let replacement_end = branch_frame.saturating_add(result.inputs.len());
    let suffix_inputs = baseline.inputs[replacement_end.min(baseline.inputs.len())..].to_vec();
    Ok(BaselineSearchResult {
        result,
        prefix_inputs: baseline.inputs[..branch_frame].to_vec(),
        suffix_inputs,
        branch_machine,
        baseline_inputs: baseline.inputs.clone(),
        branch_frame,
    })
}

/// Put a machine into the exact power-on state a replay declares.
///
/// Returns the number of leading input frames the replay consumed as PPU
/// warm-up, which the caller must skip. Every consumer of a replay has to do
/// this identically or its run diverges from the source on frame one.
pub fn prepare_replay_start(
    machine: &mut NesMachine,
    replay: &Replay,
) -> Result<usize, HarnessError> {
    let startup_frames = usize::from(replay.header.startup_frame_count);
    if startup_frames > replay.inputs.len() {
        return Err(HarnessError::Replay(ReplayError::StartupFrameCountMismatch));
    }
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    machine.clock_ppu_frames(u16::try_from(startup_frames).unwrap_or(u16::MAX));
    Ok(startup_frames)
}

/// Versioned SMB1 watch addresses kept outside the generic emulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1Profile {
    /// Profile revision used in replay/search artifacts.
    pub version: u32,
}

impl Default for Smb1Profile {
    fn default() -> Self {
        Self { version: 1 }
    }
}

impl Smb1Profile {
    /// Mario horizontal world position.
    pub const MARIO_X: u16 = 0x006D;
    /// Horizontal velocity.
    pub const HORIZONTAL_SPEED: u16 = 0x0057;
    /// Frame-rule phase.
    pub const FRAME_RULE: u16 = 0x077F;
    /// Return one profile watch without changing emulated state.
    #[must_use]
    pub fn watch(self, machine: &NesMachine, address: u16) -> u8 {
        let _ = self.version;
        machine.peek_cpu(address)
    }
}

/// Inputs and limits for deterministic beam search.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    /// Legal per-frame candidates in stable expansion order.
    pub candidates: Vec<FrameInput>,
    /// Number of frame boundaries to branch through.
    pub depth: usize,
    /// Maximum number of deduplicated states retained per depth.
    pub beam_width: usize,
    /// CPU instruction safety bound for each frame.
    pub instruction_limit_per_frame: u64,
    /// Input legality policy applied to every candidate before simulation.
    ///
    /// The default is the physical standard NES controller policy, which is a
    /// hard pre-simulation block on Left+Right and Up+Down.
    pub legality_mode: LegalityMode,
    /// Optional exact score at which search may stop early.
    pub target_score: Option<u64>,
    /// Optional baseline replacement-window input path that must remain in the
    /// frontier as a deterministic no-change floor.
    pub baseline_inputs: Option<Vec<FrameInput>>,
    /// Number of same-width exploratory slots retained using a coarse SMB1
    /// internal-state/hotspot signature. Zero preserves score-only pruning.
    pub exploration_slots: usize,
    /// Frame handoff phase used for every expanded candidate.
    pub frame_driver: FrameDriverConfig,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            candidates: vec![
                FrameInput::new(0, 0),
                FrameInput::new(ControllerButton::RIGHT, 0),
            ],
            depth: 1,
            beam_width: 32,
            instruction_limit_per_frame: 2_000_000,
            legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
            target_score: None,
            baseline_inputs: None,
            exploration_slots: 0,
            frame_driver: FrameDriverConfig::default(),
        }
    }
}

/// Result of a deterministic bounded search.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// Best machine state found by score, with stable tie-breaking.
    pub machine: NesMachine,
    /// Input prefix that produced the best state.
    pub inputs: Vec<FrameInput>,
    /// Objective score; lower is better.
    pub score: u64,
    /// Number of child branches simulated.
    pub expanded: usize,
    /// Stable ranked final frontier retained for AI route comparison.
    pub ranked_candidates: Vec<SearchCandidate>,
    /// Branch-generation and pruning accounting for this search.
    pub stats: SearchStats,
}

/// Deterministic accounting for one bounded search run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct SearchStats {
    /// Number of child states generated before duplicate/beam pruning.
    pub generated: usize,
    /// Number of full machine states removed as duplicates.
    pub state_duplicates: usize,
    /// Number of states removed by the frontier width/policy cap.
    pub beam_pruned: usize,
    /// Number of exploratory candidates retained across completed depths.
    pub exploration_retained: usize,
    /// Largest frontier retained after pruning.
    pub max_frontier: usize,
    /// Number of frame depths completed before stopping.
    pub depths_completed: usize,
}

/// A retained search frontier candidate with its exact final machine state.
#[derive(Debug, Clone)]
pub struct SearchCandidate {
    /// Candidate machine checkpoint.
    pub machine: NesMachine,
    /// Candidate input sequence from the search start.
    pub inputs: Vec<FrameInput>,
    /// Candidate objective score; lower is better.
    pub score: u64,
}

#[derive(Debug, Clone)]
struct SearchNode {
    machine: NesMachine,
    inputs: Vec<FrameInput>,
    score: u64,
}

/// Search a bounded input tree with deterministic ordering and full-state
/// dominance pruning.
///
/// Branch children are expanded on bounded workers, so `objective` must be a
/// pure function of the machine state it is given: it may be called from
/// several threads and in any order. Results are merged in the sequential
/// expansion order, so a pure objective produces the same search result for
/// any worker count.
pub fn search<F>(
    machine: NesMachine,
    config: &SearchConfig,
    objective: F,
) -> Result<SearchResult, HarnessError>
where
    F: Fn(&NesMachine) -> u64 + Sync,
{
    validate_inputs(&config.candidates, config.legality_mode)?;
    if let Some(baseline_inputs) = &config.baseline_inputs {
        validate_inputs(baseline_inputs, config.legality_mode)?;
    }
    if config.candidates.is_empty() || config.beam_width == 0 {
        return Ok(SearchResult {
            score: objective(&machine),
            machine,
            inputs: Vec::new(),
            expanded: 0,
            ranked_candidates: Vec::new(),
            stats: SearchStats::default(),
        });
    }
    let mut frontier = vec![SearchNode {
        score: objective(&machine),
        machine,
        inputs: Vec::new(),
    }];
    let mut best = frontier[0].clone();
    let mut expanded = 0;
    let mut stats = SearchStats {
        max_frontier: frontier.len(),
        ..SearchStats::default()
    };

    for depth in 0..config.depth {
        let mut next = expand_frontier(&frontier, config, depth, &objective)?;
        expanded += next.len();
        stats.generated += next.len();
        next = prune_frontier(next, config, depth, &mut stats);
        let reached_target = if let Some(candidate) = next.first() {
            if candidate.score < best.score
                || (candidate.score == best.score && candidate.inputs < best.inputs)
            {
                best = candidate.clone();
            }
            config
                .target_score
                .is_some_and(|target| candidate.score <= target)
        } else {
            false
        };
        frontier = next;
        if reached_target {
            break;
        }
        if frontier.is_empty() {
            break;
        }
    }
    let ranked_candidates = rank_candidates(frontier, &best, config, &stats);
    Ok(SearchResult {
        machine: best.machine,
        inputs: best.inputs,
        score: best.score,
        expanded,
        ranked_candidates,
        stats,
    })
}

fn expand_frontier<F>(
    frontier: &[SearchNode],
    config: &SearchConfig,
    depth: usize,
    objective: &F,
) -> Result<Vec<SearchNode>, HarnessError>
where
    F: Fn(&NesMachine) -> u64 + Sync,
{
    // Branch expansion is the dominant cost of a bounded search and every
    // child is an independent function of its parent checkpoint and one input.
    // Build the exact sequential work order first, then evaluate it with
    // bounded workers; the results are merged back in that same order, so the
    // expanded frontier is identical to the single-threaded expansion.
    let mut work = Vec::with_capacity(frontier.len() * config.candidates.len().saturating_add(1));
    for (parent, _) in frontier.iter().enumerate() {
        for candidate in &config.candidates {
            work.push((parent, *candidate));
        }
        if let Some(baseline_candidate) = config
            .baseline_inputs
            .as_ref()
            .and_then(|inputs| inputs.get(depth))
            .filter(|candidate| !config.candidates.contains(candidate))
        {
            work.push((parent, *baseline_candidate));
        }
    }
    parallel::map_ordered(&work, |_, (parent, input)| {
        expand_node(&frontier[*parent], *input, config, objective)
    })
    .into_iter()
    .collect()
}

fn expand_node<F>(
    node: &SearchNode,
    input: FrameInput,
    config: &SearchConfig,
    objective: &F,
) -> Result<SearchNode, HarnessError>
where
    F: Fn(&NesMachine) -> u64 + Sync,
{
    let mut machine = node.machine.clone();
    run_frame_with_phase_unobserved(
        &mut machine,
        input,
        config.instruction_limit_per_frame,
        config.frame_driver,
    )?;
    let mut inputs = node.inputs.clone();
    inputs.push(input);
    Ok(SearchNode {
        score: objective(&machine),
        machine,
        inputs,
    })
}

fn sort_search_nodes(nodes: &mut [SearchNode]) {
    nodes.sort_by(|left, right| {
        left.score
            .cmp(&right.score)
            .then_with(|| left.inputs.cmp(&right.inputs))
    });
}

fn prune_frontier(
    mut next: Vec<SearchNode>,
    config: &SearchConfig,
    depth: usize,
    stats: &mut SearchStats,
) -> Vec<SearchNode> {
    sort_search_nodes(&mut next);
    let protected_inputs = config
        .baseline_inputs
        .as_ref()
        .and_then(|inputs| (depth < inputs.len()).then(|| inputs[..=depth].to_vec()));
    let protected_state = protected_inputs.as_ref().and_then(|inputs| {
        next.iter()
            .find(|node| node.inputs == *inputs)
            .map(|node| node.machine.state)
    });
    let mut seen = HashSet::new();
    let before_deduplication = next.len();
    next.retain(|node| {
        if protected_inputs
            .as_ref()
            .is_some_and(|inputs| node.inputs == *inputs)
        {
            return true;
        }
        if protected_state.is_some_and(|state| node.machine.state == state) {
            return false;
        }
        seen.insert(node.machine.state)
    });
    stats.state_duplicates += before_deduplication.saturating_sub(next.len());

    let protected_node = protected_inputs
        .as_ref()
        .and_then(|inputs| next.iter().find(|node| node.inputs == *inputs).cloned());
    let before_beam = next.len();
    let exploration_slots = config.exploration_slots.min(config.beam_width);
    if exploration_slots == 0 {
        next.truncate(config.beam_width);
        if let (Some(protected_inputs), Some(protected)) = (protected_inputs, protected_node) {
            if !next.iter().any(|node| node.inputs == protected_inputs) {
                // The protected path can be outside the score-sorted beam;
                // restore it as the explicit no-change floor.
                if !next.is_empty() {
                    next.pop();
                }
                next.push(protected);
                sort_search_nodes(&mut next);
            }
        }
    } else {
        let (retained, exploratory_count) = retain_diverse_frontier(
            &next,
            config.beam_width,
            exploration_slots,
            protected_inputs.as_deref(),
        );
        next = retained;
        stats.exploration_retained += exploratory_count;
    }
    stats.beam_pruned += before_beam.saturating_sub(next.len());
    stats.max_frontier = stats.max_frontier.max(next.len());
    stats.depths_completed += 1;
    next
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Smb1DiversityKey {
    operation_mode: u8,
    operation_task: u8,
    engine_subroutine: u8,
    player_state: u8,
    player_size: u8,
    crouching_flag: u8,
    swimming_flag: u8,
    world_number: u8,
    area_number: u8,
    player_page: u8,
    player_x_bucket: u8,
    player_y_bucket: u16,
    player_x_speed: u8,
    player_x_speed_absolute: u8,
    player_facing_dir: u8,
    player_moving_dir: u8,
    player_x_move_force: u8,
    player_y_move_force_dummy: u8,
    previous_a_b_buttons: u8,
    jump_origin_y_position: u8,
    diff_to_halt_jump: u8,
    vertical_force: u8,
    vertical_force_down: u8,
    running_speed: u8,
    running_timer: u8,
    side_collision_timer: u8,
    climb_side_timer: u8,
    player_x_scroll: u8,
    platform_x_scroll: u8,
    screen_left_page: u8,
    screen_left_x: u8,
    player_relative_x: u8,
    player_position_for_scroll: u8,
    scroll_lock: u8,
    area_parser_task_number: u8,
    column_sets: u8,
    current_page_location: u8,
    current_column_position: u8,
    block_buffer_column_position: u8,
    area_data_offset: u8,
    area_object_length: [u8; smb1::AREA_OBJECT_LENGTH_SLOTS],
    player_bg_collision_cells: [(u16, u8); 7],
    player_y: u8,
    player_y_speed: u8,
    player_y_move_force: u8,
    player_collision_bits: u8,
    flagpole_collision_y: u8,
    star_flag_task_control: u8,
    frame_rule: u8,
    hotspot_signature: smb1::Smb1HotspotSignature,
}

fn smb1_diversity_key(machine: &NesMachine) -> Smb1DiversityKey {
    let state = Smb1FrameState::from_machine(machine);
    let player_y = (u16::from(state.player_y_high) << 8) | u16::from(state.player_y);
    Smb1DiversityKey {
        operation_mode: state.operation_mode,
        operation_task: state.operation_task,
        engine_subroutine: state.engine_subroutine,
        player_state: state.player_state,
        player_size: state.player_size,
        crouching_flag: machine.peek_cpu(smb1::CROUCHING_FLAG),
        swimming_flag: machine.peek_cpu(smb1::SWIMMING_FLAG),
        world_number: state.world_number,
        area_number: state.area_number,
        player_page: state.player_page,
        player_x_bucket: state.player_x / 16,
        player_y_bucket: player_y / 16,
        player_x_speed: state.player_x_speed,
        player_x_speed_absolute: machine.peek_cpu(smb1::PLAYER_X_SPEED_ABSOLUTE),
        player_facing_dir: machine.peek_cpu(smb1::PLAYER_FACING_DIR),
        player_moving_dir: machine.peek_cpu(smb1::PLAYER_MOVING_DIR),
        player_x_move_force: machine.peek_cpu(smb1::PLAYER_X_MOVE_FORCE),
        player_y_move_force_dummy: machine.peek_cpu(smb1::PLAYER_Y_MOVE_FORCE_DUMMY),
        previous_a_b_buttons: machine.peek_cpu(smb1::PREVIOUS_A_B_BUTTONS),
        jump_origin_y_position: machine.peek_cpu(smb1::JUMP_ORIGIN_Y_POSITION),
        diff_to_halt_jump: machine.peek_cpu(smb1::DIFF_TO_HALT_JUMP),
        vertical_force: machine.peek_cpu(smb1::VERTICAL_FORCE),
        vertical_force_down: machine.peek_cpu(smb1::VERTICAL_FORCE_DOWN),
        running_speed: machine.peek_cpu(smb1::RUNNING_SPEED),
        running_timer: machine.peek_cpu(smb1::RUNNING_TIMER),
        side_collision_timer: machine.peek_cpu(smb1::SIDE_COLLISION_TIMER),
        climb_side_timer: machine.peek_cpu(smb1::CLIMB_SIDE_TIMER),
        player_x_scroll: machine.peek_cpu(smb1::PLAYER_X_SCROLL),
        platform_x_scroll: machine.peek_cpu(smb1::PLATFORM_X_SCROLL),
        screen_left_page: machine.peek_cpu(smb1::SCREEN_LEFT_PAGE),
        screen_left_x: state.screen_left_x,
        player_relative_x: machine.peek_cpu(smb1::PLAYER_RELATIVE_X),
        player_position_for_scroll: machine.peek_cpu(smb1::PLAYER_POSITION_FOR_SCROLL),
        scroll_lock: machine.peek_cpu(smb1::SCROLL_LOCK),
        area_parser_task_number: machine.peek_cpu(smb1::AREA_PARSER_TASK_NUMBER),
        column_sets: machine.peek_cpu(smb1::COLUMN_SETS),
        current_page_location: machine.peek_cpu(smb1::CURRENT_PAGE_LOCATION),
        current_column_position: machine.peek_cpu(smb1::CURRENT_COLUMN_POSITION),
        block_buffer_column_position: machine.peek_cpu(smb1::BLOCK_BUFFER_COLUMN_POSITION),
        area_data_offset: machine.peek_cpu(smb1::AREA_DATA_OFFSET),
        area_object_length: std::array::from_fn(|slot| {
            machine.peek_cpu(
                smb1::AREA_OBJECT_LENGTH.saturating_add(u16::try_from(slot).unwrap_or(u16::MAX)),
            )
        }),
        player_bg_collision_cells: smb1_player_bg_collision_cells(machine),
        player_y: state.player_y,
        player_y_speed: state.player_y_speed,
        player_y_move_force: state.player_y_move_force,
        player_collision_bits: state.player_collision_bits,
        flagpole_collision_y: state.flagpole_collision_y,
        star_flag_task_control: state.star_flag_task_control,
        frame_rule: state.frame_rule,
        hotspot_signature: smb1::smb1_hotspot_signature(machine),
    }
}

/// Capture the seven collision-buffer cells addressed by SMB1's player probe
/// set: head, both feet, and both halves of each side. A deep foot collision
/// can be passed to `ImpedePlayerMove`, so retaining only the four side probes
/// would discard geometry that can change the flag-task handoff.
/// Addresses accompany values because equal tiles in different columns can
/// have different camera and area-parser evolution on the following frame.
fn smb1_player_bg_collision_cells(machine: &NesMachine) -> [(u16, u8); 7] {
    /// Horizontal probe positions: head, left and right foot, then the upper
    /// and lower half of the left and right side. All poses share them.
    const PROBE_X: [u8; 7] = [8, 3, 12, 2, 2, 13, 13];
    /// Both feet are 32 pixels below the player's position in every pose.
    const FEET_Y: u8 = 32;

    let size = machine.peek_cpu(smb1::PLAYER_SIZE);
    let crouching = machine.peek_cpu(smb1::CROUCHING_FLAG);
    let swimming = machine.peek_cpu(smb1::SWIMMING_FLAG);
    // Small and crouching players have a lower head and only lower side
    // probes. A swimming player's head is slightly higher than a standing one.
    let (head_y, upper_side_y) = if crouching != 0 || size != 0 {
        (18, 24)
    } else if swimming != 0 {
        (2, 8)
    } else {
        (4, 8)
    };
    let probe_y = [head_y, FEET_Y, FEET_Y, upper_side_y, 24, upper_side_y, 24];
    let player_page = machine.peek_cpu(smb1::PLAYER_PAGE);
    let player_x = u16::from(machine.peek_cpu(smb1::PLAYER_X));
    let player_y = machine.peek_cpu(smb1::PLAYER_Y);

    std::array::from_fn(|probe| {
        let x_with_adder = player_x + u16::from(PROBE_X[probe]);
        let effective_page = player_page.wrapping_add(u8::from(x_with_adder > 0xff));
        let page_is_odd = effective_page & 1 != 0;
        let column = (x_with_adder & 0xff) >> 4;
        let buffer_base = if page_is_odd {
            smb1::BLOCK_BUFFER_2
        } else {
            smb1::BLOCK_BUFFER_1
        };
        let row_offset = player_y.wrapping_add(probe_y[probe]).wrapping_sub(0x20) & 0xf0;
        let address = buffer_base
            .saturating_add(column)
            .saturating_add(u16::from(row_offset));
        (address, machine.peek_cpu(address))
    })
}

fn retain_diverse_frontier(
    nodes: &[SearchNode],
    beam_width: usize,
    exploration_slots: usize,
    protected_inputs: Option<&[FrameInput]>,
) -> (Vec<SearchNode>, usize) {
    let exploitation_slots = beam_width.saturating_sub(exploration_slots);
    let mut retained: Vec<SearchNode> = nodes.iter().take(exploitation_slots).cloned().collect();
    let mut retained_keys = retained
        .iter()
        .map(|node| smb1_diversity_key(&node.machine))
        .collect::<HashSet<_>>();
    let mut exploratory_inputs = Vec::with_capacity(exploration_slots);

    for node in nodes.iter().skip(exploitation_slots) {
        if retained.len() >= beam_width {
            break;
        }
        if retained_keys.insert(smb1_diversity_key(&node.machine)) {
            exploratory_inputs.push(node.inputs.clone());
            retained.push(node.clone());
        }
    }

    if let Some(protected_inputs) = protected_inputs {
        if !retained
            .iter()
            .any(|node| node.inputs.as_slice() == protected_inputs)
        {
            if let Some(protected) = nodes
                .iter()
                .find(|node| node.inputs.as_slice() == protected_inputs)
            {
                retained.push(protected.clone());
            }
        }
    }

    sort_search_nodes(&mut retained);
    while retained.len() > beam_width {
        let removal = retained
            .iter()
            .enumerate()
            .rev()
            .find(|(_, node)| protected_inputs != Some(node.inputs.as_slice()))
            .map(|(index, _)| index);
        if let Some(index) = removal {
            retained.remove(index);
        } else {
            break;
        }
    }
    let exploratory_count = retained
        .iter()
        .filter(|node| {
            exploratory_inputs
                .iter()
                .any(|inputs| inputs.as_slice() == node.inputs.as_slice())
        })
        .count();
    (retained, exploratory_count)
}

fn rank_candidates(
    frontier: Vec<SearchNode>,
    best: &SearchNode,
    config: &SearchConfig,
    stats: &SearchStats,
) -> Vec<SearchCandidate> {
    let mut ranked_candidates: Vec<SearchCandidate> = frontier
        .into_iter()
        .map(|node| SearchCandidate {
            machine: node.machine,
            inputs: node.inputs,
            score: node.score,
        })
        .collect();
    if !ranked_candidates
        .iter()
        .any(|candidate| candidate.inputs == best.inputs)
    {
        ranked_candidates.push(SearchCandidate {
            machine: best.machine.clone(),
            inputs: best.inputs.clone(),
            score: best.score,
        });
    }
    ranked_candidates.sort_by(|left, right| {
        left.score
            .cmp(&right.score)
            .then_with(|| left.inputs.cmp(&right.inputs))
    });
    let protected_final_path = config
        .baseline_inputs
        .as_ref()
        .filter(|inputs| inputs.len() >= stats.depths_completed)
        .map(|inputs| &inputs[..stats.depths_completed]);
    let ranked_limit = config
        .beam_width
        .saturating_add(usize::from(protected_final_path.is_some()));
    ranked_candidates.truncate(ranked_limit);
    if let Some(protected_final_path) = protected_final_path {
        if let Some(position) = ranked_candidates
            .iter()
            .position(|candidate| candidate.inputs == protected_final_path)
        {
            let protected = ranked_candidates.remove(position);
            ranked_candidates.push(protected);
            ranked_candidates.sort_by(|left, right| {
                left.score
                    .cmp(&right.score)
                    .then_with(|| left.inputs.cmp(&right.inputs))
            });
        }
    }
    ranked_candidates
}

/// Validate a sequence under a named controller legality policy.
pub fn validate_inputs(inputs: &[FrameInput], mode: LegalityMode) -> Result<(), ReplayError> {
    for (frame, input) in inputs.iter().enumerate() {
        if !mode.is_valid(input.port1) {
            return Err(ReplayError::IllegalInput { frame, port: 1 });
        }
        if !mode.is_valid(input.port2) {
            return Err(ReplayError::IllegalInput { frame, port: 2 });
        }
    }
    Ok(())
}

/// Build replay metadata for a candidate input prefix.
#[must_use]
pub fn replay_for_inputs(rom_sha256: [u8; 32], inputs: Vec<FrameInput>, author: String) -> Replay {
    replay_for_inputs_with_mode(
        rom_sha256,
        inputs,
        author,
        LegalityMode::PHYSICAL_CONTROLLER,
    )
}

/// Build replay metadata using an explicit input legality policy.
#[must_use]
pub fn replay_for_inputs_with_mode(
    rom_sha256: [u8; 32],
    inputs: Vec<FrameInput>,
    author: String,
    legality_mode: LegalityMode,
) -> Replay {
    Replay::new(
        ReplayHeader {
            version: nes_core::REPLAY_VERSION,
            rom_sha256,
            legality_mode,
            initial_seed: 0,
            frame_count: 0,
            author,
            ..ReplayHeader::default()
        },
        inputs,
    )
}

#[cfg(test)]
mod tests {
    use super::{
        machine_at_replay_frame, prune_frontier, search, search_from_baseline,
        search_from_baseline_checkpoint, HarnessError, SearchConfig, SearchNode, SearchStats,
    };
    use nes_core::{
        ControllerButton, FrameInput, LegalityMode, NesMachine, Replay, ReplayError, ReplayHeader,
    };

    fn test_machine() -> NesMachine {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;
        rom[6] = 1;
        NesMachine::new(nes_cartridge::Cartridge::from_bytes(&rom).expect("test ROM parses"))
            .expect("test machine constructs")
    }

    #[test]
    fn search_hard_blocks_opposing_directions_before_simulation() {
        let config = SearchConfig {
            candidates: vec![FrameInput::new(
                ControllerButton::LEFT | ControllerButton::RIGHT,
                0,
            )],
            ..SearchConfig::default()
        };
        let error = search(test_machine(), &config, |_| 0).expect_err("illegal candidate");
        assert!(matches!(
            error,
            HarnessError::Replay(ReplayError::IllegalInput { frame: 0, port: 1 })
        ));
    }

    #[test]
    fn replay_prefix_honors_reset_held_startup_frames() {
        let replay = Replay::new(
            ReplayHeader {
                rom_sha256: [0; 32],
                legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
                startup_frame_count: 2,
                ..ReplayHeader::default()
            },
            vec![FrameInput::new(0, 0); 3],
        );
        let after_one = machine_at_replay_frame(test_machine(), &replay, 1, 100).expect("prefix");
        let after_two = machine_at_replay_frame(test_machine(), &replay, 2, 100).expect("prefix");
        assert_eq!(after_one.state.ppu.frame, 1);
        assert_eq!(after_two.state.ppu.frame, 2);
        assert_eq!(after_one.state.cpu.instructions, 0);
        assert_eq!(after_two.state.cpu.instructions, 0);
    }

    #[test]
    fn search_reports_stable_branch_accounting() {
        let config = SearchConfig {
            candidates: vec![
                FrameInput::new(0, 0),
                FrameInput::new(ControllerButton::A, 0),
            ],
            depth: 2,
            beam_width: 1,
            instruction_limit_per_frame: 2_000_000,
            ..SearchConfig::default()
        };
        let first = search(test_machine(), &config, |machine| machine.state.ppu.frame)
            .expect("first search");
        let second = search(test_machine(), &config, |machine| machine.state.ppu.frame)
            .expect("second search");
        assert_eq!(first.stats, second.stats);
        assert_eq!(first.stats.generated, first.expanded);
        assert_eq!(first.stats.depths_completed, 2);
        assert_eq!(first.stats.max_frontier, 1);
        assert_eq!(first.inputs, second.inputs);
        assert_eq!(first.score, second.score);
    }

    #[test]
    fn worker_count_does_not_change_search_results() {
        let config = SearchConfig {
            candidates: vec![
                FrameInput::new(0, 0),
                FrameInput::new(ControllerButton::A, 0),
                FrameInput::new(ControllerButton::RIGHT, 0),
                FrameInput::new(ControllerButton::B, 0),
            ],
            depth: 3,
            beam_width: 4,
            instruction_limit_per_frame: 2_000_000,
            ..SearchConfig::default()
        };
        let objective =
            |machine: &NesMachine| u64::from(machine.state.cpu.pc) ^ machine.state.cpu.instructions;
        let guard = crate::parallel::WORKER_LIMIT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::parallel::set_worker_limit(1);
        let sequential = search(test_machine(), &config, objective).expect("sequential search");
        crate::parallel::set_worker_limit(8);
        let concurrent = search(test_machine(), &config, objective).expect("concurrent search");
        crate::parallel::set_worker_limit(1);
        drop(guard);
        assert_eq!(sequential.inputs, concurrent.inputs);
        assert_eq!(sequential.score, concurrent.score);
        assert_eq!(sequential.expanded, concurrent.expanded);
        assert_eq!(sequential.stats, concurrent.stats);
        assert_eq!(
            sequential
                .ranked_candidates
                .iter()
                .map(|candidate| (candidate.inputs.clone(), candidate.score))
                .collect::<Vec<_>>(),
            concurrent
                .ranked_candidates
                .iter()
                .map(|candidate| (candidate.inputs.clone(), candidate.score))
                .collect::<Vec<_>>(),
        );
        assert_eq!(sequential.machine.state, concurrent.machine.state);
    }

    fn smb1_key_machine(player_page: u8, player_x: u8, ram_marker: u8) -> NesMachine {
        let mut machine = test_machine();
        machine.state.ram[super::smb1::PLAYER_PAGE as usize] = player_page;
        machine.state.ram[super::smb1::PLAYER_X as usize] = player_x;
        machine.state.ram[0] = ram_marker;
        machine
    }

    #[test]
    fn diversity_slots_retain_a_distinct_coarse_state_within_the_beam() {
        let baseline_input = FrameInput::new(0, 0);
        let same_key_input = FrameInput::new(ControllerButton::A, 0);
        let distinct_key_input = FrameInput::new(ControllerButton::RIGHT, 0);
        let config = SearchConfig {
            beam_width: 2,
            exploration_slots: 1,
            baseline_inputs: Some(vec![baseline_input]),
            ..SearchConfig::default()
        };
        let mut stats = SearchStats::default();
        let retained = prune_frontier(
            vec![
                SearchNode {
                    machine: smb1_key_machine(0, 0, 1),
                    inputs: vec![baseline_input],
                    score: 0,
                },
                SearchNode {
                    machine: smb1_key_machine(0, 1, 2),
                    inputs: vec![same_key_input],
                    score: 1,
                },
                SearchNode {
                    machine: smb1_key_machine(1, 0, 3),
                    inputs: vec![distinct_key_input],
                    score: 2,
                },
            ],
            &config,
            0,
            &mut stats,
        );

        assert_eq!(retained.len(), 2);
        assert!(retained.iter().any(|node| node.inputs == [baseline_input]));
        assert!(retained
            .iter()
            .any(|node| node.inputs == [distinct_key_input]));
        assert!(!retained.iter().any(|node| node.inputs == [same_key_input]));
        assert_eq!(stats.exploration_retained, 1);
        assert!(retained.len() <= config.beam_width);
    }

    #[test]
    fn diversity_key_distinguishes_flag_exit_gate_state() {
        let baseline = smb1_key_machine(0, 0, 1);
        let mut exit_candidate = baseline.clone();
        exit_candidate.write_cpu(super::smb1::PLAYER_COLLISION_BITS, 0);
        exit_candidate.write_cpu(super::smb1::FLAGPOLE_COLLISION_Y, 0xa4);
        exit_candidate.write_cpu(super::smb1::STAR_FLAG_TASK_CONTROL, 1);

        let baseline_key = super::smb1_diversity_key(&baseline);
        let exit_key = super::smb1_diversity_key(&exit_candidate);
        assert_ne!(baseline_key, exit_key);
        assert_eq!(exit_key.player_collision_bits, 0);
        assert_eq!(exit_key.flagpole_collision_y, 0xa4);
        assert_eq!(exit_key.star_flag_task_control, 1);
    }

    #[test]
    fn diversity_key_distinguishes_horizontal_control_and_camera_history() {
        let baseline = smb1_key_machine(0, 0, 1);
        let baseline_key = super::smb1_diversity_key(&baseline);

        for address in [
            super::smb1::PLAYER_FACING_DIR,
            super::smb1::PLAYER_MOVING_DIR,
            super::smb1::PLAYER_X_MOVE_FORCE,
            super::smb1::PLAYER_Y_MOVE_FORCE_DUMMY,
            super::smb1::PLAYER_X_SPEED_ABSOLUTE,
            super::smb1::RUNNING_SPEED,
            super::smb1::RUNNING_TIMER,
            super::smb1::SIDE_COLLISION_TIMER,
            super::smb1::CLIMB_SIDE_TIMER,
            super::smb1::PLAYER_X_SCROLL,
            super::smb1::PLATFORM_X_SCROLL,
            super::smb1::SCREEN_LEFT_PAGE,
            super::smb1::SCREEN_LEFT_X,
            super::smb1::PLAYER_RELATIVE_X,
            super::smb1::PLAYER_POSITION_FOR_SCROLL,
            super::smb1::SCROLL_LOCK,
        ] {
            let mut candidate = baseline.clone();
            candidate.write_cpu(address, 1);
            assert_ne!(
                baseline_key,
                super::smb1_diversity_key(&candidate),
                "horizontal/camera state at ${address:04X} must survive diversity pruning"
            );
        }
    }

    #[test]
    fn diversity_key_distinguishes_causal_vertical_motion_state() {
        let baseline = smb1_key_machine(0, 0, 1);
        let baseline_key = super::smb1_diversity_key(&baseline);

        for address in [
            super::smb1::PREVIOUS_A_B_BUTTONS,
            super::smb1::JUMP_ORIGIN_Y_POSITION,
            super::smb1::DIFF_TO_HALT_JUMP,
            super::smb1::VERTICAL_FORCE,
            super::smb1::VERTICAL_FORCE_DOWN,
        ] {
            let mut candidate = baseline.clone();
            candidate.write_cpu(address, 1);
            assert_ne!(
                baseline_key,
                super::smb1_diversity_key(&candidate),
                "causal vertical state at ${address:04X} must survive diversity pruning"
            );
        }
    }

    #[test]
    fn diversity_key_distinguishes_area_parser_and_block_buffer_phase() {
        let baseline = smb1_key_machine(0, 0, 1);
        let baseline_key = super::smb1_diversity_key(&baseline);

        for address in [
            super::smb1::PLAYER_SIZE,
            super::smb1::CROUCHING_FLAG,
            super::smb1::SWIMMING_FLAG,
            super::smb1::AREA_PARSER_TASK_NUMBER,
            super::smb1::COLUMN_SETS,
            super::smb1::CURRENT_PAGE_LOCATION,
            super::smb1::CURRENT_COLUMN_POSITION,
            super::smb1::BLOCK_BUFFER_COLUMN_POSITION,
            super::smb1::AREA_DATA_OFFSET,
            super::smb1::AREA_OBJECT_LENGTH,
            super::smb1::AREA_OBJECT_LENGTH + 1,
            super::smb1::AREA_OBJECT_LENGTH + 2,
        ] {
            let mut candidate = baseline.clone();
            candidate.write_cpu(address, 1);
            assert_ne!(
                baseline_key,
                super::smb1_diversity_key(&candidate),
                "collision/parser state at ${address:04X} must survive diversity pruning"
            );
        }

        let mut collision_candidate = baseline.clone();
        collision_candidate.write_cpu(super::smb1::PLAYER_PAGE, 0x0e);
        collision_candidate.write_cpu(super::smb1::PLAYER_X, 0x06);
        collision_candidate.write_cpu(super::smb1::PLAYER_Y, 0xa4);
        collision_candidate.write_cpu(super::smb1::PLAYER_SIZE, 1);
        let addresses =
            super::smb1_player_bg_collision_cells(&collision_candidate).map(|(address, _)| address);
        assert_eq!(
            addresses,
            [0x0590, 0x05a0, 0x05a1, 0x0590, 0x0590, 0x0591, 0x0591]
        );
        let collision_key = super::smb1_diversity_key(&collision_candidate);
        collision_candidate.write_cpu(0x0590, 1);
        assert_ne!(
            collision_key,
            super::smb1_diversity_key(&collision_candidate),
            "the exact collision-buffer cell read beside the 4-1 pole must survive diversity pruning"
        );

        let mut donor_geometry = baseline.clone();
        donor_geometry.write_cpu(super::smb1::PLAYER_PAGE, 0x0d);
        donor_geometry.write_cpu(super::smb1::PLAYER_X, 0x17);
        donor_geometry.write_cpu(super::smb1::PLAYER_Y, 0x9e);
        donor_geometry.write_cpu(super::smb1::PLAYER_SIZE, 0);
        let donor_addresses =
            super::smb1_player_bg_collision_cells(&donor_geometry).map(|(address, _)| address);
        assert_eq!(
            donor_addresses,
            [0x0651, 0x0661, 0x0662, 0x0651, 0x0661, 0x0652, 0x0662]
        );
        let donor_key = super::smb1_diversity_key(&donor_geometry);
        donor_geometry.write_cpu(0x0661, 0x61);
        assert_ne!(
            donor_key,
            super::smb1_diversity_key(&donor_geometry),
            "the donor's decisive deep-foot cell must survive diversity pruning"
        );

        let mut swimming_geometry = collision_candidate.clone();
        swimming_geometry.write_cpu(super::smb1::PLAYER_SIZE, 0);
        swimming_geometry.write_cpu(super::smb1::SWIMMING_FLAG, 1);
        let swimming_addresses =
            super::smb1_player_bg_collision_cells(&swimming_geometry).map(|(address, _)| address);
        assert_eq!(
            swimming_addresses,
            [0x0580, 0x05a0, 0x05a1, 0x0580, 0x0590, 0x0581, 0x0591]
        );

        let mut crouching_geometry = collision_candidate.clone();
        crouching_geometry.write_cpu(super::smb1::PLAYER_SIZE, 0);
        crouching_geometry.write_cpu(super::smb1::CROUCHING_FLAG, 1);
        assert_eq!(
            super::smb1_player_bg_collision_cells(&crouching_geometry).map(|(address, _)| address),
            addresses,
            "big crouching and small players use the same seven-probe adder set"
        );
    }

    #[test]
    fn diversity_slots_retain_distinct_horizontal_control_history() {
        let baseline_input = FrameInput::new(0, 0);
        let alternate_input = FrameInput::new(ControllerButton::LEFT, 0);
        let baseline = smb1_key_machine(0, 0, 1);
        let mut alternate = baseline.clone();
        alternate.write_cpu(super::smb1::PLAYER_X_MOVE_FORCE, 1);

        let nodes = vec![
            SearchNode {
                machine: baseline,
                inputs: vec![baseline_input],
                score: 0,
            },
            SearchNode {
                machine: alternate,
                inputs: vec![alternate_input],
                score: 1,
            },
        ];
        let (retained, exploratory_count) = super::retain_diverse_frontier(&nodes, 2, 1, None);

        assert_eq!(retained.len(), 2);
        assert_eq!(exploratory_count, 1);
        assert!(retained.iter().any(|node| node.inputs == [alternate_input]));
    }

    #[test]
    fn disabled_diversity_keeps_the_score_sorted_frontier() {
        let baseline_input = FrameInput::new(0, 0);
        let same_key_input = FrameInput::new(ControllerButton::A, 0);
        let distinct_key_input = FrameInput::new(ControllerButton::RIGHT, 0);
        let config = SearchConfig {
            beam_width: 2,
            baseline_inputs: Some(vec![baseline_input]),
            ..SearchConfig::default()
        };
        let mut stats = SearchStats::default();
        let retained = prune_frontier(
            vec![
                SearchNode {
                    machine: smb1_key_machine(0, 0, 1),
                    inputs: vec![baseline_input],
                    score: 0,
                },
                SearchNode {
                    machine: smb1_key_machine(0, 1, 2),
                    inputs: vec![same_key_input],
                    score: 1,
                },
                SearchNode {
                    machine: smb1_key_machine(1, 0, 3),
                    inputs: vec![distinct_key_input],
                    score: 2,
                },
            ],
            &config,
            0,
            &mut stats,
        );

        assert_eq!(
            retained
                .iter()
                .map(|node| node.inputs.clone())
                .collect::<Vec<_>>(),
            vec![vec![baseline_input], vec![same_key_input]]
        );
        assert_eq!(stats.exploration_retained, 0);
    }

    #[test]
    fn baseline_path_is_retained_as_a_no_change_floor() {
        let config = SearchConfig {
            candidates: vec![FrameInput::new(ControllerButton::A, 0)],
            baseline_inputs: Some(vec![FrameInput::new(0, 0); 2]),
            depth: 2,
            beam_width: 1,
            ..SearchConfig::default()
        };
        let result = search(test_machine(), &config, |machine| {
            u64::from(u8::MAX - machine.state.controller.port1_buttons)
        })
        .expect("baseline-protected search");
        assert!(result
            .ranked_candidates
            .iter()
            .any(|candidate| candidate.inputs == [FrameInput::new(0, 0); 2]));
    }

    #[test]
    fn baseline_splice_derives_suffix_per_replacement_length() {
        let baseline = Replay::new(
            ReplayHeader {
                rom_sha256: [0; 32],
                legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
                ..ReplayHeader::default()
            },
            vec![FrameInput::new(0, 0); 4],
        );
        let config = SearchConfig {
            candidates: vec![FrameInput::new(0, 0)],
            depth: 1,
            ..SearchConfig::default()
        };
        let result = search_from_baseline(test_machine(), &baseline, &[0; 32], 1, &config, |_| 0)
            .expect("baseline branch");
        assert_eq!(
            result.candidate_inputs_for(&[FrameInput::new(0, 0)]).len(),
            4
        );
        assert_eq!(
            result
                .candidate_inputs_for(&[FrameInput::new(0, 0); 3])
                .len(),
            4
        );
    }

    #[test]
    fn checkpoint_search_matches_prefix_replay_search() {
        let baseline = Replay::new(
            ReplayHeader {
                rom_sha256: [0; 32],
                legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
                ..ReplayHeader::default()
            },
            vec![FrameInput::new(0, 0); 4],
        );
        let config = SearchConfig {
            candidates: vec![
                FrameInput::new(0, 0),
                FrameInput::new(ControllerButton::A, 0),
            ],
            depth: 2,
            beam_width: 2,
            ..SearchConfig::default()
        };
        let from_prefix =
            search_from_baseline(test_machine(), &baseline, &[0; 32], 1, &config, |_| 0)
                .expect("prefix baseline branch");
        let checkpoint =
            machine_at_replay_frame(test_machine(), &baseline, 1, 2_000_000).expect("checkpoint");
        let from_checkpoint =
            search_from_baseline_checkpoint(checkpoint, &baseline, &[0; 32], 1, &config, |_| 0)
                .expect("checkpoint baseline branch");
        assert_eq!(from_prefix.result.inputs, from_checkpoint.result.inputs);
        assert_eq!(from_prefix.result.stats, from_checkpoint.result.stats);
        assert_eq!(
            from_prefix.candidate_inputs(),
            from_checkpoint.candidate_inputs()
        );
    }
}
