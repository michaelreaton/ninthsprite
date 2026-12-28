//! CLI for deterministic replay validation and bounded baseline branching.

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use nes_core::{
    ControllerButton, ExecutionEngine, FrameInput, LegalityMode, SCREEN_HEIGHT, SCREEN_WIDTH,
};
use search_harness::smb1_pathfind::{Smb1PathfindConfig, Smb1PathfindOutcome};
use search_harness::smb1_route::{Smb1MovieAlignment, Smb1RouteMap};
use search_harness::{
    ace_search_objective, build_ace_replay_report_with_engine, build_ai_search_report,
    build_smb1_lineage_scan_report_with_engine, catalog_smb1_rom, compare_smb1_runs,
    compare_smb1_timings, compare_smb1_traces_with_provenance, import_fm2,
    index_replay_dispatches_with_cache, legalize_smb1_reference_input, load_movie_file,
    load_movie_file_for_replay, machine_at_replay_frame_with_frame_driver,
    measure_smb1_replay_for_level_with_frame_driver_and_provenance,
    measure_smb1_replay_for_level_with_result_boundary_and_provenance,
    measure_smb1_replay_with_frame_driver_and_provenance,
    measure_smb1_run_with_frame_driver_and_provenance,
    measure_smb1_segment_from_checkpoint_with_frame_driver, parse_fcm, probe_movie_file,
    replay_for_inputs_with_mode, run_frame_with_phase, run_replay_with_frame_driver,
    schedule_smb1_windows, scheduled_frame_rule_phases, search, search_ace_with_targets,
    search_ace_with_waypoint, search_from_baseline, search_from_baseline_checkpoint,
    smb1_checkpoint_identity, smb1_hotspot_signature, smb1_search_candidates,
    smb1_state_sync_progress, trace_smb1_lineage_with_provenance_and_frame_driver,
    trace_smb1_single_with_provenance_and_frame_driver, validate_ace_baseline, validate_inputs,
    AceDispatchIndexOptions, AceLevelCoverage, AceSearchCandidate, AceSearchDispatchAnchorEvent,
    AceSearchDispatchIndex, AceSearchDispatchSite, AceSearchEvidence, BaselineOutputOptions,
    FrameDriverConfig, FramePhaseSummary, ReplayRunReport, SearchConfig, SearchOutputOptions,
    SearchResult, SearchStats, SearchValidationEvidence, Smb1CheckpointIdentity,
    Smb1ComparisonEvidence, Smb1FinishVariant, Smb1FlagpoleGlitchKind,
    Smb1FlagpolePostContactOutcome, Smb1FrameState, Smb1HotspotFlags, Smb1HotspotSignature,
    Smb1InitialStateProvenance, Smb1LevelIdentity, Smb1LineageTraceRequest, Smb1ObjectEvidence,
    Smb1ResultBoundary, Smb1RomBaselineObservation, Smb1RomCoverage, Smb1RunComparison,
    Smb1RunEventKind, Smb1RunTimeline, Smb1ScheduledWindow, Smb1SearchObjective,
    Smb1SearchProgress, Smb1SegmentOptions, Smb1SingleTraceReport, Smb1SingleTraceRequest,
    Smb1StateSyncMatch, Smb1StateSyncProgress, Smb1TimingComparison, Smb1TimingReport,
    Smb1TraceComparison, Smb1TraceOptions, Smb1TracePair, Smb1TraceRequest, Smb1WaypointHit,
    Smb1WaypointProfile, Smb1WindowPolicy, WatchSpec, ACE_SEARCH_DEFAULT_TARGETS,
    ACE_SEARCH_FREQUENCY_STATUS, ACE_SEARCH_RARITY_POLICY, ACE_SEARCH_SCHEMA,
    ACE_SEARCH_SCHEMA_VERSION, DEFAULT_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL,
    MAX_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL, MAX_SMB1_SCHEDULE_SEPARATION,
    MAX_SMB1_TRACE_CONTEXT_RADIUS, MAX_SMB1_TRACE_END_FRAME, SMB1_ACE_LEVEL_COUNT,
    SMB1_STATE_SYNC_SCHEMA, SMB1_STATE_SYNC_SCHEMA_VERSION,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy)]
struct WatchObjective {
    address: u16,
    target: u8,
}

struct BranchOptions {
    branch_frame: usize,
    depth: usize,
    beam_width: usize,
    exploration_slots: usize,
    smb1_palette: bool,
    watch: u16,
    target: u8,
    mode: LegalityMode,
    frame_driver: FrameDriverConfig,
}

struct Smb1SearchOptions {
    branch_frame: usize,
    depth: usize,
    beam_width: usize,
    exploration_slots: usize,
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    waypoint: Option<Smb1WaypointProfile>,
    mode: LegalityMode,
    frame_driver: FrameDriverConfig,
    /// Search execution skips the write-only visible-pixel surface.
    headless_video: bool,
}

#[derive(Debug, Clone, Serialize)]
struct Smb1SearchComparison {
    schema: &'static str,
    schema_version: u32,
    validation_scope: &'static str,
    baseline_result_boundary: Smb1ResultBoundary,
    candidate_result_boundary: Smb1ResultBoundary,
    baseline_finish_variant: Option<Smb1FinishVariant>,
    candidate_finish_variant: Option<Smb1FinishVariant>,
    baseline_flagpole_glitch_kind: Option<Smb1FlagpoleGlitchKind>,
    candidate_flagpole_glitch_kind: Option<Smb1FlagpoleGlitchKind>,
    baseline_post_contact_outcome: Option<Smb1FlagpolePostContactOutcome>,
    candidate_post_contact_outcome: Option<Smb1FlagpolePostContactOutcome>,
    /// Candidate minus baseline interval at the selected result boundary.
    candidate_minus_baseline_frames: Option<i64>,
    /// Candidate minus baseline rule-adjusted progression interval.
    candidate_minus_baseline_rule_adjusted_frames: Option<i64>,
    /// Candidate minus baseline effective frame-rule slot.
    candidate_minus_baseline_rule_slots: Option<i64>,
    candidate_minus_baseline_cpu_cycles: Option<i64>,
    candidate_minus_baseline_ppu_dots: Option<i64>,
    baseline_input_frames: usize,
    candidate_input_frames: usize,
    full_run_frame_count_close: bool,
    #[serde(flatten)]
    evidence: Smb1ComparisonEvidence,
    comparable: bool,
    complete: bool,
    warning: Option<String>,
}

#[derive(Debug, Serialize)]
struct Smb1CandidateEvaluation {
    /// One-based rank used by the CLI and human-facing report.
    candidate_rank: usize,
    /// Legacy zero-based rank used for stable internal ordering.
    rank: usize,
    score: u64,
    replacement_frames: usize,
    replacement_inputs: Vec<Smb1InputEvidence>,
    branch_progress: Smb1SearchProgress,
    /// Fixed-width internal object state at the retained branch boundary.
    branch_object_evidence: Smb1ObjectEvidence,
    /// Signature used to retain alternate rare interaction topologies.
    branch_hotspot_signature: Smb1HotspotSignature,
    timing: Smb1TimingReport,
    comparison: Smb1SearchComparison,
    comparable: bool,
    candidate_minus_baseline_frames: Option<i64>,
    candidate_minus_baseline_rule_adjusted_frames: Option<i64>,
    clean_reset_timing: Option<Smb1TimingReport>,
    clean_reset_comparison: Option<Smb1SearchComparison>,
    clean_reset_validated: bool,
}

#[derive(Debug, Clone, Serialize)]
struct Smb1InputEvidence {
    /// Zero-based position within the replacement window.
    replacement_index: usize,
    /// Absolute source-input frame replaced by this candidate input.
    absolute_frame: usize,
    /// Raw controller-1 button mask.
    port1: u8,
    /// Raw controller-2 button mask.
    port2: u8,
    /// Stable controller-1 button names for human and AI consumers.
    port1_buttons: Vec<&'static str>,
    /// Stable controller-2 button names for human and AI consumers.
    port2_buttons: Vec<&'static str>,
    /// Whether both ports satisfy the search legality policy.
    legal_under_policy: bool,
}

#[derive(Debug, Serialize)]
struct Smb1SearchReport {
    schema: &'static str,
    schema_version: u32,
    /// Whether search execution committed visible pixels.
    ///
    /// `headless` skips the write-only pixel surface, which leaves every
    /// CPU-visible and PPU-internal value unchanged but blanks the
    /// framebuffer-derived checkpoint fingerprint and AI frame hash.
    video_output: &'static str,
    target_level: Smb1LevelIdentity,
    legality_mode: &'static str,
    result_boundary: Smb1ResultBoundary,
    waypoint: Option<Smb1WaypointProfile>,
    waypoint_sampling_scope: Option<&'static str>,
    waypoint_target_predicate: Option<String>,
    branch_frame: usize,
    depth: usize,
    beam_width: usize,
    diversity_policy: &'static str,
    exploration_slots: usize,
    frame_phase: FramePhaseSummary,
    checkpoint_identity: Smb1CheckpointIdentity,
    baseline_branch_progress: Smb1SearchProgress,
    candidate_branch_progress: Smb1SearchProgress,
    candidate_score: u64,
    /// One-based rank requested by the operator, if any.
    requested_candidate_rank: Option<usize>,
    /// One-based rank of the selected retained candidate.
    selected_candidate_rank: usize,
    /// Legacy zero-based selected rank retained for compatibility.
    selected_rank: usize,
    search_stats: SearchStats,
    retained_candidates: Vec<Smb1CandidateEvaluation>,
    checkpoint_candidate_timing: Smb1TimingReport,
    checkpoint_comparison: Smb1SearchComparison,
    baseline_timing: Smb1TimingReport,
    candidate_timing: Smb1TimingReport,
    comparison: Smb1SearchComparison,
    clean_reset_attempted: bool,
    clean_reset_validated: bool,
    independent_clean_reset_course_transition_status: &'static str,
    full_replay: Option<ReplayRunReport>,
    promotion_reason: &'static str,
    candidate_replay_path: Option<String>,
    record_candidate: bool,
    record_reason: String,
}

#[derive(Debug, Serialize)]
struct Smb1WaypointSearchReport {
    schema: &'static str,
    schema_version: u32,
    search_scope: &'static str,
    acceptance_status: &'static str,
    video_output: &'static str,
    rom_sha256: String,
    baseline_source_sha256: String,
    legality_mode: String,
    target_level: Smb1LevelIdentity,
    waypoint: Option<Smb1WaypointProfile>,
    branch_frame: usize,
    depth: usize,
    beam_width: usize,
    exploration_slots: usize,
    frame_phase: FramePhaseSummary,
    checkpoint_identity: Smb1CheckpointIdentity,
    baseline_branch_progress: Smb1SearchProgress,
    candidate_branch_progress: Smb1SearchProgress,
    candidate_score: u64,
    waypoint_match_scope: &'static str,
    /// Number of instruction-level waypoint observations on the selected route.
    waypoint_hits: u64,
    waypoint_hit: Option<Smb1WaypointHit>,
    /// Number of retained final candidates with at least one waypoint hit.
    retained_waypoint_candidates: usize,
    /// Maximum waypoint-hit count on any retained final candidate.
    max_retained_waypoint_hits: u64,
    /// First waypoint hit among retained candidates in rank order.
    first_retained_waypoint_hit: Option<Smb1WaypointHit>,
    /// Whether any retained final candidate reached the waypoint, even if the
    /// selected candidate rank is a fallback without a hit.
    search_waypoint_reached: bool,
    /// Whether the selected candidate reached the waypoint.
    waypoint_reached: bool,
    selected_candidate_rank: usize,
    search_stats: SearchStats,
    candidate_source_sha256: String,
    candidate_replay_path: Option<String>,
}

struct Smb1SearchContext {
    rom_sha256: [u8; 32],
    options: Smb1SearchOptions,
    loaded: search_harness::LoadedMovie,
    config: SearchConfig,
    objective: Smb1SearchObjective,
    reference_states: Vec<Smb1FrameState>,
    checkpoint_identity: Smb1CheckpointIdentity,
    result: search_harness::BaselineSearchResult,
}

struct Smb1WaypointSearchRun {
    rom_sha256: [u8; 32],
    options: Smb1SearchOptions,
    loaded: search_harness::LoadedMovie,
    checkpoint: nes_core::NesMachine,
    config: SearchConfig,
    objective: Smb1SearchObjective,
    waypoint: Smb1WaypointProfile,
    reference_states: Vec<Smb1FrameState>,
    result: search_harness::AceSearchResult,
}

const MAX_SMB1_STATE_SYNC_DEPTH: usize = 64;
const MAX_SMB1_STATE_SYNC_BEAM: usize = 4_096;
const INELIGIBLE_SMB1_STATE_SYNC_SCORE_BASE: u64 = u64::MAX / 2;

#[derive(Debug, Clone, Copy)]
struct Smb1StateSyncOptions {
    branch_frame: usize,
    repair_frame: usize,
    sync_frame: usize,
    beam_width: usize,
    exploration_slots: usize,
    frame_driver: FrameDriverConfig,
    headless_video: bool,
}

struct Smb1StateSyncRun {
    reference_window: Vec<FrameInput>,
    legal_floor: Vec<FrameInput>,
    references: Vec<nes_core::NesMachine>,
    result: SearchResult,
}

struct Smb1StateSyncEvaluation {
    selected_frame: usize,
    selected_progress: Smb1StateSyncProgress,
    independently_replayed_exact_match: Smb1StateSyncMatch,
    candidate_prefix_legal_through_selected_frame: Smb1StateSyncMatch,
    candidate_full_replay_legal: Smb1StateSyncMatch,
    accepted: bool,
    remaining_violations: Vec<Smb1StateSyncViolation>,
    next_unresolved_violation_frame: Option<usize>,
    candidate_source_sha256: Option<String>,
    candidate_replay_path: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct Smb1StateSyncViolation {
    frame: usize,
    port: u8,
    buttons: u8,
}

#[derive(Debug, Serialize)]
struct Smb1StateSyncRamDifference {
    address: u16,
    address_hex: String,
    candidate: u8,
    reference: u8,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct Smb1StateSyncControllerSnapshot {
    port1_buttons: u8,
    port1_shift: u8,
    port2_buttons: u8,
    port2_shift: u8,
    strobe: bool,
    pending_strobe_value: u8,
    pending_strobe_delay: u8,
}

#[derive(Debug, Serialize)]
struct Smb1StateSyncReport {
    schema: &'static str,
    schema_version: u32,
    search_scope: &'static str,
    acceptance_status: &'static str,
    reference_input_category: &'static str,
    replacement_legality_mode: &'static str,
    exact_match_contract: &'static str,
    video_output: &'static str,
    rom_sha256: String,
    reference_source_sha256: String,
    initial_state_provenance: Smb1InitialStateProvenance,
    source_ram_init_option: Option<i64>,
    source_ram_init_seed: Option<i64>,
    reference_input_frames: usize,
    source_violations: Vec<Smb1StateSyncViolation>,
    branch_frame: usize,
    repair_frame: usize,
    sync_frame_limit: usize,
    search_depth: usize,
    beam_width: usize,
    exploration_slots: usize,
    frame_phase: FramePhaseSummary,
    reference_window_inputs: Vec<Smb1InputEvidence>,
    legal_floor_inputs: Vec<Smb1InputEvidence>,
    replacement_inputs: Vec<Smb1InputEvidence>,
    selected_frame: usize,
    rejoin_frame: Option<usize>,
    selected_progress: Smb1StateSyncProgress,
    selected_cpu_ram_differences: Vec<Smb1StateSyncRamDifference>,
    selected_candidate_controller: Smb1StateSyncControllerSnapshot,
    selected_reference_controller: Smb1StateSyncControllerSnapshot,
    independently_replayed_exact_match: bool,
    candidate_prefix_legal_through_selected_frame: bool,
    candidate_full_replay_legal: bool,
    remaining_violations: Vec<Smb1StateSyncViolation>,
    next_unresolved_violation_frame: Option<usize>,
    search_stats: SearchStats,
    candidate_source_sha256: Option<String>,
    candidate_replay_path: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct RetainedWaypointSummary {
    candidate_count: usize,
    max_hits: u64,
    first_hit: Option<Smb1WaypointHit>,
}

struct Smb1SearchRun {
    report: Smb1SearchReport,
    output: Option<String>,
    ai_output: Option<String>,
}

struct Smb1FinishOptions {
    output: Option<String>,
    ai_output: Option<String>,
    requested_candidate_rank: Option<usize>,
}

struct Smb1CleanResetValidation {
    candidate_timing: Smb1TimingReport,
    comparison: Smb1SearchComparison,
    full_replay: ReplayRunReport,
    record_candidate: bool,
    record_reason: String,
}

#[derive(Debug, Clone, Serialize)]
struct AceSearchInputReport {
    replacement_index: usize,
    absolute_frame: usize,
    port1: u8,
    port2: u8,
    legal_under_policy: bool,
}

/// Static provenance for one candidate selected from the target ROM's
/// `nes-ace-candidates` manifest. This is not runtime attribution: multiple
/// static candidates may intentionally share one raw target address.
#[derive(Debug, Clone, Serialize)]
struct AceSearchTargetProvenance {
    candidate_id: String,
    call_address: u16,
    helper_address: u16,
    table_address: u16,
    physical_prg_offset: Option<usize>,
    table_index: usize,
    raw_target: u16,
    target_region: String,
    target_kind: String,
    status: String,
}

#[derive(Debug, Clone, Deserialize)]
struct AceCandidateManifestEntry {
    candidate_id: String,
    call_address: u16,
    helper_address: u16,
    table_address: u16,
    #[serde(default)]
    physical_prg_offset: Option<usize>,
    table_index: usize,
    raw_target: u16,
    target_region: String,
    target_kind: String,
    status: String,
}

impl From<&AceCandidateManifestEntry> for AceSearchTargetProvenance {
    fn from(candidate: &AceCandidateManifestEntry) -> Self {
        Self {
            candidate_id: candidate.candidate_id.clone(),
            call_address: candidate.call_address,
            helper_address: candidate.helper_address,
            table_address: candidate.table_address,
            physical_prg_offset: candidate.physical_prg_offset,
            table_index: candidate.table_index,
            raw_target: candidate.raw_target,
            target_region: candidate.target_region.clone(),
            target_kind: candidate.target_kind.clone(),
            status: candidate.status.clone(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct AceCandidateManifestTarget {
    rom_sha256: String,
}

#[derive(Debug, Deserialize)]
struct AceCandidateManifestFile {
    schema: String,
    schema_version: u32,
    target: AceCandidateManifestTarget,
    candidates: Vec<AceCandidateManifestEntry>,
}

#[derive(Debug, Clone, Serialize)]
struct AceSearchCandidateReport {
    candidate_rank: usize,
    score: u64,
    replacement_frames: usize,
    replacement_inputs: Vec<AceSearchInputReport>,
    evidence: AceSearchEvidence,
    ace_discovery_status: &'static str,
    oper_mode_task_write_status: &'static str,
}

#[derive(Debug, Clone, Serialize)]
struct AceSearchWindowReport {
    /// Absolute replay checkpoint at which this bounded search began.
    branch_frame: usize,
    baseline_replacement_frames: usize,
    selected_candidate_rank: usize,
    selected_score: u64,
    selected_evidence: AceSearchEvidence,
    selected_ace_discovery_status: &'static str,
    selected_oper_mode_task_write_status: &'static str,
    search_stats: SearchStats,
    retained_candidates: Vec<AceSearchCandidateReport>,
    retained_candidates_omitted: usize,
    /// Baseline dispatch identity that caused this window to be selected.
    /// Ordinary checkpoint scans leave this field absent.
    anchor: Option<AceSearchDispatchAnchor>,
}

#[derive(Debug, Clone, Serialize)]
struct AceSearchDispatchAnchor {
    /// Stable ordinal in the selected anchor schedule.
    anchor_id: usize,
    /// Baseline input frame containing the completed dispatch.
    anchor_frame: usize,
    /// Checkpoint immediately before the bounded horizon.
    branch_frame: usize,
    /// Number of replay input frames searched, including the anchor frame.
    horizon_frames: usize,
    /// Static manifest candidate nearest to the baseline selector.
    candidate_id: String,
    /// Static target index used to calculate the baseline margin.
    target_index: usize,
    /// Raw target associated with the selected candidate.
    raw_target: u16,
    /// Baseline distance from the selected table index to the candidate index.
    baseline_selector_distance: u8,
    /// Full dynamic dispatch and level-context evidence at the anchor.
    dispatch: AceSearchDispatchAnchorEvent,
}

#[derive(Debug, Clone, Serialize)]
struct AceSearchAnchorSearchReport {
    /// Maximum number of preceding frames included in an anchor horizon.
    lookback_frames: usize,
    /// Maximum number of selected anchor windows.
    anchor_limit: usize,
    /// Site-matching events observed in the requested inclusive frame range.
    anchor_events_observed: usize,
    /// Raw matching dispatches omitted by baseline identity deduplication or
    /// the fixed-capacity index bound.
    anchor_index_omitted_events: u64,
    /// Retained unique dispatch events after identity deduplication and
    /// bounded retention.
    anchor_index_events_retained: usize,
    /// Distinct events omitted only because an exact dispatch identity was
    /// already represented. This is safe deduplication, not capacity loss.
    anchor_index_duplicate_events_omitted: u64,
    /// Distinct events dropped because the bounded index had no available
    /// representative slot.
    anchor_index_capacity_events_dropped: u64,
    /// Distinct retained events evicted to make room for another bucket.
    anchor_index_capacity_events_evicted: u64,
    /// Whether the index retained every distinct dispatch identity it could
    /// observe; repeated identical events do not make this false.
    anchor_index_capacity_truncated: bool,
    /// Machine-readable interpretation of the bounded index itself.
    anchor_index_coverage_status: &'static str,
    /// Whether the full-replay dispatch index was reused from disk.
    anchor_index_cache_status: &'static str,
    /// Whether an in-progress dispatch-index checkpoint was disabled, reused,
    /// written, stale, or made unnecessary by a complete cache hit.
    anchor_index_checkpoint_status: &'static str,
    /// Maximum input-frame distance between durable checkpoint writes.
    anchor_index_checkpoint_interval: usize,
    /// Machine-readable interpretation of the selected anchor schedule. This
    /// is updated after branch-budget accounting completes.
    anchor_schedule_coverage_status: &'static str,
    /// Distinct course identities represented by the bounded dispatch index.
    anchor_index_course_identities_retained: usize,
    /// Distinct course/site/selector-kind buckets represented by the bounded
    /// dispatch index.
    anchor_index_site_buckets_retained: usize,
    /// Distinct course/site/candidate anchors retained for search.
    anchors_selected: usize,
    /// Distinct anchors omitted by the explicit schedule cap.
    anchors_omitted: usize,
    /// How the bounded schedule chooses among repeated baseline dispatches.
    selection_policy: &'static str,
    /// Maximum child branches allowed across anchored windows.
    branch_budget: usize,
    /// Conservative generated-child estimate for one full-depth anchor.
    estimated_branches_per_anchor: usize,
    /// Anchors actually searched after applying the branch budget.
    anchors_searched: usize,
    /// Scheduled anchors left for an explicit higher-budget follow-up.
    anchors_skipped_by_budget: usize,
    /// Canonical `(world, level)` coverage sampled independently of dispatch
    /// identity retention.
    level_coverage: AceSearchLevelCoverageReport,
}

#[derive(Debug, Clone, Serialize)]
struct AceSearchLevelCoverageReport {
    /// Whether the full replay was sampled for canonical level coverage.
    coverage_measured: bool,
    /// Explicit caller policy for this search.
    policy: &'static str,
    /// Primary all-level or diagnostic classification.
    route_class: &'static str,
    /// Number of canonical `(world, level)` pairs observed.
    observed_level_count: usize,
    /// Number of canonical levels required for a complete SMB1 run.
    required_level_count: usize,
    /// Whether all 32 canonical levels were observed.
    full_32_level_route: bool,
    /// Human-readable one-based labels, for example `W8-4`.
    observed_levels: Vec<String>,
    /// Human-readable labels absent from measured coverage.
    missing_levels: Vec<String>,
}

struct AceSearchScanResult {
    best_window: AceSearchWindowReport,
    best_window_index: usize,
    windows: Vec<AceSearchWindowReport>,
    scan_search_stats: SearchStats,
    scan_expanded: usize,
    candidate_replay_path: Option<String>,
    search_scope: &'static str,
    anchor_search: Option<AceSearchAnchorSearchReport>,
}

#[derive(Debug, Serialize)]
struct AceSearchReport {
    schema: &'static str,
    schema_version: u32,
    rom_sha256: String,
    source_sha256: String,
    movie_format: &'static str,
    legality_mode: &'static str,
    frame_phase: FramePhaseSummary,
    /// Best checkpoint selected from the bounded scan; for a single-window
    /// invocation this is the requested branch frame.
    branch_frame: usize,
    /// Inclusive end of the requested checkpoint scan.
    branch_end_frame: usize,
    /// Checkpoint stride used by the bounded scan.
    branch_stride: usize,
    /// Whether this report covers one checkpoint or a bounded scan.
    search_scope: &'static str,
    /// Number of checkpoint searches represented below.
    window_count: usize,
    /// Zero-based index of the best checkpoint in `windows`.
    best_window_index: usize,
    /// Per-checkpoint evidence, retained without instruction or pixel logs.
    windows: Vec<AceSearchWindowReport>,
    /// Optional baseline-dispatch schedule used by horizon search.
    anchor_search: Option<AceSearchAnchorSearchReport>,
    /// Whether the selected result has a complete anchor schedule, or which
    /// bounded input coverage was truncated. This is the primary AI-facing
    /// guard against treating a sampled negative as a broad negative.
    coverage_status: &'static str,
    /// Scope of the selected discovery result, explicitly distinguishing a
    /// bounded negative from a positive observation.
    search_result_scope: &'static str,
    /// Total child expansion/pruning accounting across every checkpoint.
    scan_search_stats: SearchStats,
    /// Total child routes simulated across every checkpoint.
    scan_expanded: usize,
    depth: usize,
    beam_width: usize,
    exploration_slots: usize,
    instruction_limit_per_frame: u64,
    candidate_palette_size: usize,
    /// Human-readable addresses corresponding to `target_addresses`.
    candidate_target_map: Vec<String>,
    /// Numeric raw CPU targets selected for this diagnostic search.
    target_addresses: Vec<u16>,
    /// Whether the default known leads or one or more explicit manifest targets were used.
    target_selection: &'static str,
    /// SHA-256 of the static candidate manifest when one supplied the targets.
    target_manifest_sha256: Option<String>,
    /// Static candidate identity for the selected raw target addresses.
    target_candidates: Vec<AceSearchTargetProvenance>,
    /// Runtime hits are exact raw-PC matches; static candidates sharing an
    /// address are not silently attributed to one caller/table site.
    target_hit_attribution: &'static str,
    rarity_policy: &'static str,
    discovery_frequency_status: &'static str,
    baseline_replacement_frames: usize,
    selected_candidate_rank: usize,
    selected_score: u64,
    selected_evidence: AceSearchEvidence,
    selected_ace_discovery_status: &'static str,
    selected_oper_mode_task_write_status: &'static str,
    search_stats: SearchStats,
    retained_candidates: Vec<AceSearchCandidateReport>,
    retained_candidates_omitted: usize,
    speedrun_route_status: &'static str,
    applicability: &'static str,
    promotion: &'static str,
    candidate_replay_path: Option<String>,
}

struct Smb1PromotionResult {
    candidate_timing: Smb1TimingReport,
    comparison: Smb1SearchComparison,
    clean_reset_timing: Option<Smb1TimingReport>,
    clean_reset_comparison: Option<Smb1SearchComparison>,
    clean_reset_attempted: bool,
    clean_reset_validated: bool,
    full_replay: Option<ReplayRunReport>,
    promotion_reason: &'static str,
    record_candidate: bool,
    record_reason: String,
}

struct Smb1SearchReportParts {
    baseline_branch_progress: Smb1SearchProgress,
    candidate_branch_progress: Smb1SearchProgress,
    candidate_score: u64,
    selected_rank: usize,
    retained_candidates: Vec<Smb1CandidateEvaluation>,
    checkpoint_candidate_timing: Smb1TimingReport,
    checkpoint_comparison: Smb1SearchComparison,
    baseline_timing: Smb1TimingReport,
    promotion: Smb1PromotionResult,
    requested_candidate_rank: Option<usize>,
    candidate_replay_path: Option<String>,
}

#[derive(Debug, Serialize)]
struct Smb1SweepReport {
    schema: &'static str,
    schema_version: u32,
    /// Whether search execution committed visible pixels.
    video_output: &'static str,
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    waypoint: Option<Smb1WaypointProfile>,
    start_frame: usize,
    end_frame: usize,
    stride: usize,
    window_policy: Smb1WindowPolicy,
    min_window_separation: usize,
    depth: usize,
    beam_width: usize,
    diversity_policy: &'static str,
    exploration_slots: usize,
    frame_phase: FramePhaseSummary,
    max_windows: usize,
    /// Optional local endpoint bound used for fast interaction probing. When
    /// set, candidates are intentionally not full timing results.
    probe_end_frame: Option<usize>,
    checkpoint_strategy: &'static str,
    checkpoint_materializations: usize,
    checkpoint_reuse_count: usize,
    checkpoint_advanced_frames: usize,
    scheduler_trace_frames: usize,
    scheduler_coverage_phases: Vec<u8>,
    scheduled_windows: Vec<Smb1ScheduledWindow>,
    baseline_timing: Smb1TimingReport,
    windows: Vec<Smb1SearchReport>,
    best_record_window: Option<usize>,
    record_candidate: bool,
}

#[derive(Debug, Clone, Copy)]
enum Smb1FrontierRoutePolicy {
    Balanced,
    TargetFinishFirst,
}

impl Smb1FrontierRoutePolicy {
    fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::TargetFinishFirst => "target-finish-first",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Smb1FrontierOptions {
    start_frame: usize,
    end_frame: usize,
    stride: usize,
    window_policy: Smb1WindowPolicy,
    min_window_separation: usize,
    depth: usize,
    beam_width: usize,
    exploration_slots: usize,
    route_slots: usize,
    route_fanout: usize,
    max_windows: usize,
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    waypoint: Option<Smb1WaypointProfile>,
    mode: LegalityMode,
    route_policy: Smb1FrontierRoutePolicy,
    frame_driver: FrameDriverConfig,
    export_route_id: Option<usize>,
    /// Search execution skips the write-only visible-pixel surface.
    headless_video: bool,
}

#[derive(Debug, Clone)]
struct Smb1FrontierRoute {
    route_id: usize,
    parent_route_id: Option<usize>,
    parent_candidate_rank: usize,
    replay: nes_core::Replay,
    source_sha256: [u8; 32],
    checkpoint_timing: Smb1TimingReport,
    checkpoint_delta: Option<i64>,
    checkpoint_comparable: bool,
    checkpoint_score: u64,
    checkpoint_variant: Option<Smb1FinishVariant>,
    checkpoint_hotspot_signature: Smb1HotspotSignature,
    /// Exact emulator state at `execution_checkpoint_frame`, or `None` until
    /// the child is attached to a retained parent checkpoint.
    execution_checkpoint: Option<nes_core::NesMachine>,
    /// Absolute PPU frame represented by `execution_checkpoint`.
    execution_checkpoint_frame: usize,
    /// Identity captured when the checkpoint was created or advanced.
    execution_checkpoint_identity: Option<Smb1CheckpointIdentity>,
}

#[derive(Debug, Serialize)]
struct Smb1FrontierTransitionReport {
    route_id: usize,
    parent_route_id: usize,
    parent_candidate_rank: usize,
    branch_frame: usize,
    replacement_frames: usize,
    source_sha256: String,
    replacement_inputs: Vec<Smb1InputEvidence>,
    checkpoint_score: u64,
    checkpoint_timing: Smb1TimingReport,
    checkpoint_comparison: Smb1SearchComparison,
    /// Internal object evidence at the route's branch checkpoint.
    hotspot_object_evidence: Smb1ObjectEvidence,
    /// Fixed-width signature used for rare-route retention.
    hotspot_signature: Option<Smb1HotspotSignature>,
}

#[derive(Debug, Serialize)]
struct Smb1FrontierWindowReport {
    scheduled_window: Smb1ScheduledWindow,
    branch_frame: usize,
    route_count_before: usize,
    routes_expanded: usize,
    route_count_after: usize,
    search_stats: SearchStats,
    transitions: Vec<Smb1FrontierTransitionReport>,
}

#[derive(Debug, Serialize)]
struct Smb1FrontierFinalRouteReport {
    route_id: usize,
    parent_route_id: Option<usize>,
    parent_candidate_rank: usize,
    input_frames: usize,
    source_sha256: String,
    checkpoint_score: u64,
    checkpoint_variant: Option<Smb1FinishVariant>,
    checkpoint_timing: Smb1TimingReport,
    clean_reset_timing: Smb1TimingReport,
    clean_reset_comparison: Smb1SearchComparison,
    record_candidate: bool,
    record_reason: String,
}

#[derive(Debug, Serialize)]
struct Smb1FrontierReport {
    schema: &'static str,
    schema_version: u32,
    /// Whether search execution committed visible pixels.
    video_output: &'static str,
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    waypoint: Option<Smb1WaypointProfile>,
    start_frame: usize,
    end_frame: usize,
    stride: usize,
    window_policy: Smb1WindowPolicy,
    min_window_separation: usize,
    depth: usize,
    beam_width: usize,
    diversity_policy: &'static str,
    exploration_slots: usize,
    frame_phase: FramePhaseSummary,
    route_slots: usize,
    route_fanout: usize,
    max_windows: usize,
    route_policy: &'static str,
    target_finish_variant: Option<Smb1FinishVariant>,
    checkpoint_strategy: &'static str,
    checkpoint_materializations: usize,
    checkpoint_reuse_count: usize,
    checkpoint_advanced_frames: usize,
    scheduler_trace_frames: usize,
    scheduler_coverage_phases: Vec<u8>,
    scheduled_windows: Vec<Smb1ScheduledWindow>,
    baseline_timing: Smb1TimingReport,
    windows: Vec<Smb1FrontierWindowReport>,
    final_routes: Vec<Smb1FrontierFinalRouteReport>,
    best_record_route: Option<usize>,
    selected_route: Option<usize>,
    export_route_id: Option<usize>,
    record_candidate: bool,
}

struct Smb1FrontierWindowRun {
    routes: Vec<Smb1FrontierRoute>,
    windows: Vec<Smb1FrontierWindowReport>,
    checkpoint_materializations: usize,
    checkpoint_reuse_count: usize,
    checkpoint_advanced_frames: usize,
    scheduler_trace_frames: usize,
    scheduler_coverage_phases: Vec<u8>,
    scheduled_windows: Vec<Smb1ScheduledWindow>,
}

const SMB1_PROMOTION_VALIDATED_PROMOTED: &str = "validated_promoted";
const SMB1_PROMOTION_VALIDATED_REJECTED: &str = "validated_rejected";
const SMB1_PROMOTION_VALIDATED_SUB_RULE_ONLY: &str = "validated_sub_rule_only";
const SMB1_PROMOTION_SKIPPED_DELTA_NON_NEGATIVE: &str = "skipped_delta_non_negative";
const SMB1_PROMOTION_SKIPPED_SUB_RULE_ONLY: &str = "skipped_sub_rule_only";
const SMB1_PROMOTION_SKIPPED_NOT_COMPARABLE: &str = "skipped_not_comparable";
const SMB1_PROMOTION_SKIPPED_ENDPOINT_NOT_REACHED: &str = "skipped_endpoint_not_reached";
const SMB1_PROMOTION_SKIPPED_EVALUATION_BOUND: &str = "skipped_evaluation_bound";
const SMB1_SWEEP_CHECKPOINT_STRATEGY: &str = "incremental-baseline-cursor";
const SMB1_FRONTIER_CHECKPOINT_STRATEGY: &str = "incremental-route-checkpoints";
const SMB1_DIVERSITY_POLICY_DISABLED: &str = "disabled";
const SMB1_DIVERSITY_POLICY_COARSE_STATE: &str = "smb1-coarse-state+hotspot-signature";

const MAX_SMB1_SWEEP_WINDOWS: usize = 64;
const MAX_SMB1_ROUTE_SLOTS: usize = 8;
const MAX_SMB1_CATALOG_BASELINE_WORKERS: usize = 8;
const SMB1_INSTRUCTION_LIMIT_PER_FRAME: u64 = 2_000_000;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprint!("{HELP}");
        return ExitCode::FAILURE;
    }
    if matches!(args[1].as_str(), "help" | "--help" | "-h") {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    if let Err(error) = apply_worker_option(&args) {
        return report_error(&error);
    }
    if let Err(error) = apply_execution_engine_option(&args) {
        return report_error(&error);
    }
    match args[1].as_str() {
        "replay" => replay_command(&args),
        "ace-replay" => ace_replay_command(&args),
        "lineage-scan-nrom" => lineage_scan_nrom_command(&args),
        "scan-write-surface" => scan_write_surface_command(&args),
        "glitch-scan" => glitch_scan_command(&args),
        "glitch-search" => glitch_search_command(&args),
        "ace-search-nrom" => ace_search_nrom_command(&args),
        "import-fm2" => import_fm2_command(&args),
        "inspect-movie" => inspect_movie_command(&args),
        "catalog-smb1" => catalog_smb1_command(&args),
        "measure-smb1" => measure_smb1_command(&args),
        "compare-smb1" => compare_smb1_command(&args),
        "measure-smb1-run" => measure_smb1_run_command(&args),
        "compare-smb1-run" => compare_smb1_run_command(&args),
        "compare-smb1-trace" => compare_smb1_trace_command(&args),
        "trace-smb1" => trace_smb1_command(&args),
        "trace-smb1-lineage" => trace_smb1_lineage_command(&args),
        "capture-smb1-video" => capture_smb1_video_command(&args),
        "branch" => branch_command(&args),
        "search" => search_command(&args),
        "search-smb1" => search_smb1_command(&args),
        "search-smb1-waypoint" => search_smb1_waypoint_command(&args),
        "sync-smb1-state" => sync_smb1_state_command(&args),
        "sweep-smb1" => sweep_smb1_command(&args),
        "frontier-smb1" => frontier_smb1_command(&args),
        "smb1-route-map" => smb1_route_map_command(&args),
        "pathfind-smb1" => pathfind_smb1_command(&args),
        "smb1-scenarios" => smb1_scenarios_command(&args),
        "smb1-pace" => smb1_pace_command(&args),
        unknown => {
            eprintln!("Unknown command: {unknown}");
            ExitCode::FAILURE
        }
    }
}

/// Apply an explicit `--workers N` bound to every parallel search stage.
///
/// The worker count only changes how much of the independent work runs at
/// once. Every stage merges its results in the sequential order, so reports
/// are identical for any accepted value.
fn apply_worker_option(args: &[String]) -> Result<(), String> {
    let environment = env::var(search_harness::parallel::WORKERS_ENV).ok();
    if let Some(workers) = parse_worker_option(args, environment.as_deref())? {
        search_harness::parallel::set_worker_limit(workers);
    }
    Ok(())
}

/// Select the engine used by every initial CLI machine and its worker clones.
fn apply_execution_engine_option(args: &[String]) -> Result<(), String> {
    let engine = parse_execution_engine_option(args)?;
    CLI_EXECUTION_ENGINE.store(u8::from(engine == ExecutionEngine::Jit), Ordering::Relaxed);
    Ok(())
}

fn parse_execution_engine_option(args: &[String]) -> Result<ExecutionEngine, String> {
    let mut requested = None;
    let mut index = 0;
    while index < args.len() {
        let argument = &args[index];
        let value = if argument == "--engine" {
            index += 1;
            Some(
                args.get(index)
                    .ok_or_else(|| "--engine requires interpreter or jit".to_string())?
                    .as_str(),
            )
        } else {
            argument.strip_prefix("--engine=")
        };
        if let Some(value) = value {
            if requested.is_some() {
                return Err("--engine may only be specified once".to_string());
            }
            requested = Some(match value {
                "interpreter" => ExecutionEngine::Interpreter,
                "jit" => ExecutionEngine::Jit,
                _ => return Err("--engine must be interpreter or jit".to_string()),
            });
        }
        index += 1;
    }

    let engine =
        requested.unwrap_or_else(|| default_execution_engine(args.get(1).map(String::as_str)));
    engine
        .ensure_available()
        .map_err(|error| error.to_string())?;
    Ok(engine)
}

/// The commands this binary dispatches, as the usage line prints them.
///
/// A constant rather than a literal in the message so other code can be held
/// to it — see the engine-default test, which uses it to catch a command name
/// that has been renamed out from under [`JIT_BY_DEFAULT`].
const HELP: &str = "\
Usage: search-harness <command> [arguments]

Run a command without arguments to see what it takes.

Any game
  replay               play a movie and print the hash of the last picture
  inspect-movie        check a movie against a ROM and describe it
  import-fm2           convert an FM2 movie to .nesreplay
  search               search for input from power-on that reaches a memory value
  branch               the same, starting partway through a movie

Super Mario Bros. (needs your own ROM)
  catalog-smb1         describe the levels found in the ROM
  smb1-route-map       show how the levels connect
  measure-smb1         time one level of a movie
  measure-smb1-run     time every level of a movie
  compare-smb1         compare the times of two movies on one level
  compare-smb1-run     compare the times of two whole movies
  compare-smb1-trace   compare game state along two movies
  trace-smb1           write game state for every frame
  capture-smb1-video   write chosen frames as pictures
  search-smb1          search for faster input within a level
  search-smb1-waypoint search towards a chosen position
  sync-smb1-state      search for input that rejoins a movie
  sweep-smb1           search several places in a movie
  frontier-smb1        search several routes side by side
  pathfind-smb1        find a route through the game without a movie
  smb1-scenarios       run the pathfinder's regression scenarios
  smb1-pace            report how fast a route progresses

Arbitrary code execution research
  ace-replay, ace-search-nrom, scan-write-surface,
  glitch-scan, glitch-search,
  lineage-scan-nrom, trace-smb1-lineage

Common options
  --json <file>             write a report (branch and the search commands)
  --workers <count>         worker threads; results do not depend on it
  --engine interpreter|jit  CPU engine; jit needs a build with --features jit
";

/// Commands whose default engine is the jit.
///
/// Deliberately a list rather than everything. These are the SMB1 searches,
/// which are where the frames are spent and where the jit was measured; every
/// other command keeps the interpreter unless asked otherwise.
///
/// The exclusion matters most for `replay` and `measure-smb1-run`, which are
/// how an emitted route is *independently verified*. Verifying a route on the
/// same engine that produced it would remove the independence that makes the
/// check worth running, and a route the search found under the jit should be
/// confirmed by the reference implementation.
const JIT_BY_DEFAULT: [&str; 2] = ["pathfind-smb1", "smb1-scenarios"];

/// The engine used when the command line does not name one.
///
/// The jit for the search commands where it is compiled in, because it is much
/// faster and, on the work the search actually does, produces the same result:
/// identical simulated frame counts across the scenario suite, and a
/// byte-identical emitted route from a power-on search under either engine.
/// That is evidence over the trajectories measured rather than a proof of
/// equivalence everywhere, and it is why this is scoped to the commands the
/// evidence covers.
///
/// Either engine can change, so re-measure rather than assume it still holds.
///
/// The interpreter is the default everywhere else, the fallback where the
/// feature is not compiled in, and always selectable with
/// `--engine interpreter`. It is the reference implementation and the jit is
/// checked against it; a disagreement between them is a bug in the jit, and
/// keeping the two one flag apart is what makes that checkable.
fn default_execution_engine(command: Option<&str>) -> ExecutionEngine {
    let searches = command.is_some_and(|name| JIT_BY_DEFAULT.contains(&name));
    if searches && ExecutionEngine::Jit.ensure_available().is_ok() {
        ExecutionEngine::Jit
    } else {
        ExecutionEngine::Interpreter
    }
}

/// Resolve an explicit worker count from the command line or the environment.
///
/// Both surfaces are fail-closed: a present but missing, non-numeric, or
/// out-of-range value is rejected before any emulation work rather than
/// silently falling back to the detected host parallelism. The command line
/// takes precedence over the environment.
fn parse_worker_option(
    args: &[String],
    environment: Option<&str>,
) -> Result<Option<usize>, String> {
    let requested = if args.iter().any(|argument| argument == "--workers")
        || args
            .iter()
            .any(|argument| argument.starts_with("--workers="))
    {
        Some((
            "Worker count",
            option_value(args, "--workers")
                .ok_or_else(|| "Worker count is missing after --workers".to_string())?,
        ))
    } else {
        environment.map(|value| {
            (
                search_harness::parallel::WORKERS_ENV,
                value.trim().to_string(),
            )
        })
    };
    let Some((source, value)) = requested else {
        return Ok(None);
    };
    let workers = value
        .parse::<usize>()
        .map_err(|error| format!("{source} is invalid: {error}"))?;
    if workers == 0 || workers > search_harness::parallel::MAX_WORKERS {
        return Err(format!(
            "{source} must be from 1 to {}",
            search_harness::parallel::MAX_WORKERS
        ));
    }
    Ok(Some(workers))
}

/// Report whether the caller asked for headless search video.
///
/// Only the SMB1 search commands consult this, and each of them records the
/// resulting mode in its report.
fn headless_video_requested(args: &[String]) -> bool {
    args.iter().any(|argument| argument == "--headless-video")
}

fn ace_replay_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!(
            "Usage: search-harness ace-replay <rom> <replay|fm2|fcm|bk2> [--instruction-limit-per-frame N] [--max-input-frames N] [--json report.json] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let loaded = match load_movie_for_cli(&args[3], &rom_bytes, legality_mode(args)) {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("Movie load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let instruction_limit_per_frame = match parse_trace_u64_option(
        args,
        "--instruction-limit-per-frame",
        SMB1_INSTRUCTION_LIMIT_PER_FRAME,
    ) {
        Ok(limit) => limit,
        Err(error) => return report_error(&error),
    };
    let input_frame_limit = match option_value(args, "--max-input-frames") {
        Some(value) => match value.parse::<usize>() {
            Ok(limit) => Some(limit),
            Err(_) => return report_error("--max-input-frames must be a non-negative integer"),
        },
        None => None,
    };
    let report = match build_ace_replay_report_with_engine(
        &rom_bytes,
        &loaded,
        instruction_limit_per_frame,
        input_frame_limit,
        selected_execution_engine(),
    ) {
        Ok(report) => report,
        Err(error) => return report_error(&format!("ACE replay audit failed: {error}")),
    };
    println!("{}", report.summary());
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("ACE replay JSON write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

/// Enumerate and bound the indirect-store (pointer-write) surface of an NROM ROM.
///
/// Every other closure in this research bounds a control-transfer surface, or a
/// write whose base address is encoded in the opcode. This bounds the writes
/// whose base lives in RAM, which no `base..base+255` argument covers.
fn scan_write_surface_command(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!(
            "Usage: search-harness scan-write-surface <rom> [--write-reach '$lo:$hi'] [--json report.json]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let cartridge = match nes_cartridge::Cartridge::from_bytes(&rom_bytes) {
        Ok(cartridge) => cartridge,
        Err(error) => return report_error(&format!("ROM parse failed: {error}")),
    };
    if !matches!(cartridge.header.mapper, 0 | 1 | 4 | 40) {
        return report_error(&format!(
            "scan-write-surface supports mapper 0 (NROM), mapper 1 (MMC1), mapper 4 (MMC3) and mapper 40 (SMB2j conversion); got {}",
            cartridge.header.mapper
        ));
    }
    let reach_range = match option_value(args, "--write-reach") {
        Some(value) => match parse_write_reach(&value) {
            Ok(range) => Some(range),
            Err(error) => return report_error(&error),
        },
        None => None,
    };
    let rom_sha256 = hex_bytes(&nes_cartridge::sha256::sha256(&rom_bytes));
    if cartridge.header.mapper == 40 {
        return scan_mapper40(&cartridge.prg_rom, &rom_sha256, reach_range, args);
    }
    if cartridge.header.mapper == 1 {
        return scan_mmc1(&cartridge.prg_rom, &rom_sha256, reach_range, args);
    }
    if cartridge.header.mapper == 4 {
        return scan_mmc3(&cartridge.prg_rom, &rom_sha256, reach_range, args);
    }
    let report = match search_harness::write_surface::build_write_surface_report_with_reach(
        &cartridge.prg_rom,
        rom_sha256,
        &[],
        reach_range,
    ) {
        Ok(report) => report,
        Err(error) => return report_error(&format!("write-surface scan failed: {error}")),
    };
    println!(
        "schema={} schema_version={} entries={} decoded={} sta_indirect_y={} sta_indirect_x={} lda_indirect_y={} lda_indirect_x={} producers_found={} escaped={} table_escapes={} undecodable_stops={} discovery_pass_limit={} json={}",
        report.schema,
        report.schema_version,
        report.entry_points.len(),
        report.decoded_instructions,
        report.indirect_y_stores.len(),
        report.indirect_x_stores.len(),
        report.indirect_loads,
        report.indirect_loads_x,
        report.stores_with_producers,
        report.stores_with_escapes,
        report.table_escapes.len(),
        report.undecodable_opcode_stops,
        report.discovery_hit_pass_limit,
        option_value(args, "--json").as_deref().unwrap_or("none"),
    );
    for store in report
        .indirect_y_stores
        .iter()
        .chain(report.indirect_x_stores.iter())
    {
        let low = describe_definitions(&store.low_definitions);
        let high = describe_definitions(&store.high_definitions);
        // "producer-found" is deliberately not "bounded": the provenance walk is
        // a heuristic lead-generator, not a soundness proof. See the module docs
        // for the known gaps.
        let verdict = if store.unresolved_entries.is_empty() {
            "producer-found"
        } else {
            "INHERITED"
        };
        println!(
            "  {}  ptr=${:02X}/${:02X}  low={low}  high={high}  {verdict}",
            store.instruction,
            store.pointer,
            store.pointer.wrapping_add(1)
        );
    }
    print_indirect_read_pointers(&report);
    print_table_escape_candidates(&report);
    print_range_writers(&report);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("write-surface JSON write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

/// Print the candidate table over-reads, most severe first.
fn print_table_escape_candidates(report: &search_harness::write_surface::WriteSurfaceReport) {
    let wrapping: Vec<_> = report
        .table_escapes
        .iter()
        .filter(|escape| escape.wrap == search_harness::write_surface::WrapVerdict::Wraps)
        .collect();
    // An unproven index over a table that can cross $FFFF is neither "wraps"
    // nor "does not"; printing only the two settled sections would drop it.
    let unproven_wrap: Vec<_> = report
        .table_escapes
        .iter()
        .filter(|escape| escape.wrap == search_harness::write_surface::WrapVerdict::Unproven)
        .collect();
    if !unproven_wrap.is_empty() {
        println!("  -- tables that can cross $FFFF whose index is UNPROVEN --");
        for escape in &unproven_wrap {
            println!(
                "  {}  table=${:04X} would wrap at index {} - index unproven, so whether it wraps is unknown",
                escape.instruction,
                escape.table,
                escape.first_wrapping_index.unwrap_or(0)
            );
        }
    }
    if !wrapping.is_empty() {
        println!("  -- reads whose index PROVABLY wraps past $FFFF into RAM --");
        for escape in &wrapping {
            println!(
                "  {}  table=${:04X} wraps at index {} (proven max {})",
                escape.instruction,
                escape.table,
                escape.first_wrapping_index.unwrap_or(0),
                escape.proven_index_max.unwrap_or(0)
            );
        }
    }
    let candidates: Vec<_> = report
        .table_escapes
        .iter()
        .filter(|escape| escape.index_bound_exceeds_table)
        .collect();
    if candidates.is_empty() {
        return;
    }
    println!("  -- CANDIDATE table over-reads: local index bound runs past the table into code --");
    println!("     (intraprocedural bound; a caller may restrict it further)");
    for escape in candidates {
        let max = escape.proven_index_max.unwrap_or(0);
        println!(
            "  {}  table=${:04X} entries<={} (tight={}) proven_index_max={} out_of_table>={}{}",
            escape.instruction,
            escape.table,
            escape.safe_extent,
            escape
                .extent_to_next_named
                .map_or_else(|| "-".to_string(), |extent| extent.to_string()),
            max,
            max + 1 - escape.safe_extent,
            if escape.access == search_harness::write_surface::TableAccess::Write {
                "  *** INDEXED WRITE ***"
            } else if escape.feeds_indirect_pointer {
                "  FEEDS INDIRECT POINTER"
            } else {
                ""
            }
        );
    }
}

/// Parse a `LO:HI` address range, each side hex with an optional `$`.
fn parse_write_reach(value: &str) -> Result<(u16, u16), String> {
    let (low, high) = value
        .split_once(':')
        .ok_or_else(|| format!("--write-reach expects LO:HI, got {value}"))?;
    let parse = |raw: &str| {
        u16::from_str_radix(raw.trim().trim_start_matches('$'), 16)
            .map_err(|error| format!("bad address {raw}: {error}"))
    };
    let (low, high) = (parse(low)?, parse(high)?);
    if low > high {
        return Err(format!(
            "--write-reach low ${low:04X} exceeds high ${high:04X}"
        ));
    }
    Ok((low, high))
}

/// Print every store that can write inside the queried range.
fn print_range_writers(report: &search_harness::write_surface::WriteSurfaceReport) {
    use search_harness::write_surface::ReachBound;
    let Some((low, high)) = report.reach_range else {
        return;
    };
    println!(
        "  -- stores that can write inside ${low:04X}-${high:04X}: {} --",
        report.range_writers.len()
    );
    println!("     (an index the analysis cannot bound is assumed to span 256 bytes)");
    for writer in &report.range_writers {
        let bound = match writer.bound {
            ReachBound::Exact => "exact",
            ReachBound::BoundedIndex => "bounded-index",
            ReachBound::UnprovenIndex => "UNPROVEN-INDEX",
            ReachBound::PointerDerived => "pointer-derived",
        };
        println!(
            "  {}  reaches ${:04X}-${:04X}  {bound}{}",
            writer.instruction,
            writer.reach_low,
            writer.reach_high,
            if writer.via_ram_mirror {
                "  (via RAM mirror)"
            } else {
                ""
            }
        );
    }
}

/// Print the inventory of RAM-held read pointers, grouped by pointer.
///
/// A read through a RAM-held pointer is what a level-data or table pointer
/// route turns on, so the inventory is the starting point for any such route.
fn print_indirect_read_pointers(report: &search_harness::write_surface::WriteSurfaceReport) {
    use std::collections::BTreeMap;
    if report.indirect_load_sites.is_empty() {
        return;
    }
    let mut by_pointer: BTreeMap<u8, (usize, usize)> = BTreeMap::new();
    for site in &report.indirect_load_sites {
        let entry = by_pointer.entry(site.pointer).or_insert((0, 0));
        entry.0 += 1;
        if !site.unresolved_entries.is_empty() {
            entry.1 += 1;
        }
    }
    println!(
        "  -- RAM-held read pointers: {} distinct, {} dereference sites --",
        by_pointer.len(),
        report.indirect_load_sites.len()
    );
    for (pointer, (sites, escaped)) in by_pointer {
        println!(
            "  ${pointer:02X}/${:02X}  {sites:>3} sites  {escaped:>3} with escapes",
            pointer.wrapping_add(1)
        );
    }
}

/// Scan every switchable bank of a mapper 40 image.
///
/// `$C000-$DFFF` is switched by writes to `$E000-$FFFF`, so which bank is live
/// depends on execution history. Rather than guess one, each of the eight is
/// decoded against the fixed banks and the findings are reported per bank.
/// One candidate over-read, identified by its offset in the PRG image.
///
/// A banked mapper shows one physical byte under several CPU addresses and one
/// CPU address over several physical bytes, so the offset is the only stable
/// identity. Aliases are merged by keeping the strongest evidence rather than
/// the first occurrence's.
struct Candidate {
    instruction: String,
    addresses: std::collections::BTreeSet<u16>,
    banks: Vec<u8>,
    /// `None` means at least one alias had no provable bound. Unknown dominates
    /// any finite maximum: collapsing it to zero, or maxing it away against a
    /// bounded alias, would print a definite number the analysis never proved.
    index_max: Option<u16>,
    feeds_pointer: bool,
}

/// One MMC1 write-surface decode with the mapper state that produced it.
///
/// The ordinary write-surface report is mapper-neutral. MMC1 reuses the same
/// CPU window for several physical PRG banks, so retaining the control and
/// bank values beside the report keeps a machine consumer from confusing
/// findings from different configurations.
#[derive(Debug, Serialize)]
struct Mmc1WriteSurfaceReport {
    mapper: u8,
    control: u8,
    prg_mode: u8,
    prg_bank: u8,
    physical_bank_count: usize,
    #[serde(flatten)]
    report: search_harness::write_surface::WriteSurfaceReport,
}

/// Scan an MMC1 image across every PRG mode and physical bank configuration.
///
/// MMC1 exposes either a 32 KiB pair (control PRG mode 0/1) or a 16 KiB
/// fixed/switchable arrangement (mode 2/3). The write-surface analyzer has no
/// runtime serial-register history, so it decodes each distinct configuration
/// and merges findings by physical PRG offset. This keeps the result useful as
/// a mapper-aware lead generator without pretending that every configuration
/// is reachable in one clean-reset trace.
#[allow(clippy::too_many_lines)]
fn scan_mmc1(
    prg_rom: &[u8],
    rom_sha256: &str,
    reach_range: Option<(u16, u16)>,
    args: &[String],
) -> ExitCode {
    use search_harness::write_surface::{build_report_for_image, PrgImage};

    let bank_count = prg_rom.len() / 0x4000;
    println!(
        "mapper 1 (MMC1): {} KiB PRG, {} 16 KiB banks; scanning PRG modes 0-3",
        prg_rom.len() / 1024,
        bank_count,
    );
    let mut reports: Vec<Mmc1WriteSurfaceReport> = Vec::new();
    let mut candidates: std::collections::BTreeMap<usize, Candidate> =
        std::collections::BTreeMap::new();

    for mode in 0..=3u8 {
        let control = mode << 2;
        // In 32 KiB modes, the low bit is ignored and each even bank value
        // names one distinct pair. In 16 KiB modes every bank value can be
        // visible in the switchable window.
        let banks: Vec<u8> = if mode <= 1 {
            (0..bank_count)
                .step_by(2)
                .filter_map(|bank| u8::try_from(bank).ok())
                .collect()
        } else {
            (0..bank_count)
                .filter_map(|bank| u8::try_from(bank).ok())
                .collect()
        };
        for bank in banks {
            let image = match PrgImage::new_mmc1(prg_rom, control, bank) {
                Ok(image) => image,
                Err(error) => return report_error(&format!("MMC1 image failed: {error}")),
            };
            let report =
                match build_report_for_image(&image, rom_sha256.to_string(), &[], reach_range) {
                    Ok(report) => report,
                    Err(error) => {
                        return report_error(&format!(
                            "mode {mode} bank {bank} scan failed: {error}"
                        ))
                    }
                };
            println!(
                "  mode {mode} bank {bank}: decoded={} sta_indirect_y={} sta_indirect_x={} lda_indirect_y={} producers={} escaped={} table_escapes={} range_writers={} undecodable={}",
                report.decoded_instructions,
                report.indirect_y_stores.len(),
                report.indirect_x_stores.len(),
                report.indirect_loads,
                report.stores_with_producers,
                report.stores_with_escapes,
                report.table_escapes.len(),
                report.range_writers.len(),
                report.undecodable_opcode_stops,
            );
            for escape in report
                .table_escapes
                .iter()
                .filter(|escape| escape.index_bound_exceeds_table)
            {
                let Some(offset) = image.physical_offset(escape.pc) else {
                    continue;
                };
                println!(
                    "    CANDIDATE {}  prg+${offset:05X}  entries<={} proven_index_max={}{}",
                    escape.instruction,
                    escape.safe_extent,
                    escape.proven_index_max.unwrap_or(0),
                    if escape.feeds_indirect_pointer {
                        "  FEEDS INDIRECT POINTER"
                    } else {
                        ""
                    }
                );
                let entry = candidates.entry(offset).or_insert_with(|| Candidate {
                    instruction: escape.instruction.clone(),
                    addresses: std::collections::BTreeSet::new(),
                    banks: Vec::new(),
                    index_max: escape.proven_index_max,
                    feeds_pointer: false,
                });
                entry.addresses.insert(escape.pc);
                if !entry.banks.contains(&bank) {
                    entry.banks.push(bank);
                }
                entry.index_max = match (entry.index_max, escape.proven_index_max) {
                    (Some(current), Some(new)) => Some(current.max(new)),
                    _ => None,
                };
                entry.feeds_pointer |= escape.feeds_indirect_pointer;
            }
            reports.push(Mmc1WriteSurfaceReport {
                mapper: 1,
                control,
                prg_mode: mode,
                prg_bank: bank,
                physical_bank_count: bank_count,
                report,
            });
        }
    }

    if reach_range.is_some() {
        for (index, report) in reports.iter().enumerate() {
            if report.report.range_writers.is_empty() {
                continue;
            }
            println!(
                "  -- MMC1 configuration {index} mode {} bank {} writers --",
                report.prg_mode, report.prg_bank
            );
            print_range_writers(&report.report);
        }
    }
    print_banked_candidates(&candidates);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &reports) {
            return report_error(&format!("write-surface JSON write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

/// Print the deduplicated candidates for a banked scan.
fn print_banked_candidates(candidates: &std::collections::BTreeMap<usize, Candidate>) {
    println!(
        "  -- {} distinct candidate(s) by PRG offset --",
        candidates.len()
    );
    for (offset, candidate) in candidates {
        let addresses = candidate
            .addresses
            .iter()
            .map(|address| format!("${address:04X}"))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "    prg+${offset:05X}  {}  at {addresses}  banks {:?}  max={}{}",
            candidate.instruction,
            candidate.banks,
            candidate
                .index_max
                .map_or_else(|| "unproven".to_string(), |max| max.to_string()),
            if candidate.feeds_pointer {
                "  FEEDS INDIRECT POINTER"
            } else {
                ""
            }
        );
    }
}

fn scan_mapper40(
    prg_rom: &[u8],
    rom_sha256: &str,
    reach_range: Option<(u16, u16)>,
    args: &[String],
) -> ExitCode {
    use search_harness::write_surface::{build_report_for_image, PrgImage};
    println!(
        "mapper 40: {} KiB PRG, eight 8 KiB banks; $C000-$DFFF switchable, scanning each",
        prg_rom.len() / 1024
    );
    let mut reports = Vec::new();
    let mut candidates: std::collections::BTreeMap<usize, Candidate> =
        std::collections::BTreeMap::new();
    for bank in 0..8u8 {
        let image = match PrgImage::new_mapper40(prg_rom, bank) {
            Ok(image) => image,
            Err(error) => return report_error(&format!("mapper 40 image failed: {error}")),
        };
        let report = match build_report_for_image(&image, rom_sha256.to_string(), &[], reach_range)
        {
            Ok(report) => report,
            Err(error) => return report_error(&format!("bank {bank} scan failed: {error}")),
        };
        println!(
            "  bank {bank}: decoded={} sta_indirect_y={} sta_indirect_x={} lda_indirect_y={} producers={} escaped={} table_escapes={} undecodable={}",
            report.decoded_instructions,
            report.indirect_y_stores.len(),
            report.indirect_x_stores.len(),
            report.indirect_loads,
            report.stores_with_producers,
            report.stores_with_escapes,
            report.table_escapes.len(),
            report.undecodable_opcode_stops,
        );
        for escape in report
            .table_escapes
            .iter()
            .filter(|escape| escape.index_bound_exceeds_table)
        {
            let offset = image.physical_offset(escape.pc);
            println!(
                "    CANDIDATE {}  prg+{}  entries<={} proven_index_max={}{}",
                escape.instruction,
                offset.map_or_else(|| "?????".to_string(), |offset| format!("${offset:05X}")),
                escape.safe_extent,
                escape.proven_index_max.unwrap_or(0),
                if escape.feeds_indirect_pointer {
                    "  FEEDS INDIRECT POINTER"
                } else {
                    ""
                }
            );
            if let Some(offset) = offset {
                let entry = candidates.entry(offset).or_insert_with(|| Candidate {
                    instruction: escape.instruction.clone(),
                    addresses: std::collections::BTreeSet::new(),
                    banks: Vec::new(),
                    index_max: escape.proven_index_max,
                    feeds_pointer: false,
                });
                entry.addresses.insert(escape.pc);
                entry.banks.push(bank);
                entry.index_max = match (entry.index_max, escape.proven_index_max) {
                    (Some(current), Some(new)) => Some(current.max(new)),
                    _ => None,
                };
                entry.feeds_pointer |= escape.feeds_indirect_pointer;
            }
        }
        reports.push(report);
    }
    // `--write-reach` asks a question about a RAM address, and a banked ROM can
    // answer it differently per bank, so report each bank's writers rather than
    // accepting the flag and silently dropping it.
    if reach_range.is_some() {
        for (bank, report) in reports.iter().enumerate() {
            if report.range_writers.is_empty() {
                continue;
            }
            println!("  -- bank {bank} writers --");
            print_range_writers(report);
        }
    }
    // Distinct code is identified by its offset in the image, not by the CPU
    // address it happens to appear at: mapper 40 shows one bank under two
    // windows and one window over eight banks.
    print_banked_candidates(&candidates);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &reports) {
            return report_error(&format!("write-surface JSON write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

/// Non-exact stores reaching the register window, keyed by PRG offset:
/// instruction text, the configurations that saw it, and how it is bounded.
type Mmc3Writers = std::collections::BTreeMap<
    usize,
    (
        String,
        std::collections::BTreeSet<String>,
        search_harness::write_surface::ReachBound,
    ),
>;

/// Fold one bank configuration's findings into the offset-keyed summaries.
fn merge_mmc3_findings(
    image: &search_harness::write_surface::PrgImage<'_>,
    report: &search_harness::write_surface::WriteSurfaceReport,
    label: &str,
    candidates: &mut std::collections::BTreeMap<usize, Candidate>,
    writers: &mut Mmc3Writers,
) {
    use search_harness::write_surface::ReachBound;
    for escape in report
        .table_escapes
        .iter()
        .filter(|escape| escape.index_bound_exceeds_table)
    {
        let Some(offset) = image.physical_offset(escape.pc) else {
            continue;
        };
        let entry = candidates.entry(offset).or_insert_with(|| Candidate {
            instruction: escape.instruction.clone(),
            addresses: std::collections::BTreeSet::new(),
            banks: Vec::new(),
            index_max: escape.proven_index_max,
            feeds_pointer: false,
        });
        entry.addresses.insert(escape.pc);
        let bank = u8::try_from(offset / 0x2000).unwrap_or(u8::MAX);
        if !entry.banks.contains(&bank) {
            entry.banks.push(bank);
        }
        entry.index_max = match (entry.index_max, escape.proven_index_max) {
            (Some(current), Some(new)) => Some(current.max(new)),
            _ => None,
        };
        entry.feeds_pointer |= escape.feeds_indirect_pointer;
    }
    // Exact stores to the register window are the game's own
    // bank switches; the ones worth a human's time are those whose
    // destination the program computes.
    for writer in report
        .range_writers
        .iter()
        .filter(|writer| writer.bound != ReachBound::Exact)
    {
        let Some(offset) = image.physical_offset(writer.pc) else {
            continue;
        };
        let entry = writers.entry(offset).or_insert_with(|| {
            (
                writer.instruction.clone(),
                std::collections::BTreeSet::new(),
                writer.bound,
            )
        });
        entry.1.insert(format!(
            "{label} ${:04X}-${:04X}",
            writer.reach_low, writer.reach_high
        ));
    }
}

/// Scan an MMC3 image one bank configuration at a time.
///
/// Two registers pick the switchable banks and the PRG mode bit decides which
/// slots they fill, so a single decode cannot see the ROM. Games load banks
/// in adjacent pairs, so each pair is scanned in both orders and, unless
/// `--prg-mode` narrows it, in both modes; findings are merged by PRG offset
/// so one routine seen under several configurations is reported once.
///
/// Every store that can reach `$8000-$FFFF` is a mapper-register write on
/// this board, so that window is the default `--write-reach` here: an indexed
/// or pointer-derived store landing in it is a bank-switch primitive under
/// the program's control, which is exactly the class the SMB3 note-block
/// exploit used.
fn scan_mmc3(
    prg_rom: &[u8],
    rom_sha256: &str,
    reach_range: Option<(u16, u16)>,
    args: &[String],
) -> ExitCode {
    use search_harness::write_surface::{build_report_for_image, PrgImage};
    let bank_count = prg_rom.len() / 0x2000;
    let modes: Vec<bool> = match option_value(args, "--prg-mode").as_deref() {
        None | Some("both") => vec![false, true],
        Some("0") => vec![false],
        Some("1") => vec![true],
        Some(other) => {
            return report_error(&format!("--prg-mode must be 0, 1 or both; got {other}"))
        }
    };
    let reach_range = reach_range.or(Some((0x8000, 0xFFFF)));
    println!(
        "mapper 4 (MMC3): {} KiB PRG, {bank_count} banks; scanning adjacent pairs in modes {:?}; write-reach ${:04X}-${:04X}",
        prg_rom.len() / 1024,
        modes.iter().map(|mode| u8::from(*mode)).collect::<Vec<_>>(),
        reach_range.map_or(0, |range| range.0),
        reach_range.map_or(0, |range| range.1),
    );
    let mut reports = Vec::new();
    let mut candidates: std::collections::BTreeMap<usize, Candidate> =
        std::collections::BTreeMap::new();
    let mut writers: Mmc3Writers = std::collections::BTreeMap::new();
    let switchable = u8::try_from(bank_count.saturating_sub(2)).unwrap_or(u8::MAX);
    for &prg_mode in &modes {
        for pair in (0..switchable).step_by(2) {
            for (r6, r7) in [(pair, pair + 1), (pair + 1, pair)] {
                if r7 >= switchable {
                    continue;
                }
                let image = match PrgImage::new_mmc3(prg_rom, prg_mode, r6, r7) {
                    Ok(image) => image,
                    Err(error) => return report_error(&format!("MMC3 image failed: {error}")),
                };
                let report = match build_report_for_image(
                    &image,
                    rom_sha256.to_string(),
                    &[],
                    reach_range,
                ) {
                    Ok(report) => report,
                    Err(error) => {
                        return report_error(&format!(
                            "mode {} r6={r6} r7={r7} scan failed: {error}",
                            u8::from(prg_mode)
                        ))
                    }
                };
                let label = format!("m{} r6={r6:02X} r7={r7:02X}", u8::from(prg_mode));
                println!(
                    "  {label}: decoded={} sta_indirect_y={} sta_indirect_x={} lda_indirect_y={} producers={} escaped={} table_escapes={} range_writers={} undecodable={}",
                    report.decoded_instructions,
                    report.indirect_y_stores.len(),
                    report.indirect_x_stores.len(),
                    report.indirect_loads,
                    report.stores_with_producers,
                    report.stores_with_escapes,
                    report.table_escapes.len(),
                    report.range_writers.len(),
                    report.undecodable_opcode_stops,
                );
                merge_mmc3_findings(&image, &report, &label, &mut candidates, &mut writers);
                reports.push(report);
            }
        }
    }
    print_banked_candidates(&candidates);
    println!(
        "  -- {} distinct non-exact store(s) that can reach the mapper register window, by PRG offset --",
        writers.len()
    );
    for (offset, (instruction, sightings, bound)) in &writers {
        println!(
            "    prg+${offset:05X}  {instruction}  {bound:?}  seen: {}",
            sightings.iter().cloned().collect::<Vec<_>>().join("; ")
        );
    }
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &reports) {
            return report_error(&format!("write-surface JSON write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

fn describe_definitions(
    definitions: &[search_harness::write_surface::PointerDefinition],
) -> String {
    if definitions.is_empty() {
        return "none".to_string();
    }
    definitions
        .iter()
        .map(|definition| match definition.callee {
            Some(callee) => format!("${:04X}->${callee:04X}", definition.pc),
            None => format!("${:04X}", definition.pc),
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[allow(clippy::too_many_lines)]
fn glitch_scan_command(args: &[String]) -> ExitCode {
    use search_harness::glitch_scan::{
        scan_ram_glitches_for_image, DispatchSelectorOrigin, IndexOrigin,
    };
    use search_harness::prg_decode::PrgImage;

    if args.len() < 3 {
        eprintln!("Usage: search-harness glitch-scan <rom> [--json report.json]");
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let cartridge = match nes_cartridge::Cartridge::from_bytes(&rom_bytes) {
        Ok(cartridge) => cartridge,
        Err(error) => return report_error(&format!("ROM parse failed: {error}")),
    };
    let rom_sha256 = nes_cartridge::Cartridge::compute_sha256(&rom_bytes);
    let image = match cartridge.header.mapper {
        0 => PrgImage::new(&cartridge.prg_rom),
        40 => PrgImage::new_mapper40(&cartridge.prg_rom, 0),
        1 => PrgImage::new_mmc1(&cartridge.prg_rom, 0x0C, 0),
        4 => PrgImage::new_mmc3(&cartridge.prg_rom, false, 0, 1),
        other => {
            return report_error(&format!(
                "glitch-scan supports mappers 0, 1, 4, and 40; got mapper {other}"
            ));
        }
    };
    let image = match image {
        Ok(image) => image,
        Err(error) => return report_error(&format!("PRG image failed: {error}")),
    };
    let report = match scan_ram_glitches_for_image(&image, rom_sha256) {
        Ok(report) => report,
        Err(error) => return report_error(&format!("glitch-scan failed: {error}")),
    };
    println!(
        "schema={} schema_version={} decoded={} ram_indexed_stores={} proven_safe={} flagged_unsafe={} confirmed_dedicated_leads={} confirmed_scratch={} unproven_register={} dispatch_sites={} unguarded_ram_dispatches={} indirect_jmps={} chains={} watched_index_cells={} watched_selector_cells={} json={}",
        report.schema,
        report.schema_version,
        report.coverage.decoded_instructions,
        report.coverage.total_ram_indexed_stores,
        report.coverage.proven_safe_stores,
        report.coverage.flagged_unsafe_stores,
        report.coverage.confirmed_dedicated_leads,
        report.coverage.confirmed_scratch_index_stores,
        report.coverage.unproven_register_stores,
        report.coverage.dispatch_sites_analyzed,
        report.coverage.unguarded_ram_dispatch_sites,
        report.coverage.indirect_jump_sites_analyzed,
        report.corruption_chains.len(),
        report.watched_index_cells.len(),
        report.watched_selector_cells.len(),
        option_value(args, "--json").as_deref().unwrap_or("none"),
    );
    if !report.corruption_chains.is_empty() {
        println!(
            "  -- confirmed static corruption chains reaching unguarded RAM dispatches/indirect jumps ({}) --",
            report.corruption_chains.len()
        );
        for chain in report.corruption_chains.iter().take(25) {
            let hops = chain
                .hops
                .iter()
                .map(|hop| {
                    format!(
                        "${:04X} ({} ext={}) --off ${:02X}--> ${:04X}",
                        hop.store_pc,
                        hop.instruction.trim(),
                        hop.inferred_extent,
                        hop.required_offset,
                        hop.corrupted_cell
                    )
                })
                .collect::<Vec<_>>()
                .join("  ==>  ");
            let sample = chain.sample_ram_target.map_or_else(
                || "indirect_jmp".to_string(),
                |t| format!("idx=${:02X} -> ${:04X}", t.table_index, t.target_pc),
            );
            println!(
                "  [{} hop(s)] {hops}  ==>  dispatch ${:04X} ({} RAM targets, e.g. {sample})",
                chain.hops.len(),
                chain.dispatch_call_pc,
                chain.ram_target_count
            );
        }
    }
    let dedicated_leads: Vec<_> = report
        .unsafe_ram_stores
        .iter()
        .filter(|s| s.confirmed_unbounded_index && s.uses_dedicated_index)
        .collect();
    if !dedicated_leads.is_empty() {
        println!(
            "  -- top confirmed dedicated-index leads ({} stores; {} shared-scratch and {} unproven-register stores omitted here but NOT proved safe) --",
            dedicated_leads.len(),
            report.coverage.confirmed_scratch_index_stores,
            report.coverage.unproven_register_stores,
        );
        for store in dedicated_leads.iter().take(30) {
            let origin = match &store.index_origin {
                IndexOrigin::RamCell {
                    address,
                    has_accumulator_writer,
                    reachable_by_unbounded_store,
                    ..
                } => format!(
                    "ram=${address:04X} accum={has_accumulator_writer} corruptible={reachable_by_unbounded_store}"
                ),
                IndexOrigin::UnboundedLoop { step_pc } => format!("loop@${step_pc:04X}"),
                IndexOrigin::UnprovenRegister => "unproven_reg".to_string(),
            };
            let min_off = store
                .min_high_value_spill_offset
                .map_or_else(|| "none".to_string(), |o| format!("${o:02X}"));
            println!(
                "  tier={} min_spill={min_off} {}  base=${:04X} ext={} origin=[{origin}] spill_targets={}",
                store.risk_tier,
                store.instruction,
                store.base,
                store.inferred_extent,
                store.high_value_spill_targets.len()
            );
        }
    }
    if !report.dispatch_sites.is_empty() {
        println!(
            "  -- inline dispatch sites ({}) --",
            report.dispatch_sites.len()
        );
        for site in &report.dispatch_sites {
            let sel = match site.selector_origin {
                DispatchSelectorOrigin::DirectRam { address, load_pc } => {
                    format!("ram=${address:04X}@${load_pc:04X}")
                }
                DispatchSelectorOrigin::IndexedRam { base, load_pc } => {
                    format!("indexed=${base:04X}@${load_pc:04X}")
                }
                DispatchSelectorOrigin::ComputedOrInherited { last_a_pc } => last_a_pc.map_or_else(
                    || "inherited".to_string(),
                    |pc| format!("computed@${pc:04X}"),
                ),
            };
            println!(
                "  call=${:04X} table=${:04X} entries={} selector={sel} unguarded={} ram_targets={}",
                site.call_address,
                site.table_address,
                site.static_table_len,
                site.unguarded,
                site.internal_ram_targets.len()
            );
        }
    }
    if report.unsafe_ram_stores.is_empty() {
        println!("  no unsafe RAM-indexed stores flagged.");
    }
    println!("  not_covered:");
    for note in &report.coverage.not_covered {
        println!("    - {note}");
    }
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("glitch-scan JSON write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_lines)]
fn glitch_search_command(args: &[String]) -> ExitCode {
    use search_harness::glitch_search::{run_glitch_search, GlitchSearchConfig};

    if args.len() < 3 {
        eprintln!(
            "Usage: search-harness glitch-search <rom> [--movie <file> --start-frame <N>] [--seed-span <N>] [--seed-stride <N>] [--seed <u64>] [--max-seconds <f64>] [--max-episodes <N>] [--max-frames <N>] [--rollout <N>] [--max-horizon <N>] [--allow-impossible-inputs] [--allow-p2] [--no-start-select] [--stop-on-ram-exec] [--output <witness.nesreplay>] [--json <report.json>]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let mode = legality_mode(args);
    let movie_path = option_value(args, "--movie");
    let start_frame = match parse_trace_usize_option(args, "--start-frame", 0) {
        Ok(frame) => frame,
        Err(error) => return report_error(&error),
    };
    let loaded_movie = match movie_path.as_deref() {
        Some(path) => match load_movie_for_cli(path, &rom_bytes, mode) {
            Ok(movie) => Some(movie),
            Err(error) => return report_error(&format!("Movie load failed: {error}")),
        },
        None => None,
    };
    let seed = match parse_trace_u64_option(args, "--seed", GlitchSearchConfig::default().seed) {
        Ok(seed) => seed,
        Err(error) => return report_error(&error),
    };
    let max_seconds = match option_value(args, "--max-seconds") {
        Some(raw) => match raw.parse::<f64>() {
            Ok(secs) if secs >= 0.0 && secs.is_finite() => secs,
            _ => return report_error("--max-seconds must be a finite non-negative number"),
        },
        None => GlitchSearchConfig::default().max_seconds,
    };
    let max_episodes = match parse_trace_usize_option(args, "--max-episodes", 0) {
        Ok(v) => v,
        Err(error) => return report_error(&error),
    };
    let max_total_frames = match parse_trace_u64_option(args, "--max-frames", 0) {
        Ok(v) => v,
        Err(error) => return report_error(&error),
    };
    let rollout_frames = match parse_trace_usize_option(
        args,
        "--rollout",
        GlitchSearchConfig::default().rollout_frames,
    ) {
        Ok(v) if v > 0 => v,
        Ok(_) => return report_error("--rollout must be positive"),
        Err(error) => return report_error(&error),
    };
    let max_horizon_frames = match parse_trace_usize_option(
        args,
        "--max-horizon",
        GlitchSearchConfig::default().max_horizon_frames,
    ) {
        Ok(v) if v > 0 => v,
        Ok(_) => return report_error("--max-horizon must be positive"),
        Err(error) => return report_error(&error),
    };
    let seed_span_frames = match parse_trace_usize_option(args, "--seed-span", 0) {
        Ok(v) => v,
        Err(error) => return report_error(&error),
    };
    let seed_stride_frames = match parse_trace_usize_option(args, "--seed-stride", 30) {
        Ok(v) if v > 0 => v,
        Ok(_) => return report_error("--seed-stride must be positive"),
        Err(error) => return report_error(&error),
    };
    let config = GlitchSearchConfig {
        seed,
        max_seconds,
        max_episodes,
        max_total_frames,
        rollout_frames,
        max_horizon_frames,
        seed_span_frames,
        seed_stride_frames,
        legality_mode: mode,
        allow_p2: args.iter().any(|a| a == "--allow-p2"),
        allow_start_select: !args.iter().any(|a| a == "--no-start-select"),
        stop_on_ram_exec: args.iter().any(|a| a == "--stop-on-ram-exec"),
        execution_engine: selected_execution_engine(),
        ..GlitchSearchConfig::default()
    };
    let starting_point = match movie_path.as_deref() {
        Some(path) => format!("{path}@{start_frame}"),
        None => format!("power_on@{start_frame}"),
    };
    let outcome = match run_glitch_search(
        &rom_bytes,
        loaded_movie.as_ref().map(|m| &m.replay),
        start_frame,
        starting_point,
        &config,
    ) {
        Ok(outcome) => outcome,
        Err(error) => return report_error(&format!("glitch-search failed: {error}")),
    };

    let r = &outcome.report;
    println!(
        "schema={} schema_version={} level={} static_unsafe_stores={} static_chains={} episodes={} escalation_trials={} frames={} wall_ms={} seed={} workers={} state_buckets={} novel_writes={} oob_writes={} anomalies={} max_chain_depth={} ram_execs={} ctrl_execs={} legality={}",
        r.schema,
        r.schema_version,
        r.level_label,
        r.static_unsafe_store_count,
        r.static_corruption_chain_count,
        r.coverage.episodes_run,
        r.coverage.escalation_trials_run,
        r.coverage.frames_simulated,
        r.coverage.wall_time_ms,
        r.coverage.seed,
        r.coverage.workers,
        r.coverage.distinct_state_buckets,
        r.coverage.novel_writer_addr_pairs,
        r.coverage.oob_writes_observed,
        r.coverage.index_selector_anomalies_observed,
        r.coverage.max_corruption_chain_depth,
        r.coverage.ram_executions_observed,
        r.coverage.controller_executions_observed,
        r.legality_mode,
    );
    if !r.distinct_corruption_witnesses.is_empty() {
        println!(
            "  distinct corruption witnesses ({}):",
            r.distinct_corruption_witnesses.len()
        );
        for w in &r.distinct_corruption_witnesses {
            println!(
                "    kind={} abs_frame={} rel_frame={} pc=${:04X} addr=${:04X} val=${:02X} off={:?} ext={:?} verified={}",
                w.kind, w.absolute_frame, w.relative_frame, w.pc, w.address, w.value, w.offset, w.inferred_extent, w.verified_from_power_on
            );
        }
    }
    if let Some(ref w) = r.ram_execution_witness {
        println!(
            "  ram_execution_witness: abs_frame={} rel_frame={} pc=${:04X} addr=${:04X} op=${:02X} verified={}",
            w.absolute_frame, w.relative_frame, w.pc, w.address, w.value, w.verified_from_power_on
        );
    }
    if let Some(ref w) = r.controller_execution_witness {
        println!(
            "  controller_execution_witness: abs_frame={} rel_frame={} pc=${:04X} addr=${:04X} op=${:02X} verified={}",
            w.absolute_frame, w.relative_frame, w.pc, w.address, w.value, w.verified_from_power_on
        );
    }
    if r.corruption_witness.is_none()
        && r.ram_execution_witness.is_none()
        && r.controller_execution_witness.is_none()
    {
        println!("  nothing found within search budget.");
    }
    if !r.coverage.watched_index_high_watermarks.is_empty() {
        println!("  watched index cell high-watermarks:");
        for &(cell, bmax, smax) in &r.coverage.watched_index_high_watermarks {
            println!("    ${cell:04X}: baseline_max={bmax:?} search_max={smax:?}");
        }
    }
    if !r.coverage.store_high_watermarks.is_empty() {
        println!("  top watched stores observed:");
        for entry in r.coverage.store_high_watermarks.iter().take(10) {
            println!(
                "    {}  base=${:04X} ext={} baseline_max={:?} search_max={:?} overflow={}",
                entry.instruction,
                entry.base,
                entry.inferred_extent,
                entry.baseline_max_offset,
                entry.search_max_offset,
                entry.overflowed
            );
        }
    }
    println!("  not_covered:");
    for note in &r.coverage.not_covered {
        println!("    - {note}");
    }
    if let Some(output_path) = option_value(args, "--output") {
        if let Some(ref replay) = outcome.best_replay {
            if let Err(error) = write_optional_replay(Some(output_path.as_str()), replay) {
                return report_error(&format!("Witness replay write failed: {error}"));
            }
            println!("  wrote verified witness replay to {output_path}");
        } else {
            println!("  no verified witness replay to write to {output_path}");
        }
    }
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &outcome.report) {
            return report_error(&format!("glitch-search JSON write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

fn lineage_scan_nrom_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!(
            "Usage: search-harness lineage-scan-nrom <rom> <replay|fm2|fcm|bk2> [--frame-phase exact|after-boundary:<scanline>:<dot>] [--instruction-limit-per-frame N] [--max-input-frames N] [--json report.json] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let loaded = match load_movie_for_cli(&args[3], &rom_bytes, legality_mode(args)) {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("Movie load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let instruction_limit_per_frame = match parse_trace_u64_option(
        args,
        "--instruction-limit-per-frame",
        SMB1_INSTRUCTION_LIMIT_PER_FRAME,
    ) {
        Ok(limit) if limit > 0 => limit,
        Ok(_) => return report_error("--instruction-limit-per-frame must be positive"),
        Err(error) => return report_error(&error),
    };
    let input_frame_limit = match option_value(args, "--max-input-frames") {
        Some(value) => match value.parse::<usize>() {
            Ok(limit) => Some(limit),
            Err(_) => return report_error("--max-input-frames must be a non-negative integer"),
        },
        None => None,
    };
    let frame_driver = match parse_smb1_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => return report_error(&format!("Invalid frame phase: {error}")),
    };
    let report = match build_smb1_lineage_scan_report_with_engine(
        &rom_bytes,
        &loaded,
        instruction_limit_per_frame,
        input_frame_limit,
        frame_driver,
        selected_execution_engine(),
    ) {
        Ok(report) => report,
        Err(error) => return report_error(&format!("NROM lineage scan failed: {error}")),
    };
    println!(
        "schema={} schema_version={} frames={} courses={} id15_writes={} tail_id_writes={} overflow_writes={} boundary_reads={} id_reads={} pointer_reads={} jump_dispatches={} non_prg_dispatches={} writable_dispatches={} termination={} legality={} json={}",
        report.schema,
        report.schema_version,
        report.input_frames_executed,
        report.observed_courses.len(),
        report.enemy_id_15_write_count,
        report.enemy_id_dispatch_tail_write_count,
        report.enemy_slot_overflow_write_count,
        report.enemy_slot_boundary_read_count,
        report.enemy_id_slot_read_count,
        report.pointer_scratch_read_count,
        report.jump_engine_dispatch_count,
        report.jump_engine_non_prg_dispatch_count,
        report.jump_engine_writable_dispatch_count,
        report.termination,
        report.legality_mode,
        option_value(args, "--json").as_deref().unwrap_or("none"),
    );
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("NROM lineage scan JSON write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

struct AceSearchCliOptions {
    mode: LegalityMode,
    loaded: search_harness::LoadedMovie,
    rom_sha256: [u8; 32],
    branch_frame: usize,
    branch_end_frame: usize,
    branch_stride: usize,
    depth: usize,
    beam_width: usize,
    exploration_slots: usize,
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
    target_addresses: Vec<u16>,
    target_candidates: Vec<AceSearchTargetProvenance>,
    target_manifest_sha256: Option<String>,
    target_selection: &'static str,
    target_hit_attribution: &'static str,
    /// When set, search bounded horizons ending at indexed baseline dispatches.
    anchor_lookback: Option<usize>,
    /// Maximum number of distinct baseline anchors to search.
    anchor_limit: usize,
    /// Maximum conservative child-branch budget across anchor windows.
    anchor_branch_budget: usize,
    /// Require the source replay to visit all canonical SMB1 levels before
    /// allowing an anchored ACE search to proceed.
    require_all_levels: bool,
    /// Require every indexed anchor to be scheduled and searched under the
    /// configured anchor limit and branch budget.
    require_complete_anchor_schedule: bool,
    /// Optional persistent cache for the full-replay dispatch index.
    dispatch_index_cache: Option<String>,
    /// Optional resumable checkpoint for the in-progress dispatch index.
    dispatch_index_checkpoint: Option<String>,
    /// Input-frame interval between dispatch-index checkpoint writes.
    dispatch_index_checkpoint_interval: usize,
}

struct AceSearchParsedDetails {
    frame_driver: FrameDriverConfig,
    target_selection: AceTargetSelection,
    anchor_lookback: Option<usize>,
    anchor_limit: usize,
    anchor_branch_budget: usize,
    require_all_levels: bool,
    require_complete_anchor_schedule: bool,
}

struct AceSearchBranchRange {
    frame: usize,
    end_frame: usize,
    stride: usize,
    stride_selected: bool,
}

const MAX_ACE_SEARCH_TARGETS: usize = 32;
const MAX_ACE_SEARCH_WINDOWS: usize = 512;
const MAX_ACE_SEARCH_WINDOW_RETENTION: usize = 8;
const MAX_ACE_SEARCH_ANCHOR_LOOKBACK: usize = 64;
const MAX_ACE_SEARCH_ANCHOR_LIMIT: usize = 512;
const MAX_ACE_SEARCH_ANCHOR_EVENTS: usize = 8192;
const DEFAULT_ACE_SEARCH_ANCHOR_LIMIT: usize = 8;
const DEFAULT_ACE_SEARCH_ANCHOR_BRANCH_BUDGET: usize = 8192;
const MAX_ACE_SEARCH_ANCHOR_BRANCH_BUDGET: usize = 1_000_000;
const ACE_SEARCH_ANCHOR_SELECTION_POLICY: &str =
    "bounded_course_coverage_best_selector_margin_per_course_site_candidate_then_chronological_cap";
const ACE_CANDIDATE_MANIFEST_SCHEMA: &str = "nes-ace-candidates";
const ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION: u32 = 2;
const ACE_TARGET_HIT_ATTRIBUTION_RAW_ONLY: &str = "raw_target_only";
const ACE_TARGET_HIT_ATTRIBUTION_MANIFEST: &str =
    "raw_target_only_manifest_candidates_may_share_address";

fn ace_level_label((world, level): (u8, u8)) -> String {
    format!("W{}-{}", world.saturating_add(1), level.saturating_add(1))
}

fn ace_level_coverage_report(
    coverage: Option<AceLevelCoverage>,
    options: &AceSearchCliOptions,
) -> AceSearchLevelCoverageReport {
    let Some(coverage) = coverage else {
        return AceSearchLevelCoverageReport {
            coverage_measured: false,
            policy: if options.require_all_levels {
                "require_all_levels"
            } else {
                "diagnostic_partial_allowed"
            },
            route_class: "diagnostic_unmeasured",
            observed_level_count: 0,
            required_level_count: SMB1_ACE_LEVEL_COUNT,
            full_32_level_route: false,
            observed_levels: Vec::new(),
            missing_levels: Vec::new(),
        };
    };
    let full_32_level_route = coverage.is_complete();
    let route_class = if full_32_level_route && options.require_all_levels {
        if options.mode == LegalityMode::PHYSICAL_CONTROLLER {
            "all_32_levels_primary"
        } else {
            "all_32_levels_diagnostic_permissive"
        }
    } else if full_32_level_route {
        "all_32_levels_diagnostic_unrequested"
    } else {
        "diagnostic_partial"
    };
    AceSearchLevelCoverageReport {
        coverage_measured: true,
        policy: if options.require_all_levels {
            "require_all_levels"
        } else {
            "diagnostic_partial_allowed"
        },
        route_class,
        observed_level_count: coverage.observed_level_count,
        required_level_count: SMB1_ACE_LEVEL_COUNT,
        full_32_level_route,
        observed_levels: coverage
            .observed_levels()
            .into_iter()
            .map(ace_level_label)
            .collect(),
        missing_levels: coverage
            .missing_levels()
            .into_iter()
            .map(ace_level_label)
            .collect(),
    }
}

#[derive(Debug)]
struct AceTargetSelection {
    addresses: Vec<u16>,
    candidates: Vec<AceSearchTargetProvenance>,
    manifest_sha256: Option<String>,
    selection: &'static str,
    hit_attribution: &'static str,
}

fn select_ace_manifest_targets(
    manifest: &AceCandidateManifestFile,
    candidate_ids: Option<Vec<String>>,
    manifest_sha256: String,
    rom_sha256: &[u8; 32],
) -> Result<AceTargetSelection, String> {
    if manifest.schema != ACE_CANDIDATE_MANIFEST_SCHEMA {
        return Err(format!(
            "candidate manifest schema must be {ACE_CANDIDATE_MANIFEST_SCHEMA}, found {}",
            manifest.schema
        ));
    }
    if manifest.schema_version != ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION {
        return Err(format!(
            "candidate manifest schema version must be {}, found {}",
            ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION, manifest.schema_version
        ));
    }
    let expected_rom_sha256 = hex_bytes(rom_sha256);
    if !manifest
        .target
        .rom_sha256
        .eq_ignore_ascii_case(&expected_rom_sha256)
    {
        return Err(format!(
            "candidate manifest ROM hash {} does not match loaded ROM {}",
            manifest.target.rom_sha256, expected_rom_sha256
        ));
    }

    let mut manifest_ids = HashSet::new();
    for candidate in &manifest.candidates {
        if !manifest_ids.insert(candidate.candidate_id.as_str()) {
            return Err(format!(
                "candidate manifest contains duplicate candidate id {}",
                candidate.candidate_id
            ));
        }
    }

    let selected_by_ids = candidate_ids.is_some();
    let selected = if let Some(candidate_ids) = candidate_ids {
        let mut selected = Vec::with_capacity(candidate_ids.len());
        for candidate_id in &candidate_ids {
            let Some(candidate) = manifest
                .candidates
                .iter()
                .find(|candidate| candidate.candidate_id == *candidate_id)
            else {
                return Err(format!(
                    "candidate manifest has no candidate id {candidate_id}"
                ));
            };
            selected.push(candidate);
        }
        selected
    } else {
        manifest.candidates.iter().collect::<Vec<_>>()
    };

    if selected.is_empty() {
        return Err("candidate manifest selected no candidates".to_string());
    }
    if selected.len() > MAX_ACE_SEARCH_TARGETS {
        return Err(format!(
            "candidate manifest selects {} candidates; select at most {}",
            selected.len(),
            MAX_ACE_SEARCH_TARGETS
        ));
    }

    let mut addresses = Vec::new();
    for candidate in &selected {
        if !addresses.contains(&candidate.raw_target) {
            addresses.push(candidate.raw_target);
        }
    }
    if addresses.len() > MAX_ACE_SEARCH_TARGETS {
        return Err(format!(
            "candidate manifest selects {} distinct target addresses; at most {} are supported",
            addresses.len(),
            MAX_ACE_SEARCH_TARGETS
        ));
    }

    Ok(AceTargetSelection {
        addresses,
        candidates: selected
            .iter()
            .map(|candidate| AceSearchTargetProvenance::from(*candidate))
            .collect(),
        manifest_sha256: Some(manifest_sha256),
        selection: if selected_by_ids {
            "explicit_manifest_candidate"
        } else {
            "manifest_all_candidates"
        },
        hit_attribution: ACE_TARGET_HIT_ATTRIBUTION_MANIFEST,
    })
}

fn parse_ace_target_selection(
    args: &[String],
    rom_sha256: &[u8; 32],
) -> Result<AceTargetSelection, String> {
    let raw_addresses =
        parse_repeated_hex_option(args, "--target-address", MAX_ACE_SEARCH_TARGETS)?;
    let manifest_path = option_value(args, "--candidate-manifest");
    let candidate_ids =
        parse_repeated_string_option(args, "--candidate-id", MAX_ACE_SEARCH_TARGETS)?;

    if candidate_ids.is_some() && manifest_path.is_none() {
        return Err("--candidate-id requires --candidate-manifest".to_string());
    }
    if raw_addresses.is_some() && manifest_path.is_some() {
        return Err("--target-address cannot be combined with --candidate-manifest".to_string());
    }
    if raw_addresses.is_some() && candidate_ids.is_some() {
        return Err("--target-address cannot be combined with --candidate-id".to_string());
    }

    if let Some(path) = manifest_path {
        let bytes = read_file(&path, "candidate manifest")?;
        let manifest: AceCandidateManifestFile = serde_json::from_slice(&bytes)
            .map_err(|error| format!("candidate manifest JSON parse failed: {error}"))?;
        return select_ace_manifest_targets(
            &manifest,
            candidate_ids,
            hex_bytes(&nes_cartridge::sha256::sha256(&bytes)),
            rom_sha256,
        );
    }

    let explicit_raw = raw_addresses.is_some();
    let addresses = raw_addresses.unwrap_or_else(|| ACE_SEARCH_DEFAULT_TARGETS.to_vec());
    Ok(AceTargetSelection {
        addresses,
        candidates: Vec::new(),
        manifest_sha256: None,
        selection: if explicit_raw {
            "explicit_manifest_raw_target"
        } else {
            "default_known_manifest_leads"
        },
        hit_attribution: ACE_TARGET_HIT_ATTRIBUTION_RAW_ONLY,
    })
}

fn parse_ace_search_cli_options(
    args: &[String],
    rom_bytes: &[u8],
) -> Result<AceSearchCliOptions, String> {
    let mode = legality_mode(args);
    let loaded = load_movie_for_cli(&args[3], rom_bytes, mode)
        .map_err(|error| format!("Baseline load failed: {error}"))?;
    let AceSearchBranchRange {
        frame: branch_frame,
        end_frame: branch_end_frame,
        stride: branch_stride,
        stride_selected: branch_stride_selected,
    } = parse_ace_branch_range(args, loaded.replay.inputs.len())?;
    let anchor_mode_selected = args.iter().any(|argument| {
        argument == "--anchor-lookback" || argument.starts_with("--anchor-lookback=")
    });
    if !anchor_mode_selected {
        let _branch_frames =
            bounded_ace_search_frames(branch_frame, branch_end_frame, branch_stride)?;
    }
    let depth = match args[5].parse::<usize>() {
        Ok(depth) if depth <= 64 => depth,
        Ok(_) => return Err("depth must be at most 64".to_string()),
        Err(_) => return Err("depth must be a non-negative integer".to_string()),
    };
    let beam_width = match parse_trace_usize_option(args, "--beam", 64)? {
        beam if beam <= 256 => beam,
        _ => return Err("--beam must be at most 256".to_string()),
    };
    let exploration_slots = match parse_trace_usize_option(args, "--exploration-slots", 32)? {
        slots if slots <= beam_width => slots,
        _ => return Err("--exploration-slots must not exceed --beam".to_string()),
    };
    let instruction_limit_per_frame = match parse_trace_u64_option(
        args,
        "--instruction-limit-per-frame",
        SMB1_INSTRUCTION_LIMIT_PER_FRAME,
    )? {
        limit if limit > 0 => limit,
        _ => return Err("--instruction-limit-per-frame must be positive".to_string()),
    };
    let details =
        parse_ace_search_details(args, rom_bytes, branch_stride_selected, depth, beam_width)?;
    let AceSearchParsedDetails {
        frame_driver,
        target_selection,
        anchor_lookback,
        anchor_limit,
        anchor_branch_budget,
        require_all_levels,
        require_complete_anchor_schedule,
    } = details;
    let dispatch_index = parse_ace_dispatch_index_options(args, anchor_lookback.is_some())?;
    let AceDispatchIndexCliOptions {
        cache: dispatch_index_cache,
        checkpoint: dispatch_index_checkpoint,
        checkpoint_interval: dispatch_index_checkpoint_interval,
    } = dispatch_index;
    Ok(AceSearchCliOptions {
        mode,
        loaded,
        rom_sha256: nes_cartridge::sha256::sha256(rom_bytes),
        branch_frame,
        branch_end_frame,
        branch_stride,
        depth,
        beam_width,
        exploration_slots,
        instruction_limit_per_frame,
        frame_driver,
        target_addresses: target_selection.addresses,
        target_candidates: target_selection.candidates,
        target_manifest_sha256: target_selection.manifest_sha256,
        target_selection: target_selection.selection,
        target_hit_attribution: target_selection.hit_attribution,
        anchor_lookback,
        anchor_limit,
        anchor_branch_budget,
        require_all_levels,
        require_complete_anchor_schedule,
        dispatch_index_cache,
        dispatch_index_checkpoint,
        dispatch_index_checkpoint_interval,
    })
}

/// Parsed `--dispatch-index-*` persistence options for the ACE search CLI.
struct AceDispatchIndexCliOptions {
    cache: Option<String>,
    checkpoint: Option<String>,
    checkpoint_interval: usize,
}

fn parse_ace_dispatch_index_options(
    args: &[String],
    has_anchor_lookback: bool,
) -> Result<AceDispatchIndexCliOptions, String> {
    let cache = option_value(args, "--dispatch-index-cache");
    let explicit_checkpoint = option_value(args, "--dispatch-index-checkpoint");
    let checkpoint =
        explicit_checkpoint.or_else(|| cache.as_ref().map(|path| format!("{path}.checkpoint")));
    let checkpoint_interval = parse_trace_usize_option(
        args,
        "--dispatch-index-checkpoint-interval",
        DEFAULT_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL,
    )?;
    let checkpoint_interval_selected = args.iter().any(|argument| {
        argument == "--dispatch-index-checkpoint-interval"
            || argument.starts_with("--dispatch-index-checkpoint-interval=")
    });
    if checkpoint_interval_selected && checkpoint.is_none() {
        return Err(
            "--dispatch-index-checkpoint-interval requires --dispatch-index-checkpoint or --dispatch-index-cache"
                .to_string(),
        );
    }
    if checkpoint_interval == 0 || checkpoint_interval > MAX_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL
    {
        return Err(format!(
            "--dispatch-index-checkpoint-interval must be between 1 and {MAX_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL}"
        ));
    }
    if cache.is_some() && !has_anchor_lookback {
        return Err(
            "--dispatch-index-cache requires --anchor-lookback so the full replay is indexed"
                .to_string(),
        );
    }
    if checkpoint.is_some() && !has_anchor_lookback {
        return Err(
            "--dispatch-index-checkpoint requires --anchor-lookback so the full replay is indexed"
                .to_string(),
        );
    }
    Ok(AceDispatchIndexCliOptions {
        cache,
        checkpoint,
        checkpoint_interval,
    })
}

fn parse_ace_search_details(
    args: &[String],
    rom_bytes: &[u8],
    branch_stride_selected: bool,
    depth: usize,
    beam_width: usize,
) -> Result<AceSearchParsedDetails, String> {
    let frame_driver =
        parse_smb1_frame_driver(args).map_err(|error| format!("Invalid frame phase: {error}"))?;
    let target_selection =
        parse_ace_target_selection(args, &nes_cartridge::sha256::sha256(rom_bytes))?;
    let (anchor_lookback, anchor_limit, anchor_branch_budget) = parse_ace_anchor_options(
        args,
        branch_stride_selected,
        depth,
        beam_width,
        &target_selection,
    )?;
    let require_all_levels = parse_ace_level_requirement(args, anchor_lookback)?;
    let require_complete_anchor_schedule = parse_ace_schedule_requirement(args, anchor_lookback)?;
    Ok(AceSearchParsedDetails {
        frame_driver,
        target_selection,
        anchor_lookback,
        anchor_limit,
        anchor_branch_budget,
        require_all_levels,
        require_complete_anchor_schedule,
    })
}

fn parse_ace_branch_range(
    args: &[String],
    baseline_input_len: usize,
) -> Result<AceSearchBranchRange, String> {
    let Ok(branch_frame) = args[4].parse::<usize>() else {
        return Err("branch-frame must be a non-negative integer".to_string());
    };
    let branch_end_option = option_value(args, "--branch-end");
    let branch_stride_option = option_value(args, "--branch-stride");
    if branch_stride_option.is_some() && branch_end_option.is_none() {
        return Err("--branch-stride requires --branch-end".to_string());
    }
    let branch_end_frame = branch_end_option
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| "--branch-end must be a non-negative integer".to_string())
        })
        .transpose()?
        .unwrap_or(branch_frame);
    let branch_stride = branch_stride_option
        .as_ref()
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| "--branch-stride must be a positive integer".to_string())
        })
        .transpose()?
        .unwrap_or(1);
    if branch_end_frame < branch_frame {
        return Err("--branch-end must be greater than or equal to branch-frame".to_string());
    }
    if branch_end_frame > baseline_input_len {
        return Err(format!(
            "--branch-end {branch_end_frame} exceeds baseline input length {baseline_input_len}"
        ));
    }
    Ok(AceSearchBranchRange {
        frame: branch_frame,
        end_frame: branch_end_frame,
        stride: branch_stride,
        stride_selected: branch_stride_option.is_some(),
    })
}

fn parse_ace_level_requirement(
    args: &[String],
    anchor_lookback: Option<usize>,
) -> Result<bool, String> {
    let require_all_levels = args
        .iter()
        .any(|argument| argument == "--require-all-levels");
    if require_all_levels && anchor_lookback.is_none() {
        return Err(
            "--require-all-levels requires --anchor-lookback so the full replay is indexed"
                .to_string(),
        );
    }
    Ok(require_all_levels)
}

fn parse_ace_schedule_requirement(
    args: &[String],
    anchor_lookback: Option<usize>,
) -> Result<bool, String> {
    let require_complete_anchor_schedule = args
        .iter()
        .any(|argument| argument == "--require-complete-anchor-schedule");
    if require_complete_anchor_schedule && anchor_lookback.is_none() {
        return Err("--require-complete-anchor-schedule requires --anchor-lookback".to_string());
    }
    Ok(require_complete_anchor_schedule)
}

fn parse_ace_anchor_options(
    args: &[String],
    branch_stride_selected: bool,
    depth: usize,
    beam_width: usize,
    target_selection: &AceTargetSelection,
) -> Result<(Option<usize>, usize, usize), String> {
    let anchor_lookback = option_value(args, "--anchor-lookback")
        .map(|value| {
            let lookback = value
                .parse::<usize>()
                .map_err(|_| "--anchor-lookback must be a non-negative integer".to_string())?;
            if lookback > MAX_ACE_SEARCH_ANCHOR_LOOKBACK {
                return Err(format!(
                    "--anchor-lookback must be at most {MAX_ACE_SEARCH_ANCHOR_LOOKBACK}"
                ));
            }
            Ok(lookback)
        })
        .transpose()?;
    let anchor_limit =
        parse_trace_usize_option(args, "--anchor-limit", DEFAULT_ACE_SEARCH_ANCHOR_LIMIT)?;
    let anchor_branch_budget = parse_trace_usize_option(
        args,
        "--anchor-branch-budget",
        DEFAULT_ACE_SEARCH_ANCHOR_BRANCH_BUDGET,
    )?;
    let anchor_limit_selected = args
        .iter()
        .any(|argument| argument == "--anchor-limit" || argument.starts_with("--anchor-limit="));
    if anchor_lookback.is_none() && anchor_limit_selected {
        return Err("--anchor-limit requires --anchor-lookback".to_string());
    }
    let branch_budget_selected = args.iter().any(|argument| {
        argument == "--anchor-branch-budget" || argument.starts_with("--anchor-branch-budget=")
    });
    if anchor_lookback.is_none() && branch_budget_selected {
        return Err("--anchor-branch-budget requires --anchor-lookback".to_string());
    }
    if anchor_lookback.is_some() {
        if branch_stride_selected {
            return Err("--branch-stride cannot be combined with --anchor-lookback".to_string());
        }
        if target_selection.candidates.is_empty() {
            return Err(
                "--anchor-lookback requires --candidate-manifest so dispatch sites have static provenance"
                    .to_string(),
            );
        }
        if depth == 0 {
            return Err("anchored ACE search depth must be greater than zero".to_string());
        }
    }
    if anchor_limit == 0 || anchor_limit > MAX_ACE_SEARCH_ANCHOR_LIMIT {
        return Err(format!(
            "--anchor-limit must be between 1 and {MAX_ACE_SEARCH_ANCHOR_LIMIT}"
        ));
    }
    if anchor_branch_budget == 0 || anchor_branch_budget > MAX_ACE_SEARCH_ANCHOR_BRANCH_BUDGET {
        return Err(format!(
            "--anchor-branch-budget must be between 1 and {MAX_ACE_SEARCH_ANCHOR_BRANCH_BUDGET}"
        ));
    }
    if anchor_lookback.is_some() {
        let estimated =
            estimated_ace_search_branches(depth, beam_width, smb1_search_candidates().len());
        if estimated == 0 {
            return Err("anchored ACE search requires a positive beam width".to_string());
        }
        if anchor_branch_budget < estimated {
            return Err(format!(
                "--anchor-branch-budget {anchor_branch_budget} is below the conservative one-anchor estimate; increase it or reduce depth/beam"
            ));
        }
    }
    Ok((anchor_lookback, anchor_limit, anchor_branch_budget))
}

fn bounded_ace_search_frames(
    branch_frame: usize,
    branch_end_frame: usize,
    branch_stride: usize,
) -> Result<Vec<usize>, String> {
    if branch_end_frame < branch_frame {
        return Err("--branch-end must be greater than or equal to branch-frame".to_string());
    }
    if branch_stride == 0 {
        return Err("--branch-stride must be positive".to_string());
    }
    let mut frames = Vec::new();
    let mut frame = branch_frame;
    loop {
        if frames.len() >= MAX_ACE_SEARCH_WINDOWS {
            return Err(format!(
                "ACE checkpoint scan exceeds the bounded limit of {MAX_ACE_SEARCH_WINDOWS} windows; increase --branch-stride or narrow --branch-end"
            ));
        }
        frames.push(frame);
        if frame == branch_end_frame {
            break;
        }
        let next = frame
            .checked_add(branch_stride)
            .ok_or_else(|| "ACE checkpoint scan frame overflowed".to_string())?;
        frame = next.min(branch_end_frame);
    }
    Ok(frames)
}

fn estimated_ace_search_branches(depth: usize, beam_width: usize, palette_size: usize) -> usize {
    if depth == 0 || beam_width == 0 {
        return 0;
    }
    let expansion_width = palette_size.saturating_add(1);
    expansion_width.saturating_add(
        beam_width
            .saturating_mul(expansion_width)
            .saturating_mul(depth.saturating_sub(1)),
    )
}

fn ace_anchor_index_coverage_status(index: &AceSearchDispatchIndex) -> &'static str {
    if index.capacity_events_dropped != 0 || index.capacity_events_evicted != 0 {
        "truncated_by_anchor_index_capacity"
    } else {
        "complete_unique_dispatch_identity_set"
    }
}

fn ace_anchor_schedule_coverage_status(
    anchor_search: &AceSearchAnchorSearchReport,
) -> &'static str {
    if !anchor_search.level_coverage.full_32_level_route {
        "incomplete_route_coverage"
    } else if anchor_search.anchor_index_capacity_truncated {
        "incomplete_anchor_index_capacity"
    } else if anchor_search.anchors_omitted != 0 {
        "incomplete_anchor_limit"
    } else if anchor_search.anchors_skipped_by_budget != 0 {
        "incomplete_anchor_branch_budget"
    } else {
        "complete_anchor_schedule"
    }
}

fn ace_search_result_scope(
    discovery_status: &'static str,
    coverage_status: &'static str,
) -> &'static str {
    if discovery_status != "not_found_in_bounded_search" {
        return "positive_or_escape_observation";
    }
    match coverage_status {
        "complete_anchor_schedule" => "not_found_in_complete_anchor_schedule",
        "bounded_checkpoint_scan" => "not_found_in_bounded_checkpoint_scan",
        _ => "not_found_in_incomplete_anchor_schedule",
    }
}

fn build_ace_anchor_schedule(
    machine: &mut nes_core::NesMachine,
    options: &AceSearchCliOptions,
    lookback: usize,
) -> Result<(Vec<AceSearchDispatchAnchor>, AceSearchAnchorSearchReport), String> {
    let sites = ace_search_dispatch_sites(&options.target_candidates);
    if sites.is_empty() {
        return Err(
            "anchored ACE search found no static dispatch sites in the selected manifest"
                .to_string(),
        );
    }
    let cache_path = options.dispatch_index_cache.as_deref().map(Path::new);
    let checkpoint_path = options.dispatch_index_checkpoint.as_deref().map(Path::new);
    let (index, cache_status, checkpoint_status) = index_replay_dispatches_with_cache(
        machine,
        &options.loaded.replay,
        &options.rom_sha256,
        AceDispatchIndexOptions {
            instruction_limit_per_frame: options.instruction_limit_per_frame,
            frame_driver: options.frame_driver,
            sites: &sites,
            max_events: MAX_ACE_SEARCH_ANCHOR_EVENTS,
            cache_path,
            checkpoint_path,
            checkpoint_interval: options.dispatch_index_checkpoint_interval,
        },
    )
    .map_err(|error| format!("Baseline dispatch indexing failed: {error}"))?;
    let level_coverage = ace_level_coverage_report(Some(index.level_coverage), options);
    if options.require_all_levels && !level_coverage.full_32_level_route {
        return Err(format!(
            "--require-all-levels rejected the baseline: observed {}/{} canonical levels; missing={:?}",
            level_coverage.observed_level_count,
            level_coverage.required_level_count,
            level_coverage.missing_levels,
        ));
    }
    let (anchors, anchor_events_observed, anchors_omitted) = select_ace_dispatch_anchors(
        &index,
        &options.target_candidates,
        options.branch_frame,
        options.branch_end_frame,
        lookback,
        options.depth,
        options.anchor_limit,
    );
    let anchors_selected = anchors.len();
    let anchor_index_coverage_status = ace_anchor_index_coverage_status(&index);
    Ok((
        anchors,
        AceSearchAnchorSearchReport {
            lookback_frames: lookback,
            anchor_limit: options.anchor_limit,
            anchor_events_observed,
            anchor_index_omitted_events: index.omitted_events,
            anchor_index_events_retained: index.events.len(),
            anchor_index_duplicate_events_omitted: index.duplicate_events_omitted,
            anchor_index_capacity_events_dropped: index.capacity_events_dropped,
            anchor_index_capacity_events_evicted: index.capacity_events_evicted,
            anchor_index_capacity_truncated: index.capacity_events_dropped != 0
                || index.capacity_events_evicted != 0,
            anchor_index_coverage_status,
            anchor_index_cache_status: cache_status.label(),
            anchor_index_checkpoint_status: checkpoint_status.label(),
            anchor_index_checkpoint_interval: options.dispatch_index_checkpoint_interval,
            anchor_schedule_coverage_status: if !level_coverage.full_32_level_route {
                "incomplete_route_coverage"
            } else if index.capacity_events_dropped != 0 || index.capacity_events_evicted != 0 {
                "incomplete_anchor_index_capacity"
            } else if anchors_omitted != 0 {
                "incomplete_anchor_limit"
            } else {
                "complete_anchor_schedule"
            },
            anchor_index_course_identities_retained: index.course_identities_retained,
            anchor_index_site_buckets_retained: index.site_buckets_retained,
            anchors_selected,
            anchors_omitted,
            selection_policy: ACE_SEARCH_ANCHOR_SELECTION_POLICY,
            branch_budget: options.anchor_branch_budget,
            estimated_branches_per_anchor: estimated_ace_search_branches(
                options.depth,
                options.beam_width,
                smb1_search_candidates().len(),
            ),
            anchors_searched: 0,
            anchors_skipped_by_budget: 0,
            level_coverage,
        },
    ))
}

fn require_complete_anchor_schedule(
    options: &AceSearchCliOptions,
    anchors: &[AceSearchDispatchAnchor],
    anchor_search: &AceSearchAnchorSearchReport,
) -> Result<(), String> {
    if !options.require_complete_anchor_schedule {
        return Ok(());
    }
    let estimated_per_anchor = anchor_search.estimated_branches_per_anchor;
    let searchable_anchor_count =
        (options.anchor_branch_budget / estimated_per_anchor).min(anchors.len());
    let status = ace_anchor_schedule_coverage_status(anchor_search);
    if status != "complete_anchor_schedule" || searchable_anchor_count < anchors.len() {
        return Err(format!(
            "--require-complete-anchor-schedule rejected the bounded plan: status={status} anchors_selected={} anchors_omitted={} searchable_by_budget={}/{}; increase --anchor-limit/--anchor-branch-budget or remove the fail-closed requirement",
            anchors.len(),
            anchor_search.anchors_omitted,
            searchable_anchor_count,
            anchors.len(),
        ));
    }
    Ok(())
}

fn execute_ace_search_nrom_anchored(
    args: &[String],
    rom_bytes: &[u8],
    options: &AceSearchCliOptions,
    mut machine: nes_core::NesMachine,
) -> Result<(AceSearchReport, usize), String> {
    let lookback = options
        .anchor_lookback
        .ok_or_else(|| "anchored ACE search requires --anchor-lookback".to_string())?;
    let (anchors, mut anchor_search) = build_ace_anchor_schedule(&mut machine, options, lookback)?;
    require_complete_anchor_schedule(options, &anchors, &anchor_search)?;

    if anchors.is_empty() {
        let best_window = empty_ace_search_window(options.branch_frame);
        let report = build_ace_search_report(
            rom_bytes,
            options,
            AceSearchScanResult {
                best_window,
                best_window_index: 0,
                windows: vec![empty_ace_search_window(options.branch_frame)],
                scan_search_stats: SearchStats::default(),
                scan_expanded: 0,
                candidate_replay_path: None,
                search_scope: "dispatch_anchored_horizon_no_baseline_anchor",
                anchor_search: Some(anchor_search),
            },
        );
        return Ok((report, 0));
    }

    let anchor_run = run_ace_anchor_windows(machine, options, &anchors)?;
    anchor_search.anchors_searched = anchor_run.anchors_searched;
    anchor_search.anchors_skipped_by_budget = anchor_run.anchors_skipped_by_budget;
    anchor_search.anchor_schedule_coverage_status =
        ace_anchor_schedule_coverage_status(&anchor_search);
    let candidate_replay_path = write_ace_search_candidate_replay(
        args,
        options,
        &anchor_run.checkpoint,
        &anchor_run.best_window,
        &anchor_run.best_selected_inputs,
    )?;
    let report = build_ace_search_report(
        rom_bytes,
        options,
        AceSearchScanResult {
            best_window: anchor_run.best_window,
            best_window_index: anchor_run.best_window_index,
            windows: anchor_run.windows,
            scan_search_stats: anchor_run.scan_search_stats,
            scan_expanded: anchor_run.scan_expanded,
            candidate_replay_path,
            search_scope: "dispatch_anchored_horizon",
            anchor_search: Some(anchor_search),
        },
    );
    Ok((report, anchor_run.scan_expanded))
}

struct AceAnchorWindowRun {
    best_window: AceSearchWindowReport,
    best_window_index: usize,
    windows: Vec<AceSearchWindowReport>,
    scan_search_stats: SearchStats,
    scan_expanded: usize,
    checkpoint: nes_core::NesMachine,
    best_selected_inputs: Vec<FrameInput>,
    anchors_searched: usize,
    anchors_skipped_by_budget: usize,
}

fn run_ace_anchor_windows(
    machine: nes_core::NesMachine,
    options: &AceSearchCliOptions,
    anchors: &[AceSearchDispatchAnchor],
) -> Result<AceAnchorWindowRun, String> {
    let estimated_per_anchor = estimated_ace_search_branches(
        options.depth,
        options.beam_width,
        smb1_search_candidates().len(),
    );
    let anchors_to_search_count =
        (options.anchor_branch_budget / estimated_per_anchor).min(anchors.len());
    if anchors_to_search_count == 0 {
        return Err("anchored ACE branch budget retained no searchable anchor".to_string());
    }
    let anchors_to_search = &anchors[..anchors_to_search_count];
    let first_branch_frame = anchors_to_search[0].branch_frame;
    let mut checkpoint = machine_at_replay_frame_with_frame_driver(
        machine,
        &options.loaded.replay,
        first_branch_frame,
        options.instruction_limit_per_frame,
        options.frame_driver,
    )
    .map_err(|error| format!("Anchor checkpoint materialization failed: {error}"))?;
    let mut current_frame = first_branch_frame;
    let mut windows: Vec<AceSearchWindowReport> = Vec::with_capacity(anchors_to_search.len());
    let mut expanded = 0_usize;
    let mut scan_search_stats = SearchStats::default();
    let mut best_window_index = 0_usize;
    let mut best_selected_inputs = Vec::new();
    let mut best_score = u64::MAX;

    for (anchor_index, anchor) in anchors_to_search.iter().enumerate() {
        if anchor_index != 0 {
            advance_smb1_checkpoint(
                &mut checkpoint,
                &options.loaded.replay,
                current_frame,
                anchor.branch_frame,
                options.instruction_limit_per_frame,
                options.frame_driver,
            )?;
            current_frame = anchor.branch_frame;
        }
        let (result, mut window) = execute_ace_search_window(
            &checkpoint,
            options,
            anchor.branch_frame,
            anchor.horizon_frames,
            false,
        )?;
        window.anchor = Some(anchor.clone());
        expanded = expanded.saturating_add(result.expanded);
        accumulate_search_stats(&mut scan_search_stats, result.stats);
        if windows.is_empty()
            || window.selected_score < best_score
            || (window.selected_score == best_score
                && anchor.anchor_frame
                    < windows[best_window_index]
                        .anchor
                        .as_ref()
                        .map_or(usize::MAX, |value| value.anchor_frame))
        {
            best_score = window.selected_score;
            best_window_index = windows.len();
            best_selected_inputs.clone_from(&result.ranked_candidates[0].inputs);
        }
        windows.push(window);
    }

    let best_window = windows
        .get(best_window_index)
        .ok_or_else(|| "anchored ACE search retained no window".to_string())?
        .clone();
    Ok(AceAnchorWindowRun {
        best_window,
        best_window_index,
        windows,
        scan_search_stats,
        scan_expanded: expanded,
        checkpoint,
        best_selected_inputs,
        anchors_searched: anchors_to_search_count,
        anchors_skipped_by_budget: anchors.len().saturating_sub(anchors_to_search_count),
    })
}

fn ace_search_dispatch_sites(
    candidates: &[AceSearchTargetProvenance],
) -> Vec<AceSearchDispatchSite> {
    let mut sites = Vec::new();
    for candidate in candidates {
        let site = AceSearchDispatchSite {
            call_address: candidate.call_address,
            helper_address: candidate.helper_address,
            table_address: candidate.table_address,
        };
        if !sites.contains(&site) {
            sites.push(site);
        }
    }
    sites
}

fn nearest_ace_manifest_candidate<'a>(
    event: &AceSearchDispatchAnchorEvent,
    candidates: &'a [AceSearchTargetProvenance],
) -> Option<(&'a AceSearchTargetProvenance, u8)> {
    let mut best: Option<(&AceSearchTargetProvenance, u8)> = None;
    for candidate in candidates {
        if candidate.call_address != event.call_address
            || candidate.helper_address != event.helper_address
            || candidate.table_address != event.table_address
        {
            continue;
        }
        let Ok(target_index) = u8::try_from(candidate.table_index) else {
            continue;
        };
        let distance = event.table_index.abs_diff(target_index);
        let replaces = best.is_none_or(|(current, current_distance)| {
            distance < current_distance
                || (distance == current_distance && candidate.candidate_id < current.candidate_id)
        });
        if replaces {
            best = Some((candidate, distance));
        }
    }
    best
}

fn select_ace_dispatch_anchors(
    index: &AceSearchDispatchIndex,
    candidates: &[AceSearchTargetProvenance],
    branch_frame: usize,
    branch_end_frame: usize,
    lookback: usize,
    depth: usize,
    anchor_limit: usize,
) -> (Vec<AceSearchDispatchAnchor>, usize, usize) {
    let mut best_by_identity = std::collections::HashMap::new();
    let mut anchor_events_observed = 0_usize;
    for event in &index.events {
        if event.input_frame < branch_frame || event.input_frame > branch_end_frame {
            continue;
        }
        let Some((candidate, distance)) = nearest_ace_manifest_candidate(event, candidates) else {
            continue;
        };
        anchor_events_observed = anchor_events_observed.saturating_add(1);
        let requested_horizon = lookback.saturating_add(1).min(depth);
        let horizon_frames = requested_horizon.min(event.input_frame.saturating_add(1));
        let branch_frame = event
            .input_frame
            .saturating_add(1)
            .saturating_sub(horizon_frames);
        let anchor = AceSearchDispatchAnchor {
            anchor_id: 0,
            anchor_frame: event.input_frame,
            branch_frame,
            horizon_frames,
            candidate_id: candidate.candidate_id.clone(),
            target_index: candidate.table_index,
            raw_target: candidate.raw_target,
            baseline_selector_distance: distance,
            dispatch: *event,
        };
        let key = (
            event.smb1_context.world_number,
            event.smb1_context.level_number,
            event.smb1_context.area_number,
            event.smb1_context.area_type,
            candidate.call_address,
            candidate.helper_address,
            candidate.table_address,
            candidate.candidate_id.clone(),
            event.table_index,
            event.target_pc,
        );
        let replaces =
            best_by_identity
                .get(&key)
                .is_none_or(|current: &AceSearchDispatchAnchor| {
                    distance < current.baseline_selector_distance
                        || (distance == current.baseline_selector_distance
                            && event.input_frame < current.anchor_frame)
                });
        if replaces {
            best_by_identity.insert(key, anchor);
        }
    }
    let mut anchors = best_by_identity.into_values().collect::<Vec<_>>();
    anchors.sort_by(|left, right| {
        left.anchor_frame
            .cmp(&right.anchor_frame)
            .then_with(|| {
                left.baseline_selector_distance
                    .cmp(&right.baseline_selector_distance)
            })
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    let (anchors, anchors_omitted) = cap_ace_dispatch_anchors(&anchors, anchor_limit);
    (anchors, anchor_events_observed, anchors_omitted)
}

fn cap_ace_dispatch_anchors(
    anchors: &[AceSearchDispatchAnchor],
    anchor_limit: usize,
) -> (Vec<AceSearchDispatchAnchor>, usize) {
    let all_anchor_count = anchors.len();
    let mut course_representatives = Vec::new();
    for index in 0..anchors.len() {
        let course = ace_anchor_course_key(&anchors[index]);
        if let Some(existing_index) = course_representatives
            .iter()
            .position(|&existing| ace_anchor_course_key(&anchors[existing]) == course)
        {
            let existing = course_representatives[existing_index];
            if ace_anchor_is_better(&anchors[index], &anchors[existing]) {
                course_representatives[existing_index] = index;
            }
        } else {
            course_representatives.push(index);
        }
    }
    course_representatives.sort_by(|&left, &right| {
        anchors[left]
            .anchor_frame
            .cmp(&anchors[right].anchor_frame)
            .then_with(|| anchors[left].candidate_id.cmp(&anchors[right].candidate_id))
    });
    let mut selected_indices = course_representatives
        .into_iter()
        .take(anchor_limit)
        .collect::<Vec<_>>();
    if selected_indices.len() < anchor_limit {
        for index in 0..anchors.len() {
            if selected_indices.len() >= anchor_limit {
                break;
            }
            if !selected_indices.contains(&index) {
                selected_indices.push(index);
            }
        }
    }
    selected_indices.sort_by(|&left, &right| {
        anchors[left]
            .anchor_frame
            .cmp(&anchors[right].anchor_frame)
            .then_with(|| anchors[left].candidate_id.cmp(&anchors[right].candidate_id))
    });
    let mut selected = selected_indices
        .into_iter()
        .map(|index| anchors[index].clone())
        .collect::<Vec<_>>();
    let anchors_omitted = all_anchor_count.saturating_sub(selected.len());
    for (anchor_id, anchor) in selected.iter_mut().enumerate() {
        anchor.anchor_id = anchor_id;
    }
    (selected, anchors_omitted)
}

fn ace_anchor_course_key(anchor: &AceSearchDispatchAnchor) -> (u8, u8, u8, u8) {
    let context = anchor.dispatch.smb1_context;
    (
        context.world_number,
        context.level_number,
        context.area_number,
        context.area_type,
    )
}

fn ace_anchor_is_better(
    candidate: &AceSearchDispatchAnchor,
    current: &AceSearchDispatchAnchor,
) -> bool {
    candidate
        .baseline_selector_distance
        .cmp(&current.baseline_selector_distance)
        .then_with(|| candidate.anchor_frame.cmp(&current.anchor_frame))
        .then_with(|| candidate.candidate_id.cmp(&current.candidate_id))
        .is_lt()
}

fn empty_ace_search_window(branch_frame: usize) -> AceSearchWindowReport {
    AceSearchWindowReport {
        branch_frame,
        baseline_replacement_frames: 0,
        selected_candidate_rank: 0,
        selected_score: 100_000,
        selected_evidence: AceSearchEvidence::default(),
        selected_ace_discovery_status: "not_found_in_bounded_search",
        selected_oper_mode_task_write_status: "no_write_observed",
        search_stats: SearchStats::default(),
        retained_candidates: Vec::new(),
        retained_candidates_omitted: 0,
        anchor: None,
    }
}

fn execute_ace_search_nrom(
    args: &[String],
    rom_bytes: &[u8],
    options: &AceSearchCliOptions,
) -> Result<(AceSearchReport, usize), String> {
    let machine =
        load_machine_for_cli(&args[2]).map_err(|error| format!("ROM load failed: {error}"))?;
    if machine.cartridge.header.mapper != 0 {
        return Err(format!(
            "ace-search-nrom requires mapper 0, found {}",
            machine.cartridge.header.mapper
        ));
    }
    if options.anchor_lookback.is_some() {
        return execute_ace_search_nrom_anchored(args, rom_bytes, options, machine);
    }
    let branch_frames = bounded_ace_search_frames(
        options.branch_frame,
        options.branch_end_frame,
        options.branch_stride,
    )?;
    let first_branch_frame = branch_frames[0];
    let mut checkpoint = machine_at_replay_frame_with_frame_driver(
        machine,
        &options.loaded.replay,
        first_branch_frame,
        options.instruction_limit_per_frame,
        options.frame_driver,
    )
    .map_err(|error| format!("Checkpoint materialization failed: {error}"))?;
    let mut current_frame = first_branch_frame;
    let mut windows: Vec<AceSearchWindowReport> = Vec::with_capacity(branch_frames.len());
    let mut expanded = 0_usize;
    let mut scan_search_stats = SearchStats::default();
    let mut best_window_index = 0_usize;
    let mut best_selected_inputs = Vec::new();
    let mut best_score = u64::MAX;

    for (window_index, branch_frame) in branch_frames.iter().copied().enumerate() {
        if window_index != 0 {
            advance_smb1_checkpoint(
                &mut checkpoint,
                &options.loaded.replay,
                current_frame,
                branch_frame,
                options.instruction_limit_per_frame,
                options.frame_driver,
            )?;
            current_frame = branch_frame;
        }
        let (result, window) = execute_ace_search_window(
            &checkpoint,
            options,
            branch_frame,
            options.depth,
            branch_frames.len() == 1,
        )?;
        expanded = expanded.saturating_add(result.expanded);
        accumulate_search_stats(&mut scan_search_stats, result.stats);
        if windows.is_empty()
            || window.selected_score < best_score
            || (window.selected_score == best_score
                && branch_frame < windows[best_window_index].branch_frame)
        {
            best_score = window.selected_score;
            best_window_index = windows.len();
            best_selected_inputs.clone_from(&result.ranked_candidates[0].inputs);
        }
        windows.push(window);
    }

    let best_window = windows
        .get(best_window_index)
        .ok_or_else(|| "ACE checkpoint scan retained no window".to_string())?
        .clone();
    let candidate_replay_path = write_ace_search_candidate_replay(
        args,
        options,
        &checkpoint,
        &best_window,
        &best_selected_inputs,
    )?;
    let report = build_ace_search_report(
        rom_bytes,
        options,
        AceSearchScanResult {
            best_window,
            best_window_index,
            windows,
            scan_search_stats,
            scan_expanded: expanded,
            candidate_replay_path,
            search_scope: if branch_frames.len() == 1 {
                "single_checkpoint"
            } else {
                "bounded_checkpoint_scan"
            },
            anchor_search: None,
        },
    );
    Ok((report, expanded))
}

fn write_ace_search_candidate_replay(
    args: &[String],
    options: &AceSearchCliOptions,
    checkpoint: &nes_core::NesMachine,
    best_window: &AceSearchWindowReport,
    best_selected_inputs: &[FrameInput],
) -> Result<Option<String>, String> {
    let output = option_value(args, "--output");
    let Some(output) = output else {
        return Ok(None);
    };
    let inputs = splice_candidate_inputs(
        &options.loaded.replay,
        best_window.branch_frame,
        best_selected_inputs,
    );
    let replay = branch_replay_for_inputs(
        &options.loaded.replay,
        inputs,
        options.rom_sha256,
        options.mode,
        &checkpoint.cartridge,
    );
    write_optional_replay(Some(output.as_str()), &replay)
        .map_err(|error| format!("Candidate replay write failed: {error}"))?;
    Ok(Some(output))
}

fn build_ace_search_report(
    rom_bytes: &[u8],
    options: &AceSearchCliOptions,
    scan: AceSearchScanResult,
) -> AceSearchReport {
    let AceSearchScanResult {
        best_window,
        best_window_index,
        windows,
        scan_search_stats,
        scan_expanded,
        candidate_replay_path,
        search_scope,
        anchor_search,
    } = scan;
    let coverage_status = anchor_search.as_ref().map_or(
        "bounded_checkpoint_scan",
        ace_anchor_schedule_coverage_status,
    );
    let search_result_scope =
        ace_search_result_scope(best_window.selected_ace_discovery_status, coverage_status);
    AceSearchReport {
        schema: ACE_SEARCH_SCHEMA,
        schema_version: ACE_SEARCH_SCHEMA_VERSION,
        rom_sha256: nes_cartridge::Cartridge::compute_sha256(rom_bytes),
        source_sha256: hex_bytes(&options.loaded.source_sha256),
        movie_format: movie_format_label(options.loaded.format),
        legality_mode: legality_mode_label(options.mode),
        frame_phase: options.frame_driver.phase_summary(),
        branch_frame: best_window.branch_frame,
        branch_end_frame: options.branch_end_frame,
        branch_stride: options.branch_stride,
        search_scope,
        window_count: windows.len(),
        best_window_index,
        windows,
        anchor_search,
        coverage_status,
        search_result_scope,
        scan_search_stats,
        scan_expanded,
        depth: options.depth,
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        instruction_limit_per_frame: options.instruction_limit_per_frame,
        candidate_palette_size: smb1_search_candidates().len(),
        candidate_target_map: options
            .target_addresses
            .iter()
            .map(|address| format!("${address:04X}"))
            .collect(),
        target_addresses: options.target_addresses.clone(),
        target_selection: options.target_selection,
        target_manifest_sha256: options.target_manifest_sha256.clone(),
        target_candidates: options.target_candidates.clone(),
        target_hit_attribution: options.target_hit_attribution,
        rarity_policy: ACE_SEARCH_RARITY_POLICY,
        discovery_frequency_status: ACE_SEARCH_FREQUENCY_STATUS,
        baseline_replacement_frames: best_window.baseline_replacement_frames,
        selected_candidate_rank: best_window.selected_candidate_rank,
        selected_score: best_window.selected_score,
        selected_evidence: best_window.selected_evidence,
        selected_ace_discovery_status: best_window.selected_ace_discovery_status,
        selected_oper_mode_task_write_status: best_window.selected_oper_mode_task_write_status,
        search_stats: best_window.search_stats,
        retained_candidates: best_window.retained_candidates,
        retained_candidates_omitted: best_window.retained_candidates_omitted,
        speedrun_route_status: "not_evaluated_by_ace_search",
        applicability: "diagnostic_only_legal_input_no_cartridge_swap_bounded_search",
        promotion: "no_record_promotion_from_ace_discovery_search",
        candidate_replay_path,
    }
}

fn execute_ace_search_window(
    checkpoint: &nes_core::NesMachine,
    options: &AceSearchCliOptions,
    branch_frame: usize,
    depth: usize,
    retain_full_frontier: bool,
) -> Result<(search_harness::AceSearchResult, AceSearchWindowReport), String> {
    let baseline_window = validate_ace_baseline(
        &options.loaded.replay,
        &options.rom_sha256,
        branch_frame,
        depth,
        options.mode,
    )
    .map_err(|error| format!("Baseline validation failed at frame {branch_frame}: {error}"))?;
    let config = SearchConfig {
        candidates: smb1_search_candidates(),
        depth,
        beam_width: options.beam_width,
        instruction_limit_per_frame: options.instruction_limit_per_frame,
        legality_mode: options.mode,
        target_score: Some(0),
        baseline_inputs: Some(baseline_window.clone()),
        exploration_slots: options.exploration_slots,
        frame_driver: options.frame_driver,
    };
    let result = search_ace_with_targets(
        checkpoint.clone(),
        &config,
        &options.target_addresses,
        ace_search_objective,
    )
    .map_err(|error| format!("ACE candidate search failed at frame {branch_frame}: {error}"))?;
    let retention_limit = if retain_full_frontier {
        result.ranked_candidates.len()
    } else {
        MAX_ACE_SEARCH_WINDOW_RETENTION
    };
    let window = ace_search_window_report(
        &result,
        branch_frame,
        baseline_window.len(),
        options.mode,
        retention_limit,
    )?;
    Ok((result, window))
}

fn accumulate_search_stats(total: &mut SearchStats, current: SearchStats) {
    total.generated = total.generated.saturating_add(current.generated);
    total.state_duplicates = total
        .state_duplicates
        .saturating_add(current.state_duplicates);
    total.beam_pruned = total.beam_pruned.saturating_add(current.beam_pruned);
    total.exploration_retained = total
        .exploration_retained
        .saturating_add(current.exploration_retained);
    total.max_frontier = total.max_frontier.max(current.max_frontier);
    total.depths_completed = total
        .depths_completed
        .saturating_add(current.depths_completed);
}

fn ace_search_nrom_command(args: &[String]) -> ExitCode {
    if args.len() < 6 {
        eprintln!(
            "Usage: search-harness ace-search-nrom <rom> <baseline.fm2|baseline.replay|baseline.fcm|baseline.bk2> <branch-frame> <depth> [--branch-end N --branch-stride N] [--target-address 0xADDR]... | [--candidate-manifest manifest.json [--candidate-id ID]...] [--anchor-lookback N --anchor-limit N --anchor-branch-budget N --dispatch-index-cache path [--dispatch-index-checkpoint path] [--dispatch-index-checkpoint-interval N]] [--require-all-levels] [--require-complete-anchor-schedule] [--beam N] [--exploration-slots N] [--instruction-limit-per-frame N] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--json report.json] [--output candidate.nesreplay] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let options = match parse_ace_search_cli_options(args, &rom_bytes) {
        Ok(options) => options,
        Err(error) => return report_error(&error),
    };
    let (report, expanded) = match execute_ace_search_nrom(args, &rom_bytes, &options) {
        Ok(result) => result,
        Err(error) => return report_error(&error),
    };
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("ACE search JSON write failed: {error}"));
        }
    }
    let anchor_summary = report.anchor_search.as_ref().map_or_else(
        || "none".to_string(),
        |anchor_search| {
            format!(
                "lookback={} scheduled={} searched={} skipped_by_budget={} budget={} index_omitted={} index_duplicates={} index_capacity_dropped={} index_capacity_evicted={} index_retained={} index_courses={} index_buckets={} index_status={} cache_status={} checkpoint_status={} checkpoint_interval={} schedule_status={} level_coverage={}/{} measured={} route={}",
                anchor_search.lookback_frames,
                anchor_search.anchors_selected,
                anchor_search.anchors_searched,
                anchor_search.anchors_skipped_by_budget,
                anchor_search.branch_budget,
                anchor_search.anchor_index_omitted_events,
                anchor_search.anchor_index_duplicate_events_omitted,
                anchor_search.anchor_index_capacity_events_dropped,
                anchor_search.anchor_index_capacity_events_evicted,
                anchor_search.anchor_index_events_retained,
                anchor_search.anchor_index_course_identities_retained,
                anchor_search.anchor_index_site_buckets_retained,
                anchor_search.anchor_index_coverage_status,
                anchor_search.anchor_index_cache_status,
                anchor_search.anchor_index_checkpoint_status,
                anchor_search.anchor_index_checkpoint_interval,
                anchor_search.anchor_schedule_coverage_status,
                anchor_search.level_coverage.observed_level_count,
                anchor_search.level_coverage.required_level_count,
                anchor_search.level_coverage.coverage_measured,
                anchor_search.level_coverage.route_class,
            )
        },
    );
    println!(
        "schema={} schema_version={} branch_frame={} branch_end_frame={} branch_stride={} window_count={} search_scope={} coverage_status={} search_result_scope={} depth={} beam={} expanded={} selected_score={} ace_discovery_status={} oper_mode_task_write_status={} oper_mode_task_writes={} oper_mode_task_changes={} target_selection={} target_manifest_sha256={} target_addresses={:?} target_candidate_ids={:?} target_hit_attribution={} speedrun_route_status={} rarity_policy={} frequency_status={} anchor_search=[{}] legality={} output={}",
        report.schema,
        report.schema_version,
        report.branch_frame,
        report.branch_end_frame,
        report.branch_stride,
        report.window_count,
        report.search_scope,
        report.coverage_status,
        report.search_result_scope,
        report.depth,
        report.beam_width,
        expanded,
        report.selected_score,
        report.selected_ace_discovery_status,
        report.selected_oper_mode_task_write_status,
        report.selected_evidence.oper_mode_task_write_count,
        report.selected_evidence.oper_mode_task_value_change_count,
        report.target_selection,
        report.target_manifest_sha256.as_deref().unwrap_or("none"),
        report.target_addresses,
        report
            .target_candidates
            .iter()
            .map(|candidate| candidate.candidate_id.as_str())
            .collect::<Vec<_>>(),
        report.target_hit_attribution,
        report.speedrun_route_status,
        report.rarity_policy,
        report.discovery_frequency_status,
        anchor_summary,
        report.legality_mode,
        report.candidate_replay_path.as_deref().unwrap_or("none"),
    );
    ExitCode::SUCCESS
}

fn ace_search_candidate_report(
    candidate: &AceSearchCandidate,
    candidate_rank: usize,
    branch_frame: usize,
    mode: LegalityMode,
) -> AceSearchCandidateReport {
    AceSearchCandidateReport {
        candidate_rank,
        score: candidate.score,
        replacement_frames: candidate.inputs.len(),
        replacement_inputs: candidate
            .inputs
            .iter()
            .enumerate()
            .map(|(index, input)| AceSearchInputReport {
                replacement_index: index,
                absolute_frame: branch_frame.saturating_add(index),
                port1: input.port1,
                port2: input.port2,
                legal_under_policy: mode.is_valid(input.port1) && mode.is_valid(input.port2),
            })
            .collect(),
        ace_discovery_status: candidate.evidence.discovery_status(),
        oper_mode_task_write_status: candidate.evidence.oper_mode_task_write_status(),
        evidence: candidate.evidence,
    }
}

fn ace_search_window_report(
    result: &search_harness::AceSearchResult,
    branch_frame: usize,
    baseline_replacement_frames: usize,
    legality_mode: LegalityMode,
    retention_limit: usize,
) -> Result<AceSearchWindowReport, String> {
    let Some(selected) = result.ranked_candidates.first() else {
        return Err("ACE candidate search retained no route".to_string());
    };
    let retained_count = result.ranked_candidates.len();
    let retained_candidates = result
        .ranked_candidates
        .iter()
        .take(retention_limit)
        .enumerate()
        .map(|(index, candidate)| {
            ace_search_candidate_report(candidate, index + 1, branch_frame, legality_mode)
        })
        .collect();
    Ok(AceSearchWindowReport {
        branch_frame,
        baseline_replacement_frames,
        selected_candidate_rank: 1,
        selected_score: selected.score,
        selected_evidence: selected.evidence,
        selected_ace_discovery_status: selected.evidence.discovery_status(),
        selected_oper_mode_task_write_status: selected.evidence.oper_mode_task_write_status(),
        search_stats: result.stats,
        retained_candidates,
        retained_candidates_omitted: retained_count.saturating_sub(retention_limit),
        anchor: None,
    })
}

fn splice_candidate_inputs(
    baseline: &nes_core::Replay,
    branch_frame: usize,
    replacement: &[FrameInput],
) -> Vec<FrameInput> {
    let replacement_end = branch_frame
        .saturating_add(replacement.len())
        .min(baseline.inputs.len());
    let mut inputs = Vec::with_capacity(
        branch_frame
            .saturating_add(replacement.len())
            .saturating_add(baseline.inputs.len().saturating_sub(replacement_end)),
    );
    inputs.extend_from_slice(&baseline.inputs[..branch_frame.min(baseline.inputs.len())]);
    inputs.extend_from_slice(replacement);
    inputs.extend_from_slice(&baseline.inputs[replacement_end..]);
    inputs
}

fn measure_smb1_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!(
            "Usage: search-harness measure-smb1 <rom> <replay|fm2|fcm|bk2> [--level <world>:<area>] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--json <report.json>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let mode = legality_mode(args);
    let loaded = match load_movie_for_cli(&args[3], &rom_bytes, mode) {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("Movie load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let mut machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => {
            eprintln!("ROM load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let target_level = match parse_smb1_level(args) {
        Ok(level) => level,
        Err(error) => {
            eprintln!("Invalid SMB1 level selector: {error}");
            return ExitCode::FAILURE;
        }
    };
    let frame_driver = match parse_smb1_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => {
            eprintln!("Invalid frame phase: {error}");
            return ExitCode::FAILURE;
        }
    };
    let initial_state_provenance =
        Smb1InitialStateProvenance::from(&loaded.initial_state_provenance);
    let measurement = match target_level {
        Some((world, area)) => measure_smb1_replay_for_level_with_frame_driver_and_provenance(
            &mut machine,
            &loaded.replay,
            &rom_sha256,
            &loaded.source_sha256,
            2_000_000,
            Smb1LevelIdentity { world, area },
            &initial_state_provenance,
            frame_driver,
        ),
        None => measure_smb1_replay_with_frame_driver_and_provenance(
            &mut machine,
            &loaded.replay,
            &rom_sha256,
            &loaded.source_sha256,
            2_000_000,
            &initial_state_provenance,
            frame_driver,
        ),
    };
    let report = match measurement {
        Ok(report) => report,
        Err(error) => {
            eprintln!("SMB1 measurement failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    println_smb1_report(&format!("{:?}", loaded.format), &report);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            eprintln!("Timing report write failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    if report.frames_from_level_start_to_endpoint.is_some()
        && report
            .finish_variant
            .is_some_and(Smb1FinishVariant::is_comparable)
    {
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "SMB1 measurement did not observe a comparable configured endpoint (profile={} variant={})",
            report.endpoint_profile.as_str(),
            report
                .finish_variant
                .map_or_else(|| "unavailable".to_string(), |value| format!("{value:?}"))
        );
        ExitCode::FAILURE
    }
}

fn measure_smb1_run_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!(
            "Usage: search-harness measure-smb1-run <rom> <replay|fm2|fcm|bk2> [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--json <report.json>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let mode = legality_mode(args);
    let loaded = match load_movie_for_cli(&args[3], &rom_bytes, mode) {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("Movie load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let mut machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => {
            eprintln!("ROM load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let frame_driver = match parse_smb1_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => {
            eprintln!("Invalid frame phase: {error}");
            return ExitCode::FAILURE;
        }
    };
    let initial_state_provenance =
        Smb1InitialStateProvenance::from(&loaded.initial_state_provenance);
    let timeline = match measure_smb1_run_with_frame_driver_and_provenance(
        &mut machine,
        &loaded.replay,
        &rom_sha256,
        &loaded.source_sha256,
        2_000_000,
        &initial_state_provenance,
        frame_driver,
    ) {
        Ok(timeline) => timeline,
        Err(error) => {
            eprintln!("SMB1 full-run measurement failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    println_smb1_run_summary(&format!("{:?}", loaded.format), &timeline);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &timeline) {
            eprintln!("Full-run timeline write failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    if timeline.full_run_clear {
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "SMB1 full-run measurement failed closed at {:?}; source exhaustion or game over is not a clear",
            timeline.final_outcome
        );
        ExitCode::FAILURE
    }
}

fn compare_smb1_run_command(args: &[String]) -> ExitCode {
    if args.len() < 5 {
        eprintln!(
            "Usage: search-harness compare-smb1-run <rom> <maru-movie> <happylee-movie> [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--json <comparison.json>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let (comparison, maru_label, happylee_label) = match load_smb1_run_comparison(args) {
        Ok(comparison) => comparison,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };
    println_smb1_run_summary(&maru_label, &comparison.maru);
    println_smb1_run_summary(&happylee_label, &comparison.happylee);
    println!(
        "run-comparison=HappyLee_minus_Maru_clear_frames={} input_frames={} executed_frames={} executed_frame_count_close={} full_run_frame_count_close={} applied_initial_state_match={} embedded_initial_state_match={} initial_state_provenance_match={} full_run_clear={} final_endpoint_match={} frame_phase_match={} profile_version_match={} comparable={} complete={} warning={}",
        comparison
            .happylee_minus_maru_clear_frames
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison
            .happylee_minus_maru_input_frames
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison
            .happylee_minus_maru_executed_frames
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison.gates.executed_frame_count_close.is_pass(),
        comparison.gates.full_run_frame_count_close.is_pass(),
        comparison.gates.applied_initial_state_match.is_pass(),
        comparison.gates.embedded_initial_state_match.is_pass(),
        comparison.gates.initial_state_provenance_match.is_pass(),
        comparison.gates.full_run_clear.is_pass(),
        comparison.gates.final_endpoint_match.is_pass(),
        comparison.gates.frame_phase_match.is_pass(),
        comparison.gates.profile_version_match.is_pass(),
        comparison.gates.comparable.is_pass(),
        comparison.gates.complete.is_pass(),
        comparison
            .comparison_warning
            .as_deref()
            .unwrap_or("none")
    );
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &comparison) {
            eprintln!("Full-run comparison write failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    if comparison.gates.complete.is_pass() {
        ExitCode::SUCCESS
    } else {
        eprintln!("SMB1 full-run comparison did not pass all promotion gates");
        ExitCode::FAILURE
    }
}

fn compare_smb1_trace_command(args: &[String]) -> ExitCode {
    if args.len() < 5 {
        eprintln!(
            "Usage: search-harness compare-smb1-trace <rom> <maru-movie> <happylee-movie> [--start N] [--end N] [--radius N] [--json <comparison.json>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let start_frame = match parse_trace_u64_option(args, "--start", 0) {
        Ok(value) => value,
        Err(error) => return report_error(&error),
    };
    let end_frame = match parse_trace_u64_option(args, "--end", 4_095) {
        Ok(value) => value,
        Err(error) => return report_error(&error),
    };
    let context_radius = match parse_trace_usize_option(args, "--radius", 4) {
        Ok(value) if value <= MAX_SMB1_TRACE_CONTEXT_RADIUS => value,
        Ok(value) => {
            return report_error(&format!(
                "--radius {value} exceeds the maximum {MAX_SMB1_TRACE_CONTEXT_RADIUS}"
            ));
        }
        Err(error) => return report_error(&error),
    };
    if end_frame > MAX_SMB1_TRACE_END_FRAME {
        return report_error(&format!(
            "--end {end_frame} exceeds the maximum {MAX_SMB1_TRACE_END_FRAME}"
        ));
    }

    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let mode = legality_mode(args);
    let maru = match load_movie_for_cli(&args[3], &rom_bytes, mode) {
        Ok(movie) => movie,
        Err(error) => return report_error(&format!("Maru movie load failed: {error}")),
    };
    let happylee = match load_movie_for_cli(&args[4], &rom_bytes, mode) {
        Ok(movie) => movie,
        Err(error) => return report_error(&format!("HappyLee movie load failed: {error}")),
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let base_machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => return report_error(&format!("ROM load failed: {error}")),
    };
    let maru_initial_state_provenance =
        Smb1InitialStateProvenance::from(&maru.initial_state_provenance);
    let happylee_initial_state_provenance =
        Smb1InitialStateProvenance::from(&happylee.initial_state_provenance);
    let comparison = match compare_smb1_traces_with_provenance(
        &base_machine,
        &maru.replay,
        &happylee.replay,
        Smb1TraceRequest {
            rom_sha256,
            maru_source_sha256: maru.source_sha256,
            happylee_source_sha256: happylee.source_sha256,
            options: Smb1TraceOptions {
                start_frame,
                end_frame,
                context_radius,
            },
            instruction_limit_per_frame: 2_000_000,
        },
        &maru_initial_state_provenance,
        &happylee_initial_state_provenance,
    ) {
        Ok(comparison) => comparison,
        Err(error) => return report_error(&format!("SMB1 trace comparison failed: {error}")),
    };
    println_smb1_trace_summary(&comparison);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &comparison) {
            eprintln!("Trace comparison write failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    if comparison.matched_frames > 0 {
        ExitCode::SUCCESS
    } else {
        eprintln!("SMB1 trace comparison found no matching absolute PPU frames");
        ExitCode::FAILURE
    }
}

fn trace_smb1_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!(
            "Usage: search-harness trace-smb1 <rom> <replay|fm2|fcm|bk2> [--start N] [--end N] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--json <trace.json>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let start_frame = match parse_trace_u64_option(args, "--start", 0) {
        Ok(value) => value,
        Err(error) => return report_error(&error),
    };
    let end_frame = match parse_trace_u64_option(args, "--end", 4_095) {
        Ok(value) => value,
        Err(error) => return report_error(&error),
    };
    if end_frame > MAX_SMB1_TRACE_END_FRAME {
        return report_error(&format!(
            "--end {end_frame} exceeds the maximum {MAX_SMB1_TRACE_END_FRAME}"
        ));
    }

    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let mode = legality_mode(args);
    // The SMB1 latch phase, like every other smb1 command. This read
    // `parse_frame_driver` — the generic default — and an SMB1 route traced
    // through it is a different playthrough: tracing a route that completes
    // worlds one and two showed it running out of lives in 2-1 and returning
    // to the title screen, which was taken at face value until the phase was
    // noticed. A tool that silently reports a different game than the one the
    // route describes is worse than no tool.
    let frame_driver = match parse_smb1_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => return report_error(&format!("Invalid frame phase: {error}")),
    };
    let loaded = match load_movie_for_cli(&args[3], &rom_bytes, mode) {
        Ok(movie) => movie,
        Err(error) => return report_error(&format!("Movie load failed: {error}")),
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let base_machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => return report_error(&format!("ROM load failed: {error}")),
    };
    let initial_state_provenance =
        Smb1InitialStateProvenance::from(&loaded.initial_state_provenance);
    let trace = match trace_smb1_single_with_provenance_and_frame_driver(
        &base_machine,
        &loaded.replay,
        Smb1SingleTraceRequest {
            rom_sha256,
            source_sha256: loaded.source_sha256,
            options: Smb1TraceOptions {
                start_frame,
                end_frame,
                context_radius: 0,
            },
            instruction_limit_per_frame: 2_000_000,
        },
        &initial_state_provenance,
        frame_driver,
    ) {
        Ok(trace) => trace,
        Err(error) => return report_error(&format!("SMB1 single trace failed: {error}")),
    };
    println_smb1_single_trace_summary(&trace);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &trace) {
            eprintln!("Single trace write failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    if trace.metadata.captured_frames > 0 {
        ExitCode::SUCCESS
    } else {
        eprintln!("SMB1 single trace captured no requested absolute PPU frames");
        ExitCode::FAILURE
    }
}

fn trace_smb1_lineage_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!(
            "Usage: search-harness trace-smb1-lineage <rom> <replay|fm2|fcm|bk2> [--start N] [--end N] [--frame-phase exact|after-boundary:<scanline>:<dot>] [--json <lineage.json>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let start_frame = match parse_trace_u64_option(args, "--start", 0) {
        Ok(value) => value,
        Err(error) => return report_error(&error),
    };
    let end_frame = match parse_trace_u64_option(args, "--end", 4_095) {
        Ok(value) => value,
        Err(error) => return report_error(&error),
    };
    if end_frame > MAX_SMB1_TRACE_END_FRAME {
        return report_error(&format!(
            "--end {end_frame} exceeds the maximum {MAX_SMB1_TRACE_END_FRAME}"
        ));
    }

    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let mode = legality_mode(args);
    let frame_driver = match parse_smb1_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => return report_error(&format!("Invalid frame phase: {error}")),
    };
    let loaded = match load_movie_for_cli(&args[3], &rom_bytes, mode) {
        Ok(movie) => movie,
        Err(error) => return report_error(&format!("Movie load failed: {error}")),
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let base_machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => return report_error(&format!("ROM load failed: {error}")),
    };
    let initial_state_provenance =
        Smb1InitialStateProvenance::from(&loaded.initial_state_provenance);
    let report = match trace_smb1_lineage_with_provenance_and_frame_driver(
        &base_machine,
        &loaded.replay,
        Smb1LineageTraceRequest {
            rom_sha256,
            source_sha256: loaded.source_sha256,
            options: Smb1TraceOptions {
                start_frame,
                end_frame,
                context_radius: 0,
            },
            instruction_limit_per_frame: SMB1_INSTRUCTION_LIMIT_PER_FRAME,
        },
        &initial_state_provenance,
        frame_driver,
    ) {
        Ok(report) => report,
        Err(error) => return report_error(&format!("SMB1 lineage trace failed: {error}")),
    };
    println_smb1_lineage_summary(&report);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("SMB1 lineage trace write failed: {error}"));
        }
    }
    if report.metadata.last_absolute_frame >= start_frame
        && (report.metadata.last_absolute_frame >= end_frame || report.metadata.source_exhausted)
    {
        ExitCode::SUCCESS
    } else {
        eprintln!("SMB1 lineage trace did not reach the requested execution prefix");
        ExitCode::FAILURE
    }
}

fn println_smb1_lineage_summary(report: &search_harness::Smb1LineageTraceReport) {
    println!(
        "smb1-lineage=schema:{} version={} frames:{}-{} requested={} events={} writes={} first_consumers={} without_first_consumer={} instruction_fetch_consumers={} downstream_control_flow={} retained_event_replacements={} distinct_targets={} object_slot_write_mask=0x{:02x} object_field_write_mask=0x{:03x} events_truncated={} courses={} courses_truncated={} frame_phase={} source_exhausted={} last_frame={} parser_writes={} timer_writes={} course_writes={} mode_task_writes={} collision_writes={} object_writes={}",
        report.schema,
        report.schema_version,
        report.start_frame,
        report.end_frame,
        report.requested_frames,
        report.metadata.captured_events,
        report.summary.writes_observed,
        report.summary.first_consumers_observed,
        report.summary.writes_without_first_consumer,
        report.summary.first_consumer_instruction_fetches,
        report.summary.downstream_control_flow_observed,
        report.summary.retained_event_replacements,
        report.summary.distinct_targets_observed,
        report.summary.object_slot_write_mask,
        report.summary.object_field_write_mask,
        report.summary.events_truncated,
        report.courses.len(),
        report.courses_truncated,
        frame_phase_label(report.metadata.frame_phase),
        report.metadata.source_exhausted,
        report.metadata.last_absolute_frame,
        report.summary.domain_counts.parser_writes,
        report.summary.domain_counts.timer_writes,
        report.summary.domain_counts.course_state_writes,
        report.summary.domain_counts.mode_task_writes,
        report.summary.domain_counts.collision_latch_writes,
        report.summary.domain_counts.object_slot_writes,
    );
}

fn println_smb1_trace_summary(comparison: &Smb1TraceComparison) {
    println!(
        "trace-comparison=frames:{}-{} requested={} matched={} frame_rule_phase_matches={} input_stream_sha256_match={} maru_applied_initial_state={:?} maru_embedded_initial_state_sha256={} happylee_applied_initial_state={:?} happylee_embedded_initial_state_sha256={} first_frame_rule_phase_difference={} maru_captured={} happylee_captured={} maru_last={} happylee_last={} maru_source_exhausted={} happylee_source_exhausted={} first_source_frame={} first_input={} first_smb1_state={} first_ram={} first_core={} context_samples={}",
        comparison.start_frame,
        comparison.end_frame,
        comparison.requested_frames,
        comparison.matched_frames,
        comparison.frame_rule_phase_matches,
        comparison.input_stream_sha256_match,
        comparison.maru.initial_state_provenance.applied_initial_state,
        comparison
            .maru
            .initial_state_provenance
            .embedded_initial_state_sha256
            .as_deref()
            .unwrap_or("clean-reset/unspecified"),
        comparison.happylee.initial_state_provenance.applied_initial_state,
        comparison
            .happylee
            .initial_state_provenance
            .embedded_initial_state_sha256
            .as_deref()
            .unwrap_or("clean-reset/unspecified"),
        trace_pair_frame(comparison.first_frame_rule_phase_difference.as_ref()),
        comparison.maru.captured_frames,
        comparison.happylee.captured_frames,
        comparison.maru.last_absolute_frame,
        comparison.happylee.last_absolute_frame,
        comparison.maru.source_exhausted,
        comparison.happylee.source_exhausted,
        trace_pair_frame(comparison.first_source_frame_difference.as_ref()),
        trace_pair_frame(comparison.first_input_difference.as_ref()),
        trace_pair_frame(comparison.first_smb1_state_difference.as_ref()),
        trace_pair_frame(comparison.first_ram_difference.as_ref()),
        trace_pair_frame(comparison.first_core_state_difference.as_ref()),
        comparison.divergence_window.len(),
    );
}

fn println_smb1_single_trace_summary(trace: &Smb1SingleTraceReport) {
    println!(
        "trace-single=frames:{}-{} requested={} captured={} source_sha256={} applied_initial_state={:?} embedded_initial_state_sha256={} input_stream_sha256={} last={} source_exhausted={} startup_frames={} ram_init={} legality={} frame_phase={}",
        trace.start_frame,
        trace.end_frame,
        trace.requested_frames,
        trace.metadata.captured_frames,
        trace.metadata.source_sha256,
        trace
            .metadata
            .initial_state_provenance
            .applied_initial_state,
        trace
            .metadata
            .initial_state_provenance
            .embedded_initial_state_sha256
            .as_deref()
            .unwrap_or("clean-reset/unspecified"),
        trace.metadata.input_stream_sha256,
        trace.metadata.last_absolute_frame,
        trace.metadata.source_exhausted,
        trace.metadata.startup_frame_count,
        trace.metadata.ram_init_mode,
        trace.metadata.legality_mode,
        frame_phase_label(trace.metadata.frame_phase),
    );
}

fn trace_pair_frame(pair: Option<&Smb1TracePair>) -> String {
    pair.map_or_else(
        || "none".to_string(),
        |pair| pair.absolute_frame.to_string(),
    )
}

fn parse_trace_u64_option(args: &[String], option: &str, default: u64) -> Result<u64, String> {
    option_value(args, option).map_or(Ok(default), |value| {
        value
            .parse::<u64>()
            .map_err(|_| format!("{option} must be an unsigned integer"))
    })
}

fn parse_trace_usize_option(
    args: &[String],
    option: &str,
    default: usize,
) -> Result<usize, String> {
    option_value(args, option).map_or(Ok(default), |value| {
        value
            .parse::<usize>()
            .map_err(|_| format!("{option} must be a non-negative integer"))
    })
}

fn load_smb1_run_comparison(
    args: &[String],
) -> Result<(Smb1RunComparison, String, String), String> {
    let rom_bytes = read_file(&args[2], "ROM")?;
    let mode = legality_mode(args);
    let maru = load_movie_for_cli(&args[3], &rom_bytes, mode)
        .map_err(|error| format!("Maru movie load failed: {error}"))?;
    let happylee = load_movie_for_cli(&args[4], &rom_bytes, mode)
        .map_err(|error| format!("HappyLee movie load failed: {error}"))?;
    let frame_driver = parse_smb1_frame_driver(args)?;
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let base_machine =
        load_machine_for_cli(&args[2]).map_err(|error| format!("ROM load failed: {error}"))?;
    let maru_initial_state_provenance =
        Smb1InitialStateProvenance::from(&maru.initial_state_provenance);
    let happylee_initial_state_provenance =
        Smb1InitialStateProvenance::from(&happylee.initial_state_provenance);
    // Both full-run timelines are independent clean-reset replays of their own
    // source, so measure them concurrently and keep the error precedence.
    let (maru_timeline, happylee_timeline) = search_harness::parallel::join(
        || {
            let mut maru_machine = base_machine.clone();
            measure_smb1_run_with_frame_driver_and_provenance(
                &mut maru_machine,
                &maru.replay,
                &rom_sha256,
                &maru.source_sha256,
                2_000_000,
                &maru_initial_state_provenance,
                frame_driver,
            )
            .map_err(|error| format!("Maru SMB1 full-run measurement failed: {error}"))
        },
        || {
            let mut happylee_machine = base_machine.clone();
            measure_smb1_run_with_frame_driver_and_provenance(
                &mut happylee_machine,
                &happylee.replay,
                &rom_sha256,
                &happylee.source_sha256,
                2_000_000,
                &happylee_initial_state_provenance,
                frame_driver,
            )
            .map_err(|error| format!("HappyLee SMB1 full-run measurement failed: {error}"))
        },
    );
    let maru_timeline = maru_timeline?;
    let happylee_timeline = happylee_timeline?;
    let comparison = compare_smb1_runs(maru_timeline, happylee_timeline)
        .map_err(|error| format!("SMB1 full-run comparison failed: {error}"))?;
    Ok((
        comparison,
        format!("Maru/{:?}", maru.format),
        format!("HappyLee/{:?}", happylee.format),
    ))
}

fn println_smb1_run_summary(label: &str, timeline: &Smb1RunTimeline) {
    let flagpole_transition_pairs = timeline
        .events
        .iter()
        .filter(|event| event.kind == Smb1RunEventKind::FlagTouch)
        .filter(|event| {
            event
                .finish_evidence
                .is_some_and(|evidence| evidence.frames_from_contact_to_course_transition.is_some())
        })
        .count();
    let first_flagpole_transition_gap = timeline.events.iter().find_map(|event| {
        (event.kind == Smb1RunEventKind::FlagTouch)
            .then_some(event.finish_evidence)
            .flatten()
            .and_then(|evidence| evidence.frames_from_contact_to_course_transition)
    });
    let flagpole_transition_gaps = timeline
        .events
        .iter()
        .filter_map(|event| {
            (event.kind == Smb1RunEventKind::FlagTouch)
                .then_some((event.course, event.finish_evidence))
        })
        .filter_map(|(source_course, evidence)| {
            evidence
                .and_then(|evidence| evidence.frames_from_contact_to_course_transition)
                .map(|gap| {
                    format!(
                        "{}:{}:{}:{}={gap}",
                        source_course.world,
                        source_course.level,
                        source_course.area,
                        source_course.area_type
                    )
                })
        })
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "run={} profile_version={} source_sha256={} applied_initial_state={:?} embedded_initial_state_sha256={} input_frames={} executed_frames={} final_outcome={:?} full_run_clear={} final_clear_frame={} final_endpoint={} events={} flagpole_transition_pairs={} flagpole_transition_gaps={} first_flagpole_transition_gap={} frame_phase={}",
        label,
        timeline.profile_version,
        timeline.source_sha256,
        timeline.initial_state_provenance.applied_initial_state,
        timeline
            .initial_state_provenance
            .embedded_initial_state_sha256
            .as_deref()
            .unwrap_or("clean-reset/unspecified"),
        timeline.input_frames,
        timeline.executed_frames,
        timeline.final_outcome,
        timeline.full_run_clear,
        timeline
            .final_clear_frame
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        timeline
            .final_endpoint
            .map_or_else(|| "unavailable".to_string(), |value| {
                format!(
                    "{}-{} area {} type {}",
                    value.world, value.level, value.area, value.area_type
                )
        }),
        timeline.events.len(),
        flagpole_transition_pairs,
        if flagpole_transition_gaps.is_empty() {
            "unavailable".to_string()
        } else {
            flagpole_transition_gaps
        },
        first_flagpole_transition_gap
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        frame_phase_label(timeline.frame_phase)
    );
}

fn compare_smb1_command(args: &[String]) -> ExitCode {
    if args.len() < 5 {
        eprintln!(
            "Usage: search-harness compare-smb1 <rom> <maru-movie> <happylee-movie> [--level <world>:<area>] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--json <comparison.json>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let target_level = match parse_smb1_level(args) {
        Ok(level) => level,
        Err(error) => {
            eprintln!("Invalid SMB1 level selector: {error}");
            return ExitCode::FAILURE;
        }
    };
    let (comparison, maru_label, happylee_label) = match load_smb1_comparison(args, target_level) {
        Ok(comparison) => comparison,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };
    println_smb1_report(&maru_label, &comparison.maru);
    println_smb1_report(&happylee_label, &comparison.happylee);
    println!(
        "comparison=HappyLee_minus_Maru_frames={} rule_adjusted_frames={} rule_slots={} cpu_cycles={} ppu_dots={} input_frames={} full_run_frame_count_close={} timing_complete={} finish_variant_match={} flagpole_glitch_kind_match={} flagpole_glitch_kind_classified={} frame_rule_config_match={} frame_phase_match={} timing_profile_version_match={} comparable={} complete={} warning={}",
        comparison
            .happylee_minus_maru_frames
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison
            .happylee_minus_maru_rule_adjusted_frames
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison
            .happylee_minus_maru_rule_slots
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison
            .happylee_minus_maru_cpu_cycles
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison
            .happylee_minus_maru_ppu_dots
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison
            .happylee_minus_maru_input_frames
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        comparison.full_run_frame_count_close,
        comparison.evidence.timing_complete,
        comparison.evidence.finish_variant_match,
        comparison.evidence.flagpole_glitch_kind_match,
        comparison.evidence.flagpole_glitch_kind_classified,
        comparison.evidence.frame_rule_config_match,
        comparison.evidence.frame_phase_match,
        comparison.evidence.timing_profile_version_match,
        comparison.comparable,
        comparison.complete,
        comparison
            .comparison_warning
            .as_deref()
            .unwrap_or("none")
    );
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &comparison) {
            eprintln!("Comparison report write failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    if comparison.complete {
        ExitCode::SUCCESS
    } else {
        eprintln!("SMB1 comparison did not observe both milestones in both runs");
        ExitCode::FAILURE
    }
}

fn load_smb1_comparison(
    args: &[String],
    target_level: Option<(u8, u8)>,
) -> Result<(search_harness::Smb1TimingComparison, String, String), String> {
    let rom_bytes = read_file(&args[2], "ROM")?;
    let mode = legality_mode(args);
    let frame_driver = parse_smb1_frame_driver(args)?;
    let maru = load_movie_for_cli(&args[3], &rom_bytes, mode)
        .map_err(|error| format!("Maru movie load failed: {error}"))?;
    let happylee = load_movie_for_cli(&args[4], &rom_bytes, mode)
        .map_err(|error| format!("HappyLee movie load failed: {error}"))?;
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let base_machine =
        load_machine_for_cli(&args[2]).map_err(|error| format!("ROM load failed: {error}"))?;
    let maru_initial_state_provenance =
        Smb1InitialStateProvenance::from(&maru.initial_state_provenance);
    let happylee_initial_state_provenance =
        Smb1InitialStateProvenance::from(&happylee.initial_state_provenance);
    // The two measured sources are independent clean-reset replays, so measure
    // them concurrently and keep the existing error precedence.
    let (maru_report, happylee_report) = search_harness::parallel::join(
        || {
            let mut maru_machine = base_machine.clone();
            measure_smb1_for_cli_with_frame_driver_and_provenance(
                &mut maru_machine,
                &maru.replay,
                &rom_sha256,
                &maru.source_sha256,
                target_level,
                &maru_initial_state_provenance,
                frame_driver,
            )
            .map_err(|error| format!("Maru SMB1 measurement failed: {error}"))
        },
        || {
            let mut happylee_machine = base_machine.clone();
            measure_smb1_for_cli_with_frame_driver_and_provenance(
                &mut happylee_machine,
                &happylee.replay,
                &rom_sha256,
                &happylee.source_sha256,
                target_level,
                &happylee_initial_state_provenance,
                frame_driver,
            )
            .map_err(|error| format!("HappyLee SMB1 measurement failed: {error}"))
        },
    );
    let maru_report = maru_report?;
    let happylee_report = happylee_report?;
    let comparison = compare_smb1_timings(maru_report, happylee_report)
        .map_err(|error| format!("SMB1 comparison failed: {error}"))?;
    Ok((
        comparison,
        format!("Maru/{:?}", maru.format),
        format!("HappyLee/{:?}", happylee.format),
    ))
}

fn println_smb1_report(label: &str, report: &search_harness::Smb1TimingReport) {
    println!(
        "run={} profile_version={} source_sha256={} applied_initial_state={:?} embedded_initial_state_sha256={} target_level={} endpoint_profile={} result_boundary={} input_frames={} executed_frames={} level_start_frame={} endpoint_frame={} flag_touch_frame={} raw_endpoint_frames={} raw_flag_frames={} rule_adjusted_level_frames={} rule_wait_frames={} endpoint_cpu_cycles={} endpoint_ppu_dots={} finish_variant={} flagpole_glitch_kind={} post_contact_outcome={} glitch_kind_confirmed={} post_contact_complete={} post_contact_completion_observed={} post_contact_frames={} rightward_walk_frames={} entered_end_level_routine={} flying_fish_slots={} legality={} frame_phase={}",
        label,
        report.profile_version,
        report.source_sha256,
        report.initial_state_provenance.applied_initial_state,
        report
            .initial_state_provenance
            .embedded_initial_state_sha256
            .as_deref()
            .unwrap_or("clean-reset/unspecified"),
        report.target_level.map_or_else(
            || "first".to_string(),
            |value| format!("{}:{}", value.world, value.area),
        ),
        report.endpoint_profile.as_str(),
        report.result_boundary.as_str(),
        report.input_frames,
        report.executed_frames,
        report
            .level_start_frame
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .endpoint_frame
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .flag_touch_frame
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .frames_from_level_start_to_endpoint
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .frames_from_level_start_to_flag
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .frame_rule_timing
            .map_or_else(|| "unavailable".to_string(), |value| value.effective_frames.to_string()),
        report.frame_rule_timing.map_or_else(
            || "unavailable".to_string(),
            |value| value.next_boundary_wait_frames.to_string(),
        ),
        report
            .cpu_cycles_from_level_start_to_endpoint
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .ppu_dots_from_level_start_to_endpoint
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .finish_variant
            .map_or_else(|| "unavailable".to_string(), |value| format!("{value:?}")),
        report
            .finish_evidence
            .and_then(|evidence| evidence.flagpole_glitch_kind)
            .map_or_else(|| "not_applicable".to_string(), |value| value.as_str().to_string()),
        report
            .finish_evidence
            .map_or_else(|| "not_applicable".to_string(), |evidence| {
                evidence.post_contact_outcome.as_str().to_string()
            }),
        report
            .finish_evidence
            .is_some_and(|evidence| evidence.flagpole_glitch_kind_confirmed),
        report
            .finish_evidence
            .is_some_and(|evidence| evidence.post_contact_verification_complete),
        report
            .finish_evidence
            .is_some_and(|evidence| evidence.post_contact_completion_observed),
        report
            .finish_evidence
            .map_or(0, |evidence| evidence.post_contact_frames_observed),
        report
            .finish_evidence
            .map_or(0, |evidence| evidence.rightward_walk_frames_observed),
        report
            .finish_evidence
            .is_some_and(|evidence| evidence.entered_end_level_routine),
        report.endpoint_object_evidence.map_or(0, |evidence| {
            evidence.flying_cheep_cheep_mask.count_ones()
        }),
        report.legality_mode,
        frame_phase_label(report.frame_phase)
    );
}

fn replay_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!("Usage: search-harness replay <rom> <replay|fm2|bk2-file> [--frame-phase exact|after-boundary:<scanline>:<dot>]");
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let loaded = match load_movie_file(Path::new(&args[3]), &rom_bytes, legality_mode(args)) {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("Movie load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let frame_driver = match parse_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => {
            eprintln!("Invalid frame phase: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => {
            eprintln!("ROM load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    match run_replay_with_frame_driver(
        &mut machine,
        &loaded.replay,
        &rom_sha256,
        2_000_000,
        frame_driver,
    ) {
        Ok(report) => {
            println!(
                "format={:?} source_sha256={} frames={} instructions={} cpu_cycles={} frame_hash={}",
                loaded.format,
                hex_bytes(&loaded.source_sha256),
                report.frames,
                report.instructions,
                report.cpu_cycles,
                report.frame_hash
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("Replay failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug, Serialize)]
struct Smb1VideoCaptureMetadata {
    schema: &'static str,
    schema_version: u32,
    rom_sha256: String,
    source_sha256: String,
    movie_format: String,
    replay_path: String,
    start_frame: usize,
    end_frame_exclusive: usize,
    frames_captured: usize,
    frame_phase: FramePhaseSummary,
    frame_phase_label: String,
    frame_pattern: &'static str,
    width: usize,
    height: usize,
}

fn capture_smb1_video_command(args: &[String]) -> ExitCode {
    if args.len() < 7 {
        eprintln!(
            "Usage: search-harness capture-smb1-video <rom> <replay|fm2|bk2-file> <start-frame> <end-frame-exclusive> <empty-frame-directory> [--frame-phase exact|after-boundary:<scanline>:<dot>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let (start_frame, end_frame) = match parse_capture_frame_range(args) {
        Ok(frames) => frames,
        Err(error) => return report_error(&error),
    };

    let frame_directory = Path::new(&args[6]);
    if let Err(error) = ensure_empty_capture_directory(frame_directory) {
        return report_error(&error);
    }

    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let loaded = match load_movie_for_cli(&args[3], &rom_bytes, legality_mode(args)) {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("Movie load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if end_frame > loaded.replay.inputs.len() {
        return report_error(&format!(
            "capture end frame {end_frame} exceeds replay input length {}",
            loaded.replay.inputs.len()
        ));
    }
    let frame_driver = match parse_smb1_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => return report_error(&format!("Invalid frame phase: {error}")),
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let mut machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => return report_error(&format!("ROM load failed: {error}")),
    };
    let startup_frames = usize::from(loaded.replay.header.startup_frame_count);
    let mut current_frame = match seek_smb1_video_capture(
        &mut machine,
        &loaded.replay,
        start_frame,
        startup_frames,
        frame_driver,
    ) {
        Ok(frame) => frame,
        Err(error) => return report_error(&error),
    };
    let frame_count = end_frame - start_frame;
    if let Err(error) = capture_smb1_video_frames(
        &mut machine,
        &loaded.replay,
        frame_directory,
        &mut current_frame,
        frame_count,
        startup_frames,
        frame_driver,
    ) {
        return report_error(&error);
    }

    let metadata = Smb1VideoCaptureMetadata {
        schema: "nes-smb1-video-capture",
        schema_version: 1,
        rom_sha256: hex_bytes(&rom_sha256),
        source_sha256: hex_bytes(&loaded.source_sha256),
        movie_format: format!("{:?}", loaded.format),
        replay_path: args[3].clone(),
        start_frame,
        end_frame_exclusive: end_frame,
        frames_captured: frame_count,
        frame_phase: frame_driver.phase_summary(),
        frame_phase_label: frame_phase_label(frame_driver.phase_summary()),
        frame_pattern: "frame-%06d.ppm",
        width: SCREEN_WIDTH,
        height: SCREEN_HEIGHT,
    };
    let metadata_path = frame_directory.join("capture.json");
    let metadata_json = match serde_json::to_string_pretty(&metadata) {
        Ok(json) => format!("{json}\n"),
        Err(error) => return report_error(&format!("Capture metadata encoding failed: {error}")),
    };
    if let Err(error) = fs::write(&metadata_path, metadata_json) {
        return report_error(&format!("Capture metadata write failed: {error}"));
    }
    println!(
        "capture=complete frames={} start_frame={} end_frame_exclusive={} directory={} metadata={} frame_phase={} rom_sha256={} source_sha256={}",
        frame_count,
        start_frame,
        end_frame,
        frame_directory.display(),
        metadata_path.display(),
        frame_phase_label(frame_driver.phase_summary()),
        hex_bytes(&rom_sha256),
        hex_bytes(&loaded.source_sha256),
    );
    ExitCode::SUCCESS
}

fn parse_capture_frame_range(args: &[String]) -> Result<(usize, usize), String> {
    let start_frame = args[4]
        .parse::<usize>()
        .map_err(|error| format!("Start frame is invalid: {error}"))?;
    let end_frame = args[5]
        .parse::<usize>()
        .map_err(|error| format!("End frame is invalid: {error}"))?;
    if start_frame >= end_frame {
        return Err("capture end frame must be greater than start frame".to_string());
    }
    Ok((start_frame, end_frame))
}

fn ensure_empty_capture_directory(frame_directory: &Path) -> Result<(), String> {
    if frame_directory.exists() {
        let mut entries = fs::read_dir(frame_directory)
            .map_err(|error| format!("Capture directory cannot be inspected: {error}"))?;
        if entries.next().is_some() {
            return Err(
                "capture directory must be empty; use a new directory to avoid overwriting evidence"
                    .to_string(),
            );
        }
    } else {
        fs::create_dir_all(frame_directory)
            .map_err(|error| format!("Capture directory creation failed: {error}"))?;
    }
    Ok(())
}

fn seek_smb1_video_capture(
    machine: &mut nes_core::NesMachine,
    replay: &nes_core::Replay,
    start_frame: usize,
    startup_frames: usize,
    frame_driver: FrameDriverConfig,
) -> Result<usize, String> {
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    machine.clock_ppu_frames(u16::try_from(start_frame.min(startup_frames)).unwrap_or(u16::MAX));
    let mut current_frame = start_frame.min(startup_frames);
    while current_frame < start_frame {
        if current_frame < startup_frames {
            machine.clock_ppu_frames(1);
        } else {
            let input = replay.inputs[current_frame];
            run_frame_with_phase(machine, input, 2_000_000, frame_driver, |_, _| {}).map_err(
                |error| format!("Replay failed while seeking to frame {current_frame}: {error}"),
            )?;
        }
        current_frame = current_frame.saturating_add(1);
    }
    Ok(current_frame)
}

fn capture_smb1_video_frames(
    machine: &mut nes_core::NesMachine,
    replay: &nes_core::Replay,
    frame_directory: &Path,
    current_frame: &mut usize,
    frame_count: usize,
    startup_frames: usize,
    frame_driver: FrameDriverConfig,
) -> Result<(), String> {
    let mut rgb = vec![0_u8; SCREEN_WIDTH * SCREEN_HEIGHT * 3];
    for local_frame in 0..frame_count {
        debug_assert_eq!(
            usize::try_from(machine.state.ppu.frame).ok(),
            Some(*current_frame)
        );
        if !machine.frame_buffer().write_rgb(&mut rgb) {
            return Err("NES framebuffer RGB conversion rejected its destination".to_string());
        }
        let mut ppm = Vec::with_capacity(rgb.len() + 32);
        ppm.extend_from_slice(format!("P6\n{SCREEN_WIDTH} {SCREEN_HEIGHT}\n255\n").as_bytes());
        ppm.extend_from_slice(&rgb);
        let frame_path = frame_directory.join(format!("frame-{local_frame:06}.ppm"));
        fs::write(&frame_path, ppm)
            .map_err(|error| format!("Frame write failed at frame {current_frame}: {error}"))?;
        if local_frame + 1 < frame_count {
            if *current_frame < startup_frames {
                machine.clock_ppu_frames(1);
            } else {
                let input = replay.inputs[*current_frame];
                run_frame_with_phase(machine, input, 2_000_000, frame_driver, |_, _| {}).map_err(
                    |error| format!("Replay failed while capturing frame {current_frame}: {error}"),
                )?;
            }
            *current_frame = (*current_frame).saturating_add(1);
        }
    }
    Ok(())
}

fn import_fm2_command(args: &[String]) -> ExitCode {
    if args.len() < 5 {
        eprintln!(
            "Usage: search-harness import-fm2 <rom> <movie.fm2> <output.replay> [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let movie_bytes = match read_file(&args[3], "FM2 movie") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let baseline = match import_fm2(&movie_bytes, &rom_bytes, legality_mode(args)) {
        Ok(baseline) => baseline,
        Err(error) => {
            eprintln!("FM2 import failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = fs::write(&args[4], baseline.replay.encode()) {
        eprintln!("Replay write failed: {error}");
        return ExitCode::FAILURE;
    }
    println!(
        "format=Fm2 source_sha256={} rom_sha256={} frames={} output={}",
        hex_bytes(&baseline.source_sha256),
        hex_bytes(&baseline.replay.header.rom_sha256),
        baseline.replay.inputs.len(),
        args[4]
    );
    ExitCode::SUCCESS
}

fn inspect_movie_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!("Usage: search-harness inspect-movie <rom> <movie-file>");
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let loaded = match load_movie_file(Path::new(&args[3]), &rom_bytes, legality_mode(args)) {
        Ok(movie) => movie,
        Err(search_harness::MovieLoadError::UnsupportedFormat(_)) => {
            match probe_movie_file(Path::new(&args[3])) {
                Ok(probe) => {
                    println!(
                        "format={:?} source_sha256={} bytes={} decoder={:?}",
                        probe.format,
                        hex_bytes(&probe.source_sha256),
                        probe.byte_len,
                        probe.decoder_status
                    );
                    return ExitCode::SUCCESS;
                }
                Err(error) => {
                    eprintln!("Movie probe failed: {error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        Err(error) => {
            eprintln!("Movie load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "format={:?} source_sha256={} rom_sha256={} frames={} applied_initial_state={:?} embedded_initial_state_sha256={} legality={:?}",
        loaded.format,
        hex_bytes(&loaded.source_sha256),
        hex_bytes(&loaded.replay.header.rom_sha256),
        loaded.replay.inputs.len(),
        Smb1InitialStateProvenance::from(&loaded.initial_state_provenance)
            .applied_initial_state,
        Smb1InitialStateProvenance::from(&loaded.initial_state_provenance)
            .embedded_initial_state_sha256
            .as_deref()
            .unwrap_or("clean-reset/unspecified"),
        loaded.replay.header.legality_mode
    );
    if args[3]
        .rsplit_once('.')
        .is_some_and(|(_, extension)| extension.eq_ignore_ascii_case("fcm"))
    {
        let movie_bytes = match read_file(&args[3], "FCM movie") {
            Ok(bytes) => bytes,
            Err(error) => return report_error(&error),
        };
        let fcm = match parse_fcm(&movie_bytes) {
            Ok(movie) => movie,
            Err(error) => {
                eprintln!("FCM metadata inspection failed: {error}");
                return ExitCode::FAILURE;
            }
        };
        if let Some(state) = fcm.metadata.embedded_savestate {
            let sections = state
                .sections
                .iter()
                .map(|section| {
                    let fields = section
                        .fields
                        .iter()
                        .map(|field| format!("{}:{}", field.name, field.size))
                        .collect::<Vec<_>>()
                        .join(",");
                    if fields.is_empty() {
                        format!("{}:{}", section.kind_name(), section.size)
                    } else {
                        format!("{}:{}[{}]", section.kind_name(), section.size, fields)
                    }
                })
                .collect::<Vec<_>>()
                .join(";");
            println!(
                "embedded_fcs=state_version={} total_size={} sections={}",
                state.state_version, state.total_size, sections
            );
        }
    }
    ExitCode::SUCCESS
}

fn catalog_smb1_command(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!(
            "Usage: search-harness catalog-smb1 <rom> [--baseline <movie> ...] [--baseline-workers N] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--json <catalog.json>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let cartridge = match nes_cartridge::Cartridge::from_bytes(&rom_bytes) {
        Ok(cartridge) => cartridge,
        Err(error) => return report_error(&format!("ROM load failed: {error}")),
    };
    let frame_driver = match parse_smb1_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => return report_error(&format!("Invalid frame phase: {error}")),
    };
    let baseline_paths = match parse_repeated_string_option(args, "--baseline", 8) {
        Ok(paths) => paths.unwrap_or_default(),
        Err(error) => return report_error(&error),
    };
    let baseline_workers = match parse_smb1_catalog_workers(args) {
        Ok(workers) => workers,
        Err(error) => return report_error(&error),
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let baselines = match load_smb1_catalog_baselines(
        &args[2],
        &rom_bytes,
        &rom_sha256,
        &baseline_paths,
        legality_mode(args),
        frame_driver,
        baseline_workers,
    ) {
        Ok(baselines) => baselines,
        Err(error) => return report_error(&error),
    };
    let catalog = match catalog_smb1_rom(&cartridge, hex_bytes(&rom_sha256), &baselines) {
        Ok(catalog) => catalog,
        Err(error) => return report_error(&format!("SMB1 ROM catalog failed: {error}")),
    };
    let runtime_seen = catalog
        .courses
        .iter()
        .filter(|course| course.coverage == Smb1RomCoverage::RuntimeSeen)
        .count();
    let rom_known_unvisited = catalog
        .courses
        .iter()
        .filter(|course| course.coverage == Smb1RomCoverage::RomKnownUnvisited)
        .count();
    let not_sampled = catalog
        .courses
        .iter()
        .filter(|course| course.coverage == Smb1RomCoverage::NotSampled)
        .count();
    println!(
        "smb1-rom-catalog=schema:{} version={} mapper={} target_rom_match={} courses={} runtime_seen={} rom_known_unvisited={} not_sampled={} datasets={} runtime_only_courses={} baselines={} coverage_scope={}",
        catalog.schema,
        catalog.schema_version,
        catalog.mapper,
        catalog.target_rom_match,
        catalog.courses.len(),
        runtime_seen,
        rom_known_unvisited,
        not_sampled,
        catalog.datasets.len(),
        catalog.runtime_only_courses.len(),
        catalog.baselines.len(),
        catalog.coverage_scope,
    );
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &catalog) {
            return report_error(&format!("SMB1 ROM catalog write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

fn load_smb1_catalog_baselines(
    rom_path: &str,
    rom_bytes: &[u8],
    rom_sha256: &[u8; 32],
    baseline_paths: &[String],
    mode: LegalityMode,
    frame_driver: FrameDriverConfig,
    workers: usize,
) -> Result<Vec<Smb1RomBaselineObservation>, String> {
    if workers == 0 || workers > MAX_SMB1_CATALOG_BASELINE_WORKERS {
        return Err(format!(
            "catalog baseline workers must be from 1 to {MAX_SMB1_CATALOG_BASELINE_WORKERS}"
        ));
    }
    let mut baselines = Vec::with_capacity(baseline_paths.len());
    for chunk in baseline_paths.chunks(workers) {
        let worker_results = std::thread::scope(|scope| {
            let workers = chunk
                .iter()
                .map(|path| {
                    scope.spawn(move || -> Result<Smb1RomBaselineObservation, String> {
                        let loaded = load_movie_for_cli(path, rom_bytes, mode)
                            .map_err(|error| format!("Baseline movie load failed: {error}"))?;
                        let mut machine = load_machine_for_cli(rom_path)
                            .map_err(|error| format!("ROM load failed: {error}"))?;
                        let provenance =
                            Smb1InitialStateProvenance::from(&loaded.initial_state_provenance);
                        let timeline = measure_smb1_run_with_frame_driver_and_provenance(
                            &mut machine,
                            &loaded.replay,
                            rom_sha256,
                            &loaded.source_sha256,
                            SMB1_INSTRUCTION_LIMIT_PER_FRAME,
                            &provenance,
                            frame_driver,
                        )
                        .map_err(|error| format!("Baseline SMB1 run failed for {path}: {error}"))?;
                        let mut courses = Vec::new();
                        for event in &timeline.events {
                            if event.kind == Smb1RunEventKind::LevelStart
                                && !courses.contains(&event.course)
                            {
                                courses.push(event.course);
                            }
                        }
                        Ok(Smb1RomBaselineObservation {
                            label: Path::new(path)
                                .file_name()
                                .and_then(|name| name.to_str())
                                .map_or_else(|| path.clone(), ToString::to_string),
                            source_sha256: hex_bytes(&loaded.source_sha256),
                            full_run_clear: timeline.full_run_clear,
                            termination: timeline.final_outcome,
                            executed_frames: timeline.executed_frames,
                            courses,
                        })
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .map_err(|_| "catalog baseline worker panicked".to_string())?
                })
                .collect::<Result<Vec<_>, String>>()
        })?;
        baselines.extend(worker_results);
    }
    Ok(baselines)
}

fn parse_branch_options(args: &[String]) -> Result<BranchOptions, String> {
    let branch_frame = args[4]
        .parse::<usize>()
        .map_err(|error| format!("Branch frame is invalid: {error}"))?;
    let depth = match args.get(5).map(|value| value.parse::<usize>()) {
        Some(Ok(depth)) => depth,
        Some(Err(error)) => return Err(format!("Search depth is invalid: {error}")),
        None => 1,
    };
    let watch = args
        .get(6)
        .map_or(0x006D, |value| parse_hex(value).unwrap_or(0x006D));
    let target = args
        .get(7)
        .and_then(|value| parse_hex(value).ok())
        .and_then(|value| u8::try_from(value).ok())
        .unwrap_or(0);
    let beam_width = option_value(args, "--beam").map_or(Ok(32_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("Beam width is invalid: {error}"))
    })?;
    if beam_width == 0 {
        return Err("Beam width must be greater than zero".to_string());
    }
    let exploration_slots = parse_exploration_slots(args, beam_width)?;
    let frame_driver = parse_frame_driver(args)?;
    Ok(BranchOptions {
        branch_frame,
        depth,
        beam_width,
        exploration_slots,
        smb1_palette: args.iter().any(|argument| argument == "--smb1-palette"),
        watch,
        target,
        mode: legality_mode(args),
        frame_driver,
    })
}

fn parse_smb1_search_options(args: &[String]) -> Result<Smb1SearchOptions, String> {
    let branch_frame = args[4]
        .parse::<usize>()
        .map_err(|error| format!("Branch frame is invalid: {error}"))?;
    let depth = args[5]
        .parse::<usize>()
        .map_err(|error| format!("Search depth is invalid: {error}"))?;
    let beam_width = option_value(args, "--beam").map_or(Ok(16_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("Beam width is invalid: {error}"))
    })?;
    if beam_width == 0 {
        return Err("Beam width must be greater than zero".to_string());
    }
    let exploration_slots = parse_exploration_slots(args, beam_width)?;
    let target_level = parse_required_smb1_level(args)?;
    let result_boundary = parse_smb1_result_boundary(args, target_level)?;
    let waypoint = parse_smb1_waypoint(args, target_level)?;
    let frame_driver = parse_smb1_frame_driver(args)?;
    Ok(Smb1SearchOptions {
        branch_frame,
        depth,
        beam_width,
        exploration_slots,
        target_level,
        result_boundary,
        waypoint,
        mode: legality_mode(args),
        frame_driver,
        headless_video: headless_video_requested(args),
    })
}

fn parse_smb1_result_boundary(
    args: &[String],
    target_level: Smb1LevelIdentity,
) -> Result<Smb1ResultBoundary, String> {
    let mut values = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let argument = &args[index];
        if argument == "--result-boundary" {
            let value = args
                .get(index.saturating_add(1))
                .filter(|value| !value.starts_with("--"))
                .ok_or_else(|| {
                    "--result-boundary requires flag-contact or course-transition".to_string()
                })?;
            values.push(value.as_str());
            index = index.saturating_add(2);
            continue;
        }
        if let Some(value) = argument.strip_prefix("--result-boundary=") {
            values.push(value);
        }
        index = index.saturating_add(1);
    }
    if values.len() > 1 {
        return Err("--result-boundary may be specified only once".to_string());
    }
    let boundary = match values.first().copied().unwrap_or("flag-contact") {
        "flag-contact" => Smb1ResultBoundary::FlagContact,
        "course-transition" => Smb1ResultBoundary::CourseTransition,
        value => {
            return Err(format!(
                "Result boundary must be flag-contact or course-transition, got {value}"
            ));
        }
    };
    if boundary == Smb1ResultBoundary::CourseTransition
        && target_level.world == 7
        && target_level.area == 3
    {
        return Err("course-transition is incompatible with the final-victory level".to_string());
    }
    Ok(boundary)
}

fn parse_exploration_slots(args: &[String], beam_width: usize) -> Result<usize, String> {
    let exploration_slots =
        option_value(args, "--exploration-slots").map_or(Ok(0_usize), |value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("Exploration slot count is invalid: {error}"))
        })?;
    if exploration_slots > beam_width {
        return Err(format!(
            "Exploration slots ({exploration_slots}) cannot exceed beam width ({beam_width})"
        ));
    }
    Ok(exploration_slots)
}

fn parse_smb1_window_policy(args: &[String]) -> Result<Smb1WindowPolicy, String> {
    match option_value(args, "--window-policy").as_deref() {
        None | Some("linear") => Ok(Smb1WindowPolicy::Linear),
        Some("adaptive-hotspot") => Ok(Smb1WindowPolicy::AdaptiveHotspot),
        Some(value) => Err(format!(
            "Window policy must be linear or adaptive-hotspot, got {value}"
        )),
    }
}

fn parse_min_window_separation(args: &[String]) -> Result<usize, String> {
    let separation =
        option_value(args, "--min-window-separation").map_or(Ok(4_usize), |value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("Minimum window separation is invalid: {error}"))
        })?;
    if separation == 0 || separation > MAX_SMB1_SCHEDULE_SEPARATION {
        return Err(format!(
            "Minimum window separation must be from 1 to {MAX_SMB1_SCHEDULE_SEPARATION}"
        ));
    }
    Ok(separation)
}

fn parse_smb1_waypoint(
    args: &[String],
    target_level: Smb1LevelIdentity,
) -> Result<Option<Smb1WaypointProfile>, String> {
    let Some(value) = option_value(args, "--waypoint") else {
        return Ok(None);
    };
    match value.as_str() {
        "flying-fish" | "flying-cheep-cheep" => {
            Ok(Some(Smb1WaypointProfile::flying_cheep_cheep(target_level)))
        }
        "flagpole-gate-open" => Ok(Some(Smb1WaypointProfile::flagpole_gate_open(
            target_level,
        ))),
        value if value.starts_with("ram-area-pointer:") => {
            let pointer = value
                .strip_prefix("ram-area-pointer:")
                .and_then(|value| parse_hex(value).ok())
                .ok_or_else(|| {
                    format!(
                        "Invalid RAM area-pointer waypoint {value}; expected ram-area-pointer:HEX"
                    )
                })?;
            let pointer = u8::try_from(pointer).map_err(|_| {
                format!(
                    "RAM area-pointer waypoint {value} is outside the byte range; expected ram-area-pointer:00..FF"
                )
            })?;
            Ok(Some(Smb1WaypointProfile::ram_area_pointer(
                target_level,
                pointer,
            )))
        }
        value if value.starts_with("flagpole-post-latch:") => {
            let fields = value
                .strip_prefix("flagpole-post-latch:")
                .unwrap_or_default()
                .split(':')
                .collect::<Vec<_>>();
            if fields.len() != 2 {
                return Err(format!(
                    "Invalid post-latch waypoint {value}; expected flagpole-post-latch:CONTACT_Y:MIN_PLAYER_Y"
                ));
            }
            let contact_y = u8::try_from(parse_hex(fields[0]).map_err(|_| {
                format!(
                    "Invalid post-latch contact Y {}; expected a hexadecimal byte",
                    fields[0]
                )
            })?)
            .map_err(|_| format!("Post-latch contact Y {} is outside 00..FF", fields[0]))?;
            let min_player_y = u8::try_from(parse_hex(fields[1]).map_err(|_| {
                format!(
                    "Invalid post-latch minimum player Y {}; expected a hexadecimal byte",
                    fields[1]
                )
            })?)
            .map_err(|_| {
                format!(
                    "Post-latch minimum player Y {} is outside 00..FF",
                    fields[1]
                )
            })?;
            Ok(Some(Smb1WaypointProfile::flagpole_post_latch(
                target_level,
                contact_y,
                min_player_y,
            )))
        }
        value => Err(format!(
            "Unknown SMB1 waypoint {value}; supported values are flying-fish, ram-area-pointer:HEX, flagpole-post-latch:CONTACT_Y:MIN_PLAYER_Y, and flagpole-gate-open"
        )),
    }
}

fn smb1_waypoint_sampling_scope(waypoint: Option<Smb1WaypointProfile>) -> Option<&'static str> {
    waypoint.map(|waypoint| match waypoint {
        Smb1WaypointProfile::FlagpolePostLatch { .. }
        | Smb1WaypointProfile::FlagpoleGateOpen { .. } => {
            "completed_frame_boundary; contact_write_binding_verified_during_candidate_timing"
        }
        Smb1WaypointProfile::RamAreaPointer { .. }
        | Smb1WaypointProfile::FlyingCheepCheep { .. } => "completed_frame_boundary",
    })
}

fn smb1_waypoint_target_predicate(waypoint: Option<Smb1WaypointProfile>) -> Option<String> {
    waypoint.map(|waypoint| match waypoint {
        Smb1WaypointProfile::FlagpolePostLatch {
            target_level,
            contact_y,
            min_player_y,
        } => format!(
            "course={}:{} and in_level and GameEngineSubroutine=5 and FlagpoleCollisionYPos=${contact_y:02X} and (Player_Y_Position>=${min_player_y:02X} or persistent StarFlagTaskControl>=2)",
            target_level.world, target_level.area
        ),
        Smb1WaypointProfile::FlagpoleGateOpen { target_level } => format!(
            "course={}:{} and in_level and GameEngineSubroutine=5 and FlagpoleCollisionYPos!=0 and (Player_CollisionBits&1)=0",
            target_level.world, target_level.area
        ),
        Smb1WaypointProfile::RamAreaPointer {
            target_level,
            area_pointer,
        } => format!(
            "course={}:{} and in_level and AreaPointer=${area_pointer:02X}",
            target_level.world, target_level.area
        ),
        Smb1WaypointProfile::FlyingCheepCheep { target_level } => format!(
            "course={}:{} and in_level and active FlyingCheepCheep",
            target_level.world, target_level.area
        ),
    })
}

fn parse_candidate_rank(args: &[String]) -> Result<Option<usize>, String> {
    let Some(value) = option_value(args, "--candidate-rank") else {
        return Ok(None);
    };
    let rank = value
        .parse::<usize>()
        .map_err(|error| format!("Candidate rank is invalid: {error}"))?;
    if rank == 0 {
        return Err("Candidate rank is one-based and must be greater than zero".to_string());
    }
    Ok(Some(rank))
}

fn smb1_diversity_policy(exploration_slots: usize) -> &'static str {
    if exploration_slots == 0 {
        SMB1_DIVERSITY_POLICY_DISABLED
    } else {
        SMB1_DIVERSITY_POLICY_COARSE_STATE
    }
}

fn parse_required_smb1_level(args: &[String]) -> Result<Smb1LevelIdentity, String> {
    let level = option_value(args, "--level")
        .ok_or_else(|| "SMB1 search requires --level <world>:<area>".to_string())?;
    let (world, area) = level
        .split_once(':')
        .ok_or_else(|| "expected --level <world>:<area>, for example 3:0".to_string())?;
    Ok(Smb1LevelIdentity {
        world: world
            .parse::<u8>()
            .map_err(|_| "SMB1 world must be an integer from 0 to 255".to_string())?,
        area: area
            .parse::<u8>()
            .map_err(|_| "SMB1 area must be an integer from 0 to 255".to_string())?,
    })
}

struct Smb1SweepOptions {
    start_frame: usize,
    end_frame: usize,
    stride: usize,
    window_policy: Smb1WindowPolicy,
    min_window_separation: usize,
    depth: usize,
    beam_width: usize,
    exploration_slots: usize,
    max_windows: usize,
    probe_end_frame: Option<usize>,
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    waypoint: Option<Smb1WaypointProfile>,
    mode: LegalityMode,
    frame_driver: FrameDriverConfig,
    /// Search execution skips the write-only visible-pixel surface.
    headless_video: bool,
}

struct Smb1SweepPreparation {
    rom_sha256: [u8; 32],
    loaded: search_harness::LoadedMovie,
    baseline_timing: Smb1TimingReport,
    checkpoint: nes_core::NesMachine,
    scheduled_windows: Vec<Smb1ScheduledWindow>,
    scheduler_trace_frames: usize,
    scheduler_coverage_phases: Vec<u8>,
}

fn parse_smb1_sweep_options(args: &[String]) -> Result<Smb1SweepOptions, String> {
    let start_frame = args[4]
        .parse::<usize>()
        .map_err(|error| format!("Sweep start frame is invalid: {error}"))?;
    let end_frame = args[5]
        .parse::<usize>()
        .map_err(|error| format!("Sweep end frame is invalid: {error}"))?;
    if end_frame < start_frame {
        return Err("Sweep end frame must be at least the start frame".to_string());
    }
    let depth = args[6]
        .parse::<usize>()
        .map_err(|error| format!("Search depth is invalid: {error}"))?;
    if depth == 0 {
        return Err("Search depth must be greater than zero".to_string());
    }
    let stride = option_value(args, "--stride").map_or(Ok(16_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("Sweep stride is invalid: {error}"))
    })?;
    if stride == 0 {
        return Err("Sweep stride must be greater than zero".to_string());
    }
    let window_policy = parse_smb1_window_policy(args)?;
    let min_window_separation = parse_min_window_separation(args)?;
    let beam_width = option_value(args, "--beam").map_or(Ok(16_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("Beam width is invalid: {error}"))
    })?;
    if beam_width == 0 {
        return Err("Beam width must be greater than zero".to_string());
    }
    let exploration_slots = parse_exploration_slots(args, beam_width)?;
    let max_windows =
        option_value(args, "--max-windows").map_or(Ok(MAX_SMB1_SWEEP_WINDOWS), |value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("Maximum window count is invalid: {error}"))
        })?;
    if max_windows == 0 || max_windows > MAX_SMB1_SWEEP_WINDOWS {
        return Err(format!(
            "Maximum window count must be from 1 to {MAX_SMB1_SWEEP_WINDOWS}"
        ));
    }
    let target_level = parse_required_smb1_level(args)?;
    let result_boundary = parse_smb1_result_boundary(args, target_level)?;
    let waypoint = parse_smb1_waypoint(args, target_level)?;
    let frame_driver = parse_smb1_frame_driver(args)?;
    let probe_end_frame = option_value(args, "--probe-end-frame")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("Probe end frame is invalid: {error}"))
        })
        .transpose()?;
    if let Some(probe_end_frame) = probe_end_frame {
        if probe_end_frame < end_frame {
            return Err(format!(
                "Probe end frame {probe_end_frame} must cover the requested sweep end frame {end_frame}"
            ));
        }
    }
    let available_windows = end_frame
        .saturating_sub(start_frame)
        .checked_div(stride)
        .unwrap_or(0)
        .saturating_add(1);
    if matches!(window_policy, Smb1WindowPolicy::Linear) && available_windows > max_windows {
        return Err(format!(
            "sweep selects {available_windows} windows; increase --max-windows up to {MAX_SMB1_SWEEP_WINDOWS} or use a larger --stride"
        ));
    }
    Ok(Smb1SweepOptions {
        start_frame,
        end_frame,
        stride,
        window_policy,
        min_window_separation,
        depth,
        beam_width,
        exploration_slots,
        max_windows,
        probe_end_frame,
        target_level,
        result_boundary,
        waypoint,
        mode: legality_mode(args),
        frame_driver,
        headless_video: headless_video_requested(args),
    })
}

fn parse_route_slots(args: &[String], beam_width: usize) -> Result<usize, String> {
    let route_slots = option_value(args, "--route-slots").map_or(Ok(1_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("Route slot count is invalid: {error}"))
    })?;
    if route_slots == 0 || route_slots > MAX_SMB1_ROUTE_SLOTS {
        return Err(format!(
            "Route slots must be from 1 to {MAX_SMB1_ROUTE_SLOTS}"
        ));
    }
    if route_slots > beam_width {
        return Err(format!(
            "Route slots ({route_slots}) cannot exceed beam width ({beam_width})"
        ));
    }
    Ok(route_slots)
}

fn parse_route_fanout(
    args: &[String],
    beam_width: usize,
    route_slots: usize,
) -> Result<usize, String> {
    let route_fanout = option_value(args, "--route-fanout").map_or(Ok(route_slots), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("Route fanout is invalid: {error}"))
    })?;
    if route_fanout < route_slots {
        return Err(format!(
            "Route fanout ({route_fanout}) cannot be less than route slots ({route_slots})"
        ));
    }
    if route_fanout > beam_width {
        return Err(format!(
            "Route fanout ({route_fanout}) cannot exceed beam width ({beam_width})"
        ));
    }
    Ok(route_fanout)
}

fn parse_frontier_route_policy(args: &[String]) -> Result<Smb1FrontierRoutePolicy, String> {
    match option_value(args, "--route-policy")
        .as_deref()
        .unwrap_or("balanced")
    {
        "balanced" => Ok(Smb1FrontierRoutePolicy::Balanced),
        "target-finish-first" => Ok(Smb1FrontierRoutePolicy::TargetFinishFirst),
        value => Err(format!(
            "Frontier route policy must be balanced or target-finish-first, got {value}"
        )),
    }
}

fn parse_frontier_export_route_id(args: &[String]) -> Result<Option<usize>, String> {
    let Some(value) = option_value(args, "--export-route-id") else {
        if args.iter().any(|argument| argument == "--export-route-id") {
            return Err("--export-route-id requires a route ID".to_string());
        }
        return Ok(None);
    };
    let route_id = value
        .parse::<usize>()
        .map_err(|error| format!("Frontier export route ID is invalid: {error}"))?;
    Ok(Some(route_id))
}

fn validate_frontier_route_policy(
    policy: Smb1FrontierRoutePolicy,
    target_finish_variant: Option<Smb1FinishVariant>,
) -> Result<(), String> {
    if matches!(policy, Smb1FrontierRoutePolicy::TargetFinishFirst)
        && !target_finish_variant.is_some_and(Smb1FinishVariant::is_comparable)
    {
        return Err(
            "target-finish-first requires a comparable Maru baseline finish variant".to_string(),
        );
    }
    Ok(())
}

fn parse_smb1_frontier_options(args: &[String]) -> Result<Smb1FrontierOptions, String> {
    let start_frame = args[4]
        .parse::<usize>()
        .map_err(|error| format!("Frontier start frame is invalid: {error}"))?;
    let end_frame = args[5]
        .parse::<usize>()
        .map_err(|error| format!("Frontier end frame is invalid: {error}"))?;
    if end_frame < start_frame {
        return Err("Frontier end frame must be at least the start frame".to_string());
    }
    let depth = args[6]
        .parse::<usize>()
        .map_err(|error| format!("Search depth is invalid: {error}"))?;
    if depth == 0 {
        return Err("Search depth must be greater than zero".to_string());
    }
    let stride = option_value(args, "--stride").map_or(Ok(16_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("Frontier stride is invalid: {error}"))
    })?;
    if stride == 0 {
        return Err("Frontier stride must be greater than zero".to_string());
    }
    let window_policy = parse_smb1_window_policy(args)?;
    let min_window_separation = parse_min_window_separation(args)?;
    let beam_width = option_value(args, "--beam").map_or(Ok(16_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("Beam width is invalid: {error}"))
    })?;
    if beam_width == 0 {
        return Err("Beam width must be greater than zero".to_string());
    }
    let exploration_slots = parse_exploration_slots(args, beam_width)?;
    let route_slots = parse_route_slots(args, beam_width)?;
    let route_fanout = parse_route_fanout(args, beam_width, route_slots)?;
    let route_policy = parse_frontier_route_policy(args)?;
    let max_windows =
        option_value(args, "--max-windows").map_or(Ok(MAX_SMB1_SWEEP_WINDOWS), |value| {
            value
                .parse::<usize>()
                .map_err(|error| format!("Maximum window count is invalid: {error}"))
        })?;
    if max_windows == 0 || max_windows > MAX_SMB1_SWEEP_WINDOWS {
        return Err(format!(
            "Maximum window count must be from 1 to {MAX_SMB1_SWEEP_WINDOWS}"
        ));
    }
    let target_level = parse_required_smb1_level(args)?;
    let result_boundary = parse_smb1_result_boundary(args, target_level)?;
    let waypoint = parse_smb1_waypoint(args, target_level)?;
    let frame_driver = parse_smb1_frame_driver(args)?;
    let export_route_id = parse_frontier_export_route_id(args)?;
    if export_route_id.is_some() && option_value(args, "--output").is_none() {
        return Err("--export-route-id requires --output <replay.nesreplay>".to_string());
    }
    Ok(Smb1FrontierOptions {
        start_frame,
        end_frame,
        stride,
        window_policy,
        min_window_separation,
        depth,
        beam_width,
        exploration_slots,
        route_slots,
        route_fanout,
        max_windows,
        target_level,
        result_boundary,
        waypoint,
        mode: legality_mode(args),
        route_policy,
        frame_driver,
        export_route_id,
        headless_video: headless_video_requested(args),
    })
}

fn load_movie_for_cli(
    path: &str,
    rom_bytes: &[u8],
    mode: LegalityMode,
) -> Result<search_harness::LoadedMovie, String> {
    load_movie_file(Path::new(path), rom_bytes, mode).map_err(|error| error.to_string())
}

fn measure_smb1_for_cli_with_result_boundary(
    machine: &mut nes_core::NesMachine,
    replay: &nes_core::Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    target_level: Option<(u8, u8)>,
    result_boundary: Smb1ResultBoundary,
    frame_driver: FrameDriverConfig,
) -> Result<search_harness::Smb1TimingReport, search_harness::HarnessError> {
    let initial_state_provenance = Smb1InitialStateProvenance::from_replay(replay);
    match target_level {
        Some((world, area)) => measure_smb1_replay_for_level_with_result_boundary_and_provenance(
            machine,
            replay,
            rom_sha256,
            source_sha256,
            2_000_000,
            Smb1LevelIdentity { world, area },
            result_boundary,
            &initial_state_provenance,
            frame_driver,
        ),
        None => measure_smb1_replay_with_frame_driver_and_provenance(
            machine,
            replay,
            rom_sha256,
            source_sha256,
            2_000_000,
            &initial_state_provenance,
            frame_driver,
        ),
    }
}

fn measure_smb1_for_cli_with_frame_driver_and_provenance(
    machine: &mut nes_core::NesMachine,
    replay: &nes_core::Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    target_level: Option<(u8, u8)>,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<search_harness::Smb1TimingReport, search_harness::HarnessError> {
    match target_level {
        Some((world, area)) => measure_smb1_replay_for_level_with_frame_driver_and_provenance(
            machine,
            replay,
            rom_sha256,
            source_sha256,
            2_000_000,
            Smb1LevelIdentity { world, area },
            initial_state_provenance,
            frame_driver,
        ),
        None => measure_smb1_replay_with_frame_driver_and_provenance(
            machine,
            replay,
            rom_sha256,
            source_sha256,
            2_000_000,
            initial_state_provenance,
            frame_driver,
        ),
    }
}

fn parse_smb1_level(args: &[String]) -> Result<Option<(u8, u8)>, String> {
    let Some(value) = option_value(args, "--level") else {
        return Ok(None);
    };
    let (world, area) = value
        .split_once(':')
        .ok_or_else(|| "expected <world>:<area>, for example 3:0".to_string())?;
    if world.is_empty() || area.is_empty() {
        return Err("world and area must both be non-empty".to_string());
    }
    let world = world
        .parse::<u8>()
        .map_err(|_| "world must be an integer from 0 to 255".to_string())?;
    let area = area
        .parse::<u8>()
        .map_err(|_| "area must be an integer from 0 to 255".to_string())?;
    Ok(Some((world, area)))
}

const SMB1_DEFAULT_FRAME_PHASE_SCANLINE: u16 = 20;
const SMB1_DEFAULT_FRAME_PHASE_DOT: u16 = 0;

fn parse_frame_driver(args: &[String]) -> Result<FrameDriverConfig, String> {
    parse_frame_driver_with_default(args, FrameDriverConfig::default())
}

fn parse_smb1_frame_driver(args: &[String]) -> Result<FrameDriverConfig, String> {
    let default = FrameDriverConfig::after_boundary(
        SMB1_DEFAULT_FRAME_PHASE_SCANLINE,
        SMB1_DEFAULT_FRAME_PHASE_DOT,
    )
    .map_err(|error| error.to_string())?;
    parse_frame_driver_with_default(args, default)
}

fn parse_frame_driver_with_default(
    args: &[String],
    default: FrameDriverConfig,
) -> Result<FrameDriverConfig, String> {
    let Some(value) = option_value(args, "--frame-phase") else {
        return Ok(default);
    };
    if matches!(value.as_str(), "exact" | "ppu-boundary") {
        return Ok(FrameDriverConfig::default());
    }
    let coordinates = value.strip_prefix("after-boundary:").ok_or_else(|| {
        "--frame-phase must be exact or after-boundary:<scanline>:<dot>".to_string()
    })?;
    let mut parts = coordinates.split(':');
    let scanline = parts
        .next()
        .ok_or_else(|| "frame phase is missing its scanline".to_string())?
        .parse::<u16>()
        .map_err(|_| "frame phase scanline must be an unsigned integer".to_string())?;
    let dot = parts
        .next()
        .ok_or_else(|| "frame phase is missing its dot".to_string())?
        .parse::<u16>()
        .map_err(|_| "frame phase dot must be an unsigned integer".to_string())?;
    if parts.next().is_some() {
        return Err("frame phase accepts exactly one scanline and one dot".to_string());
    }
    FrameDriverConfig::after_boundary(scanline, dot).map_err(|error| error.to_string())
}

fn frame_phase_label(phase: FramePhaseSummary) -> String {
    match (phase.scanline, phase.dot) {
        (Some(scanline), Some(dot)) => format!("{}:{scanline}:{dot}", phase.mode),
        _ => phase.mode.to_string(),
    }
}

/// Whether search execution skips the write-only visible-pixel surface.
///
/// Only the search commands set this, and each of them reports the resulting
/// mode, so no other command's framebuffer evidence can change silently.
static HEADLESS_VIDEO: AtomicBool = AtomicBool::new(false);
/// CPU engine copied into each initial CLI machine before worker cloning.
static CLI_EXECUTION_ENGINE: AtomicU8 = AtomicU8::new(0);

/// Stable report value for the selected video-output mode.
const VIDEO_OUTPUT_ENABLED: &str = "enabled";
const VIDEO_OUTPUT_HEADLESS: &str = "headless";

/// Select the search video-output mode for every machine this command loads.
fn set_headless_video(headless: bool) {
    HEADLESS_VIDEO.store(headless, Ordering::Relaxed);
}

/// Return the stable report value for the selected video-output mode.
fn video_output_mode(headless: bool) -> &'static str {
    if headless {
        VIDEO_OUTPUT_HEADLESS
    } else {
        VIDEO_OUTPUT_ENABLED
    }
}

fn load_powered_on_machine(path: &str) -> Result<nes_core::NesMachine, String> {
    let mut machine = load_machine_for_cli(path)?;
    machine.reset_pristine();
    Ok(machine)
}

fn load_machine_for_cli(path: &str) -> Result<nes_core::NesMachine, String> {
    let mut machine = nes_core::NesMachine::from_file(path).map_err(|error| error.to_string())?;
    machine
        .set_execution_engine(selected_execution_engine())
        .map_err(|error| error.to_string())?;
    if HEADLESS_VIDEO.load(Ordering::Relaxed) {
        // The PPU keeps its complete pipeline, sprite-zero status, mapper
        // timing, and NMI behavior; only the visible-pixel commits are
        // skipped. Every CPU-visible and PPU-internal value is unchanged.
        machine.set_video_output_enabled(false);
    }
    Ok(machine)
}

fn selected_execution_engine() -> ExecutionEngine {
    if CLI_EXECUTION_ENGINE.load(Ordering::Relaxed) == 1 {
        ExecutionEngine::Jit
    } else {
        ExecutionEngine::Interpreter
    }
}

fn reference_state_for_frame(
    absolute_frame: u64,
    branch_frame: usize,
    reference_states: &[Smb1FrameState],
) -> Option<&Smb1FrameState> {
    let branch_frame = u64::try_from(branch_frame).ok()?;
    let relative_frame = absolute_frame.checked_sub(branch_frame)?;
    let relative_frame = usize::try_from(relative_frame).ok()?;
    reference_states.get(relative_frame)
}

fn build_smb1_reference_trajectory(
    mut machine: nes_core::NesMachine,
    replay: &nes_core::Replay,
    branch_frame: usize,
    depth: usize,
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
) -> Result<Vec<Smb1FrameState>, String> {
    let available_frames = depth.min(replay.inputs.len().saturating_sub(branch_frame));
    let mut states = Vec::with_capacity(available_frames.saturating_add(1));
    states.push(Smb1FrameState::from_machine_with_ram_fingerprint(&machine));
    for input in replay.inputs[branch_frame..branch_frame + available_frames]
        .iter()
        .copied()
    {
        search_harness::run_frame_with_phase_unobserved(
            &mut machine,
            input,
            instruction_limit_per_frame,
            frame_driver,
        )
        .map_err(|error| format!("Reference trajectory frame failed: {error}"))?;
        states.push(Smb1FrameState::from_machine_with_ram_fingerprint(&machine));
    }
    Ok(states)
}

/// Parsed and loaded SMB1 search inputs before any emulation work.
struct Smb1SearchInputs {
    rom_sha256: [u8; 32],
    options: Smb1SearchOptions,
    loaded: search_harness::LoadedMovie,
}

fn load_smb1_search_inputs(args: &[String]) -> Result<Smb1SearchInputs, String> {
    let rom_bytes = read_file(&args[2], "ROM")?;
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let options = parse_smb1_search_options(args)?;
    let loaded = load_movie_for_cli(&args[3], &rom_bytes, options.mode)
        .map_err(|error| format!("Baseline load failed: {error}"))?;
    Ok(Smb1SearchInputs {
        rom_sha256,
        options,
        loaded,
    })
}

fn build_smb1_search_context(
    rom_path: &str,
    rom_sha256: [u8; 32],
    loaded: search_harness::LoadedMovie,
    options: Smb1SearchOptions,
) -> Result<Smb1SearchContext, String> {
    let machine =
        load_machine_for_cli(rom_path).map_err(|error| format!("ROM load failed: {error}"))?;
    let checkpoint = machine_at_replay_frame_with_frame_driver(
        machine,
        &loaded.replay,
        options.branch_frame,
        2_000_000,
        options.frame_driver,
    )
    .map_err(|error| format!("SMB1 checkpoint failed: {error}"))?;
    build_smb1_search_context_from_checkpoint(rom_sha256, loaded, options, checkpoint)
}

fn build_smb1_search_context_from_checkpoint(
    rom_sha256: [u8; 32],
    loaded: search_harness::LoadedMovie,
    options: Smb1SearchOptions,
    checkpoint: nes_core::NesMachine,
) -> Result<Smb1SearchContext, String> {
    validate_smb1_checkpoint_frame(&checkpoint, options.branch_frame)?;
    let config = SearchConfig {
        candidates: smb1_search_candidates(),
        depth: options.depth,
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        instruction_limit_per_frame: 2_000_000,
        legality_mode: options.mode,
        target_score: options.waypoint.and_then(|waypoint| {
            matches!(
                waypoint,
                Smb1WaypointProfile::RamAreaPointer { .. }
                    | Smb1WaypointProfile::FlagpolePostLatch { .. }
                    | Smb1WaypointProfile::FlagpoleGateOpen { .. }
            )
            .then_some(0)
        }),
        baseline_inputs: None,
        frame_driver: options.frame_driver,
    };
    let objective = options.waypoint.map_or_else(
        || Smb1SearchObjective::new(options.target_level),
        |waypoint| Smb1SearchObjective::with_waypoint(options.target_level, waypoint),
    );
    let reference_states = build_smb1_reference_trajectory(
        checkpoint.clone(),
        &loaded.replay,
        options.branch_frame,
        options.depth,
        config.instruction_limit_per_frame,
        config.frame_driver,
    )?;
    let scoring_reference_states = reference_states.clone();
    let branch_frame = options.branch_frame;
    let result = search_from_baseline_checkpoint(
        checkpoint,
        &loaded.replay,
        &rom_sha256,
        options.branch_frame,
        &config,
        move |machine| {
            let reference = reference_state_for_frame(
                machine.state.ppu.frame,
                branch_frame,
                &scoring_reference_states,
            );
            objective.score_with_reference(machine, reference)
        },
    )
    .map_err(|error| format!("SMB1 search failed: {error}"))?;
    let checkpoint_identity = smb1_checkpoint_identity(
        &result.branch_machine,
        &rom_sha256,
        &loaded.source_sha256,
        options.target_level,
        options.mode,
    );
    Ok(Smb1SearchContext {
        rom_sha256,
        options,
        loaded,
        config,
        objective,
        reference_states,
        checkpoint_identity,
        result,
    })
}

fn validate_smb1_checkpoint_frame(
    machine: &nes_core::NesMachine,
    expected_frame: usize,
) -> Result<(), String> {
    let expected_frame = u64::try_from(expected_frame)
        .map_err(|_| "SMB1 checkpoint frame does not fit the emulator frame type".to_string())?;
    if machine.state.ppu.frame != expected_frame {
        return Err(format!(
            "SMB1 checkpoint frame mismatch: expected {expected_frame}, observed {}",
            machine.state.ppu.frame
        ));
    }
    Ok(())
}

fn advance_smb1_checkpoint(
    machine: &mut nes_core::NesMachine,
    replay: &nes_core::Replay,
    current_frame: usize,
    target_frame: usize,
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
) -> Result<(), String> {
    if target_frame < current_frame {
        return Err(format!(
            "SMB1 checkpoint cursor cannot move backward from {current_frame} to {target_frame}"
        ));
    }
    if target_frame > replay.inputs.len() {
        return Err(format!(
            "SMB1 checkpoint cursor target {target_frame} exceeds baseline input length {}",
            replay.inputs.len()
        ));
    }
    validate_smb1_checkpoint_frame(machine, current_frame)?;
    for input in replay.inputs[current_frame..target_frame].iter().copied() {
        search_harness::run_frame_with_phase_unobserved(
            machine,
            input,
            instruction_limit_per_frame,
            frame_driver,
        )
        .map_err(|error| format!("SMB1 checkpoint cursor frame failed: {error}"))?;
    }
    validate_smb1_checkpoint_frame(machine, target_frame)
}

fn evaluate_smb1_candidates(
    context: &Smb1SearchContext,
    baseline_timing: &Smb1TimingReport,
) -> Result<Vec<Smb1CandidateEvaluation>, String> {
    evaluate_smb1_candidates_with_bound_and_rank(
        context,
        baseline_timing,
        baseline_timing.endpoint_frame,
        None,
    )
}

fn evaluate_smb1_candidates_for_requested_rank(
    context: &Smb1SearchContext,
    baseline_timing: &Smb1TimingReport,
    requested_candidate_rank: Option<usize>,
) -> Result<Vec<Smb1CandidateEvaluation>, String> {
    evaluate_smb1_candidates_with_bound_and_rank(
        context,
        baseline_timing,
        baseline_timing.endpoint_frame,
        requested_candidate_rank,
    )
}

fn evaluate_smb1_candidates_with_bound(
    context: &Smb1SearchContext,
    baseline_timing: &Smb1TimingReport,
    evaluation_bound_frame: Option<u64>,
) -> Result<Vec<Smb1CandidateEvaluation>, String> {
    evaluate_smb1_candidates_with_bound_and_rank(
        context,
        baseline_timing,
        evaluation_bound_frame,
        None,
    )
}

fn evaluate_smb1_candidates_with_bound_and_rank(
    context: &Smb1SearchContext,
    baseline_timing: &Smb1TimingReport,
    evaluation_bound_frame: Option<u64>,
    requested_candidate_rank: Option<usize>,
) -> Result<Vec<Smb1CandidateEvaluation>, String> {
    let level_start_milestone = baseline_timing
        .level_start_milestone
        .ok_or_else(|| "baseline timing lacks a level-start milestone".to_string())?;
    let level_start_state = baseline_timing
        .level_start_state
        .ok_or_else(|| "baseline timing lacks a level-start state".to_string())?;
    // Every retained candidate is evaluated from the same immutable branch
    // checkpoint, so the per-candidate continuations are independent. Bounded
    // workers evaluate them concurrently and the results are merged back in
    // rank order, which is the order the sequential loop produced.
    search_harness::parallel::map_ordered(
        &context.result.result.ranked_candidates,
        |rank, candidate| -> Result<Smb1CandidateEvaluation, String> {
            let candidate_inputs = context.result.candidate_inputs_for(&candidate.inputs);
            let candidate_replay = branch_replay_for_inputs(
                &context.loaded.replay,
                candidate_inputs.clone(),
                context.rom_sha256,
                context.options.mode,
                &context.result.branch_machine.cartridge,
            );
            let candidate_source_sha256 = nes_cartridge::sha256::sha256(&candidate_replay.encode());
            let candidate_evaluation_bound = requested_candidate_rank
                .filter(|requested_rank| *requested_rank != rank.saturating_add(1))
                .map(|_| u64::try_from(context.options.branch_frame).unwrap_or(u64::MAX))
                .or(evaluation_bound_frame);
            let segment_options = Smb1SegmentOptions {
                input_frames: candidate_inputs.len(),
                rom_sha256: context.rom_sha256,
                baseline_source_sha256: context.loaded.source_sha256,
                source_sha256: candidate_source_sha256,
                legality_mode: context.options.mode,
                target_level: context.options.target_level,
                result_boundary: context.options.result_boundary,
                checkpoint: context.checkpoint_identity.clone(),
                level_start_milestone,
                level_start_state,
                instruction_limit_per_frame: context.config.instruction_limit_per_frame,
                evaluation_bound_frame: candidate_evaluation_bound,
            };
            let candidate_timing = measure_smb1_segment_from_checkpoint_with_frame_driver(
                &mut context.result.branch_machine.clone(),
                &candidate_inputs[context.options.branch_frame..],
                &segment_options,
                context.config.frame_driver,
            )
            .map_err(|error| format!("Candidate rank {rank} timing failed: {error}"))?;
            let comparison =
                compare_smb1_timings(baseline_timing.clone(), candidate_timing.clone())
                    .map_err(|error| format!("Candidate rank {rank} comparison failed: {error}"))?;
            let branch_object_evidence = Smb1ObjectEvidence::from_machine(&candidate.machine);
            let branch_progress = context.objective.progress_with_reference(
                &candidate.machine,
                reference_state_for_frame(
                    candidate.machine.state.ppu.frame,
                    context.options.branch_frame,
                    &context.reference_states,
                ),
            );
            Ok(Smb1CandidateEvaluation {
                candidate_rank: rank.saturating_add(1),
                rank,
                score: candidate.score,
                replacement_frames: candidate.inputs.len(),
                replacement_inputs: smb1_input_evidence(
                    &candidate.inputs,
                    context.options.branch_frame,
                    context.options.mode,
                ),
                branch_progress,
                branch_object_evidence,
                branch_hotspot_signature: branch_progress.hotspot_signature,
                comparable: comparison.complete,
                timing: candidate_timing,
                comparison: Smb1SearchComparison::from(&comparison, "checkpoint-segment"),
                candidate_minus_baseline_frames: comparison.happylee_minus_maru_frames,
                candidate_minus_baseline_rule_adjusted_frames: comparison
                    .happylee_minus_maru_rule_adjusted_frames,
                clean_reset_timing: None,
                clean_reset_comparison: None,
                clean_reset_validated: false,
            })
        },
    )
    .into_iter()
    .collect()
}

fn smb1_input_evidence(
    inputs: &[FrameInput],
    branch_frame: usize,
    legality_mode: LegalityMode,
) -> Vec<Smb1InputEvidence> {
    inputs
        .iter()
        .copied()
        .enumerate()
        .map(|(replacement_index, input)| Smb1InputEvidence {
            replacement_index,
            absolute_frame: branch_frame.saturating_add(replacement_index),
            port1: input.port1,
            port2: input.port2,
            port1_buttons: smb1_button_names(input.port1),
            port2_buttons: smb1_button_names(input.port2),
            legal_under_policy: legality_mode.is_valid(input.port1)
                && legality_mode.is_valid(input.port2),
        })
        .collect()
}

fn smb1_button_names(buttons: u8) -> Vec<&'static str> {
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
    .filter_map(|(name, mask)| (buttons & mask != 0).then_some(name))
    .collect()
}

fn select_smb1_candidate(
    result: &search_harness::BaselineSearchResult,
    retained_candidates: &[Smb1CandidateEvaluation],
    requested_candidate_rank: Option<usize>,
) -> Result<usize, String> {
    let selected_index = if let Some(requested_rank) = requested_candidate_rank {
        candidate_rank_index(
            retained_candidates
                .iter()
                .map(|candidate| candidate.candidate_rank),
            requested_rank,
            retained_candidates.len(),
        )?
    } else {
        retained_candidates
            .iter()
            .enumerate()
            .min_by_key(|(_, candidate)| {
                (
                    smb1_full_flagpole_priority(candidate),
                    u8::from(!candidate.comparable),
                    candidate
                        .candidate_minus_baseline_frames
                        .unwrap_or(i64::MAX),
                    candidate.score,
                    candidate.rank,
                )
            })
            .map_or(0, |(index, _)| index)
    };
    if result
        .result
        .ranked_candidates
        .get(selected_index)
        .is_none()
    {
        return Err("search returned no retained SMB1 candidates".to_string());
    }
    if retained_candidates.get(selected_index).is_none() {
        return Err("selected SMB1 candidate evaluation is missing".to_string());
    }
    Ok(selected_index)
}

/// Keep the record-relevant full flagpole search signal ahead of ordinary
/// flagpole timing. A broad `FlagpoleGlitch` label is insufficient: the
/// baseline can have that label while still walking to the end of the level.
/// Bounded high-contact/no-walk evidence is retained ahead of low-contact
/// walks, but it can never itself pass the promotion gate.
fn smb1_full_flagpole_priority(candidate: &Smb1CandidateEvaluation) -> u8 {
    if candidate.timing.result_boundary == Smb1ResultBoundary::CourseTransition {
        return 0;
    }
    candidate
        .timing
        .finish_evidence
        .as_ref()
        .map_or(3, |evidence| match evidence.post_contact_outcome {
            Smb1FlagpolePostContactOutcome::ConfirmedFull => 0,
            Smb1FlagpolePostContactOutcome::HighContactNoWalkBounded => 1,
            Smb1FlagpolePostContactOutcome::HighContactTimeout => 2,
            _ => 3,
        })
}

fn candidate_rank_index<I>(
    mut ranks: I,
    requested_rank: usize,
    available_count: usize,
) -> Result<usize, String>
where
    I: Iterator<Item = usize>,
{
    if requested_rank == 0 {
        return Err("Candidate rank is one-based and must be greater than zero".to_string());
    }
    ranks.position(|rank| rank == requested_rank).ok_or_else(|| {
        format!(
            "Requested candidate rank {requested_rank} is not retained; available ranks are 1 through {available_count}"
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrontierCandidateSummary {
    variant: Option<Smb1FinishVariant>,
    comparable: bool,
    delta: Option<i64>,
    score: u64,
    rank: usize,
    hotspot_signature: Option<Smb1HotspotSignature>,
}

fn frontier_candidate_summary(candidate: &Smb1CandidateEvaluation) -> FrontierCandidateSummary {
    FrontierCandidateSummary {
        variant: candidate.timing.finish_variant,
        comparable: candidate.comparable,
        delta: candidate.candidate_minus_baseline_frames,
        score: candidate.score,
        rank: candidate.rank,
        hotspot_signature: Some(candidate.branch_hotspot_signature),
    }
}

fn frontier_candidate_order_key(summary: FrontierCandidateSummary) -> (u8, i64, u64, usize) {
    (
        u8::from(!summary.comparable),
        summary.delta.unwrap_or(i64::MAX),
        summary.score,
        summary.rank,
    )
}

fn frontier_finish_policy_lane(
    policy: Smb1FrontierRoutePolicy,
    target_finish_variant: Option<Smb1FinishVariant>,
    observed_finish_variant: Option<Smb1FinishVariant>,
) -> u8 {
    match policy {
        Smb1FrontierRoutePolicy::Balanced => 0,
        Smb1FrontierRoutePolicy::TargetFinishFirst => {
            match (target_finish_variant, observed_finish_variant) {
                (Some(target), Some(observed)) if target == observed => 0,
                (Some(_), None) => 1,
                _ => 2,
            }
        }
    }
}

fn frontier_candidate_order_key_with_policy(
    summary: FrontierCandidateSummary,
    policy: Smb1FrontierRoutePolicy,
    target_finish_variant: Option<Smb1FinishVariant>,
) -> (u8, u8, i64, u64, usize) {
    let (not_comparable, delta, score, rank) = frontier_candidate_order_key(summary);
    (
        frontier_finish_policy_lane(policy, target_finish_variant, summary.variant),
        not_comparable,
        delta,
        score,
        rank,
    )
}

fn select_route_candidate_indices(
    evaluations: &[Smb1CandidateEvaluation],
    route_fanout: usize,
    policy: Smb1FrontierRoutePolicy,
    target_finish_variant: Option<Smb1FinishVariant>,
) -> Vec<usize> {
    let summaries = evaluations
        .iter()
        .map(frontier_candidate_summary)
        .collect::<Vec<_>>();
    if matches!(policy, Smb1FrontierRoutePolicy::Balanced) && target_finish_variant.is_none() {
        return select_route_summary_indices(&summaries, route_fanout);
    }
    select_route_summary_indices_with_policy(
        &summaries,
        route_fanout,
        policy,
        target_finish_variant,
    )
}

fn select_route_summary_indices(
    summaries: &[FrontierCandidateSummary],
    route_slots: usize,
) -> Vec<usize> {
    select_route_summary_indices_with_policy(
        summaries,
        route_slots,
        Smb1FrontierRoutePolicy::Balanced,
        None,
    )
}

fn select_route_summary_indices_with_policy(
    summaries: &[FrontierCandidateSummary],
    route_slots: usize,
    policy: Smb1FrontierRoutePolicy,
    target_finish_variant: Option<Smb1FinishVariant>,
) -> Vec<usize> {
    if route_slots == 0 || summaries.is_empty() {
        return Vec::new();
    }
    let mut ordered = (0..summaries.len()).collect::<Vec<_>>();
    ordered.sort_by_key(|index| {
        frontier_candidate_order_key_with_policy(summaries[*index], policy, target_finish_variant)
    });
    let mut selected = Vec::with_capacity(route_slots.min(ordered.len()));
    let mut variants = Vec::new();
    let mut hotspot_signatures = Vec::new();
    for index in &ordered {
        if selected.len() >= route_slots {
            break;
        }
        let variant = summaries[*index].variant;
        if variants.contains(&variant) {
            continue;
        }
        if let Some(signature) = summaries[*index].hotspot_signature {
            if hotspot_signatures.contains(&signature) {
                continue;
            }
            hotspot_signatures.push(signature);
        }
        variants.push(variant);
        selected.push(*index);
    }
    for index in ordered {
        if selected.len() >= route_slots {
            break;
        }
        if !selected.contains(&index) {
            selected.push(index);
        }
    }
    selected
}

fn checkpoint_candidate_can_beat_baseline(comparison: &Smb1SearchComparison) -> bool {
    comparison_record_eligible(comparison)
        && comparison
            .candidate_minus_baseline_frames
            .is_some_and(|delta| delta < 0)
}

fn comparison_record_eligible(comparison: &Smb1SearchComparison) -> bool {
    comparison.complete
        && comparison.comparable
        && (comparison.candidate_result_boundary == Smb1ResultBoundary::CourseTransition
            || comparison.evidence.flagpole_glitch_kind_classified)
}

fn checkpoint_promotion_reason(comparison: &Smb1SearchComparison) -> &'static str {
    if !comparison.complete
        || !comparison.comparable
        || (comparison.candidate_result_boundary == Smb1ResultBoundary::FlagContact
            && !comparison.evidence.flagpole_glitch_kind_classified)
    {
        SMB1_PROMOTION_SKIPPED_NOT_COMPARABLE
    } else if comparison_is_sub_rule_only(comparison) {
        SMB1_PROMOTION_SKIPPED_SUB_RULE_ONLY
    } else {
        SMB1_PROMOTION_SKIPPED_DELTA_NON_NEGATIVE
    }
}

fn checkpoint_promotion_reason_with_timing(
    timing: &Smb1TimingReport,
    comparison: &Smb1SearchComparison,
) -> &'static str {
    if timing.termination_reason == "evaluation_bound_reached" {
        SMB1_PROMOTION_SKIPPED_EVALUATION_BOUND
    } else if timing.endpoint_frame.is_none() {
        SMB1_PROMOTION_SKIPPED_ENDPOINT_NOT_REACHED
    } else {
        checkpoint_promotion_reason(comparison)
    }
}

fn comparison_is_sub_rule_only(comparison: &Smb1SearchComparison) -> bool {
    comparison
        .candidate_minus_baseline_frames
        .is_some_and(|delta| delta < 0)
        && comparison
            .candidate_minus_baseline_rule_adjusted_frames
            .is_some_and(|delta| delta >= 0)
}

fn comparison_effective_delta(comparison: &Smb1SearchComparison) -> Option<i64> {
    comparison
        .candidate_minus_baseline_rule_adjusted_frames
        .or(comparison.candidate_minus_baseline_frames)
}

fn validate_selected_smb1_candidate(
    rom_path: &str,
    context: &Smb1SearchContext,
    baseline_timing: &Smb1TimingReport,
    replay: &nes_core::Replay,
) -> Result<Smb1CleanResetValidation, String> {
    let candidate_timing = measure_smb1_candidate_with_frame_driver(
        rom_path,
        replay,
        &context.rom_sha256,
        context.options.target_level,
        context.options.result_boundary,
        context.config.frame_driver,
    )
    .map_err(|error| format!("Selected candidate clean-reset timing failed: {error}"))?;
    let full_comparison = compare_smb1_timings(baseline_timing.clone(), candidate_timing.clone())
        .map_err(|error| {
        format!("Selected candidate clean-reset comparison failed: {error}")
    })?;
    let comparison = Smb1SearchComparison::from(&full_comparison, "clean-reset-full-replay");
    let mut full_machine = load_machine_for_cli(rom_path)
        .map_err(|error| format!("Candidate replay ROM reload failed: {error}"))?;
    let full_replay = run_replay_with_frame_driver(
        &mut full_machine,
        replay,
        &context.rom_sha256,
        context.config.instruction_limit_per_frame,
        context.config.frame_driver,
    )
    .map_err(|error| format!("Candidate full replay failed: {error}"))?;
    let candidate_delta = comparison.candidate_minus_baseline_frames;
    let effective_candidate_delta = comparison_effective_delta(&comparison);
    let record_candidate = comparison_record_eligible(&comparison)
        && effective_candidate_delta.is_some_and(|delta| delta < 0);
    let record_reason = smb1_record_reason(&comparison, candidate_delta, record_candidate);
    Ok(Smb1CleanResetValidation {
        candidate_timing,
        comparison,
        full_replay,
        record_candidate,
        record_reason,
    })
}

fn resolve_smb1_promotion(
    rom_path: &str,
    context: &Smb1SearchContext,
    baseline_timing: &Smb1TimingReport,
    replay: &nes_core::Replay,
    checkpoint_candidate_timing: Smb1TimingReport,
    checkpoint_comparison: &Smb1SearchComparison,
) -> Result<Smb1PromotionResult, String> {
    let clean_reset_attempted = checkpoint_candidate_can_beat_baseline(checkpoint_comparison);
    if !clean_reset_attempted {
        let candidate_delta = checkpoint_comparison.candidate_minus_baseline_frames;
        let promotion_reason = checkpoint_promotion_reason_with_timing(
            &checkpoint_candidate_timing,
            checkpoint_comparison,
        );
        return Ok(Smb1PromotionResult {
            candidate_timing: checkpoint_candidate_timing,
            comparison: checkpoint_comparison.clone(),
            clean_reset_timing: None,
            clean_reset_comparison: None,
            clean_reset_attempted: false,
            clean_reset_validated: false,
            full_replay: None,
            promotion_reason,
            record_candidate: false,
            record_reason: smb1_record_reason(checkpoint_comparison, candidate_delta, false),
        });
    }

    let validation = validate_selected_smb1_candidate(rom_path, context, baseline_timing, replay)?;
    let promotion_reason = if validation.record_candidate {
        SMB1_PROMOTION_VALIDATED_PROMOTED
    } else if comparison_is_sub_rule_only(&validation.comparison) {
        SMB1_PROMOTION_VALIDATED_SUB_RULE_ONLY
    } else {
        SMB1_PROMOTION_VALIDATED_REJECTED
    };
    Ok(Smb1PromotionResult {
        candidate_timing: validation.candidate_timing.clone(),
        comparison: validation.comparison.clone(),
        clean_reset_timing: Some(validation.candidate_timing),
        clean_reset_comparison: Some(validation.comparison),
        clean_reset_attempted: true,
        clean_reset_validated: true,
        full_replay: Some(validation.full_replay),
        promotion_reason,
        record_candidate: validation.record_candidate,
        record_reason: validation.record_reason,
    })
}

fn apply_smb1_promotion_to_selected(
    retained_candidates: &mut [Smb1CandidateEvaluation],
    selected_index: usize,
    promotion: &Smb1PromotionResult,
) {
    if let Some(selected_evaluation) = retained_candidates.get_mut(selected_index) {
        selected_evaluation
            .clean_reset_timing
            .clone_from(&promotion.clean_reset_timing);
        selected_evaluation
            .clean_reset_comparison
            .clone_from(&promotion.clean_reset_comparison);
        selected_evaluation.clean_reset_validated = promotion.clean_reset_validated;
    }
}

fn write_smb1_promotion_ai_report(
    context: &Smb1SearchContext,
    finish_options: &Smb1FinishOptions,
    promotion: &Smb1PromotionResult,
) -> Result<(), String> {
    write_smb1_ai_report(&Smb1AiReportRequest {
        path: finish_options.ai_output.as_deref(),
        result: &context.result,
        rom_sha256: &context.rom_sha256,
        config: &context.config,
        loaded: &context.loaded,
        reference_states: &context.reference_states,
        target_level: context.options.target_level,
        result_boundary: context.options.result_boundary,
        artifact_path: finish_options.output.clone(),
        checkpoint_identity: &context.checkpoint_identity,
        clean_reset_attempted: promotion.clean_reset_attempted,
        clean_reset_validated: promotion.clean_reset_validated,
        promotion_reason: promotion.promotion_reason,
        record_candidate: promotion.record_candidate,
    })
    .map_err(|error| format!("AI report write failed: {error}"))
}

fn build_smb1_search_report(
    context: &Smb1SearchContext,
    parts: Smb1SearchReportParts,
) -> Smb1SearchReport {
    let Smb1SearchReportParts {
        baseline_branch_progress,
        candidate_branch_progress,
        candidate_score,
        selected_rank,
        retained_candidates,
        checkpoint_candidate_timing,
        checkpoint_comparison,
        baseline_timing,
        promotion,
        requested_candidate_rank,
        candidate_replay_path,
    } = parts;
    let Smb1PromotionResult {
        candidate_timing,
        comparison,
        clean_reset_attempted,
        clean_reset_timing,
        clean_reset_validated,
        full_replay,
        promotion_reason,
        record_candidate,
        record_reason,
        ..
    } = promotion;
    let independent_clean_reset_course_transition_status = if clean_reset_validated
        && clean_reset_timing.as_ref().is_some_and(|timing| {
            timing
                .exit_phase_evidence
                .is_some_and(|evidence| evidence.course_transition.is_some())
        }) {
        "observed"
    } else {
        "not_observed"
    };
    Smb1SearchReport {
        schema: "nes-smb1-search",
        schema_version: 16,
        video_output: video_output_mode(context.options.headless_video),
        target_level: context.options.target_level,
        legality_mode: legality_mode_label(context.options.mode),
        result_boundary: context.options.result_boundary,
        waypoint: context.options.waypoint,
        waypoint_sampling_scope: smb1_waypoint_sampling_scope(context.options.waypoint),
        waypoint_target_predicate: smb1_waypoint_target_predicate(context.options.waypoint),
        branch_frame: context.options.branch_frame,
        depth: context.options.depth,
        beam_width: context.options.beam_width,
        diversity_policy: smb1_diversity_policy(context.options.exploration_slots),
        exploration_slots: context.options.exploration_slots,
        frame_phase: context.config.frame_driver.phase_summary(),
        checkpoint_identity: context.checkpoint_identity.clone(),
        baseline_branch_progress,
        candidate_branch_progress,
        candidate_score,
        requested_candidate_rank,
        selected_candidate_rank: selected_rank.saturating_add(1),
        selected_rank,
        search_stats: context.result.result.stats,
        retained_candidates,
        checkpoint_candidate_timing,
        checkpoint_comparison,
        baseline_timing,
        candidate_timing,
        comparison,
        clean_reset_attempted,
        clean_reset_validated,
        independent_clean_reset_course_transition_status,
        full_replay,
        promotion_reason,
        candidate_replay_path,
        record_candidate,
        record_reason,
    }
}

fn finish_smb1_search(
    rom_path: &str,
    context: &Smb1SearchContext,
    baseline_timing: Smb1TimingReport,
    mut retained_candidates: Vec<Smb1CandidateEvaluation>,
    selected_index: usize,
    finish_options: Smb1FinishOptions,
) -> Result<Smb1SearchRun, String> {
    let selected = context
        .result
        .result
        .ranked_candidates
        .get(selected_index)
        .ok_or_else(|| "search returned no retained SMB1 candidates".to_string())?;
    let selected_inputs = selected.inputs.clone();
    let selected_score = selected.score;
    let baseline_branch_progress = context.objective.progress_with_reference(
        &context.result.branch_machine,
        reference_state_for_frame(
            context.result.branch_machine.state.ppu.frame,
            context.options.branch_frame,
            &context.reference_states,
        ),
    );
    let (
        selected_rank,
        candidate_branch_progress,
        checkpoint_candidate_timing,
        checkpoint_comparison,
    ) = retained_candidates
        .get(selected_index)
        .map(|evaluation| {
            (
                evaluation.rank,
                evaluation.branch_progress,
                evaluation.timing.clone(),
                evaluation.comparison.clone(),
            )
        })
        .ok_or_else(|| "selected SMB1 candidate evaluation is missing".to_string())?;
    let replay = branch_replay_for_inputs(
        &context.loaded.replay,
        context.result.candidate_inputs_for(&selected_inputs),
        context.rom_sha256,
        context.options.mode,
        &context.result.branch_machine.cartridge,
    );
    write_optional_replay(finish_options.output.as_deref(), &replay)
        .map_err(|error| format!("Candidate replay write failed: {error}"))?;
    let promotion = resolve_smb1_promotion(
        rom_path,
        context,
        &baseline_timing,
        &replay,
        checkpoint_candidate_timing.clone(),
        &checkpoint_comparison,
    )?;
    apply_smb1_promotion_to_selected(&mut retained_candidates, selected_index, &promotion);
    write_smb1_promotion_ai_report(context, &finish_options, &promotion)?;
    let report = build_smb1_search_report(
        context,
        Smb1SearchReportParts {
            baseline_branch_progress,
            candidate_branch_progress,
            candidate_score: selected_score,
            selected_rank,
            retained_candidates,
            checkpoint_candidate_timing,
            checkpoint_comparison,
            baseline_timing,
            promotion,
            requested_candidate_rank: finish_options.requested_candidate_rank,
            candidate_replay_path: finish_options.output.clone(),
        },
    );
    Ok(Smb1SearchRun {
        report,
        output: finish_options.output,
        ai_output: finish_options.ai_output,
    })
}

fn search_smb1_command(args: &[String]) -> ExitCode {
    if args.len() < 6 {
        eprintln!(
            "Usage: search-harness search-smb1 <rom> <baseline.fm2|baseline.replay> <branch-frame> <depth> --level <world>:<area> [--result-boundary flag-contact|course-transition] [--waypoint flying-fish|ram-area-pointer:HEX|flagpole-post-latch:CONTACT_Y:MIN_PLAYER_Y|flagpole-gate-open] [--beam N] [--exploration-slots N] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--candidate-rank N] [--headless-video] [--json report.json] [--ai-json report.json] [--output candidate.nesreplay] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let requested_candidate_rank = match parse_candidate_rank(args) {
        Ok(rank) => rank,
        Err(error) => return report_error(&error),
    };
    let inputs = match load_smb1_search_inputs(args) {
        Ok(inputs) => inputs,
        Err(error) => return report_error(&error),
    };
    let Smb1SearchInputs {
        rom_sha256,
        options,
        loaded,
    } = inputs;
    set_headless_video(options.headless_video);
    // The branch checkpoint and the unchanged baseline measurement replay the
    // same source independently, so run them concurrently. Both are pure
    // functions of the loaded movie and produce their existing results.
    let target_level = options.target_level;
    let result_boundary = options.result_boundary;
    let frame_driver = options.frame_driver;
    let baseline_movie = loaded.clone();
    let (context, baseline_timing) = search_harness::parallel::join(
        || build_smb1_search_context(&args[2], rom_sha256, loaded, options),
        || -> Result<search_harness::Smb1TimingReport, String> {
            let mut baseline_machine = load_machine_for_cli(&args[2])
                .map_err(|error| format!("Baseline ROM reload failed: {error}"))?;
            measure_smb1_for_cli_with_result_boundary(
                &mut baseline_machine,
                &baseline_movie.replay,
                &rom_sha256,
                &baseline_movie.source_sha256,
                Some((target_level.world, target_level.area)),
                result_boundary,
                frame_driver,
            )
            .map_err(|error| format!("Baseline timing failed: {error}"))
        },
    );
    let context = match context {
        Ok(context) => context,
        Err(error) => return report_error(&error),
    };
    let baseline_timing = match baseline_timing {
        Ok(report) => report,
        Err(error) => return report_error(&error),
    };
    let Smb1SearchContext { ref result, .. } = context;
    let retained_candidates = match evaluate_smb1_candidates_for_requested_rank(
        &context,
        &baseline_timing,
        requested_candidate_rank,
    ) {
        Ok(candidates) => candidates,
        Err(error) => return report_error(&error),
    };
    let selected_index =
        match select_smb1_candidate(result, &retained_candidates, requested_candidate_rank) {
            Ok(index) => index,
            Err(error) => return report_error(&error),
        };
    let run = match finish_smb1_search(
        &args[2],
        &context,
        baseline_timing,
        retained_candidates,
        selected_index,
        Smb1FinishOptions {
            output: replay_output_arg(args),
            ai_output: option_value(args, "--ai-json"),
            requested_candidate_rank,
        },
    ) {
        Ok(run) => run,
        Err(error) => return report_error(&error),
    };
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &run.report) {
            return report_error(&format!("Search report write failed: {error}"));
        }
    }
    print_smb1_summary(&run.report, run.output.as_deref(), run.ai_output.as_deref());
    ExitCode::SUCCESS
}

fn search_smb1_waypoint_command(args: &[String]) -> ExitCode {
    if args.len() < 6 {
        eprintln!(
            "Usage: search-harness search-smb1-waypoint <rom> <baseline.fm2|baseline.replay> <branch-frame> <depth> --level <world>:<area> --waypoint ram-area-pointer:HEX [--beam N] [--exploration-slots N] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--candidate-rank N] [--headless-video] [--json report.json] [--output candidate.nesreplay] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let requested_candidate_rank = match parse_candidate_rank(args) {
        Ok(rank) => rank,
        Err(error) => return report_error(&error),
    };
    let run = match prepare_smb1_waypoint_search(args) {
        Ok(run) => run,
        Err(error) => return report_error(&error),
    };
    let report = match build_smb1_waypoint_search_report(args, &run, requested_candidate_rank) {
        Ok(report) => report,
        Err(error) => return report_error(&error),
    };
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("Route B search report write failed: {error}"));
        }
    }
    print_smb1_waypoint_summary(&report);
    ExitCode::SUCCESS
}

fn prepare_smb1_waypoint_search(args: &[String]) -> Result<Smb1WaypointSearchRun, String> {
    let Smb1SearchInputs {
        rom_sha256,
        options,
        loaded,
    } = load_smb1_search_inputs(args)?;
    let Some(waypoint @ Smb1WaypointProfile::RamAreaPointer { .. }) = options.waypoint else {
        return Err(
            "search-smb1-waypoint requires --waypoint ram-area-pointer:HEX; no RAM-seeded state is accepted"
                .to_string(),
        );
    };
    set_headless_video(options.headless_video);
    let machine =
        load_machine_for_cli(&args[2]).map_err(|error| format!("ROM load failed: {error}"))?;
    let checkpoint = machine_at_replay_frame_with_frame_driver(
        machine,
        &loaded.replay,
        options.branch_frame,
        2_000_000,
        options.frame_driver,
    )
    .map_err(|error| format!("SMB1 checkpoint failed: {error}"))?;
    validate_smb1_checkpoint_frame(&checkpoint, options.branch_frame)?;
    let baseline_end = options
        .branch_frame
        .saturating_add(options.depth)
        .min(loaded.replay.inputs.len());
    let config = SearchConfig {
        candidates: smb1_search_candidates(),
        depth: options.depth,
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        instruction_limit_per_frame: 2_000_000,
        legality_mode: options.mode,
        target_score: Some(0),
        baseline_inputs: Some(loaded.replay.inputs[options.branch_frame..baseline_end].to_vec()),
        frame_driver: options.frame_driver,
    };
    let objective = Smb1SearchObjective::with_waypoint(options.target_level, waypoint);
    let reference_states = build_smb1_reference_trajectory(
        checkpoint.clone(),
        &loaded.replay,
        options.branch_frame,
        options.depth,
        config.instruction_limit_per_frame,
        config.frame_driver,
    )?;
    let scoring_reference_states = reference_states.clone();
    let branch_frame = options.branch_frame;
    let result = search_ace_with_waypoint(
        checkpoint.clone(),
        &config,
        waypoint,
        move |machine, evidence| {
            if evidence.first_smb1_waypoint.is_some() {
                0
            } else {
                objective.score_with_reference(
                    machine,
                    reference_state_for_frame(
                        machine.state.ppu.frame,
                        branch_frame,
                        &scoring_reference_states,
                    ),
                )
            }
        },
    )
    .map_err(|error| format!("Route B search failed: {error}"))?;
    Ok(Smb1WaypointSearchRun {
        rom_sha256,
        options,
        loaded,
        checkpoint,
        config,
        objective,
        waypoint,
        reference_states,
        result,
    })
}

fn summarize_retained_waypoints(candidates: &[AceSearchCandidate]) -> RetainedWaypointSummary {
    let mut summary = RetainedWaypointSummary {
        candidate_count: 0,
        max_hits: 0,
        first_hit: None,
    };
    for candidate in candidates {
        summary.max_hits = summary.max_hits.max(candidate.evidence.smb1_waypoint_hits);
        if candidate.evidence.first_smb1_waypoint.is_some() {
            summary.candidate_count = summary.candidate_count.saturating_add(1);
            if summary.first_hit.is_none() {
                summary.first_hit = candidate.evidence.first_smb1_waypoint;
            }
        }
    }
    summary
}

fn build_smb1_waypoint_search_report(
    args: &[String],
    run: &Smb1WaypointSearchRun,
    requested_candidate_rank: Option<usize>,
) -> Result<Smb1WaypointSearchReport, String> {
    let ranked_candidates = &run.result.ranked_candidates;
    if ranked_candidates.is_empty() {
        return Err("Route B search retained no candidates".to_string());
    }
    let selected_index = match requested_candidate_rank {
        Some(requested_rank) => candidate_rank_index(
            1..=ranked_candidates.len(),
            requested_rank,
            ranked_candidates.len(),
        )?,
        None => 0,
    };
    let selected = &ranked_candidates[selected_index];
    let candidate_inputs = splice_candidate_inputs(
        &run.loaded.replay,
        run.options.branch_frame,
        &selected.inputs,
    );
    let candidate_replay = branch_replay_for_inputs(
        &run.loaded.replay,
        candidate_inputs,
        run.rom_sha256,
        run.options.mode,
        &run.checkpoint.cartridge,
    );
    let candidate_source_sha256 = nes_cartridge::sha256::sha256(&candidate_replay.encode());
    let checkpoint_identity = smb1_checkpoint_identity(
        &run.checkpoint,
        &run.rom_sha256,
        &run.loaded.source_sha256,
        run.options.target_level,
        run.options.mode,
    );
    let baseline_branch_progress = run.objective.progress_with_reference(
        &run.checkpoint,
        reference_state_for_frame(
            run.checkpoint.state.ppu.frame,
            run.options.branch_frame,
            &run.reference_states,
        ),
    );
    let candidate_branch_progress = run.objective.progress_with_reference(
        &selected.machine,
        reference_state_for_frame(
            selected.machine.state.ppu.frame,
            run.options.branch_frame,
            &run.reference_states,
        ),
    );
    let candidate_replay_path = replay_output_arg(args);
    write_optional_replay(candidate_replay_path.as_deref(), &candidate_replay)
        .map_err(|error| format!("Route B replay write failed: {error}"))?;
    let retained_waypoints = summarize_retained_waypoints(ranked_candidates);
    let waypoint_hits = selected.evidence.smb1_waypoint_hits;
    let waypoint_hit = selected.evidence.first_smb1_waypoint;
    Ok(Smb1WaypointSearchReport {
        schema: "nes-smb1-waypoint-search",
        schema_version: 3,
        search_scope: "clean_reset_prefix_plus_instruction_observed_checkpoint_branch",
        acceptance_status: "bounded_route_search_lead",
        video_output: video_output_mode(run.options.headless_video),
        rom_sha256: hex_bytes(&run.rom_sha256),
        baseline_source_sha256: hex_bytes(&run.loaded.source_sha256),
        legality_mode: legality_mode_label(run.options.mode).to_string(),
        target_level: run.options.target_level,
        waypoint: Some(run.waypoint),
        branch_frame: run.options.branch_frame,
        depth: run.options.depth,
        beam_width: run.options.beam_width,
        exploration_slots: run.options.exploration_slots,
        frame_phase: run.config.frame_driver.phase_summary(),
        checkpoint_identity,
        baseline_branch_progress,
        candidate_branch_progress,
        candidate_score: selected.score,
        waypoint_match_scope: "instruction_boundary_within_frame",
        waypoint_hits,
        waypoint_hit,
        retained_waypoint_candidates: retained_waypoints.candidate_count,
        max_retained_waypoint_hits: retained_waypoints.max_hits,
        first_retained_waypoint_hit: retained_waypoints.first_hit,
        search_waypoint_reached: retained_waypoints.first_hit.is_some(),
        waypoint_reached: waypoint_hit.is_some(),
        selected_candidate_rank: selected_index.saturating_add(1),
        search_stats: run.result.stats,
        candidate_source_sha256: hex_bytes(&candidate_source_sha256),
        candidate_replay_path,
    })
}

fn print_smb1_waypoint_summary(report: &Smb1WaypointSearchReport) {
    let waypoint = match report.waypoint {
        Some(Smb1WaypointProfile::RamAreaPointer { area_pointer, .. }) => {
            format!("ram-area-pointer:{area_pointer:02x}")
        }
        Some(Smb1WaypointProfile::FlyingCheepCheep { .. }) => "flying-fish".to_string(),
        Some(Smb1WaypointProfile::FlagpolePostLatch {
            contact_y,
            min_player_y,
            ..
        }) => format!("flagpole-post-latch:{contact_y:02x}:{min_player_y:02x}"),
        Some(Smb1WaypointProfile::FlagpoleGateOpen { .. }) => "flagpole-gate-open".to_string(),
        None => "none".to_string(),
    };
    let hit = report.waypoint_hit.map_or_else(
        || "none".to_string(),
        |hit| {
            format!(
                "frame={} instruction={} pc={:04x}",
                hit.ppu_frame, hit.instruction_index, hit.source_pc
            )
        },
    );
    println!(
        "schema={} schema_version={} target_level={}:{} waypoint={} branch_frame={} depth={} beam={} generated={} candidate_score={} waypoint_reached={} waypoint_hits={} search_waypoint_reached={} retained_waypoint_candidates={} max_retained_waypoint_hits={} hit={} candidate_source_sha256={} output={}",
        report.schema,
        report.schema_version,
        report.target_level.world,
        report.target_level.area,
        waypoint,
        report.branch_frame,
        report.depth,
        report.beam_width,
        report.search_stats.generated,
        report.candidate_score,
        report.waypoint_reached,
        report.waypoint_hits,
        report.search_waypoint_reached,
        report.retained_waypoint_candidates,
        report.max_retained_waypoint_hits,
        hit,
        report.candidate_source_sha256,
        report.candidate_replay_path.as_deref().unwrap_or("none"),
    );
}

fn sync_smb1_state_command(args: &[String]) -> ExitCode {
    if args.len() < 7 {
        eprintln!(
            "Usage: search-harness sync-smb1-state <rom> <permissive-reference.fm2|replay> <branch-frame> <repair-frame> <sync-frame> [--beam N] [--exploration-slots N] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--headless-video] [--json report.json] [--output repaired.nesreplay]"
        );
        return ExitCode::FAILURE;
    }
    let report = match build_smb1_state_sync_report(args) {
        Ok(report) => report,
        Err(error) => return report_error(&error),
    };
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("State-sync report write failed: {error}"));
        }
    }
    println!(
        "schema={} schema_version={} status={} branch_frame={} repair_frame={} sync_frame_limit={} selected_frame={} rejoin_frame={} beam={} generated={} score={} cpu_ram_differences={} exact_match={} independently_replayed={} next_violation={} output={}",
        report.schema,
        report.schema_version,
        report.acceptance_status,
        report.branch_frame,
        report.repair_frame,
        report.sync_frame_limit,
        report.selected_frame,
        report
            .rejoin_frame
            .map_or_else(|| "none".to_string(), |frame| frame.to_string()),
        report.beam_width,
        report.search_stats.generated,
        report.selected_progress.score,
        report.selected_progress.cpu_ram_differing_bytes,
        report.selected_progress.exact_state_match,
        report.independently_replayed_exact_match,
        report
            .next_unresolved_violation_frame
            .map_or_else(|| "none".to_string(), |frame| frame.to_string()),
        report.candidate_replay_path.as_deref().unwrap_or("none"),
    );
    ExitCode::SUCCESS
}

fn build_smb1_state_sync_report(args: &[String]) -> Result<Smb1StateSyncReport, String> {
    let options = parse_smb1_state_sync_options(args)?;
    set_headless_video(options.headless_video);
    let rom_bytes = read_file(&args[2], "ROM")?;
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let loaded = load_movie_file_for_replay(Path::new(&args[3]), &rom_bytes)
        .map_err(|error| format!("Reference movie load failed: {error}"))?;
    validate_smb1_state_sync_source(&loaded, options)?;

    let machine =
        load_machine_for_cli(&args[2]).map_err(|error| format!("ROM load failed: {error}"))?;
    let checkpoint = machine_at_replay_frame_with_frame_driver(
        machine,
        &loaded.replay,
        options.branch_frame,
        2_000_000,
        options.frame_driver,
    )
    .map_err(|error| format!("State-sync branch checkpoint failed: {error}"))?;
    validate_smb1_checkpoint_frame(&checkpoint, options.branch_frame)?;
    let run = run_smb1_state_sync_search(checkpoint, &loaded, options)?;
    let evaluation = evaluate_smb1_state_sync_candidate(args, &loaded, rom_sha256, options, &run)?;
    let selected_reference = &run.references[run.result.inputs.len()];

    Ok(Smb1StateSyncReport {
        schema: SMB1_STATE_SYNC_SCHEMA,
        schema_version: SMB1_STATE_SYNC_SCHEMA_VERSION,
        search_scope: "permissive_reference_strict_local_replacement",
        acceptance_status: if evaluation.accepted {
            "exact_state_rejoin_independently_replayed"
        } else {
            "not_found_in_bounded_search"
        },
        reference_input_category: "permissive_raw_bits_timing_and_state_reference_only",
        replacement_legality_mode: "strict-no-contradictory-directions",
        exact_match_contract: "complete_mutable_nes_state_equality_plus_independent_prefix_replay",
        video_output: video_output_mode(options.headless_video),
        rom_sha256: hex_bytes(&rom_sha256),
        reference_source_sha256: hex_bytes(&loaded.source_sha256),
        initial_state_provenance: Smb1InitialStateProvenance::from(
            &loaded.initial_state_provenance,
        ),
        source_ram_init_option: loaded.source_ram_init.as_ref().and_then(|ram| ram.option),
        source_ram_init_seed: loaded.source_ram_init.as_ref().and_then(|ram| ram.seed),
        reference_input_frames: loaded.replay.inputs.len(),
        source_violations: state_sync_violations(&loaded.input_audit),
        branch_frame: options.branch_frame,
        repair_frame: options.repair_frame,
        sync_frame_limit: options.sync_frame,
        search_depth: options.sync_frame.saturating_sub(options.branch_frame),
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        frame_phase: options.frame_driver.phase_summary(),
        reference_window_inputs: smb1_input_evidence(
            &run.reference_window,
            options.branch_frame,
            LegalityMode::PHYSICAL_CONTROLLER,
        ),
        legal_floor_inputs: smb1_input_evidence(
            &run.legal_floor,
            options.branch_frame,
            LegalityMode::PHYSICAL_CONTROLLER,
        ),
        replacement_inputs: smb1_input_evidence(
            &run.result.inputs,
            options.branch_frame,
            LegalityMode::PHYSICAL_CONTROLLER,
        ),
        selected_frame: evaluation.selected_frame,
        rejoin_frame: evaluation.accepted.then_some(evaluation.selected_frame),
        selected_progress: evaluation.selected_progress,
        selected_cpu_ram_differences: state_sync_ram_differences(
            &run.result.machine.state.ram,
            &selected_reference.state.ram,
        ),
        selected_candidate_controller: state_sync_controller_snapshot(
            run.result.machine.state.controller,
        ),
        selected_reference_controller: state_sync_controller_snapshot(
            selected_reference.state.controller,
        ),
        independently_replayed_exact_match: evaluation.independently_replayed_exact_match
            == Smb1StateSyncMatch::Match,
        candidate_prefix_legal_through_selected_frame: evaluation
            .candidate_prefix_legal_through_selected_frame
            == Smb1StateSyncMatch::Match,
        candidate_full_replay_legal: evaluation.candidate_full_replay_legal
            == Smb1StateSyncMatch::Match,
        remaining_violations: evaluation.remaining_violations,
        next_unresolved_violation_frame: evaluation.next_unresolved_violation_frame,
        search_stats: run.result.stats,
        candidate_source_sha256: evaluation.candidate_source_sha256,
        candidate_replay_path: evaluation.candidate_replay_path,
    })
}

fn run_smb1_state_sync_search(
    checkpoint: nes_core::NesMachine,
    loaded: &search_harness::LoadedMovie,
    options: Smb1StateSyncOptions,
) -> Result<Smb1StateSyncRun, String> {
    let search_depth = options.sync_frame.saturating_sub(options.branch_frame);
    let reference_window = loaded.replay.inputs[options.branch_frame..options.sync_frame].to_vec();
    let legal_floor = reference_window
        .iter()
        .copied()
        .map(legalize_smb1_reference_input)
        .collect::<Vec<_>>();
    validate_inputs(&legal_floor, LegalityMode::PHYSICAL_CONTROLLER)
        .map_err(|error| format!("Legal reference floor is invalid: {error}"))?;
    let references = build_smb1_state_sync_reference_trajectory(
        checkpoint.clone(),
        &reference_window,
        options.frame_driver,
    )?;
    let scoring_references = references.clone();
    let branch_ppu_frame = checkpoint.state.ppu.frame;
    let config = SearchConfig {
        candidates: smb1_search_candidates(),
        depth: search_depth,
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        instruction_limit_per_frame: 2_000_000,
        legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
        target_score: Some(0),
        baseline_inputs: Some(legal_floor.clone()),
        frame_driver: options.frame_driver,
    };
    let result = search(checkpoint, &config, move |candidate| {
        candidate
            .state
            .ppu
            .frame
            .checked_sub(branch_ppu_frame)
            .and_then(|frame| usize::try_from(frame).ok())
            .and_then(|frame| {
                scoring_references.get(frame).map(|reference| {
                    rank_smb1_state_sync_candidate(
                        options,
                        frame,
                        smb1_state_sync_progress(candidate, reference).score,
                    )
                })
            })
            .unwrap_or(u64::MAX)
    })
    .map_err(|error| format!("State-sync search failed: {error}"))?;
    Ok(Smb1StateSyncRun {
        reference_window,
        legal_floor,
        references,
        result,
    })
}

fn evaluate_smb1_state_sync_candidate(
    args: &[String],
    loaded: &search_harness::LoadedMovie,
    rom_sha256: [u8; 32],
    options: Smb1StateSyncOptions,
    run: &Smb1StateSyncRun,
) -> Result<Smb1StateSyncEvaluation, String> {
    let replacement_frames = run.result.inputs.len();
    let selected_reference = run
        .references
        .get(replacement_frames)
        .ok_or_else(|| "State-sync result ended outside the reference trajectory".to_string())?;
    let selected_progress = smb1_state_sync_progress(&run.result.machine, selected_reference);
    let candidate_inputs =
        splice_candidate_inputs(&loaded.replay, options.branch_frame, &run.result.inputs);
    let candidate_audit = nes_core::InputAudit::from_inputs(&candidate_inputs);
    let candidate_mode = if candidate_audit.is_clean() {
        LegalityMode::PHYSICAL_CONTROLLER
    } else {
        LegalityMode::Permissive
    };
    let candidate_replay = branch_replay_for_inputs(
        &loaded.replay,
        candidate_inputs,
        rom_sha256,
        candidate_mode,
        &run.result.machine.cartridge,
    );
    let selected_frame = options.branch_frame.saturating_add(replacement_frames);
    let candidate_prefix_legal_through_selected_frame = validate_inputs(
        &candidate_replay.inputs[..selected_frame.min(candidate_replay.inputs.len())],
        LegalityMode::PHYSICAL_CONTROLLER,
    )
    .is_ok();
    let eligible = is_smb1_state_sync_rejoin_eligible(options, replacement_frames);
    let independently_replayed_exact_match = eligible
        && selected_progress.exact_state_match
        && candidate_prefix_legal_through_selected_frame
        && independently_replay_smb1_state_sync(
            &args[2],
            &candidate_replay,
            selected_reference,
            selected_frame,
            options.frame_driver,
        )?;
    let accepted = eligible
        && selected_progress.exact_state_match
        && candidate_prefix_legal_through_selected_frame
        && independently_replayed_exact_match;
    let candidate_replay_path = if accepted {
        option_value(args, "--output")
    } else {
        None
    };
    if accepted {
        write_optional_replay(candidate_replay_path.as_deref(), &candidate_replay)
            .map_err(|error| format!("State-sync replay write failed: {error}"))?;
    }
    let candidate_source_sha256 =
        accepted.then(|| hex_bytes(&nes_cartridge::sha256::sha256(&candidate_replay.encode())));
    let (remaining_violations, next_unresolved_violation_frame) = if accepted {
        (
            state_sync_violations(&candidate_audit),
            candidate_audit
                .violations
                .iter()
                .find(|violation| violation.frame >= selected_frame)
                .map(|violation| violation.frame),
        )
    } else {
        (
            state_sync_violations(&loaded.input_audit),
            Some(options.repair_frame),
        )
    };
    Ok(Smb1StateSyncEvaluation {
        selected_frame,
        selected_progress,
        independently_replayed_exact_match: independently_replayed_exact_match.into(),
        candidate_prefix_legal_through_selected_frame:
            candidate_prefix_legal_through_selected_frame.into(),
        candidate_full_replay_legal: (accepted && candidate_audit.is_clean()).into(),
        accepted,
        remaining_violations,
        next_unresolved_violation_frame,
        candidate_source_sha256,
        candidate_replay_path,
    })
}

fn independently_replay_smb1_state_sync(
    rom_path: &str,
    candidate_replay: &nes_core::Replay,
    selected_reference: &nes_core::NesMachine,
    selected_frame: usize,
    frame_driver: FrameDriverConfig,
) -> Result<bool, String> {
    let independent_machine = load_machine_for_cli(rom_path)
        .map_err(|error| format!("Independent replay ROM load failed: {error}"))?;
    let replayed = machine_at_replay_frame_with_frame_driver(
        independent_machine,
        candidate_replay,
        selected_frame,
        2_000_000,
        frame_driver,
    )
    .map_err(|error| format!("Independent state-sync replay failed: {error}"))?;
    Ok(replayed.state == selected_reference.state)
}

fn parse_smb1_state_sync_options(args: &[String]) -> Result<Smb1StateSyncOptions, String> {
    if args.len() < 7 {
        return Err(
            "sync-smb1-state requires ROM, reference, branch, repair, and sync frames".to_string(),
        );
    }
    if args
        .iter()
        .any(|argument| argument == "--allow-impossible-inputs")
    {
        return Err(
            "sync-smb1-state always generates strict physical-controller input; --allow-impossible-inputs is not accepted"
                .to_string(),
        );
    }
    let branch_frame = args[4]
        .parse::<usize>()
        .map_err(|error| format!("State-sync branch frame is invalid: {error}"))?;
    let repair_frame = args[5]
        .parse::<usize>()
        .map_err(|error| format!("State-sync repair frame is invalid: {error}"))?;
    let sync_frame = args[6]
        .parse::<usize>()
        .map_err(|error| format!("State-sync target frame is invalid: {error}"))?;
    if repair_frame < branch_frame {
        return Err("State-sync repair frame must be at or after the branch frame".to_string());
    }
    if sync_frame <= repair_frame {
        return Err("State-sync target frame must be after the repair frame".to_string());
    }
    let depth = sync_frame.saturating_sub(branch_frame);
    if depth == 0 || depth > MAX_SMB1_STATE_SYNC_DEPTH {
        return Err(format!(
            "State-sync window must span 1 to {MAX_SMB1_STATE_SYNC_DEPTH} frames"
        ));
    }
    let beam_width = option_value(args, "--beam").map_or(Ok(256_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("State-sync beam width is invalid: {error}"))
    })?;
    if beam_width == 0 || beam_width > MAX_SMB1_STATE_SYNC_BEAM {
        return Err(format!(
            "State-sync beam width must be from 1 to {MAX_SMB1_STATE_SYNC_BEAM}"
        ));
    }
    let exploration_slots = parse_exploration_slots(args, beam_width)?;
    Ok(Smb1StateSyncOptions {
        branch_frame,
        repair_frame,
        sync_frame,
        beam_width,
        exploration_slots,
        frame_driver: parse_smb1_frame_driver(args)?,
        headless_video: headless_video_requested(args),
    })
}

fn validate_smb1_state_sync_source(
    loaded: &search_harness::LoadedMovie,
    options: Smb1StateSyncOptions,
) -> Result<(), String> {
    if loaded.initial_state_provenance.applied != search_harness::AppliedInitialState::CleanReset {
        return Err(
            "State-sync supports only references replayed from the own-core clean reset; an applied initial state is not supported"
                .to_string(),
        );
    }
    if loaded.initial_state_provenance.embedded_sha256.is_some() {
        return Err(
            "State-sync supports only clean-reset references without embedded initial-state metadata"
                .to_string(),
        );
    }
    if loaded.source_ram_init.is_some() {
        return Err(
            "State-sync supports only clean-reset references without source RAM-initialization metadata"
                .to_string(),
        );
    }
    if options.sync_frame > loaded.replay.inputs.len() {
        return Err(format!(
            "State-sync target frame {} exceeds the reference's {} input frames",
            options.sync_frame,
            loaded.replay.inputs.len()
        ));
    }
    if options.branch_frame < usize::from(loaded.replay.header.startup_frame_count) {
        return Err(
            "State-sync branch frame cannot be inside the reset startup prelude".to_string(),
        );
    }
    validate_inputs(
        &loaded.replay.inputs[..options.branch_frame],
        LegalityMode::PHYSICAL_CONTROLLER,
    )
    .map_err(|error| {
        format!("Reference prefix before the branch is not physical-controller legal: {error}")
    })?;
    if !loaded.input_audit.contains_frame(options.repair_frame) {
        return Err(format!(
            "Reference frame {} is not physically contradictory; name the exact row being repaired",
            options.repair_frame
        ));
    }
    let first_window_violation = loaded
        .input_audit
        .violations
        .iter()
        .find(|violation| violation.frame >= options.branch_frame)
        .map(|violation| violation.frame);
    if first_window_violation != Some(options.repair_frame) {
        return Err(format!(
            "State-sync repair frame {} is not the first contradictory frame at or after branch {}; repair frame {} first",
            options.repair_frame,
            options.branch_frame,
            first_window_violation.map_or_else(|| "none".to_string(), |frame| frame.to_string())
        ));
    }
    let next_violation = loaded
        .input_audit
        .violations
        .iter()
        .find(|violation| violation.frame > options.repair_frame)
        .map(|violation| violation.frame);
    if let Some(next_violation) = next_violation.filter(|frame| options.sync_frame > *frame) {
        return Err(format!(
            "State-sync target frame {} passes the next contradictory frame {}; stop at or before it and repair rows sequentially",
            options.sync_frame, next_violation
        ));
    }
    if options.repair_frame >= options.sync_frame {
        return Err(
            "The contradictory repair frame must be inside the replacement window".to_string(),
        );
    }
    Ok(())
}

fn is_smb1_state_sync_rejoin_eligible(
    options: Smb1StateSyncOptions,
    relative_frame: usize,
) -> bool {
    options
        .branch_frame
        .checked_add(relative_frame)
        .is_some_and(|frame| frame > options.repair_frame && frame <= options.sync_frame)
}

fn rank_smb1_state_sync_candidate(
    options: Smb1StateSyncOptions,
    relative_frame: usize,
    progress_score: u64,
) -> u64 {
    if is_smb1_state_sync_rejoin_eligible(options, relative_frame) {
        progress_score
    } else {
        INELIGIBLE_SMB1_STATE_SYNC_SCORE_BASE.saturating_add(
            progress_score.min(INELIGIBLE_SMB1_STATE_SYNC_SCORE_BASE.saturating_sub(1)),
        )
    }
}

fn build_smb1_state_sync_reference_trajectory(
    mut machine: nes_core::NesMachine,
    inputs: &[FrameInput],
    frame_driver: FrameDriverConfig,
) -> Result<Vec<nes_core::NesMachine>, String> {
    let mut references = Vec::with_capacity(inputs.len().saturating_add(1));
    references.push(machine.clone());
    for input in inputs {
        search_harness::run_frame_with_phase_unobserved(
            &mut machine,
            *input,
            2_000_000,
            frame_driver,
        )
        .map_err(|error| format!("Permissive reference frame failed: {error}"))?;
        references.push(machine.clone());
    }
    Ok(references)
}

fn state_sync_violations(audit: &nes_core::InputAudit) -> Vec<Smb1StateSyncViolation> {
    audit
        .violations
        .iter()
        .map(|violation| Smb1StateSyncViolation {
            frame: violation.frame,
            port: violation.port,
            buttons: violation.buttons,
        })
        .collect()
}

fn state_sync_ram_differences(
    candidate: &[u8],
    reference: &[u8],
) -> Vec<Smb1StateSyncRamDifference> {
    candidate
        .iter()
        .zip(reference)
        .enumerate()
        .filter(|(_, (candidate, reference))| candidate != reference)
        .map(
            |(address, (&candidate, &reference))| Smb1StateSyncRamDifference {
                address: u16::try_from(address).expect("NES internal RAM address fits in u16"),
                address_hex: format!("0x{address:04X}"),
                candidate,
                reference,
            },
        )
        .collect()
}

const fn state_sync_controller_snapshot(
    controller: nes_core::ControllerState,
) -> Smb1StateSyncControllerSnapshot {
    Smb1StateSyncControllerSnapshot {
        port1_buttons: controller.port1_buttons,
        port1_shift: controller.port1_shift,
        port2_buttons: controller.port2_buttons,
        port2_shift: controller.port2_shift,
        strobe: controller.strobe,
        pending_strobe_value: controller.pending_strobe_value,
        pending_strobe_delay: controller.pending_strobe_delay,
    }
}

fn run_smb1_sweep_window(
    rom_path: &str,
    rom_sha256: [u8; 32],
    loaded: &search_harness::LoadedMovie,
    baseline_timing: &Smb1TimingReport,
    options: &Smb1SweepOptions,
    branch_frame: usize,
    checkpoint: nes_core::NesMachine,
) -> Result<Smb1SearchReport, String> {
    let search_options = Smb1SearchOptions {
        branch_frame,
        depth: options.depth,
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        target_level: options.target_level,
        result_boundary: options.result_boundary,
        waypoint: options.waypoint,
        mode: options.mode,
        frame_driver: options.frame_driver,
        headless_video: options.headless_video,
    };
    let context = build_smb1_search_context_from_checkpoint(
        rom_sha256,
        loaded.clone(),
        search_options,
        checkpoint,
    )?;
    let evaluation_bound_frame = options
        .probe_end_frame
        .map(|frame| u64::try_from(frame).unwrap_or(u64::MAX))
        .or(baseline_timing.endpoint_frame);
    let retained_candidates =
        evaluate_smb1_candidates_with_bound(&context, baseline_timing, evaluation_bound_frame)?;
    let selected_index = select_smb1_candidate(&context.result, &retained_candidates, None)?;
    finish_smb1_search(
        rom_path,
        &context,
        baseline_timing.clone(),
        retained_candidates,
        selected_index,
        Smb1FinishOptions {
            output: None,
            ai_output: None,
            requested_candidate_rank: None,
        },
    )
    .map(|run| run.report)
}

fn validate_smb1_sweep_bounds(
    start_frame: usize,
    end_frame: usize,
    level_start_frame: Option<u64>,
    input_frames: usize,
) -> Result<(), String> {
    let level_start_frame = level_start_frame.ok_or_else(|| {
        "baseline timing lacks a level-start frame for sweep preflight".to_string()
    })?;
    let level_start_frame = usize::try_from(level_start_frame)
        .map_err(|_| "baseline level-start frame does not fit the host index type".to_string())?;
    if start_frame < level_start_frame {
        return Err(format!(
            "sweep start frame {start_frame} precedes target level start frame {level_start_frame}"
        ));
    }
    if end_frame > input_frames {
        return Err(format!(
            "sweep end frame {end_frame} exceeds baseline input length {input_frames}"
        ));
    }
    Ok(())
}

fn linear_scheduled_windows(options: &Smb1SweepOptions) -> Vec<Smb1ScheduledWindow> {
    let mut windows = Vec::with_capacity(options.max_windows);
    let mut branch_frame = options.start_frame;
    while windows.len() < options.max_windows && branch_frame <= options.end_frame {
        windows.push(Smb1ScheduledWindow {
            branch_frame,
            priority_rank: windows.len().saturating_add(1),
            priority_score: 0,
            hotspot_flags: Smb1HotspotFlags::default(),
            frame_rule_phase: 0,
            coverage_bucket: branch_frame / 21,
            hotspot_signature: Smb1HotspotSignature::default(),
        });
        let next_frame = branch_frame.saturating_add(options.stride);
        if next_frame <= branch_frame {
            break;
        }
        branch_frame = next_frame;
    }
    windows
}

fn adaptive_scheduled_windows(
    sweep_machine: &nes_core::NesMachine,
    loaded: &search_harness::LoadedMovie,
    rom_sha256: [u8; 32],
    options: &Smb1SweepOptions,
) -> Result<(Vec<Smb1ScheduledWindow>, usize, Vec<u8>), String> {
    let trace = trace_smb1_single_with_provenance_and_frame_driver(
        sweep_machine,
        &loaded.replay,
        Smb1SingleTraceRequest {
            rom_sha256,
            source_sha256: loaded.source_sha256,
            options: Smb1TraceOptions {
                start_frame: u64::try_from(options.start_frame)
                    .map_err(|_| "Adaptive schedule start frame does not fit u64".to_string())?,
                end_frame: u64::try_from(options.end_frame)
                    .map_err(|_| "Adaptive schedule end frame does not fit u64".to_string())?,
                context_radius: 0,
            },
            instruction_limit_per_frame: SMB1_INSTRUCTION_LIMIT_PER_FRAME,
        },
        &Smb1InitialStateProvenance::from(&loaded.initial_state_provenance),
        options.frame_driver,
    )
    .map_err(|error| format!("Adaptive baseline trace failed: {error}"))?;
    let windows = schedule_smb1_windows(
        &trace.samples,
        options.start_frame,
        options.end_frame,
        options.stride,
        options.max_windows,
        options.min_window_separation,
        options.waypoint,
    )
    .map_err(|error| format!("Adaptive schedule failed: {error}"))?;
    let phases = scheduled_frame_rule_phases(&windows);
    Ok((windows, trace.samples.len(), phases))
}

/// Sweep window schedule and start checkpoint produced independently of the
/// unchanged baseline measurement.
struct Smb1SweepSchedule {
    scheduled_windows: Vec<Smb1ScheduledWindow>,
    scheduler_trace_frames: usize,
    scheduler_coverage_phases: Vec<u8>,
    checkpoint: nes_core::NesMachine,
}

fn prepare_smb1_sweep(
    rom_path: &str,
    baseline_path: &str,
    options: &Smb1SweepOptions,
) -> Result<Smb1SweepPreparation, String> {
    let rom_bytes = read_file(rom_path, "ROM")?;
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let loaded = load_movie_for_cli(baseline_path, &rom_bytes, options.mode)
        .map_err(|error| format!("Baseline load failed: {error}"))?;
    let sweep_machine = load_machine_for_cli(rom_path)
        .map_err(|error| format!("Sweep ROM load failed: {error}"))?;
    // The unchanged baseline measurement, the window schedule, and the sweep
    // start checkpoint each replay the same source independently. Run the
    // baseline measurement alongside the schedule/checkpoint work and keep the
    // original error precedence when both complete.
    let (baseline_timing, scheduled) = search_harness::parallel::join(
        || -> Result<search_harness::Smb1TimingReport, String> {
            let mut baseline_machine = sweep_machine.clone();
            measure_smb1_for_cli_with_result_boundary(
                &mut baseline_machine,
                &loaded.replay,
                &rom_sha256,
                &loaded.source_sha256,
                Some((options.target_level.world, options.target_level.area)),
                options.result_boundary,
                options.frame_driver,
            )
            .map_err(|error| format!("Baseline timing failed: {error}"))
        },
        || -> Result<Smb1SweepSchedule, String> {
            let (scheduled_windows, scheduler_trace_frames, scheduler_coverage_phases) =
                match options.window_policy {
                    Smb1WindowPolicy::Linear => (linear_scheduled_windows(options), 0, Vec::new()),
                    Smb1WindowPolicy::AdaptiveHotspot => {
                        adaptive_scheduled_windows(&sweep_machine, &loaded, rom_sha256, options)?
                    }
                };
            let checkpoint = machine_at_replay_frame_with_frame_driver(
                sweep_machine.clone(),
                &loaded.replay,
                options.start_frame,
                2_000_000,
                options.frame_driver,
            )
            .map_err(|error| format!("Sweep checkpoint failed: {error}"))?;
            Ok(Smb1SweepSchedule {
                scheduled_windows,
                scheduler_trace_frames,
                scheduler_coverage_phases,
                checkpoint,
            })
        },
    );
    let baseline_timing = baseline_timing?;
    validate_smb1_sweep_bounds(
        options.start_frame,
        options.end_frame,
        baseline_timing.level_start_frame,
        loaded.replay.inputs.len(),
    )?;
    if options
        .probe_end_frame
        .is_some_and(|frame| frame > loaded.replay.inputs.len())
    {
        return Err(format!(
            "probe end frame exceeds baseline input length {}",
            loaded.replay.inputs.len()
        ));
    }
    let Smb1SweepSchedule {
        scheduled_windows,
        scheduler_trace_frames,
        scheduler_coverage_phases,
        checkpoint,
    } = scheduled?;
    validate_smb1_checkpoint_frame(&checkpoint, options.start_frame)?;
    Ok(Smb1SweepPreparation {
        rom_sha256,
        loaded,
        baseline_timing,
        checkpoint,
        scheduled_windows,
        scheduler_trace_frames,
        scheduler_coverage_phases,
    })
}

fn build_smb1_sweep_report(
    options: &Smb1SweepOptions,
    baseline_timing: Smb1TimingReport,
    scheduled_windows: Vec<Smb1ScheduledWindow>,
    scheduler_trace_frames: usize,
    scheduler_coverage_phases: Vec<u8>,
    checkpoint_advanced_frames: usize,
    windows: Vec<Smb1SearchReport>,
) -> Smb1SweepReport {
    let best_record_window = windows
        .iter()
        .filter(|window| window.record_candidate)
        .min_by_key(|window| {
            window
                .comparison
                .candidate_minus_baseline_rule_adjusted_frames
                .or(window.comparison.candidate_minus_baseline_frames)
                .unwrap_or(i64::MAX)
        })
        .map(|window| window.branch_frame);
    Smb1SweepReport {
        schema: "nes-smb1-sweep",
        schema_version: 15,
        video_output: video_output_mode(options.headless_video),
        target_level: options.target_level,
        result_boundary: options.result_boundary,
        waypoint: options.waypoint,
        start_frame: options.start_frame,
        end_frame: options.end_frame,
        stride: options.stride,
        window_policy: options.window_policy,
        min_window_separation: options.min_window_separation,
        depth: options.depth,
        beam_width: options.beam_width,
        diversity_policy: smb1_diversity_policy(options.exploration_slots),
        exploration_slots: options.exploration_slots,
        frame_phase: options.frame_driver.phase_summary(),
        max_windows: options.max_windows,
        probe_end_frame: options.probe_end_frame,
        checkpoint_strategy: SMB1_SWEEP_CHECKPOINT_STRATEGY,
        checkpoint_materializations: usize::from(!windows.is_empty()),
        checkpoint_reuse_count: windows.len().saturating_sub(1),
        checkpoint_advanced_frames,
        scheduler_trace_frames,
        scheduler_coverage_phases,
        scheduled_windows,
        baseline_timing,
        record_candidate: best_record_window.is_some(),
        best_record_window,
        windows,
    }
}

fn sweep_smb1_command(args: &[String]) -> ExitCode {
    if args.len() < 7 {
        eprintln!(
            "Usage: search-harness sweep-smb1 <rom> <baseline.fm2|baseline.replay> <start-frame> <end-frame> <depth> --level <world>:<area> [--result-boundary flag-contact|course-transition] [--waypoint flying-fish|ram-area-pointer:HEX] [--stride N] [--window-policy linear|adaptive-hotspot] [--min-window-separation N] [--beam N] [--exploration-slots N] [--max-windows N] [--probe-end-frame N] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--headless-video] [--json report.json] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let options = match parse_smb1_sweep_options(args) {
        Ok(options) => options,
        Err(error) => return report_error(&error),
    };
    set_headless_video(options.headless_video);
    let preparation = match prepare_smb1_sweep(&args[2], &args[3], &options) {
        Ok(preparation) => preparation,
        Err(error) => return report_error(&error),
    };
    let Smb1SweepPreparation {
        rom_sha256,
        loaded,
        baseline_timing,
        scheduled_windows,
        scheduler_trace_frames,
        scheduler_coverage_phases,
        mut checkpoint,
    } = preparation;

    // Windows are searched in worker-sized groups. Each group materializes its
    // own checkpoints on the single incremental cursor, which is the same
    // bounded advance work and checkpoint accounting as before, and then
    // searches those windows concurrently. Holding only one group of
    // checkpoints keeps retained emulator state bounded by the worker count
    // rather than by the length of the schedule.
    let group_size = search_harness::parallel::worker_limit().max(1);
    let mut windows = Vec::with_capacity(scheduled_windows.len());
    let mut previous_frame = options.start_frame;
    for group in scheduled_windows.chunks(group_size) {
        let mut window_checkpoints = Vec::with_capacity(group.len());
        for scheduled_window in group {
            let branch_frame = scheduled_window.branch_frame;
            if branch_frame < previous_frame {
                return report_error("scheduled windows are not in ascending frame order");
            }
            if branch_frame > previous_frame {
                if let Err(error) = advance_smb1_checkpoint(
                    &mut checkpoint,
                    &loaded.replay,
                    previous_frame,
                    branch_frame,
                    2_000_000,
                    options.frame_driver,
                ) {
                    return report_error(&error);
                }
            }
            window_checkpoints.push((branch_frame, checkpoint.clone()));
            previous_frame = branch_frame;
        }
        // Each window search depends only on its own checkpoint and the shared
        // read-only baseline, so the group runs concurrently and is merged back
        // in the scheduled order.
        let group_windows = match search_harness::parallel::map_ordered(
            &window_checkpoints,
            |_, (branch_frame, window_checkpoint)| {
                run_smb1_sweep_window(
                    &args[2],
                    rom_sha256,
                    &loaded,
                    &baseline_timing,
                    &options,
                    *branch_frame,
                    window_checkpoint.clone(),
                )
            },
        )
        .into_iter()
        .collect::<Result<Vec<_>, String>>()
        {
            Ok(windows) => windows,
            Err(error) => return report_error(&error),
        };
        windows.extend(group_windows);
    }
    let checkpoint_advanced_frames = previous_frame.saturating_sub(options.start_frame);
    let report = build_smb1_sweep_report(
        &options,
        baseline_timing,
        scheduled_windows,
        scheduler_trace_frames,
        scheduler_coverage_phases,
        checkpoint_advanced_frames,
        windows,
    );
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("Sweep report write failed: {error}"));
        }
    }
    print_smb1_sweep_summary(&report, args);
    ExitCode::SUCCESS
}

fn add_search_stats(total: &mut SearchStats, current: SearchStats) {
    total.generated = total.generated.saturating_add(current.generated);
    total.state_duplicates = total
        .state_duplicates
        .saturating_add(current.state_duplicates);
    total.beam_pruned = total.beam_pruned.saturating_add(current.beam_pruned);
    total.exploration_retained = total
        .exploration_retained
        .saturating_add(current.exploration_retained);
    total.max_frontier = total.max_frontier.max(current.max_frontier);
    total.depths_completed = total
        .depths_completed
        .saturating_add(current.depths_completed);
}

fn frontier_candidate_replay(
    baseline: &nes_core::Replay,
    branch_frame: usize,
    candidate: &Smb1CandidateEvaluation,
    rom_sha256: [u8; 32],
    mode: LegalityMode,
    cartridge: &nes_cartridge::Cartridge,
) -> Result<nes_core::Replay, String> {
    let mut inputs = baseline.inputs.clone();
    for (replacement_index, replacement) in candidate.replacement_inputs.iter().enumerate() {
        let expected_frame = branch_frame.saturating_add(replacement_index);
        if replacement.absolute_frame != expected_frame {
            return Err(format!(
                "candidate rank {} replacement frame provenance mismatch: expected {}, observed {}",
                candidate.candidate_rank, expected_frame, replacement.absolute_frame
            ));
        }
        let input_len = inputs.len();
        let input = inputs.get_mut(replacement.absolute_frame).ok_or_else(|| {
            format!(
                "candidate rank {} replacement frame {} exceeds route input length {}",
                candidate.candidate_rank, replacement.absolute_frame, input_len
            )
        })?;
        *input = FrameInput::new(replacement.port1, replacement.port2);
    }
    search_harness::validate_inputs(&inputs, mode)
        .map_err(|error| format!("frontier candidate legality failed: {error}"))?;
    Ok(branch_replay_for_inputs(
        baseline, inputs, rom_sha256, mode, cartridge,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrontierRouteSummary {
    source_sha256: [u8; 32],
    candidate: FrontierCandidateSummary,
    route_id: usize,
}

fn frontier_route_summary(route: &Smb1FrontierRoute) -> FrontierRouteSummary {
    FrontierRouteSummary {
        source_sha256: route.source_sha256,
        candidate: FrontierCandidateSummary {
            variant: route.checkpoint_variant,
            comparable: route.checkpoint_comparable,
            delta: route.checkpoint_delta,
            score: route.checkpoint_score,
            rank: route.parent_candidate_rank,
            hotspot_signature: Some(route.checkpoint_hotspot_signature),
        },
        route_id: route.route_id,
    }
}

fn frontier_route_order_key(
    summary: FrontierRouteSummary,
    policy: Smb1FrontierRoutePolicy,
    target_finish_variant: Option<Smb1FinishVariant>,
) -> (u8, u8, i64, u64, usize, usize) {
    let (not_comparable, delta, score, rank) = frontier_candidate_order_key(summary.candidate);
    let lane =
        frontier_finish_policy_lane(policy, target_finish_variant, summary.candidate.variant);
    (lane, not_comparable, delta, score, rank, summary.route_id)
}

fn select_frontier_route_summary_indices(
    summaries: &[FrontierRouteSummary],
    route_slots: usize,
    policy: Smb1FrontierRoutePolicy,
    target_finish_variant: Option<Smb1FinishVariant>,
) -> Vec<usize> {
    if route_slots == 0 || summaries.is_empty() {
        return Vec::new();
    }
    let mut ordered = (0..summaries.len()).collect::<Vec<_>>();
    ordered.sort_by_key(|index| {
        frontier_route_order_key(summaries[*index], policy, target_finish_variant)
    });
    let mut source_hashes = HashSet::new();
    ordered.retain(|index| source_hashes.insert(summaries[*index].source_sha256));
    let mut selected = Vec::with_capacity(route_slots.min(ordered.len()));
    let mut variants = Vec::new();
    let mut hotspot_signatures = Vec::new();
    for index in &ordered {
        if selected.len() >= route_slots {
            break;
        }
        let variant = summaries[*index].candidate.variant;
        if variants.contains(&variant) {
            continue;
        }
        if let Some(signature) = summaries[*index].candidate.hotspot_signature {
            if hotspot_signatures.contains(&signature) {
                continue;
            }
            hotspot_signatures.push(signature);
        }
        variants.push(variant);
        selected.push(*index);
    }
    for index in ordered {
        if selected.len() >= route_slots {
            break;
        }
        if !selected.contains(&index) {
            selected.push(index);
        }
    }
    selected.sort_by_key(|index| {
        frontier_route_order_key(summaries[*index], policy, target_finish_variant)
    });
    selected
}

fn select_route_frontier(
    routes: &[Smb1FrontierRoute],
    route_slots: usize,
    policy: Smb1FrontierRoutePolicy,
    target_finish_variant: Option<Smb1FinishVariant>,
) -> Vec<Smb1FrontierRoute> {
    let summaries = routes
        .iter()
        .map(frontier_route_summary)
        .collect::<Vec<_>>();
    select_frontier_route_summary_indices(&summaries, route_slots, policy, target_finish_variant)
        .into_iter()
        .map(|index| routes[index].clone())
        .collect()
}

fn validate_frontier_schedule(
    options: &Smb1FrontierOptions,
    scheduled_windows: &[Smb1ScheduledWindow],
) -> Result<(), String> {
    if scheduled_windows.is_empty() {
        return Err("frontier schedule contains no branch windows".to_string());
    }
    if scheduled_windows.len() > options.max_windows {
        return Err(format!(
            "frontier schedule contains {} windows; maximum is {}",
            scheduled_windows.len(),
            options.max_windows
        ));
    }
    if scheduled_windows[0].branch_frame != options.start_frame {
        return Err(format!(
            "frontier schedule must protect start frame {}; observed {}",
            options.start_frame, scheduled_windows[0].branch_frame
        ));
    }
    let mut previous_frame = None;
    for window in scheduled_windows {
        if window.branch_frame < options.start_frame || window.branch_frame > options.end_frame {
            return Err(format!(
                "frontier scheduled frame {} is outside {}..{}",
                window.branch_frame, options.start_frame, options.end_frame
            ));
        }
        if let Some(previous) = previous_frame {
            if window.branch_frame <= previous {
                return Err(format!(
                    "frontier scheduled frames must be strictly ascending; observed {} after {}",
                    window.branch_frame, previous
                ));
            }
        }
        previous_frame = Some(window.branch_frame);
    }
    Ok(())
}

fn validate_frontier_route_checkpoint(
    route: &Smb1FrontierRoute,
    rom_sha256: &[u8; 32],
    target_level: Smb1LevelIdentity,
    mode: LegalityMode,
    expected_frame: usize,
) -> Result<(), String> {
    let expected_source_sha256 = nes_cartridge::sha256::sha256(&route.replay.encode());
    if route.source_sha256 != expected_source_sha256 {
        return Err(format!(
            "frontier route {} source hash mismatch",
            route.route_id
        ));
    }
    if route.execution_checkpoint_frame != expected_frame {
        return Err(format!(
            "frontier route {} checkpoint frame mismatch: expected {}, observed {}",
            route.route_id, expected_frame, route.execution_checkpoint_frame
        ));
    }
    let checkpoint = route.execution_checkpoint.as_ref().ok_or_else(|| {
        format!(
            "frontier route {} is missing its execution checkpoint",
            route.route_id
        )
    })?;
    validate_smb1_checkpoint_frame(checkpoint, expected_frame)?;
    let expected_identity = smb1_checkpoint_identity(
        checkpoint,
        rom_sha256,
        &route.source_sha256,
        target_level,
        mode,
    );
    let observed_identity = route
        .execution_checkpoint_identity
        .as_ref()
        .ok_or_else(|| {
            format!(
                "frontier route {} is missing its execution checkpoint identity",
                route.route_id
            )
        })?;
    if observed_identity != &expected_identity {
        return Err(format!(
            "frontier route {} execution checkpoint identity drift",
            route.route_id
        ));
    }
    Ok(())
}

fn attach_frontier_route_checkpoints(
    routes: &mut [Smb1FrontierRoute],
    parent_routes: &mut [Smb1FrontierRoute],
    rom_sha256: &[u8; 32],
    target_level: Smb1LevelIdentity,
    mode: LegalityMode,
    branch_frame: usize,
) -> Result<(), String> {
    let selected_parent_ids = routes
        .iter()
        .filter_map(|route| route.parent_route_id)
        .collect::<HashSet<_>>();
    for parent in parent_routes.iter_mut() {
        if !selected_parent_ids.contains(&parent.route_id) {
            parent.execution_checkpoint = None;
            parent.execution_checkpoint_identity = None;
        }
    }
    for route_index in 0..routes.len() {
        let parent_route_id = routes[route_index].parent_route_id.ok_or_else(|| {
            format!(
                "frontier route {} has no parent for checkpoint attachment",
                routes[route_index].route_id
            )
        })?;
        let parent_index = parent_routes
            .iter()
            .position(|parent| parent.route_id == parent_route_id)
            .ok_or_else(|| {
                format!(
                    "frontier route {} parent {} is not retained",
                    routes[route_index].route_id, parent_route_id
                )
            })?;
        let checkpoint = if parent_routes[parent_index].execution_checkpoint.is_some() {
            validate_frontier_route_checkpoint(
                &parent_routes[parent_index],
                rom_sha256,
                target_level,
                mode,
                branch_frame,
            )?;
            parent_routes[parent_index]
                .execution_checkpoint
                .take()
                .ok_or_else(|| {
                    format!(
                        "frontier route {} parent {} has no execution checkpoint",
                        routes[route_index].route_id, parent_route_id
                    )
                })?
        } else {
            routes
                .iter()
                .take(route_index)
                .find(|route| route.parent_route_id == Some(parent_route_id))
                .and_then(|route| route.execution_checkpoint.as_ref())
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "frontier route {} parent {} has no execution checkpoint",
                        routes[route_index].route_id, parent_route_id
                    )
                })?
        };
        let route = &mut routes[route_index];
        route.execution_checkpoint = Some(checkpoint.clone());
        route.execution_checkpoint_frame = branch_frame;
        route.execution_checkpoint_identity = Some(smb1_checkpoint_identity(
            &checkpoint,
            rom_sha256,
            &route.source_sha256,
            target_level,
            mode,
        ));
        validate_frontier_route_checkpoint(route, rom_sha256, target_level, mode, branch_frame)?;
    }
    Ok(())
}

fn advance_frontier_route_checkpoints(
    routes: &mut [Smb1FrontierRoute],
    rom_sha256: &[u8; 32],
    target_level: Smb1LevelIdentity,
    mode: LegalityMode,
    current_frame: usize,
    target_frame: usize,
    frame_driver: FrameDriverConfig,
) -> Result<usize, String> {
    let advanced_frames = target_frame
        .saturating_sub(current_frame)
        .saturating_mul(routes.len());
    for route in routes {
        validate_frontier_route_checkpoint(route, rom_sha256, target_level, mode, current_frame)?;
        let checkpoint = route.execution_checkpoint.as_mut().ok_or_else(|| {
            format!(
                "frontier route {} is missing its execution checkpoint",
                route.route_id
            )
        })?;
        advance_smb1_checkpoint(
            checkpoint,
            &route.replay,
            current_frame,
            target_frame,
            SMB1_INSTRUCTION_LIMIT_PER_FRAME,
            frame_driver,
        )?;
        route.execution_checkpoint_frame = target_frame;
        route.execution_checkpoint_identity = Some(smb1_checkpoint_identity(
            checkpoint,
            rom_sha256,
            &route.source_sha256,
            target_level,
            mode,
        ));
    }
    Ok(advanced_frames)
}

#[allow(clippy::too_many_lines)]
fn expand_frontier_route(
    rom_sha256: [u8; 32],
    route: &Smb1FrontierRoute,
    options: &Smb1FrontierOptions,
    branch_frame: usize,
    target_finish_variant: Option<Smb1FinishVariant>,
    next_route_id: &mut usize,
) -> Result<
    (
        Vec<Smb1FrontierRoute>,
        Vec<Smb1FrontierTransitionReport>,
        SearchStats,
    ),
    String,
> {
    validate_frontier_route_checkpoint(
        route,
        &rom_sha256,
        options.target_level,
        options.mode,
        branch_frame,
    )?;
    let source_sha256 = route.source_sha256;
    let loaded = search_harness::LoadedMovie {
        format: search_harness::MovieFormat::NesReplay,
        source_sha256,
        replay: route.replay.clone(),
        input_audit: route.replay.audit_inputs(),
        source_ram_init: None,
        initial_state_provenance: search_harness::InitialStateProvenance {
            applied: search_harness::AppliedInitialState::CleanReset,
            embedded_sha256: None,
        },
    };
    let checkpoint = route
        .execution_checkpoint
        .as_ref()
        .ok_or_else(|| {
            format!(
                "frontier route {} is missing its execution checkpoint",
                route.route_id
            )
        })?
        .clone();
    let search_options = Smb1SearchOptions {
        branch_frame,
        depth: options.depth,
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        target_level: options.target_level,
        result_boundary: options.result_boundary,
        waypoint: options.waypoint,
        mode: options.mode,
        frame_driver: options.frame_driver,
        headless_video: options.headless_video,
    };
    let context =
        build_smb1_search_context_from_checkpoint(rom_sha256, loaded, search_options, checkpoint)?;
    let evaluations = evaluate_smb1_candidates(&context, &route.checkpoint_timing)?;
    let selected_indices = select_route_candidate_indices(
        &evaluations,
        options.route_fanout,
        options.route_policy,
        target_finish_variant,
    );
    if selected_indices.is_empty() {
        return Err(format!(
            "frontier route {} retained no candidates at branch frame {}",
            route.route_id, branch_frame
        ));
    }
    let mut children = Vec::with_capacity(selected_indices.len());
    let mut transitions = Vec::with_capacity(selected_indices.len());
    for index in selected_indices {
        let candidate = evaluations
            .get(index)
            .ok_or_else(|| "frontier candidate selection index is invalid".to_string())?;
        let replay = frontier_candidate_replay(
            &route.replay,
            branch_frame,
            candidate,
            rom_sha256,
            options.mode,
            &context.result.branch_machine.cartridge,
        )?;
        let source_sha256 = nes_cartridge::sha256::sha256(&replay.encode());
        let route_id = *next_route_id;
        *next_route_id = next_route_id.saturating_add(1);
        children.push(Smb1FrontierRoute {
            route_id,
            parent_route_id: Some(route.route_id),
            parent_candidate_rank: candidate.candidate_rank,
            replay,
            source_sha256,
            checkpoint_timing: candidate.timing.clone(),
            checkpoint_delta: candidate.candidate_minus_baseline_frames,
            checkpoint_comparable: candidate.comparable,
            checkpoint_score: candidate.score,
            checkpoint_variant: candidate.timing.finish_variant,
            checkpoint_hotspot_signature: candidate.branch_hotspot_signature,
            execution_checkpoint: None,
            execution_checkpoint_frame: branch_frame,
            execution_checkpoint_identity: None,
        });
        transitions.push(Smb1FrontierTransitionReport {
            route_id,
            parent_route_id: route.route_id,
            parent_candidate_rank: candidate.candidate_rank,
            branch_frame,
            replacement_frames: candidate.replacement_inputs.len(),
            source_sha256: hex_bytes(&source_sha256),
            replacement_inputs: candidate.replacement_inputs.clone(),
            checkpoint_score: candidate.score,
            checkpoint_timing: candidate.timing.clone(),
            checkpoint_comparison: candidate.comparison.clone(),
            hotspot_object_evidence: candidate.branch_object_evidence,
            hotspot_signature: Some(candidate.branch_hotspot_signature),
        });
    }
    Ok((children, transitions, context.result.result.stats))
}

fn validate_frontier_route(
    rom_path: &str,
    rom_sha256: &[u8; 32],
    baseline_timing: &Smb1TimingReport,
    route: &Smb1FrontierRoute,
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1FrontierFinalRouteReport, String> {
    let clean_reset_timing = measure_smb1_candidate_with_frame_driver(
        rom_path,
        &route.replay,
        rom_sha256,
        target_level,
        result_boundary,
        frame_driver,
    )?;
    let clean_reset_comparison =
        compare_smb1_timings(baseline_timing.clone(), clean_reset_timing.clone()).map_err(
            |error| {
                format!(
                    "frontier route {} comparison failed: {error}",
                    route.route_id
                )
            },
        )?;
    let candidate_delta = clean_reset_comparison.happylee_minus_maru_frames;
    let effective_candidate_delta = clean_reset_comparison
        .happylee_minus_maru_rule_adjusted_frames
        .or(candidate_delta);
    let clean_reset_comparison_summary =
        Smb1SearchComparison::from(&clean_reset_comparison, "clean-reset-full-replay");
    let record_candidate = comparison_record_eligible(&clean_reset_comparison_summary)
        && effective_candidate_delta.is_some_and(|delta| delta < 0);
    let record_reason = smb1_record_reason(
        &clean_reset_comparison_summary,
        candidate_delta,
        record_candidate,
    );
    Ok(Smb1FrontierFinalRouteReport {
        route_id: route.route_id,
        parent_route_id: route.parent_route_id,
        parent_candidate_rank: route.parent_candidate_rank,
        input_frames: route.replay.inputs.len(),
        source_sha256: hex_bytes(&route.source_sha256),
        checkpoint_score: route.checkpoint_score,
        checkpoint_variant: route.checkpoint_variant,
        checkpoint_timing: route.checkpoint_timing.clone(),
        clean_reset_timing,
        clean_reset_comparison: Smb1SearchComparison::from(
            &clean_reset_comparison,
            "clean-reset-full-replay",
        ),
        record_candidate,
        record_reason,
    })
}

fn select_final_frontier_route(reports: &[Smb1FrontierFinalRouteReport]) -> Option<usize> {
    reports
        .iter()
        .enumerate()
        .min_by_key(|(_, report)| {
            (
                u8::from(!report.record_candidate),
                u8::from(!report.clean_reset_comparison.comparable),
                report
                    .clean_reset_comparison
                    .candidate_minus_baseline_rule_adjusted_frames
                    .or(report
                        .clean_reset_comparison
                        .candidate_minus_baseline_frames)
                    .unwrap_or(i64::MAX),
                report.route_id,
            )
        })
        .map(|(index, _)| index)
}

fn frontier_sweep_options(options: &Smb1FrontierOptions) -> Smb1SweepOptions {
    Smb1SweepOptions {
        start_frame: options.start_frame,
        end_frame: options.end_frame,
        stride: options.stride,
        window_policy: options.window_policy,
        min_window_separation: options.min_window_separation,
        depth: options.depth,
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        max_windows: options.max_windows,
        probe_end_frame: None,
        target_level: options.target_level,
        result_boundary: options.result_boundary,
        waypoint: options.waypoint,
        mode: options.mode,
        frame_driver: options.frame_driver,
        headless_video: options.headless_video,
    }
}

fn run_frontier_windows(
    rom_sha256: [u8; 32],
    options: &Smb1FrontierOptions,
    target_finish_variant: Option<Smb1FinishVariant>,
    scheduled_windows: &[Smb1ScheduledWindow],
    mut routes: Vec<Smb1FrontierRoute>,
    next_route_id: &mut usize,
) -> Result<Smb1FrontierWindowRun, String> {
    validate_frontier_schedule(options, scheduled_windows)?;
    let mut windows = Vec::with_capacity(options.max_windows);
    let checkpoint_materializations = usize::from(!routes.is_empty());
    let mut checkpoint_reuse_count = 0_usize;
    let mut checkpoint_advanced_frames = 0_usize;
    let mut previous_frame = options.start_frame;
    for scheduled_window in scheduled_windows {
        let branch_frame = scheduled_window.branch_frame;
        if branch_frame > previous_frame {
            checkpoint_advanced_frames =
                checkpoint_advanced_frames.saturating_add(advance_frontier_route_checkpoints(
                    &mut routes,
                    &rom_sha256,
                    options.target_level,
                    options.mode,
                    previous_frame,
                    branch_frame,
                    options.frame_driver,
                )?);
        }
        let route_count_before = routes.len();
        let mut all_children = Vec::new();
        let mut all_transitions = Vec::new();
        let mut search_stats = SearchStats::default();
        for route in &routes {
            let (children, transitions, stats) = expand_frontier_route(
                rom_sha256,
                route,
                options,
                branch_frame,
                target_finish_variant,
                next_route_id,
            )?;
            if route.parent_route_id.is_some() {
                checkpoint_reuse_count = checkpoint_reuse_count.saturating_add(1);
            }
            add_search_stats(&mut search_stats, stats);
            all_children.extend(children);
            all_transitions.extend(transitions);
        }
        if all_children.is_empty() {
            return Err(format!("frontier exhausted at branch frame {branch_frame}"));
        }
        let mut selected_routes = select_route_frontier(
            &all_children,
            options.route_slots,
            options.route_policy,
            target_finish_variant,
        );
        attach_frontier_route_checkpoints(
            &mut selected_routes,
            &mut routes,
            &rom_sha256,
            options.target_level,
            options.mode,
            branch_frame,
        )?;
        let retained_child_ids = selected_routes
            .iter()
            .map(|route| route.route_id)
            .collect::<HashSet<_>>();
        all_transitions.retain(|transition| retained_child_ids.contains(&transition.route_id));
        let route_count_after = selected_routes.len();
        routes = selected_routes;
        windows.push(Smb1FrontierWindowReport {
            scheduled_window: *scheduled_window,
            branch_frame,
            route_count_before,
            routes_expanded: route_count_before,
            route_count_after,
            search_stats,
            transitions: all_transitions,
        });
        previous_frame = branch_frame;
    }
    Ok(Smb1FrontierWindowRun {
        routes,
        windows,
        checkpoint_materializations,
        checkpoint_reuse_count,
        checkpoint_advanced_frames,
        scheduler_trace_frames: 0,
        scheduler_coverage_phases: Vec::new(),
        scheduled_windows: Vec::new(),
    })
}

fn validate_frontier_routes(
    rom_path: &str,
    rom_sha256: &[u8; 32],
    baseline_timing: &Smb1TimingReport,
    routes: &[Smb1FrontierRoute],
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    frame_driver: FrameDriverConfig,
) -> Result<Vec<Smb1FrontierFinalRouteReport>, String> {
    // Each retained route is validated by an independent clean-reset replay of
    // its own inputs, so the validations run concurrently and are collected in
    // route order.
    search_harness::parallel::map_ordered(routes, |_, route| {
        validate_frontier_route(
            rom_path,
            rom_sha256,
            baseline_timing,
            route,
            target_level,
            result_boundary,
            frame_driver,
        )
    })
    .into_iter()
    .collect()
}

fn best_frontier_record_route(reports: &[Smb1FrontierFinalRouteReport]) -> Option<usize> {
    reports
        .iter()
        .filter(|report| report.record_candidate)
        .min_by_key(|report| {
            (
                report
                    .clean_reset_comparison
                    .candidate_minus_baseline_rule_adjusted_frames
                    .or(report
                        .clean_reset_comparison
                        .candidate_minus_baseline_frames)
                    .unwrap_or(i64::MAX),
                report.route_id,
            )
        })
        .map(|report| report.route_id)
}

fn resolve_frontier_output_route_id(
    selected_route: Option<usize>,
    export_route_id: Option<usize>,
    reports: &[Smb1FrontierFinalRouteReport],
) -> Result<Option<usize>, String> {
    let route_id = export_route_id.or(selected_route);
    let Some(route_id) = route_id else {
        return Ok(None);
    };
    if reports.iter().any(|report| report.route_id == route_id) {
        return Ok(Some(route_id));
    }
    let kind = if export_route_id.is_some() {
        "requested export"
    } else {
        "selected"
    };
    Err(format!(
        "{kind} frontier route {route_id} is not retained in the final route set"
    ))
}

fn frontier_route_by_id<'a>(
    route_id: usize,
    reports: &[Smb1FrontierFinalRouteReport],
    routes: &'a [Smb1FrontierRoute],
) -> Result<&'a Smb1FrontierRoute, String> {
    if !reports.iter().any(|report| report.route_id == route_id) {
        return Err(format!(
            "requested frontier route {route_id} is not retained in the final route set"
        ));
    }
    let route = routes
        .iter()
        .find(|route| route.route_id == route_id)
        .ok_or_else(|| format!("selected frontier route {route_id} is missing"))?;
    Ok(route)
}

fn write_frontier_route_output(
    path: Option<&str>,
    output_route_id: Option<usize>,
    reports: &[Smb1FrontierFinalRouteReport],
    routes: &[Smb1FrontierRoute],
) -> Result<(), String> {
    let Some(path) = path else {
        return Ok(());
    };
    let Some(route_id) = output_route_id else {
        return Ok(());
    };
    let route = frontier_route_by_id(route_id, reports, routes)?;
    fs::write(path, route.replay.encode())
        .map_err(|error| format!("Frontier replay write failed: {error}"))
}

fn root_frontier_route(
    loaded: &search_harness::LoadedMovie,
    baseline_timing: &Smb1TimingReport,
    rom_sha256: &[u8; 32],
    options: &Smb1FrontierOptions,
    checkpoint: nes_core::NesMachine,
) -> Smb1FrontierRoute {
    let root_source_sha256 = nes_cartridge::sha256::sha256(&loaded.replay.encode());
    let execution_checkpoint_identity = smb1_checkpoint_identity(
        &checkpoint,
        rom_sha256,
        &root_source_sha256,
        options.target_level,
        options.mode,
    );
    let checkpoint_hotspot_signature = smb1_hotspot_signature(&checkpoint);
    Smb1FrontierRoute {
        route_id: 0,
        parent_route_id: None,
        parent_candidate_rank: 0,
        replay: loaded.replay.clone(),
        source_sha256: root_source_sha256,
        checkpoint_timing: baseline_timing.clone(),
        checkpoint_delta: Some(0),
        checkpoint_comparable: true,
        checkpoint_score: 0,
        checkpoint_variant: baseline_timing.finish_variant,
        checkpoint_hotspot_signature,
        execution_checkpoint_frame: options.start_frame,
        execution_checkpoint: Some(checkpoint),
        execution_checkpoint_identity: Some(execution_checkpoint_identity),
    }
}

fn build_frontier_report(
    options: &Smb1FrontierOptions,
    target_finish_variant: Option<Smb1FinishVariant>,
    baseline_timing: Smb1TimingReport,
    run: Smb1FrontierWindowRun,
    final_routes: Vec<Smb1FrontierFinalRouteReport>,
    best_record_route: Option<usize>,
    selected_route: Option<usize>,
) -> Smb1FrontierReport {
    Smb1FrontierReport {
        schema: "nes-smb1-frontier",
        schema_version: 13,
        video_output: video_output_mode(options.headless_video),
        target_level: options.target_level,
        result_boundary: options.result_boundary,
        waypoint: options.waypoint,
        start_frame: options.start_frame,
        end_frame: options.end_frame,
        stride: options.stride,
        window_policy: options.window_policy,
        min_window_separation: options.min_window_separation,
        depth: options.depth,
        beam_width: options.beam_width,
        diversity_policy: smb1_diversity_policy(options.exploration_slots),
        exploration_slots: options.exploration_slots,
        frame_phase: options.frame_driver.phase_summary(),
        route_slots: options.route_slots,
        route_fanout: options.route_fanout,
        max_windows: options.max_windows,
        route_policy: options.route_policy.as_str(),
        target_finish_variant,
        checkpoint_strategy: SMB1_FRONTIER_CHECKPOINT_STRATEGY,
        checkpoint_materializations: run.checkpoint_materializations,
        checkpoint_reuse_count: run.checkpoint_reuse_count,
        checkpoint_advanced_frames: run.checkpoint_advanced_frames,
        scheduler_trace_frames: run.scheduler_trace_frames,
        scheduler_coverage_phases: run.scheduler_coverage_phases,
        scheduled_windows: run.scheduled_windows,
        baseline_timing,
        windows: run.windows,
        final_routes,
        best_record_route,
        selected_route,
        export_route_id: options.export_route_id,
        record_candidate: best_record_route.is_some(),
    }
}

const SMB1_FRONTIER_USAGE: &str = "Usage: search-harness frontier-smb1 <rom> <baseline.fm2|baseline.replay> <start-frame> <end-frame> <depth> --level <world>:<area> [--result-boundary flag-contact|course-transition] [--waypoint flying-fish|ram-area-pointer:HEX] [--stride N] [--window-policy linear|adaptive-hotspot] [--min-window-separation N] [--beam N] [--exploration-slots N] [--route-slots N] [--route-fanout N] [--route-policy balanced|target-finish-first] [--max-windows N] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--json report.json] [--output best-route.nesreplay] [--export-route-id N] [--headless-video] [--allow-impossible-inputs]";

fn frontier_smb1_command(args: &[String]) -> ExitCode {
    if args.len() < 7 {
        eprintln!("{SMB1_FRONTIER_USAGE}");
        return ExitCode::FAILURE;
    }
    let options = match parse_smb1_frontier_options(args) {
        Ok(options) => options,
        Err(error) => return report_error(&error),
    };
    set_headless_video(options.headless_video);
    let preparation =
        match prepare_smb1_sweep(&args[2], &args[3], &frontier_sweep_options(&options)) {
            Ok(preparation) => preparation,
            Err(error) => return report_error(&error),
        };
    let Smb1SweepPreparation {
        rom_sha256,
        loaded,
        baseline_timing,
        checkpoint,
        scheduled_windows,
        scheduler_trace_frames,
        scheduler_coverage_phases,
    } = preparation;
    if let Err(error) =
        validate_frontier_route_policy(options.route_policy, baseline_timing.finish_variant)
    {
        return report_error(&error);
    }
    let target_finish_variant = baseline_timing.finish_variant;
    let routes = vec![root_frontier_route(
        &loaded,
        &baseline_timing,
        &rom_sha256,
        &options,
        checkpoint,
    )];
    let mut next_route_id = 1_usize;
    let run = match run_frontier_windows(
        rom_sha256,
        &options,
        target_finish_variant,
        &scheduled_windows,
        routes,
        &mut next_route_id,
    ) {
        Ok(result) => result,
        Err(error) => return report_error(&error),
    };
    let mut run = run;
    run.scheduler_trace_frames = scheduler_trace_frames;
    run.scheduler_coverage_phases = scheduler_coverage_phases;
    run.scheduled_windows = scheduled_windows;
    let final_routes = match validate_frontier_routes(
        &args[2],
        &rom_sha256,
        &baseline_timing,
        &run.routes,
        options.target_level,
        options.result_boundary,
        options.frame_driver,
    ) {
        Ok(reports) => reports,
        Err(error) => return report_error(&error),
    };
    let selected_index = select_final_frontier_route(&final_routes);
    let best_record_route = best_frontier_record_route(&final_routes);
    let selected_route = selected_index.map(|index| final_routes[index].route_id);
    let output_route_id = match resolve_frontier_output_route_id(
        selected_route,
        options.export_route_id,
        &final_routes,
    ) {
        Ok(route_id) => route_id,
        Err(error) => return report_error(&error),
    };
    if let Err(error) = write_frontier_route_output(
        option_value(args, "--output").as_deref(),
        output_route_id,
        &final_routes,
        &run.routes,
    ) {
        return report_error(&error);
    }
    let report = build_frontier_report(
        &options,
        target_finish_variant,
        baseline_timing,
        run,
        final_routes,
        best_record_route,
        selected_route,
    );
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("Frontier report write failed: {error}"));
        }
    }
    print_smb1_frontier_summary(&report, args);
    ExitCode::SUCCESS
}

fn print_smb1_frontier_summary(report: &Smb1FrontierReport, args: &[String]) {
    println!(
        "schema={} level={}:{} windows={} start_frame={} end_frame={} stride={} window_policy={} min_window_separation={} depth={} beam={} exploration_slots={} frame_phase={} route_slots={} route_fanout={} route_policy={} target_finish_variant={} checkpoint_strategy={} checkpoint_materializations={} checkpoint_reuse_count={} checkpoint_advanced_frames={} scheduler_trace_frames={} scheduler_coverage_phases={:?} selected_route={} export_route_id={} best_record_route={} record_candidate={} json={}",
        report.schema,
        report.target_level.world,
        report.target_level.area,
        report.windows.len(),
        report.start_frame,
        report.end_frame,
        report.stride,
        report.window_policy.as_str(),
        report.min_window_separation,
        report.depth,
        report.beam_width,
        report.exploration_slots,
        frame_phase_label(report.frame_phase),
        report.route_slots,
        report.route_fanout,
        report.route_policy,
        report
            .target_finish_variant
            .map_or_else(|| "none".to_string(), |variant| format!("{variant:?}")),
        report.checkpoint_strategy,
        report.checkpoint_materializations,
        report.checkpoint_reuse_count,
        report.checkpoint_advanced_frames,
        report.scheduler_trace_frames,
        report.scheduler_coverage_phases,
        report
            .selected_route
            .map_or_else(|| "none".to_string(), |route| route.to_string()),
        report
            .export_route_id
            .map_or_else(|| "none".to_string(), |route| route.to_string()),
        report
            .best_record_route
            .map_or_else(|| "none".to_string(), |route| route.to_string()),
        report.record_candidate,
        option_value(args, "--json").as_deref().unwrap_or("none")
    );
    for window in &report.windows {
        println!(
            "window branch_frame={} priority_rank={} priority_score={} frame_rule_phase={} fish_active={} fish_motion_changed={} fish_collision={} fish_stomp={} object_topology_changed={} waypoint_matched={} route_count_before={} routes_expanded={} route_count_after={} generated={} state_duplicates={} beam_pruned={} exploration_retained={}",
            window.branch_frame,
            window.scheduled_window.priority_rank,
            window.scheduled_window.priority_score,
            window.scheduled_window.frame_rule_phase,
            window.scheduled_window.hotspot_flags.flying_fish_active(),
            window.scheduled_window.hotspot_flags.flying_fish_motion_changed(),
            window.scheduled_window.hotspot_flags.flying_fish_collision(),
            window.scheduled_window.hotspot_flags.flying_fish_stomp(),
            window.scheduled_window.hotspot_flags.object_topology_changed(),
            window.scheduled_window.hotspot_flags.waypoint_matched(),
            window.route_count_before,
            window.routes_expanded,
            window.route_count_after,
            window.search_stats.generated,
            window.search_stats.state_duplicates,
            window.search_stats.beam_pruned,
            window.search_stats.exploration_retained,
        );
    }
    for route in &report.final_routes {
        println!(
            "route route_id={} parent_route_id={} candidate_rank={} frames={} variant={} delta={} comparable={} record_candidate={} reason={}",
            route.route_id,
            route
                .parent_route_id
                .map_or_else(|| "none".to_string(), |parent| parent.to_string()),
            route.parent_candidate_rank,
            route
                .clean_reset_timing
                .frames_from_level_start_to_endpoint
                .map_or_else(|| "unavailable".to_string(), |frames| frames.to_string()),
            route
                .clean_reset_timing
                .finish_variant
                .map_or_else(|| "unavailable".to_string(), |variant| format!("{variant:?}")),
            route
                .clean_reset_comparison
                .candidate_minus_baseline_frames
                .map_or_else(|| "unavailable".to_string(), |delta| delta.to_string()),
            route.clean_reset_comparison.comparable,
            route.record_candidate,
            route.record_reason,
        );
    }
}

fn print_smb1_sweep_summary(report: &Smb1SweepReport, args: &[String]) {
    println!(
        "schema={} level={}:{} windows={} start_frame={} end_frame={} stride={} window_policy={} min_window_separation={} depth={} beam={} diversity_policy={} exploration_slots={} probe_end_frame={} frame_phase={} checkpoint_strategy={} checkpoint_materializations={} checkpoint_reuse_count={} checkpoint_advanced_frames={} scheduler_trace_frames={} scheduler_coverage_phases={:?} best_record_window={} record_candidate={} json={}",
        report.schema,
        report.target_level.world,
        report.target_level.area,
        report.windows.len(),
        report.start_frame,
        report.end_frame,
        report.stride,
        report.window_policy.as_str(),
        report.min_window_separation,
        report.depth,
        report.beam_width,
        report.diversity_policy,
        report.exploration_slots,
        report
            .probe_end_frame
            .map_or_else(|| "none".to_string(), |frame| frame.to_string()),
        frame_phase_label(report.frame_phase),
        report.checkpoint_strategy,
        report.checkpoint_materializations,
        report.checkpoint_reuse_count,
        report.checkpoint_advanced_frames,
        report.scheduler_trace_frames,
        report.scheduler_coverage_phases,
        report
            .best_record_window
            .map_or_else(|| "none".to_string(), |frame| frame.to_string()),
        report.record_candidate,
        option_value(args, "--json").as_deref().unwrap_or("none")
    );
    for scheduled in &report.scheduled_windows {
        println!(
            "scheduled branch_frame={} priority_rank={} priority_score={} frame_rule_phase={} coverage_bucket={} fish_active={} fish_motion_changed={} fish_collision={} fish_stomp={} object_topology_changed={} frame_rule_boundary={} waypoint_matched={} motion_transition={}",
            scheduled.branch_frame,
            scheduled.priority_rank,
            scheduled.priority_score,
            scheduled.frame_rule_phase,
            scheduled.coverage_bucket,
            scheduled.hotspot_flags.flying_fish_active(),
            scheduled.hotspot_flags.flying_fish_motion_changed(),
            scheduled.hotspot_flags.flying_fish_collision(),
            scheduled.hotspot_flags.flying_fish_stomp(),
            scheduled.hotspot_flags.object_topology_changed(),
            scheduled.hotspot_flags.frame_rule_boundary(),
            scheduled.hotspot_flags.waypoint_matched(),
            scheduled.hotspot_flags.motion_transition(),
        );
    }
    for window in &report.windows {
        println!(
            "window branch_frame={} selected_candidate_rank={} generated={} exploration_retained={} checkpoint_scope={} evaluation_bound_frame={} fish_collision_events={} fish_stomp_events={} fish_collision_without_stomp_events={} fish_events_truncated={} clean_reset_attempted={} clean_reset_validated={} promotion_reason={} candidate_raw_frames={} baseline_raw_frames={} raw_delta={} candidate_rule_frames={} baseline_rule_frames={} rule_delta={} record_candidate={}",
            window.branch_frame,
            window.selected_candidate_rank,
            window.search_stats.generated,
            window.search_stats.exploration_retained,
            window.checkpoint_comparison.validation_scope,
            window
                .candidate_timing
                .evaluation_bound_frame
                .map_or_else(|| "none".to_string(), |frame| frame.to_string()),
            window.candidate_timing.fish_interactions.collision_event_count,
            window.candidate_timing.fish_interactions.stomp_event_count,
            window
                .candidate_timing
                .fish_interactions
                .collision_without_stomp_event_count,
            window.candidate_timing.fish_interactions.events_truncated,
            window.clean_reset_attempted,
            window.clean_reset_validated,
            window.promotion_reason,
            window
                .candidate_timing
                .frames_from_level_start_to_endpoint
                .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
            window
                .baseline_timing
                .frames_from_level_start_to_endpoint
                .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
            window
                .comparison
                .candidate_minus_baseline_frames
                .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
            window
                .candidate_timing
                .frame_rule_timing
                .map_or_else(|| "unavailable".to_string(), |value| value.effective_frames.to_string()),
            window
                .baseline_timing
                .frame_rule_timing
                .map_or_else(|| "unavailable".to_string(), |value| value.effective_frames.to_string()),
            window
                .comparison
                .candidate_minus_baseline_rule_adjusted_frames
                .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
            window.record_candidate,
        );
    }
}

fn print_smb1_summary(report: &Smb1SearchReport, output: Option<&str>, ai_output: Option<&str>) {
    println!(
        "schema={} level={}:{} legality={} result_boundary={} waypoint_sampling_scope={} branch_frame={} depth={} beam={} diversity_policy={} exploration_slots={} frame_phase={} requested_candidate_rank={} selected_candidate_rank={} score={} generated={} state_duplicates={} beam_pruned={} exploration_retained={} max_frontier={} candidate_raw_frames={} baseline_raw_frames={} candidate_raw_delta={} candidate_rule_frames={} baseline_rule_frames={} candidate_rule_delta={} fish_collision_events={} fish_stomp_events={} fish_collision_without_stomp_events={} clean_reset_attempted={} clean_reset_validated={} independent_clean_reset_course_transition_status={} promotion_reason={} full_replay_frames={} record_candidate={} reason={} output={} ai_json={}",
        report.schema,
        report.target_level.world,
        report.target_level.area,
        report.legality_mode,
        report.result_boundary.as_str(),
        report.waypoint_sampling_scope.unwrap_or("none"),
        report.branch_frame,
        report.depth,
        report.beam_width,
        report.diversity_policy,
        report.exploration_slots,
        frame_phase_label(report.frame_phase),
        report.requested_candidate_rank
            .map_or_else(|| "none".to_string(), |rank| rank.to_string()),
        report.selected_candidate_rank,
        report.candidate_score,
        report.search_stats.generated,
        report.search_stats.state_duplicates,
        report.search_stats.beam_pruned,
        report.search_stats.exploration_retained,
        report.search_stats.max_frontier,
        report
            .candidate_timing
            .frames_from_level_start_to_endpoint
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .baseline_timing
            .frames_from_level_start_to_endpoint
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .comparison
            .candidate_minus_baseline_frames
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report
            .candidate_timing
            .frame_rule_timing
            .map_or_else(|| "unavailable".to_string(), |value| value.effective_frames.to_string()),
        report
            .baseline_timing
            .frame_rule_timing
            .map_or_else(|| "unavailable".to_string(), |value| value.effective_frames.to_string()),
        report
            .comparison
            .candidate_minus_baseline_rule_adjusted_frames
            .map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
        report.candidate_timing.fish_interactions.collision_event_count,
        report.candidate_timing.fish_interactions.stomp_event_count,
        report
            .candidate_timing
            .fish_interactions
            .collision_without_stomp_event_count,
        report.clean_reset_attempted,
        report.clean_reset_validated,
        report.independent_clean_reset_course_transition_status,
        report.promotion_reason,
        report
            .full_replay
            .as_ref()
            .map_or_else(|| "unavailable".to_string(), |replay| replay.frames.to_string()),
        report.record_candidate,
        report.record_reason,
        output.unwrap_or("none"),
        ai_output.unwrap_or("none")
    );
}

fn smb1_record_reason(
    comparison: &Smb1SearchComparison,
    candidate_delta: Option<i64>,
    record_candidate: bool,
) -> String {
    if record_candidate {
        if comparison.candidate_result_boundary == Smb1ResultBoundary::CourseTransition {
            return format!(
                "candidate reaches the verified next-course transition {} frames earlier",
                candidate_delta.map_or(0, i64::unsigned_abs)
            );
        }
        return comparison
            .candidate_minus_baseline_rule_adjusted_frames
            .map_or_else(
                || "candidate is faster with a comparable finish".to_string(),
                |effective_delta| {
                    format!(
                        "candidate is {} effective frames faster across the next frame-rule boundary (raw delta {})",
                        effective_delta.unsigned_abs(),
                        candidate_delta.map_or_else(|| "unavailable".to_string(), |delta| delta.to_string())
                    )
                },
            );
    }
    if !comparison.complete {
        return comparison
            .warning
            .clone()
            .unwrap_or_else(|| "candidate did not complete a comparable level split".to_string());
    }
    if !comparison.evidence.flagpole_glitch_kind_classified {
        return "candidate lacks complete partial/full flagpole-glitch proof".to_string();
    }
    if candidate_delta.is_some_and(|delta| delta < 0)
        && comparison
            .candidate_minus_baseline_rule_adjusted_frames
            .is_some_and(|delta| delta >= 0)
    {
        return format!(
            "candidate is {} raw frames faster but remains in the same effective frame-rule slot",
            candidate_delta.map_or(0, i64::unsigned_abs)
        );
    }
    match candidate_delta {
        Some(delta) if delta >= 0 => format!("candidate is {delta} frames slower or tied"),
        Some(_) => "candidate did not pass the strict record-candidate gate".to_string(),
        None => "candidate and baseline lack a comparable level-frame delta".to_string(),
    }
}

impl Smb1SearchComparison {
    fn from(comparison: &Smb1TimingComparison, validation_scope: &'static str) -> Self {
        Self {
            schema: "nes-smb1-search-comparison",
            schema_version: 8,
            validation_scope,
            baseline_result_boundary: comparison.maru.result_boundary,
            candidate_result_boundary: comparison.happylee.result_boundary,
            baseline_finish_variant: comparison.maru.finish_variant,
            candidate_finish_variant: comparison.happylee.finish_variant,
            baseline_flagpole_glitch_kind: comparison
                .maru
                .finish_evidence
                .and_then(|evidence| evidence.flagpole_glitch_kind),
            candidate_flagpole_glitch_kind: comparison
                .happylee
                .finish_evidence
                .and_then(|evidence| evidence.flagpole_glitch_kind),
            baseline_post_contact_outcome: comparison
                .maru
                .finish_evidence
                .map(|evidence| evidence.post_contact_outcome),
            candidate_post_contact_outcome: comparison
                .happylee
                .finish_evidence
                .map(|evidence| evidence.post_contact_outcome),
            candidate_minus_baseline_frames: comparison.happylee_minus_maru_frames,
            candidate_minus_baseline_rule_adjusted_frames: comparison
                .happylee_minus_maru_rule_adjusted_frames,
            candidate_minus_baseline_rule_slots: comparison.happylee_minus_maru_rule_slots,
            candidate_minus_baseline_cpu_cycles: comparison.happylee_minus_maru_cpu_cycles,
            candidate_minus_baseline_ppu_dots: comparison.happylee_minus_maru_ppu_dots,
            baseline_input_frames: comparison.maru.input_frames,
            candidate_input_frames: comparison.happylee.input_frames,
            full_run_frame_count_close: comparison.full_run_frame_count_close,
            evidence: comparison.evidence,
            comparable: comparison.comparable,
            complete: comparison.complete,
            warning: comparison.comparison_warning.clone(),
        }
    }
}

fn branch_command(args: &[String]) -> ExitCode {
    if args.len() < 5 {
        eprintln!(
            "Usage: search-harness branch <rom> <baseline.fm2|baseline.bk2|baseline.replay> <frame> [depth] [watch-address] [target] [output.replay] [--beam N] [--exploration-slots N] [--smb1-palette] [--frame-phase exact|after-boundary:<scanline>:<dot>] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let loaded = match load_movie_for_cli(&args[3], &rom_bytes, legality_mode(args)) {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("Baseline load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let options = match parse_branch_options(args) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };
    let config = SearchConfig {
        candidates: branch_candidates(options.smb1_palette),
        depth: options.depth,
        beam_width: options.beam_width,
        exploration_slots: options.exploration_slots,
        instruction_limit_per_frame: 2_000_000,
        legality_mode: options.mode,
        target_score: Some(0),
        baseline_inputs: None,
        frame_driver: options.frame_driver,
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => {
            eprintln!("ROM load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let result = match run_branch_search(
        machine,
        &loaded.replay,
        &rom_sha256,
        options.branch_frame,
        &config,
        WatchObjective {
            address: options.watch,
            target: options.target,
        },
    ) {
        Ok(result) => result,
        Err(error) => {
            eprintln!("Baseline branch failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let replay = branch_replay(&result, &loaded.replay, rom_sha256, options.mode);
    let output = replay_output_arg(args);
    if let Err(error) = write_optional_replay(output.as_deref(), &replay) {
        eprintln!("Replay write failed: {error}");
        return ExitCode::FAILURE;
    }
    let json_output = option_value(args, "--json");
    if let Err(error) = write_branch_ai_report(&BranchReportRequest {
        path: json_output.as_deref(),
        start_machine: &result.branch_machine,
        result: &result.result,
        rom_sha256,
        config: &config,
        objective: WatchObjective {
            address: options.watch,
            target: options.target,
        },
        source_sha256: loaded.source_sha256,
        branch_frame: options.branch_frame,
        prefix_frames: result.prefix_inputs.len(),
        suffix_frames: result.suffix_inputs.len(),
        baseline_inputs: &loaded.replay.inputs,
        artifact_path: output.clone(),
    }) {
        eprintln!("AI report write failed: {error}");
        return ExitCode::FAILURE;
    }
    println!(
        "format={:?} branch_frame={} score={} expanded={} replacement_frames={} candidate_frames={} watch={:04X} value={:02X} output={}",
        loaded.format,
        options.branch_frame,
        result.result.score,
        result.result.expanded,
        result.result.inputs.len(),
        replay.inputs.len(),
        options.watch,
        result.result.machine.peek_cpu(options.watch),
        output.as_deref().unwrap_or("none")
    );
    ExitCode::SUCCESS
}

fn branch_candidates(use_smb1_palette: bool) -> Vec<FrameInput> {
    if use_smb1_palette {
        smb1_search_candidates()
    } else {
        default_candidates()
    }
}

fn branch_replay(
    result: &search_harness::BaselineSearchResult,
    baseline: &nes_core::Replay,
    rom_sha256: [u8; 32],
    mode: LegalityMode,
) -> nes_core::Replay {
    branch_replay_for_inputs(
        baseline,
        result.candidate_inputs(),
        rom_sha256,
        mode,
        &result.branch_machine.cartridge,
    )
}

fn branch_replay_for_inputs(
    baseline: &nes_core::Replay,
    inputs: Vec<FrameInput>,
    rom_sha256: [u8; 32],
    mode: LegalityMode,
    cartridge: &nes_cartridge::Cartridge,
) -> nes_core::Replay {
    let mut replay = replay_for_inputs_with_mode(
        rom_sha256,
        inputs,
        "search-harness baseline branch".to_string(),
        mode,
    );
    replay.header.initial_seed = baseline.header.initial_seed;
    replay.header.core_config = baseline.header.core_config;
    replay.header.initial_state_sha256 = baseline.header.initial_state_sha256;
    replay.header.startup_frame_count = baseline.header.startup_frame_count;
    replay.header.bind_cartridge(cartridge);
    replay
}

fn measure_smb1_candidate_with_frame_driver(
    rom_path: &str,
    replay: &nes_core::Replay,
    rom_sha256: &[u8; 32],
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1TimingReport, String> {
    let mut machine = load_machine_for_cli(rom_path)?;
    let source_sha256 = nes_cartridge::sha256::sha256(&replay.encode());
    measure_smb1_for_cli_with_result_boundary(
        &mut machine,
        replay,
        rom_sha256,
        &source_sha256,
        Some((target_level.world, target_level.area)),
        result_boundary,
        frame_driver,
    )
    .map_err(|error| error.to_string())
}

/// Resolve the replay output path from `--output`, falling back to the
/// trailing positional argument documented by `branch`.
///
/// The fallback counts genuine positionals only. A raw index into `args`
/// cannot tell a positional from an option's value, so `--deadline-seconds
/// 1800` used to name a replay file `1800` and silently drop it in the
/// working directory.
fn replay_output_arg(args: &[String]) -> Option<String> {
    option_value(args, "--output").or_else(|| positional_arg(args, BRANCH_OUTPUT_POSITION).cloned())
}

/// Position of `branch`'s `[output.replay]` positional, counting the program
/// name and the subcommand: `branch <rom> <baseline> <frame> [depth]
/// [watch-address] [target] [output.replay]`. No other command documents a
/// positional this far along, so every other caller resolves to `None` unless
/// `--output` is given.
const BRANCH_OUTPUT_POSITION: usize = 8;

/// The `index`-th positional argument, counting the program name and the
/// subcommand.
///
/// Every command documents its positionals before its options, so the scan
/// stops at the first option: an argument that follows an option is that
/// option's value, never a positional.
fn positional_arg(args: &[String], index: usize) -> Option<&String> {
    args.iter()
        .take_while(|argument| !argument.starts_with("--"))
        .nth(index)
}

fn run_branch_search(
    machine: nes_core::NesMachine,
    baseline: &nes_core::Replay,
    rom_sha256: &[u8; 32],
    branch_frame: usize,
    config: &SearchConfig,
    objective: WatchObjective,
) -> Result<search_harness::BaselineSearchResult, String> {
    search_from_baseline(
        machine,
        baseline,
        rom_sha256,
        branch_frame,
        config,
        |machine| {
            u64::from(
                machine
                    .peek_cpu(objective.address)
                    .abs_diff(objective.target),
            )
        },
    )
    .map_err(|error| error.to_string())
}

fn search_command(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!("Usage: search-harness search <rom> [frames] [watch-address] [target] [--frame-phase exact|after-boundary:<scanline>:<dot>]");
        return ExitCode::FAILURE;
    }
    let frames = args.get(3).map_or(1, |value| value.parse().unwrap_or(1));
    let watch = args
        .get(4)
        .map_or(0x006D, |value| parse_hex(value).unwrap_or(0x006D));
    let target = args
        .get(5)
        .and_then(|value| parse_hex(value).ok())
        .and_then(|value| u8::try_from(value).ok())
        .unwrap_or(0);
    let rom_sha256 = match read_file(&args[2], "ROM") {
        Ok(bytes) => nes_cartridge::sha256::sha256(&bytes),
        Err(error) => return report_error(&error),
    };
    let start_machine = match load_powered_on_machine(&args[2]) {
        Ok(machine) => machine,
        Err(error) => {
            eprintln!("ROM load failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mode = legality_mode(args);
    let frame_driver = match parse_frame_driver(args) {
        Ok(frame_driver) => frame_driver,
        Err(error) => {
            eprintln!("Invalid frame phase: {error}");
            return ExitCode::FAILURE;
        }
    };
    let config = SearchConfig {
        candidates: default_candidates(),
        depth: frames,
        beam_width: 32,
        exploration_slots: 0,
        instruction_limit_per_frame: 2_000_000,
        legality_mode: mode,
        target_score: Some(0),
        baseline_inputs: None,
        frame_driver,
    };
    let result = match search(start_machine.clone(), &config, |machine| {
        u64::from(machine.peek_cpu(watch).abs_diff(target))
    }) {
        Ok(result) => result,
        Err(error) => {
            eprintln!("Search failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut replay = replay_for_inputs_with_mode(
        rom_sha256,
        result.inputs.clone(),
        "search-harness".to_string(),
        mode,
    );
    replay.header.bind_cartridge(&start_machine.cartridge);
    let output = option_value(args, "--output");
    if let Err(error) = write_optional_replay(output.as_deref(), &replay) {
        eprintln!("Replay write failed: {error}");
        return ExitCode::FAILURE;
    }
    if let Some(json_output) = option_value(args, "--json") {
        let options = SearchOutputOptions {
            watches: ai_watches(watch),
            top_k: 8,
            baseline: None,
            candidate_scope: "full-search-route".to_string(),
            artifact_path: output.clone(),
            validation: None,
        };
        if let Err(error) = write_watch_ai_report(&WatchReportRequest {
            path: &json_output,
            start_machine: &start_machine,
            result: &result,
            rom_sha256,
            config: &config,
            options: &options,
            objective: WatchObjective {
                address: watch,
                target,
            },
        }) {
            eprintln!("AI report write failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    println!(
        "score={} expanded={} frames={} replay_bytes={} watch={watch:04X} value={:02X} legality={mode:?}",
        result.score,
        result.expanded,
        result.inputs.len(),
        replay.encode().len(),
        result.machine.peek_cpu(watch)
    );
    ExitCode::SUCCESS
}

fn default_candidates() -> Vec<FrameInput> {
    [
        0,
        ControllerButton::A,
        ControllerButton::B,
        ControllerButton::RIGHT,
        ControllerButton::RIGHT | ControllerButton::A,
        ControllerButton::LEFT,
    ]
    .into_iter()
    .map(|buttons| FrameInput::new(buttons, 0))
    .collect()
}

fn ai_watches(objective_address: u16) -> Vec<WatchSpec> {
    vec![
        WatchSpec {
            name: "mario_x".to_string(),
            address: 0x006D,
        },
        WatchSpec {
            name: "mario_screen_x".to_string(),
            address: 0x0086,
        },
        WatchSpec {
            name: "horizontal_speed".to_string(),
            address: 0x0057,
        },
        WatchSpec {
            name: "mario_y".to_string(),
            address: 0x00CE,
        },
        WatchSpec {
            name: "jump_or_ceiling".to_string(),
            address: 0x0433,
        },
        WatchSpec {
            name: "frame_rule".to_string(),
            address: 0x077F,
        },
        WatchSpec {
            name: "game_mode".to_string(),
            address: 0x0770,
        },
        WatchSpec {
            name: "level_status".to_string(),
            address: 0x0772,
        },
        WatchSpec {
            name: "mario_state".to_string(),
            address: 0x000E,
        },
        WatchSpec {
            name: "level_timer_high".to_string(),
            address: 0x07F8,
        },
        WatchSpec {
            name: "level_timer_mid".to_string(),
            address: 0x07F9,
        },
        WatchSpec {
            name: "level_timer_low".to_string(),
            address: 0x07FA,
        },
        WatchSpec {
            name: "objective_watch".to_string(),
            address: objective_address,
        },
    ]
}

fn legality_mode(args: &[String]) -> LegalityMode {
    if args
        .iter()
        .any(|argument| argument == "--allow-impossible-inputs")
    {
        LegalityMode::Permissive
    } else {
        LegalityMode::PHYSICAL_CONTROLLER
    }
}

fn legality_mode_label(mode: LegalityMode) -> &'static str {
    match mode {
        LegalityMode::StrictNoContradictoryDirections => "strict-no-contradictory-directions",
        LegalityMode::Permissive => "permissive-raw-bits",
    }
}

fn movie_format_label(format: search_harness::MovieFormat) -> &'static str {
    match format {
        search_harness::MovieFormat::NesReplay => "nesreplay",
        search_harness::MovieFormat::Fm2 => "fm2",
        search_harness::MovieFormat::Bk2 => "bk2",
        search_harness::MovieFormat::Fm3 => "fm3",
        search_harness::MovieFormat::Fcm => "fcm",
        search_harness::MovieFormat::Fmv => "fmv",
        search_harness::MovieFormat::Vmv => "vmv",
        search_harness::MovieFormat::Lsmv => "lsmv",
        search_harness::MovieFormat::Bkm => "bkm",
    }
}

/// Dump the ROM-derived SMB1 area route map and its goal distances.
fn smb1_route_map_command(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!(
            "Usage: search-harness smb1-route-map <rom> [--at <world>:<area>:<areaptr-hex>:<world-x>] [--trace <replay|fm2|fcm|bk2> [--trace-json trace.json]] [--transition-cost N] (default: 0, pure geometry) [--json report.json]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let cartridge = match nes_cartridge::Cartridge::from_bytes(&rom_bytes) {
        Ok(cartridge) => cartridge,
        Err(error) => return report_error(&format!("ROM parse failed: {error}")),
    };
    let transition_cost = match option_value(args, "--transition-cost") {
        Some(value) => match value.parse::<u32>() {
            Ok(value) => value,
            Err(error) => return report_error(&format!("--transition-cost is invalid: {error}")),
        },
        None => 0,
    };
    let map = match Smb1RouteMap::from_cartridge_with_transition_cost(&cartridge, transition_cost) {
        Ok(map) => map,
        Err(error) => return report_error(&format!("SMB1 route map failed: {error}")),
    };
    if let Some(path) = option_value(args, "--trace") {
        if let Some(code) = run_route_map_trace(&map, &args[2], &rom_bytes, &path, args) {
            return code;
        }
    }
    if let Some(query) = option_value(args, "--at") {
        match parse_route_query(&query).and_then(|(world, area, pointer, world_x)| {
            map.distance(world, area, pointer, world_x)
                .ok_or_else(|| format!("no SMB1 route context matches {query}"))
        }) {
            Ok(distance) => println!(
                "context={} world_x={} x_to_level_end={} x_to_game_end={} behind_all_exits={}",
                distance.context,
                distance.world_x,
                distance
                    .x_to_level_end
                    .map_or_else(|| "none".to_string(), |value| value.to_string()),
                distance
                    .x_to_game_end
                    .map_or_else(|| "none".to_string(), |value| value.to_string()),
                distance.behind_all_exits,
            ),
            Err(error) => return report_error(&error),
        }
    }
    let report = map.report();
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("SMB1 route map write failed: {error}"));
        }
    }
    println!(
        "schema={} contexts={} start={} start_x_to_game_end={}",
        report.schema,
        report.nodes.len(),
        report.start,
        report
            .start_x_to_game_end
            .map_or_else(|| "none".to_string(), |value| value.to_string()),
    );
    ExitCode::SUCCESS
}

/// Trace one movie through the route map and print its distance samples.
///
/// Returns an exit code only when the run should stop early.
fn run_route_map_trace(
    map: &Smb1RouteMap,
    rom_path: &str,
    rom_bytes: &[u8],
    movie_path: &str,
    args: &[String],
) -> Option<ExitCode> {
    let report = match trace_route_map(map, rom_path, rom_bytes, movie_path, args) {
        Ok(report) => report,
        Err(error) => return Some(report_error(&error)),
    };
    for sample in &report.samples {
        println!(
            "frame={:6} context={} world_x={:5} x_to_level_end={} x_to_game_end={}",
            sample.frame,
            sample.context,
            sample.world_x,
            sample
                .x_to_level_end
                .map_or_else(|| "none".to_string(), |value| value.to_string()),
            sample
                .x_to_game_end
                .map_or_else(|| "none".to_string(), |value| value.to_string()),
        );
    }
    println!(
        "trace frames={} contexts={} final={} unmapped={} monotonic={}",
        report.frames,
        report.samples.len(),
        report.final_raw_context,
        report.unmapped_contexts.join(","),
        report.monotonic,
    );
    if let Some(path) = option_value(args, "--trace-json") {
        if let Err(error) = write_json(&path, &report) {
            return Some(report_error(&format!(
                "SMB1 route trace write failed: {error}"
            )));
        }
    }
    if !report.unmapped_contexts.is_empty() {
        eprintln!(
            "warning: {} context(s) the trace entered are not in the map: {}. Warp-zone \
             transitions are expected here; anything else is a parsing gap.",
            report.unmapped_contexts.len(),
            report.unmapped_contexts.join(", "),
        );
        if args.iter().any(|argument| argument == "--require-mapped") {
            return Some(report_error(
                "SMB1 route map is missing at least one context the trace entered",
            ));
        }
    }
    None
}

/// Replay a movie through the route map and report its distance samples.
/// Frames between progress samples in a reference trace.
///
/// Fine enough to draw a course as a curve rather than a polygon, coarse
/// enough that a whole game is a few thousand points.
const ROUTE_CURVE_STRIDE: usize = 15;

fn trace_route_map(
    map: &Smb1RouteMap,
    rom_path: &str,
    rom_bytes: &[u8],
    movie_path: &str,
    args: &[String],
) -> Result<search_harness::smb1_route::Smb1RouteTraceReport, String> {
    // SMB1 commands in this harness all latch input after scanline 20, not at
    // the exact PPU boundary; using the generic default here silently
    // diverges from every verified SMB1 measurement.
    let frame_driver = parse_smb1_frame_driver(args)?;
    let loaded = load_movie_file(
        std::path::Path::new(movie_path),
        rom_bytes,
        legality_mode(args),
    )
    .map_err(|error| format!("Movie load failed: {error}"))?;
    let mut machine =
        load_machine_for_cli(rom_path).map_err(|error| format!("ROM load failed: {error}"))?;
    let startup_frames = search_harness::prepare_replay_start(&mut machine, &loaded.replay)
        .map_err(|error| format!("Replay start failed: {error}"))?;
    let inputs = &loaded.replay.inputs[startup_frames..];
    // Movies from different tools disagree about the frames before the first
    // input, so a reference can be a few frames out and desync into a death
    // that looks like a bad run rather than a bad alignment. Find the shift.
    //
    // Only for foreign movies. This repository's own replay container records
    // the exact frame alignment it was produced at, so probing it can only do
    // harm: the probe scores a few candidate shifts over the opening and picks
    // the best-looking one, and on a short or early route a wrong shift can
    // score well. A negative shift prepends idle frames, which desyncs
    // everything after it — so the tool used to check whether a route
    // reproduces was itself corrupting the route, and reported our own saved
    // routes as broken.
    let native = loaded.format == search_harness::movie::MovieFormat::NesReplay;
    let alignment = if native {
        Smb1MovieAlignment::none()
    } else {
        map.align_movie(
            &machine,
            inputs,
            MOVIE_ALIGN_PROBE_FRAMES,
            MOVIE_ALIGN_MAX_SHIFT,
            SMB1_INSTRUCTION_LIMIT_PER_FRAME,
            frame_driver,
        )
    };
    if alignment.shift != 0 {
        eprintln!(
            "note: {} needs a {:+} frame shift to sync; applying it",
            movie_path, alignment.shift
        );
    }
    // A movie that desyncs partway through is still a valid reference for the
    // ground it covered before it broke; `--trace-frames` keeps that boundary
    // in the command that produced the artifact rather than in an edit to it.
    let aligned = alignment.apply(inputs);
    let traced = match option_value(args, "--trace-frames") {
        Some(value) => {
            let limit = value
                .parse::<usize>()
                .map_err(|error| format!("--trace-frames {value} is not a frame count: {error}"))?;
            &aligned[..limit.min(aligned.len())]
        }
        None => &aligned[..],
    };
    Ok(map.trace_inputs_sampled(
        &mut machine,
        traced,
        SMB1_INSTRUCTION_LIMIT_PER_FRAME,
        frame_driver,
        Some(ROUTE_CURVE_STRIDE),
    ))
}

fn parse_route_query(query: &str) -> Result<(u8, u8, u8, u32), String> {
    let parts = query.split(':').collect::<Vec<_>>();
    let [world, area, pointer, world_x] = parts.as_slice() else {
        return Err(format!(
            "--at expects <world>:<area>:<areaptr-hex>:<world-x>, found {query}"
        ));
    };
    let world = world
        .parse::<u8>()
        .map_err(|error| format!("invalid world: {error}"))?;
    let area = area
        .parse::<u8>()
        .map_err(|error| format!("invalid area number: {error}"))?;
    let pointer = u8::from_str_radix(pointer.trim_start_matches("0x"), 16)
        .map_err(|error| format!("invalid area pointer: {error}"))?;
    let world_x = world_x
        .parse::<u32>()
        .map_err(|error| format!("invalid world X: {error}"))?;
    Ok((world, area, pointer, world_x))
}

/// Search for a complete route through SMB1 from a clean power-on.
/// Report everything the run saw that the cartridge does not explain.
fn report_anomalies(report: &search_harness::smb1_pathfind::Smb1PathfindReport) {
    report_death_warps(report);
    report_unexpected_transitions(report);
}

/// Say loudly when a death advanced the game instead of restarting the area.
///
/// The search discards every death by design — it rolls the plan back, bans
/// the opening and remembers the place as a hazard to avoid — so a real
/// death-adjacent forward transition would leave no trace at all. This is the
/// trace, and it is a line of its own rather than a field in a report nobody
/// reads.
/// Write an anomaly's route to disk the moment it is found.
///
/// Not when the run ends: the search process is the only thing holding these
/// inputs — the rollback that follows deletes them from its own route — and
/// these runs get killed. Waiting until the end means a crash takes the one
/// thing that made the anomaly reproducible with it.
///
/// Named by the run as well as the frame so a second run cannot overwrite the
/// first one's evidence, and refused rather than overwritten if something
/// already holds the name.
fn write_anomaly_route(
    path: &str,
    route: Vec<nes_core::FrameInput>,
    description: &str,
    rom_sha256: [u8; 32],
    cartridge: &nes_cartridge::Cartridge,
) -> Result<(), String> {
    if std::path::Path::new(path).exists() {
        return Err(format!(
            "{path} already exists; refusing to overwrite a {description} route"
        ));
    }
    let mut replay = replay_for_inputs_with_mode(
        rom_sha256,
        route,
        format!("search-harness pathfind-smb1 {description}"),
        LegalityMode::PHYSICAL_CONTROLLER,
    );
    replay.header.bind_cartridge(cartridge);
    write_optional_replay(Some(path), &replay)
        .map_err(|error| format!("could not write the {description} route to {path}: {error}"))
}

/// Write one anomaly's route out, in the middle of the run that found it.
///
/// Called the moment the search records an anomaly, not from the report when
/// the run ends: the rollback that follows deletes these inputs from the run's
/// own route, and a run that is killed — these get killed — would otherwise
/// take the only copy with it.
///
/// A failure ends the run. Carrying on having failed to persist the one thing
/// that makes the anomaly reproducible loses it silently, which is the failure
/// the recording exists to prevent.
fn keep_anomaly_route(
    anomaly: search_harness::smb1_pathfind::Smb1Anomaly<'_>,
    run_id: u64,
    kept: &mut (usize, usize),
    rom_sha256: [u8; 32],
    cartridge: &nes_cartridge::Cartridge,
) -> Result<(), search_harness::HarnessError> {
    use search_harness::smb1_pathfind::Smb1Anomaly;
    let (kind, description, frame, route, index) = match anomaly {
        Smb1Anomaly::DeathWarp(warp) => {
            kept.0 += 1;
            (
                "death-warp",
                "death warp",
                warp.frame,
                warp.route.clone(),
                kept.0 - 1,
            )
        }
        Smb1Anomaly::WrongWarp(warp) => {
            kept.1 += 1;
            (
                "wrong-warp",
                "wrong warp",
                warp.frame,
                warp.route.clone(),
                kept.1 - 1,
            )
        }
    };
    let path = anomaly_route_path(kind, run_id, frame, index);
    write_anomaly_route(&path, route, description, rom_sha256, cartridge)
        .map_err(search_harness::HarnessError::Evidence)
}

/// The name an anomaly's route is written under.
fn anomaly_route_path(kind: &str, run_id: u64, frame: usize, index: usize) -> String {
    format!("smb1-{kind}-{run_id:06x}-{frame}-{index}.nesreplay")
}

fn report_death_warps(report: &search_harness::smb1_pathfind::Smb1PathfindReport) {
    if report.death_warps.is_empty() {
        return;
    }
    println!(
        "ANOMALY: {} death(s) advanced the game rather than restarting the area. That is what a \
         death warp looks like; check it before dismissing it.",
        report.death_warps.len()
    );
    for (index, warp) in report.death_warps.iter().enumerate() {
        println!(
            "  frame {} world {} area {} -> world {} area {} ({} frames after the death)",
            warp.frame, warp.from.0, warp.from.1, warp.to.0, warp.to.1, warp.frames_after_death
        );
        println!(
            "    route written to {} — keep it",
            anomaly_route_path("death-warp", report.run_id, warp.frame, index)
        );
    }
}

/// Say loudly when the route took a transition the cartridge does not describe.
///
/// SMB1 arms a pipe's destination from the enemy stream as the level scrolls,
/// so a pipe entered at an unusual scroll position can land somewhere the
/// designer never intended — the mechanism behind the FDS minus world, and the
/// same one 4-2's warp-room shortcut uses deliberately. The route map decodes
/// every legal exit from the ROM, so a destination it does not list for the
/// area just left is exactly that.
fn report_unexpected_transitions(report: &search_harness::smb1_pathfind::Smb1PathfindReport) {
    if report.unexpected_transitions.is_empty() {
        return;
    }
    println!(
        "ANOMALY: {} transition(s) the cartridge's own tables do not describe. That is what a \
         wrong pipe warp looks like; check it before dismissing it.",
        report.unexpected_transitions.len()
    );
    for (index, warp) in report.unexpected_transitions.iter().enumerate() {
        let expected = warp
            .expected
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  frame {}: {} -> {} (the map lists: {})",
            warp.frame,
            warp.from,
            warp.to,
            if expected.is_empty() {
                "no exits at all".to_string()
            } else {
                expected
            }
        );
        println!(
            "    route written to {} — keep it",
            anomaly_route_path("wrong-warp", report.run_id, warp.frame, index)
        );
    }
}

/// Print the final pathfinder result and return its process exit code.
fn finish_pathfind_command(
    report: &search_harness::smb1_pathfind::Smb1PathfindReport,
    output: Option<&str>,
    watch: bool,
) -> ExitCode {
    if watch {
        println!();
    }
    println!(
        "outcome={} frames={} simulated_frames={} contexts={} deaths={} backtracks={} continues={} final_context={} final_x_to_game_end={} output={}",
        report.outcome,
        report.frames,
        report.simulated_frames,
        report.milestones.len(),
        report.deaths,
        report.backtracks,
        report.continues,
        report
            .final_context
            .map_or_else(|| "none".to_string(), |context| context.to_string()),
        report
            .final_x_to_game_end
            .map_or_else(|| "none".to_string(), |value| value.to_string()),
        output.unwrap_or("(none)"),
    );
    report_anomalies(report);
    if report.outcome == Smb1PathfindOutcome::FinalVictory {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn pathfind_smb1_command(args: &[String]) -> ExitCode {
    if args.len() < 3 {
        eprintln!(
            "Usage: search-harness pathfind-smb1 <rom> [--beam N] [--horizon N] [--commit N] [--hold N] [--max-frames N] [--transition-cost N] [--backtrack-budget N] [--retry-attempts N] [--attempt-jitter-px N] [--stall-rounds N] [--viability-probe-frames N] [--run-up-backoff-frames N] [--continue-budget N] [--watch] [--film live.html] [--checkpoint route.nesreplay] [--reference-pace pace.json] [--resume route.nesreplay [--resume-frames N] [--resume-allow-impossible-inputs]] [--frame-phase exact|after-boundary:<scanline>:<dot>] (default: after-boundary:20:0) [--headless-video] [--quiet] [--json report.json] [--output route.nesreplay]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
    let cartridge = match nes_cartridge::Cartridge::from_bytes(&rom_bytes) {
        Ok(cartridge) => cartridge,
        Err(error) => return report_error(&format!("ROM parse failed: {error}")),
    };
    let transition_cost = match option_value(args, "--transition-cost") {
        Some(value) => match value.parse::<u32>() {
            Ok(value) => value,
            Err(error) => return report_error(&format!("--transition-cost is invalid: {error}")),
        },
        // Zero, not SMB1_DEFAULT_TRANSITION_COST: a priced transition is not
        // a consistent potential and a gradient-following search exploits the
        // discontinuity by taking every pipe it can reach.
        None => 0,
    };
    let map = match Smb1RouteMap::from_cartridge_with_transition_cost(&cartridge, transition_cost) {
        Ok(map) => map,
        Err(error) => return report_error(&format!("SMB1 route map failed: {error}")),
    };
    let mut config = match pathfind_config(args) {
        Ok(config) => config,
        Err(error) => return report_error(&error),
    };
    set_headless_video(args.iter().any(|argument| argument == "--headless-video"));
    let machine = match load_machine_for_cli(&args[2]) {
        Ok(machine) => machine,
        Err(error) => return report_error(&format!("ROM load failed: {error}")),
    };
    let start_machine = machine.clone();
    let quiet = args.iter().any(|argument| argument == "--quiet");
    let (prefix, resume_startup_frames) = match resume_prefix(args, &rom_bytes) {
        Ok(resumed) => resumed,
        Err(error) => return report_error(&error),
    };
    config.resume_startup_frames = resume_startup_frames;
    let film = option_value(args, "--film");
    let checkpoint = option_value(args, "--checkpoint").or_else(|| replay_output_arg(args));
    let watch = args.iter().any(|argument| argument == "--watch");
    // Death warps and wrong warps kept so far, which is what numbers their
    // files apart within one run.
    let mut kept = (0_usize, 0_usize);
    let run = match search_harness::smb1_pathfind::pathfind_smb1_from(
        machine,
        &prefix,
        &map,
        &config,
        |milestone| print_pathfind_progress(milestone, quiet),
        |report| {
            show_pathfind_snapshot(report, film.as_deref(), watch);
            save_pathfind_progress(checkpoint.as_deref(), rom_sha256, report);
        },
        |run_id, anomaly| {
            keep_anomaly_route(
                anomaly,
                run_id,
                &mut kept,
                rom_sha256,
                &start_machine.cartridge,
            )
        },
    ) {
        Ok(run) => run,
        Err(error) => return report_error(&format!("SMB1 pathfind failed: {error}")),
    };
    // The prefix's legality, not an assumption. A route resumed from a movie
    // that holds left and right together is not physical-controller-legal, and
    // labelling it as though it were would put a claim in the file that the
    // file does not support.
    let mut replay = replay_for_inputs_with_mode(
        rom_sha256,
        run.inputs.clone(),
        "search-harness pathfind-smb1".to_string(),
        resume_legality(args),
    );
    replay.header.bind_cartridge(&start_machine.cartridge);
    let output = replay_output_arg(args);
    if let Err(error) = write_optional_replay(output.as_deref(), &replay) {
        return report_error(&format!("Route replay write failed: {error}"));
    }
    if let Some(error) = write_pathfind_outputs(args, film.as_deref(), &run.report) {
        return report_error(&error);
    }
    finish_pathfind_command(&run.report, output.as_deref(), watch)
}

/// Show one live snapshot of a run in whichever views were asked for.
///
/// Neither view may interrupt the search, so a failed write is dropped: a
/// picture of the run is not part of the run.
fn show_pathfind_snapshot(
    report: &search_harness::smb1_pathfind::Smb1PathfindReport,
    film: Option<&str>,
    watch: bool,
) {
    if let Some(path) = film {
        write_film(path, report);
    }
    if watch {
        print!("\r{}", search_harness::smb1_pathfind::render_status(report));
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }
}

/// SMB1's maximum running speed, in sixteenths of a pixel per frame.
///
/// `Player_X_Speed` tops out at `$28` and the position advances by a
/// sixteenth of it each frame, so two and a half pixels a frame is the fastest
/// the game moves anyone. It is the speed of light for a route: no legal input
/// covers ground faster, so distance divided by it is the fewest frames the
/// geometry can be crossed in.
const SMB1_MAX_RUN_SPEED_SIXTEENTHS: u32 = 0x28;

/// Frames one alignment candidate is judged over.
///
/// Long enough to clear the first course, which is where a wrong shift shows
/// itself, and short enough that trying every candidate costs a fraction of
/// one playthrough.
const MOVIE_ALIGN_PROBE_FRAMES: usize = 3_000;
/// Largest shift, in either direction, that is tried.
const MOVIE_ALIGN_MAX_SHIFT: usize = 4;

/// One course as a route crossed it.
#[derive(Debug, Clone, Serialize)]
struct Smb1PaceLeg {
    /// Area context, as the route map prints it.
    area: String,
    /// Frame the route entered it.
    entered: usize,
    /// Frames the route spent in it.
    frames: usize,
    /// World-X pixels of goal distance the route removed while in it.
    gained: u32,
    /// Fewest frames that ground could be crossed in at full running speed.
    floor_frames: usize,
    /// Frames the reference spent in the same area, when it went there.
    reference_frames: Option<usize>,
    /// World-X pixels still between the route and the 8-4 axe on entry.
    ///
    /// Comparing two routes area by area breaks as soon as they take
    /// different areas: a run that drops into 1-1's underground section is
    /// measured on a third of the course while a run that stays above ground
    /// is measured on all of it, and the ratio between them means nothing.
    /// This column is route-independent, so a reference can instead be asked
    /// the only question that survives divergence: at what frame did it have
    /// this much of the game left?
    distance_remaining: Option<u32>,
}

/// How a route paces itself against the floor and against a reference.
#[derive(Debug, Clone, Serialize)]
struct Smb1PaceReport {
    /// Stable schema identifier.
    schema: &'static str,
    /// Schema revision.
    schema_version: u32,
    /// Frames the route took in total.
    frames: usize,
    /// Frames the route spent inside mapped areas.
    measured_frames: usize,
    /// Fewest frames that ground could have been crossed in.
    floor_frames: usize,
    /// Measured frames divided by the floor, as a percentage.
    percent_of_floor: u32,
    /// Reference movie, when one was supplied.
    reference: Option<String>,
    /// Frames the reference spent in the areas both visited.
    reference_shared_frames: Option<usize>,
    /// Frames this route spent in those same areas.
    shared_frames: Option<usize>,
    /// One row per area the route entered.
    legs: Vec<Smb1PaceLeg>,
    /// Progress sampled at a fixed stride, so this route can be drawn as a
    /// ghost behind another one.
    curve: Vec<search_harness::smb1_route::Smb1RouteCurvePoint>,
    /// Boundary on how this report may be read.
    evidence_boundary: &'static str,
}

/// Compare a route's pace against the geometric floor and any reference.
fn smb1_pace_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!(
            "Usage: search-harness smb1-pace <rom> <route.nesreplay> [--reference <movie>] [--trace-frames <n>] [--json report.json] [--allow-impossible-inputs]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let cartridge = match nes_cartridge::Cartridge::from_bytes(&rom_bytes) {
        Ok(cartridge) => cartridge,
        Err(error) => return report_error(&format!("ROM parse failed: {error}")),
    };
    let map = match Smb1RouteMap::from_cartridge(&cartridge) {
        Ok(map) => map,
        Err(error) => return report_error(&format!("SMB1 route map failed: {error}")),
    };
    let route = match trace_route_map(&map, &args[2], &rom_bytes, &args[3], args) {
        Ok(trace) => trace,
        Err(error) => return report_error(&error),
    };
    let reference_path = option_value(args, "--reference");
    let reference = match &reference_path {
        Some(path) => match trace_route_map(&map, &args[2], &rom_bytes, path, args) {
            Ok(trace) => Some(trace),
            Err(error) => return report_error(&error),
        },
        None => None,
    };
    let report = build_pace_report(&route, reference.as_ref(), reference_path);
    println!(
        "{:<12} {:>8} {:>8} {:>8} {:>10} {:>10}",
        "area", "entered", "frames", "gained", "floor", "reference"
    );
    for leg in &report.legs {
        println!(
            "{:<12} {:>8} {:>8} {:>8} {:>10} {:>10}",
            leg.area,
            leg.entered,
            leg.frames,
            leg.gained,
            leg.floor_frames,
            leg.reference_frames
                .map_or_else(|| "-".to_string(), |frames| frames.to_string()),
        );
    }
    println!(
        "route {} frames; {} in mapped areas against a floor of {} ({}% of the fastest the geometry allows)",
        report.frames, report.measured_frames, report.floor_frames, report.percent_of_floor
    );
    if let (Some(shared), Some(theirs)) = (report.shared_frames, report.reference_shared_frames) {
        println!(
            "areas both visited: this route {shared} frames, reference {theirs} ({}% of the reference's pace)",
            theirs.saturating_mul(100).checked_div(shared.max(1)).unwrap_or(0)
        );
    }
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("SMB1 pace report write failed: {error}"));
        }
    }
    ExitCode::SUCCESS
}

/// Turn one or two traces into a pace comparison.
fn build_pace_report(
    route: &search_harness::smb1_route::Smb1RouteTraceReport,
    reference: Option<&search_harness::smb1_route::Smb1RouteTraceReport>,
    reference_path: Option<String>,
) -> Smb1PaceReport {
    let mut legs = Vec::new();
    for (index, sample) in route.samples.iter().enumerate() {
        let next = route.samples.get(index + 1);
        let frames = next.map_or(route.frames, |next| next.frame) - sample.frame;
        let gained = match (sample.x_to_game_end, next.and_then(|n| n.x_to_game_end)) {
            (Some(from), Some(to)) => from.saturating_sub(to),
            _ => 0,
        };
        let area = sample.context.to_string();
        legs.push(Smb1PaceLeg {
            reference_frames: reference.and_then(|reference| leg_frames(reference, &area)),
            area,
            entered: sample.frame,
            frames,
            gained,
            distance_remaining: sample.x_to_game_end,
            // Sixteenths, so the division is exact rather than rounded twice.
            floor_frames: (gained.saturating_mul(16) / SMB1_MAX_RUN_SPEED_SIXTEENTHS) as usize,
        });
    }
    let measured_frames = legs.iter().map(|leg| leg.frames).sum();
    let floor_frames: usize = legs.iter().map(|leg| leg.floor_frames).sum();
    let shared: Vec<&Smb1PaceLeg> = legs
        .iter()
        .filter(|leg| leg.reference_frames.is_some())
        .collect();
    Smb1PaceReport {
        schema: "nes-smb1-route-pace",
        schema_version: 1,
        frames: route.frames,
        measured_frames,
        floor_frames,
        percent_of_floor: u32::try_from(
            measured_frames
                .saturating_mul(100)
                .checked_div(floor_frames.max(1))
                .unwrap_or(0),
        )
        .unwrap_or(u32::MAX),
        reference: reference_path,
        reference_shared_frames: (!shared.is_empty())
            .then(|| shared.iter().filter_map(|leg| leg.reference_frames).sum()),
        shared_frames: (!shared.is_empty()).then(|| shared.iter().map(|leg| leg.frames).sum()),
        legs,
        curve: route.curve.clone(),
        evidence_boundary:
            "the floor is the ground a route covered divided by SMB1's top running speed, so it \
             ignores every frame spent jumping, waiting, entering a pipe or watching a flagpole, \
             and no route can reach it. A reference is compared only on areas both routes entered; \
             a warp reference skips most of the game and its total is not comparable to a warpless \
             route's.",
    }
}

/// Frames a traced route spent in one named area.
fn leg_frames(
    trace: &search_harness::smb1_route::Smb1RouteTraceReport,
    area: &str,
) -> Option<usize> {
    let index = trace
        .samples
        .iter()
        .position(|sample| sample.context.to_string() == area)?;
    let sample = trace.samples.get(index)?;
    let next = trace.samples.get(index + 1);
    Some(next.map_or(trace.frames, |next| next.frame) - sample.frame)
}

/// Run the named search scenarios and report cost and capability.
fn smb1_scenarios_command(args: &[String]) -> ExitCode {
    if args.len() < 4 {
        eprintln!(
            "Usage: search-harness smb1-scenarios <rom> <scenarios.json> [--only NAME] [--beam N] [--horizon N] [--commit N] [--hold N] [--json report.json]"
        );
        return ExitCode::FAILURE;
    }
    let rom_bytes = match read_file(&args[2], "ROM") {
        Ok(bytes) => bytes,
        Err(error) => return report_error(&error),
    };
    let cartridge = match nes_cartridge::Cartridge::from_bytes(&rom_bytes) {
        Ok(cartridge) => cartridge,
        Err(error) => return report_error(&format!("ROM parse failed: {error}")),
    };
    let map = match Smb1RouteMap::from_cartridge(&cartridge) {
        Ok(map) => map,
        Err(error) => return report_error(&format!("SMB1 route map failed: {error}")),
    };
    let config = match pathfind_config(args) {
        Ok(config) => config,
        Err(error) => return report_error(&error),
    };
    let manifest_path = std::path::PathBuf::from(&args[3]);
    let manifest = match read_file(&args[3], "scenario manifest").and_then(|bytes| {
        serde_json::from_slice::<search_harness::smb1_scenario::Smb1ScenarioManifest>(&bytes)
            .map_err(|error| format!("scenario manifest is invalid: {error}"))
    }) {
        Ok(manifest) => manifest,
        Err(error) => return report_error(&error),
    };
    let only = option_value(args, "--only");
    set_headless_video(true);

    let started = std::time::Instant::now();
    let mut results = Vec::new();
    for scenario in &manifest.scenarios {
        if only.as_ref().is_some_and(|only| &scenario.name != only) {
            continue;
        }
        let prefix = match scenario_prefix(scenario, &manifest_path, &rom_bytes) {
            Ok(prefix) => prefix,
            Err(error) => return report_error(&error),
        };
        let machine = match load_machine_for_cli(&args[2]) {
            Ok(machine) => machine,
            Err(error) => return report_error(&format!("ROM load failed: {error}")),
        };
        match search_harness::smb1_scenario::run_scenario(scenario, machine, &prefix, &map, &config)
        {
            Ok(result) => {
                println!(
                    "{} {:<20} committed {:>5}  simulated {:>10}  per-frame {:>6}  {:>6}ms  {} {}",
                    if result.passed { "PASS" } else { "FAIL" },
                    result.name,
                    result.committed_frames,
                    result.simulated_frames,
                    result.frames_per_committed,
                    result.elapsed_ms,
                    result.final_area,
                    result.outcome,
                );
                let _ = std::io::Write::flush(&mut std::io::stdout());
                results.push(result);
            }
            Err(error) => return report_error(&format!("scenario failed: {error}")),
        }
    }
    let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let report = search_harness::smb1_scenario::scenario_report(results, elapsed);
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, &report) {
            return report_error(&format!("scenario report write failed: {error}"));
        }
    }
    println!(
        "{}/{} passed, {} frames simulated, {}ms",
        report.passed, report.total, report.simulated_frames, report.elapsed_ms
    );
    if report.passed == report.total {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Load the route prefix a scenario resumes from, relative to its manifest.
fn scenario_prefix(
    scenario: &search_harness::smb1_scenario::Smb1Scenario,
    manifest_path: &std::path::Path,
    rom_bytes: &[u8],
) -> Result<Vec<FrameInput>, String> {
    let Some(prefix) = &scenario.prefix else {
        return Ok(Vec::new());
    };
    let path = manifest_path
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join(prefix);
    let loaded = load_movie_file(&path, rom_bytes, LegalityMode::PHYSICAL_CONTROLLER)
        .map_err(|error| format!("scenario prefix {} failed to load: {error}", path.display()))?;
    Ok(loaded.replay.inputs)
}

/// Save the route committed so far, so a crash costs one snapshot at most.
///
/// A whole-game run is hours of work held only in one process. This writes the
/// same replay the run would emit at the end, beside the target and renamed
/// into place so a crash mid-write cannot leave a torn file. Feeding it back
/// to `--resume` continues from where it stopped.
fn save_pathfind_progress(
    path: Option<&str>,
    rom_sha256: [u8; 32],
    report: &search_harness::smb1_pathfind::Smb1PathfindReport,
) {
    let Some(path) = path else {
        return;
    };
    if report.route.is_empty() {
        return;
    }
    let replay = replay_for_inputs_with_mode(
        rom_sha256,
        report.route.clone(),
        "search-harness pathfind-smb1".to_string(),
        LegalityMode::PHYSICAL_CONTROLLER,
    );
    let staged = format!("{path}.writing");
    if fs::write(&staged, replay.encode()).is_ok() {
        let _ = fs::rename(&staged, path);
    }
}

/// Replace the film in one step so a reload cannot catch a half-written page.
fn write_film(path: &str, report: &search_harness::smb1_pathfind::Smb1PathfindReport) {
    replace_file(
        path,
        search_harness::smb1_pathfind::render_film(report).as_bytes(),
    );
}

/// Put bytes at a path in one step, so no reader sees a partial file.
fn replace_file(path: &str, bytes: &[u8]) {
    let staged = format!("{path}.writing");
    if fs::write(&staged, bytes).is_ok() {
        let _ = fs::rename(&staged, path);
    }
}

/// Write a finished run's film and report, returning the first failure.
fn write_pathfind_outputs(
    args: &[String],
    film: Option<&str>,
    report: &search_harness::smb1_pathfind::Smb1PathfindReport,
) -> Option<String> {
    if let Some(path) = film {
        write_film(path, report);
    }
    if let Some(path) = option_value(args, "--json") {
        if let Err(error) = write_json(&path, report) {
            return Some(format!("SMB1 pathfind report write failed: {error}"));
        }
    }
    None
}

/// Report one pathfinder progress line as it happens.
fn print_pathfind_progress(
    milestone: &search_harness::smb1_pathfind::Smb1PathfindMilestone,
    quiet: bool,
) {
    if quiet {
        return;
    }
    println!(
        "{} frame={:6} context={} x_to_level_end={} x_to_game_end={} deaths={} backtracks={}",
        if milestone.first_entry {
            "enter"
        } else {
            "  ..."
        },
        milestone.frame,
        milestone.context,
        milestone
            .x_to_level_end
            .map_or_else(|| "none".to_string(), |value| value.to_string()),
        milestone
            .x_to_game_end
            .map_or_else(|| "none".to_string(), |value| value.to_string()),
        milestone.deaths,
        milestone.backtracks,
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
}

/// The legality a resumed prefix is loaded under.
///
/// Physical-controller unless the caller explicitly asks otherwise. The escape
/// hatch exists because a reference movie is the only way to place the search
/// deep in the game — the search's own routes reach world 3, and a warp route
/// skips 5, 6 and 7 — and a TAS holds left and right together in a few hundred
/// of its seventy thousand frames. Without it those worlds cannot be measured
/// at all.
///
/// A run that uses it does not produce a physical-controller-legal route, and
/// says so: the emitted replay carries the same permissive mode rather than
/// claiming a legality its prefix does not have.
fn resume_legality(args: &[String]) -> LegalityMode {
    if args
        .iter()
        .any(|argument| argument == "--resume-allow-impossible-inputs")
    {
        LegalityMode::Permissive
    } else {
        LegalityMode::PHYSICAL_CONTROLLER
    }
}

/// Load the already-solved route a run should continue from, if any.
fn resume_prefix(args: &[String], rom_bytes: &[u8]) -> Result<(Vec<FrameInput>, usize), String> {
    let Some(path) = option_value(args, "--resume") else {
        return Ok((Vec::new(), 0));
    };
    let loaded = load_movie_file(
        std::path::Path::new(&path),
        rom_bytes,
        resume_legality(args),
    )
    .map_err(|error| format!("Resume route load failed: {error}"))?;
    let limit = match option_value(args, "--resume-frames") {
        Some(value) => value
            .parse::<usize>()
            .map_err(|error| format!("--resume-frames is invalid: {error}"))?
            .min(loaded.replay.inputs.len()),
        None => loaded.replay.inputs.len(),
    };
    // The startup contract travels with the prefix. A movie converted from
    // FCEUX holds the CPU in reset for its leading frames; replaying those as
    // ordinary input shifts the whole route and quietly makes it a different
    // playthrough. Zero for a route this search emitted.
    Ok((
        loaded.replay.inputs[..limit].to_vec(),
        usize::from(loaded.replay.header.startup_frame_count),
    ))
}

/// Apply the options that decide what the search does when it is stuck.
///
/// A family, and split out for the same reason as the terrain options: each
/// one turns a recovery on or off, and each takes zero to mean "restore the
/// search that shipped before it".
fn apply_recovery_options(args: &[String], config: &mut Smb1PathfindConfig) -> Result<(), String> {
    if let Some(value) = option_value(args, "--viability-probe-frames") {
        // Zero is meaningful: it disables the probe and restores the search.
        config.viability_probe_frames = value
            .parse::<usize>()
            .map_err(|error| format!("--viability-probe-frames is invalid: {error}"))?;
    }
    // On for a real run, off in the library's own default so that building a
    // default configuration cannot change what an existing caller does. This
    // is the configuration every run-up measurement was taken with, and it
    // covers both commands that search: this one and the scenario suite.
    config.run_up_backoff_frames = search_harness::smb1_pathfind::RUN_UP_BACKOFF_FRAMES;
    if let Some(value) = option_value(args, "--run-up-backoff-frames") {
        // Zero is meaningful: it disables the run-up solver and restores the
        // search exactly.
        config.run_up_backoff_frames = value
            .parse::<usize>()
            .map_err(|error| format!("--run-up-backoff-frames is invalid: {error}"))?;
    }
    Ok(())
}

/// Apply the terrain-derived scoring options.
///
/// Split out because they are a family: every one of them reads the collision
/// buffer to say something the goal distance cannot, and every one of them
/// defaults to off because it was measured and did not earn its place.
fn apply_terrain_options(args: &[String], config: &mut Smb1PathfindConfig) -> Result<(), String> {
    if let Some(value) = option_value(args, "--cheap-beam-divisor") {
        config.cheap_beam_divisor = parse_positive(&value, "--cheap-beam-divisor")?;
    }
    if let Some(value) = option_value(args, "--cheap-horizon-divisor") {
        config.cheap_horizon_divisor = parse_positive(&value, "--cheap-horizon-divisor")?;
    }
    if args.iter().any(|argument| argument == "--skip-middle-rung") {
        config.skip_middle_rung = true;
    }
    if let Some(value) = option_value(args, "--waypoint") {
        config.waypoint_px = value
            .parse::<u32>()
            .map_err(|error| format!("--waypoint {value} is not a pixel count: {error}"))?;
    }
    if let Some(value) = option_value(args, "--propose") {
        config.propose_px = value
            .parse::<u32>()
            .map_err(|error| format!("--propose {value} is not a pixel count: {error}"))?;
    }
    if let Some(value) = option_value(args, "--gap-lookahead") {
        config.gap_lookahead_px = value
            .parse::<u32>()
            .map_err(|error| format!("--gap-lookahead {value} is not a pixel count: {error}"))?;
    }
    if let Some(value) = option_value(args, "--shallow-on-safe") {
        config.shallow_on_safe_px = value
            .parse::<u32>()
            .map_err(|error| format!("--shallow-on-safe {value} is not a pixel count: {error}"))?;
    }
    if let Some(value) = option_value(args, "--free-run") {
        config.free_run_px = value
            .parse::<u32>()
            .map_err(|error| format!("--free-run {value} is not a pixel count: {error}"))?;
    }
    Ok(())
}

fn pathfind_config(args: &[String]) -> Result<Smb1PathfindConfig, String> {
    let mut config = Smb1PathfindConfig {
        frame_driver: parse_smb1_frame_driver(args)?,
        ..Smb1PathfindConfig::default()
    };
    if let Some(value) = option_value(args, "--beam") {
        config.beam_width = parse_positive(&value, "--beam")?;
    }
    if let Some(value) = option_value(args, "--horizon") {
        config.horizon = parse_positive(&value, "--horizon")?;
    }
    if let Some(value) = option_value(args, "--commit") {
        config.commit = parse_positive(&value, "--commit")?;
    }
    if let Some(value) = option_value(args, "--hold") {
        config.hold_frames = parse_positive(&value, "--hold")?;
    }
    if let Some(value) = option_value(args, "--max-frames") {
        config.max_frames = parse_positive(&value, "--max-frames")?;
    }
    if args
        .iter()
        .any(|argument| argument == "--settle-early-exit")
    {
        config.settle_early_exit = true;
    }
    apply_terrain_options(args, &mut config)?;
    if let Some(value) = option_value(args, "--beam-share") {
        config.beam_share_per_opening = parse_positive(&value, "--beam-share")?;
    }
    if args.iter().any(|argument| argument == "--lean-palette") {
        config.palette = search_harness::smb1_pathfind::lean_palette();
    }
    if let Some(value) = option_value(args, "--deadline-seconds") {
        config.deadline_seconds = value.parse::<u64>().map_err(|error| {
            format!("--deadline-seconds {value} is not a count of seconds: {error}")
        })?;
    }
    if args
        .iter()
        .any(|argument| argument == "--no-carry-through-transitions")
    {
        config.carry_through_transitions = false;
    }
    if let Some(value) = option_value(args, "--settle-frames") {
        config.settle_frames = value
            .parse::<usize>()
            .map_err(|error| format!("--settle-frames {value} is not a count: {error}"))?;
    }
    if let Some(value) = option_value(args, "--progress-epsilon") {
        config.progress_epsilon_px = value
            .parse::<u32>()
            .map_err(|error| format!("--progress-epsilon {value} is not a count: {error}"))?;
    }
    if let Some(value) = option_value(args, "--rewind-backoff-frames") {
        // Zero is meaningful here — it selects the older doubling schedule —
        // so this cannot go through `parse_positive`.
        config.rewind_backoff_frames = value
            .parse::<usize>()
            .map_err(|error| format!("--rewind-backoff-frames {value} is not a count: {error}"))?;
    }
    if let Some(path) = option_value(args, "--reference-pace") {
        let (frames, curve, ghosts) = load_reference_pace(&path)?;
        config.reference_frames = frames;
        config.reference_curve = curve;
        config.reference_ghosts = ghosts;
    }
    if let Some(value) = option_value(args, "--continue-budget") {
        config.continue_budget = value
            .parse::<usize>()
            .map_err(|error| format!("--continue-budget is invalid: {error}"))?;
    }
    if let Some(value) = option_value(args, "--backtrack-budget") {
        config.backtrack_budget = value
            .parse::<usize>()
            .map_err(|error| format!("--backtrack-budget is invalid: {error}"))?;
    }
    if let Some(value) = option_value(args, "--retry-attempts") {
        // Retries per route-map area, which is finer than a course: 1-2 is
        // three areas. Zero is meaningful — it restores the behaviour where
        // exhausting the recovery machinery ended the run.
        config.retry_attempts = value
            .parse::<usize>()
            .map_err(|error| format!("--retry-attempts is invalid: {error}"))?;
    }
    if let Some(value) = option_value(args, "--stall-rounds") {
        config.stall_rounds = parse_positive(&value, "--stall-rounds")?;
    }
    apply_recovery_options(args, &mut config)?;
    if let Some(value) = option_value(args, "--attempt-jitter-px") {
        config.attempt_jitter_px = value
            .parse::<u32>()
            .map_err(|error| format!("--attempt-jitter-px is invalid: {error}"))?;
    }
    if config.commit > config.horizon {
        return Err(format!(
            "--commit {} exceeds --horizon {}; a plan cannot commit more than it planned",
            config.commit, config.horizon
        ));
    }
    Ok(config)
}

/// Load a reference route's per-area frame costs from a pace report.
///
/// Tracing a whole reference playthrough takes a hundred seconds, which is
/// more than most runs should spend before their first plan, so it is done
/// once by `smb1-pace` and the table is what runs consume.
type ReferencePace = (
    std::collections::BTreeMap<String, usize>,
    Vec<(usize, u32)>,
    std::collections::BTreeMap<String, Vec<(usize, u32)>>,
);

/// One unbroken stay in a single area: which area, the frame it began, and
/// the course distance remaining at each sample since.
type AreaVisit<'a> = (&'a str, usize, Vec<(usize, u32)>);

/// Read a `smb1-pace` artifact into its per-area times and its progress curve.
fn load_reference_pace(path: &str) -> Result<ReferencePace, String> {
    #[derive(Deserialize)]
    struct Leg {
        area: String,
        entered: usize,
        frames: usize,
        #[serde(default)]
        distance_remaining: Option<u32>,
    }
    #[derive(Deserialize)]
    struct Point {
        frame: usize,
        area: String,
        x_to_level_end: Option<u32>,
    }
    #[derive(Deserialize)]
    struct Pace {
        legs: Vec<Leg>,
        #[serde(default)]
        curve: Vec<Point>,
    }
    let bytes = read_file(path, "reference pace")?;
    let pace: Pace = serde_json::from_slice(&bytes)
        .map_err(|error| format!("reference pace {path} is invalid: {error}"))?;
    let progress = pace
        .legs
        .iter()
        .filter_map(|leg| leg.distance_remaining.map(|left| (leg.entered, left)))
        .collect();
    // Ghosts are grouped by visit, not by area. A route can enter the same
    // area twice — the reference drops into 1-1's coin room and comes back out
    // above ground — and keying on the area alone splices both visits into one
    // curve offset from the first entry. That reads as a single implausibly
    // fast run, fast enough to beat the geometric floor, which is how the
    // mistake shows. Only the first visit is kept, to be laid over our own
    // first entry.
    let mut visits: Vec<AreaVisit<'_>> = Vec::new();
    for point in &pace.curve {
        match visits.last_mut() {
            Some((area, _, _)) if *area == point.area.as_str() => {}
            _ => visits.push((point.area.as_str(), point.frame, Vec::new())),
        }
        let Some((_, began, points)) = visits.last_mut() else {
            continue;
        };
        if let Some(left) = point.x_to_level_end {
            points.push((point.frame.saturating_sub(*began), left));
        }
    }
    let mut ghosts: std::collections::BTreeMap<String, Vec<(usize, u32)>> =
        std::collections::BTreeMap::new();
    for (area, _, points) in visits {
        if points.is_empty() {
            continue;
        }
        ghosts.entry(area.to_string()).or_insert(points);
    }
    Ok((
        pace.legs
            .into_iter()
            .map(|leg| (leg.area, leg.frames))
            .collect(),
        progress,
        ghosts,
    ))
}

fn parse_positive(value: &str, option: &str) -> Result<usize, String> {
    let parsed = value
        .parse::<usize>()
        .map_err(|error| format!("{option} is invalid: {error}"))?;
    if parsed == 0 {
        return Err(format!("{option} must be at least 1"));
    }
    Ok(parsed)
}

fn read_file(path: &str, description: &str) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|error| format!("{description} read failed: {error}"))
}

fn option_value(args: &[String], option: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == option)
        .map(|pair| pair[1].clone())
        .or_else(|| {
            args.iter().find_map(|argument| {
                argument
                    .strip_prefix(&format!("{option}="))
                    .map(ToString::to_string)
            })
        })
}

fn parse_smb1_catalog_workers(args: &[String]) -> Result<usize, String> {
    let workers = option_value(args, "--baseline-workers").map_or(Ok(1_usize), |value| {
        value
            .parse::<usize>()
            .map_err(|error| format!("catalog baseline workers are invalid: {error}"))
    })?;
    if workers == 0 || workers > MAX_SMB1_CATALOG_BASELINE_WORKERS {
        return Err(format!(
            "catalog baseline workers must be from 1 to {MAX_SMB1_CATALOG_BASELINE_WORKERS}"
        ));
    }
    Ok(workers)
}

fn parse_repeated_hex_option(
    args: &[String],
    option: &str,
    maximum: usize,
) -> Result<Option<Vec<u16>>, String> {
    let equals_prefix = format!("{option}=");
    let mut values = Vec::new();
    let mut found = false;
    let mut index = 0;

    while index < args.len() {
        let value = if args[index] == option {
            found = true;
            let Some(value) = args.get(index + 1) else {
                return Err(format!("{option} requires a value such as 0x53AE"));
            };
            if value.starts_with('-') {
                return Err(format!("{option} requires a value such as 0x53AE"));
            }
            index += 1;
            value.as_str()
        } else if let Some(value) = args[index].strip_prefix(&equals_prefix) {
            found = true;
            if value.is_empty() {
                return Err(format!("{option} requires a value such as 0x53AE"));
            }
            value
        } else {
            index += 1;
            continue;
        };

        let parsed = parse_hex(value)
            .map_err(|error| format!("{option} must be a 16-bit hex address: {error}"))?;
        if !values.contains(&parsed) {
            values.push(parsed);
            if values.len() > maximum {
                return Err(format!(
                    "{option} accepts at most {maximum} distinct addresses"
                ));
            }
        }
        index += 1;
    }

    Ok(found.then_some(values))
}

fn parse_repeated_string_option(
    args: &[String],
    option: &str,
    maximum: usize,
) -> Result<Option<Vec<String>>, String> {
    let equals_prefix = format!("{option}=");
    let mut values = Vec::new();
    let mut found = false;
    let mut index = 0;

    while index < args.len() {
        let value = if args[index] == option {
            found = true;
            let Some(value) = args.get(index + 1) else {
                return Err(format!("{option} requires a non-empty value"));
            };
            if value.starts_with('-') || value.is_empty() {
                return Err(format!("{option} requires a non-empty value"));
            }
            index += 1;
            value.as_str()
        } else if let Some(value) = args[index].strip_prefix(&equals_prefix) {
            found = true;
            if value.is_empty() {
                return Err(format!("{option} requires a non-empty value"));
            }
            value
        } else {
            index += 1;
            continue;
        };

        if !values.iter().any(|existing| existing == value) {
            values.push(value.to_string());
            if values.len() > maximum {
                return Err(format!(
                    "{option} accepts at most {maximum} distinct values"
                ));
            }
        }
        index += 1;
    }

    Ok(found.then_some(values))
}

fn write_json<T: serde::Serialize>(path: &str, value: &T) -> Result<(), String> {
    let json = serde_json::to_string_pretty(value).map_err(|error| error.to_string())?;
    fs::write(path, format!("{json}\n")).map_err(|error| error.to_string())
}

fn write_optional_replay(path: Option<&str>, replay: &nes_core::Replay) -> Result<(), String> {
    if let Some(path) = path {
        fs::write(path, replay.encode()).map_err(|error| error.to_string())?;
    }
    Ok(())
}

struct WatchReportRequest<'a> {
    path: &'a str,
    start_machine: &'a nes_core::NesMachine,
    result: &'a SearchResult,
    rom_sha256: [u8; 32],
    config: &'a SearchConfig,
    options: &'a SearchOutputOptions,
    objective: WatchObjective,
}

struct BranchReportRequest<'a> {
    path: Option<&'a str>,
    start_machine: &'a nes_core::NesMachine,
    result: &'a SearchResult,
    rom_sha256: [u8; 32],
    config: &'a SearchConfig,
    objective: WatchObjective,
    source_sha256: [u8; 32],
    branch_frame: usize,
    prefix_frames: usize,
    suffix_frames: usize,
    baseline_inputs: &'a [FrameInput],
    artifact_path: Option<String>,
}

fn write_branch_ai_report(request: &BranchReportRequest<'_>) -> Result<(), String> {
    let Some(path) = request.path else {
        return Ok(());
    };
    let options = SearchOutputOptions {
        watches: ai_watches(request.objective.address),
        top_k: 8,
        baseline: Some(BaselineOutputOptions {
            source_sha256: request.source_sha256,
            branch_frame: request.branch_frame,
            prefix_frames: request.prefix_frames,
            suffix_frames: request.suffix_frames,
            baseline_inputs: request.baseline_inputs.to_vec(),
        }),
        candidate_scope: "replacement-window".to_string(),
        artifact_path: request.artifact_path.clone(),
        validation: None,
    };
    write_watch_ai_report(&WatchReportRequest {
        path,
        start_machine: request.start_machine,
        result: request.result,
        rom_sha256: request.rom_sha256,
        config: request.config,
        options: &options,
        objective: request.objective,
    })
}

struct Smb1AiReportRequest<'a> {
    path: Option<&'a str>,
    result: &'a search_harness::BaselineSearchResult,
    rom_sha256: &'a [u8; 32],
    config: &'a SearchConfig,
    loaded: &'a search_harness::LoadedMovie,
    reference_states: &'a [Smb1FrameState],
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    artifact_path: Option<String>,
    checkpoint_identity: &'a Smb1CheckpointIdentity,
    clean_reset_attempted: bool,
    clean_reset_validated: bool,
    promotion_reason: &'static str,
    record_candidate: bool,
}

fn write_smb1_ai_report(request: &Smb1AiReportRequest<'_>) -> Result<(), String> {
    let Some(path) = request.path else {
        return Ok(());
    };
    let options = SearchOutputOptions {
        watches: ai_watches(0x077F),
        top_k: 8,
        baseline: Some(BaselineOutputOptions {
            source_sha256: request.loaded.source_sha256,
            branch_frame: request.result.prefix_inputs.len(),
            prefix_frames: request.result.prefix_inputs.len(),
            suffix_frames: request.result.suffix_inputs.len(),
            baseline_inputs: request.loaded.replay.inputs.clone(),
        }),
        candidate_scope: format!(
            "smb1-replacement-window-{}:{}-result-boundary-{}",
            request.target_level.world,
            request.target_level.area,
            request.result_boundary.as_str()
        ),
        artifact_path: request.artifact_path.clone(),
        validation: Some(SearchValidationEvidence {
            checkpoint_identity: request.checkpoint_identity.clone(),
            checkpoint_validation_scope: "checkpoint-segment",
            clean_reset_validation_scope: "clean-reset-full-replay",
            clean_reset_attempted: request.clean_reset_attempted,
            clean_reset_validated: request.clean_reset_validated,
            promotion_reason: request.promotion_reason,
            record_candidate: request.record_candidate,
            initial_state_provenance: Smb1InitialStateProvenance::from(
                &request.loaded.initial_state_provenance,
            ),
            candidate_post_contact_outcome: None,
        }),
    };
    let objective = Smb1SearchObjective::new(request.target_level);
    let mut report_config = request.config.clone();
    let baseline_end = request
        .result
        .prefix_inputs
        .len()
        .saturating_add(request.config.depth)
        .min(request.loaded.replay.inputs.len());
    report_config.baseline_inputs = Some(
        request.loaded.replay.inputs[request.result.prefix_inputs.len()..baseline_end].to_vec(),
    );
    let report = build_ai_search_report(
        &request.result.branch_machine,
        &request.result.result,
        *request.rom_sha256,
        &report_config,
        &options,
        |machine| {
            objective.score_with_reference(
                machine,
                reference_state_for_frame(
                    machine.state.ppu.frame,
                    request.result.prefix_inputs.len(),
                    request.reference_states,
                ),
            )
        },
    )
    .map_err(|error| error.to_string())?;
    write_json(path, &report)
}

fn write_watch_ai_report(request: &WatchReportRequest<'_>) -> Result<(), String> {
    let report = build_ai_search_report(
        request.start_machine,
        request.result,
        request.rom_sha256,
        request.config,
        request.options,
        |machine| {
            u64::from(
                machine
                    .peek_cpu(request.objective.address)
                    .abs_diff(request.objective.target),
            )
        },
    )
    .map_err(|error| error.to_string())?;
    write_json(request.path, &report)
}

fn report_error(error: &str) -> ExitCode {
    eprintln!("{error}");
    ExitCode::FAILURE
}

fn parse_hex(value: &str) -> Result<u16, String> {
    let digits = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .or_else(|| value.strip_prefix('$'))
        .unwrap_or(value);
    u16::from_str_radix(digits, 16).map_err(|error| error.to_string())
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

    #[test]
    fn branch_options_default_to_the_existing_beam_policy() {
        let args = worker_args(&[
            "search-harness",
            "branch",
            "game.nes",
            "baseline.fm2",
            "5368",
            "200",
            "0746",
            "02",
        ]);
        let options = parse_branch_options(&args).expect("branch options parse");

        assert_eq!(options.beam_width, 32);
        assert_eq!(options.exploration_slots, 0);
        assert!(!options.smb1_palette);
    }

    #[test]
    fn branch_options_accept_bounded_exploration() {
        let args = worker_args(&[
            "search-harness",
            "branch",
            "game.nes",
            "baseline.fm2",
            "5368",
            "200",
            "0746",
            "02",
            "--beam",
            "256",
            "--exploration-slots",
            "192",
            "--smb1-palette",
        ]);
        let options = parse_branch_options(&args).expect("branch options parse");

        assert_eq!(options.beam_width, 256);
        assert_eq!(options.exploration_slots, 192);
        assert!(options.smb1_palette);

        let invalid = worker_args(&[
            "search-harness",
            "branch",
            "game.nes",
            "baseline.fm2",
            "5368",
            "200",
            "0746",
            "02",
            "--beam",
            "64",
            "--exploration-slots",
            "65",
        ]);
        assert!(parse_branch_options(&invalid).is_err());
    }

    #[test]
    fn a_resumed_prefix_is_physical_controller_legal_unless_asked_otherwise() {
        // The escape hatch exists because a reference movie is the only way to
        // put the search in worlds 5, 6 and 7 — its own routes reach world 3
        // and a warp route skips those worlds — and a TAS holds left and right
        // together in a few hundred of its seventy thousand frames.
        //
        // It has to stay explicit, and a run that uses it must not claim a
        // legality its prefix does not have: the emitted replay carries the
        // same permissive mode, which is checked here because the value is
        // read twice and the two readings must agree.
        let plain = ["search-harness".to_string(), "pathfind-smb1".to_string()];
        assert_eq!(
            resume_legality(&plain),
            LegalityMode::PHYSICAL_CONTROLLER,
            "resuming has to be physical-controller-legal by default"
        );
        let permissive = [
            "search-harness".to_string(),
            "pathfind-smb1".to_string(),
            "--resume-allow-impossible-inputs".to_string(),
        ];
        assert_eq!(
            resume_legality(&permissive),
            LegalityMode::Permissive,
            "the flag has to actually relax the prefix"
        );
    }

    #[test]
    fn the_run_up_solver_is_on_from_the_command_line_and_off_in_the_library() {
        // The split matters and is easy to get backwards. A default
        // configuration is what every library caller builds, so the solver
        // must not arrive there by surprise; the commands that actually search
        // — this one and the scenario suite, which share this builder — are
        // where it is on, and where every measurement of it was taken.
        use search_harness::smb1_pathfind::RUN_UP_BACKOFF_FRAMES;
        assert_eq!(
            search_harness::smb1_pathfind::Smb1PathfindConfig::default().run_up_backoff_frames,
            0,
            "the library default has to stay inert"
        );
        let args = ["search-harness".to_string(), "pathfind-smb1".to_string()];
        assert_eq!(
            pathfind_config(&args)
                .expect("a bare command line is valid")
                .run_up_backoff_frames,
            RUN_UP_BACKOFF_FRAMES,
            "a real run has to have the solver on"
        );
        let off = [
            "search-harness".to_string(),
            "pathfind-smb1".to_string(),
            "--run-up-backoff-frames".to_string(),
            "0".to_string(),
        ];
        assert_eq!(
            pathfind_config(&off)
                .expect("an explicit zero is valid")
                .run_up_backoff_frames,
            0,
            "zero has to switch it off"
        );
    }
    use super::*;

    fn test_rom_bytes() -> Vec<u8> {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;
        rom[6] = 1;
        rom
    }

    fn test_machine() -> nes_core::NesMachine {
        let rom = test_rom_bytes();
        nes_core::NesMachine::new(
            nes_cartridge::Cartridge::from_bytes(&rom).expect("test ROM parses"),
        )
        .expect("test machine constructs")
    }

    fn worker_args(values: &[&str]) -> Vec<String> {
        values.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn default_engine_is_jit_for_searches_only() {
        // The contract is the selection, which is what this can check. Why the
        // selection is worth making — the jit is much faster and, on the
        // trajectories measured, produces the same route — is a measurement,
        // and is deliberately not asserted here.
        // Over every entry in the list, so renaming or dropping one cannot
        // silently regress its documented default.
        for command in JIT_BY_DEFAULT {
            let search = parse_execution_engine_option(&worker_args(&[
                "search-harness",
                command,
                "game.nes",
            ]));
            #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
            assert_eq!(
                search,
                Ok(ExecutionEngine::Jit),
                "{command} must default to the jit"
            );
            // Without the feature there is nothing to fall forward to, and the
            // fallback must be silent rather than an error: a build without
            // the jit is a supported build.
            #[cfg(not(all(
                feature = "jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            )))]
            assert_eq!(
                search,
                Ok(ExecutionEngine::Interpreter),
                "{command} must fall back silently"
            );
        }
        // And the list is the commands it claims to be, so an entry cannot be
        // added without this test being read.
        assert_eq!(JIT_BY_DEFAULT, ["pathfind-smb1", "smb1-scenarios"]);

        // Everything else keeps the reference implementation. `replay` and
        // `measure-smb1-run` are how an emitted route is independently
        // verified, and verifying a route on the engine that produced it would
        // remove the independence that makes the check worth running.
        for command in ["replay", "measure-smb1-run", "scan-write-surface"] {
            assert_eq!(
                parse_execution_engine_option(&worker_args(&["search-harness", command])),
                Ok(ExecutionEngine::Interpreter),
                "{command} must not silently change engine"
            );
        }
        // An explicit request wins in both directions, and the interpreter
        // direction is the documented rollback path for the commands whose
        // default just changed — so it is asserted on those, exactly, rather
        // than inferred from a call merely succeeding.
        for command in JIT_BY_DEFAULT {
            assert_eq!(
                parse_execution_engine_option(&worker_args(&[
                    "search-harness",
                    command,
                    "--engine",
                    "interpreter",
                ])),
                Ok(ExecutionEngine::Interpreter),
                "--engine interpreter must roll {command} back"
            );
        }
        #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
        assert_eq!(
            parse_execution_engine_option(&worker_args(&[
                "search-harness",
                "replay",
                "--engine",
                "jit",
            ])),
            Ok(ExecutionEngine::Jit),
            "--engine jit must be honoured on a command that does not default to it"
        );

        // The list agrees with the help text. That is all this proves: both
        // are hand-maintained, so a rename that touched only the dispatcher
        // would leave this green while the renamed command quietly returned to
        // the interpreter. Closing that properly means one source of command
        // metadata driving dispatch, usage and defaults together, which is a
        // change to the dispatcher rather than to this default.
        let listed: Vec<&str> = HELP.split_whitespace().collect();
        for command in JIT_BY_DEFAULT {
            // Exact membership, not a substring: `HELP.contains(..)` would
            // still match after a rename to `smb1-scenarios-v2`, which is
            // precisely the stale entry this is here to catch.
            assert!(
                listed.contains(&command),
                "{command} defaults to the jit but is not a listed command"
            );
        }
    }

    #[test]
    fn execution_engine_option_is_typed_and_fail_closed() {
        assert_eq!(
            parse_execution_engine_option(&worker_args(&[
                "search-harness",
                "replay",
                "game.nes",
                "movie.nesreplay",
                "--engine",
                "interpreter",
            ])),
            Ok(ExecutionEngine::Interpreter)
        );
        assert_eq!(
            parse_execution_engine_option(&worker_args(&[
                "search-harness",
                "replay",
                "game.nes",
                "movie.nesreplay",
                "--engine=interpreter",
            ])),
            Ok(ExecutionEngine::Interpreter)
        );
        assert!(parse_execution_engine_option(&worker_args(&[
            "search-harness",
            "replay",
            "--engine",
        ]))
        .is_err());
        assert!(parse_execution_engine_option(&worker_args(&[
            "search-harness",
            "replay",
            "--engine=unknown",
        ]))
        .is_err());
        assert!(parse_execution_engine_option(&worker_args(&[
            "search-harness",
            "replay",
            "--engine=interpreter",
            "--engine",
            "interpreter",
        ]))
        .is_err());
    }

    #[test]
    fn replay_output_arg_keeps_the_documented_branch_positional() {
        let positional = worker_args(&[
            "search-harness",
            "branch",
            "game.nes",
            "baseline.fm2",
            "3980",
            "2",
            "006D",
            "00",
            "candidate.nesreplay",
            "--allow-impossible-inputs",
        ]);
        assert_eq!(
            replay_output_arg(&positional),
            Some("candidate.nesreplay".to_string())
        );
        let mut explicit = positional.clone();
        explicit.push("--output".to_string());
        explicit.push("explicit.nesreplay".to_string());
        assert_eq!(
            replay_output_arg(&explicit),
            Some("explicit.nesreplay".to_string())
        );
    }

    #[test]
    fn replay_output_arg_never_takes_an_option_value() {
        // Every one of these lands a value at raw index 8.
        assert_eq!(
            replay_output_arg(&worker_args(&[
                "search-harness",
                "pathfind-smb1",
                "game.nes",
                "--engine",
                "jit",
                "--max-frames",
                "60000",
                "--deadline-seconds",
                "1800",
                "--quiet",
            ])),
            None
        );
        assert_eq!(
            replay_output_arg(&worker_args(&[
                "search-harness",
                "search-smb1",
                "game.nes",
                "baseline.fm2",
                "3980",
                "2",
                "--level=1:1",
                "--beam",
                "32",
            ])),
            None
        );
        assert_eq!(
            replay_output_arg(&worker_args(&[
                "search-harness",
                "branch",
                "game.nes",
                "baseline.fm2",
                "3980",
                "--frame-phase",
                "exact",
                "--allow-impossible-inputs",
                "00",
            ])),
            None
        );
    }

    #[test]
    fn pathfind_option_values_leave_no_stray_replay_file() {
        let args = worker_args(&[
            "search-harness",
            "pathfind-smb1",
            "smb1.nes",
            "--engine",
            "jit",
            "--max-frames",
            "60000",
            "--deadline-seconds",
            "1800",
            "--quiet",
        ]);
        let stray = std::path::Path::new("1800");
        assert!(
            !stray.exists(),
            "test precondition: no file named 1800 in the working directory"
        );
        let replay = search_harness::replay_for_inputs(
            [0; 32],
            Vec::new(),
            "search-harness pathfind-smb1".to_string(),
        );
        // Drive the write through the command's own resolution so a
        // regression writes the file the assertion looks for.
        write_optional_replay(replay_output_arg(&args).as_deref(), &replay)
            .expect("no output path writes nothing");
        let leaked = stray.exists();
        if leaked {
            let _ = fs::remove_file(stray);
        }
        assert!(
            !leaked,
            "--deadline-seconds 1800 was taken as the replay output path"
        );
    }

    #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[test]
    fn execution_engine_option_accepts_available_jit() {
        assert_eq!(
            parse_execution_engine_option(&worker_args(&[
                "search-harness",
                "replay",
                "--engine=jit",
            ])),
            Ok(ExecutionEngine::Jit)
        );
    }

    #[cfg(not(feature = "jit"))]
    #[test]
    fn execution_engine_option_rejects_disabled_jit() {
        assert!(parse_execution_engine_option(&worker_args(&[
            "search-harness",
            "replay",
            "--engine=jit",
        ]))
        .is_err());
    }

    fn test_waypoint_hit() -> Smb1WaypointHit {
        Smb1WaypointHit {
            replacement_frame: 7,
            instruction_index: 42,
            cpu_cycles: 99,
            ppu_frame: 8,
            scanline: 20,
            dot: 0,
            source_pc: 0xDF2F,
            target_pc: 0xDF32,
            boundary_pc: 0xDF32,
            world_number: 35,
            level_number: 1,
            area_number: 2,
            area_type: 2,
            area_pointer: 1,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 3,
            player_state: 2,
            frame_rule: 14,
        }
    }

    #[test]
    fn retained_waypoint_summary_keeps_hits_when_selected_rank_is_a_fallback() {
        let hit_evidence = AceSearchEvidence {
            smb1_waypoint_hits: 2,
            first_smb1_waypoint: Some(test_waypoint_hit()),
            ..AceSearchEvidence::default()
        };
        let candidates = vec![
            AceSearchCandidate {
                machine: test_machine(),
                inputs: Vec::new(),
                score: 0,
                evidence: AceSearchEvidence::default(),
            },
            AceSearchCandidate {
                machine: test_machine(),
                inputs: Vec::new(),
                score: 1,
                evidence: hit_evidence,
            },
        ];
        let summary = summarize_retained_waypoints(&candidates);
        assert_eq!(summary.candidate_count, 1);
        assert_eq!(summary.max_hits, 2);
        assert_eq!(summary.first_hit, Some(test_waypoint_hit()));
    }

    #[test]
    fn worker_option_is_fail_closed_on_both_surfaces() {
        assert_eq!(
            parse_worker_option(&worker_args(&["search-harness", "replay"]), None),
            Ok(None)
        );
        assert_eq!(
            parse_worker_option(&worker_args(&["--workers", "8"]), Some("2")),
            Ok(Some(8))
        );
        assert_eq!(
            parse_worker_option(&worker_args(&["--workers=8"]), None),
            Ok(Some(8))
        );
        assert_eq!(
            parse_worker_option(&worker_args(&[]), Some(" 4 ")),
            Ok(Some(4))
        );
        assert_eq!(
            parse_worker_option(&worker_args(&["replay", "--workers"]), None),
            Err("Worker count is missing after --workers".to_string())
        );
        assert!(parse_worker_option(&worker_args(&["--workers", "zero"]), None).is_err());
        assert_eq!(
            parse_worker_option(&worker_args(&["--workers", "0"]), None),
            Err(format!(
                "Worker count must be from 1 to {}",
                search_harness::parallel::MAX_WORKERS
            ))
        );
        assert!(parse_worker_option(
            &worker_args(&[]),
            Some(&(search_harness::parallel::MAX_WORKERS + 1).to_string())
        )
        .is_err());
        assert_eq!(
            parse_worker_option(&worker_args(&[]), Some("0")),
            Err(format!(
                "{} must be from 1 to {}",
                search_harness::parallel::WORKERS_ENV,
                search_harness::parallel::MAX_WORKERS
            ))
        );
        assert!(parse_worker_option(&worker_args(&[]), Some("many")).is_err());
    }

    fn comparison(delta: Option<i64>, comparable: bool, complete: bool) -> Smb1SearchComparison {
        Smb1SearchComparison {
            schema: "nes-smb1-search-comparison",
            schema_version: 8,
            validation_scope: "checkpoint-segment",
            baseline_result_boundary: Smb1ResultBoundary::FlagContact,
            candidate_result_boundary: Smb1ResultBoundary::FlagContact,
            baseline_finish_variant: None,
            candidate_finish_variant: None,
            baseline_flagpole_glitch_kind: None,
            candidate_flagpole_glitch_kind: None,
            baseline_post_contact_outcome: None,
            candidate_post_contact_outcome: None,
            candidate_minus_baseline_frames: delta,
            candidate_minus_baseline_rule_adjusted_frames: None,
            candidate_minus_baseline_rule_slots: None,
            candidate_minus_baseline_cpu_cycles: None,
            candidate_minus_baseline_ppu_dots: None,
            baseline_input_frames: 17_882,
            candidate_input_frames: 17_882,
            full_run_frame_count_close: true,
            evidence: Smb1ComparisonEvidence {
                timing_complete: complete,
                finish_variant_match: comparable,
                flagpole_glitch_kind_match: comparable,
                flagpole_glitch_kind_classified: comparable,
                frame_rule_config_match: true,
                frame_phase_match: true,
                timing_profile_version_match: true,
            },
            comparable,
            complete,
            warning: (!comparable || !complete).then(|| "not comparable".to_string()),
        }
    }

    fn test_anchor(
        world: u8,
        level: u8,
        frame: usize,
        distance: u8,
        candidate_id: &str,
    ) -> AceSearchDispatchAnchor {
        AceSearchDispatchAnchor {
            anchor_id: 0,
            anchor_frame: frame,
            branch_frame: frame.saturating_sub(1),
            horizon_frames: 1,
            candidate_id: candidate_id.to_string(),
            target_index: 4,
            raw_target: 0x53AE,
            baseline_selector_distance: distance,
            dispatch: AceSearchDispatchAnchorEvent {
                input_frame: frame,
                instruction_index: 0,
                cpu_cycles: 0,
                ppu_frame: 0,
                scanline: 0,
                dot: 0,
                smb1_context: search_harness::AceSearchSmb1DispatchContext {
                    operation_mode: 0,
                    operation_mode_task: 0,
                    level_number: level,
                    world_number: world,
                    area_number: 0,
                    area_type: 0,
                    engine_subroutine: 0,
                    player_state: 0,
                    frame_rule: 0,
                },
                call_address: 0xAEDF,
                helper_address: 0x8E04,
                table_address: 0xAEE2,
                selector_a: 3,
                table_index: 3,
                target_pc: 0xAEEA,
                target_region: "cartridge_prg",
                target_kind: "static_prg",
                static_target: Some(0xAEEA),
                raw_target: Some(0xAEEA),
                selector_origin: search_harness::AceSearchSelectorOrigin {
                    source_kind: "direct_load",
                    source_pc: Some(0xAEDC),
                    source_opcode: Some(0xAD),
                    source_address: Some(0x0772),
                    source_value: Some(3),
                    mask: None,
                    controller_lineage: "unverified",
                    source_instruction_index: None,
                    source_input_frame: None,
                    source_ppu_frame: None,
                    source_scanline: None,
                    source_dot: None,
                },
            },
        }
    }

    #[test]
    fn anchor_selection_preserves_distinct_dynamic_dispatch_identity() {
        let first = test_anchor(0, 0, 10, 1, "same-site").dispatch;
        let mut second = first;
        second.input_frame = 11;
        second.table_index = 4;
        second.target_pc = 0x53AE;
        let candidates = vec![AceSearchTargetProvenance {
            candidate_id: "same-site".to_string(),
            call_address: 0xAEDF,
            helper_address: 0x8E04,
            table_address: 0xAEE2,
            physical_prg_offset: None,
            table_index: 4,
            raw_target: 0x53AE,
            target_region: "unmapped_open_bus".to_string(),
            target_kind: "unmapped_open_bus".to_string(),
            status: "test".to_string(),
        }];
        let index = AceSearchDispatchIndex {
            events: vec![first, second],
            omitted_events: 0,
            duplicate_events_omitted: 0,
            capacity_events_dropped: 0,
            capacity_events_evicted: 0,
            course_identities_retained: 2,
            site_buckets_retained: 2,
            level_coverage: AceLevelCoverage::empty(),
            input_frames_executed: 12,
        };
        let (selected, observed, omitted) =
            select_ace_dispatch_anchors(&index, &candidates, 0, 20, 1, 1, 8);
        assert_eq!(observed, 2);
        assert_eq!(omitted, 0);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].dispatch.table_index, 3);
        assert_eq!(selected[1].dispatch.table_index, 4);
    }

    #[test]
    fn anchor_cap_preserves_course_coverage_before_fill() {
        let anchors = vec![
            test_anchor(0, 0, 10, 4, "early-worse"),
            test_anchor(0, 0, 20, 1, "early-best"),
            test_anchor(1, 0, 30, 3, "second-course"),
        ];
        let (selected, omitted) = cap_ace_dispatch_anchors(&anchors, 2);
        assert_eq!(omitted, 1);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].candidate_id, "early-best");
        assert_eq!(selected[1].dispatch.smb1_context.world_number, 1);
    }

    #[test]
    fn anchored_search_budget_and_horizon_options_are_bounded() {
        assert_eq!(estimated_ace_search_branches(1, 4, 36), 37);
        assert_eq!(estimated_ace_search_branches(8, 4, 36), 1_073);
        let selection = AceTargetSelection {
            addresses: vec![0x53AE],
            candidates: vec![AceSearchTargetProvenance {
                candidate_id: "test-candidate".to_string(),
                call_address: 0xAEDF,
                helper_address: 0x8E04,
                table_address: 0xAEE2,
                physical_prg_offset: None,
                table_index: 4,
                raw_target: 0x53AE,
                target_region: "unmapped_open_bus".to_string(),
                target_kind: "unmapped_open_bus".to_string(),
                status: "test".to_string(),
            }],
            manifest_sha256: Some("manifest".to_string()),
            selection: "explicit_manifest_candidate",
            hit_attribution: ACE_TARGET_HIT_ATTRIBUTION_MANIFEST,
        };
        let args = vec![
            "--anchor-lookback".to_string(),
            "8".to_string(),
            "--anchor-limit=64".to_string(),
            "--anchor-branch-budget".to_string(),
            "8192".to_string(),
        ];
        assert_eq!(
            parse_ace_anchor_options(&args, false, 8, 4, &selection)
                .expect("bounded anchor options"),
            (Some(8), 64, 8192)
        );
        let no_manifest = AceTargetSelection {
            candidates: Vec::new(),
            ..selection
        };
        assert!(parse_ace_anchor_options(&args, false, 8, 4, &no_manifest).is_err());

        assert!(parse_ace_schedule_requirement(
            &["--require-complete-anchor-schedule".to_string()],
            Some(8),
        )
        .expect("complete schedule requirement parses"));
        assert!(parse_ace_schedule_requirement(
            &["--require-complete-anchor-schedule".to_string()],
            None,
        )
        .is_err());
    }

    #[test]
    fn ace_checkpoint_scan_includes_end_and_stays_bounded() {
        assert_eq!(
            bounded_ace_search_frames(100, 110, 4).expect("valid bounded scan"),
            vec![100, 104, 108, 110]
        );
        assert_eq!(
            bounded_ace_search_frames(100, 100, 4).expect("single checkpoint"),
            vec![100]
        );
        assert!(bounded_ace_search_frames(110, 100, 1).is_err());
        assert!(bounded_ace_search_frames(100, 110, 0).is_err());
    }

    #[test]
    fn ace_checkpoint_scan_rejects_unbounded_window_count() {
        let error = bounded_ace_search_frames(0, MAX_ACE_SEARCH_WINDOWS, 1)
            .expect_err("scan must retain a hard capacity bound");
        assert!(error.contains("bounded limit"));
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn trace_smb1_actually_runs_on_the_smb1_latch_phase_with_smb1() {
        // End to end through `trace_smb1_command`, because the parser-level
        // assertion below cannot see the call site: reverting that one word to
        // `parse_frame_driver` would leave it passing. This reads the phase the
        // command actually used out of the JSON it wrote.
        let rom = rom_paths::smb1();
        let out = std::env::temp_dir().join(format!("smb1-phase-{}.json", std::process::id()));
        let argv = worker_args(&[
            "search-harness",
            "trace-smb1",
            rom.to_str().expect("ROM path"),
            "../../tests/fixtures/smb1-scenarios/world1-1-2-ledge.nesreplay",
            "--start",
            "0",
            "--end",
            "3",
            "--json",
            out.to_str().expect("temp path"),
        ]);
        assert_eq!(trace_smb1_command(&argv), ExitCode::SUCCESS);
        let written = std::fs::read_to_string(&out).expect("trace json");
        let _ = std::fs::remove_file(&out);
        let phase = serde_json::from_str::<serde_json::Value>(&written).expect("json")["metadata"]
            ["frame_phase"]
            .to_string();
        assert!(
            phase.contains("after_boundary") && phase.contains("20"),
            "trace-smb1 ran on {phase}, not the SMB1 after-scanline-20 latch"
        );
    }

    #[test]
    fn every_smb1_command_traces_on_the_smb1_latch_phase() {
        // `trace-smb1` read the *generic* default while every other smb1
        // command read the SMB1 one, and an SMB1 route traced through the
        // generic phase is a different playthrough: a route that completes
        // worlds one and two traced as running out of lives in 2-1 and
        // returning to the title screen. The conclusion drawn from it was
        // wrong in both directions — it invented a game over that never
        // happened and hid two worlds that did.
        //
        // The phases differ, which is what makes the mix-up consequential,
        // and that is asserted first so this test cannot pass vacuously.
        let none: Vec<String> = Vec::new();
        let generic = parse_frame_driver(&none).expect("generic phase");
        let smb1 = parse_smb1_frame_driver(&none).expect("smb1 phase");
        assert_ne!(
            generic, smb1,
            "the two defaults are the same, so this test proves nothing"
        );
        assert_eq!(
            smb1,
            FrameDriverConfig::after_boundary(
                SMB1_DEFAULT_FRAME_PHASE_SCANLINE,
                SMB1_DEFAULT_FRAME_PHASE_DOT
            )
            .expect("after-boundary phase"),
            "the SMB1 default is the after-scanline-20 latch"
        );
        // And an explicit request still wins, so a caller can reproduce a
        // historical generic-phase trace deliberately.
        let explicit = worker_args(&["search-harness", "trace-smb1", "--frame-phase", "exact"]);
        assert_eq!(
            parse_smb1_frame_driver(&explicit).expect("explicit phase"),
            generic,
            "--frame-phase exact must still select the exact boundary"
        );
    }

    #[test]
    fn frame_phase_cli_option_is_validated_and_serialized() {
        let args = vec![
            "search-harness".to_string(),
            "measure-smb1".to_string(),
            "rom".to_string(),
            "movie.fm2".to_string(),
            "--frame-phase".to_string(),
            "after-boundary:20:0".to_string(),
        ];
        let phase = parse_frame_driver(&args).expect("valid phase");
        assert_eq!(phase.phase_summary().mode, "after_boundary");
        assert_eq!(phase.phase_summary().scanline, Some(20));
        assert_eq!(
            frame_phase_label(phase.phase_summary()),
            "after_boundary:20:0"
        );

        let exact_args = vec![
            "search-harness".to_string(),
            "replay".to_string(),
            "rom".to_string(),
            "movie.fm2".to_string(),
            "--frame-phase".to_string(),
            "exact".to_string(),
        ];
        assert_eq!(
            parse_frame_driver(&exact_args)
                .expect("exact phase")
                .phase_summary()
                .mode,
            "ppu_boundary"
        );
        let invalid_args = vec![
            "search-harness".to_string(),
            "replay".to_string(),
            "rom".to_string(),
            "movie.fm2".to_string(),
            "--frame-phase".to_string(),
            "after-boundary:262:0".to_string(),
        ];
        assert!(parse_frame_driver(&invalid_args).is_err());
    }

    #[test]
    fn smb1_frame_phase_defaults_to_calibrated_handoff_with_exact_override() {
        let default_args = vec![
            "search-harness".to_string(),
            "measure-smb1-run".to_string(),
            "rom".to_string(),
            "movie.fm2".to_string(),
        ];
        let default_phase = parse_smb1_frame_driver(&default_args)
            .expect("SMB1 default phase")
            .phase_summary();
        assert_eq!(default_phase.mode, "after_boundary");
        assert_eq!(
            default_phase.scanline,
            Some(SMB1_DEFAULT_FRAME_PHASE_SCANLINE)
        );
        assert_eq!(default_phase.dot, Some(SMB1_DEFAULT_FRAME_PHASE_DOT));
        assert_eq!(
            parse_frame_driver(&default_args)
                .expect("generic default phase")
                .phase_summary()
                .mode,
            "ppu_boundary"
        );

        let mut exact_args = default_args;
        exact_args.extend(["--frame-phase".to_string(), "exact".to_string()]);
        assert_eq!(
            parse_smb1_frame_driver(&exact_args)
                .expect("SMB1 exact override")
                .phase_summary()
                .mode,
            "ppu_boundary"
        );
    }

    #[test]
    fn ace_search_accepts_a_deduplicated_ranked_target_set() {
        let args = vec![
            "search-harness".to_string(),
            "ace-search-nrom".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "16517".to_string(),
            "1".to_string(),
            "--target-address".to_string(),
            "$00A0".to_string(),
            "--target-address=0x53AE".to_string(),
            "--target-address".to_string(),
            "$00A0".to_string(),
        ];
        assert_eq!(
            parse_repeated_hex_option(&args, "--target-address", MAX_ACE_SEARCH_TARGETS)
                .expect("target set parses"),
            Some(vec![0x00A0, 0x53AE])
        );
    }

    #[test]
    fn ace_search_target_set_rejects_missing_and_excess_values() {
        let missing = vec!["--target-address".to_string()];
        let error = parse_repeated_hex_option(&missing, "--target-address", 2)
            .expect_err("missing target value must fail closed");
        assert!(error.contains("requires a value"));

        let too_many = vec![
            "--target-address=0x0000".to_string(),
            "--target-address=0x0001".to_string(),
            "--target-address=0x0002".to_string(),
        ];
        let error = parse_repeated_hex_option(&too_many, "--target-address", 2)
            .expect_err("target capacity must be bounded");
        assert!(error.contains("at most 2 distinct addresses"));
    }

    fn test_manifest_candidate(
        candidate_id: &str,
        call_address: u16,
        raw_target: u16,
    ) -> AceCandidateManifestEntry {
        AceCandidateManifestEntry {
            candidate_id: candidate_id.to_string(),
            call_address,
            helper_address: 0x8E04,
            table_address: call_address.saturating_add(3),
            physical_prg_offset: None,
            table_index: 4,
            raw_target,
            target_region: "internal_ram".to_string(),
            target_kind: "internal_ram".to_string(),
            status: "requires_new_nrom_discovery".to_string(),
        }
    }

    #[test]
    fn ace_manifest_selection_preserves_duplicate_target_identity() {
        let manifest = AceCandidateManifestFile {
            schema: ACE_CANDIDATE_MANIFEST_SCHEMA.to_string(),
            schema_version: ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION,
            target: AceCandidateManifestTarget {
                rom_sha256: hex_bytes(&[0xAB; 32]),
            },
            candidates: vec![
                test_manifest_candidate("first", 0x8215, 0x00A9),
                test_manifest_candidate("second", 0x921B, 0x00A9),
            ],
        };
        let selection = select_ace_manifest_targets(
            &manifest,
            Some(vec!["second".to_string(), "first".to_string()]),
            "manifest-hash".to_string(),
            &[0xAB; 32],
        )
        .expect("manifest selection");

        assert_eq!(selection.addresses, vec![0x00A9]);
        assert_eq!(
            selection
                .candidates
                .iter()
                .map(|candidate| candidate.candidate_id.as_str())
                .collect::<Vec<_>>(),
            vec!["second", "first"]
        );
        assert_eq!(selection.selection, "explicit_manifest_candidate");
        assert_eq!(
            selection.hit_attribution,
            ACE_TARGET_HIT_ATTRIBUTION_MANIFEST
        );
    }

    #[test]
    fn ace_manifest_selection_fails_closed_on_hash_unknown_id_and_capacity() {
        let base_manifest = || AceCandidateManifestFile {
            schema: ACE_CANDIDATE_MANIFEST_SCHEMA.to_string(),
            schema_version: ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION,
            target: AceCandidateManifestTarget {
                rom_sha256: hex_bytes(&[0xCD; 32]),
            },
            candidates: vec![test_manifest_candidate("known", 0x8215, 0x00A0)],
        };

        assert!(select_ace_manifest_targets(
            &base_manifest(),
            None,
            "manifest-hash".to_string(),
            &[0xAB; 32],
        )
        .expect_err("hash mismatch must fail")
        .contains("does not match loaded ROM"));

        assert!(select_ace_manifest_targets(
            &base_manifest(),
            Some(vec!["missing".to_string()]),
            "manifest-hash".to_string(),
            &[0xCD; 32],
        )
        .expect_err("unknown candidate must fail")
        .contains("no candidate id missing"));

        let mut over_capacity = base_manifest();
        over_capacity.candidates = (0..=MAX_ACE_SEARCH_TARGETS)
            .map(|index| {
                let index = u16::try_from(index).expect("bounded manifest test index fits u16");
                test_manifest_candidate(&format!("candidate-{index}"), index, index)
            })
            .collect();
        assert!(select_ace_manifest_targets(
            &over_capacity,
            None,
            "manifest-hash".to_string(),
            &[0xCD; 32],
        )
        .expect_err("manifest capacity must fail closed")
        .contains("at most 32"));

        let mut wrong_schema = base_manifest();
        wrong_schema.schema = "wrong-schema".to_string();
        assert!(select_ace_manifest_targets(
            &wrong_schema,
            None,
            "manifest-hash".to_string(),
            &[0xCD; 32],
        )
        .expect_err("manifest schema must fail closed")
        .contains("schema must be nes-ace-candidates"));

        let mut wrong_version = base_manifest();
        wrong_version.schema_version = ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION + 1;
        assert!(select_ace_manifest_targets(
            &wrong_version,
            None,
            "manifest-hash".to_string(),
            &[0xCD; 32],
        )
        .expect_err("manifest version must fail closed")
        .contains(&format!(
            "schema version must be {ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION}"
        )));

        let mut duplicate_id = base_manifest();
        duplicate_id
            .candidates
            .push(test_manifest_candidate("known", 0x921B, 0x00A9));
        assert!(select_ace_manifest_targets(
            &duplicate_id,
            None,
            "manifest-hash".to_string(),
            &[0xCD; 32],
        )
        .expect_err("duplicate candidate IDs must fail closed")
        .contains("duplicate candidate id known"));
    }

    #[test]
    fn repeated_candidate_ids_are_deduplicated_and_require_manifest() {
        let args = vec![
            "--candidate-id=first".to_string(),
            "--candidate-id".to_string(),
            "first".to_string(),
        ];
        assert_eq!(
            parse_repeated_string_option(&args, "--candidate-id", 2).expect("candidate IDs parse"),
            Some(vec!["first".to_string()])
        );
        let missing_manifest = vec!["--candidate-id".to_string(), "first".to_string()];
        assert!(parse_ace_target_selection(&missing_manifest, &[0; 32])
            .expect_err("candidate ID without manifest must fail")
            .contains("requires --candidate-manifest"));
        let mixed_selection = vec![
            "--target-address=0x00A9".to_string(),
            "--candidate-manifest".to_string(),
            "/path/that/is/not/read".to_string(),
        ];
        assert!(parse_ace_target_selection(&mixed_selection, &[0; 32])
            .expect_err("mixed raw and manifest selection must fail")
            .contains("cannot be combined with --candidate-manifest"));
    }

    #[test]
    fn scalable_smb1_commands_propagate_frame_phase_options() {
        let base = vec![
            "search-harness".to_string(),
            "sweep-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "3980".to_string(),
            "3980".to_string(),
            "1".to_string(),
            "--level".to_string(),
            "3:0".to_string(),
            "--frame-phase".to_string(),
            "after-boundary:20:0".to_string(),
        ];
        let sweep = parse_smb1_sweep_options(&base).expect("sweep phase parses");
        assert_eq!(
            sweep.frame_driver.phase_summary(),
            FrameDriverConfig::after_boundary(20, 0)
                .expect("valid phase")
                .phase_summary()
        );

        let mut frontier_args = base;
        frontier_args[1] = "frontier-smb1".to_string();
        let frontier = parse_smb1_frontier_options(&frontier_args).expect("frontier phase parses");
        assert_eq!(
            frontier.frame_driver.phase_summary(),
            sweep.frame_driver.phase_summary()
        );

        let mut invalid = frontier_args;
        invalid[10] = "after-boundary:20:341".to_string();
        assert!(parse_smb1_sweep_options(&invalid).is_err());
        assert!(parse_smb1_frontier_options(&invalid).is_err());
    }

    #[test]
    fn state_sync_options_are_local_bounded_and_always_strict() {
        let args = worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "1119",
            "1123",
            "1131",
            "--beam",
            "64",
            "--exploration-slots",
            "16",
        ]);
        let options = parse_smb1_state_sync_options(&args).expect("state-sync options parse");
        assert_eq!(options.branch_frame, 1119);
        assert_eq!(options.repair_frame, 1123);
        assert_eq!(options.sync_frame, 1131);
        assert_eq!(options.beam_width, 64);
        assert_eq!(options.exploration_slots, 16);

        let mut permissive = args.clone();
        permissive.push("--allow-impossible-inputs".to_string());
        assert!(parse_smb1_state_sync_options(&permissive)
            .expect_err("state-sync must reject permissive generation")
            .contains("always generates strict"));

        let mut too_deep = args;
        too_deep[6] = (1119 + MAX_SMB1_STATE_SYNC_DEPTH + 1).to_string();
        assert!(parse_smb1_state_sync_options(&too_deep)
            .expect_err("state-sync depth must be bounded")
            .contains("must span"));
    }

    fn state_sync_loaded_movie(
        inputs: Vec<FrameInput>,
        startup_frame_count: u16,
    ) -> search_harness::LoadedMovie {
        let replay = nes_core::Replay::new(
            nes_core::ReplayHeader {
                startup_frame_count,
                ..nes_core::ReplayHeader::default()
            },
            inputs,
        );
        let input_audit = replay.audit_inputs();
        search_harness::LoadedMovie {
            format: search_harness::MovieFormat::NesReplay,
            source_sha256: [7; 32],
            replay,
            input_audit,
            source_ram_init: None,
            initial_state_provenance: search_harness::InitialStateProvenance {
                applied: search_harness::AppliedInitialState::CleanReset,
                embedded_sha256: None,
            },
        }
    }

    #[test]
    fn state_sync_rejoin_must_follow_the_repaired_frame() {
        let options = parse_smb1_state_sync_options(&worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "1119",
            "1123",
            "1131",
        ]))
        .expect("state-sync options parse");

        assert!(!is_smb1_state_sync_rejoin_eligible(options, 0));
        assert!(!is_smb1_state_sync_rejoin_eligible(options, 4));
        assert!(is_smb1_state_sync_rejoin_eligible(options, 5));
        assert!(is_smb1_state_sync_rejoin_eligible(options, 12));
        assert!(!is_smb1_state_sync_rejoin_eligible(options, 13));

        let pre_repair_exact = rank_smb1_state_sync_candidate(options, 4, 0);
        let post_repair_near_miss = rank_smb1_state_sync_candidate(options, 5, 100);
        assert_ne!(pre_repair_exact, 0);
        assert!(pre_repair_exact > post_repair_near_miss);
        assert_eq!(rank_smb1_state_sync_candidate(options, 5, 0), 0);
    }

    #[test]
    fn state_sync_source_validation_enforces_sequential_repair() {
        let contradiction = FrameInput::new(ControllerButton::LEFT | ControllerButton::RIGHT, 0);
        let loaded = state_sync_loaded_movie(
            vec![
                FrameInput::new(0, 0),
                FrameInput::new(0, 0),
                contradiction,
                FrameInput::new(0, 0),
                contradiction,
                FrameInput::new(0, 0),
            ],
            0,
        );
        let first = parse_smb1_state_sync_options(&worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "2",
            "2",
            "3",
        ]))
        .expect("first repair options parse");
        validate_smb1_state_sync_source(&loaded, first).expect("first repair is valid");

        let skipped = parse_smb1_state_sync_options(&worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "3",
            "4",
            "5",
        ]))
        .expect("skipped repair options parse");
        assert!(validate_smb1_state_sync_source(&loaded, skipped)
            .expect_err("an earlier contradiction must block a later repair")
            .contains("prefix before the branch"));

        let skipped_inside_window = parse_smb1_state_sync_options(&worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "1",
            "4",
            "5",
        ]))
        .expect("inside-window skipped repair options parse");
        assert!(
            validate_smb1_state_sync_source(&loaded, skipped_inside_window)
                .expect_err("the first contradiction inside the window cannot be skipped")
                .contains("repair frame 2 first")
        );

        let wrong_row = parse_smb1_state_sync_options(&worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "0",
            "1",
            "3",
        ]))
        .expect("wrong-row options parse");
        assert!(validate_smb1_state_sync_source(&loaded, wrong_row)
            .expect_err("the repair row must be an audited contradiction")
            .contains("not physically contradictory"));

        let past_end = parse_smb1_state_sync_options(&worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "2",
            "2",
            "7",
        ]))
        .expect("out-of-range options parse");
        assert!(validate_smb1_state_sync_source(&loaded, past_end)
            .expect_err("the sync frame must exist")
            .contains("exceeds the reference"));

        let crosses_next = parse_smb1_state_sync_options(&worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "2",
            "2",
            "5",
        ]))
        .expect("cross-next-row options parse");
        assert!(validate_smb1_state_sync_source(&loaded, crosses_next)
            .expect_err("one repair window cannot consume the next contradiction")
            .contains("passes the next contradictory frame 4"));
    }

    #[test]
    fn state_sync_source_validation_rejects_unapplied_startup_semantics() {
        let contradiction = FrameInput::new(ControllerButton::LEFT | ControllerButton::RIGHT, 0);
        let base = state_sync_loaded_movie(vec![contradiction, FrameInput::new(0, 0)], 0);
        let options = parse_smb1_state_sync_options(&worker_args(&[
            "search-harness",
            "sync-smb1-state",
            "game.nes",
            "control.fm2",
            "0",
            "0",
            "2",
        ]))
        .expect("state-sync options parse");

        let mut applied_state = base.clone();
        applied_state.initial_state_provenance.applied =
            search_harness::AppliedInitialState::AppliedStateSha256([1; 32]);
        assert!(validate_smb1_state_sync_source(&applied_state, options)
            .expect_err("an applied startup state cannot be silently replaced by clean reset")
            .contains("applied initial state"));

        let mut embedded_state = base.clone();
        embedded_state.initial_state_provenance.embedded_sha256 = Some([2; 32]);
        assert!(validate_smb1_state_sync_source(&embedded_state, options)
            .expect_err("embedded startup metadata cannot be ignored")
            .contains("embedded initial-state metadata"));

        let mut ram_initialized = base;
        ram_initialized.source_ram_init = Some(search_harness::SourceRamInitMetadata {
            option: Some(1),
            seed: Some(2),
        });
        assert!(validate_smb1_state_sync_source(&ram_initialized, options)
            .expect_err("foreign RAM initialization cannot be ignored")
            .contains("RAM-initialization metadata"));
    }

    #[test]
    fn state_sync_accepts_only_after_an_independent_exact_replay() {
        let contradiction = FrameInput::new(ControllerButton::LEFT | ControllerButton::RIGHT, 0);
        let loaded = state_sync_loaded_movie(vec![contradiction, FrameInput::new(0, 0)], 0);
        let rom_bytes = test_rom_bytes();
        let rom_sha256 = nes_cartridge::sha256::sha256(&rom_bytes);
        let rom_path = std::env::temp_dir().join(format!(
            "smb1-state-sync-positive-{}.nes",
            std::process::id()
        ));
        std::fs::write(&rom_path, &rom_bytes).expect("temporary test ROM writes");
        let args = vec![
            "search-harness".to_string(),
            "sync-smb1-state".to_string(),
            rom_path.to_string_lossy().into_owned(),
            "control.nesreplay".to_string(),
            "0".to_string(),
            "0".to_string(),
            "2".to_string(),
        ];
        let options = parse_smb1_state_sync_options(&args).expect("state-sync options parse");
        validate_smb1_state_sync_source(&loaded, options).expect("synthetic source is valid");
        let checkpoint = machine_at_replay_frame_with_frame_driver(
            test_machine(),
            &loaded.replay,
            0,
            2_000_000,
            options.frame_driver,
        )
        .expect("synthetic branch checkpoint materializes");
        let run = run_smb1_state_sync_search(checkpoint, &loaded, options)
            .expect("synthetic state-sync search runs");
        let evaluation =
            evaluate_smb1_state_sync_candidate(&args, &loaded, rom_sha256, options, &run);
        let _ = std::fs::remove_file(&rom_path);
        let evaluation = evaluation.expect("synthetic candidate independently replays");

        assert_eq!(evaluation.selected_frame, 2);
        assert!(evaluation.selected_progress.exact_state_match);
        assert_eq!(
            evaluation.independently_replayed_exact_match,
            Smb1StateSyncMatch::Match
        );
        assert_eq!(
            evaluation.candidate_prefix_legal_through_selected_frame,
            Smb1StateSyncMatch::Match
        );
        assert_eq!(
            evaluation.candidate_full_replay_legal,
            Smb1StateSyncMatch::Match
        );
        assert!(evaluation.accepted);
        assert!(evaluation.remaining_violations.is_empty());
        assert_eq!(evaluation.next_unresolved_violation_frame, None);
        assert!(evaluation.candidate_source_sha256.is_some());
        assert_eq!(evaluation.candidate_replay_path, None);
    }

    #[test]
    fn state_sync_ram_difference_evidence_names_exact_addresses() {
        let mut candidate = [0_u8; 8];
        let mut reference = [0_u8; 8];
        candidate[2] = 7;
        reference[2] = 3;
        reference[6] = 9;

        let differences = state_sync_ram_differences(&candidate, &reference);
        assert_eq!(differences.len(), 2);
        assert_eq!(differences[0].address, 2);
        assert_eq!(differences[0].address_hex, "0x0002");
        assert_eq!(differences[0].candidate, 7);
        assert_eq!(differences[0].reference, 3);
        assert_eq!(differences[1].address, 6);
        assert_eq!(differences[1].candidate, 0);
        assert_eq!(differences[1].reference, 9);
    }

    #[test]
    fn catalog_baseline_workers_are_bounded_and_default_to_one() {
        let default_args = vec!["search-harness".to_string(), "catalog-smb1".to_string()];
        assert_eq!(
            parse_smb1_catalog_workers(&default_args).expect("default workers"),
            1
        );

        let parallel_args = vec![
            "search-harness".to_string(),
            "catalog-smb1".to_string(),
            "--baseline-workers=4".to_string(),
        ];
        assert_eq!(
            parse_smb1_catalog_workers(&parallel_args).expect("parallel workers"),
            4
        );

        for invalid in ["0", "9", "not-a-number"] {
            let args = vec![
                "search-harness".to_string(),
                "catalog-smb1".to_string(),
                "--baseline-workers".to_string(),
                invalid.to_string(),
            ];
            assert!(
                parse_smb1_catalog_workers(&args).is_err(),
                "worker value {invalid} must fail"
            );
        }
    }

    #[test]
    fn sweep_probe_bound_is_optional_and_cannot_end_before_requested_window() {
        let mut args = vec![
            "search-harness".to_string(),
            "sweep-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "16400".to_string(),
            "16600".to_string(),
            "1".to_string(),
            "--level".to_string(),
            "7:3".to_string(),
            "--probe-end-frame".to_string(),
            "16600".to_string(),
        ];
        let options = parse_smb1_sweep_options(&args).expect("probe bound parses");
        assert_eq!(options.probe_end_frame, Some(16_600));

        args[10] = "16599".to_string();
        let Err(error) = parse_smb1_sweep_options(&args) else {
            panic!("short probe must fail");
        };
        assert!(error.contains("must cover the requested sweep end frame"));
    }

    #[test]
    fn adaptive_window_policy_parses_and_relaxes_linear_window_count_guard() {
        let base = vec![
            "search-harness".to_string(),
            "sweep-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "3980".to_string(),
            "4100".to_string(),
            "1".to_string(),
            "--level".to_string(),
            "3:0".to_string(),
            "--stride".to_string(),
            "1".to_string(),
            "--window-policy".to_string(),
            "adaptive-hotspot".to_string(),
            "--min-window-separation".to_string(),
            "8".to_string(),
            "--max-windows".to_string(),
            "4".to_string(),
        ];
        let options = parse_smb1_sweep_options(&base).expect("adaptive policy parses");
        assert_eq!(options.window_policy, Smb1WindowPolicy::AdaptiveHotspot);
        assert_eq!(options.min_window_separation, 8);

        let mut invalid = base;
        invalid[12] = "unknown".to_string();
        assert!(parse_smb1_sweep_options(&invalid).is_err());
    }

    #[test]
    fn frontier_window_policy_is_propagated_to_the_sweep_scheduler() {
        let mut args = vec![
            "search-harness".to_string(),
            "frontier-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "3980".to_string(),
            "4100".to_string(),
            "1".to_string(),
            "--level".to_string(),
            "3:0".to_string(),
            "--stride".to_string(),
            "4".to_string(),
            "--window-policy".to_string(),
            "adaptive-hotspot".to_string(),
            "--min-window-separation".to_string(),
            "8".to_string(),
        ];
        let options = parse_smb1_frontier_options(&args).expect("frontier policy parses");
        assert_eq!(options.window_policy, Smb1WindowPolicy::AdaptiveHotspot);
        assert_eq!(options.min_window_separation, 8);
        let sweep = frontier_sweep_options(&options);
        assert_eq!(sweep.window_policy, Smb1WindowPolicy::AdaptiveHotspot);
        assert_eq!(sweep.min_window_separation, 8);

        args[12] = "unsupported".to_string();
        assert!(parse_smb1_frontier_options(&args).is_err());
        args[12] = "adaptive-hotspot".to_string();
        args[14] = "0".to_string();
        assert!(parse_smb1_frontier_options(&args).is_err());
    }

    #[test]
    fn smb1_waypoint_option_is_typed_and_fail_closed() {
        let base = vec![
            "search-harness".to_string(),
            "search-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "15222".to_string(),
            "8".to_string(),
            "--level".to_string(),
            "7:3".to_string(),
            "--waypoint".to_string(),
            "flying-fish".to_string(),
        ];
        let options = parse_smb1_search_options(&base).expect("fish waypoint parses");
        assert_eq!(
            options.waypoint,
            Some(Smb1WaypointProfile::flying_cheep_cheep(Smb1LevelIdentity {
                world: 7,
                area: 3,
            }))
        );

        let mut alias = base.clone();
        alias[9] = "flying-cheep-cheep".to_string();
        assert!(parse_smb1_search_options(&alias)
            .expect("explicit ROM object name parses")
            .waypoint
            .is_some());

        let mut ram_pointer = base.clone();
        ram_pointer[9] = "ram-area-pointer:$3c".to_string();
        assert_eq!(
            parse_smb1_search_options(&ram_pointer)
                .expect("RAM area-pointer waypoint parses")
                .waypoint,
            Some(Smb1WaypointProfile::ram_area_pointer(
                Smb1LevelIdentity { world: 7, area: 3 },
                0x3c,
            ))
        );

        let mut post_latch = base.clone();
        post_latch[9] = "flagpole-post-latch:$a4:a5".to_string();
        assert_eq!(
            parse_smb1_search_options(&post_latch)
                .expect("post-latch waypoint parses")
                .waypoint,
            Some(Smb1WaypointProfile::flagpole_post_latch(
                Smb1LevelIdentity { world: 7, area: 3 },
                0xa4,
                0xa5,
            ))
        );

        let mut malformed_post_latch = base.clone();
        malformed_post_latch[9] = "flagpole-post-latch:a4".to_string();
        assert!(parse_smb1_search_options(&malformed_post_latch).is_err());

        let mut gate_open = base.clone();
        gate_open[9] = "flagpole-gate-open".to_string();
        assert_eq!(
            parse_smb1_search_options(&gate_open)
                .expect("flagpole gate waypoint parses")
                .waypoint,
            Some(Smb1WaypointProfile::flagpole_gate_open(Smb1LevelIdentity {
                world: 7,
                area: 3
            },))
        );

        let mut invalid = base;
        invalid[9] = "flagpole".to_string();
        let Err(error) = parse_smb1_search_options(&invalid) else {
            panic!("unknown waypoint must fail closed")
        };
        assert!(error.contains("supported values are flying-fish"));
    }

    #[test]
    fn smb1_result_boundary_defaults_and_fails_closed() {
        let level = Smb1LevelIdentity { world: 7, area: 1 };
        assert_eq!(
            parse_smb1_result_boundary(&[], level).expect("default boundary"),
            Smb1ResultBoundary::FlagContact
        );
        assert_eq!(
            parse_smb1_result_boundary(
                &["--result-boundary=course-transition".to_string()],
                level,
            )
            .expect("transition boundary"),
            Smb1ResultBoundary::CourseTransition
        );
        assert!(parse_smb1_result_boundary(
            &[
                "--result-boundary".to_string(),
                "course-transition".to_string(),
                "--result-boundary=flag-contact".to_string(),
            ],
            level,
        )
        .expect_err("duplicate boundary must fail")
        .contains("only once"));
        assert!(
            parse_smb1_result_boundary(&["--result-boundary=unknown".to_string()], level,).is_err()
        );
        assert!(parse_smb1_result_boundary(
            &["--result-boundary=course-transition".to_string()],
            Smb1LevelIdentity { world: 7, area: 3 },
        )
        .expect_err("final-victory level has no next-course boundary")
        .contains("incompatible"));
    }

    #[test]
    fn checkpoint_prefilter_requires_a_complete_strict_improvement() {
        assert!(checkpoint_candidate_can_beat_baseline(&comparison(
            Some(-1),
            true,
            true
        )));
        assert!(!checkpoint_candidate_can_beat_baseline(&comparison(
            Some(0),
            true,
            true
        )));
        assert!(!checkpoint_candidate_can_beat_baseline(&comparison(
            Some(1),
            true,
            true
        )));
        assert!(!checkpoint_candidate_can_beat_baseline(&comparison(
            None, true, true
        )));
        assert!(!checkpoint_candidate_can_beat_baseline(&comparison(
            Some(-1),
            false,
            false
        )));
    }

    #[test]
    fn transition_promotion_does_not_require_a_known_contact_subclass() {
        let mut transition = comparison(Some(-1), true, true);
        transition.baseline_result_boundary = Smb1ResultBoundary::CourseTransition;
        transition.candidate_result_boundary = Smb1ResultBoundary::CourseTransition;
        transition.evidence.flagpole_glitch_kind_classified = false;
        assert!(comparison_record_eligible(&transition));
        assert_eq!(
            checkpoint_promotion_reason(&transition),
            SMB1_PROMOTION_SKIPPED_DELTA_NON_NEGATIVE
        );

        let mut contact = transition;
        contact.baseline_result_boundary = Smb1ResultBoundary::FlagContact;
        contact.candidate_result_boundary = Smb1ResultBoundary::FlagContact;
        assert!(!comparison_record_eligible(&contact));
        assert_eq!(
            checkpoint_promotion_reason(&contact),
            SMB1_PROMOTION_SKIPPED_NOT_COMPARABLE
        );
    }

    #[test]
    fn checkpoint_prefilter_reason_codes_distinguish_skip_causes() {
        assert_eq!(
            checkpoint_promotion_reason(&comparison(Some(0), true, true)),
            SMB1_PROMOTION_SKIPPED_DELTA_NON_NEGATIVE
        );
        assert_eq!(
            checkpoint_promotion_reason(&comparison(Some(-1), false, false)),
            SMB1_PROMOTION_SKIPPED_NOT_COMPARABLE
        );
    }

    #[test]
    fn checkpoint_prefilter_distinguishes_bounded_and_unfinished_candidates() {
        let comparison = comparison(None, false, false);
        let mut bounded = test_frontier_timing(None);
        bounded.termination_reason = "evaluation_bound_reached";
        assert_eq!(
            checkpoint_promotion_reason_with_timing(&bounded, &comparison),
            SMB1_PROMOTION_SKIPPED_EVALUATION_BOUND
        );

        let unfinished = test_frontier_timing(None);
        assert_eq!(
            checkpoint_promotion_reason_with_timing(&unfinished, &comparison),
            SMB1_PROMOTION_SKIPPED_ENDPOINT_NOT_REACHED
        );

        let mut completed = test_frontier_timing(None);
        completed.termination_reason = "finish_observed";
        completed.endpoint_frame = Some(123);
        assert_eq!(
            checkpoint_promotion_reason_with_timing(&completed, &comparison),
            SMB1_PROMOTION_SKIPPED_NOT_COMPARABLE
        );
    }

    #[test]
    fn sub_rule_improvement_is_retained_but_not_promoted_as_a_record() {
        let mut comparison = comparison(Some(-1), true, true);
        comparison.candidate_minus_baseline_rule_adjusted_frames = Some(0);
        assert!(checkpoint_candidate_can_beat_baseline(&comparison));
        assert_eq!(
            checkpoint_promotion_reason(&comparison),
            SMB1_PROMOTION_SKIPPED_SUB_RULE_ONLY
        );
        assert!(comparison_is_sub_rule_only(&comparison));
        let reason = smb1_record_reason(&comparison, Some(-1), false);
        assert!(reason.contains("same effective frame-rule slot"));
    }

    #[test]
    fn sweep_preflight_rejects_frames_before_level_start() {
        let error = validate_smb1_sweep_bounds(3_976, 4_008, Some(3_980), 17_882)
            .expect_err("pre-level sweep window must be rejected");
        assert!(error.contains("precedes target level start frame 3980"));
    }

    #[test]
    fn sweep_preflight_rejects_frames_past_source_length() {
        let error = validate_smb1_sweep_bounds(3_980, 17_883, Some(3_980), 17_882)
            .expect_err("past-end sweep window must be rejected");
        assert!(error.contains("exceeds baseline input length 17882"));
    }

    #[test]
    fn sweep_preflight_accepts_complete_level_window() {
        validate_smb1_sweep_bounds(3_980, 4_008, Some(3_980), 17_882).expect("valid sweep window");
    }

    #[test]
    fn headless_video_is_opt_in_and_reported() {
        let base = vec![
            "search-harness".to_string(),
            "search-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "3980".to_string(),
            "8".to_string(),
            "--level".to_string(),
            "3:0".to_string(),
        ];
        let mut headless = base.clone();
        headless.push("--headless-video".to_string());

        assert!(!headless_video_requested(&base));
        assert!(headless_video_requested(&headless));
        assert_eq!(video_output_mode(false), VIDEO_OUTPUT_ENABLED);
        assert_eq!(video_output_mode(true), VIDEO_OUTPUT_HEADLESS);

        let default_options = parse_smb1_search_options(&base).expect("default options");
        let headless_options = parse_smb1_search_options(&headless).expect("headless options");
        assert!(!default_options.headless_video);
        assert!(headless_options.headless_video);
        assert_eq!(default_options.depth, headless_options.depth);
        assert_eq!(default_options.beam_width, headless_options.beam_width);
    }

    #[test]
    fn exploration_slots_are_bounded_by_the_requested_beam() {
        let args = vec![
            "search-harness".to_string(),
            "search-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "3980".to_string(),
            "8".to_string(),
            "--exploration-slots".to_string(),
            "2".to_string(),
        ];
        assert_eq!(parse_exploration_slots(&args, 4).expect("valid slots"), 2);
        assert!(parse_exploration_slots(&args, 1)
            .expect_err("slots above beam must fail")
            .contains("cannot exceed beam width"));
    }

    #[test]
    fn candidate_rank_is_one_based_and_optional() {
        let base_args = vec![
            "search-harness".to_string(),
            "search-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "4172".to_string(),
            "8".to_string(),
        ];
        assert_eq!(
            parse_candidate_rank(&base_args).expect("rank is optional"),
            None
        );

        let mut rank_args = base_args.clone();
        rank_args.extend(["--candidate-rank".to_string(), "2".to_string()]);
        assert_eq!(
            parse_candidate_rank(&rank_args).expect("positive rank parses"),
            Some(2)
        );

        let mut zero_args = base_args.clone();
        zero_args.extend(["--candidate-rank".to_string(), "0".to_string()]);
        assert!(parse_candidate_rank(&zero_args)
            .expect_err("zero is not one-based")
            .contains("one-based"));
    }

    #[test]
    fn candidate_rank_selection_maps_one_based_rank_and_rejects_missing_rank() {
        assert_eq!(
            candidate_rank_index([1, 2, 3].into_iter(), 2, 3).expect("rank is retained"),
            1
        );
        assert!(candidate_rank_index([1, 2, 3].into_iter(), 4, 3)
            .expect_err("missing rank must fail")
            .contains("not retained"));
    }

    #[test]
    fn candidate_input_evidence_preserves_absolute_frames_and_legality() {
        let inputs = [
            FrameInput::new(ControllerButton::B | ControllerButton::RIGHT, 0),
            FrameInput::new(ControllerButton::LEFT | ControllerButton::RIGHT, 0),
        ];
        let evidence = smb1_input_evidence(&inputs, 4_172, LegalityMode::PHYSICAL_CONTROLLER);
        assert_eq!(evidence[0].replacement_index, 0);
        assert_eq!(evidence[0].absolute_frame, 4_172);
        assert_eq!(evidence[0].port1_buttons, vec!["B", "Right"]);
        assert!(evidence[0].legal_under_policy);
        assert_eq!(evidence[1].absolute_frame, 4_173);
        assert_eq!(evidence[1].port1_buttons, vec!["Left", "Right"]);
        assert!(!evidence[1].legal_under_policy);
    }

    #[test]
    fn frontier_route_slots_are_positive_bounded_and_beam_limited() {
        let base_args = vec![
            "search-harness".to_string(),
            "frontier-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "4172".to_string(),
            "5280".to_string(),
            "16".to_string(),
        ];
        assert_eq!(
            parse_route_slots(&base_args, 8).expect("default route slot"),
            1
        );

        let mut route_args = base_args.clone();
        route_args.extend(["--route-slots".to_string(), "4".to_string()]);
        assert_eq!(
            parse_route_slots(&route_args, 8).expect("bounded route slots"),
            4
        );

        let mut zero_args = base_args.clone();
        zero_args.extend(["--route-slots".to_string(), "0".to_string()]);
        assert!(parse_route_slots(&zero_args, 8)
            .expect_err("zero route slots must fail")
            .contains("from 1"));

        let mut wide_args = base_args.clone();
        wide_args.extend(["--route-slots".to_string(), "9".to_string()]);
        assert!(parse_route_slots(&wide_args, 16)
            .expect_err("route slot cap must fail")
            .contains('8'));
        assert!(parse_route_slots(&route_args, 2)
            .expect_err("route slots above beam must fail")
            .contains("cannot exceed beam"));

        assert_eq!(
            parse_route_fanout(&base_args, 8, 1).expect("fanout defaults to route slots"),
            1
        );
        let mut fanout_args = route_args.clone();
        fanout_args.extend(["--route-fanout".to_string(), "6".to_string()]);
        assert_eq!(
            parse_route_fanout(&fanout_args, 8, 4).expect("fanout is bounded by beam"),
            6
        );
        let mut narrow_fanout_args = route_args.clone();
        narrow_fanout_args.extend(["--route-fanout".to_string(), "3".to_string()]);
        assert!(parse_route_fanout(&narrow_fanout_args, 8, 4)
            .expect_err("fanout below route slots must fail")
            .contains("cannot be less than route slots"));
        let mut wide_fanout_args = route_args;
        wide_fanout_args.extend(["--route-fanout".to_string(), "9".to_string()]);
        assert!(parse_route_fanout(&wide_fanout_args, 8, 4)
            .expect_err("fanout above beam must fail")
            .contains("cannot exceed beam width"));
    }

    #[test]
    fn frontier_route_policy_parses_and_validates_target_finish() {
        let base_args = vec![
            "search-harness".to_string(),
            "frontier-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "5120".to_string(),
            "5200".to_string(),
            "16".to_string(),
        ];
        assert_eq!(
            parse_frontier_route_policy(&base_args)
                .expect("balanced is the default")
                .as_str(),
            "balanced"
        );
        let mut target_args = base_args.clone();
        target_args.extend([
            "--route-policy".to_string(),
            "target-finish-first".to_string(),
        ]);
        assert_eq!(
            parse_frontier_route_policy(&target_args)
                .expect("target-first policy parses")
                .as_str(),
            "target-finish-first"
        );
        let mut invalid_args = base_args;
        invalid_args.extend(["--route-policy".to_string(), "unknown".to_string()]);
        assert!(parse_frontier_route_policy(&invalid_args)
            .expect_err("unknown policy must fail")
            .contains("balanced or target-finish-first"));

        assert!(validate_frontier_route_policy(Smb1FrontierRoutePolicy::Balanced, None).is_ok());
        assert!(validate_frontier_route_policy(
            Smb1FrontierRoutePolicy::TargetFinishFirst,
            Some(Smb1FinishVariant::FlagpoleGlitch)
        )
        .is_ok());
        assert!(
            validate_frontier_route_policy(Smb1FrontierRoutePolicy::TargetFinishFirst, None)
                .expect_err("unknown baseline finish must fail closed")
                .contains("comparable Maru baseline")
        );
        assert!(validate_frontier_route_policy(
            Smb1FrontierRoutePolicy::TargetFinishFirst,
            Some(Smb1FinishVariant::DeathOrRestartWithoutFlagpole)
        )
        .expect_err("non-comparable baseline finish must fail closed")
        .contains("comparable Maru baseline"));
    }

    #[test]
    fn frontier_export_route_id_is_opt_in_and_requires_output() {
        let base_args = vec![
            "search-harness".to_string(),
            "frontier-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "5120".to_string(),
            "5200".to_string(),
            "8".to_string(),
            "--level".to_string(),
            "3:0".to_string(),
        ];
        assert_eq!(
            parse_smb1_frontier_options(&base_args)
                .expect("omitted export keeps the default")
                .export_route_id,
            None
        );

        let mut valid_args = base_args.clone();
        valid_args.extend([
            "--export-route-id".to_string(),
            "33".to_string(),
            "--output".to_string(),
            "route.nesreplay".to_string(),
        ]);
        assert_eq!(
            parse_smb1_frontier_options(&valid_args)
                .expect("export route ID parses with an output")
                .export_route_id,
            Some(33)
        );

        let mut missing_output_args = base_args.clone();
        missing_output_args.extend(["--export-route-id".to_string(), "33".to_string()]);
        assert!(parse_smb1_frontier_options(&missing_output_args)
            .expect_err("export without an output must fail closed")
            .contains("requires --output"));

        let mut invalid_args = base_args;
        invalid_args.extend([
            "--export-route-id".to_string(),
            "route".to_string(),
            "--output".to_string(),
            "route.nesreplay".to_string(),
        ]);
        assert!(parse_smb1_frontier_options(&invalid_args)
            .expect_err("non-numeric route ID must fail")
            .contains("export route ID is invalid"));
    }

    #[test]
    fn frontier_export_route_resolution_preserves_default_and_rejects_unknown() {
        let report = |route_id| Smb1FrontierFinalRouteReport {
            route_id,
            parent_route_id: Some(1),
            parent_candidate_rank: 1,
            input_frames: 0,
            source_sha256: String::new(),
            checkpoint_score: 0,
            checkpoint_variant: None,
            checkpoint_timing: test_frontier_timing(None),
            clean_reset_timing: test_frontier_timing(None),
            clean_reset_comparison: comparison(Some(0), true, true),
            record_candidate: false,
            record_reason: String::new(),
        };
        let reports = vec![report(7), report(33)];

        assert_eq!(
            resolve_frontier_output_route_id(Some(7), None, &reports)
                .expect("default selected route resolves"),
            Some(7)
        );
        assert_eq!(
            resolve_frontier_output_route_id(Some(7), Some(33), &reports)
                .expect("explicit export route overrides the default"),
            Some(33)
        );
        assert_eq!(
            resolve_frontier_output_route_id(None, None, &reports)
                .expect("no output route is valid"),
            None
        );
        assert!(
            resolve_frontier_output_route_id(Some(7), Some(99), &reports)
                .expect_err("unknown export route must fail closed")
                .contains("route 99 is not retained")
        );

        let output_path = std::env::temp_dir().join(format!(
            "nes-frontier-unknown-route-{}-{}.nesreplay",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock")
                .as_nanos()
        ));
        let output_path_string = output_path.to_string_lossy().into_owned();
        assert!(
            write_frontier_route_output(Some(&output_path_string), Some(99), &reports, &[])
                .expect_err("unknown route must not write an output")
                .contains("route 99 is not retained")
        );
        assert!(!output_path.exists());
    }

    #[test]
    fn frontier_max_windows_can_cap_a_wider_frame_range() {
        let args = vec![
            "search-harness".to_string(),
            "frontier-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "5120".to_string(),
            "5360".to_string(),
            "16".to_string(),
            "--level".to_string(),
            "3:0".to_string(),
            "--stride".to_string(),
            "80".to_string(),
            "--max-windows".to_string(),
            "1".to_string(),
        ];
        let options = parse_smb1_frontier_options(&args).expect("hard cap is valid");
        assert_eq!(options.max_windows, 1);
        let mut zero_args = args;
        zero_args[12] = "0".to_string();
        assert!(parse_smb1_frontier_options(&zero_args)
            .expect_err("zero max windows must fail")
            .contains("from 1"));
    }

    #[test]
    fn frontier_schedule_validation_rejects_invalid_order_and_bounds() {
        let args = vec![
            "search-harness".to_string(),
            "frontier-smb1".to_string(),
            "rom".to_string(),
            "baseline".to_string(),
            "5".to_string(),
            "30".to_string(),
            "1".to_string(),
            "--level".to_string(),
            "3:0".to_string(),
            "--max-windows".to_string(),
            "3".to_string(),
        ];
        let options = parse_smb1_frontier_options(&args).expect("frontier bounds parse");
        let scheduled = |branch_frame| Smb1ScheduledWindow {
            branch_frame,
            priority_rank: 1,
            priority_score: 0,
            hotspot_flags: Smb1HotspotFlags::default(),
            frame_rule_phase: 0,
            coverage_bucket: 0,
            hotspot_signature: Smb1HotspotSignature::default(),
        };

        assert!(validate_frontier_schedule(&options, &[scheduled(5), scheduled(12)]).is_ok());
        assert!(validate_frontier_schedule(&options, &[])
            .expect_err("empty schedule must fail")
            .contains("no branch windows"));
        assert!(validate_frontier_schedule(&options, &[scheduled(6)])
            .expect_err("unprotected start must fail")
            .contains("protect start frame"));
        assert!(validate_frontier_schedule(
            &options,
            &[scheduled(5), scheduled(12), scheduled(12)]
        )
        .expect_err("duplicate frames must fail")
        .contains("strictly ascending"));
        assert!(validate_frontier_schedule(
            &options,
            &[scheduled(5), scheduled(12), scheduled(10)]
        )
        .expect_err("descending frames must fail")
        .contains("strictly ascending"));
        assert!(
            validate_frontier_schedule(&options, &[scheduled(5), scheduled(31)])
                .expect_err("out of range frame must fail")
                .contains("outside")
        );
        assert!(validate_frontier_schedule(
            &options,
            &[scheduled(5), scheduled(12), scheduled(20), scheduled(25)]
        )
        .expect_err("schedule cap must fail")
        .contains("maximum"));
    }

    #[test]
    fn target_finish_route_order_prefers_target_then_unknown() {
        let summaries = [
            FrontierRouteSummary {
                source_sha256: [1; 32],
                candidate: FrontierCandidateSummary {
                    variant: Some(Smb1FinishVariant::FlagpoleGlitch),
                    comparable: true,
                    delta: Some(0),
                    score: 10,
                    rank: 0,
                    hotspot_signature: None,
                },
                route_id: 0,
            },
            FrontierRouteSummary {
                source_sha256: [2; 32],
                candidate: FrontierCandidateSummary {
                    variant: None,
                    comparable: false,
                    delta: None,
                    score: 1,
                    rank: 1,
                    hotspot_signature: None,
                },
                route_id: 1,
            },
            FrontierRouteSummary {
                source_sha256: [3; 32],
                candidate: FrontierCandidateSummary {
                    variant: Some(Smb1FinishVariant::NormalFlagpole),
                    comparable: false,
                    delta: Some(-6),
                    score: 2,
                    rank: 2,
                    hotspot_signature: None,
                },
                route_id: 2,
            },
        ];
        assert_eq!(
            select_frontier_route_summary_indices(
                &summaries,
                2,
                Smb1FrontierRoutePolicy::Balanced,
                Some(Smb1FinishVariant::FlagpoleGlitch),
            ),
            vec![0, 2]
        );
        assert_eq!(
            select_frontier_route_summary_indices(
                &summaries,
                2,
                Smb1FrontierRoutePolicy::TargetFinishFirst,
                Some(Smb1FinishVariant::FlagpoleGlitch),
            ),
            vec![0, 1]
        );
    }

    #[test]
    fn target_finish_policy_follows_the_loaded_baseline_variant() {
        let summaries = [
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::NormalFlagpole),
                comparable: true,
                delta: Some(2),
                score: 1,
                rank: 0,
                hotspot_signature: None,
            },
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::FlagpoleGlitch),
                comparable: true,
                delta: Some(0),
                score: 2,
                rank: 1,
                hotspot_signature: None,
            },
        ];
        assert_eq!(
            select_route_summary_indices_with_policy(
                &summaries,
                1,
                Smb1FrontierRoutePolicy::TargetFinishFirst,
                Some(Smb1FinishVariant::NormalFlagpole),
            ),
            vec![0],
            "normal flagpole is preferred only when the loaded baseline uses it"
        );
        assert_eq!(
            select_route_summary_indices_with_policy(
                &summaries,
                1,
                Smb1FrontierRoutePolicy::TargetFinishFirst,
                Some(Smb1FinishVariant::FlagpoleGlitch),
            ),
            vec![1],
            "flagpole glitch is preferred only when the loaded baseline uses it"
        );
    }

    #[test]
    fn target_finish_local_fanout_rescues_later_target_class() {
        let summaries = [
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::NormalFlagpole),
                comparable: false,
                delta: Some(-6),
                score: 1,
                rank: 0,
                hotspot_signature: None,
            },
            FrontierCandidateSummary {
                variant: None,
                comparable: false,
                delta: None,
                score: 2,
                rank: 1,
                hotspot_signature: None,
            },
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::FlagpoleGlitch),
                comparable: false,
                delta: None,
                score: 3,
                rank: 2,
                hotspot_signature: None,
            },
        ];
        assert_eq!(
            select_route_summary_indices(&summaries, 2),
            vec![0, 1],
            "balanced default preserves the existing local order"
        );
        assert_eq!(
            select_route_summary_indices_with_policy(
                &summaries,
                2,
                Smb1FrontierRoutePolicy::TargetFinishFirst,
                Some(Smb1FinishVariant::FlagpoleGlitch),
            ),
            vec![2, 1],
            "target-first local fanout exposes the later target class"
        );
    }

    #[test]
    fn frontier_candidate_selection_preserves_finish_variants() {
        let summaries = [
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::FlagpoleGlitch),
                comparable: true,
                delta: Some(0),
                score: 10,
                rank: 0,
                hotspot_signature: None,
            },
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::NormalFlagpole),
                comparable: false,
                delta: Some(-6),
                score: 5,
                rank: 1,
                hotspot_signature: None,
            },
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::FlagpoleGlitch),
                comparable: true,
                delta: Some(0),
                score: 11,
                rank: 2,
                hotspot_signature: None,
            },
            FrontierCandidateSummary {
                variant: None,
                comparable: false,
                delta: None,
                score: 1,
                rank: 3,
                hotspot_signature: None,
            },
        ];
        assert_eq!(select_route_summary_indices(&summaries, 2), vec![0, 1]);
        assert_eq!(select_route_summary_indices(&summaries, 3), vec![0, 1, 3]);
        assert_eq!(
            select_route_summary_indices(&summaries, 0),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn rare_hotspot_signature_survives_deterministic_route_pruning() {
        let signature = |world_x: u16| Smb1HotspotSignature {
            player_world_x_bucket: world_x,
            ..Smb1HotspotSignature::default()
        };
        let summaries = [
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::FlagpoleGlitch),
                comparable: true,
                delta: Some(0),
                score: 1,
                rank: 0,
                hotspot_signature: Some(signature(10)),
            },
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::NormalFlagpole),
                comparable: false,
                delta: Some(-6),
                score: 2,
                rank: 1,
                hotspot_signature: Some(signature(10)),
            },
            FrontierCandidateSummary {
                variant: None,
                comparable: false,
                delta: None,
                score: 3,
                rank: 2,
                hotspot_signature: Some(signature(99)),
            },
            FrontierCandidateSummary {
                variant: Some(Smb1FinishVariant::FinalVictory),
                comparable: true,
                delta: Some(1),
                score: 4,
                rank: 3,
                hotspot_signature: Some(signature(123)),
            },
        ];
        let selected = select_route_summary_indices(&summaries, 3);
        assert_eq!(selected.len(), 3);
        assert!(selected.contains(&0));
        assert!(selected.contains(&2));
        assert!(selected.contains(&3));
        assert!(
            !selected.contains(&1),
            "a duplicate hotspot signature must not displace a distinct rare route"
        );
    }

    fn test_frontier_timing(variant: Option<Smb1FinishVariant>) -> Smb1TimingReport {
        Smb1TimingReport {
            schema: "nes-smb1-timing",
            profile_version: 1,
            rom_sha256: String::new(),
            source_sha256: String::new(),
            initial_state_provenance: Smb1InitialStateProvenance::clean_reset(None),
            validation_scope: "checkpoint-segment",
            checkpoint: None,
            input_frames: 0,
            executed_frames: 0,
            evaluation_bound_frame: None,
            termination_reason: "test",
            legality_mode: "strict-no-contradictory-directions".to_string(),
            frame_phase: FrameDriverConfig::default().phase_summary(),
            target_level: None,
            endpoint_profile: search_harness::Smb1EndpointProfile::Flagpole,
            result_boundary: Smb1ResultBoundary::FlagContact,
            level_start_frame: None,
            endpoint_frame: None,
            flag_touch_frame: None,
            frames_from_level_start_to_flag: None,
            frames_from_level_start_to_endpoint: None,
            frame_rule_timing: None,
            level_start_milestone: None,
            flag_touch_milestone: None,
            endpoint_milestone: None,
            finish_variant: variant,
            finish_evidence: None,
            exit_phase_evidence: None,
            endpoint_object_evidence: None,
            fish_interactions: search_harness::Smb1FishInteractionSummary::default(),
            cpu_cycles_from_level_start_to_flag: None,
            ppu_dots_from_level_start_to_flag: None,
            cpu_cycles_from_level_start_to_endpoint: None,
            ppu_dots_from_level_start_to_endpoint: None,
            level_start_state: None,
            flag_touch_state: None,
            endpoint_state: None,
            final_state: Smb1FrameState::default(),
            engine_subroutines_seen: Vec::new(),
            routine_transitions: Vec::new(),
            sampled_states: Vec::new(),
            start_trigger: "test",
            finish_trigger: "test",
        }
    }

    #[test]
    fn frontier_route_selection_deduplicates_inputs_and_preserves_lineage() {
        let route = |route_id,
                     source_sha256,
                     parent_route_id,
                     parent_candidate_rank,
                     variant,
                     comparable,
                     delta,
                     score| Smb1FrontierRoute {
            route_id,
            parent_route_id,
            parent_candidate_rank,
            replay: nes_core::Replay::new(nes_core::ReplayHeader::default(), Vec::new()),
            source_sha256,
            checkpoint_timing: test_frontier_timing(variant),
            checkpoint_delta: delta,
            checkpoint_comparable: comparable,
            checkpoint_score: score,
            checkpoint_variant: variant,
            checkpoint_hotspot_signature: Smb1HotspotSignature::default(),
            execution_checkpoint: None,
            execution_checkpoint_frame: 0,
            execution_checkpoint_identity: None,
        };
        let routes = vec![
            route(
                3,
                [1; 32],
                Some(11),
                2,
                Some(Smb1FinishVariant::FlagpoleGlitch),
                true,
                Some(0),
                10,
            ),
            route(
                4,
                [1; 32],
                Some(12),
                3,
                Some(Smb1FinishVariant::NormalFlagpole),
                false,
                Some(-6),
                1,
            ),
            route(
                5,
                [2; 32],
                Some(13),
                4,
                Some(Smb1FinishVariant::NormalFlagpole),
                false,
                Some(-5),
                2,
            ),
        ];
        let selected = select_route_frontier(&routes, 2, Smb1FrontierRoutePolicy::Balanced, None);
        assert_eq!(
            selected
                .iter()
                .map(|route| route.route_id)
                .collect::<Vec<_>>(),
            vec![3, 5]
        );
        assert_eq!(selected[0].parent_route_id, Some(11));
        assert_eq!(selected[0].parent_candidate_rank, 2);
        assert_eq!(selected[1].parent_route_id, Some(13));
        assert_eq!(selected[1].parent_candidate_rank, 4);
        assert!(selected.len() <= 2);
    }

    #[test]
    fn incremental_checkpoint_matches_reset_materialization_with_startup() {
        let replay = nes_core::Replay::new(
            nes_core::ReplayHeader {
                legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
                startup_frame_count: 2,
                ..nes_core::ReplayHeader::default()
            },
            vec![
                FrameInput::new(ControllerButton::RIGHT, 0),
                FrameInput::new(ControllerButton::B, 0),
                FrameInput::new(ControllerButton::A | ControllerButton::RIGHT, 0),
                FrameInput::new(0, 0),
                FrameInput::new(ControllerButton::DOWN, 0),
                FrameInput::new(ControllerButton::LEFT | ControllerButton::B, 0),
            ],
        );
        let mut cursor =
            search_harness::machine_at_replay_frame(test_machine(), &replay, 2, 2_000_000)
                .expect("initial checkpoint");
        advance_smb1_checkpoint(
            &mut cursor,
            &replay,
            2,
            5,
            2_000_000,
            FrameDriverConfig::default(),
        )
        .expect("advance checkpoint");
        let independently_materialized =
            search_harness::machine_at_replay_frame(test_machine(), &replay, 5, 2_000_000)
                .expect("independent checkpoint");
        assert_eq!(cursor.state.ppu.frame, 5);
        assert_eq!(cursor, independently_materialized);
        assert_eq!(
            cursor.state.cpu.instructions,
            independently_materialized.state.cpu.instructions
        );
        let cursor_identity = smb1_checkpoint_identity(
            &cursor,
            &[0; 32],
            &[1; 32],
            Smb1LevelIdentity { world: 0, area: 0 },
            LegalityMode::PHYSICAL_CONTROLLER,
        );
        let independent_identity = smb1_checkpoint_identity(
            &independently_materialized,
            &[0; 32],
            &[1; 32],
            Smb1LevelIdentity { world: 0, area: 0 },
            LegalityMode::PHYSICAL_CONTROLLER,
        );
        assert_eq!(cursor_identity, independent_identity);
        cursor.state.ppu.frame = 4;
        assert!(advance_smb1_checkpoint(
            &mut cursor,
            &replay,
            5,
            5,
            2_000_000,
            FrameDriverConfig::default(),
        )
        .is_err());
        assert!(advance_smb1_checkpoint(
            &mut cursor,
            &replay,
            5,
            4,
            2_000_000,
            FrameDriverConfig::default(),
        )
        .is_err());
    }

    #[test]
    fn incremental_checkpoint_matches_reset_materialization_with_post_boundary_phase() {
        let replay = nes_core::Replay::new(
            nes_core::ReplayHeader {
                legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
                startup_frame_count: 1,
                ..nes_core::ReplayHeader::default()
            },
            vec![
                FrameInput::new(ControllerButton::RIGHT, 0),
                FrameInput::new(ControllerButton::B, 0),
                FrameInput::new(ControllerButton::A | ControllerButton::RIGHT, 0),
                FrameInput::new(0, 0),
                FrameInput::new(ControllerButton::DOWN, 0),
            ],
        );
        let phase = FrameDriverConfig::after_boundary(20, 0).expect("valid phase");
        let mut cursor = search_harness::machine_at_replay_frame_with_frame_driver(
            test_machine(),
            &replay,
            1,
            2_000_000,
            phase,
        )
        .expect("phase checkpoint");
        advance_smb1_checkpoint(&mut cursor, &replay, 1, 4, 2_000_000, phase)
            .expect("phase cursor advance");
        let independently_materialized = search_harness::machine_at_replay_frame_with_frame_driver(
            test_machine(),
            &replay,
            4,
            2_000_000,
            phase,
        )
        .expect("independent phase checkpoint");
        assert_eq!(cursor, independently_materialized);
        assert_eq!(cursor.state.ppu.frame, 4);
        assert_eq!(cursor.state.ppu.scanline, 20);
        assert!((cursor.state.ppu.scanline, cursor.state.ppu.dot) >= (20, 0));
    }

    #[test]
    fn frontier_checkpoint_validation_rejects_frame_and_route_hash_drift() {
        let replay = nes_core::Replay::new(
            nes_core::ReplayHeader {
                legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
                startup_frame_count: 1,
                ..nes_core::ReplayHeader::default()
            },
            vec![
                FrameInput::new(ControllerButton::RIGHT, 0),
                FrameInput::new(ControllerButton::B, 0),
                FrameInput::new(0, 0),
                FrameInput::new(ControllerButton::LEFT, 0),
            ],
        );
        let checkpoint =
            search_harness::machine_at_replay_frame(test_machine(), &replay, 2, 2_000_000)
                .expect("checkpoint");
        let source_sha256 = nes_cartridge::sha256::sha256(&replay.encode());
        let rom_sha256 = [4; 32];
        let target_level = Smb1LevelIdentity { world: 3, area: 0 };
        let mode = LegalityMode::PHYSICAL_CONTROLLER;
        let mut route = Smb1FrontierRoute {
            route_id: 7,
            parent_route_id: Some(1),
            parent_candidate_rank: 1,
            replay,
            source_sha256,
            checkpoint_timing: test_frontier_timing(Some(Smb1FinishVariant::FlagpoleGlitch)),
            checkpoint_delta: Some(0),
            checkpoint_comparable: true,
            checkpoint_score: 0,
            checkpoint_variant: Some(Smb1FinishVariant::FlagpoleGlitch),
            checkpoint_hotspot_signature: Smb1HotspotSignature::default(),
            execution_checkpoint: Some(checkpoint.clone()),
            execution_checkpoint_frame: 2,
            execution_checkpoint_identity: Some(smb1_checkpoint_identity(
                &checkpoint,
                &rom_sha256,
                &source_sha256,
                target_level,
                mode,
            )),
        };
        validate_frontier_route_checkpoint(&route, &rom_sha256, target_level, mode, 2)
            .expect("fresh route checkpoint validates");

        route.execution_checkpoint_frame = 1;
        assert!(
            validate_frontier_route_checkpoint(&route, &rom_sha256, target_level, mode, 2,)
                .expect_err("frame drift must fail closed")
                .contains("checkpoint frame mismatch")
        );
        route.execution_checkpoint_frame = 2;
        route.source_sha256[0] ^= 1;
        assert!(
            validate_frontier_route_checkpoint(&route, &rom_sha256, target_level, mode, 2,)
                .expect_err("route hash drift must fail closed")
                .contains("source hash mismatch")
        );
    }

    #[test]
    fn smb1_reference_indexing_is_absolute_and_fail_closed() {
        let reference_states = [
            Smb1FrameState {
                frame: 4_008,
                ..Default::default()
            },
            Smb1FrameState {
                frame: 4_009,
                ..Default::default()
            },
        ];
        assert_eq!(
            reference_state_for_frame(4_008, 4_008, &reference_states),
            Some(&reference_states[0])
        );
        assert_eq!(
            reference_state_for_frame(4_009, 4_008, &reference_states),
            Some(&reference_states[1])
        );
        assert!(reference_state_for_frame(4_007, 4_008, &reference_states).is_none());
        assert!(reference_state_for_frame(4_010, 4_008, &reference_states).is_none());
    }
}
