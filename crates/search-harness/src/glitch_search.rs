//! General coverage- and corruption-guided dynamic glitch search for NES ROMs.
//!
//! Driven entirely by static targets extracted from [`crate::glitch_scan`] and
//! dynamic runtime observations — with zero game-specific addresses, frame
//! numbers, or inputs. The search tracks:
//!
//! 1. **Buffer pressure:** new high effective index offsets on statically
//!    flagged unsafe RAM stores.
//! 2. **Memory corruption (Level b):** out-of-bounds writes past a store's
//!    inferred extent, novel `(writer_pc, ram_addr)` pairs, and baseline-unseen
//!    values on statically discovered index or dispatch-selector RAM cells.
//! 3. **Writable RAM execution (Level c-1):** CPU opcode fetches from internal
//!    RAM (`$0000-$1FFF`).
//! 4. **Controller-data execution (Level c-2):** CPU opcode fetches from RAM
//!    addresses dynamically identified as receiving data from `$4016`/`$4017`.
//!
//! Every reported witness is independently verified by replaying from power-on
//! on a fresh [`NesMachine`]. "Nothing found" reports include explicit coverage
//! metrics and a list of what was not covered.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Instant;

use nes_cartridge::Cartridge;
use nes_core::{
    AddressMode, BusAccessKind, ControllerButton, ExecutionEngine, FrameInput, LegalityMode,
    NesMachine, NesState, Operation, Replay, ReplayHeader,
};
use serde::Serialize;

use crate::frame_driver::{run_frame_with_phase, FrameDriverConfig};
use crate::glitch_scan::{scan_ram_glitches_for_image, GlitchScanReport, RamAddressingKind};
use crate::prg_decode::PrgImage;
use crate::{parallel, validate_inputs};

/// Stable JSON schema identifier for the dynamic glitch search report.
pub const GLITCH_SEARCH_SCHEMA: &str = "nes-glitch-search";

/// Current schema version for [`GlitchSearchReport`].
pub const GLITCH_SEARCH_SCHEMA_VERSION: u32 = 1;

/// Episodes that share one view of the corpus before results are merged.
///
/// Later episodes build on merged results, so this must not depend on the
/// worker count: the same seed and episode count must give the same search on
/// any machine.
const EPISODES_PER_BATCH: usize = 48;

/// Highest milestone level reached during a dynamic glitch search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GlitchAchievementLevel {
    /// No out-of-bounds corruption or code execution witnessed in budget.
    None,
    /// Static scan flagged unsafe writes, but dynamic search found no trigger.
    StaticOnly,
    /// Concrete inputs caused out-of-bounds RAM corruption or index/selector anomaly.
    CorruptionWitnessed,
    /// Concrete inputs reached opcode execution inside writable internal RAM.
    RamExecutionWitnessed,
    /// Concrete inputs reached opcode execution of controller-input RAM bytes.
    ControllerExecutionWitnessed,
}

impl GlitchAchievementLevel {
    /// Short human-readable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::StaticOnly => "level_a_static_unsafe_write",
            Self::CorruptionWitnessed => "level_b_corruption_witnessed",
            Self::RamExecutionWitnessed => "level_c_ram_execution_witnessed",
            Self::ControllerExecutionWitnessed => "level_c_controller_execution_witnessed",
        }
    }
}

/// Configuration for one seeded, bounded [`run_glitch_search`] invocation.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct GlitchSearchConfig {
    /// Deterministic PRNG seed controlling all mutation schedules.
    pub seed: u64,
    /// Hard wall-clock budget in seconds (checked between deterministic batches).
    pub max_seconds: f64,
    /// Maximum number of mutation episodes to run (0 = bounded by `max_seconds` only).
    pub max_episodes: usize,
    /// Maximum number of emulated frames across all episodes (0 = unbounded).
    pub max_total_frames: u64,
    /// Maximum rollout frames appended per episode.
    pub rollout_frames: usize,
    /// Maximum total frames appended beyond the starting checkpoint.
    pub max_horizon_frames: usize,
    /// Per-frame CPU instruction safety cap.
    pub instruction_limit_per_frame: u64,
    /// Physical-controller vs permissive-raw-bits legality policy.
    pub legality_mode: LegalityMode,
    /// Whether to include Port 2 inputs during mutations.
    pub allow_p2: bool,
    /// Whether to include `Start` and `Select` in generated mutations.
    pub allow_start_select: bool,
    /// Maximum corpus snapshots retained in memory.
    pub max_corpus_size: usize,
    /// Optional span of frames past `start_frame` along a supplied movie to
    /// profile as baseline and seed into the initial corpus (`0` = single
    /// checkpoint at `start_frame`).
    pub seed_span_frames: usize,
    /// Stride in frames between movie checkpoints when `seed_span_frames > 0`.
    pub seed_stride_frames: usize,
    /// Stop early as soon as controller-data execution is verified.
    pub stop_on_controller_exec: bool,
    /// Stop early as soon as any writable RAM execution is verified.
    pub stop_on_ram_exec: bool,
    /// Frame handoff phase.
    pub frame_driver: FrameDriverConfig,
    /// Execution engine for search workers (verification always uses interpreter).
    pub execution_engine: ExecutionEngine,
}

impl Default for GlitchSearchConfig {
    fn default() -> Self {
        Self {
            seed: 0x5EED_CAFE_1234_5678,
            max_seconds: 30.0,
            max_episodes: 0,
            max_total_frames: 0,
            rollout_frames: 96,
            max_horizon_frames: 300,
            instruction_limit_per_frame: 200_000,
            legality_mode: LegalityMode::StrictNoContradictoryDirections,
            allow_p2: false,
            allow_start_select: true,
            max_corpus_size: 160,
            seed_span_frames: 0,
            seed_stride_frames: 30,
            stop_on_controller_exec: true,
            stop_on_ram_exec: false,
            frame_driver: FrameDriverConfig::exact_boundary(),
            execution_engine: ExecutionEngine::Interpreter,
        }
    }
}

/// One independently verified glitch witness event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GlitchWitness {
    /// Classification (`"oob_ram_write"`, `"index_or_selector_anomaly"`,
    /// `"ram_execution"`, `"controller_execution"`).
    pub kind: &'static str,
    /// Absolute input frame index from power-on (including startup frames).
    pub absolute_frame: usize,
    /// Frame offset relative to the starting checkpoint.
    pub relative_frame: usize,
    /// PC of the triggering instruction.
    pub pc: u16,
    /// Target RAM address written or executed.
    pub address: u16,
    /// Value written (or opcode fetched on execution witnesses).
    pub value: u8,
    /// Effective index offset for out-of-bounds store witnesses.
    pub offset: Option<u16>,
    /// Inferred buffer extent for out-of-bounds store witnesses.
    pub inferred_extent: Option<u16>,
    /// Whether independent replay from power-on on a fresh interpreter confirmed this witness.
    pub verified_from_power_on: bool,
    /// Total length of the witnessing input sequence from power-on.
    pub total_input_frames: usize,
}

/// Summary of the highest offset reached on one statically flagged RAM store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StoreCoverageEntry {
    /// Instruction PC of the store.
    pub pc: u16,
    /// Disassembled instruction text.
    pub instruction: String,
    /// Canonical RAM base address.
    pub base: u16,
    /// Statically inferred buffer extent.
    pub inferred_extent: u16,
    /// Maximum offset observed during baseline profiling.
    pub baseline_max_offset: Option<u16>,
    /// Maximum offset observed during dynamic search.
    pub search_max_offset: Option<u16>,
    /// Whether `search_max_offset >= inferred_extent` and exceeded baseline.
    pub overflowed: bool,
    /// Whether static analysis confirmed an unbounded accumulator/loop/corruptible index.
    pub confirmed_unbounded_index: bool,
}

/// Explicit coverage accounting returned on every search, especially when
/// nothing is found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GlitchSearchCoverage {
    /// Seed used for deterministic search.
    pub seed: u64,
    /// Worker count used.
    pub workers: usize,
    /// Elapsed wall time in milliseconds.
    pub wall_time_ms: u64,
    /// Number of mutation episodes completed.
    pub episodes_run: usize,
    /// Number of escalation trials run after a RAM-execution discovery.
    pub escalation_trials_run: usize,
    /// Total frames simulated across all episodes and escalation trials.
    pub frames_simulated: u64,
    /// Maximum depth in frames explored past the starting checkpoint.
    pub max_horizon_reached: usize,
    /// Distinct coarse non-volatile RAM state buckets visited.
    pub distinct_state_buckets: usize,
    /// Final corpus size.
    pub corpus_size: usize,
    /// Distinct novel `(writer_pc, ram_addr)` pairs discovered beyond baseline.
    pub novel_writer_addr_pairs: usize,
    /// Total out-of-bounds RAM write events observed.
    pub oob_writes_observed: u64,
    /// Total index/selector value anomalies observed.
    pub index_selector_anomalies_observed: u64,
    /// Total writable RAM execution events observed.
    pub ram_executions_observed: u64,
    /// Total controller-data execution events observed.
    pub controller_executions_observed: u64,
    /// Number of statically flagged stores watched.
    pub watched_store_count: usize,
    /// Dynamically identified controller-data RAM addresses (`$4016`/`$4017` provenance).
    pub controller_data_addresses: Vec<u16>,
    /// Highest observed offsets for watched stores that executed during the search.
    pub store_high_watermarks: Vec<StoreCoverageEntry>,
    /// Highest observed values `(ram_addr, baseline_max, search_max)` for statically
    /// discovered watched index cells.
    pub watched_index_high_watermarks: Vec<(u16, Option<u8>, Option<u8>)>,
    /// Maximum multi-hop corruption chain depth reached (`0` = none, `1` = first
    /// watched index/selector cell corrupted, `2+` = downstream watched cell also
    /// corrupted along the same lineage).
    pub max_corruption_chain_depth: u8,
    /// Largest byte value written to each corrupted watched index/selector cell
    /// by a novel out-of-bounds store (`(ram_addr, max_corrupted_byte)`).
    pub corrupted_cell_max_values: Vec<(u16, u8)>,
    /// Explicit boundaries describing what this search did NOT cover.
    pub not_covered: Vec<String>,
}

/// Complete report returned by [`run_glitch_search`].
#[derive(Debug, Clone, Serialize)]
pub struct GlitchSearchReport {
    /// Stable report schema identifier.
    pub schema: &'static str,
    /// Schema version.
    pub schema_version: u32,
    /// SHA-256 of the ROM file.
    pub rom_sha256: String,
    /// Description of the starting point (`"power_on"` or movie path + frame).
    pub starting_point: String,
    /// Starting input frame index from power-on.
    pub start_frame: usize,
    /// Legality mode applied.
    pub legality_mode: &'static str,
    /// Highest milestone achieved.
    pub level_reached: GlitchAchievementLevel,
    /// Human-readable level label.
    pub level_label: &'static str,
    /// Static scan summary counts.
    pub static_unsafe_store_count: usize,
    /// Static corruption chain count.
    pub static_corruption_chain_count: usize,
    /// Best verified out-of-bounds corruption witness, if any.
    pub corruption_witness: Option<GlitchWitness>,
    /// Additional distinct verified corruption events `(pc, address)` discovered
    /// during the search (up to 16), ordered by discovery.
    pub distinct_corruption_witnesses: Vec<GlitchWitness>,
    /// Best verified writable RAM execution witness, if any.
    pub ram_execution_witness: Option<GlitchWitness>,
    /// Best verified controller-data execution witness, if any.
    pub controller_execution_witness: Option<GlitchWitness>,
    /// Full coverage and non-coverage report.
    pub coverage: GlitchSearchCoverage,
}

/// Search output including the optional best verified replay ready to write to disk.
#[derive(Debug, Clone)]
pub struct GlitchSearchOutcome {
    /// Structured report.
    pub report: GlitchSearchReport,
    /// Static scan report generated in Phase 0.
    pub static_scan: GlitchScanReport,
    /// Complete power-on replay for the highest-level verified witness, if any.
    pub best_replay: Option<Replay>,
}

// ---------------------------------------------------------------------------
// Internal compact lookup structures for the per-instruction hot loop
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct WatchedStore {
    pc: u16,
    instruction: String,
    base: u16,
    inferred_extent: u16,
    addressing: RamAddressingKind,
    risk_tier: u8,
    confirmed_unbounded_index: bool,
}

const CELL_WATCHED_INDEX: u8 = 1 << 0;
const CELL_WATCHED_SELECTOR: u8 = 1 << 1;
const CELL_CONTROLLER_DATA: u8 = 1 << 2;
const CELL_HIGH_VALUE_SPILL: u8 = 1 << 3;

#[derive(Debug, Clone)]
struct SearchModel {
    watched_stores: Vec<WatchedStore>,
    /// `u16::MAX` if not a watched store, else index into `watched_stores`.
    store_by_pc: Vec<u16>,
    /// Per canonical RAM address (`0..2048`) bitflags (`CELL_*`).
    cell_flags: [u8; 2048],
    /// For watched dispatch selector cells, the minimum static table length
    /// across unguarded RAM-capable dispatches reading that cell (`u16::MAX` if none).
    selector_min_table_len: [u16; 2048],
    /// For each watched index cell that feeds a downstream static chain hop,
    /// the minimum offset needed on that downstream hop (`0` if none).
    cell_downstream_required_offset: [u16; 2048],
    /// Baseline bloom of writer PCs per RAM address (`(pc_hash & 63)`).
    baseline_writer_bloom: [u64; 2048],
    /// Baseline 256-bit value mask per watched index/selector cell.
    baseline_cell_values: BTreeMap<u16, [u64; 4]>,
    /// Baseline max offset per watched store.
    baseline_store_max: Vec<Option<u16>>,
    /// RAM bytes that changed during idle frames (excluded from state hash).
    idle_volatile: [bool; 2048],
    /// Dynamically detected controller-data RAM addresses.
    controller_cells: Vec<u16>,
}

impl SearchModel {
    fn from_static_scan(scan: &GlitchScanReport) -> Self {
        let mut watched_stores = Vec::with_capacity(scan.unsafe_ram_stores.len());
        let mut store_by_pc = vec![u16::MAX; 65536];
        let mut cell_flags = [0_u8; 2048];
        let mut selector_min_table_len = [u16::MAX; 2048];
        let mut cell_downstream_required_offset = [0_u16; 2048];

        for store in &scan.unsafe_ram_stores {
            if let Ok(idx) = u16::try_from(watched_stores.len()) {
                if idx < u16::MAX {
                    store_by_pc[usize::from(store.pc)] = idx;
                    for &target in &store.high_value_spill_targets {
                        cell_flags[usize::from(target & 0x07FF)] |= CELL_HIGH_VALUE_SPILL;
                    }
                    watched_stores.push(WatchedStore {
                        pc: store.pc,
                        instruction: store.instruction.clone(),
                        base: store.base,
                        inferred_extent: store.inferred_extent,
                        addressing: store.addressing,
                        risk_tier: store.risk_tier,
                        confirmed_unbounded_index: store.confirmed_unbounded_index,
                    });
                }
            }
        }
        for chain in &scan.corruption_chains {
            for win in chain.hops.windows(2) {
                let cell_slot = usize::from(win[0].corrupted_cell & 0x07FF);
                let next_req = u16::from(win[1].required_offset);
                if next_req > 0
                    && (cell_downstream_required_offset[cell_slot] == 0
                        || next_req < cell_downstream_required_offset[cell_slot])
                {
                    cell_downstream_required_offset[cell_slot] = next_req;
                }
            }
        }
        for &cell in &scan.watched_index_cells {
            cell_flags[usize::from(cell & 0x07FF)] |= CELL_WATCHED_INDEX;
        }
        for &cell in &scan.watched_selector_cells {
            cell_flags[usize::from(cell & 0x07FF)] |= CELL_WATCHED_SELECTOR;
        }
        for site in &scan.dispatch_sites {
            if site.unguarded && !site.internal_ram_targets.is_empty() {
                if let crate::glitch_scan::DispatchSelectorOrigin::DirectRam { address, .. } =
                    site.selector_origin
                {
                    let slot = usize::from(address & 0x07FF);
                    let tlen = u16::try_from(site.static_table_len).unwrap_or(u16::MAX);
                    if tlen < selector_min_table_len[slot] {
                        selector_min_table_len[slot] = tlen;
                    }
                }
            }
        }
        let baseline_store_max = vec![None; watched_stores.len()];
        Self {
            watched_stores,
            store_by_pc,
            cell_flags,
            selector_min_table_len,
            cell_downstream_required_offset,
            baseline_writer_bloom: [0_u64; 2048],
            baseline_cell_values: BTreeMap::new(),
            baseline_store_max,
            idle_volatile: [false; 2048],
            controller_cells: Vec::new(),
        }
    }
}

#[inline]
fn writer_bloom_bit(pc: u16) -> u64 {
    let mut x = u64::from(pc);
    x ^= x >> 7;
    x = x.wrapping_mul(0x9E37_79B9);
    1_u64 << ((x >> 16) & 63)
}

#[inline]
fn bitset_contains(mask: &[u64; 4], value: u8) -> bool {
    let word = usize::from(value >> 6);
    let bit = value & 63;
    (mask[word] & (1_u64 << bit)) != 0
}

#[inline]
fn bitset_insert(mask: &mut [u64; 4], value: u8) -> bool {
    let word = usize::from(value >> 6);
    let bit = value & 63;
    let prev = mask[word];
    mask[word] |= 1_u64 << bit;
    mask[word] != prev
}

#[inline]
fn effective_store_offset(store: &WatchedStore, written_ram_addr: u16) -> Option<u16> {
    match store.addressing {
        RamAddressingKind::AbsoluteLinear => {
            let diff = written_ram_addr.wrapping_sub(store.base) & 0x07FF;
            (diff <= 255).then_some(diff)
        }
        RamAddressingKind::ZeroPageWrap => {
            if written_ram_addr > 0x00FF {
                return None;
            }
            Some(written_ram_addr.wrapping_sub(store.base) & 0x00FF)
        }
    }
}

/// Deterministic fast PRNG (`SplitMix64`).
#[derive(Debug, Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        usize::try_from(self.next_u64() % (bound as u64)).unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
struct CorpusSeed {
    /// Emulated state at the end of `suffix_inputs`.
    state: NesState,
    /// Number of inputs taken from `movie_prefix_inputs` before `suffix_inputs`.
    prefix_len: usize,
    /// Inputs appended after `prefix_len`.
    suffix_inputs: Vec<FrameInput>,
    /// Priority weight for selection (`1..=500`).
    priority: u32,
    /// Snapshot of highest milestone reached by this seed.
    level: GlitchAchievementLevel,
    /// Whether this seed directly follows a buffer high-watermark or corruption.
    is_corruption_seed: bool,
    /// Distinct watched index/selector cells corrupted along this seed's lineage.
    corrupted_cells: Vec<u16>,
    /// Optional watched RAM cell that motivated this seed (for per-cell diversity quota).
    source_cell: Option<u16>,
    /// Per-cell highest watched-index value achieved along this seed's lineage.
    lineage_cell_peaks: Vec<(u16, u8)>,
}

#[derive(Debug, Clone)]
struct RawWitness {
    kind: &'static str,
    prefix_len: usize,
    relative_frame: usize,
    pc: u16,
    address: u16,
    value: u8,
    offset: Option<u16>,
    inferred_extent: Option<u16>,
    /// Lower rank = higher impact (`0` = oob selector or depth>=2, `1` = watched index/selector/spill target, `2` = other).
    impact_rank: u8,
    /// Distinct corruption chain depth reached when this witness occurred.
    corruption_depth: u8,
    suffix_inputs: Vec<FrameInput>,
}

#[derive(Debug, Clone)]
struct EpisodeResult {
    frames_simulated: u64,
    max_horizon: usize,
    oob_writes: u64,
    index_anomalies: u64,
    ram_execs: u64,
    controller_execs: u64,
    /// `(store_idx, max_offset)` updates seen in this episode.
    store_peaks: Vec<(usize, u16)>,
    /// `(index_ram_addr, max_val)` updates seen on watched index cells.
    index_peaks: Vec<(u16, u8)>,
    /// `(corrupted_ram_addr, max_corrupted_byte)` updates seen on novel OOB writes.
    corrupted_value_peaks: Vec<(u16, u8)>,
    /// Highest corruption chain depth reached in this episode.
    max_corruption_depth: u8,
    /// Novel `(writer_pc, ram_addr)` pairs seen in this episode.
    novel_writes: Vec<(u16, u16)>,
    /// Candidate corpus seeds harvested during this episode.
    new_seeds: Vec<(u64, CorpusSeed)>,
    /// Distinct corruption witnesses found in this episode (up to 4).
    corruptions: Vec<RawWitness>,
    /// Best RAM execution witness found in this episode.
    ram_exec: Option<RawWitness>,
    /// Best controller execution witness found in this episode.
    controller_exec: Option<RawWitness>,
}

/// Run the full static + dynamic glitch search starting from `prefix_replay`
/// at `start_frame` (or from power-on when `prefix_replay` is `None`).
#[allow(clippy::too_many_lines)]
pub fn run_glitch_search(
    rom_bytes: &[u8],
    prefix_replay: Option<&Replay>,
    start_frame: usize,
    starting_point_label: String,
    config: &GlitchSearchConfig,
) -> Result<GlitchSearchOutcome, String> {
    let wall_start = Instant::now();
    let rom_sha256_bytes = nes_cartridge::sha256::sha256(rom_bytes);
    let rom_sha256 = Cartridge::compute_sha256(rom_bytes);
    let cartridge =
        Cartridge::from_bytes(rom_bytes).map_err(|error| format!("ROM parse failed: {error}"))?;

    // Phase 0: static RAM-buffer and dispatch scan (no game-specific knowledge).
    let static_scan = build_static_scan_for_cartridge(&cartridge, rom_sha256.clone())?;
    let mut model = SearchModel::from_static_scan(&static_scan);

    // Phase 1: materialize starting checkpoint, profile baseline behavior, and
    // optionally collect checkpoints across `seed_span_frames` of the movie.
    let (mut movie_prefix_inputs, startup_frame_count, base_machine) = materialize_start_state(
        &cartridge,
        prefix_replay,
        &rom_sha256_bytes,
        start_frame,
        config,
    )?;

    let mut base_machine_headless = base_machine.clone();
    base_machine_headless.set_video_output_enabled(false);
    base_machine_headless
        .set_execution_engine(config.execution_engine)
        .map_err(|e| e.to_string())?;

    let span_checkpoints = profile_baseline(
        &mut model,
        &base_machine_headless,
        prefix_replay,
        start_frame,
        config,
    )?;
    if let Some(replay) = prefix_replay {
        let max_needed_prefix = span_checkpoints
            .iter()
            .map(|(plen, _)| *plen)
            .max()
            .unwrap_or(start_frame);
        if max_needed_prefix > movie_prefix_inputs.len() {
            movie_prefix_inputs = replay.inputs[..max_needed_prefix].to_vec();
        }
    }

    // Build initial corpus seeded at the starting checkpoint (and any movie span checkpoints).
    let init_lineage_peaks = |state: &NesState| -> Vec<(u16, u8)> {
        static_scan
            .watched_index_cells
            .iter()
            .map(|&cell| (cell, state.ram[usize::from(cell)]))
            .collect()
    };
    let mut corpus: Vec<CorpusSeed> = vec![CorpusSeed {
        lineage_cell_peaks: init_lineage_peaks(&base_machine_headless.state),
        state: base_machine_headless.state,
        prefix_len: start_frame,
        suffix_inputs: Vec::new(),
        priority: 12,
        level: GlitchAchievementLevel::None,
        is_corruption_seed: false,
        corrupted_cells: Vec::new(),
        source_cell: None,
    }];
    let mut visited_state_hashes: BTreeSet<u64> = BTreeSet::new();
    visited_state_hashes.insert(coarse_state_hash(&base_machine_headless.state, &model));
    for (plen, state) in span_checkpoints {
        let h = coarse_state_hash(&state, &model);
        visited_state_hashes.insert(h);
        corpus.push(CorpusSeed {
            lineage_cell_peaks: init_lineage_peaks(&state),
            state,
            prefix_len: plen,
            suffix_inputs: Vec::new(),
            priority: 12,
            level: GlitchAchievementLevel::None,
            is_corruption_seed: false,
            corrupted_cells: Vec::new(),
            source_cell: None,
        });
    }
    let root_seed_count = corpus.len();

    // Global tracking state updated deterministically after each parallel batch.
    let mut global_store_max: Vec<Option<u16>> = model.baseline_store_max.clone();
    let mut baseline_index_max: BTreeMap<u16, u8> = BTreeMap::new();
    for (&cell, mask) in &model.baseline_cell_values {
        if (model.cell_flags[usize::from(cell)] & CELL_WATCHED_INDEX) != 0 {
            for v in (0..=255_u8).rev() {
                if bitset_contains(mask, v) {
                    baseline_index_max.insert(cell, v);
                    break;
                }
            }
        }
    }
    let mut global_index_max: BTreeMap<u16, u8> = baseline_index_max.clone();
    let mut global_corrupted_max: BTreeMap<u16, u8> = BTreeMap::new();
    let mut max_corruption_chain_depth = 0_u8;
    let mut global_novel_writes: BTreeSet<(u16, u16)> = BTreeSet::new();
    let mut total_frames_simulated = 0_u64;
    let mut max_horizon_reached = 0_usize;
    let mut total_oob_writes = 0_u64;
    let mut total_index_anomalies = 0_u64;
    let mut total_ram_execs = 0_u64;
    let mut total_controller_execs = 0_u64;
    let mut episodes_run = 0_usize;
    let mut escalation_trials_run = 0_usize;

    let mut distinct_corruptions: Vec<RawWitness> = Vec::new();
    let mut best_ram_exec: Option<RawWitness> = None;
    let mut best_controller_exec: Option<RawWitness> = None;

    let workers = parallel::worker_limit();
    let batch_size = EPISODES_PER_BATCH;

    // Phase 2: deterministic parallel batches of coverage- & corruption-guided episodes.
    loop {
        if config.max_episodes > 0 && episodes_run >= config.max_episodes {
            break;
        }
        if config.max_total_frames > 0 && total_frames_simulated >= config.max_total_frames {
            break;
        }
        if config.max_seconds > 0.0 && wall_start.elapsed().as_secs_f64() >= config.max_seconds {
            break;
        }
        if config.stop_on_controller_exec && best_controller_exec.is_some() {
            break;
        }
        if config.stop_on_ram_exec && best_ram_exec.is_some() {
            break;
        }

        let remaining_eps = if config.max_episodes > 0 {
            config.max_episodes - episodes_run
        } else {
            batch_size
        };
        let this_batch = batch_size.min(remaining_eps);
        let episode_ids: Vec<usize> = (episodes_run..episodes_run + this_batch).collect();

        // Snapshot read-only corpus and watermarks for this deterministic batch.
        let corpus_snapshot = &corpus;
        let global_store_max_snap = &global_store_max;
        let global_index_max_snap = &global_index_max;
        let model_ref = &model;
        let base_template = &base_machine_headless;

        let batch_results: Vec<EpisodeResult> = parallel::map_ordered(&episode_ids, |_, &ep_id| {
            run_one_episode(
                ep_id,
                base_template,
                corpus_snapshot,
                model_ref,
                global_store_max_snap,
                global_index_max_snap,
                config,
            )
        });

        // Merge batch results in exact deterministic episode order.
        for res in batch_results {
            episodes_run += 1;
            total_frames_simulated = total_frames_simulated.saturating_add(res.frames_simulated);
            max_horizon_reached = max_horizon_reached.max(res.max_horizon);
            total_oob_writes = total_oob_writes.saturating_add(res.oob_writes);
            total_index_anomalies = total_index_anomalies.saturating_add(res.index_anomalies);
            total_ram_execs = total_ram_execs.saturating_add(res.ram_execs);
            total_controller_execs = total_controller_execs.saturating_add(res.controller_execs);
            max_corruption_chain_depth = max_corruption_chain_depth.max(res.max_corruption_depth);

            for (store_idx, peak) in res.store_peaks {
                if global_store_max[store_idx].is_none_or(|cur| peak > cur) {
                    global_store_max[store_idx] = Some(peak);
                }
            }
            for (cell, peak_val) in res.index_peaks {
                if global_index_max
                    .get(&cell)
                    .is_none_or(|&cur| peak_val > cur)
                {
                    global_index_max.insert(cell, peak_val);
                }
            }
            for (cell, cval) in res.corrupted_value_peaks {
                if global_corrupted_max
                    .get(&cell)
                    .is_none_or(|&cur| cval > cur)
                {
                    global_corrupted_max.insert(cell, cval);
                }
            }
            for pair in res.novel_writes {
                global_novel_writes.insert(pair);
            }

            for w in res.corruptions {
                if let Some(existing) = distinct_corruptions
                    .iter_mut()
                    .find(|e| e.pc == w.pc && e.address == w.address)
                {
                    let better = (
                        w.corruption_depth,
                        std::cmp::Reverse(w.impact_rank),
                        w.value,
                    ) > (
                        existing.corruption_depth,
                        std::cmp::Reverse(existing.impact_rank),
                        existing.value,
                    );
                    if better {
                        *existing = w;
                    }
                } else if distinct_corruptions.len() < 16 {
                    distinct_corruptions.push(w);
                } else if let Some((worst_idx, worst)) = distinct_corruptions
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, entry)| {
                        (
                            entry.corruption_depth,
                            std::cmp::Reverse(entry.impact_rank),
                            entry.value,
                        )
                    })
                {
                    let better = (
                        w.corruption_depth,
                        std::cmp::Reverse(w.impact_rank),
                        w.value,
                    ) > (
                        worst.corruption_depth,
                        std::cmp::Reverse(worst.impact_rank),
                        worst.value,
                    );
                    if better {
                        distinct_corruptions[worst_idx] = w;
                    }
                }
            }
            if best_ram_exec.is_none() {
                if let Some(w) = res.ram_exec {
                    best_ram_exec = Some(w);
                }
            }
            if best_controller_exec.is_none() {
                if let Some(w) = res.controller_exec {
                    best_controller_exec = Some(w);
                }
            }

            for (state_hash, seed) in res.new_seeds {
                let is_fresh_state = visited_state_hashes.insert(state_hash);
                if is_fresh_state || seed.is_corruption_seed {
                    insert_corpus_seed(
                        &mut corpus,
                        seed,
                        config.max_corpus_size.max(root_seed_count + 32),
                        root_seed_count,
                    );
                }
            }
        }

        // Phase 3: automatic escalation when RAM execution is found without
        // controller execution yet — probe Pause/Wait alignment & timing jitter
        // around the RAM-execution prefix to see if it pivots to controller RAM.
        if best_ram_exec.is_some()
            && best_controller_exec.is_none()
            && escalation_trials_run == 0
            && (config.max_seconds <= 0.0
                || wall_start.elapsed().as_secs_f64() < config.max_seconds)
        {
            if let Some(ref ram_witness) = best_ram_exec {
                let esc_start_state = corpus
                    .iter()
                    .find(|s| s.prefix_len == ram_witness.prefix_len && s.suffix_inputs.is_empty())
                    .map_or(base_machine_headless.state, |s| s.state);
                let esc = run_ram_exec_escalation(
                    base_template,
                    &esc_start_state,
                    ram_witness,
                    &model,
                    config,
                    wall_start,
                );
                escalation_trials_run = esc.trials_run;
                total_frames_simulated =
                    total_frames_simulated.saturating_add(esc.frames_simulated);
                total_controller_execs =
                    total_controller_execs.saturating_add(esc.controller_execs);
                if let Some(ctrl_w) = esc.controller_witness {
                    best_controller_exec = Some(ctrl_w);
                }
            }
        }
    }

    // Sort distinct corruptions by chain depth DESC, impact rank ASC, corrupted value DESC.
    distinct_corruptions.sort_by(|left, right| {
        right
            .corruption_depth
            .cmp(&left.corruption_depth)
            .then_with(|| left.impact_rank.cmp(&right.impact_rank))
            .then_with(|| right.value.cmp(&left.value))
            .then_with(|| {
                (left.prefix_len + left.relative_frame)
                    .cmp(&(right.prefix_len + right.relative_frame))
            })
            .then_with(|| left.pc.cmp(&right.pc))
    });

    // Phase 4: independently verify every discovered witness from power-on on a
    // fresh reference interpreter machine (headless, in parallel).
    let verified_distinct_corruptions: Vec<GlitchWitness> =
        parallel::map_ordered(&distinct_corruptions, |_, w| {
            verify_witness_from_power_on(
                &cartridge,
                &movie_prefix_inputs[..w.prefix_len.min(movie_prefix_inputs.len())],
                startup_frame_count,
                w,
                &model,
                config,
            )
        });
    let verified_corruption = verified_distinct_corruptions.first().cloned();
    let verified_ram = best_ram_exec.as_ref().map(|w| {
        verify_witness_from_power_on(
            &cartridge,
            &movie_prefix_inputs[..w.prefix_len.min(movie_prefix_inputs.len())],
            startup_frame_count,
            w,
            &model,
            config,
        )
    });
    let verified_controller = best_controller_exec.as_ref().map(|w| {
        verify_witness_from_power_on(
            &cartridge,
            &movie_prefix_inputs[..w.prefix_len.min(movie_prefix_inputs.len())],
            startup_frame_count,
            w,
            &model,
            config,
        )
    });

    let (level_reached, best_raw_witness) = if verified_controller
        .as_ref()
        .is_some_and(|w| w.verified_from_power_on)
    {
        (
            GlitchAchievementLevel::ControllerExecutionWitnessed,
            best_controller_exec.as_ref(),
        )
    } else if verified_ram
        .as_ref()
        .is_some_and(|w| w.verified_from_power_on)
    {
        (
            GlitchAchievementLevel::RamExecutionWitnessed,
            best_ram_exec.as_ref(),
        )
    } else if verified_corruption
        .as_ref()
        .is_some_and(|w| w.verified_from_power_on)
    {
        (
            GlitchAchievementLevel::CorruptionWitnessed,
            distinct_corruptions.first(),
        )
    } else if static_scan.coverage.flagged_unsafe_stores > 0 {
        (GlitchAchievementLevel::StaticOnly, None)
    } else {
        (GlitchAchievementLevel::None, None)
    };

    let best_replay = best_raw_witness.map(|raw| {
        let mut full_inputs =
            movie_prefix_inputs[..raw.prefix_len.min(movie_prefix_inputs.len())].to_vec();
        full_inputs.extend_from_slice(&raw.suffix_inputs);
        let mut header = ReplayHeader {
            version: nes_core::REPLAY_VERSION,
            rom_sha256: rom_sha256_bytes,
            legality_mode: config.legality_mode,
            initial_seed: config.seed,
            frame_count: 0,
            author: "search-harness glitch-search".to_string(),
            startup_frame_count,
            ..ReplayHeader::default()
        };
        header.bind_cartridge(&cartridge);
        Replay::new(header, full_inputs)
    });

    let mut store_high_watermarks: Vec<StoreCoverageEntry> = model
        .watched_stores
        .iter()
        .enumerate()
        .filter_map(|(idx, store)| {
            let bmax = model.baseline_store_max[idx];
            let smax = global_store_max[idx];
            if bmax.is_none() && smax.is_none() {
                return None;
            }
            let overflowed =
                smax.is_some_and(|m| m >= store.inferred_extent && bmax.is_none_or(|b| m > b));
            Some(StoreCoverageEntry {
                pc: store.pc,
                instruction: store.instruction.clone(),
                base: store.base,
                inferred_extent: store.inferred_extent,
                baseline_max_offset: bmax,
                search_max_offset: smax,
                overflowed,
                confirmed_unbounded_index: store.confirmed_unbounded_index,
            })
        })
        .collect();
    store_high_watermarks.sort_by(|left, right| {
        right
            .overflowed
            .cmp(&left.overflowed)
            .then_with(|| {
                right
                    .confirmed_unbounded_index
                    .cmp(&left.confirmed_unbounded_index)
            })
            .then_with(|| right.search_max_offset.cmp(&left.search_max_offset))
            .then_with(|| left.pc.cmp(&right.pc))
    });

    let watched_index_high_watermarks: Vec<(u16, Option<u8>, Option<u8>)> = static_scan
        .watched_index_cells
        .iter()
        .map(|&cell| {
            (
                cell,
                baseline_index_max.get(&cell).copied(),
                global_index_max.get(&cell).copied(),
            )
        })
        .collect();

    let mut not_covered = Vec::new();
    not_covered.push(format!(
        "search stopped after {episodes_run} episodes / {total_frames_simulated} frames / {:.2}s (horizon <= {} frames past start_frame={start_frame}); deeper or rarer sequences remain uncovered",
        wall_start.elapsed().as_secs_f64(),
        config.max_horizon_frames
    ));
    if config.legality_mode == LegalityMode::StrictNoContradictoryDirections {
        not_covered.push(
            "contradictory D-pad inputs (Left+Right, Up+Down) were excluded by strict physical-controller legality"
                .to_string(),
        );
    }
    if !config.allow_p2 {
        not_covered.push(
            "Controller 2 inputs were held at zero (pass --allow-p2 to include Port 2)".to_string(),
        );
    }
    if !config.allow_start_select {
        not_covered.push("Start and Select buttons were excluded by configuration".to_string());
    }
    if start_frame > 0 {
        not_covered.push(format!(
            "frames before start_frame={start_frame} were fixed to the supplied starting movie prefix"
        ));
    }
    not_covered.push(
        "sub-frame mid-instruction controller changes and alternative power-on RAM/clock phases were not explored"
            .to_string(),
    );

    let wall_time_ms = u64::try_from(wall_start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let report = GlitchSearchReport {
        schema: GLITCH_SEARCH_SCHEMA,
        schema_version: GLITCH_SEARCH_SCHEMA_VERSION,
        rom_sha256,
        starting_point: starting_point_label,
        start_frame,
        legality_mode: match config.legality_mode {
            LegalityMode::StrictNoContradictoryDirections => "strict-no-contradictory-directions",
            LegalityMode::Permissive => "permissive-raw-bits",
        },
        level_reached,
        level_label: level_reached.label(),
        static_unsafe_store_count: static_scan.coverage.flagged_unsafe_stores,
        static_corruption_chain_count: static_scan.corruption_chains.len(),
        corruption_witness: verified_corruption,
        distinct_corruption_witnesses: verified_distinct_corruptions,
        ram_execution_witness: verified_ram,
        controller_execution_witness: verified_controller,
        coverage: GlitchSearchCoverage {
            seed: config.seed,
            workers,
            wall_time_ms,
            episodes_run,
            escalation_trials_run,
            frames_simulated: total_frames_simulated,
            max_horizon_reached,
            distinct_state_buckets: visited_state_hashes.len(),
            corpus_size: corpus.len(),
            novel_writer_addr_pairs: global_novel_writes.len(),
            oob_writes_observed: total_oob_writes,
            index_selector_anomalies_observed: total_index_anomalies,
            ram_executions_observed: total_ram_execs,
            controller_executions_observed: total_controller_execs,
            watched_store_count: model.watched_stores.len(),
            controller_data_addresses: model.controller_cells,
            store_high_watermarks,
            watched_index_high_watermarks,
            max_corruption_chain_depth,
            corrupted_cell_max_values: global_corrupted_max.into_iter().collect(),
            not_covered,
        },
    };

    Ok(GlitchSearchOutcome {
        report,
        static_scan,
        best_replay,
    })
}

fn build_static_scan_for_cartridge(
    cartridge: &Cartridge,
    rom_sha256: String,
) -> Result<GlitchScanReport, String> {
    let image = match cartridge.header.mapper {
        0 => PrgImage::new(&cartridge.prg_rom)?,
        40 => PrgImage::new_mapper40(&cartridge.prg_rom, 0)?,
        1 => PrgImage::new_mmc1(&cartridge.prg_rom, 0x0C, 0)?,
        4 => PrgImage::new_mmc3(&cartridge.prg_rom, false, 0, 1)?,
        other => {
            return Err(format!(
                "glitch-search static scan currently supports mappers 0, 1, 4, and 40; got mapper {other}"
            ))
        }
    };
    scan_ram_glitches_for_image(&image, rom_sha256)
}

fn materialize_start_state(
    cartridge: &Cartridge,
    prefix_replay: Option<&Replay>,
    rom_sha256: &[u8; 32],
    start_frame: usize,
    config: &GlitchSearchConfig,
) -> Result<(Vec<FrameInput>, u16, NesMachine), String> {
    let mut machine = NesMachine::new(cartridge.clone())
        .map_err(|error| format!("machine init failed: {error}"))?;
    if let Some(replay) = prefix_replay {
        replay.validate(rom_sha256).map_err(|e| e.to_string())?;
        if start_frame > replay.inputs.len() {
            return Err(format!(
                "start frame {start_frame} exceeds movie length {}",
                replay.inputs.len()
            ));
        }
        let startup = usize::from(replay.header.startup_frame_count);
        if start_frame < startup {
            return Err(format!(
                "start frame {start_frame} is inside the {startup}-frame startup prelude"
            ));
        }
        let prefix = replay.inputs[..start_frame].to_vec();
        validate_inputs(&prefix, config.legality_mode).map_err(|e| e.to_string())?;
        machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
        machine.set_video_output_enabled(false);
        for &input in prefix.iter().skip(startup) {
            run_frame_with_phase(
                &mut machine,
                input,
                config.instruction_limit_per_frame,
                config.frame_driver,
                |_, _| {},
            )
            .map_err(|e| e.to_string())?;
        }
        Ok((prefix, replay.header.startup_frame_count, machine))
    } else {
        machine.reset_pristine();
        machine.set_video_output_enabled(false);
        let mut prefix = Vec::with_capacity(start_frame);
        for _ in 0..start_frame {
            let idle = FrameInput::new(0, 0);
            run_frame_with_phase(
                &mut machine,
                idle,
                config.instruction_limit_per_frame,
                config.frame_driver,
                |_, _| {},
            )
            .map_err(|e| e.to_string())?;
            prefix.push(idle);
        }
        Ok((prefix, 0, machine))
    }
}

/// Profile normal baseline behavior (writer pairs, normal index/selector value
/// sets, controller-data RAM addresses via `$4016`/`$4017` taint, and
/// idle-volatile RAM bytes) without mutating the starting checkpoint.
/// Returns optional additional movie checkpoints across `seed_span_frames`.
fn profile_baseline(
    model: &mut SearchModel,
    start_machine: &NesMachine,
    prefix_replay: Option<&Replay>,
    start_frame: usize,
    config: &GlitchSearchConfig,
) -> Result<Vec<(usize, NesState)>, String> {
    let mut probe = start_machine.clone();
    probe.set_video_output_enabled(false);
    probe
        .set_execution_engine(ExecutionEngine::Interpreter)
        .map_err(|e| e.to_string())?;

    // 1. Run 16 idle frames from the starting point to detect idle-volatile
    //    RAM cells (frame counters, RNG, audio timers) and controller-data RAM.
    let ram_before_idle = probe.state.ram;
    let mut ctrl_cells_set = BTreeSet::new();
    for _ in 0..16 {
        let mut ctrl_taint = 0_u8;
        run_frame_with_phase(
            &mut probe,
            FrameInput::new(0, 0),
            config.instruction_limit_per_frame,
            config.frame_driver,
            |machine, step| {
                observe_baseline_step(model, machine, step, &mut ctrl_taint, &mut ctrl_cells_set);
            },
        )
        .map_err(|e| e.to_string())?;
        for (addr, (&before, &after)) in ram_before_idle
            .iter()
            .zip(probe.state.ram.iter())
            .enumerate()
        {
            if before != after {
                model.idle_volatile[addr] = true;
            }
        }
    }

    // 2. If a movie prefix exists, profile at least 400 frames (or the full
    //    requested `seed_span_frames`) along its continuation so normal
    //    gameplay writers and baseline values are recorded accurately, and
    //    optionally harvest evenly spaced movie checkpoints for the initial corpus.
    let mut span_checkpoints = Vec::new();
    if let Some(replay) = prefix_replay {
        let mut movie_probe = start_machine.clone();
        movie_probe.set_video_output_enabled(false);
        movie_probe
            .set_execution_engine(ExecutionEngine::Interpreter)
            .map_err(|e| e.to_string())?;
        let profile_len = config.seed_span_frames.max(400);
        let tail_end = replay
            .inputs
            .len()
            .min(start_frame.saturating_add(profile_len));
        let stride = config.seed_stride_frames.max(1);
        for (offset, &input) in replay.inputs[start_frame..tail_end].iter().enumerate() {
            if validate_inputs(&[input], config.legality_mode).is_err() {
                break;
            }
            let mut ctrl_taint = 0_u8;
            if run_frame_with_phase(
                &mut movie_probe,
                input,
                config.instruction_limit_per_frame,
                config.frame_driver,
                |machine, step| {
                    observe_baseline_step(
                        model,
                        machine,
                        step,
                        &mut ctrl_taint,
                        &mut ctrl_cells_set,
                    );
                },
            )
            .is_err()
            {
                break;
            }
            let step_offset = offset + 1;
            if config.seed_span_frames > 0
                && step_offset <= config.seed_span_frames
                && step_offset % stride == 0
                && span_checkpoints.len() < 64
            {
                span_checkpoints.push((start_frame + step_offset, movie_probe.state));
            }
        }
    }

    // Record initial values at the starting state for every watched index/selector cell.
    for addr in 0..2048_u16 {
        let flags = model.cell_flags[usize::from(addr)];
        if (flags & (CELL_WATCHED_INDEX | CELL_WATCHED_SELECTOR)) != 0 {
            let entry = model.baseline_cell_values.entry(addr).or_insert([0; 4]);
            bitset_insert(entry, start_machine.state.ram[usize::from(addr)]);
        }
    }

    for &cell in &ctrl_cells_set {
        model.cell_flags[usize::from(cell)] |= CELL_CONTROLLER_DATA;
    }
    model.controller_cells = ctrl_cells_set.into_iter().collect();
    Ok(span_checkpoints)
}

fn observe_baseline_step(
    model: &mut SearchModel,
    machine: &NesMachine,
    step: nes_core::CpuStep,
    ctrl_taint: &mut u8,
    ctrl_cells: &mut BTreeSet<u16>,
) {
    for acc in &machine.last_accesses {
        if acc.kind == BusAccessKind::Read && (acc.address == 0x4016 || acc.address == 0x4017) {
            *ctrl_taint = 16;
        } else if acc.kind == BusAccessKind::Write && acc.address < 0x2000 {
            let ram_addr = acc.address & 0x07FF;
            model.baseline_writer_bloom[usize::from(ram_addr)] |= writer_bloom_bit(step.pc_before);
            if *ctrl_taint > 0 {
                // Only tag direct/indexed RAM writes (exclude stack pushes $0100-$01FF).
                if !(0x0100..=0x01FF).contains(&ram_addr) {
                    ctrl_cells.insert(ram_addr);
                }
            }
            let flags = model.cell_flags[usize::from(ram_addr)];
            if (flags & (CELL_WATCHED_INDEX | CELL_WATCHED_SELECTOR)) != 0 {
                let entry = model.baseline_cell_values.entry(ram_addr).or_insert([0; 4]);
                bitset_insert(entry, acc.value);
            }
            let store_idx = model.store_by_pc[usize::from(step.pc_before)];
            if store_idx != u16::MAX {
                let idx = usize::from(store_idx);
                if let Some(off) = effective_store_offset(&model.watched_stores[idx], ram_addr) {
                    if model.baseline_store_max[idx].is_none_or(|cur| off > cur) {
                        model.baseline_store_max[idx] = Some(off);
                    }
                }
            }
        }
    }
    *ctrl_taint = ctrl_taint.saturating_sub(1);
}

#[inline]
fn coarse_state_hash(state: &NesState, model: &SearchModel) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for (addr, &byte) in state.ram.iter().enumerate() {
        if model.idle_volatile[addr] {
            continue;
        }
        // Quantize to high 5 bits so minor subpixel jitter collapses while
        // meaningful positions, counters, offsets, and modes stay distinct.
        let q = byte & 0xF8;
        if q != 0 {
            hash ^= ((addr as u64) << 8) | u64::from(q);
            hash = hash.wrapping_mul(0x0100_0000_01B3);
        }
    }
    hash
}

fn insert_corpus_seed(
    corpus: &mut Vec<CorpusSeed>,
    seed: CorpusSeed,
    max_size: usize,
    protected_roots: usize,
) {
    if max_size == 0 {
        return;
    }
    let skip_n = protected_roots.min(corpus.len());
    // Per-cell diversity quota: prevent any single watched cell (e.g. a
    // transition-only buffer index) from occupying more than half of non-root slots.
    if let Some(cell) = seed.source_cell {
        let cell_cap = (max_size.saturating_sub(skip_n) / 2).max(16);
        let same_cell_indices: Vec<usize> = corpus
            .iter()
            .enumerate()
            .skip(skip_n)
            .filter(|(_, entry)| entry.source_cell == Some(cell))
            .map(|(i, _)| i)
            .collect();
        if same_cell_indices.len() >= cell_cap {
            if let Some(&evict_idx) = same_cell_indices.iter().min_by_key(|&&i| {
                (
                    corpus[i].priority,
                    std::cmp::Reverse(corpus[i].suffix_inputs.len()),
                )
            }) {
                if seed.priority >= corpus[evict_idx].priority {
                    corpus[evict_idx] = seed;
                }
            }
            return;
        }
    }
    if corpus.len() < max_size {
        corpus.push(seed);
        return;
    }
    // Evict lowest-priority non-root seed.
    if let Some((evict_idx, _)) = corpus
        .iter()
        .enumerate()
        .skip(skip_n)
        .min_by_key(|(_, entry)| (entry.priority, std::cmp::Reverse(entry.suffix_inputs.len())))
    {
        if seed.priority >= corpus[evict_idx].priority {
            corpus[evict_idx] = seed;
        }
    }
}

fn select_seed<'a>(corpus: &'a [CorpusSeed], max_horizon: usize, rng: &mut Rng) -> &'a CorpusSeed {
    let total_weight: u64 = corpus
        .iter()
        .filter(|s| s.suffix_inputs.len() < max_horizon)
        .map(|s| u64::from(s.priority.max(1)))
        .sum();
    if total_weight == 0 {
        return &corpus[0];
    }
    let mut pick = rng.next_u64() % total_weight;
    for seed in corpus
        .iter()
        .filter(|s| s.suffix_inputs.len() < max_horizon)
    {
        let w = u64::from(seed.priority.max(1));
        if pick < w {
            return seed;
        }
        pick -= w;
    }
    &corpus[0]
}

fn random_legal_p1(rng: &mut Rng, allow_start_select: bool, permissive: bool) -> u8 {
    const DIRS: [u8; 9] = [
        0,
        ControllerButton::RIGHT,
        ControllerButton::LEFT,
        ControllerButton::UP,
        ControllerButton::DOWN,
        ControllerButton::RIGHT | ControllerButton::DOWN,
        ControllerButton::RIGHT | ControllerButton::UP,
        ControllerButton::LEFT | ControllerButton::DOWN,
        ControllerButton::LEFT | ControllerButton::UP,
    ];
    const ACTIONS: [u8; 4] = [
        0,
        ControllerButton::A,
        ControllerButton::B,
        ControllerButton::A | ControllerButton::B,
    ];
    if permissive && rng.gen_range(16) == 0 {
        return u8::try_from(rng.gen_range(256)).unwrap_or(0);
    }
    let dir = DIRS[rng.gen_range(DIRS.len())];
    let act = ACTIONS[rng.gen_range(ACTIONS.len())];
    let mut mask = dir | act;
    if allow_start_select && rng.gen_range(40) == 0 {
        mask |= if rng.gen_range(4) == 0 {
            ControllerButton::SELECT
        } else {
            ControllerButton::START
        };
    }
    mask
}

fn generate_rollout(rng: &mut Rng, len: usize, config: &GlitchSearchConfig) -> Vec<FrameInput> {
    let mut out = Vec::with_capacity(len);
    let permissive = config.legality_mode == LegalityMode::Permissive;
    let style = rng.gen_range(100);

    if style < 12 && config.allow_start_select && len >= 24 {
        // Pause-probe: brief action, Start press, wait, Start unpause, follow-up.
        let lead = 1 + rng.gen_range(8);
        let pause_len = 2 + rng.gen_range(48.min(len.saturating_sub(lead + 4).max(1)));
        let lead_btn = random_legal_p1(rng, false, permissive);
        for _ in 0..lead.min(len) {
            out.push(FrameInput::new(lead_btn, 0));
        }
        if out.len() < len {
            out.push(FrameInput::new(ControllerButton::START, 0));
        }
        for _ in 0..pause_len {
            if out.len() >= len {
                break;
            }
            out.push(FrameInput::new(0, 0));
        }
        if out.len() < len {
            out.push(FrameInput::new(ControllerButton::START, 0));
        }
    } else if style < 48 {
        // Rapid rising-edge action taps while holding a secondary button/direction.
        let mut cursor = 0;
        while cursor < len {
            let hold_mask = random_legal_p1(rng, false, permissive);
            let tap_btn = if rng.gen_range(3) == 0 {
                ControllerButton::B
            } else {
                ControllerButton::A
            };
            let span = 4 + rng.gen_range(24);
            let period = 2 + rng.gen_range(5);
            for step in 0..span {
                if cursor >= len {
                    break;
                }
                let p1 = if step % period == 0 {
                    hold_mask | tap_btn
                } else {
                    hold_mask & !tap_btn
                };
                let p2 = if config.allow_p2 && rng.gen_range(4) == 0 {
                    random_legal_p1(rng, config.allow_start_select, permissive)
                } else {
                    0
                };
                out.push(FrameInput::new(p1, p2));
                cursor += 1;
            }
        }
        return out;
    }

    // Fill remainder with macro hold-bursts.
    while out.len() < len {
        let p1 = random_legal_p1(rng, config.allow_start_select, permissive);
        let p2 = if config.allow_p2 && rng.gen_range(4) == 0 {
            random_legal_p1(rng, config.allow_start_select, permissive)
        } else {
            0
        };
        let hold = 1 + rng.gen_range(18);
        for _ in 0..hold {
            if out.len() >= len {
                break;
            }
            out.push(FrameInput::new(p1, p2));
        }
    }
    out
}

/// Fast per-frame execution using deferred PPU dots while observing every
/// RAM-write instruction and non-PRG fetch.
fn step_observed_frame(
    machine: &mut NesMachine,
    input: FrameInput,
    instruction_limit: u64,
    mut observer: impl FnMut(&NesMachine, nes_core::CpuStep),
) -> Result<(), String> {
    machine.set_ppu_deferral_enabled(true);
    machine.set_controller_buttons(input.port1, input.port2);
    let target_frame = machine.state.ppu.frame.saturating_add(1);
    let start_insns = machine.state.cpu.instructions;

    while machine.state.ppu.frame < target_frame {
        if machine.state.cpu.halted {
            machine.sync_ppu_dots();
            return Err("CPU halted".to_string());
        }
        if machine.state.cpu.instructions.saturating_sub(start_insns) >= instruction_limit {
            machine.sync_ppu_dots();
            return Err("instruction limit exceeded".to_string());
        }
        let step = machine.step_instruction_deferring();
        // Fast filter: only inspect accesses on memory-writing opcodes or non-PRG PC!
        let is_non_prg = step.pc_before < 0x8000 || step.pc_after < 0x8000;
        let may_write = matches!(
            step.info.operation,
            Operation::Sta
                | Operation::Stx
                | Operation::Sty
                | Operation::Inc
                | Operation::Dec
                | Operation::Asl
                | Operation::Lsr
                | Operation::Rol
                | Operation::Ror
                | Operation::Sax
                | Operation::Slo
                | Operation::Rla
                | Operation::Sre
                | Operation::Rra
                | Operation::Dcp
                | Operation::Isc
                | Operation::Ahx
                | Operation::Shx
                | Operation::Shy
                | Operation::Tas
        );
        if is_non_prg || may_write {
            observer(machine, step);
        }
    }
    machine.sync_ppu_dots();
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn run_one_episode(
    ep_id: usize,
    base_template: &NesMachine,
    corpus: &[CorpusSeed],
    model: &SearchModel,
    global_store_max: &[Option<u16>],
    global_index_max: &BTreeMap<u16, u8>,
    config: &GlitchSearchConfig,
) -> EpisodeResult {
    let mut rng = Rng::new(
        config
            .seed
            .wrapping_add((ep_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );
    let parent = select_seed(corpus, config.max_horizon_frames, &mut rng);
    let remaining_horizon = config
        .max_horizon_frames
        .saturating_sub(parent.suffix_inputs.len());
    let rollout_len = config.rollout_frames.min(remaining_horizon);
    if rollout_len == 0 {
        return EpisodeResult {
            frames_simulated: 0,
            max_horizon: parent.suffix_inputs.len(),
            oob_writes: 0,
            index_anomalies: 0,
            ram_execs: 0,
            controller_execs: 0,
            store_peaks: Vec::new(),
            index_peaks: Vec::new(),
            corrupted_value_peaks: Vec::new(),
            max_corruption_depth: u8::try_from(parent.corrupted_cells.len()).unwrap_or(u8::MAX),
            novel_writes: Vec::new(),
            new_seeds: Vec::new(),
            corruptions: Vec::new(),
            ram_exec: None,
            controller_exec: None,
        };
    }

    let rollout = generate_rollout(&mut rng, rollout_len, config);
    let mut machine = base_template.clone();
    machine.state = parent.state;
    machine.set_video_output_enabled(false);

    let mut local_store_max: Vec<Option<u16>> = global_store_max.to_vec();
    let mut local_index_max: BTreeMap<u16, u8> = global_index_max.clone();
    let mut store_peaks: Vec<(usize, u16)> = Vec::new();
    let mut index_peaks: Vec<(u16, u8)> = Vec::new();
    let mut corrupted_value_peaks: Vec<(u16, u8)> = Vec::new();
    let mut novel_writes: Vec<(u16, u16)> = Vec::new();
    let mut new_seeds: Vec<(u64, CorpusSeed)> = Vec::new();
    let mut corruptions: Vec<RawWitness> = Vec::new();
    let mut ep_corrupted_cells: Vec<u16> = parent.corrupted_cells.clone();
    let mut max_corruption_depth: u8 = u8::try_from(ep_corrupted_cells.len()).unwrap_or(u8::MAX);
    let mut ram_exec: Option<RawWitness> = None;
    let mut controller_exec: Option<RawWitness> = None;

    let mut frames_simulated = 0_u64;
    let mut oob_writes = 0_u64;
    let mut index_anomalies = 0_u64;
    let mut ram_execs = 0_u64;
    let mut controller_execs = 0_u64;

    let mut lineage_peaks: Vec<(u16, u8)> = parent.lineage_cell_peaks.clone();
    let mut suffix = parent.suffix_inputs.clone();
    // Ring of recent pre-frame states (up to 10 frames back) so when a
    // frame-flushed buffer hits a new peak offset, we can checkpoint the
    // approach frames right before the spike to stack more events onto it.
    let mut recent_states: VecDeque<(NesState, usize)> = VecDeque::with_capacity(11);
    recent_states.push_back((parent.state, suffix.len()));

    for (step_idx, &input) in rollout.iter().enumerate() {
        let rel_frame = parent.suffix_inputs.len() + step_idx;
        let mut frame_hit_new_peak = false;
        let mut frame_hit_confirmed_peak = false;
        let mut frame_hit_index_peak = false;
        let mut frame_hit_index_step = false;
        let mut frame_step_val: u8 = 0;
        let mut frame_peak_cell: Option<u16> = None;
        let mut frame_hit_corruption = false;
        let mut frame_hit_high_value_corruption = false;
        let mut frame_corrupted_val: u8 = 0;
        let mut frame_corrupted_cell: Option<u16> = None;
        let mut frame_hit_ram_exec = false;
        let mut frame_hit_ctrl_exec = false;
        let mut frame_oob_detail: Option<(u16, u16, u8, u16, u16, u8)> = None;
        let mut frame_anom_detail: Option<(&'static str, u16, u16, u8, u8)> = None;
        let mut frame_ram_detail: Option<(u16, u8)> = None;
        let mut frame_ctrl_detail: Option<(u16, u8)> = None;

        let step_res = step_observed_frame(
            &mut machine,
            input,
            config.instruction_limit_per_frame,
            |m, step| {
                if step.pc_before < 0x2000 {
                    let ram_pc = step.pc_before & 0x07FF;
                    ram_execs += 1;
                    frame_hit_ram_exec = true;
                    if frame_ram_detail.is_none() {
                        frame_ram_detail = Some((step.pc_before, step.opcode));
                    }
                    if (model.cell_flags[usize::from(ram_pc)] & CELL_CONTROLLER_DATA) != 0 {
                        controller_execs += 1;
                        frame_hit_ctrl_exec = true;
                        if frame_ctrl_detail.is_none() {
                            frame_ctrl_detail = Some((step.pc_before, step.opcode));
                        }
                    }
                }

                let store_idx_raw = model.store_by_pc[usize::from(step.pc_before)];
                let bloom_bit = writer_bloom_bit(step.pc_before);
                // Indexed stores (`ZpX`, `ZpY`, `AbX`, `AbY`) with `store_idx_raw == u16::MAX`
                // were proved safe by static analysis and must not be flagged as out-of-bounds
                // corruptions; only unanalyzed indirect pointer stores (`($zp,X)` / `($zp),Y`)
                // fall back here.
                let is_indirect_write = matches!(
                    step.info.mode,
                    AddressMode::IndexedIndirectX | AddressMode::IndirectIndexedY
                );

                for acc in &m.last_accesses {
                    if acc.kind != BusAccessKind::Write || acc.address >= 0x2000 {
                        continue;
                    }
                    let ram_addr = acc.address & 0x07FF;
                    let flags = model.cell_flags[usize::from(ram_addr)];
                    let is_novel_writer =
                        (model.baseline_writer_bloom[usize::from(ram_addr)] & bloom_bit) == 0;

                    if is_novel_writer && novel_writes.len() < 32 {
                        novel_writes.push((step.pc_before, ram_addr));
                    }

                    if store_idx_raw != u16::MAX {
                        let sidx = usize::from(store_idx_raw);
                        let store = &model.watched_stores[sidx];
                        if let Some(off) = effective_store_offset(store, ram_addr) {
                            let exceeds_baseline =
                                model.baseline_store_max[sidx].is_none_or(|b| off > b);
                            if local_store_max[sidx].is_none_or(|cur| off > cur) {
                                local_store_max[sidx] = Some(off);
                                store_peaks.push((sidx, off));
                                if store.confirmed_unbounded_index
                                    || store.risk_tier <= 2
                                    || (off >= store.inferred_extent && exceeds_baseline)
                                {
                                    frame_hit_new_peak = true;
                                    if store.confirmed_unbounded_index {
                                        frame_hit_confirmed_peak = true;
                                    }
                                }
                            }
                            if off >= store.inferred_extent && exceeds_baseline {
                                oob_writes += 1;
                                let hit_high_value = (flags
                                    & (CELL_WATCHED_INDEX
                                        | CELL_WATCHED_SELECTOR
                                        | CELL_HIGH_VALUE_SPILL))
                                    != 0;
                                if hit_high_value && is_novel_writer {
                                    frame_hit_corruption = true;
                                    frame_hit_high_value_corruption = true;
                                    frame_peak_cell = Some(ram_addr);
                                    if acc.value >= frame_corrupted_val {
                                        frame_corrupted_val = acc.value;
                                        frame_corrupted_cell = Some(ram_addr);
                                    }
                                    corrupted_value_peaks.push((ram_addr, acc.value));
                                    if frame_oob_detail
                                        .is_none_or(|d| 1 < d.5 || (1 == d.5 && acc.value > d.2))
                                    {
                                        frame_oob_detail = Some((
                                            step.pc_before,
                                            ram_addr,
                                            acc.value,
                                            off,
                                            store.inferred_extent,
                                            1,
                                        ));
                                    }
                                }
                            }
                        }
                    }

                    if (flags & (CELL_WATCHED_INDEX | CELL_WATCHED_SELECTOR)) != 0 {
                        if (flags & CELL_WATCHED_INDEX) != 0 {
                            let cur_max = local_index_max.get(&ram_addr).copied();
                            let prev_lineage = lineage_peaks
                                .iter()
                                .find(|&&(c, _)| c == ram_addr)
                                .map_or(0, |&(_, v)| v);
                            // Ignore cells whose baseline value was already near/above
                            // the observed value and never resets (e.g. steady audio pointers).
                            let resets_to_zero = model
                                .baseline_cell_values
                                .get(&ram_addr)
                                .is_some_and(|mask| bitset_contains(mask, 0));
                            if acc.value > prev_lineage {
                                if let Some(slot) =
                                    lineage_peaks.iter_mut().find(|(c, _)| *c == ram_addr)
                                {
                                    slot.1 = acc.value;
                                } else {
                                    lineage_peaks.push((ram_addr, acc.value));
                                }
                            }
                            if cur_max.is_none_or(|cur| acc.value > cur) {
                                local_index_max.insert(ram_addr, acc.value);
                                index_peaks.push((ram_addr, acc.value));
                                frame_hit_index_peak = true;
                                frame_hit_new_peak = true;
                                frame_peak_cell = Some(ram_addr);
                                frame_step_val = frame_step_val.max(acc.value);
                            } else if resets_to_zero && acc.value >= 24 && acc.value > prev_lineage
                            {
                                // Stepping-stone hill-climb on frame-resetting index buffers:
                                // beats this seed's own lineage peak for this cell.
                                frame_hit_index_step = true;
                                frame_hit_new_peak = true;
                                frame_peak_cell = Some(ram_addr);
                                frame_step_val = frame_step_val.max(acc.value);
                            } else if resets_to_zero
                                && cur_max.is_some_and(|cur| {
                                    cur >= 16 && acc.value >= cur.saturating_sub(3)
                                })
                            {
                                frame_hit_new_peak = true;
                                if frame_peak_cell.is_none() {
                                    frame_peak_cell = Some(ram_addr);
                                }
                                frame_step_val = frame_step_val.max(acc.value);
                            }
                        }
                        let unseen_val = model
                            .baseline_cell_values
                            .get(&ram_addr)
                            .is_some_and(|mask| !bitset_contains(mask, acc.value));
                        let oob_selector = (flags & CELL_WATCHED_SELECTOR) != 0
                            && u16::from(acc.value)
                                >= model.selector_min_table_len[usize::from(ram_addr)]
                            && unseen_val;
                        let is_oob_or_indirect = if store_idx_raw == u16::MAX {
                            is_indirect_write
                        } else {
                            let sidx = usize::from(store_idx_raw);
                            let store = &model.watched_stores[sidx];
                            effective_store_offset(store, ram_addr)
                                .is_some_and(|off| off >= store.inferred_extent)
                        };
                        if is_novel_writer && is_oob_or_indirect {
                            index_anomalies += 1;
                            frame_hit_corruption = true;
                            frame_hit_high_value_corruption = true;
                            frame_peak_cell = Some(ram_addr);
                            if acc.value >= frame_corrupted_val {
                                frame_corrupted_val = acc.value;
                                frame_corrupted_cell = Some(ram_addr);
                            }
                            corrupted_value_peaks.push((ram_addr, acc.value));
                            if frame_anom_detail
                                .is_none_or(|d| 1 < d.4 || (1 == d.4 && acc.value > d.3))
                            {
                                frame_anom_detail = Some((
                                    "novel_index_or_selector_write",
                                    step.pc_before,
                                    ram_addr,
                                    acc.value,
                                    1,
                                ));
                            }
                        } else if oob_selector {
                            index_anomalies += 1;
                            frame_hit_corruption = true;
                            frame_hit_high_value_corruption = true;
                            frame_peak_cell = Some(ram_addr);
                            frame_corrupted_val = frame_corrupted_val.max(acc.value);
                            frame_corrupted_cell = Some(ram_addr);
                            corrupted_value_peaks.push((ram_addr, acc.value));
                            if frame_anom_detail.is_none_or(|d| 0 < d.4) {
                                frame_anom_detail = Some((
                                    "oob_selector_value",
                                    step.pc_before,
                                    ram_addr,
                                    acc.value,
                                    0,
                                ));
                            }
                        } else if unseen_val {
                            // Normal writer pushing a watched index/selector to a
                            // baseline-unseen value = buffer pressure (peak seed).
                            frame_hit_new_peak = true;
                        }
                    }
                }
            },
        );

        frames_simulated += 1;
        suffix.push(input);

        if step_res.is_err() {
            // Even if the CPU halted later in this frame, keep any RAM/controller execution seen before halt.
            if frame_hit_ctrl_exec && controller_exec.is_none() {
                if let Some((pc, op)) = frame_ctrl_detail {
                    controller_exec = Some(RawWitness {
                        kind: "controller_execution",
                        prefix_len: parent.prefix_len,
                        relative_frame: rel_frame,
                        pc,
                        address: pc & 0x07FF,
                        value: op,
                        offset: None,
                        inferred_extent: None,
                        impact_rank: 0,
                        corruption_depth: max_corruption_depth,
                        suffix_inputs: suffix.clone(),
                    });
                }
            }
            if frame_hit_ram_exec && ram_exec.is_none() {
                if let Some((pc, op)) = frame_ram_detail {
                    ram_exec = Some(RawWitness {
                        kind: "ram_execution",
                        prefix_len: parent.prefix_len,
                        relative_frame: rel_frame,
                        pc,
                        address: pc & 0x07FF,
                        value: op,
                        offset: None,
                        inferred_extent: None,
                        impact_rank: 0,
                        corruption_depth: max_corruption_depth,
                        suffix_inputs: suffix.clone(),
                    });
                }
            }
            break;
        }

        if frame_hit_ctrl_exec && controller_exec.is_none() {
            if let Some((pc, op)) = frame_ctrl_detail {
                controller_exec = Some(RawWitness {
                    kind: "controller_execution",
                    prefix_len: parent.prefix_len,
                    relative_frame: rel_frame,
                    pc,
                    address: pc & 0x07FF,
                    value: op,
                    offset: None,
                    inferred_extent: None,
                    impact_rank: 0,
                    corruption_depth: max_corruption_depth,
                    suffix_inputs: suffix.clone(),
                });
            }
        }
        if frame_hit_ram_exec && ram_exec.is_none() {
            if let Some((pc, op)) = frame_ram_detail {
                ram_exec = Some(RawWitness {
                    kind: "ram_execution",
                    prefix_len: parent.prefix_len,
                    relative_frame: rel_frame,
                    pc,
                    address: pc & 0x07FF,
                    value: op,
                    offset: None,
                    inferred_extent: None,
                    impact_rank: 0,
                    corruption_depth: max_corruption_depth,
                    suffix_inputs: suffix.clone(),
                });
            }
        }
        if frame_hit_high_value_corruption {
            if let Some(cell) = frame_corrupted_cell {
                if !ep_corrupted_cells.contains(&cell) {
                    ep_corrupted_cells.push(cell);
                }
            }
            let cur_depth = u8::try_from(ep_corrupted_cells.len()).unwrap_or(u8::MAX);
            max_corruption_depth = max_corruption_depth.max(cur_depth);
        }
        if frame_hit_corruption && corruptions.len() < 4 {
            let cur_depth = u8::try_from(ep_corrupted_cells.len()).unwrap_or(1).max(1);
            if let Some((pc, addr, val, off, ext, rank)) = frame_oob_detail {
                let adj_rank = if cur_depth >= 2 { 0 } else { rank };
                if let Some(existing) = corruptions
                    .iter_mut()
                    .find(|w| w.pc == pc && w.address == addr)
                {
                    if (cur_depth, val) > (existing.corruption_depth, existing.value) {
                        existing.value = val;
                        existing.offset = Some(off);
                        existing.relative_frame = rel_frame;
                        existing.impact_rank = adj_rank;
                        existing.corruption_depth = cur_depth;
                        existing.suffix_inputs.clone_from(&suffix);
                    }
                } else {
                    corruptions.push(RawWitness {
                        kind: "oob_ram_write",
                        prefix_len: parent.prefix_len,
                        relative_frame: rel_frame,
                        pc,
                        address: addr,
                        value: val,
                        offset: Some(off),
                        inferred_extent: Some(ext),
                        impact_rank: adj_rank,
                        corruption_depth: cur_depth,
                        suffix_inputs: suffix.clone(),
                    });
                }
            } else if let Some((kind, pc, addr, val, rank)) = frame_anom_detail {
                let adj_rank = if cur_depth >= 2 { 0 } else { rank };
                if let Some(existing) = corruptions
                    .iter_mut()
                    .find(|w| w.pc == pc && w.address == addr)
                {
                    if (cur_depth, val) > (existing.corruption_depth, existing.value) {
                        existing.value = val;
                        existing.relative_frame = rel_frame;
                        existing.impact_rank = adj_rank;
                        existing.corruption_depth = cur_depth;
                        existing.suffix_inputs.clone_from(&suffix);
                    }
                } else {
                    corruptions.push(RawWitness {
                        kind,
                        prefix_len: parent.prefix_len,
                        relative_frame: rel_frame,
                        pc,
                        address: addr,
                        value: val,
                        offset: None,
                        inferred_extent: None,
                        impact_rank: adj_rank,
                        corruption_depth: cur_depth,
                        suffix_inputs: suffix.clone(),
                    });
                }
            }
        }

        if (frame_hit_high_value_corruption || frame_hit_index_peak || frame_hit_index_step)
            && new_seeds.len() < 4
        {
            let cur_depth = u8::try_from(ep_corrupted_cells.len()).unwrap_or(u8::MAX);
            let prio = if frame_hit_high_value_corruption {
                let downstream_req = frame_corrupted_cell
                    .map_or(0, |c| model.cell_downstream_required_offset[usize::from(c)]);
                let value_bonus = u32::from(frame_corrupted_val) * 2;
                let req_bonus = if downstream_req > 0
                    && u16::from(frame_corrupted_val) >= downstream_req
                {
                    300
                } else if downstream_req > 0 && u16::from(frame_corrupted_val) * 2 >= downstream_req
                {
                    120
                } else {
                    0
                };
                if cur_depth >= 2 {
                    600 + value_bonus + req_bonus
                } else {
                    340 + value_bonus + req_bonus
                }
            } else if frame_hit_index_peak {
                260
            } else {
                60 + u32::from(frame_step_val).min(100) * 2
            };
            let h = coarse_state_hash(&machine.state, model);
            new_seeds.push((
                h,
                CorpusSeed {
                    state: machine.state,
                    prefix_len: parent.prefix_len,
                    suffix_inputs: suffix.clone(),
                    priority: prio,
                    level: if frame_hit_high_value_corruption {
                        GlitchAchievementLevel::CorruptionWitnessed
                    } else {
                        parent.level
                    },
                    is_corruption_seed: true,
                    corrupted_cells: ep_corrupted_cells.clone(),
                    source_cell: frame_peak_cell,
                    lineage_cell_peaks: lineage_peaks.clone(),
                },
            ));
            // Also save an approach checkpoint 6-8 frames before the spike so
            // frame-flushed buffers can be pushed even further.
            if let Some((approach_state, approach_len)) = recent_states
                .iter()
                .find(|(_, len)| suffix.len().saturating_sub(*len) >= 6)
                .or_else(|| recent_states.front())
            {
                if *approach_len < suffix.len() {
                    let hp = coarse_state_hash(approach_state, model);
                    new_seeds.push((
                        hp,
                        CorpusSeed {
                            state: *approach_state,
                            prefix_len: parent.prefix_len,
                            suffix_inputs: suffix[..*approach_len].to_vec(),
                            priority: prio,
                            level: parent.level,
                            is_corruption_seed: true,
                            corrupted_cells: parent.corrupted_cells.clone(),
                            source_cell: frame_peak_cell,
                            lineage_cell_peaks: lineage_peaks.clone(),
                        },
                    ));
                }
            }
        } else if (frame_hit_corruption || frame_hit_new_peak) && new_seeds.len() < 4 {
            let h = coarse_state_hash(&machine.state, model);
            let peak_prio = if frame_hit_confirmed_peak { 110 } else { 45 };
            new_seeds.push((
                h,
                CorpusSeed {
                    state: machine.state,
                    prefix_len: parent.prefix_len,
                    suffix_inputs: suffix.clone(),
                    priority: peak_prio,
                    level: if frame_hit_corruption {
                        GlitchAchievementLevel::CorruptionWitnessed
                    } else {
                        parent.level
                    },
                    is_corruption_seed: true,
                    corrupted_cells: ep_corrupted_cells.clone(),
                    source_cell: frame_peak_cell,
                    lineage_cell_peaks: lineage_peaks.clone(),
                },
            ));
            if let Some((approach_state, approach_len)) = recent_states
                .iter()
                .find(|(_, len)| suffix.len().saturating_sub(*len) >= 4)
                .or_else(|| recent_states.front())
            {
                if *approach_len < suffix.len() {
                    let hp = coarse_state_hash(approach_state, model);
                    new_seeds.push((
                        hp,
                        CorpusSeed {
                            state: *approach_state,
                            prefix_len: parent.prefix_len,
                            suffix_inputs: suffix[..*approach_len].to_vec(),
                            priority: peak_prio,
                            level: parent.level,
                            is_corruption_seed: true,
                            corrupted_cells: parent.corrupted_cells.clone(),
                            source_cell: frame_peak_cell,
                            lineage_cell_peaks: lineage_peaks.clone(),
                        },
                    ));
                }
            }
        }

        if (config.stop_on_controller_exec && controller_exec.is_some())
            || (config.stop_on_ram_exec && ram_exec.is_some())
        {
            break;
        }

        if recent_states.len() >= 10 {
            recent_states.pop_front();
        }
        recent_states.push_back((machine.state, suffix.len()));
    }

    // Harvest end-of-episode state for general state-space diversity.
    if new_seeds.len() < 4 && !machine.state.cpu.halted {
        let h = coarse_state_hash(&machine.state, model);
        new_seeds.push((
            h,
            CorpusSeed {
                state: machine.state,
                prefix_len: parent.prefix_len,
                suffix_inputs: suffix.clone(),
                priority: if novel_writes.is_empty() { 8 } else { 22 },
                level: parent.level,
                is_corruption_seed: false,
                corrupted_cells: ep_corrupted_cells,
                source_cell: None,
                lineage_cell_peaks: lineage_peaks,
            },
        ));
    }

    EpisodeResult {
        frames_simulated,
        max_horizon: suffix.len(),
        oob_writes,
        index_anomalies,
        ram_execs,
        controller_execs,
        store_peaks,
        index_peaks,
        corrupted_value_peaks,
        max_corruption_depth,
        novel_writes,
        new_seeds,
        corruptions,
        ram_exec,
        controller_exec,
    }
}

struct EscalationResult {
    trials_run: usize,
    frames_simulated: u64,
    controller_execs: u64,
    controller_witness: Option<RawWitness>,
}

/// Given a concrete RAM-execution witness, systematically try Pause/Wait
/// insertions and small timing shifts on its prefix to test whether RAM state
/// alignment pivots execution into controller-data RAM.
#[allow(clippy::too_many_lines)]
fn run_ram_exec_escalation(
    base_template: &NesMachine,
    start_state: &NesState,
    ram_witness: &RawWitness,
    model: &SearchModel,
    config: &GlitchSearchConfig,
    wall_start: Instant,
) -> EscalationResult {
    let orig = &ram_witness.suffix_inputs;
    let mut trial_sequences: Vec<Vec<FrameInput>> = Vec::new();

    if config.allow_start_select && orig.len() >= 4 {
        // Try Pause (Start -> wait k -> Start) at several points before the jump.
        let mut insert_points = Vec::new();
        let mut p = orig.len().saturating_sub(4);
        while insert_points.len() < 4 {
            insert_points.push(p);
            if p < 12 {
                break;
            }
            p -= 12;
        }
        for &ins_at in &insert_points {
            for wait in [4_usize, 10, 18, 28, 36, 44, 52, 60] {
                let mut seq = Vec::with_capacity(orig.len() + wait + 8);
                seq.extend_from_slice(&orig[..ins_at]);
                seq.push(FrameInput::new(ControllerButton::START, 0));
                for _ in 0..wait {
                    seq.push(FrameInput::new(0, 0));
                }
                seq.push(FrameInput::new(ControllerButton::START, 0));
                seq.extend_from_slice(&orig[ins_at..]);
                for _ in 0..6 {
                    seq.push(FrameInput::new(0, 0));
                }
                trial_sequences.push(seq);
            }
        }
    }

    // Also try extending the witness by 6 frames (in case controller execution
    // happens on the frame immediately after the first RAM jump!).
    let mut extended = orig.clone();
    for _ in 0..6 {
        extended.push(FrameInput::new(0, 0));
    }
    trial_sequences.push(extended);

    let results: Vec<(u64, u64, Option<RawWitness>)> =
        parallel::map_ordered(&trial_sequences, |_, seq| {
            if config.max_seconds > 0.0 && wall_start.elapsed().as_secs_f64() >= config.max_seconds
            {
                return (0, 0, None);
            }
            let mut m = base_template.clone();
            m.state = *start_state;
            m.set_video_output_enabled(false);
            let mut frames = 0_u64;
            let mut ctrl_hits = 0_u64;
            let mut ctrl_witness = None;
            for (idx, &inp) in seq.iter().enumerate() {
                let mut hit: Option<(u16, u8)> = None;
                let res =
                    step_observed_frame(&mut m, inp, config.instruction_limit_per_frame, |_, s| {
                        if s.pc_before < 0x2000 {
                            let ram_pc = s.pc_before & 0x07FF;
                            if (model.cell_flags[usize::from(ram_pc)] & CELL_CONTROLLER_DATA) != 0 {
                                ctrl_hits += 1;
                                if hit.is_none() {
                                    hit = Some((s.pc_before, s.opcode));
                                }
                            }
                        }
                    });
                frames += 1;
                if let Some((pc, op)) = hit {
                    ctrl_witness = Some(RawWitness {
                        kind: "controller_execution",
                        prefix_len: ram_witness.prefix_len,
                        relative_frame: idx,
                        pc,
                        address: pc & 0x07FF,
                        value: op,
                        offset: None,
                        inferred_extent: None,
                        impact_rank: 0,
                        corruption_depth: ram_witness.corruption_depth,
                        suffix_inputs: seq[..=idx].to_vec(),
                    });
                    break;
                }
                if res.is_err() {
                    break;
                }
            }
            (frames, ctrl_hits, ctrl_witness)
        });

    let mut frames_simulated = 0_u64;
    let mut controller_execs = 0_u64;
    let mut controller_witness = None;
    let mut trials_run = 0_usize;
    for (frames, hits, w) in results {
        if frames > 0 {
            trials_run += 1;
        }
        frames_simulated = frames_simulated.saturating_add(frames);
        controller_execs = controller_execs.saturating_add(hits);
        if controller_witness.is_none() {
            if let Some(found) = w {
                controller_witness = Some(found);
            }
        }
    }

    EscalationResult {
        trials_run,
        frames_simulated,
        controller_execs,
        controller_witness,
    }
}

/// Independently verify a witness by replaying the full input sequence from
/// pristine power-on on a fresh reference interpreter machine.
fn verify_witness_from_power_on(
    cartridge: &Cartridge,
    prefix_inputs: &[FrameInput],
    startup_frame_count: u16,
    raw: &RawWitness,
    model: &SearchModel,
    config: &GlitchSearchConfig,
) -> GlitchWitness {
    let mut full_inputs = prefix_inputs.to_vec();
    full_inputs.extend_from_slice(&raw.suffix_inputs);
    let startup = usize::from(startup_frame_count);
    let absolute_frame = prefix_inputs.len() + raw.relative_frame;

    let mut verified = false;
    if let Ok(mut machine) = NesMachine::new(cartridge.clone()) {
        machine.reset_pristine();
        machine.set_video_output_enabled(false);
        let _ = machine.set_execution_engine(ExecutionEngine::Interpreter);
        for (abs_idx, &inp) in full_inputs.iter().enumerate().skip(startup) {
            let check_this_frame = abs_idx >= prefix_inputs.len();
            let res = if check_this_frame {
                machine.set_ppu_deferral_enabled(false);
                run_frame_with_phase(
                    &mut machine,
                    inp,
                    config.instruction_limit_per_frame,
                    config.frame_driver,
                    |m, step| {
                        if verified {
                            return;
                        }
                        match raw.kind {
                            "controller_execution" => {
                                if step.pc_before < 0x2000
                                    && (model.cell_flags[usize::from(step.pc_before & 0x07FF)]
                                        & CELL_CONTROLLER_DATA)
                                        != 0
                                {
                                    verified = true;
                                }
                            }
                            "ram_execution" => {
                                if step.pc_before < 0x2000 {
                                    verified = true;
                                }
                            }
                            "oob_ram_write" if step.pc_before == raw.pc => {
                                for acc in &m.last_accesses {
                                    if acc.kind == BusAccessKind::Write
                                        && acc.address < 0x2000
                                        && (acc.address & 0x07FF) == raw.address
                                    {
                                        verified = true;
                                    }
                                }
                            }
                            "index_or_selector_anomaly"
                            | "novel_index_or_selector_write"
                            | "oob_selector_value"
                                if step.pc_before == raw.pc =>
                            {
                                for acc in &m.last_accesses {
                                    if acc.kind == BusAccessKind::Write
                                        && acc.address < 0x2000
                                        && (acc.address & 0x07FF) == raw.address
                                        && acc.value == raw.value
                                    {
                                        verified = true;
                                    }
                                }
                            }
                            _ => {}
                        }
                    },
                )
                .map(|_| ())
                .map_err(|e| e.to_string())
            } else {
                step_observed_frame(
                    &mut machine,
                    inp,
                    config.instruction_limit_per_frame,
                    |_, _| {},
                )
            };
            if verified || res.is_err() {
                break;
            }
        }
    }

    GlitchWitness {
        kind: raw.kind,
        absolute_frame,
        relative_frame: raw.relative_frame,
        pc: raw.pc,
        address: raw.address,
        value: raw.value,
        offset: raw.offset,
        inferred_extent: raw.inferred_extent,
        verified_from_power_on: verified,
        total_input_frames: full_inputs.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::{run_glitch_search, GlitchAchievementLevel, GlitchSearchConfig};
    use crate::glitch_scan::synthetic_roms::{
        build_buffer_overflow_test_rom, build_indirect_jump_zp_wrap_test_rom,
    };
    use nes_core::LegalityMode;

    #[test]
    fn dynamic_search_finds_planted_bug_from_power_on_to_controller_execution() {
        let rom_bytes = build_buffer_overflow_test_rom(false);
        let config = GlitchSearchConfig {
            seed: 42,
            max_seconds: 15.0,
            max_episodes: 400,
            max_total_frames: 0,
            rollout_frames: 32,
            max_horizon_frames: 64,
            instruction_limit_per_frame: 20_000,
            legality_mode: LegalityMode::StrictNoContradictoryDirections,
            allow_p2: false,
            allow_start_select: true,
            max_corpus_size: 64,
            stop_on_controller_exec: true,
            stop_on_ram_exec: false,
            ..GlitchSearchConfig::default()
        };

        let outcome = run_glitch_search(&rom_bytes, None, 0, "power_on".to_string(), &config)
            .expect("glitch search completes");

        assert_eq!(
            outcome.report.level_reached,
            GlitchAchievementLevel::ControllerExecutionWitnessed,
            "expected Level C controller execution on planted-bug ROM, got {:?} (coverage={:?})",
            outcome.report.level_reached,
            outcome.report.coverage
        );
        let ctrl = outcome
            .report
            .controller_execution_witness
            .expect("controller witness present");
        assert!(ctrl.verified_from_power_on);
        assert_eq!(ctrl.address, 0x0010);
        assert!(outcome.best_replay.is_some());
        assert!(outcome
            .report
            .coverage
            .controller_data_addresses
            .contains(&0x0010));
    }

    #[test]
    fn dynamic_search_reports_nothing_and_coverage_on_corrected_twin_rom() {
        let rom_bytes = build_buffer_overflow_test_rom(true);
        let config = GlitchSearchConfig {
            seed: 42,
            max_seconds: 10.0,
            max_episodes: 80,
            max_total_frames: 0,
            rollout_frames: 24,
            max_horizon_frames: 48,
            instruction_limit_per_frame: 20_000,
            legality_mode: LegalityMode::StrictNoContradictoryDirections,
            allow_p2: false,
            allow_start_select: true,
            max_corpus_size: 32,
            stop_on_controller_exec: true,
            stop_on_ram_exec: false,
            ..GlitchSearchConfig::default()
        };

        let outcome = run_glitch_search(&rom_bytes, None, 0, "power_on".to_string(), &config)
            .expect("glitch search completes");

        assert_eq!(outcome.report.level_reached, GlitchAchievementLevel::None);
        assert_eq!(outcome.report.static_unsafe_store_count, 0);
        assert!(outcome.report.corruption_witness.is_none());
        assert!(outcome.report.ram_execution_witness.is_none());
        assert!(outcome.report.controller_execution_witness.is_none());
        assert!(outcome.best_replay.is_none());
        assert_eq!(outcome.report.coverage.episodes_run, 80);
        assert!(outcome.report.coverage.frames_simulated > 0);
        assert!(!outcome.report.coverage.not_covered.is_empty());
    }

    #[test]
    fn dynamic_search_finds_indirect_jmp_slot_loop_bug_to_controller_execution() {
        let rom_bytes = build_indirect_jump_zp_wrap_test_rom(false);
        let config = GlitchSearchConfig {
            seed: 42,
            max_seconds: 15.0,
            max_episodes: 400,
            max_total_frames: 0,
            rollout_frames: 32,
            max_horizon_frames: 64,
            instruction_limit_per_frame: 20_000,
            legality_mode: LegalityMode::StrictNoContradictoryDirections,
            allow_p2: false,
            allow_start_select: true,
            max_corpus_size: 64,
            stop_on_controller_exec: true,
            stop_on_ram_exec: false,
            ..GlitchSearchConfig::default()
        };

        let outcome = run_glitch_search(&rom_bytes, None, 0, "power_on".to_string(), &config)
            .expect("glitch search completes");

        assert_eq!(
            outcome.report.level_reached,
            GlitchAchievementLevel::ControllerExecutionWitnessed,
            "expected Level C controller execution on indirect-jmp slot-loop ROM, got {:?} (coverage={:?})",
            outcome.report.level_reached,
            outcome.report.coverage
        );
        let ctrl = outcome
            .report
            .controller_execution_witness
            .expect("controller witness present");
        assert!(ctrl.verified_from_power_on);
        assert_eq!(ctrl.address, 0x0010);
        assert!(outcome.best_replay.is_some());
    }

    #[test]
    fn dynamic_search_reports_nothing_on_guarded_indirect_jmp_twin_rom() {
        let rom_bytes = build_indirect_jump_zp_wrap_test_rom(true);
        let config = GlitchSearchConfig {
            seed: 42,
            max_seconds: 10.0,
            max_episodes: 80,
            max_total_frames: 0,
            rollout_frames: 24,
            max_horizon_frames: 48,
            instruction_limit_per_frame: 20_000,
            legality_mode: LegalityMode::StrictNoContradictoryDirections,
            allow_p2: false,
            allow_start_select: true,
            max_corpus_size: 32,
            stop_on_controller_exec: true,
            stop_on_ram_exec: false,
            ..GlitchSearchConfig::default()
        };

        let outcome = run_glitch_search(&rom_bytes, None, 0, "power_on".to_string(), &config)
            .expect("glitch search completes");

        assert_eq!(outcome.report.level_reached, GlitchAchievementLevel::None);
        assert_eq!(outcome.report.static_unsafe_store_count, 0);
        assert!(outcome.report.corruption_witness.is_none());
        assert!(outcome.report.ram_execution_witness.is_none());
        assert!(outcome.report.controller_execution_witness.is_none());
        assert!(outcome.best_replay.is_none());
        assert_eq!(outcome.report.coverage.episodes_run, 80);
        assert!(!outcome.report.coverage.not_covered.is_empty());
    }
}
