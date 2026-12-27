//! Bounded, legal-input ACE reachability search for the SMB1 NROM target.
//!
//! This module is deliberately separate from speedrun scoring. It observes
//! the machine while each candidate frame is executed, so a short-lived
//! non-PRG transition cannot disappear at the frame handoff. The search is
//! bounded, deterministic, and uses the same physical-controller legality
//! policy as the ordinary replay/search APIs by default.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use nes_core::{BusAccessKind, CpuStep, FrameInput, LegalityMode, NesMachine, Operation, Replay};
use nes_debugger::{
    CpuAddressRegion, StackTableDispatchContext, StackTableDispatchEvent,
    StackTableDispatchObserver, StackTableSelectorOrigin,
};
use nes_disasm::scan_stack_table_dispatches;
use serde::{Deserialize, Serialize};

use crate::smb1::{
    Smb1FrameState, Smb1WaypointHit, Smb1WaypointProfile, AREA_NUMBER, AREA_POINTER, AREA_TYPE,
    FRAME_RULE, GAME_ENGINE_SUBROUTINE, LEVEL_NUMBER, OPER_MODE, OPER_MODE_TASK, PLAYER_STATE,
    WORLD_NUMBER,
};
use crate::{
    run_frame_with_phase, validate_inputs, FrameDriverConfig, HarnessError, SearchConfig,
    SearchStats,
};

/// Stable JSON schema identifier for the bounded NROM ACE search.
pub const ACE_SEARCH_SCHEMA: &str = "nes-smb1-nrom-ace-search";

/// Current report version for [`ACE_SEARCH_SCHEMA`].
pub const ACE_SEARCH_SCHEMA_VERSION: u32 = 16;

/// Number of canonical SMB1 levels in Worlds 1-8.
pub const SMB1_ACE_LEVEL_COUNT: usize = 32;

/// Canonical level coverage observed while an all-world replay is indexed.
///
/// This deliberately uses `(world, level)` rather than the richer area/type
/// dispatch identity. A warp, bonus room, or alternate area can produce many
/// dispatch identities for one level, while a level with no selected static
/// candidate dispatch must still count as visited by the source route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AceLevelCoverage {
    /// Bit `world * 4 + level` is set after an active SMB1 engine frame has
    /// observed that canonical world/level pair.
    pub observed_level_mask: u32,
    /// Number of set bits in [`Self::observed_level_mask`].
    pub observed_level_count: usize,
}

impl AceLevelCoverage {
    /// Empty coverage used before a replay has executed.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            observed_level_mask: 0,
            observed_level_count: 0,
        }
    }

    /// Whether all canonical Worlds 1-8 / Levels 1-4 were observed.
    #[must_use]
    pub const fn is_complete(self) -> bool {
        self.observed_level_mask == u32::MAX
    }

    /// Return observed canonical levels in deterministic world/level order.
    #[must_use]
    pub fn observed_levels(self) -> Vec<(u8, u8)> {
        canonical_smb1_levels()
            .filter(|(world, level)| {
                self.observed_level_mask & canonical_smb1_level_bit(*world, *level) != 0
            })
            .collect()
    }

    /// Return canonical levels absent from the observed coverage mask.
    #[must_use]
    pub fn missing_levels(self) -> Vec<(u8, u8)> {
        canonical_smb1_levels()
            .filter(|(world, level)| {
                self.observed_level_mask & canonical_smb1_level_bit(*world, *level) == 0
            })
            .collect()
    }
}

fn canonical_smb1_levels() -> impl Iterator<Item = (u8, u8)> {
    (0_u8..8).flat_map(|world| (0_u8..4).map(move |level| (world, level)))
}

const fn canonical_smb1_level_bit(world: u8, level: u8) -> u32 {
    1_u32 << (world as u32 * 4 + level as u32)
}

fn observe_canonical_smb1_level(mask: &mut u32, machine: &NesMachine) {
    let state = Smb1FrameState::from_machine(machine);
    if state.operation_mode == 1 && state.world_number < 8 && state.level_number < 4 {
        *mask |= canonical_smb1_level_bit(state.world_number, state.level_number);
    }
}

/// Known SMB1 NROM raw dispatch targets from the static candidate manifest.
///
/// This remains the default search set. A caller can select one or more
/// manifest raw targets with [`search_ace_with_targets`] when a ranked,
/// bounded diagnostic is more useful than searching both leads together.
pub const ACE_SEARCH_DEFAULT_TARGETS: &[u16] = &[0x53AE, 0x1181];

/// Frequency is descriptive metadata, never a rejection or promotion gate.
pub const ACE_SEARCH_RARITY_POLICY: &str = "frequency_not_an_exclusion_gate";

/// The bounded beam does not estimate real-world route frequency.
pub const ACE_SEARCH_FREQUENCY_STATUS: &str = "not_estimated_by_bounded_search";

/// One static JumpEngine call/table identity used to filter a bounded replay
/// dispatch index. The selector and target are intentionally not part of the
/// site identity: an anchor is useful precisely when the baseline reaches the
/// site with a nearby, but not exact, selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AceSearchDispatchSite {
    /// Direct JSR caller recognized by static analysis.
    pub call_address: u16,
    /// Stack-table helper address.
    pub helper_address: u16,
    /// Pointer-table base immediately after the caller.
    pub table_address: u16,
}

/// Serializable fixed-width representation of one dynamic dispatch anchor.
/// This avoids making the generic debugger depend on the search report's JSON
/// schema while preserving the level identity and selector provenance needed by
/// horizon search and AI consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AceSearchDispatchAnchorEvent {
    /// Replay input frame containing the terminal helper dispatch.
    pub input_frame: usize,
    /// Zero-based instruction index in the bounded replay trace.
    pub instruction_index: u64,
    /// CPU cycles at the terminal dispatch boundary.
    pub cpu_cycles: u64,
    /// PPU frame at the terminal dispatch boundary.
    pub ppu_frame: u64,
    /// PPU scanline at the terminal dispatch boundary.
    pub scanline: u16,
    /// PPU dot at the terminal dispatch boundary.
    pub dot: u16,
    /// SMB1/SMB2J-like context sampled at the dispatch.
    pub smb1_context: AceSearchSmb1DispatchContext,
    /// Direct JSR caller.
    pub call_address: u16,
    /// Stack-table helper.
    pub helper_address: u16,
    /// Pointer-table base.
    pub table_address: u16,
    /// Accumulator value at helper entry.
    pub selector_a: u8,
    /// Effective table index selected by the helper.
    pub table_index: u8,
    /// Actual pointer target.
    pub target_pc: u16,
    /// Runtime target region.
    pub target_region: &'static str,
    /// Fail-closed runtime target classification.
    pub target_kind: &'static str,
    /// Statically retained target at the selected index, if any.
    pub static_target: Option<u16>,
    /// Raw target retained by the bounded static scan, if any.
    pub raw_target: Option<u16>,
    /// Selector source provenance.
    pub selector_origin: AceSearchSelectorOrigin,
}

impl From<StackTableDispatchEvent> for AceSearchDispatchAnchorEvent {
    fn from(event: StackTableDispatchEvent) -> Self {
        Self {
            input_frame: event.input_frame.unwrap_or_default(),
            instruction_index: event.instruction_index,
            cpu_cycles: event.cpu_cycles,
            ppu_frame: event.frame,
            scanline: event.scanline,
            dot: event.dot,
            smb1_context: event.smb1_context.into(),
            call_address: event.call_address,
            helper_address: event.helper_address,
            table_address: event.table_address,
            selector_a: event.selector_a,
            table_index: event.table_index,
            target_pc: event.target_pc,
            target_region: event.target_region.label(),
            target_kind: event.target_kind.label(),
            static_target: event.static_target,
            raw_target: event.raw_target,
            selector_origin: event.selector_origin.into(),
        }
    }
}

/// Bounded result of indexing selected baseline dispatch sites.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AceSearchDispatchIndex {
    /// Distinct course/site/selector/target events retained in execution order.
    ///
    /// Once the fixed event bound is reached, the index evicts an event from an
    /// overrepresented course/site/selector-kind bucket before dropping a new
    /// bucket. This keeps the bounded search level- and selector-aware without
    /// allocating an unbounded replay log.
    pub events: Vec<AceSearchDispatchAnchorEvent>,
    /// Matching events omitted because they repeated an identity or the fixed
    /// distinct-event capacity was reached. An event evicted to make room for a
    /// new course identity is counted here as well.
    pub omitted_events: u64,
    /// Matching events omitted because their exact dispatch identity was
    /// already represented. These omissions are safe identity deduplication,
    /// not evidence that the bounded index lost a distinct dispatch state.
    pub duplicate_events_omitted: u64,
    /// Distinct dispatch events dropped because no representative could be
    /// retained within the fixed event capacity.
    pub capacity_events_dropped: u64,
    /// Distinct dispatch events evicted to make room for another retained
    /// course/site/selector representative.
    pub capacity_events_evicted: u64,
    /// Number of distinct SMB1 course identities represented by the retained
    /// bounded events.
    pub course_identities_retained: usize,
    /// Number of distinct course/site/selector-kind retention buckets
    /// represented by the bounded events.
    pub site_buckets_retained: usize,
    /// Canonical world/level coverage sampled independently of selected
    /// dispatch retention.
    pub level_coverage: AceLevelCoverage,
    /// Input frames completed by the indexer.
    pub input_frames_executed: usize,
}

/// Execution and retention parameters for one dynamic dispatch index pass.
#[derive(Debug, Clone, Copy)]
pub struct AceDispatchIndexOptions<'a> {
    /// Per-frame CPU instruction safety bound.
    pub instruction_limit_per_frame: u64,
    /// Frame handoff phase used by the replay.
    pub frame_driver: FrameDriverConfig,
    /// Static caller/helper/table sites to retain.
    pub sites: &'a [AceSearchDispatchSite],
    /// Maximum number of distinct event representatives.
    pub max_events: usize,
    /// Optional persistent cache path.
    pub cache_path: Option<&'a Path>,
    /// Optional resumable checkpoint path for an in-progress index pass.
    ///
    /// Checkpoints are written atomically at bounded frame intervals. They
    /// preserve the retained index and replay progress, while the emulator
    /// state is reconstructed deterministically from reset on resume.
    pub checkpoint_path: Option<&'a Path>,
    /// Number of input frames between checkpoint writes.
    pub checkpoint_interval: usize,
}

/// Result of an optional persistent replay-index lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AceDispatchIndexCacheStatus {
    /// No cache path was configured; the replay was indexed normally.
    Disabled,
    /// A cache entry matched every execution-affecting key.
    Hit,
    /// The replay was indexed and the resulting entry was written atomically.
    MissWritten,
}

impl AceDispatchIndexCacheStatus {
    /// Stable machine-readable cache status.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Hit => "hit",
            Self::MissWritten => "miss_written",
        }
    }
}

/// Result of the optional resumable dispatch-index checkpoint stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AceDispatchIndexCheckpointStatus {
    /// No checkpoint path was configured.
    Disabled,
    /// A validated partial or completed checkpoint was loaded.
    Resumed,
    /// A fresh pass wrote one or more checkpoints, including its final state.
    Written,
    /// A checkpoint existed but failed its identity or integrity checks; a
    /// new pass replaced it with fresh progress checkpoints.
    StaleIgnored,
    /// A complete persistent cache hit made in-progress recovery unnecessary.
    NotNeededCacheHit,
}

impl AceDispatchIndexCheckpointStatus {
    /// Stable machine-readable checkpoint status.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Resumed => "resumed",
            Self::Written => "written",
            Self::StaleIgnored => "stale_ignored",
            Self::NotNeededCacheHit => "not_needed_cache_hit",
        }
    }
}

const ACE_DISPATCH_INDEX_CACHE_SCHEMA_VERSION: u32 = 1;
const ACE_DISPATCH_INDEX_CHECKPOINT_SCHEMA_VERSION: u32 = 1;
const MAX_ACE_DISPATCH_INDEX_CACHE_BYTES: u64 = 32 * 1024 * 1024;

/// Default interval for durable in-progress dispatch-index checkpoints.
pub const DEFAULT_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL: usize = 256;

/// Hard bound for a user-selected checkpoint interval.
pub const MAX_ACE_DISPATCH_INDEX_CHECKPOINT_INTERVAL: usize = 100_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DispatchIndexCacheKey {
    executor_sha256: [u8; 32],
    rom_sha256: [u8; 32],
    replay_sha256: [u8; 32],
    frame_phase: DispatchIndexCacheFramePhase,
    instruction_limit_per_frame: u64,
    max_events: usize,
    sites: Vec<DispatchIndexCacheSite>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct DispatchIndexCacheFramePhase {
    mode: u8,
    scanline: Option<u16>,
    dot: Option<u16>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct DispatchIndexCacheSite {
    call: u16,
    helper: u16,
    table: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DispatchIndexCacheEnvelope {
    schema_version: u32,
    key: DispatchIndexCacheKey,
    index: DispatchIndexCacheValue,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DispatchIndexCheckpointEnvelope {
    schema_version: u32,
    key: DispatchIndexCacheKey,
    /// Absolute replay input frame that will be executed next.
    next_input_frame: usize,
    /// Total CPU instructions completed before `next_input_frame`.
    instructions_executed: u64,
    index: DispatchIndexCacheValue,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DispatchIndexCacheValue {
    events: Vec<DispatchIndexCacheEvent>,
    omitted_events: u64,
    duplicate_events_omitted: u64,
    capacity_events_dropped: u64,
    capacity_events_evicted: u64,
    course_identities_retained: usize,
    site_buckets_retained: usize,
    level_coverage: DispatchIndexCacheLevelCoverage,
    input_frames_executed: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct DispatchIndexCacheLevelCoverage {
    observed_level_mask: u32,
    observed_level_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DispatchIndexCacheEvent {
    input_frame: usize,
    instruction_index: u64,
    cpu_cycles: u64,
    ppu_frame: u64,
    scanline: u16,
    dot: u16,
    smb1_context: DispatchIndexCacheContext,
    call_address: u16,
    helper_address: u16,
    table_address: u16,
    selector_a: u8,
    table_index: u8,
    target_pc: u16,
    target_region: String,
    target_kind: String,
    static_target: Option<u16>,
    raw_target: Option<u16>,
    selector_origin: DispatchIndexCacheSelectorOrigin,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct DispatchIndexCacheContext {
    operation_mode: u8,
    operation_mode_task: u8,
    level_number: u8,
    world_number: u8,
    area_number: u8,
    area_type: u8,
    engine_subroutine: u8,
    player_state: u8,
    frame_rule: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DispatchIndexCacheSelectorOrigin {
    source_kind: String,
    source_pc: Option<u16>,
    source_opcode: Option<u8>,
    source_address: Option<u16>,
    source_value: Option<u8>,
    mask: Option<u8>,
    controller_lineage: String,
    source_instruction_index: Option<u64>,
    source_input_frame: Option<usize>,
    source_ppu_frame: Option<u64>,
    source_scanline: Option<u16>,
    source_dot: Option<u16>,
}

fn dispatch_index_cache_key(
    replay: &Replay,
    rom_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
    sites: &[AceSearchDispatchSite],
    max_events: usize,
) -> Result<DispatchIndexCacheKey, HarnessError> {
    let mut cache_sites = sites
        .iter()
        .map(|site| DispatchIndexCacheSite {
            call: site.call_address,
            helper: site.helper_address,
            table: site.table_address,
        })
        .collect::<Vec<_>>();
    cache_sites.sort_by_key(|site| (site.call, site.helper, site.table));
    let frame_phase = match frame_driver.phase() {
        crate::FramePhase::PpuBoundary => DispatchIndexCacheFramePhase {
            mode: 0,
            scanline: None,
            dot: None,
        },
        crate::FramePhase::AfterBoundary { scanline, dot } => DispatchIndexCacheFramePhase {
            mode: 1,
            scanline: Some(scanline),
            dot: Some(dot),
        },
    };
    let executable = std::env::current_exe()
        .map_err(|error| HarnessError::Cache(format!("cannot identify executor: {error}")))?;
    let executable_bytes = fs::read(&executable)
        .map_err(|error| HarnessError::Cache(format!("cannot fingerprint executor: {error}")))?;
    Ok(DispatchIndexCacheKey {
        executor_sha256: nes_cartridge::sha256::sha256(&executable_bytes),
        rom_sha256: *rom_sha256,
        replay_sha256: nes_cartridge::sha256::sha256(&replay.encode()),
        frame_phase,
        instruction_limit_per_frame,
        max_events,
        sites: cache_sites,
    })
}

fn cache_context(context: AceSearchSmb1DispatchContext) -> DispatchIndexCacheContext {
    DispatchIndexCacheContext {
        operation_mode: context.operation_mode,
        operation_mode_task: context.operation_mode_task,
        level_number: context.level_number,
        world_number: context.world_number,
        area_number: context.area_number,
        area_type: context.area_type,
        engine_subroutine: context.engine_subroutine,
        player_state: context.player_state,
        frame_rule: context.frame_rule,
    }
}

fn uncache_context(context: DispatchIndexCacheContext) -> AceSearchSmb1DispatchContext {
    AceSearchSmb1DispatchContext {
        operation_mode: context.operation_mode,
        operation_mode_task: context.operation_mode_task,
        level_number: context.level_number,
        world_number: context.world_number,
        area_number: context.area_number,
        area_type: context.area_type,
        engine_subroutine: context.engine_subroutine,
        player_state: context.player_state,
        frame_rule: context.frame_rule,
    }
}

fn cache_origin(origin: AceSearchSelectorOrigin) -> DispatchIndexCacheSelectorOrigin {
    DispatchIndexCacheSelectorOrigin {
        source_kind: origin.source_kind.to_string(),
        source_pc: origin.source_pc,
        source_opcode: origin.source_opcode,
        source_address: origin.source_address,
        source_value: origin.source_value,
        mask: origin.mask,
        controller_lineage: origin.controller_lineage.to_string(),
        source_instruction_index: origin.source_instruction_index,
        source_input_frame: origin.source_input_frame,
        source_ppu_frame: origin.source_ppu_frame,
        source_scanline: origin.source_scanline,
        source_dot: origin.source_dot,
    }
}

fn cached_source_kind(value: &str) -> Option<&'static str> {
    match value {
        "direct_load" => Some("direct_load"),
        "computed_alu" => Some("computed_alu"),
        "masked_bitwise" => Some("masked_bitwise"),
        "stack_pull" => Some("stack_pull"),
        "transfer" => Some("transfer"),
        "unknown" => Some("unknown"),
        _ => None,
    }
}

fn cached_controller_lineage(value: &str) -> Option<&'static str> {
    match value {
        "direct_joypad_read" => Some("direct_joypad_read"),
        "buffered_controller_state" => Some("buffered_controller_state"),
        "input_derived_state" => Some("input_derived_state"),
        "autonomous_state" => Some("autonomous_state"),
        "mixed_or_unverified" => Some("mixed_or_unverified"),
        "unverified" => Some("unverified"),
        _ => None,
    }
}

fn uncache_origin(
    origin: &DispatchIndexCacheSelectorOrigin,
) -> Result<AceSearchSelectorOrigin, String> {
    Ok(AceSearchSelectorOrigin {
        source_kind: cached_source_kind(&origin.source_kind)
            .ok_or_else(|| format!("unknown selector source kind {:?}", origin.source_kind))?,
        source_pc: origin.source_pc,
        source_opcode: origin.source_opcode,
        source_address: origin.source_address,
        source_value: origin.source_value,
        mask: origin.mask,
        controller_lineage: cached_controller_lineage(&origin.controller_lineage)
            .ok_or_else(|| format!("unknown controller lineage {:?}", origin.controller_lineage))?,
        source_instruction_index: origin.source_instruction_index,
        source_input_frame: origin.source_input_frame,
        source_ppu_frame: origin.source_ppu_frame,
        source_scanline: origin.source_scanline,
        source_dot: origin.source_dot,
    })
}

fn cached_region(value: &str) -> Option<&'static str> {
    match value {
        "internal_ram" => Some("internal_ram"),
        "ppu_registers" => Some("ppu_registers"),
        "apu_io" => Some("apu_io"),
        "unmapped_open_bus" => Some("unmapped_open_bus"),
        "prg_ram" => Some("prg_ram"),
        "cartridge_prg" => Some("cartridge_prg"),
        _ => None,
    }
}

fn cached_target_kind(value: &str) -> Option<&'static str> {
    match value {
        "static_prg" => Some("static_prg"),
        "prg_outside_static_table" => Some("prg_outside_static_table"),
        "writable_ram" => Some("writable_ram"),
        "unmapped_open_bus" => Some("unmapped_open_bus"),
        "io_register" => Some("io_register"),
        _ => None,
    }
}

fn cache_event(event: AceSearchDispatchAnchorEvent) -> DispatchIndexCacheEvent {
    DispatchIndexCacheEvent {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        ppu_frame: event.ppu_frame,
        scanline: event.scanline,
        dot: event.dot,
        smb1_context: cache_context(event.smb1_context),
        call_address: event.call_address,
        helper_address: event.helper_address,
        table_address: event.table_address,
        selector_a: event.selector_a,
        table_index: event.table_index,
        target_pc: event.target_pc,
        target_region: event.target_region.to_string(),
        target_kind: event.target_kind.to_string(),
        static_target: event.static_target,
        raw_target: event.raw_target,
        selector_origin: cache_origin(event.selector_origin),
    }
}

fn uncache_event(event: &DispatchIndexCacheEvent) -> Result<AceSearchDispatchAnchorEvent, String> {
    Ok(AceSearchDispatchAnchorEvent {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        ppu_frame: event.ppu_frame,
        scanline: event.scanline,
        dot: event.dot,
        smb1_context: uncache_context(event.smb1_context),
        call_address: event.call_address,
        helper_address: event.helper_address,
        table_address: event.table_address,
        selector_a: event.selector_a,
        table_index: event.table_index,
        target_pc: event.target_pc,
        target_region: cached_region(&event.target_region)
            .ok_or_else(|| format!("unknown target region {:?}", event.target_region))?,
        target_kind: cached_target_kind(&event.target_kind)
            .ok_or_else(|| format!("unknown target kind {:?}", event.target_kind))?,
        static_target: event.static_target,
        raw_target: event.raw_target,
        selector_origin: uncache_origin(&event.selector_origin)?,
    })
}

fn cache_value(index: &AceSearchDispatchIndex) -> DispatchIndexCacheValue {
    DispatchIndexCacheValue {
        events: index.events.iter().copied().map(cache_event).collect(),
        omitted_events: index.omitted_events,
        duplicate_events_omitted: index.duplicate_events_omitted,
        capacity_events_dropped: index.capacity_events_dropped,
        capacity_events_evicted: index.capacity_events_evicted,
        course_identities_retained: index.course_identities_retained,
        site_buckets_retained: index.site_buckets_retained,
        level_coverage: DispatchIndexCacheLevelCoverage {
            observed_level_mask: index.level_coverage.observed_level_mask,
            observed_level_count: index.level_coverage.observed_level_count,
        },
        input_frames_executed: index.input_frames_executed,
    }
}

fn uncache_value(value: &DispatchIndexCacheValue) -> Result<AceSearchDispatchIndex, String> {
    Ok(AceSearchDispatchIndex {
        events: value
            .events
            .iter()
            .map(uncache_event)
            .collect::<Result<Vec<_>, _>>()?,
        omitted_events: value.omitted_events,
        duplicate_events_omitted: value.duplicate_events_omitted,
        capacity_events_dropped: value.capacity_events_dropped,
        capacity_events_evicted: value.capacity_events_evicted,
        course_identities_retained: value.course_identities_retained,
        site_buckets_retained: value.site_buckets_retained,
        level_coverage: AceLevelCoverage {
            observed_level_mask: value.level_coverage.observed_level_mask,
            observed_level_count: value.level_coverage.observed_level_count,
        },
        input_frames_executed: value.input_frames_executed,
    })
}

fn read_dispatch_index_cache(
    path: &Path,
    key: &DispatchIndexCacheKey,
) -> Option<AceSearchDispatchIndex> {
    let metadata = fs::metadata(path).ok()?;
    if metadata.len() > MAX_ACE_DISPATCH_INDEX_CACHE_BYTES {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    let envelope = serde_json::from_slice::<DispatchIndexCacheEnvelope>(&bytes).ok()?;
    if envelope.schema_version != ACE_DISPATCH_INDEX_CACHE_SCHEMA_VERSION || envelope.key != *key {
        return None;
    }
    if envelope.index.events.len() > key.max_events {
        return None;
    }
    uncache_value(&envelope.index).ok()
}

#[derive(Debug)]
struct DispatchIndexCheckpointState {
    next_input_frame: usize,
    instructions_executed: u64,
    index: AceSearchDispatchIndex,
}

fn read_dispatch_index_checkpoint(
    path: &Path,
    key: &DispatchIndexCacheKey,
    replay_input_len: usize,
    startup_frames: usize,
) -> Option<DispatchIndexCheckpointState> {
    let metadata = fs::metadata(path).ok()?;
    if metadata.len() > MAX_ACE_DISPATCH_INDEX_CACHE_BYTES {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    let envelope = serde_json::from_slice::<DispatchIndexCheckpointEnvelope>(&bytes).ok()?;
    if envelope.schema_version != ACE_DISPATCH_INDEX_CHECKPOINT_SCHEMA_VERSION
        || envelope.key != *key
        || envelope.next_input_frame < startup_frames
        || envelope.next_input_frame > replay_input_len
        || envelope.index.events.len() > key.max_events
        || envelope.index.input_frames_executed
            != envelope.next_input_frame.saturating_sub(startup_frames)
    {
        return None;
    }
    let index = uncache_value(&envelope.index).ok()?;
    if index.level_coverage.observed_level_count
        != index.level_coverage.observed_level_mask.count_ones() as usize
        || index.events.iter().any(|event| {
            event.input_frame < startup_frames || event.input_frame >= envelope.next_input_frame
        })
    {
        return None;
    }
    let retention = retention_state_from_events(&index.events, key.max_events)?;
    if retention.retained_course_counts.len() != index.course_identities_retained
        || retention.retained_bucket_counts.len() != index.site_buckets_retained
    {
        return None;
    }
    Some(DispatchIndexCheckpointState {
        next_input_frame: envelope.next_input_frame,
        instructions_executed: envelope.instructions_executed,
        index,
    })
}

fn write_dispatch_index_cache(
    path: &Path,
    key: DispatchIndexCacheKey,
    index: &AceSearchDispatchIndex,
) -> Result<(), HarnessError> {
    let envelope = DispatchIndexCacheEnvelope {
        schema_version: ACE_DISPATCH_INDEX_CACHE_SCHEMA_VERSION,
        key,
        index: cache_value(index),
    };
    let bytes = serde_json::to_vec(&envelope)
        .map_err(|error| HarnessError::Cache(format!("cache serialization failed: {error}")))?;
    atomic_write_json(path, bytes, "cache")
}

fn write_dispatch_index_checkpoint(
    path: &Path,
    key: DispatchIndexCacheKey,
    next_input_frame: usize,
    instructions_executed: u64,
    index: &AceSearchDispatchIndex,
) -> Result<(), HarnessError> {
    let envelope = DispatchIndexCheckpointEnvelope {
        schema_version: ACE_DISPATCH_INDEX_CHECKPOINT_SCHEMA_VERSION,
        key,
        next_input_frame,
        instructions_executed,
        index: cache_value(index),
    };
    let bytes = serde_json::to_vec(&envelope).map_err(|error| {
        HarnessError::Cache(format!("checkpoint serialization failed: {error}"))
    })?;
    atomic_write_json(path, bytes, "checkpoint")
}

fn atomic_write_json(path: &Path, bytes: Vec<u8>, label: &str) -> Result<(), HarnessError> {
    let temporary_path =
        std::path::PathBuf::from(format!("{}.tmp-{}", path.display(), std::process::id()));
    fs::write(&temporary_path, bytes)
        .map_err(|error| HarnessError::Cache(format!("{label} write failed: {error}")))?;
    if let Err(error) = fs::rename(&temporary_path, path) {
        let _ = fs::remove_file(&temporary_path);
        return Err(HarnessError::Cache(format!(
            "{label} replace failed: {error}"
        )));
    }
    Ok(())
}

type DispatchIdentity = (u8, u8, u8, u8, u16, u16, u16, u8, u16);
type CourseIdentity = (u8, u8, u8, u8);
type DispatchRetentionBucket = (CourseIdentity, AceSearchDispatchSite, u8, &'static str);

#[derive(Debug, Default)]
struct DispatchRetentionState {
    retained_identities: HashSet<DispatchIdentity>,
    retained_course_counts: HashMap<CourseIdentity, usize>,
    retained_bucket_counts: HashMap<DispatchRetentionBucket, usize>,
    omitted_events: u64,
    duplicate_events_omitted: u64,
    capacity_events_dropped: u64,
    capacity_events_evicted: u64,
}

impl DispatchRetentionState {
    fn with_capacity(max_events: usize) -> Self {
        Self {
            retained_identities: HashSet::with_capacity(max_events.min(64)),
            retained_course_counts: HashMap::with_capacity(max_events.min(64)),
            retained_bucket_counts: HashMap::with_capacity(max_events.min(64)),
            ..Self::default()
        }
    }
}

fn anchor_dispatch_identity(event: &AceSearchDispatchAnchorEvent) -> DispatchIdentity {
    (
        event.smb1_context.world_number,
        event.smb1_context.level_number,
        event.smb1_context.area_number,
        event.smb1_context.area_type,
        event.call_address,
        event.helper_address,
        event.table_address,
        event.table_index,
        event.target_pc,
    )
}

fn anchor_course_identity(event: &AceSearchDispatchAnchorEvent) -> CourseIdentity {
    (
        event.smb1_context.world_number,
        event.smb1_context.level_number,
        event.smb1_context.area_number,
        event.smb1_context.area_type,
    )
}

fn anchor_dispatch_site(event: &AceSearchDispatchAnchorEvent) -> AceSearchDispatchSite {
    AceSearchDispatchSite {
        call_address: event.call_address,
        helper_address: event.helper_address,
        table_address: event.table_address,
    }
}

fn anchor_dispatch_retention_bucket(
    event: &AceSearchDispatchAnchorEvent,
) -> DispatchRetentionBucket {
    (
        anchor_course_identity(event),
        anchor_dispatch_site(event),
        event.table_index,
        event.target_kind,
    )
}

fn retain_dispatch_event(
    events: &mut Vec<AceSearchDispatchAnchorEvent>,
    retention: &mut DispatchRetentionState,
    event: AceSearchDispatchAnchorEvent,
    max_events: usize,
) {
    let identity = anchor_dispatch_identity(&event);
    let bucket = anchor_dispatch_retention_bucket(&event);
    if retention.retained_identities.contains(&identity) {
        retention.omitted_events = retention.omitted_events.saturating_add(1);
        retention.duplicate_events_omitted = retention.duplicate_events_omitted.saturating_add(1);
        return;
    }

    if events.len() < max_events {
        retention.retained_identities.insert(identity);
        *retention
            .retained_course_counts
            .entry(anchor_course_identity(&event))
            .or_default() += 1;
        *retention.retained_bucket_counts.entry(bucket).or_default() += 1;
        events.push(event);
        return;
    }

    if max_events == 0 {
        retention.omitted_events = retention.omitted_events.saturating_add(1);
        retention.capacity_events_dropped = retention.capacity_events_dropped.saturating_add(1);
        return;
    }

    if retention.retained_bucket_counts.contains_key(&bucket) {
        retention.omitted_events = retention.omitted_events.saturating_add(1);
        retention.capacity_events_dropped = retention.capacity_events_dropped.saturating_add(1);
        return;
    }

    let course = anchor_course_identity(&event);
    // Preserve one retained event for every course/site/selector-kind bucket
    // that can fit. Evict from the most overrepresented bucket, preferring its
    // latest event so the retained representative remains an early
    // deterministic checkpoint. Selector diversity matters because a nearby
    // manifest index is a useful branch seed even when the baseline target is
    // not exact.
    let replacement_index = events
        .iter()
        .enumerate()
        .filter_map(|(index, existing)| {
            let existing_bucket = anchor_dispatch_retention_bucket(existing);
            let count = *retention.retained_bucket_counts.get(&existing_bucket)?;
            (count > 1).then_some((
                count,
                existing.input_frame,
                existing.instruction_index,
                index,
            ))
        })
        .max_by_key(|&(count, input_frame, instruction_index, _)| {
            (count, input_frame, instruction_index)
        })
        .map(|(_, _, _, index)| index);

    let Some(replacement_index) = replacement_index else {
        retention.omitted_events = retention.omitted_events.saturating_add(1);
        retention.capacity_events_dropped = retention.capacity_events_dropped.saturating_add(1);
        return;
    };

    let replaced = events[replacement_index];
    retention
        .retained_identities
        .remove(&anchor_dispatch_identity(&replaced));
    let replaced_course = anchor_course_identity(&replaced);
    if let Some(count) = retention.retained_course_counts.get_mut(&replaced_course) {
        *count -= 1;
        if *count == 0 {
            retention.retained_course_counts.remove(&replaced_course);
        }
    }
    let replaced_bucket = anchor_dispatch_retention_bucket(&replaced);
    if let Some(count) = retention.retained_bucket_counts.get_mut(&replaced_bucket) {
        *count -= 1;
        if *count == 0 {
            retention.retained_bucket_counts.remove(&replaced_bucket);
        }
    }
    retention.retained_identities.insert(identity);
    *retention.retained_course_counts.entry(course).or_default() += 1;
    *retention.retained_bucket_counts.entry(bucket).or_default() += 1;
    events[replacement_index] = event;
    retention.omitted_events = retention.omitted_events.saturating_add(1);
    retention.capacity_events_evicted = retention.capacity_events_evicted.saturating_add(1);
}

fn retention_state_from_events(
    events: &[AceSearchDispatchAnchorEvent],
    max_events: usize,
) -> Option<DispatchRetentionState> {
    if events.len() > max_events {
        return None;
    }
    let mut retention = DispatchRetentionState::with_capacity(max_events);
    for event in events {
        let identity = anchor_dispatch_identity(event);
        if !retention.retained_identities.insert(identity) {
            return None;
        }
        *retention
            .retained_course_counts
            .entry(anchor_course_identity(event))
            .or_default() += 1;
        *retention
            .retained_bucket_counts
            .entry(anchor_dispatch_retention_bucket(event))
            .or_default() += 1;
    }
    Some(retention)
}

fn dispatch_index_from_parts(
    events: Vec<AceSearchDispatchAnchorEvent>,
    retention: &DispatchRetentionState,
    observed_level_mask: u32,
    input_frames_executed: usize,
) -> AceSearchDispatchIndex {
    AceSearchDispatchIndex {
        events,
        omitted_events: retention.omitted_events,
        duplicate_events_omitted: retention.duplicate_events_omitted,
        capacity_events_dropped: retention.capacity_events_dropped,
        capacity_events_evicted: retention.capacity_events_evicted,
        course_identities_retained: retention.retained_course_counts.len(),
        site_buckets_retained: retention.retained_bucket_counts.len(),
        level_coverage: AceLevelCoverage {
            observed_level_mask,
            observed_level_count: observed_level_mask.count_ones() as usize,
        },
        input_frames_executed,
    }
}

/// Index selected dynamic dispatch sites in one replay pass.
///
/// The index is deliberately bounded and site-filtered. It does not retain an
/// instruction log, rendered frames, or every ordinary JumpEngine dispatch.
/// Callers can use the resulting events as anchors for short local searches,
/// while the omitted count keeps a truncated index visible in the report.
pub fn index_replay_dispatches(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
    sites: &[AceSearchDispatchSite],
    max_events: usize,
) -> Result<AceSearchDispatchIndex, HarnessError> {
    index_replay_dispatches_with_cache(
        machine,
        replay,
        rom_sha256,
        AceDispatchIndexOptions {
            instruction_limit_per_frame,
            frame_driver,
            sites,
            max_events,
            cache_path: None,
            checkpoint_path: None,
            checkpoint_interval: 0,
        },
    )
    .map(|(index, _cache_status, _checkpoint_status)| index)
}

/// Index selected dynamic dispatch sites, optionally reusing a validated
/// persistent result.
///
/// A cache hit is accepted only when the ROM hash, exact serialized replay,
/// frame phase, per-frame instruction bound, selected static sites, retention
/// capacity, and cache schema all match. Invalid, stale, oversized, or
/// partially written cache files are treated as misses and never as evidence.
/// The uncached compatibility function above retains its historical behavior;
/// on a cache hit this function does not advance `machine` because the index
/// itself is already complete and callers must materialize their own replay
/// checkpoints from the validated source. When a checkpoint is available, the
/// prefix is replayed from reset to reconstruct the exact observer/machine
/// boundary before the retained index is continued. This bounds recovery work
/// to the configured checkpoint interval while avoiding unsafe emulator-state
/// serialization.
pub fn index_replay_dispatches_with_cache(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    options: AceDispatchIndexOptions<'_>,
) -> Result<
    (
        AceSearchDispatchIndex,
        AceDispatchIndexCacheStatus,
        AceDispatchIndexCheckpointStatus,
    ),
    HarnessError,
> {
    replay.validate(rom_sha256)?;
    let actual_mapper = machine.state.mapper.mapper_type().id();
    if replay.header.mapper != 0 && replay.header.mapper != actual_mapper {
        return Err(HarnessError::Replay(
            nes_core::ReplayError::MapperMismatch {
                expected: replay.header.mapper,
                actual: actual_mapper,
            },
        ));
    }
    let cache_key = options
        .cache_path
        .or(options.checkpoint_path)
        .map(|_| {
            dispatch_index_cache_key(
                replay,
                rom_sha256,
                options.instruction_limit_per_frame,
                options.frame_driver,
                options.sites,
                options.max_events,
            )
        })
        .transpose()?;
    if let (Some(path), Some(key)) = (options.cache_path, cache_key.as_ref()) {
        if let Some(index) = read_dispatch_index_cache(path, key) {
            let checkpoint_status = if options.checkpoint_path.is_some() {
                AceDispatchIndexCheckpointStatus::NotNeededCacheHit
            } else {
                AceDispatchIndexCheckpointStatus::Disabled
            };
            return Ok((index, AceDispatchIndexCacheStatus::Hit, checkpoint_status));
        }
    }

    let startup_frames = usize::from(replay.header.startup_frame_count);
    let checkpoint_file_exists = options
        .checkpoint_path
        .is_some_and(|path| fs::metadata(path).is_ok());
    let checkpoint_state = match (options.checkpoint_path, cache_key.as_ref()) {
        (Some(path), Some(key)) => {
            read_dispatch_index_checkpoint(path, key, replay.inputs.len(), startup_frames)
        }
        _ => None,
    };
    let checkpoint_status = if checkpoint_state.is_some() {
        AceDispatchIndexCheckpointStatus::Resumed
    } else if checkpoint_file_exists {
        AceDispatchIndexCheckpointStatus::StaleIgnored
    } else if options.checkpoint_path.is_some() {
        AceDispatchIndexCheckpointStatus::Written
    } else {
        AceDispatchIndexCheckpointStatus::Disabled
    };

    let index = index_replay_dispatches_uncached(
        machine,
        replay,
        options.instruction_limit_per_frame,
        options.frame_driver,
        options.sites,
        options.max_events,
        DispatchIndexPersistence {
            cache_key: cache_key.as_ref(),
            checkpoint_path: options.checkpoint_path,
            checkpoint_interval: options.checkpoint_interval,
            checkpoint_state,
        },
    )?;
    if let (Some(path), Some(key)) = (options.cache_path, cache_key) {
        write_dispatch_index_cache(path, key, &index)?;
        return Ok((
            index,
            AceDispatchIndexCacheStatus::MissWritten,
            checkpoint_status,
        ));
    }
    Ok((
        index,
        AceDispatchIndexCacheStatus::Disabled,
        checkpoint_status,
    ))
}

/// Bundled cache/checkpoint persistence inputs for one uncached indexing pass.
struct DispatchIndexPersistence<'a> {
    cache_key: Option<&'a DispatchIndexCacheKey>,
    checkpoint_path: Option<&'a Path>,
    checkpoint_interval: usize,
    checkpoint_state: Option<DispatchIndexCheckpointState>,
}

/// Bounded progress reconstructed by replaying a checkpoint's input prefix.
struct DispatchIndexResume {
    events: Vec<AceSearchDispatchAnchorEvent>,
    retention: DispatchRetentionState,
    instructions_executed: u64,
    input_frames_executed: usize,
    observed_level_mask: u32,
    next_input_frame: usize,
}

/// Rebuild both the machine and the lightweight observer from reset.
///
/// Replaying the prefix is intentional: the checkpoint stores bounded
/// evidence and progress, not an opaque emulator snapshot. Observing and
/// discarding prefix events preserves an in-flight helper call that could
/// straddle a frame boundary.
fn resume_dispatch_index_from_checkpoint(
    machine: &mut NesMachine,
    replay: &Replay,
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
    observer: &mut StackTableDispatchObserver,
    checkpoint: DispatchIndexCheckpointState,
    max_events: usize,
) -> Result<DispatchIndexResume, HarnessError> {
    let startup_frames = usize::from(replay.header.startup_frame_count);
    if checkpoint.next_input_frame < startup_frames
        || checkpoint.next_input_frame > replay.inputs.len()
    {
        return Err(HarnessError::Cache(
            "checkpoint next input frame is outside the replay".to_string(),
        ));
    }
    let mut instructions_executed = 0_u64;
    let mut input_frames_executed = 0_usize;
    let mut observed_level_mask = 0_u32;
    for (input_frame, input) in replay
        .inputs
        .iter()
        .enumerate()
        .skip(startup_frames)
        .take(checkpoint.next_input_frame.saturating_sub(startup_frames))
    {
        run_frame_with_phase(
            machine,
            *input,
            instruction_limit_per_frame,
            frame_driver,
            |machine, step| {
                let instruction_index = instructions_executed;
                instructions_executed = instructions_executed.saturating_add(1);
                let _ = observer.observe_without_lineage(
                    machine,
                    step,
                    instruction_index,
                    Some(input_frame),
                );
            },
        )?;
        observe_canonical_smb1_level(&mut observed_level_mask, machine);
        input_frames_executed = input_frames_executed.saturating_add(1);
    }
    if instructions_executed != checkpoint.instructions_executed
        || input_frames_executed != checkpoint.index.input_frames_executed
        || observed_level_mask != checkpoint.index.level_coverage.observed_level_mask
    {
        return Err(HarnessError::Cache(
            "checkpoint replay prefix does not match its recorded progress".to_string(),
        ));
    }
    let events = checkpoint.index.events;
    let mut retention = retention_state_from_events(&events, max_events).ok_or_else(|| {
        HarnessError::Cache("checkpoint retained-event identities are invalid".to_string())
    })?;
    retention.omitted_events = checkpoint.index.omitted_events;
    retention.duplicate_events_omitted = checkpoint.index.duplicate_events_omitted;
    retention.capacity_events_dropped = checkpoint.index.capacity_events_dropped;
    retention.capacity_events_evicted = checkpoint.index.capacity_events_evicted;
    Ok(DispatchIndexResume {
        events,
        retention,
        instructions_executed,
        input_frames_executed: checkpoint.index.input_frames_executed,
        observed_level_mask: checkpoint.index.level_coverage.observed_level_mask,
        next_input_frame: checkpoint.next_input_frame,
    })
}

fn index_replay_dispatches_uncached(
    machine: &mut NesMachine,
    replay: &Replay,
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
    sites: &[AceSearchDispatchSite],
    max_events: usize,
    persistence: DispatchIndexPersistence<'_>,
) -> Result<AceSearchDispatchIndex, HarnessError> {
    let startup_frames = usize::from(replay.header.startup_frame_count);
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    machine.clock_ppu_frames(u16::try_from(startup_frames).unwrap_or(u16::MAX));
    let mut observer = StackTableDispatchObserver::new(machine);
    let mut events = Vec::with_capacity(max_events.min(64));
    // These collections contain only identities that can still be retained;
    // unlike the old replay-wide set, their memory use is bounded by
    // `max_events` even when a long movie repeats dispatches millions of times.
    let mut retention = DispatchRetentionState::with_capacity(max_events);
    let mut instructions_executed = 0_u64;
    let mut input_frames_executed = 0_usize;
    let mut observed_level_mask = 0_u32;

    let mut next_input_frame = startup_frames;
    if let Some(checkpoint) = persistence.checkpoint_state {
        let resume = resume_dispatch_index_from_checkpoint(
            machine,
            replay,
            instruction_limit_per_frame,
            frame_driver,
            &mut observer,
            checkpoint,
            max_events,
        )?;
        events = resume.events;
        retention = resume.retention;
        instructions_executed = resume.instructions_executed;
        input_frames_executed = resume.input_frames_executed;
        observed_level_mask = resume.observed_level_mask;
        next_input_frame = resume.next_input_frame;
    }

    for (input_frame, input) in replay.inputs.iter().enumerate().skip(next_input_frame) {
        run_frame_with_phase(
            machine,
            *input,
            instruction_limit_per_frame,
            frame_driver,
            |machine, step| {
                let instruction_index = instructions_executed;
                instructions_executed = instructions_executed.saturating_add(1);
                let Some(event) = observer.observe_without_lineage(
                    machine,
                    step,
                    instruction_index,
                    Some(input_frame),
                ) else {
                    return;
                };
                let matches_site = sites.iter().any(|site| {
                    site.call_address == event.call_address
                        && site.helper_address == event.helper_address
                        && site.table_address == event.table_address
                });
                if !matches_site {
                    return;
                }
                retain_dispatch_event(&mut events, &mut retention, event.into(), max_events);
            },
        )?;
        observe_canonical_smb1_level(&mut observed_level_mask, machine);
        input_frames_executed = input_frames_executed.saturating_add(1);

        let completed_next_frame = input_frame.saturating_add(1);
        let should_checkpoint = persistence.checkpoint_path.is_some()
            && (input_frames_executed % persistence.checkpoint_interval.max(1) == 0
                || completed_next_frame == replay.inputs.len());
        if should_checkpoint {
            let checkpoint_index = dispatch_index_from_parts(
                events.clone(),
                &retention,
                observed_level_mask,
                input_frames_executed,
            );
            if let (Some(path), Some(key)) = (persistence.checkpoint_path, persistence.cache_key) {
                write_dispatch_index_checkpoint(
                    path,
                    key.clone(),
                    completed_next_frame,
                    instructions_executed,
                    &checkpoint_index,
                )?;
            }
        }
    }

    events.sort_by_key(|event| (event.input_frame, event.instruction_index));

    let index = dispatch_index_from_parts(
        events,
        &retention,
        observed_level_mask,
        input_frames_executed,
    );
    if let (Some(path), Some(key)) = (persistence.checkpoint_path, persistence.cache_key) {
        write_dispatch_index_checkpoint(
            path,
            key.clone(),
            replay.inputs.len(),
            instructions_executed,
            &index,
        )?;
    }
    Ok(index)
}

/// One control-flow or execution-surface event observed during a candidate
/// route. The event is intentionally fixed-width so the search does not keep
/// an instruction log or rendered frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AceSearchEvent {
    /// Zero-based replacement-window frame that produced the event.
    pub replacement_frame: usize,
    /// CPU instruction count at the completed instruction boundary.
    pub instruction_index: u64,
    /// CPU cycle count at the completed instruction boundary.
    pub cpu_cycles: u64,
    /// PPU frame at the completed instruction boundary.
    pub ppu_frame: u64,
    /// PPU scanline at the completed instruction boundary.
    pub scanline: u16,
    /// PPU dot at the completed instruction boundary.
    pub dot: u16,
    /// PC used to fetch the instruction.
    pub source_pc: u16,
    /// Semantic CPU destination returned by the instruction.
    pub target_pc: u16,
    /// Actual machine PC after wrapper-level interrupt service.
    pub boundary_pc: u16,
    /// Address-space region containing the fetched opcode.
    pub source_region: &'static str,
    /// Address-space region containing the semantic destination.
    pub target_region: &'static str,
    /// Opcode byte fetched by the CPU.
    pub opcode: u8,
    /// Recognized indirect/stack transfer family, when applicable.
    pub control_flow: Option<&'static str>,
    /// Pointer operand for `JMP ($xxxx)`, when applicable.
    pub indirect_pointer: Option<u16>,
}

/// Static metadata for one raw target selected from a stack-table manifest.
///
/// A raw target without a matching static table site remains valid as a
/// diagnostic target, but it cannot receive the selector-distance heuristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AceSearchTargetSpec {
    raw_target: u16,
    call_address: Option<u16>,
    table_address: Option<u16>,
    table_index: Option<u8>,
}

/// Fixed-width provenance for the accumulator source immediately before a
/// recognized JumpEngine caller. This is a diagnostic dataflow hint, not
/// proof that the source is controller-controllable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AceSearchSelectorOrigin {
    /// Stable source-kind label from the debugger observer.
    pub source_kind: &'static str,
    /// Address of the last instruction that produced the selector value.
    pub source_pc: Option<u16>,
    /// Opcode of the last selector-producing instruction.
    pub source_opcode: Option<u8>,
    /// Effective bus address read by a load/pull, when identifiable.
    pub source_address: Option<u16>,
    /// Prior accumulator value before the final ALU/mask, or the loaded value.
    pub source_value: Option<u8>,
    /// Immediate logical mask applied by the source instruction, when visible.
    pub mask: Option<u8>,
    /// Conservative controller/input lineage for the selector value.
    pub controller_lineage: &'static str,
    /// Instruction index at which the selector source was observed.
    pub source_instruction_index: Option<u64>,
    /// Replay input frame at which the selector source was observed.
    pub source_input_frame: Option<usize>,
    /// PPU frame at the selector source boundary.
    pub source_ppu_frame: Option<u64>,
    /// PPU scanline at the selector source boundary.
    pub source_scanline: Option<u16>,
    /// PPU dot at the selector source boundary.
    pub source_dot: Option<u16>,
}

impl From<StackTableSelectorOrigin> for AceSearchSelectorOrigin {
    fn from(origin: StackTableSelectorOrigin) -> Self {
        Self {
            source_kind: origin.source_kind.label(),
            source_pc: origin.source_pc,
            source_opcode: origin.source_opcode,
            source_address: origin.source_address,
            source_value: origin.source_value,
            mask: origin.mask,
            controller_lineage: origin.controller_lineage.label(),
            source_instruction_index: origin.source_instruction_index,
            source_input_frame: origin.source_input_frame,
            source_ppu_frame: origin.source_ppu_frame,
            source_scanline: origin.source_scanline,
            source_dot: origin.source_dot,
        }
    }
}

/// Raw SMB1/SMB2J-like course context attached to a selector-margin event.
/// This is a diagnostic snapshot and is not a universal memory-map contract
/// for unrelated ROMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AceSearchSmb1DispatchContext {
    /// SMB1 operation mode at `$0770`.
    pub operation_mode: u8,
    /// SMB1 operation-mode task at `$0772`.
    pub operation_mode_task: u8,
    /// SMB1 level number at `$075C`.
    pub level_number: u8,
    /// SMB1 world number at `$075F`.
    pub world_number: u8,
    /// SMB1 area number at `$0760`.
    pub area_number: u8,
    /// SMB1 area type at `$074E`.
    pub area_type: u8,
    /// SMB1 game-engine subroutine at `$000E`.
    pub engine_subroutine: u8,
    /// SMB1 player state at `$001D`.
    pub player_state: u8,
    /// SMB1 frame-rule timer at `$077F`.
    pub frame_rule: u8,
}

impl From<StackTableDispatchContext> for AceSearchSmb1DispatchContext {
    fn from(context: StackTableDispatchContext) -> Self {
        Self {
            operation_mode: context.operation_mode,
            operation_mode_task: context.operation_mode_task,
            level_number: context.level_number,
            world_number: context.world_number,
            area_number: context.area_number,
            area_type: context.area_type,
            engine_subroutine: context.engine_subroutine,
            player_state: context.player_state,
            frame_rule: context.frame_rule,
        }
    }
}

/// Fixed-width provenance for the nearest legal JumpEngine selector to a
/// selected static manifest target. This is a ranking heuristic only; none of
/// these fields promote a route to ACE or a speedrun result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AceSearchJumpEngineDispatch {
    /// Generic instruction event for the terminal indirect jump.
    pub event: AceSearchEvent,
    /// Raw manifest target whose table index was used for the margin.
    pub target_address: u16,
    /// Direct caller of the recognized JumpEngine helper.
    pub call_address: u16,
    /// JumpEngine helper address.
    pub helper_address: u16,
    /// Pointer-table base immediately after the caller.
    pub table_address: u16,
    /// Accumulator value at helper entry.
    pub selector_a: u8,
    /// Actual table index selected by the helper.
    pub table_index: u8,
    /// Absolute distance from the actual table index to the target index.
    pub selector_distance: u8,
    /// Actual target selected by this dispatch.
    pub target_pc: u16,
    /// Address-space label for the actual target.
    pub target_region: &'static str,
    /// Fail-closed classification for the actual target.
    pub target_kind: &'static str,
    /// Statically retained target at the actual index, when present.
    pub static_target: Option<u16>,
    /// Raw bounded target at the actual index, when present.
    pub raw_target: Option<u16>,
    /// SMB1/SMB2J-like course and execution context at this dispatch.
    pub smb1_context: AceSearchSmb1DispatchContext,
    /// Last observed accumulator-source provenance before the caller. This
    /// identifies a likely upstream state byte or mask but does not prove
    /// controller control or static reachability.
    pub selector_origin: AceSearchSelectorOrigin,
}

/// One bounded write to a RAM/control-flow surface relevant to the NROM
/// candidate map. This is mutation evidence, not by itself proof of payload
/// control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AceSearchWrite {
    /// Zero-based replacement-window frame that produced the write.
    pub replacement_frame: usize,
    /// CPU instruction count at the completed instruction boundary.
    pub instruction_index: u64,
    /// CPU address written.
    pub address: u16,
    /// Byte put on the CPU data bus.
    pub value: u8,
}

/// One bounded write observed on SMB1's `OperMode_Task` control byte.
///
/// The raw bus address is retained because `$0772` is mirrored throughout
/// internal RAM. `source_pc` is the CPU step associated with the observed
/// access; `boundary_pc` is retained separately because the machine may have
/// serviced an interrupt after that step. The record is write evidence, not a
/// claim that a particular source instruction was controller-controlled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AceSearchOperModeTaskWrite {
    /// Zero-based replacement-window frame that produced the write.
    pub replacement_frame: usize,
    /// CPU instruction count at the completed instruction boundary.
    pub instruction_index: u64,
    /// CPU cycle count at the completed instruction boundary.
    pub cpu_cycles: u64,
    /// PPU frame at the completed instruction boundary.
    pub ppu_frame: u64,
    /// PPU scanline at the completed instruction boundary.
    pub scanline: u16,
    /// PPU dot at the completed instruction boundary.
    pub dot: u16,
    /// PC used to fetch the associated CPU-step opcode.
    pub source_pc: u16,
    /// Semantic PC after the associated CPU-step instruction.
    pub target_pc: u16,
    /// Actual machine PC after wrapper-level interrupt service.
    pub boundary_pc: u16,
    /// Address-space region containing the associated fetched opcode.
    pub source_region: &'static str,
    /// Opcode fetched by the associated CPU step.
    pub opcode: u8,
    /// Raw address observed on the CPU bus, including RAM mirrors.
    pub address: u16,
    /// Byte put on the CPU data bus.
    pub value: u8,
    /// Previously observed value of the mirrored control byte, when known.
    pub previous_value: Option<u8>,
    /// Whether this write changed the previously observed value.
    pub value_changed: bool,
}

/// Fixed-width evidence accumulated along one candidate route.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct AceSearchEvidence {
    /// Number of replacement-window frames observed.
    pub frames_observed: usize,
    /// Total CPU instructions observed in those frames.
    pub instructions_observed: u64,
    /// First transition whose semantic destination left cartridge PRG.
    pub first_pc_escape: Option<AceSearchEvent>,
    /// First instruction fetched from a non-PRG region.
    pub first_non_prg_execution: Option<AceSearchEvent>,
    /// First instruction fetched from writable RAM.
    pub first_writable_execution: Option<AceSearchEvent>,
    /// First instruction fetched from unmapped/open-bus space.
    pub first_open_bus_execution: Option<AceSearchEvent>,
    /// First indirect/stack transfer whose destination left cartridge PRG.
    pub first_non_prg_control_flow: Option<AceSearchEvent>,
    /// First transfer whose destination was a writable code surface.
    pub first_writable_control_flow: Option<AceSearchEvent>,
    /// First observed indirect `JMP`, if any.
    pub first_indirect_jump: Option<AceSearchEvent>,
    /// First observed `RTS`, if any.
    pub first_rts: Option<AceSearchEvent>,
    /// First observed `RTI`, if any.
    pub first_rti: Option<AceSearchEvent>,
    /// Total recognized indirect/stack transfers.
    pub total_control_flow_transfers: u64,
    /// Total indirect `JMP` transfers.
    pub indirect_jump_transfers: u64,
    /// Total `RTS` transfers.
    pub rts_transfers: u64,
    /// Total `RTI` transfers.
    pub rti_transfers: u64,
    /// Transfers whose destination was outside cartridge PRG.
    pub non_prg_transfers: u64,
    /// Transfers whose destination was writable RAM.
    pub writable_transfers: u64,
    /// Transfers whose destination was unmapped/open bus.
    pub open_bus_transfers: u64,
    /// Indirect transfers using the SMB1 JumpEngine pointer at `$0006`.
    pub jump_engine_pointer_transfers: u64,
    /// Exact target hits for the selected NROM candidate target set.
    pub candidate_target_hits: u64,
    /// First exact target hit for the selected NROM candidate target set.
    pub first_candidate_target: Option<AceSearchEvent>,
    /// Number of completed JumpEngine dispatches whose caller/table/index and
    /// selected target exactly match at least one selected static candidate.
    /// This is stronger attribution than a raw-PC hit, but remains diagnostic.
    pub candidate_dispatch_hits: u64,
    /// First exact caller/table/index/target candidate dispatch.
    pub first_candidate_dispatch: Option<AceSearchJumpEngineDispatch>,
    /// Smallest selector/table-index distance from a recognized SMB1
    /// JumpEngine dispatch to any selected static manifest target. This is a
    /// search heuristic only: proximity is not a target hit, PC escape,
    /// writable execution, or ACE evidence.
    pub nearest_jump_engine_selector_distance: Option<u8>,
    /// Dispatch event that produced `nearest_jump_engine_selector_distance`.
    pub nearest_jump_engine_dispatch: Option<AceSearchJumpEngineDispatch>,
    /// Writes to the small candidate-control surface.
    pub candidate_write_count: u64,
    /// First write to the small candidate-control surface.
    pub first_candidate_write: Option<AceSearchWrite>,
    /// Value of SMB1 `OperMode_Task` when the search route began.
    pub oper_mode_task_initial_value: Option<u8>,
    /// Value of SMB1 `OperMode_Task` at the last completed search frame.
    pub oper_mode_task_final_value: Option<u8>,
    /// Number of writes observed at `$0772` or one of its internal-RAM mirrors.
    pub oper_mode_task_write_count: u64,
    /// Number of observed writes whose value was outside the normal task table
    /// (`0..=3`). This is a lead classification, not an ACE claim.
    pub oper_mode_task_out_of_table_write_count: u64,
    /// Number of observed writes that changed the previously observed value.
    pub oper_mode_task_value_change_count: u64,
    /// First write observed on `OperMode_Task` or one of its mirrors.
    pub first_oper_mode_task_write: Option<AceSearchOperModeTaskWrite>,
    /// Last write observed on `OperMode_Task` or one of its mirrors.
    pub last_oper_mode_task_write: Option<AceSearchOperModeTaskWrite>,
    /// Number of instruction-level SMB1 Route B waypoint hits observed.
    pub smb1_waypoint_hits: u64,
    /// First instruction-level SMB1 Route B waypoint hit.
    pub first_smb1_waypoint: Option<Smb1WaypointHit>,
}

impl AceSearchEvidence {
    /// Return the conservative route-independent discovery label.
    #[must_use]
    pub const fn discovery_status(self) -> &'static str {
        if self.first_writable_execution.is_some() {
            "writable_code_execution_observed"
        } else if self.first_pc_escape.is_some() {
            "pc_escape_only"
        } else {
            "not_found_in_bounded_search"
        }
    }

    /// Return a conservative classification of observed writes to the mode
    /// task byte. A write of the existing value remains a write event; callers
    /// that need a value transition should inspect the change count and event
    /// `value_changed` fields.
    #[must_use]
    pub const fn oper_mode_task_write_status(self) -> &'static str {
        if self.oper_mode_task_out_of_table_write_count != 0 {
            "out_of_table_write_observed"
        } else if self.oper_mode_task_write_count != 0 {
            "in_table_write_observed"
        } else {
            "no_write_observed"
        }
    }

    fn observe_instruction_for_targets(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        replacement_frame: usize,
        target_addresses: &[u16],
        target_specs: &[AceSearchTargetSpec],
        dispatch: Option<(StackTableDispatchEvent, StackTableSelectorOrigin)>,
    ) {
        self.instructions_observed = self.instructions_observed.saturating_add(1);
        let event = make_event(machine, step, replacement_frame);
        let source_region = CpuAddressRegion::from_machine(machine, step.pc_before);
        let target_region = CpuAddressRegion::from_machine(machine, step.pc_after);

        if !target_region.is_cartridge_prg() && self.first_pc_escape.is_none() {
            self.first_pc_escape = Some(event);
        }
        if !source_region.is_cartridge_prg() && self.first_non_prg_execution.is_none() {
            self.first_non_prg_execution = Some(event);
        }
        if source_region.is_writable_code_surface() && self.first_writable_execution.is_none() {
            self.first_writable_execution = Some(event);
        }
        if matches!(source_region, CpuAddressRegion::Unmapped)
            && self.first_open_bus_execution.is_none()
        {
            self.first_open_bus_execution = Some(event);
        }

        if let Some(kind) = event.control_flow {
            self.total_control_flow_transfers = self.total_control_flow_transfers.saturating_add(1);
            match kind {
                "indirect_jmp" => {
                    self.indirect_jump_transfers = self.indirect_jump_transfers.saturating_add(1);
                    if self.first_indirect_jump.is_none() {
                        self.first_indirect_jump = Some(event);
                    }
                    if event.indirect_pointer == Some(0x0006) {
                        self.jump_engine_pointer_transfers =
                            self.jump_engine_pointer_transfers.saturating_add(1);
                    }
                }
                "rts" => {
                    self.rts_transfers = self.rts_transfers.saturating_add(1);
                    if self.first_rts.is_none() {
                        self.first_rts = Some(event);
                    }
                }
                "rti" => {
                    self.rti_transfers = self.rti_transfers.saturating_add(1);
                    if self.first_rti.is_none() {
                        self.first_rti = Some(event);
                    }
                }
                _ => {}
            }
            if !target_region.is_cartridge_prg() {
                self.non_prg_transfers = self.non_prg_transfers.saturating_add(1);
                if self.first_non_prg_control_flow.is_none() {
                    self.first_non_prg_control_flow = Some(event);
                }
            }
            if target_region.is_writable_code_surface() {
                self.writable_transfers = self.writable_transfers.saturating_add(1);
                if self.first_writable_control_flow.is_none() {
                    self.first_writable_control_flow = Some(event);
                }
            }
            if matches!(target_region, CpuAddressRegion::Unmapped) {
                self.open_bus_transfers = self.open_bus_transfers.saturating_add(1);
            }
        }

        if target_addresses.contains(&event.target_pc) {
            self.candidate_target_hits = self.candidate_target_hits.saturating_add(1);
            if self.first_candidate_target.is_none() {
                self.first_candidate_target = Some(event);
            }
        }

        // The SMB1 JumpEngine is the only indirect target whose table/index
        // state is part of the static candidate contract. Retain a bounded
        // selector-margin signal for this dispatch only; generic JMP/RTS/RTI
        // traffic must not steer the ACE search or look like an ACE precursor.
        if let Some((dispatch, origin)) = dispatch {
            self.observe_jump_engine_dispatch(event, target_specs, dispatch, origin);
        }

        for access in machine.last_accesses.iter().copied() {
            if access.kind != BusAccessKind::Write {
                continue;
            }
            if is_oper_mode_task_write(access.address) {
                self.observe_oper_mode_task_write(machine, step, replacement_frame, access);
            }
            if is_candidate_write(access.address) {
                self.candidate_write_count = self.candidate_write_count.saturating_add(1);
                if self.first_candidate_write.is_none() {
                    self.first_candidate_write = Some(AceSearchWrite {
                        replacement_frame,
                        instruction_index: machine.state.cpu.instructions,
                        address: access.address,
                        value: access.value,
                    });
                }
            }
        }
    }

    fn observe_smb1_waypoint(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        replacement_frame: usize,
        waypoint: Option<Smb1WaypointProfile>,
    ) {
        let Some(waypoint) = waypoint else {
            return;
        };
        let state = Smb1FrameState::from_machine(machine);
        let area_pointer = machine.peek_cpu(AREA_POINTER);
        if !waypoint.matches_instruction_state(state, area_pointer) {
            return;
        }
        self.smb1_waypoint_hits = self.smb1_waypoint_hits.saturating_add(1);
        if self.first_smb1_waypoint.is_none() {
            self.first_smb1_waypoint = Some(Smb1WaypointHit {
                replacement_frame,
                instruction_index: machine.state.cpu.instructions,
                cpu_cycles: machine.state.cpu.cycles,
                ppu_frame: machine.state.ppu.frame,
                scanline: machine.state.ppu.scanline,
                dot: machine.state.ppu.dot,
                source_pc: step.pc_before,
                target_pc: step.pc_after,
                boundary_pc: machine.state.cpu.pc,
                world_number: state.world_number,
                level_number: state.level_number,
                area_number: state.area_number,
                area_type: state.area_type,
                area_pointer,
                operation_mode: state.operation_mode,
                operation_task: state.operation_task,
                engine_subroutine: state.engine_subroutine,
                player_state: state.player_state,
                frame_rule: state.frame_rule,
            });
        }
    }

    fn observe_oper_mode_task_write(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        replacement_frame: usize,
        access: nes_core::BusAccess,
    ) {
        let previous_value = self
            .last_oper_mode_task_write
            .map(|write| write.value)
            .or(self.oper_mode_task_initial_value);
        let value_changed = previous_value.is_some_and(|previous| previous != access.value);
        self.oper_mode_task_write_count = self.oper_mode_task_write_count.saturating_add(1);
        if access.value >= 4 {
            self.oper_mode_task_out_of_table_write_count = self
                .oper_mode_task_out_of_table_write_count
                .saturating_add(1);
        }
        if value_changed {
            self.oper_mode_task_value_change_count =
                self.oper_mode_task_value_change_count.saturating_add(1);
        }
        let write = AceSearchOperModeTaskWrite {
            replacement_frame,
            instruction_index: machine.state.cpu.instructions,
            cpu_cycles: machine.state.cpu.cycles,
            ppu_frame: machine.state.ppu.frame,
            scanline: machine.state.ppu.scanline,
            dot: machine.state.ppu.dot,
            source_pc: step.pc_before,
            target_pc: step.pc_after,
            boundary_pc: machine.state.cpu.pc,
            source_region: CpuAddressRegion::from_machine(machine, step.pc_before).label(),
            opcode: step.opcode,
            address: access.address,
            value: access.value,
            previous_value,
            value_changed,
        };
        if self.first_oper_mode_task_write.is_none() {
            self.first_oper_mode_task_write = Some(write);
        }
        self.last_oper_mode_task_write = Some(write);
    }

    fn observe_jump_engine_dispatch(
        &mut self,
        event: AceSearchEvent,
        target_specs: &[AceSearchTargetSpec],
        dispatch: StackTableDispatchEvent,
        origin: StackTableSelectorOrigin,
    ) {
        for spec in target_specs {
            if spec.call_address != Some(dispatch.call_address)
                || spec.table_address != Some(dispatch.table_address)
            {
                continue;
            }
            let Some(target_index) = spec.table_index else {
                continue;
            };
            let selector_distance = dispatch.table_index.abs_diff(target_index);
            let improves = self
                .nearest_jump_engine_selector_distance
                .is_none_or(|best| selector_distance < best);
            if improves {
                self.nearest_jump_engine_selector_distance = Some(selector_distance);
                self.nearest_jump_engine_dispatch = Some(jump_engine_dispatch_record(
                    event,
                    dispatch,
                    *spec,
                    selector_distance,
                    origin,
                ));
            }
        }
        let Some(exact_spec) = target_specs.iter().copied().find(|spec| {
            spec.call_address == Some(dispatch.call_address)
                && spec.table_address == Some(dispatch.table_address)
                && spec.table_index == Some(dispatch.table_index)
                && dispatch.target_pc == spec.raw_target
        }) else {
            return;
        };
        self.candidate_dispatch_hits = self.candidate_dispatch_hits.saturating_add(1);
        if self.first_candidate_dispatch.is_none() {
            self.first_candidate_dispatch = Some(jump_engine_dispatch_record(
                event, dispatch, exact_spec, 0, origin,
            ));
        }
    }
}

fn jump_engine_dispatch_record(
    event: AceSearchEvent,
    dispatch: StackTableDispatchEvent,
    spec: AceSearchTargetSpec,
    selector_distance: u8,
    origin: StackTableSelectorOrigin,
) -> AceSearchJumpEngineDispatch {
    AceSearchJumpEngineDispatch {
        event,
        target_address: spec.raw_target,
        call_address: dispatch.call_address,
        helper_address: dispatch.helper_address,
        table_address: dispatch.table_address,
        selector_a: dispatch.selector_a,
        table_index: dispatch.table_index,
        selector_distance,
        target_pc: dispatch.target_pc,
        target_region: dispatch.target_region.label(),
        target_kind: dispatch.target_kind.label(),
        static_target: dispatch.static_target,
        raw_target: dispatch.raw_target,
        smb1_context: dispatch.smb1_context.into(),
        selector_origin: origin.into(),
    }
}

fn is_candidate_write(address: u16) -> bool {
    address < 0x2000 && matches!(address & 0x07FF, 0x0006 | 0x0007 | 0x000A | 0x0181)
}

fn is_oper_mode_task_write(address: u16) -> bool {
    address < 0x2000 && address & 0x07FF == OPER_MODE_TASK
}

fn make_event(machine: &NesMachine, step: CpuStep, replacement_frame: usize) -> AceSearchEvent {
    let control_flow = match step.info.operation {
        Operation::Jmp if step.opcode == 0x6C => Some("indirect_jmp"),
        Operation::Rts => Some("rts"),
        Operation::Rti => Some("rti"),
        _ => None,
    };
    let indirect_pointer = if control_flow == Some("indirect_jmp") {
        let low = machine
            .last_accesses
            .iter()
            .find(|access| {
                access.kind == BusAccessKind::Read
                    && access.address == step.pc_before.wrapping_add(1)
            })
            .map(|access| access.value);
        let high = machine
            .last_accesses
            .iter()
            .find(|access| {
                access.kind == BusAccessKind::Read
                    && access.address == step.pc_before.wrapping_add(2)
            })
            .map(|access| access.value);
        low.zip(high)
            .map(|(low, high)| u16::from_le_bytes([low, high]))
    } else {
        None
    };
    AceSearchEvent {
        replacement_frame,
        instruction_index: machine.state.cpu.instructions,
        cpu_cycles: machine.state.cpu.cycles,
        ppu_frame: machine.state.ppu.frame,
        scanline: machine.state.ppu.scanline,
        dot: machine.state.ppu.dot,
        source_pc: step.pc_before,
        target_pc: step.pc_after,
        boundary_pc: machine.state.cpu.pc,
        source_region: CpuAddressRegion::from_machine(machine, step.pc_before).label(),
        target_region: CpuAddressRegion::from_machine(machine, step.pc_after).label(),
        opcode: step.opcode,
        control_flow,
        indirect_pointer,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct AceDiversityKey {
    pc: u16,
    a: u8,
    x: u8,
    y: u8,
    operation_mode: u8,
    operation_mode_task: u8,
    level_number: u8,
    engine_subroutine: u8,
    player_state: u8,
    world: u8,
    area: u8,
    area_type: u8,
    frame_rule: u8,
    enemy_flags: u8,
    enemy_ids: [u8; 6],
    pointer: u16,
}

fn diversity_key(machine: &NesMachine) -> AceDiversityKey {
    let mut enemy_flags = 0_u8;
    let mut enemy_ids = [0_u8; 6];
    for (slot, enemy_id) in enemy_ids.iter_mut().enumerate() {
        let slot_u16 = u16::try_from(slot).unwrap_or_default();
        if machine.peek_cpu(0x000F_u16.wrapping_add(slot_u16)) != 0 {
            enemy_flags |= 1_u8 << slot;
        }
        *enemy_id = machine.peek_cpu(0x0016_u16.wrapping_add(slot_u16));
    }
    AceDiversityKey {
        pc: machine.state.cpu.pc,
        a: machine.state.cpu.a,
        x: machine.state.cpu.x,
        y: machine.state.cpu.y,
        operation_mode: machine.peek_cpu(OPER_MODE),
        operation_mode_task: machine.peek_cpu(OPER_MODE_TASK),
        level_number: machine.peek_cpu(LEVEL_NUMBER),
        engine_subroutine: machine.peek_cpu(GAME_ENGINE_SUBROUTINE),
        player_state: machine.peek_cpu(PLAYER_STATE),
        world: machine.peek_cpu(WORLD_NUMBER),
        area: machine.peek_cpu(AREA_NUMBER),
        area_type: machine.peek_cpu(AREA_TYPE),
        frame_rule: machine.peek_cpu(FRAME_RULE),
        enemy_flags,
        enemy_ids,
        pointer: u16::from_le_bytes([machine.peek_cpu(0x0006), machine.peek_cpu(0x0007)]),
    }
}

#[derive(Debug, Clone)]
struct AceSearchNode {
    machine: NesMachine,
    stack_table_observer: StackTableDispatchObserver,
    inputs: Vec<FrameInput>,
    score: u64,
    evidence: AceSearchEvidence,
}

/// One retained candidate route and its exact checkpoint/evidence.
#[derive(Debug, Clone)]
pub struct AceSearchCandidate {
    /// Exact machine state at the end of the replacement window.
    pub machine: NesMachine,
    /// Replacement-window input sequence.
    pub inputs: Vec<FrameInput>,
    /// Lower-is-better ACE signal score.
    pub score: u64,
    /// Fixed-width observed execution evidence.
    pub evidence: AceSearchEvidence,
}

/// Result of a bounded ACE-oriented search.
#[derive(Debug, Clone)]
pub struct AceSearchResult {
    /// Best machine state by the supplied objective.
    pub machine: NesMachine,
    /// Best replacement-window input sequence.
    pub inputs: Vec<FrameInput>,
    /// Best score.
    pub score: u64,
    /// Best route's execution evidence.
    pub evidence: AceSearchEvidence,
    /// Number of child branches simulated.
    pub expanded: usize,
    /// Stable retained final frontier.
    pub ranked_candidates: Vec<AceSearchCandidate>,
    /// Search accounting shared with ordinary AI/search reports.
    pub stats: SearchStats,
}

/// Search a bounded input tree while observing every instruction for ACE
/// surface evidence.
pub fn search_ace<F>(
    machine: NesMachine,
    config: &SearchConfig,
    objective: F,
) -> Result<AceSearchResult, HarnessError>
where
    F: Fn(&NesMachine, &AceSearchEvidence) -> u64 + Sync,
{
    search_ace_with_targets(machine, config, ACE_SEARCH_DEFAULT_TARGETS, objective)
}

/// Search a bounded input tree while observing an instruction-level SMB1
/// Route B waypoint in addition to the ordinary ACE evidence.
pub fn search_ace_with_waypoint<F>(
    machine: NesMachine,
    config: &SearchConfig,
    waypoint: Smb1WaypointProfile,
    objective: F,
) -> Result<AceSearchResult, HarnessError>
where
    F: Fn(&NesMachine, &AceSearchEvidence) -> u64 + Sync,
{
    search_ace_with_targets_and_waypoint(
        machine,
        config,
        ACE_SEARCH_DEFAULT_TARGETS,
        Some(waypoint),
        objective,
    )
}

/// Search a bounded input tree while observing exact hits for a caller-supplied
/// set of raw CPU targets from a static candidate manifest.
///
/// Branch children are expanded on bounded workers, so `objective` must be a
/// pure function of the machine state and evidence it is given: it may be
/// called from several threads and in any order.
///
/// The target list only changes diagnostic hit accounting. It does not grant
/// code execution, mutate cartridge bytes, bypass physical-controller
/// legality, or alter the fail-closed speedrun/promotion boundary.
pub fn search_ace_with_targets<F>(
    machine: NesMachine,
    config: &SearchConfig,
    target_addresses: &[u16],
    objective: F,
) -> Result<AceSearchResult, HarnessError>
where
    F: Fn(&NesMachine, &AceSearchEvidence) -> u64 + Sync,
{
    search_ace_with_targets_and_waypoint(machine, config, target_addresses, None, objective)
}

fn search_ace_with_targets_and_waypoint<F>(
    machine: NesMachine,
    config: &SearchConfig,
    target_addresses: &[u16],
    waypoint: Option<Smb1WaypointProfile>,
    objective: F,
) -> Result<AceSearchResult, HarnessError>
where
    F: Fn(&NesMachine, &AceSearchEvidence) -> u64 + Sync,
{
    validate_inputs(&config.candidates, config.legality_mode)?;
    if let Some(baseline_inputs) = &config.baseline_inputs {
        validate_inputs(baseline_inputs, config.legality_mode)?;
    }
    let target_specs = target_specs_for_machine(&machine, target_addresses);
    let initial_oper_mode_task = machine.peek_cpu(OPER_MODE_TASK);
    let initial_evidence = AceSearchEvidence {
        oper_mode_task_initial_value: Some(initial_oper_mode_task),
        ..AceSearchEvidence::default()
    };
    if config.candidates.is_empty() || config.beam_width == 0 {
        return Ok(AceSearchResult {
            score: objective(&machine, &initial_evidence),
            machine,
            inputs: Vec::new(),
            evidence: initial_evidence,
            expanded: 0,
            ranked_candidates: Vec::new(),
            stats: SearchStats::default(),
        });
    }

    let mut frontier = vec![AceSearchNode {
        score: objective(&machine, &initial_evidence),
        stack_table_observer: StackTableDispatchObserver::new(&machine),
        machine,
        inputs: Vec::new(),
        evidence: initial_evidence,
    }];
    let mut best = frontier[0].clone();
    let mut expanded = 0_usize;
    let mut stats = SearchStats {
        max_frontier: 1,
        ..SearchStats::default()
    };

    for depth in 0..config.depth {
        // Build the sequential expansion order first, then evaluate the
        // independent children with bounded workers. Results are merged in
        // that same order, so the frontier matches the sequential expansion.
        let mut work =
            Vec::with_capacity(frontier.len() * config.candidates.len().saturating_add(1));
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
        let mut next = crate::parallel::map_ordered(&work, |_, (parent, input)| {
            expand_node(
                &frontier[*parent],
                *input,
                config,
                target_addresses,
                &target_specs,
                waypoint,
                &objective,
            )
        })
        .into_iter()
        .collect::<Result<Vec<_>, HarnessError>>()?;
        expanded = expanded.saturating_add(next.len());
        stats.generated = stats.generated.saturating_add(next.len());
        next = prune_frontier(next, config, depth, &mut stats);
        if let Some(candidate) = next.first() {
            if candidate.score < best.score
                || (candidate.score == best.score
                    && (candidate.inputs.len() > best.inputs.len()
                        || (candidate.inputs.len() == best.inputs.len()
                            && candidate.inputs < best.inputs)))
            {
                best = candidate.clone();
            }
        }
        let reached_target = next
            .first()
            .and_then(|candidate| config.target_score.map(|target| candidate.score <= target))
            .unwrap_or(false);
        frontier = next;
        if reached_target || frontier.is_empty() {
            break;
        }
    }

    Ok(build_ace_search_result(
        best, frontier, config, expanded, stats,
    ))
}

fn build_ace_search_result(
    best: AceSearchNode,
    frontier: Vec<AceSearchNode>,
    config: &SearchConfig,
    expanded: usize,
    stats: SearchStats,
) -> AceSearchResult {
    let mut ranked_candidates = frontier
        .into_iter()
        .map(|node| AceSearchCandidate {
            machine: node.machine,
            inputs: node.inputs,
            score: node.score,
            evidence: node.evidence,
        })
        .collect::<Vec<_>>();
    if !ranked_candidates
        .iter()
        .any(|candidate| candidate.inputs == best.inputs)
    {
        ranked_candidates.push(AceSearchCandidate {
            machine: best.machine.clone(),
            inputs: best.inputs.clone(),
            score: best.score,
            evidence: best.evidence,
        });
    }
    ranked_candidates.sort_by(|left, right| {
        left.score
            .cmp(&right.score)
            .then_with(|| left.inputs.cmp(&right.inputs))
    });
    ranked_candidates.truncate(config.beam_width);

    AceSearchResult {
        machine: best.machine,
        inputs: best.inputs,
        score: best.score,
        evidence: best.evidence,
        expanded,
        ranked_candidates,
        stats,
    }
}

fn expand_node<F>(
    node: &AceSearchNode,
    input: FrameInput,
    config: &SearchConfig,
    target_addresses: &[u16],
    target_specs: &[AceSearchTargetSpec],
    waypoint: Option<Smb1WaypointProfile>,
    objective: &F,
) -> Result<AceSearchNode, HarnessError>
where
    F: Fn(&NesMachine, &AceSearchEvidence) -> u64 + Sync,
{
    let mut machine = node.machine.clone();
    let mut stack_table_observer = node.stack_table_observer.clone();
    let mut evidence = node.evidence;
    let replacement_frame = node.inputs.len();
    run_frame_with_phase(
        &mut machine,
        input,
        config.instruction_limit_per_frame,
        config.frame_driver,
        |machine, step| {
            let dispatch = stack_table_observer.observe_with_origin(
                machine,
                step,
                machine.state.cpu.instructions,
                Some(replacement_frame),
            );
            evidence.observe_instruction_for_targets(
                machine,
                step,
                replacement_frame,
                target_addresses,
                target_specs,
                dispatch,
            );
            evidence.observe_smb1_waypoint(machine, step, replacement_frame, waypoint);
        },
    )?;
    evidence.frames_observed = replacement_frame.saturating_add(1);
    evidence.oper_mode_task_final_value = Some(machine.peek_cpu(OPER_MODE_TASK));
    let mut inputs = node.inputs.clone();
    inputs.push(input);
    let score = objective(&machine, &evidence);
    Ok(AceSearchNode {
        machine,
        stack_table_observer,
        inputs,
        score,
        evidence,
    })
}

fn prune_frontier(
    mut next: Vec<AceSearchNode>,
    config: &SearchConfig,
    depth: usize,
    stats: &mut SearchStats,
) -> Vec<AceSearchNode> {
    next.sort_by(|left, right| {
        left.score
            .cmp(&right.score)
            .then_with(|| left.inputs.cmp(&right.inputs))
    });
    let protected_inputs = config
        .baseline_inputs
        .as_ref()
        .and_then(|inputs| (depth < inputs.len()).then(|| inputs[..=depth].to_vec()));
    let before_deduplication = next.len();
    let mut seen = HashSet::new();
    next.retain(|node| {
        if protected_inputs
            .as_ref()
            .is_some_and(|inputs| node.inputs == *inputs)
        {
            return true;
        }
        seen.insert(node.machine.state)
    });
    stats.state_duplicates = stats
        .state_duplicates
        .saturating_add(before_deduplication.saturating_sub(next.len()));

    let exploitation_slots = config
        .beam_width
        .saturating_sub(config.exploration_slots.min(config.beam_width));
    let mut retained = next
        .iter()
        .take(exploitation_slots)
        .cloned()
        .collect::<Vec<_>>();
    let mut keys = retained
        .iter()
        .map(|node| diversity_key(&node.machine))
        .collect::<HashSet<_>>();
    for node in next.iter().skip(exploitation_slots) {
        if retained.len() >= config.beam_width {
            break;
        }
        if keys.insert(diversity_key(&node.machine)) {
            retained.push(node.clone());
            stats.exploration_retained = stats.exploration_retained.saturating_add(1);
        }
    }

    if let Some(protected_inputs) = protected_inputs {
        if !retained
            .iter()
            .any(|node| node.inputs.as_slice() == protected_inputs.as_slice())
        {
            if let Some(protected) = next
                .iter()
                .find(|node| node.inputs.as_slice() == protected_inputs.as_slice())
            {
                retained.push(protected.clone());
            }
        }
    }
    retained.sort_by(|left, right| {
        left.score
            .cmp(&right.score)
            .then_with(|| left.inputs.cmp(&right.inputs))
    });
    while retained.len() > config.beam_width {
        let removal = retained
            .iter()
            .enumerate()
            .rev()
            .find(|(_, node)| {
                config.baseline_inputs.as_ref().is_none_or(|baseline| {
                    node.inputs.as_slice() != baseline.get(..=depth).unwrap_or_default()
                })
            })
            .map(|(index, _)| index);
        if let Some(index) = removal {
            retained.remove(index);
        } else {
            break;
        }
    }
    stats.beam_pruned = stats
        .beam_pruned
        .saturating_add(next.len().saturating_sub(retained.len()));
    stats.max_frontier = stats.max_frontier.max(retained.len());
    stats.depths_completed = stats.depths_completed.saturating_add(1);
    retained
}

/// Lower-is-better default objective for the no-swap NROM search.
///
/// The objective gives exact writable-code execution the strongest signal,
/// then exact JumpEngine candidate dispatches, raw `$53AE`/`$1181` target hits,
/// and any other PC escape. Before an escape exists, a bounded selector
/// distance from a JumpEngine table entry to a selected manifest target
/// provides a diagnostic search gradient. Ordinary non-JumpEngine pointer
/// traffic and controller writes are not scored as proximity, and no score
/// changes the fail-closed discovery label or promotion gates. Diversity slots
/// keep alternate internal states available for later windows.
#[must_use]
pub fn ace_search_objective(_machine: &NesMachine, evidence: &AceSearchEvidence) -> u64 {
    if evidence.first_writable_execution.is_some() {
        return 0;
    }
    if evidence.first_candidate_dispatch.is_some() {
        return 500_u64.saturating_sub(evidence.candidate_dispatch_hits.min(499));
    }
    if evidence.first_candidate_target.is_some() {
        return 1_000_u64.saturating_sub(evidence.candidate_target_hits.min(999));
    }
    if evidence.first_pc_escape.is_some() {
        // Keep the escape band strictly worse than every exact target hit.
        // Otherwise a large transfer count could underflow into the target
        // band and make an unclassified escape look more promising than a
        // manifest hit.
        return 10_000_u64.saturating_sub(evidence.non_prg_transfers.min(8_000));
    }
    if let Some(distance) = evidence.nearest_jump_engine_selector_distance {
        return 64_000_u64.saturating_add(u64::from(distance));
    }
    100_000
}

fn target_specs_for_machine(
    machine: &NesMachine,
    target_addresses: &[u16],
) -> Vec<AceSearchTargetSpec> {
    let sites = scan_stack_table_dispatches(&machine.cartridge);
    let mut specs = Vec::new();
    for &raw_target in target_addresses {
        let mut matched = false;
        for site in &sites {
            for (index, &site_target) in site.raw_targets.iter().enumerate() {
                if site_target != raw_target {
                    continue;
                }
                let Ok(table_index) = u8::try_from(index) else {
                    continue;
                };
                specs.push(AceSearchTargetSpec {
                    raw_target,
                    call_address: Some(site.call_address),
                    table_address: Some(site.table_address),
                    table_index: Some(table_index),
                });
                matched = true;
            }
        }
        if !matched {
            specs.push(AceSearchTargetSpec {
                raw_target,
                call_address: None,
                table_address: None,
                table_index: None,
            });
        }
    }
    specs
}

/// Validate a baseline branch window before handing it to [`search_ace`].
pub fn validate_ace_baseline(
    baseline: &Replay,
    rom_sha256: &[u8; 32],
    branch_frame: usize,
    depth: usize,
    legality_mode: LegalityMode,
) -> Result<Vec<FrameInput>, HarnessError> {
    baseline.validate(rom_sha256)?;
    if branch_frame > baseline.inputs.len() {
        return Err(HarnessError::Replay(
            nes_core::ReplayError::FrameCountMismatch,
        ));
    }
    validate_inputs(&baseline.inputs, legality_mode)?;
    let end = branch_frame
        .saturating_add(depth)
        .min(baseline.inputs.len());
    Ok(baseline.inputs[branch_frame..end].to_vec())
}

#[cfg(test)]
mod tests {
    use super::{
        ace_search_objective, make_event, prune_frontier, retain_dispatch_event, search_ace,
        search_ace_with_targets, AceDispatchIndexCheckpointStatus, AceLevelCoverage,
        AceSearchDispatchAnchorEvent, AceSearchDispatchIndex, AceSearchEvidence, AceSearchNode,
        AceSearchSelectorOrigin, AceSearchSmb1DispatchContext, AceSearchTargetSpec,
        DispatchRetentionState, StackTableSelectorOrigin, SMB1_ACE_LEVEL_COUNT,
    };
    use crate::{replay_for_inputs, run_frame_with_phase, FrameDriverConfig, SearchConfig};
    use nes_core::{
        decode_opcode, BusAccess, BusAccessKind, ControllerButton, CpuStep, FrameInput,
        LegalityMode, NesMachine,
    };
    use nes_disasm::{StackDispatcher, StackDispatcherPointers};

    fn synthetic_machine() -> NesMachine {
        let mut bytes = vec![0_u8; 16 + 2 * 16 * 1024 + 8 * 1024];
        bytes[0..4].copy_from_slice(b"NES\x1A");
        bytes[4] = 2;
        bytes[5] = 1;
        let prg_start = 16;
        let entry = prg_start;
        bytes[entry..entry + 3].copy_from_slice(&[0x6C, 0x06, 0x00]);
        let vector = prg_start + 0x7FFC;
        bytes[vector..vector + 2].copy_from_slice(&[0x00, 0x80]);
        let cartridge = nes_cartridge::Cartridge::from_bytes(&bytes).expect("ROM parses");
        let mut machine = NesMachine::new(cartridge).expect("machine constructs");
        machine.reset_pristine();
        machine.state.ram[0x0006] = 0x00;
        machine.state.ram[0x0007] = 0x00;
        machine.state.ram.fill(0xEA);
        machine.state.ram[0x0006] = 0x00;
        machine.state.ram[0x0007] = 0x00;
        machine.state.cpu.pc = 0x8000;
        machine
    }

    #[test]
    fn canonical_level_coverage_is_independent_of_dispatch_identity() {
        let coverage = AceLevelCoverage {
            observed_level_mask: u32::MAX,
            observed_level_count: SMB1_ACE_LEVEL_COUNT,
        };
        assert!(coverage.is_complete());
        assert_eq!(coverage.observed_levels().len(), SMB1_ACE_LEVEL_COUNT);
        assert!(coverage.missing_levels().is_empty());

        let partial = AceLevelCoverage {
            observed_level_mask: 1_u32 << 28,
            observed_level_count: 1,
        };
        assert_eq!(partial.observed_levels(), vec![(7, 0)]);
        assert_eq!(partial.missing_levels().len(), SMB1_ACE_LEVEL_COUNT - 1);
        assert!(!partial.is_complete());
    }

    #[test]
    fn dispatch_index_cache_round_trip_preserves_bounded_evidence() {
        let index = AceSearchDispatchIndex {
            events: vec![synthetic_dispatch_anchor(7, 123, 0xAEEA)],
            omitted_events: 9,
            duplicate_events_omitted: 8,
            capacity_events_dropped: 1,
            capacity_events_evicted: 2,
            course_identities_retained: 1,
            site_buckets_retained: 1,
            level_coverage: AceLevelCoverage {
                observed_level_mask: 1_u32 << 28,
                observed_level_count: 1,
            },
            input_frames_executed: 456,
        };
        let value = super::cache_value(&index);
        let bytes = serde_json::to_vec(&value).expect("cache value serializes");
        let decoded: super::DispatchIndexCacheValue =
            serde_json::from_slice(&bytes).expect("cache value decodes");
        assert_eq!(
            super::uncache_value(&decoded).expect("cache value restores"),
            index
        );
    }

    #[test]
    fn dispatch_index_checkpoint_resumes_from_a_validated_prefix() {
        let rom_sha256 = [0_u8; 32];
        let replay = replay_for_inputs(
            rom_sha256,
            vec![FrameInput::new(0, 0); 8],
            "checkpoint-test".to_string(),
        );
        let frame_driver = FrameDriverConfig::default();
        let sites = [];
        let max_events = 8;
        let instruction_limit_per_frame = 10_000;
        let key = super::dispatch_index_cache_key(
            &replay,
            &rom_sha256,
            instruction_limit_per_frame,
            frame_driver,
            &sites,
            max_events,
        )
        .expect("checkpoint test key");

        let mut prefix_machine = synthetic_machine();
        prefix_machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
        let mut instructions_executed = 0_u64;
        for input in replay.inputs.iter().take(3).copied() {
            run_frame_with_phase(
                &mut prefix_machine,
                input,
                instruction_limit_per_frame,
                frame_driver,
                |_machine, _step| {
                    instructions_executed = instructions_executed.saturating_add(1);
                },
            )
            .expect("prefix frame executes");
        }

        let partial_index = AceSearchDispatchIndex {
            events: Vec::new(),
            omitted_events: 0,
            duplicate_events_omitted: 0,
            capacity_events_dropped: 0,
            capacity_events_evicted: 0,
            course_identities_retained: 0,
            site_buckets_retained: 0,
            level_coverage: AceLevelCoverage::empty(),
            input_frames_executed: 3,
        };
        let checkpoint_path = std::env::temp_dir().join(format!(
            "nes-search-harness-checkpoint-{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&checkpoint_path);
        super::write_dispatch_index_checkpoint(
            &checkpoint_path,
            key,
            3,
            instructions_executed,
            &partial_index,
        )
        .expect("partial checkpoint writes atomically");

        let mut resumed_machine = synthetic_machine();
        let (resumed, cache_status, checkpoint_status) = super::index_replay_dispatches_with_cache(
            &mut resumed_machine,
            &replay,
            &rom_sha256,
            super::AceDispatchIndexOptions {
                instruction_limit_per_frame,
                frame_driver,
                sites: &sites,
                max_events,
                cache_path: None,
                checkpoint_path: Some(&checkpoint_path),
                checkpoint_interval: 2,
            },
        )
        .expect("valid checkpoint resumes");
        assert_eq!(cache_status, super::AceDispatchIndexCacheStatus::Disabled);
        assert_eq!(checkpoint_status, AceDispatchIndexCheckpointStatus::Resumed);

        let mut fresh_machine = synthetic_machine();
        let fresh = super::index_replay_dispatches(
            &mut fresh_machine,
            &replay,
            &rom_sha256,
            instruction_limit_per_frame,
            frame_driver,
            &sites,
            max_events,
        )
        .expect("fresh index executes");
        assert_eq!(resumed, fresh);
        assert_eq!(resumed.input_frames_executed, replay.inputs.len());
        let _ = std::fs::remove_file(checkpoint_path);
    }

    fn synthetic_dispatch_anchor(
        world_number: u8,
        input_frame: usize,
        target_pc: u16,
    ) -> AceSearchDispatchAnchorEvent {
        AceSearchDispatchAnchorEvent {
            input_frame,
            instruction_index: input_frame as u64,
            cpu_cycles: 0,
            ppu_frame: input_frame as u64,
            scanline: 0,
            dot: 0,
            smb1_context: AceSearchSmb1DispatchContext {
                operation_mode: 1,
                operation_mode_task: 3,
                level_number: 0,
                world_number,
                area_number: 0,
                area_type: 0,
                engine_subroutine: 8,
                player_state: 0,
                frame_rule: 0,
            },
            call_address: 0xAEDF,
            helper_address: 0x8E04,
            table_address: 0xAEE2,
            selector_a: 0,
            table_index: 0,
            target_pc,
            target_region: "cartridge_prg",
            target_kind: "static_prg",
            static_target: Some(target_pc),
            raw_target: Some(target_pc),
            selector_origin: AceSearchSelectorOrigin {
                source_kind: "direct_load",
                source_pc: Some(0xAEDC),
                source_opcode: Some(0xAD),
                source_address: Some(0x0772),
                source_value: Some(0),
                mask: None,
                controller_lineage: "unverified",
                source_instruction_index: None,
                source_input_frame: None,
                source_ppu_frame: None,
                source_scanline: None,
                source_dot: None,
            },
        }
    }

    #[test]
    fn bounded_dispatch_retention_preserves_a_late_course_identity() {
        let mut events = Vec::new();
        let mut retention = DispatchRetentionState::with_capacity(2);

        for frame in 0..2 {
            retain_dispatch_event(
                &mut events,
                &mut retention,
                synthetic_dispatch_anchor(
                    0,
                    frame,
                    u16::try_from(frame).map_or(0, |offset| 0x8000 + offset),
                ),
                2,
            );
        }
        retain_dispatch_event(
            &mut events,
            &mut retention,
            synthetic_dispatch_anchor(0, 2, 0x8002),
            2,
        );
        retain_dispatch_event(
            &mut events,
            &mut retention,
            synthetic_dispatch_anchor(7, 3, 0x9000),
            2,
        );

        assert_eq!(events.len(), 2);
        assert_eq!(retention.retained_course_counts.len(), 2);
        assert_eq!(events[0].input_frame, 0);
        assert_eq!(events[1].smb1_context.world_number, 7);
        assert_eq!(events[1].input_frame, 3);
        assert_eq!(retention.omitted_events, 2);
        assert_eq!(retention.duplicate_events_omitted, 0);
        assert_eq!(retention.capacity_events_dropped, 1);
        assert_eq!(retention.capacity_events_evicted, 1);
    }

    #[test]
    fn bounded_dispatch_retention_keeps_sole_course_representatives() {
        let mut events = Vec::new();
        let mut retention = DispatchRetentionState::with_capacity(2);

        for (world, frame, target_pc) in [(0, 0, 0x8000), (7, 1, 0x9000), (3, 2, 0xA000)] {
            retain_dispatch_event(
                &mut events,
                &mut retention,
                synthetic_dispatch_anchor(world, frame, target_pc),
                2,
            );
        }

        assert_eq!(events.len(), 2);
        assert_eq!(retention.retained_course_counts.len(), 2);
        assert_eq!(events[0].smb1_context.world_number, 0);
        assert_eq!(events[1].smb1_context.world_number, 7);
        assert_eq!(retention.omitted_events, 1);
        assert_eq!(retention.duplicate_events_omitted, 0);
        assert_eq!(retention.capacity_events_dropped, 1);
        assert_eq!(retention.capacity_events_evicted, 0);
    }

    #[test]
    fn bounded_dispatch_retention_preserves_selector_diversity_within_a_course() {
        let mut events = Vec::new();
        let mut retention = DispatchRetentionState::with_capacity(2);

        let mut first = synthetic_dispatch_anchor(0, 0, 0x8000);
        first.table_index = 0;
        retain_dispatch_event(&mut events, &mut retention, first, 2);
        let mut second = synthetic_dispatch_anchor(0, 1, 0x8001);
        second.table_index = 1;
        retain_dispatch_event(&mut events, &mut retention, second, 2);

        assert_eq!(events.len(), 2);
        assert_eq!(retention.retained_bucket_counts.len(), 2);
        assert_eq!(events[0].table_index, 0);
        assert_eq!(events[1].table_index, 1);
        assert_eq!(retention.omitted_events, 0);
        assert_eq!(retention.duplicate_events_omitted, 0);
        assert_eq!(retention.capacity_events_dropped, 0);
        assert_eq!(retention.capacity_events_evicted, 0);
    }

    fn synthetic_jump_engine_machine() -> NesMachine {
        let mut bytes = vec![0_u8; 16 + 2 * 16 * 1024 + 8 * 1024];
        bytes[0..4].copy_from_slice(b"NES\x1A");
        bytes[4] = 2;
        bytes[5] = 1;
        let prg_start = 16;
        let helper =
            StackDispatcher::TWO_POINTERS.assemble(StackDispatcherPointers::new(0x04, 0x06));
        let helper_offset = prg_start + (0x8E04_usize - 0x8000);
        bytes[helper_offset..helper_offset + helper.len()].copy_from_slice(&helper);
        let call_offset = prg_start + (0xAEDF_usize - 0x8000);
        bytes[call_offset..call_offset + 3].copy_from_slice(&[0x20, 0x04, 0x8E]);
        let table_offset = call_offset + 3;
        let table = [0x8FE4_u16, 0x8567, 0x9071, 0xAEEA, 0x53AE];
        for (index, target) in table.into_iter().enumerate() {
            let offset = table_offset + index * 2;
            bytes[offset..offset + 2].copy_from_slice(&target.to_le_bytes());
        }
        let vector = prg_start + 0x7FFC;
        bytes[vector..vector + 2].copy_from_slice(&[0x00, 0x80]);
        let cartridge = nes_cartridge::Cartridge::from_bytes(&bytes).expect("ROM parses");
        let mut machine = NesMachine::new(cartridge).expect("machine constructs");
        machine.reset_pristine();
        machine
    }

    struct ManualStep {
        instruction_index: u64,
        pc_before: u16,
        opcode: u8,
        pc_after: u16,
        accumulator: u8,
        accesses: Vec<BusAccess>,
    }

    impl ManualStep {
        fn new(
            instruction_index: u64,
            pc_before: u16,
            opcode: u8,
            pc_after: u16,
            accumulator: u8,
            accesses: Vec<BusAccess>,
        ) -> Self {
            Self {
                instruction_index,
                pc_before,
                opcode,
                pc_after,
                accumulator,
                accesses,
            }
        }
    }

    fn bus_access(address: u16, value: u8, kind: BusAccessKind) -> BusAccess {
        BusAccess {
            address,
            value,
            kind,
        }
    }

    fn observe_manual_step(
        machine: &mut NesMachine,
        observer: &mut super::StackTableDispatchObserver,
        scripted: ManualStep,
    ) -> Option<(
        super::StackTableDispatchEvent,
        nes_debugger::StackTableSelectorOrigin,
    )> {
        machine.last_accesses = scripted.accesses;
        machine.state.cpu.a = scripted.accumulator;
        machine.state.cpu.pc = scripted.pc_after;
        observer.observe_with_origin(
            machine,
            CpuStep {
                pc_before: scripted.pc_before,
                opcode: scripted.opcode,
                info: decode_opcode(scripted.opcode),
                cycles: 4,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: scripted.pc_after,
            },
            scripted.instruction_index,
            Some(0),
        )
    }

    fn complete_manual_dispatch(
        machine: &mut NesMachine,
        observer: &mut super::StackTableDispatchObserver,
    ) -> nes_debugger::StackTableSelectorOrigin {
        machine.state.ram[0x0004] = 0xE1;
        machine.state.ram[0x0005] = 0xAE;
        machine.state.ram[0x0006] = 0xEA;
        machine.state.ram[0x0007] = 0xAE;
        assert!(observe_manual_step(
            machine,
            observer,
            ManualStep::new(6, 0xAEDF, 0x20, 0x8E04, 0x04, Vec::new()),
        )
        .is_none());
        let (_event, origin) = observe_manual_step(
            machine,
            observer,
            ManualStep::new(7, 0x8E16, 0x6C, 0xAEEA, 0x04, Vec::new()),
        )
        .expect("controller-derived selector dispatch is observed");
        origin
    }

    #[test]
    fn observes_short_lived_ram_execution_inside_a_frame() {
        let config = SearchConfig {
            candidates: vec![FrameInput::new(0, 0)],
            depth: 1,
            beam_width: 1,
            instruction_limit_per_frame: 50_000,
            legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
            target_score: Some(0),
            baseline_inputs: None,
            exploration_slots: 0,
            frame_driver: FrameDriverConfig::exact_boundary(),
        };
        let result = search_ace(synthetic_machine(), &config, ace_search_objective)
            .expect("search completes");
        assert_eq!(
            result.evidence.discovery_status(),
            "writable_code_execution_observed"
        );
        assert_eq!(result.evidence.first_pc_escape.unwrap().target_pc, 0x0000);
        assert_eq!(result.score, 0);
    }

    #[test]
    fn waypoint_search_observes_a_ram_pointer_inside_a_frame() {
        let mut machine = synthetic_machine();
        machine.state.ram[super::OPER_MODE as usize] = 1;
        machine.state.ram[super::OPER_MODE_TASK as usize] = 3;
        machine.state.ram[super::WORLD_NUMBER as usize] = 35;
        machine.state.ram[super::AREA_NUMBER as usize] = 2;
        machine.state.ram[super::AREA_POINTER as usize] = 0x3c;
        let config = SearchConfig {
            candidates: vec![FrameInput::new(0, 0)],
            depth: 1,
            beam_width: 1,
            instruction_limit_per_frame: 50_000,
            legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
            target_score: Some(0),
            baseline_inputs: None,
            exploration_slots: 0,
            frame_driver: FrameDriverConfig::exact_boundary(),
        };
        let waypoint = crate::smb1::Smb1WaypointProfile::ram_area_pointer(
            crate::smb1::Smb1LevelIdentity { world: 35, area: 2 },
            0x3c,
        );
        let result = super::search_ace_with_waypoint(machine, &config, waypoint, |_, evidence| {
            u64::from(evidence.first_smb1_waypoint.is_none())
        })
        .expect("waypoint search completes");
        assert!(result.evidence.smb1_waypoint_hits > 0);
        assert!(result.evidence.first_smb1_waypoint.is_some());
        assert_eq!(result.score, 0);
    }

    #[test]
    fn explicit_target_selection_records_a_manifest_target_hit() {
        let config = SearchConfig {
            candidates: vec![FrameInput::new(0, 0)],
            depth: 1,
            beam_width: 1,
            instruction_limit_per_frame: 50_000,
            legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
            target_score: Some(0),
            baseline_inputs: None,
            exploration_slots: 0,
            frame_driver: FrameDriverConfig::exact_boundary(),
        };
        let result = search_ace_with_targets(
            synthetic_machine(),
            &config,
            &[0x0000],
            ace_search_objective,
        )
        .expect("target-directed search completes");
        assert!(result.evidence.candidate_target_hits > 0);
        assert_eq!(
            result
                .evidence
                .first_candidate_target
                .expect("target hit is retained")
                .target_pc,
            0x0000
        );
    }

    #[test]
    fn the_default_search_rejects_contradictory_directions_before_execution() {
        let config = SearchConfig {
            candidates: vec![FrameInput::new(
                ControllerButton::LEFT | ControllerButton::RIGHT,
                0,
            )],
            depth: 1,
            beam_width: 1,
            instruction_limit_per_frame: 50_000,
            legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
            target_score: None,
            baseline_inputs: None,
            exploration_slots: 0,
            frame_driver: FrameDriverConfig::exact_boundary(),
        };
        let error = search_ace(synthetic_machine(), &config, ace_search_objective)
            .expect_err("illegal input must be rejected");
        assert!(error.to_string().contains("illegal controller input"));
    }

    #[test]
    fn clean_evidence_is_conservative() {
        let evidence = AceSearchEvidence::default();
        assert_eq!(evidence.discovery_status(), "not_found_in_bounded_search");
        assert_eq!(
            ace_search_objective(&synthetic_machine(), &evidence),
            100_000
        );
    }

    #[test]
    fn jump_engine_target_proximity_is_retained_as_non_ace_evidence() {
        let mut machine = synthetic_machine();
        machine.last_accesses = vec![
            BusAccess {
                address: 0x8001,
                value: 0x06,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0x8002,
                value: 0x00,
                kind: BusAccessKind::Read,
            },
        ];
        let mut evidence = AceSearchEvidence::default();
        let dispatch = super::StackTableDispatchEvent {
            input_frame: Some(0),
            instruction_index: 1,
            cpu_cycles: 5,
            frame: 0,
            scanline: 0,
            dot: 0,
            smb1_context: nes_debugger::StackTableDispatchContext::default(),
            call_address: 0xAEDF,
            helper_address: 0x8E04,
            table_address: 0xAEE2,
            selector_a: 3,
            table_index: 3,
            target_pc: 0xAEEA,
            target_region: super::CpuAddressRegion::CartridgePrg,
            target_kind: nes_debugger::StackTableTargetKind::StaticPrg,
            static_target: Some(0xAEEA),
            raw_target: Some(0xAEEA),
            selector_origin: StackTableSelectorOrigin::default(),
        };
        let target_specs = [AceSearchTargetSpec {
            raw_target: 0x53AE,
            call_address: Some(0xAEDF),
            table_address: Some(0xAEE2),
            table_index: Some(4),
        }];
        evidence.observe_instruction_for_targets(
            &machine,
            CpuStep {
                pc_before: 0x8000,
                opcode: 0x6C,
                info: decode_opcode(0x6C),
                cycles: 5,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0xAEEA,
            },
            0,
            &[0x53AE],
            &target_specs,
            Some((dispatch, StackTableSelectorOrigin::default())),
        );
        assert_eq!(evidence.candidate_target_hits, 0);
        assert_eq!(evidence.nearest_jump_engine_selector_distance, Some(1));
        assert_eq!(
            evidence
                .nearest_jump_engine_dispatch
                .expect("selector margin is retained")
                .target_address,
            0x53AE
        );
        assert_eq!(evidence.discovery_status(), "not_found_in_bounded_search");
        assert_eq!(ace_search_objective(&machine, &evidence), 64_001);
        let serialized = serde_json::to_value(evidence).expect("ACE evidence serializes");
        assert_eq!(
            serialized["nearest_jump_engine_selector_distance"],
            serde_json::json!(1)
        );
        assert_eq!(
            serialized["nearest_jump_engine_dispatch"]["call_address"],
            serde_json::json!(0xAEDF)
        );
        assert_eq!(
            serialized["nearest_jump_engine_dispatch"]["smb1_context"]["world_number"],
            serde_json::json!(0)
        );
    }

    #[test]
    fn exact_candidate_dispatch_is_stronger_than_selector_proximity() {
        let machine = synthetic_machine();
        let dispatch = super::StackTableDispatchEvent {
            input_frame: Some(0),
            instruction_index: 1,
            cpu_cycles: 5,
            frame: 0,
            scanline: 0,
            dot: 0,
            smb1_context: nes_debugger::StackTableDispatchContext::default(),
            call_address: 0xAEDF,
            helper_address: 0x8E04,
            table_address: 0xAEE2,
            selector_a: 3,
            table_index: 3,
            target_pc: 0xAEEA,
            target_region: super::CpuAddressRegion::CartridgePrg,
            target_kind: nes_debugger::StackTableTargetKind::StaticPrg,
            static_target: Some(0xAEEA),
            raw_target: Some(0xAEEA),
            selector_origin: StackTableSelectorOrigin::default(),
        };
        let target_specs = [AceSearchTargetSpec {
            raw_target: 0x53AE,
            call_address: Some(0xAEDF),
            table_address: Some(0xAEE2),
            table_index: Some(4),
        }];
        let mut exact_dispatch = dispatch;
        exact_dispatch.selector_a = 4;
        exact_dispatch.table_index = 4;
        exact_dispatch.target_pc = 0x53AE;
        exact_dispatch.static_target = Some(0x53AE);
        exact_dispatch.raw_target = Some(0x53AE);
        let mut exact_evidence = AceSearchEvidence::default();
        exact_evidence.observe_instruction_for_targets(
            &machine,
            CpuStep {
                pc_before: 0x8000,
                opcode: 0x6C,
                info: decode_opcode(0x6C),
                cycles: 5,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x53AE,
            },
            0,
            &[0x53AE],
            &target_specs,
            Some((exact_dispatch, StackTableSelectorOrigin::default())),
        );
        assert_eq!(exact_evidence.candidate_dispatch_hits, 1);
        assert_eq!(
            exact_evidence
                .first_candidate_dispatch
                .expect("exact dispatch attribution is retained")
                .selector_distance,
            0
        );
        assert_eq!(ace_search_objective(&machine, &exact_evidence), 499);
    }

    #[test]
    fn jump_engine_observer_keeps_dispatch_across_input_frames() {
        let mut machine = synthetic_jump_engine_machine();
        machine.state.cpu.a = 3;
        let mut observer = super::StackTableDispatchObserver::new(&machine);
        let call = CpuStep {
            pc_before: 0xAEDF,
            opcode: 0x20,
            info: decode_opcode(0x20),
            cycles: 6,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8E04,
        };
        machine.state.cpu.pc = call.pc_after;
        assert!(observer.observe(&machine, call, 10, Some(0)).is_none());
        machine.state.ram[0x0004] = 0xE1;
        machine.state.ram[0x0005] = 0xAE;
        machine.state.ram[0x0006] = 0xEA;
        machine.state.ram[0x0007] = 0xAE;
        let terminal = CpuStep {
            pc_before: 0x8E16,
            opcode: 0x6C,
            info: decode_opcode(0x6C),
            cycles: 5,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEEA,
        };
        machine.state.cpu.pc = terminal.pc_after;
        let event = observer
            .observe(&machine, terminal, 11, Some(1))
            .expect("helper state must survive the frame handoff");
        assert_eq!(event.call_address, 0xAEDF);
        assert_eq!(event.table_address, 0xAEE2);
        assert_eq!(event.table_index, 3);
        assert_eq!(event.target_pc, 0xAEEA);
        assert_eq!(event.input_frame, Some(1));
    }

    #[test]
    fn fast_jump_engine_observer_matches_full_dispatch_identity() {
        let mut full_machine = synthetic_jump_engine_machine();
        let mut fast_machine = full_machine.clone();
        full_machine.state.cpu.a = 3;
        fast_machine.state.cpu.a = 3;
        let mut full_observer = super::StackTableDispatchObserver::new(&full_machine);
        let mut fast_observer = super::StackTableDispatchObserver::new(&fast_machine);
        let call = CpuStep {
            pc_before: 0xAEDF,
            opcode: 0x20,
            info: decode_opcode(0x20),
            cycles: 6,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8E04,
        };
        full_machine.state.cpu.pc = call.pc_after;
        fast_machine.state.cpu.pc = call.pc_after;
        assert!(full_observer
            .observe(&full_machine, call, 6, Some(0))
            .is_none());
        assert!(fast_observer
            .observe_without_lineage(&fast_machine, call, 6, Some(0))
            .is_none());

        for machine in [&mut full_machine, &mut fast_machine] {
            machine.state.ram[0x0004] = 0xE1;
            machine.state.ram[0x0005] = 0xAE;
            machine.state.ram[0x0006] = 0xEA;
            machine.state.ram[0x0007] = 0xAE;
            machine.state.cpu.pc = 0xAEEA;
        }
        let terminal = CpuStep {
            pc_before: 0x8E16,
            opcode: 0x6C,
            info: decode_opcode(0x6C),
            cycles: 5,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEEA,
        };
        let mut full_event = full_observer
            .observe(&full_machine, terminal, 7, Some(0))
            .expect("full observer recognizes the helper terminal");
        let fast_event = fast_observer
            .observe_without_lineage(&fast_machine, terminal, 7, Some(0))
            .expect("fast observer recognizes the helper terminal");
        assert_eq!(
            fast_event.selector_origin,
            StackTableSelectorOrigin::default()
        );
        full_event.selector_origin = StackTableSelectorOrigin::default();
        assert_eq!(full_event, fast_event);
    }

    #[test]
    fn jump_engine_observer_retains_selector_origin_and_immediate_mask() {
        let mut machine = synthetic_jump_engine_machine();
        machine.state.cpu.a = 0xFF;
        machine.last_accesses = vec![BusAccess {
            address: 0x8001,
            value: 0x03,
            kind: BusAccessKind::Read,
        }];
        let mut observer = super::StackTableDispatchObserver::new(&machine);
        machine.state.cpu.a = 0x03;
        let mask_step = CpuStep {
            pc_before: 0x8000,
            opcode: 0x29,
            info: decode_opcode(0x29),
            cycles: 2,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8002,
        };
        machine.state.cpu.pc = mask_step.pc_after;
        assert!(observer.observe(&machine, mask_step, 1, Some(0)).is_none());

        machine.state.ram[0x0004] = 0xE1;
        machine.state.ram[0x0005] = 0xAE;
        machine.state.ram[0x0006] = 0xEA;
        machine.state.ram[0x0007] = 0xAE;
        let call = CpuStep {
            pc_before: 0xAEDF,
            opcode: 0x20,
            info: decode_opcode(0x20),
            cycles: 6,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8E04,
        };
        machine.state.cpu.pc = call.pc_after;
        assert!(observer.observe(&machine, call, 2, Some(0)).is_none());
        let terminal = CpuStep {
            pc_before: 0x8E16,
            opcode: 0x6C,
            info: decode_opcode(0x6C),
            cycles: 5,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEEA,
        };
        machine.state.cpu.pc = terminal.pc_after;
        let (_event, origin) = observer
            .observe_with_origin(&machine, terminal, 3, Some(0))
            .expect("selector origin accompanies the completed dispatch");
        assert_eq!(
            origin.source_kind,
            nes_debugger::StackTableSelectorSourceKind::MaskedBitwise
        );
        assert_eq!(origin.source_pc, Some(0x8000));
        assert_eq!(origin.source_opcode, Some(0x29));
        assert_eq!(origin.source_address, None);
        assert_eq!(origin.source_value, Some(0xFF));
        assert_eq!(origin.mask, Some(0x03));
    }

    #[test]
    fn jump_engine_observer_resolves_direct_load_source_address() {
        let mut machine = synthetic_jump_engine_machine();
        machine.state.cpu.a = 3;
        machine.last_accesses = vec![
            BusAccess {
                address: 0xAEDD,
                value: 0x72,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0xAEDE,
                value: 0x07,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0x0772,
                value: 3,
                kind: BusAccessKind::Read,
            },
        ];
        let mut observer = super::StackTableDispatchObserver::new(&machine);
        let load = CpuStep {
            pc_before: 0xAEDC,
            opcode: 0xAD,
            info: decode_opcode(0xAD),
            cycles: 4,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEDF,
        };
        machine.state.cpu.pc = load.pc_after;
        assert!(observer.observe(&machine, load, 1, Some(0)).is_none());

        machine.state.ram[0x0004] = 0xE1;
        machine.state.ram[0x0005] = 0xAE;
        machine.state.ram[0x0006] = 0xEA;
        machine.state.ram[0x0007] = 0xAE;
        let call = CpuStep {
            pc_before: 0xAEDF,
            opcode: 0x20,
            info: decode_opcode(0x20),
            cycles: 6,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8E04,
        };
        machine.state.cpu.pc = call.pc_after;
        assert!(observer.observe(&machine, call, 2, Some(0)).is_none());
        let terminal = CpuStep {
            pc_before: 0x8E16,
            opcode: 0x6C,
            info: decode_opcode(0x6C),
            cycles: 5,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEEA,
        };
        machine.state.cpu.pc = terminal.pc_after;
        let (_event, origin) = observer
            .observe_with_origin(&machine, terminal, 3, Some(0))
            .expect("direct-load provenance accompanies the dispatch");
        assert_eq!(
            origin.source_kind,
            nes_debugger::StackTableSelectorSourceKind::DirectLoad
        );
        assert_eq!(origin.source_pc, Some(0xAEDC));
        assert_eq!(origin.source_address, Some(0x0772));
        assert_eq!(origin.source_value, Some(3));
        assert_eq!(origin.mask, None);
        assert_eq!(origin.source_instruction_index, Some(1));
        assert_eq!(origin.source_input_frame, Some(0));
        assert_eq!(origin.source_ppu_frame, Some(machine.state.ppu.frame));
        assert_eq!(origin.source_scanline, Some(machine.state.ppu.scanline));
        assert_eq!(origin.source_dot, Some(machine.state.ppu.dot));
        assert_eq!(
            origin.controller_lineage,
            nes_debugger::StackTableControllerLineage::Unverified
        );
    }

    #[test]
    fn jump_engine_observer_tracks_legal_joypad_lineage_into_selector_state() {
        let mut machine = synthetic_jump_engine_machine();
        let mut observer = super::StackTableDispatchObserver::new(&machine);

        assert!(observe_manual_step(
            &mut machine,
            &mut observer,
            ManualStep::new(
                1,
                0x8000,
                0xAD,
                0x8003,
                0x04,
                vec![
                    bus_access(0x8001, 0x16, BusAccessKind::Read),
                    bus_access(0x8002, 0x40, BusAccessKind::Read),
                    bus_access(0x4016, 0x04, BusAccessKind::Read),
                ]
            ),
        )
        .is_none());
        assert!(observe_manual_step(
            &mut machine,
            &mut observer,
            ManualStep::new(
                2,
                0x8003,
                0x8D,
                0x8006,
                0x04,
                vec![
                    bus_access(0x8004, 0xFC, BusAccessKind::Read),
                    bus_access(0x8005, 0x06, BusAccessKind::Read),
                    bus_access(0x06FC, 0x04, BusAccessKind::Write),
                ]
            ),
        )
        .is_none());
        assert!(observe_manual_step(
            &mut machine,
            &mut observer,
            ManualStep::new(
                3,
                0x8006,
                0xAD,
                0x8009,
                0x04,
                vec![
                    bus_access(0x8007, 0xFC, BusAccessKind::Read),
                    bus_access(0x8008, 0x06, BusAccessKind::Read),
                    bus_access(0x06FC, 0x04, BusAccessKind::Read),
                ]
            ),
        )
        .is_none());
        assert!(observe_manual_step(
            &mut machine,
            &mut observer,
            ManualStep::new(
                4,
                0x8009,
                0x8D,
                0x800C,
                0x04,
                vec![
                    bus_access(0x800A, 0x72, BusAccessKind::Read),
                    bus_access(0x800B, 0x07, BusAccessKind::Read),
                    bus_access(0x0772, 0x04, BusAccessKind::Write),
                ]
            ),
        )
        .is_none());
        assert!(observe_manual_step(
            &mut machine,
            &mut observer,
            ManualStep::new(
                5,
                0x800C,
                0xAD,
                0x800F,
                0x04,
                vec![
                    bus_access(0x800D, 0x72, BusAccessKind::Read),
                    bus_access(0x800E, 0x07, BusAccessKind::Read),
                    bus_access(0x0772, 0x04, BusAccessKind::Read),
                ]
            ),
        )
        .is_none());

        let origin = complete_manual_dispatch(&mut machine, &mut observer);
        assert_eq!(
            origin.controller_lineage,
            nes_debugger::StackTableControllerLineage::BufferedControllerState
        );
    }

    #[test]
    fn jump_engine_observer_invalidates_selector_origin_across_interrupt() {
        let mut machine = synthetic_jump_engine_machine();
        machine.state.cpu.a = 3;
        machine.last_accesses = vec![
            BusAccess {
                address: 0xAEDD,
                value: 0x72,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0xAEDE,
                value: 0x07,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0x0772,
                value: 3,
                kind: BusAccessKind::Read,
            },
        ];
        let mut observer = super::StackTableDispatchObserver::new(&machine);
        let load = CpuStep {
            pc_before: 0xAEDC,
            opcode: 0xAD,
            info: decode_opcode(0xAD),
            cycles: 4,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEDF,
        };
        machine.state.cpu.pc = 0x9000;
        assert!(observer.observe(&machine, load, 1, Some(0)).is_none());

        machine.state.cpu.a = 0xAA;
        let handler_pull = CpuStep {
            pc_before: 0x9000,
            opcode: 0x68,
            info: decode_opcode(0x68),
            cycles: 4,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x9001,
        };
        machine.state.cpu.pc = handler_pull.pc_after;
        assert!(observer
            .observe(&machine, handler_pull, 2, Some(0))
            .is_none());

        let return_from_interrupt = CpuStep {
            pc_before: 0x9001,
            opcode: 0x40,
            info: decode_opcode(0x40),
            cycles: 6,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEDF,
        };
        machine.state.cpu.pc = return_from_interrupt.pc_after;
        assert!(observer
            .observe(&machine, return_from_interrupt, 3, Some(0))
            .is_none());

        machine.state.ram[0x0004] = 0xE1;
        machine.state.ram[0x0005] = 0xAE;
        machine.state.ram[0x0006] = 0xEA;
        machine.state.ram[0x0007] = 0xAE;
        let call = CpuStep {
            pc_before: 0xAEDF,
            opcode: 0x20,
            info: decode_opcode(0x20),
            cycles: 6,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8E04,
        };
        machine.state.cpu.pc = call.pc_after;
        assert!(observer.observe(&machine, call, 4, Some(0)).is_none());
        let terminal = CpuStep {
            pc_before: 0x8E16,
            opcode: 0x6C,
            info: decode_opcode(0x6C),
            cycles: 5,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEEA,
        };
        machine.state.cpu.pc = terminal.pc_after;
        let (_event, origin) = observer
            .observe_with_origin(&machine, terminal, 5, Some(0))
            .expect("dispatch remains observable after the interrupt");
        assert_eq!(
            origin.source_kind,
            nes_debugger::StackTableSelectorSourceKind::Unknown
        );
        assert_eq!(origin.source_pc, None);
        assert_eq!(origin.source_address, None);
        assert_eq!(origin.source_value, None);
    }

    #[test]
    fn jump_engine_observer_reports_transfer_source_value() {
        let mut machine = synthetic_jump_engine_machine();
        machine.state.cpu.x = 4;
        machine.state.cpu.a = 4;
        let mut observer = super::StackTableDispatchObserver::new(&machine);
        let transfer = CpuStep {
            pc_before: 0x8000,
            opcode: 0x8A,
            info: decode_opcode(0x8A),
            cycles: 2,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8001,
        };
        machine.state.cpu.pc = transfer.pc_after;
        assert!(observer.observe(&machine, transfer, 1, Some(0)).is_none());

        machine.state.ram[0x0004] = 0xE1;
        machine.state.ram[0x0005] = 0xAE;
        machine.state.ram[0x0006] = 0xEA;
        machine.state.ram[0x0007] = 0xAE;
        let call = CpuStep {
            pc_before: 0xAEDF,
            opcode: 0x20,
            info: decode_opcode(0x20),
            cycles: 6,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8E04,
        };
        machine.state.cpu.pc = call.pc_after;
        assert!(observer.observe(&machine, call, 2, Some(0)).is_none());
        let terminal = CpuStep {
            pc_before: 0x8E16,
            opcode: 0x6C,
            info: decode_opcode(0x6C),
            cycles: 5,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0xAEEA,
        };
        machine.state.cpu.pc = terminal.pc_after;
        let (_event, origin) = observer
            .observe_with_origin(&machine, terminal, 3, Some(0))
            .expect("transfer provenance accompanies the dispatch");
        assert_eq!(
            origin.source_kind,
            nes_debugger::StackTableSelectorSourceKind::Transfer
        );
        assert_eq!(origin.source_value, Some(4));
    }

    #[test]
    fn pc_escape_score_band_stays_worse_than_target_hit_band() {
        let machine = synthetic_machine();
        let event = make_event(
            &machine,
            CpuStep {
                pc_before: 0x8000,
                opcode: 0xEA,
                info: decode_opcode(0xEA),
                cycles: 2,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x0000,
            },
            0,
        );
        let target_hit = AceSearchEvidence {
            first_candidate_target: Some(event),
            candidate_target_hits: 1,
            ..AceSearchEvidence::default()
        };
        let pc_escape = AceSearchEvidence {
            first_pc_escape: Some(event),
            non_prg_transfers: 100_000,
            ..AceSearchEvidence::default()
        };
        assert!(
            ace_search_objective(&machine, &target_hit)
                < ace_search_objective(&machine, &pc_escape)
        );
        assert_eq!(ace_search_objective(&machine, &target_hit), 999);
        assert_eq!(ace_search_objective(&machine, &pc_escape), 2_000);
    }

    #[test]
    fn event_keeps_semantic_target_separate_from_boundary_pc() {
        let mut machine = synthetic_machine();
        machine.state.cpu.pc = 0x9000;
        let event = make_event(
            &machine,
            CpuStep {
                pc_before: 0x8000,
                opcode: 0xEA,
                info: decode_opcode(0xEA),
                cycles: 2,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x0000,
            },
            0,
        );
        assert_eq!(event.target_pc, 0x0000);
        assert_eq!(event.boundary_pc, 0x9000);
    }

    #[test]
    fn exploratory_slot_retains_distinct_equal_score_state() {
        for (address, value) in [
            (super::OPER_MODE, 2),
            (super::OPER_MODE_TASK, 4),
            (super::LEVEL_NUMBER, 1),
            (super::AREA_TYPE, 1),
        ] {
            let mut first_machine = synthetic_machine();
            first_machine.state.ram[usize::from(address & 0x07FF)] = 0;
            let mut second_machine = synthetic_machine();
            second_machine.state.ram[usize::from(address & 0x07FF)] = value;
            let first_observer = super::StackTableDispatchObserver::new(&first_machine);
            let second_observer = super::StackTableDispatchObserver::new(&second_machine);
            let config = SearchConfig {
                beam_width: 2,
                exploration_slots: 1,
                ..SearchConfig::default()
            };
            let mut stats = crate::SearchStats::default();
            let retained = prune_frontier(
                vec![
                    AceSearchNode {
                        machine: first_machine,
                        stack_table_observer: first_observer,
                        inputs: Vec::new(),
                        score: 100_000,
                        evidence: AceSearchEvidence::default(),
                    },
                    AceSearchNode {
                        machine: second_machine,
                        stack_table_observer: second_observer,
                        inputs: Vec::new(),
                        score: 100_000,
                        evidence: AceSearchEvidence::default(),
                    },
                ],
                &config,
                0,
                &mut stats,
            );
            assert_eq!(retained.len(), 2, "dispatch address {address:#06X}");
            assert_eq!(
                stats.exploration_retained, 1,
                "dispatch address {address:#06X}"
            );
        }
    }

    #[test]
    fn indirect_pointer_reads_wrap_the_cpu_address_space() {
        let mut machine = synthetic_machine();
        machine.last_accesses = vec![
            BusAccess {
                address: 0x0000,
                value: 0x34,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0x0001,
                value: 0x12,
                kind: BusAccessKind::Read,
            },
        ];
        let event = make_event(
            &machine,
            CpuStep {
                pc_before: 0xFFFF,
                opcode: 0x6C,
                info: decode_opcode(0x6C),
                cycles: 5,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x1234,
            },
            0,
        );
        assert_eq!(event.indirect_pointer, Some(0x1234));
    }

    #[test]
    fn candidate_write_surface_includes_all_mirrors_of_ram_target() {
        assert!(super::is_candidate_write(0x0006));
        assert!(super::is_candidate_write(0x0806));
        assert!(super::is_candidate_write(0x1007));
        assert!(super::is_candidate_write(0x180A));
        assert!(super::is_candidate_write(0x0181));
        assert!(super::is_candidate_write(0x0981));
        assert!(super::is_candidate_write(0x1181));
        assert!(super::is_candidate_write(0x1981));
        assert!(!super::is_candidate_write(0x2181));
        assert!(!super::is_candidate_write(0x0180));
    }

    #[test]
    fn oper_mode_task_write_surface_includes_all_ram_mirrors() {
        assert!(super::is_oper_mode_task_write(0x0772));
        assert!(super::is_oper_mode_task_write(0x0F72));
        assert!(super::is_oper_mode_task_write(0x1772));
        assert!(super::is_oper_mode_task_write(0x1F72));
        assert!(!super::is_oper_mode_task_write(0x0771));
        assert!(!super::is_oper_mode_task_write(0x0172));
        assert!(!super::is_oper_mode_task_write(0x2172));
    }

    #[test]
    fn oper_mode_task_write_evidence_keeps_bus_and_value_transition_details() {
        let mut machine = synthetic_machine();
        machine.state.cpu.instructions = 42;
        machine.state.cpu.cycles = 99;
        machine.state.cpu.pc = 0x8123;
        machine.state.ppu.frame = 7;
        machine.state.ppu.scanline = 8;
        machine.state.ppu.dot = 9;
        machine.last_accesses = vec![
            BusAccess {
                address: 0x0F72,
                value: 3,
                kind: BusAccessKind::Write,
            },
            BusAccess {
                address: 0x1772,
                value: 4,
                kind: BusAccessKind::Write,
            },
        ];
        let mut evidence = AceSearchEvidence {
            oper_mode_task_initial_value: Some(3),
            ..AceSearchEvidence::default()
        };
        evidence.observe_instruction_for_targets(
            &machine,
            CpuStep {
                pc_before: 0x8000,
                opcode: 0xEA,
                info: decode_opcode(0xEA),
                cycles: 2,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x8001,
            },
            5,
            &[],
            &[],
            None,
        );

        assert_eq!(evidence.oper_mode_task_write_count, 2);
        assert_eq!(evidence.oper_mode_task_out_of_table_write_count, 1);
        assert_eq!(evidence.oper_mode_task_value_change_count, 1);
        assert_eq!(
            evidence.oper_mode_task_write_status(),
            "out_of_table_write_observed"
        );
        let first = evidence
            .first_oper_mode_task_write
            .expect("first mode-task write is retained");
        assert_eq!(first.address, 0x0F72);
        assert_eq!(first.value, 3);
        assert_eq!(first.previous_value, Some(3));
        assert!(!first.value_changed);
        assert_eq!(first.replacement_frame, 5);
        assert_eq!(first.instruction_index, 42);
        assert_eq!(first.cpu_cycles, 99);
        assert_eq!(first.ppu_frame, 7);
        assert_eq!(first.scanline, 8);
        assert_eq!(first.dot, 9);
        assert_eq!(first.source_pc, 0x8000);
        assert_eq!(first.target_pc, 0x8001);
        assert_eq!(first.boundary_pc, 0x8123);
        let last = evidence
            .last_oper_mode_task_write
            .expect("last mode-task write is retained");
        assert_eq!(last.address, 0x1772);
        assert_eq!(last.value, 4);
        assert_eq!(last.previous_value, Some(3));
        assert!(last.value_changed);

        let serialized = serde_json::to_value(evidence).expect("ACE write evidence serializes");
        assert_eq!(
            serialized["oper_mode_task_write_count"],
            serde_json::json!(2)
        );
        assert_eq!(
            serialized["first_oper_mode_task_write"]["address"],
            serde_json::json!(0x0F72)
        );
        assert_eq!(
            serialized["last_oper_mode_task_write"]["value_changed"],
            serde_json::json!(true)
        );
    }

    #[test]
    fn search_records_mode_task_initial_and_final_values_without_steering() {
        let machine = synthetic_machine();
        let initial = machine.peek_cpu(super::OPER_MODE_TASK);
        let config = SearchConfig {
            candidates: vec![FrameInput::new(0, 0)],
            depth: 1,
            beam_width: 1,
            instruction_limit_per_frame: 50_000,
            legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
            target_score: None,
            baseline_inputs: None,
            exploration_slots: 0,
            frame_driver: FrameDriverConfig::exact_boundary(),
        };
        let result = search_ace(machine, &config, ace_search_objective)
            .expect("mode-task state search completes");
        assert_eq!(result.evidence.oper_mode_task_initial_value, Some(initial));
        assert_eq!(result.evidence.oper_mode_task_final_value, Some(initial));
        assert_eq!(result.evidence.oper_mode_task_write_count, 0);
        assert_eq!(result.evidence.oper_mode_task_value_change_count, 0);
        assert_eq!(
            result.evidence.oper_mode_task_write_status(),
            "no_write_observed"
        );
    }
}
