//! Versioned, bounded ACE research reports for cartridge and FDS fixtures.

use std::collections::BTreeMap;

use nes_cartridge::{Cartridge, FdsImage};
use nes_core::{
    BusAccessKind, FdsAddressRegion, FdsEntryState, FdsMachine, NesMachine, NromAceSeed,
};
use nes_debugger::{
    trace_execution_surface, trace_fds_execution_surface, ControlFlowTransferEvent,
    ControlFlowTransferReport, CpuAddressRegion, ExecutionSurfaceBusEvent, ExecutionSurfaceReport,
    FdsExecutionSurfaceReport, StackTableDispatchEvent, StackTableDispatchFetchEvent,
    StackTableDispatchFollowupEvent, StackTableDispatchHistogramEntry,
    StackTableDispatchLevelHistogramEntry, StackTableDispatchReport,
    StackTableDispatchSiteHistogramEntry,
};
use nes_disasm::scan_stack_table_dispatches;
use serde::Serialize;

/// One explicit comparison row for the non-FDS translation path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsToNromTranslationRow {
    /// Stable exploit-stage identifier.
    pub stage: &'static str,
    /// FDS-specific invariant or mechanism.
    pub fds_invariant: &'static str,
    /// Non-FDS candidate that can be investigated.
    pub nrom_candidate: &'static str,
    /// Current evidence status; this is not a claim that the route works.
    pub status: &'static str,
    /// Evidence required before promoting the candidate.
    pub evidence_required: &'static str,
}

/// Return the deliberately narrow FDS-to-cartridge comparison matrix.
///
/// The rows compare invariants and required evidence. They do not pretend
/// that FDS writable PRG-RAM or BIOS behavior has a generic NROM equivalent.
#[must_use]
pub fn fds_to_nrom_translation_matrix() -> Vec<FdsToNromTranslationRow> {
    vec![
        FdsToNromTranslationRow {
            stage: "payload_in_writable_program_ram",
            fds_invariant: "CPU fetches bytes from writable FDS PRG-RAM at $6000-$DFFF",
            nrom_candidate: "explicit internal-RAM seed at $0000-$07FF",
            status: "comparison_only",
            evidence_required:
                "seeded trace plus separate clean-reset trace; no cartridge PRG mutation",
        },
        FdsToNromTranslationRow {
            stage: "bios_loader_handoff",
            fds_invariant: "FDS BIOS at $E000-$FFFF can hand off to disk-loaded code",
            nrom_candidate: "immutable NROM reset/vector entry in $8000-$FFFF",
            status: "fds_only",
            evidence_required:
                "authorized target BIOS/game boot trace before any portability claim",
        },
        FdsToNromTranslationRow {
            stage: "stale_ram_or_open_bus_dispatch",
            fds_invariant: "bus-visible state selects a later instruction/control-flow path",
            nrom_candidate:
                "explicit CPU-RAM/open-bus seed around the published cartridge-swap path",
            status: "comparison_only",
            evidence_required: "raw bus trace, seeded bytes, and exact source/target PC sequence",
        },
        FdsToNromTranslationRow {
            stage: "ppu_oam_alignment",
            fds_invariant: "PPU/OAM read observes a precise frame/scanline/dot and OAM byte",
            nrom_candidate:
                "same PPU register and timing invariant in the own-core cartridge machine",
            status: "translatable_invariant",
            evidence_required: "independent cycle-level probe on both machine variants",
        },
        FdsToNromTranslationRow {
            stage: "writable_code_self_modification",
            fds_invariant: "loaded program bytes can be rewritten and fetched from PRG-RAM",
            nrom_candidate: "none under clean-reset NROM; investigate only RAM/open-bus routes",
            status: "fds_only",
            evidence_required: "do not translate without a new NROM mechanism",
        },
        FdsToNromTranslationRow {
            stage: "indirect_control_flow",
            fds_invariant: "JMP/RTS/RTI/table dispatch consumes mutable machine bytes",
            nrom_candidate:
                "same 6502 control-flow shape with addresses relocated into internal RAM",
            status: "requires_new_nrom_discovery",
            evidence_required: "static disassembly plus runtime executed-byte and bus evidence",
        },
    ]
}

/// Stable schema identifier for the target-directed ACE candidate manifest.
pub const ACE_CANDIDATE_MANIFEST_SCHEMA: &str = "nes-ace-candidates";
/// Version of [`AceCandidateManifest`].
pub const ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION: u32 = 2;

/// A source variant used to study a target-side ACE analogy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AceCandidateSource {
    /// Stable source-variant identifier.
    pub source_variant: &'static str,
    /// SHA-256 of the source image, kept separate from the target ROM hash.
    pub source_image_sha256: &'static str,
    /// Primary public technical reference for the source mechanism.
    pub primary_reference: &'static str,
    /// Current status of the source evidence in this repository.
    pub status: &'static str,
    /// Source stages that the target investigation may compare independently.
    pub stages: Vec<&'static str>,
}

/// Immutable shape and identity of the ROM under investigation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AceCandidateTarget {
    /// SHA-256 of the target cartridge file.
    pub rom_sha256: String,
    /// Numeric iNES/NES 2.0 mapper ID.
    pub mapper: u16,
    /// NES 2.0 submapper, or zero for iNES 1.0 images.
    pub submapper: u8,
    /// PRG-ROM byte count declared by the header.
    pub prg_rom_bytes: usize,
    /// CHR-ROM byte count declared by the header.
    pub chr_rom_bytes: usize,
    /// Volatile PRG-RAM byte count declared by the header.
    pub prg_ram_bytes: usize,
    /// Non-volatile PRG-RAM byte count declared by the header.
    pub prg_nvram_bytes: usize,
}

/// One bounded static dispatch site exposed as a search/AI hotspot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AceCandidateStaticDispatch {
    /// Direct caller address whose following bytes form the table.
    pub call_address: u16,
    /// Stack-popped dispatch helper address.
    pub helper_address: u16,
    /// CPU address of the first little-endian table entry.
    pub table_address: u16,
    /// PRG-looking table prefix retained by the conservative scan.
    pub static_targets: Vec<u16>,
    /// Raw table entries retained through the first non-static pointer.
    pub raw_targets: Vec<u16>,
    /// First raw pointer outside the static cartridge-PRG prefix.
    pub first_non_static_target: Option<u16>,
    /// Table index of [`Self::first_non_static_target`].
    pub first_non_static_target_index: Option<usize>,
    /// Physical PRG-ROM byte offset containing the caller for banked mappers.
    pub physical_prg_offset: Option<usize>,
}

/// A target-directed hypothesis. It is a lead, never an ACE result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AceCandidate {
    /// Stable ID derived from mapper, physical caller, table index, and target.
    pub candidate_id: String,
    /// Source variants that motivate this target-side analogy.
    pub source_variants: Vec<&'static str>,
    /// Source stages to compare without claiming a direct port.
    pub source_stages: Vec<&'static str>,
    /// Target mapper under investigation.
    pub target_mapper: u16,
    /// Static dispatch caller/helper/table addresses.
    /// Direct caller address.
    pub call_address: u16,
    /// Stack-popped helper address.
    pub helper_address: u16,
    /// Pointer-table base address.
    pub table_address: u16,
    /// Physical PRG-ROM byte offset containing the caller for banked mappers.
    pub physical_prg_offset: Option<usize>,
    /// Pointer-table index and raw pointer value.
    pub table_index: usize,
    /// Raw pointer selected by this candidate.
    pub raw_target: u16,
    /// Target CPU region after mapper/header-aware classification.
    pub target_region: &'static str,
    /// Coarse target kind for AI/search routing.
    pub target_kind: &'static str,
    /// Current bounded-search status.
    pub status: &'static str,
    /// Proof obligations before a candidate can be promoted.
    pub evidence_required: &'static str,
    /// Explicit promotion boundary for static-only evidence.
    pub promotion_verdict: &'static str,
}

/// Counts and conservative status summary for a candidate manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AceCandidateSummary {
    /// Number of static stack-table sites scanned.
    pub static_dispatch_site_count: usize,
    /// Number of first-non-static-pointer candidates emitted.
    pub candidate_count: usize,
    /// Candidate counts grouped by status.
    pub candidates_by_status: BTreeMap<&'static str, usize>,
}

/// JSON contract consumed by search/AI tooling to choose the next ACE probes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AceCandidateManifest {
    /// Stable report family.
    pub schema: &'static str,
    /// Schema version for downstream consumers.
    pub schema_version: u32,
    /// Target identity and header shape.
    pub target: AceCandidateTarget,
    /// FDS source variants retained as comparative research context.
    pub sources: Vec<AceCandidateSource>,
    /// Explicit invariant-by-invariant translation comparison.
    pub translation_matrix: Vec<FdsToNromTranslationRow>,
    /// All static dispatch sites, including sites without a candidate.
    pub static_dispatch_sites: Vec<AceCandidateStaticDispatch>,
    /// Target-directed first non-static pointer hypotheses.
    pub candidates: Vec<AceCandidate>,
    /// Bounded counts for capacity planning.
    pub summary: AceCandidateSummary,
    /// Scope of the report; static analysis is not replay evidence.
    pub applicability: &'static str,
    /// Global promotion gate.
    pub promotion: &'static str,
}

const SMB1_FDS_SOURCE_SHA256: &str =
    "56ba4c39fd7f9628bffac4c6ee0d5364f86de36d27c904ffc70f0abc97ae0d3a";
const SMB2J_FDS_SOURCE_SHA256: &str =
    "3200fa7325ff110e03518689245116707952aa8222bc283f94c4e774f4fcadbc";

fn ace_candidate_sources() -> Vec<AceCandidateSource> {
    vec![
        AceCandidateSource {
            source_variant: "smb1_fds",
            source_image_sha256: SMB1_FDS_SOURCE_SHA256,
            primary_reference: "https://tasvideos.org/10297S",
            status: "source_mechanism_reference_only",
            stages: vec![
                "ppu_oam_alignment",
                "writable_code_mutation",
                "controller_payload_loader",
                "game_end_state",
            ],
        },
        AceCandidateSource {
            source_variant: "smb2j_fds",
            source_image_sha256: SMB2J_FDS_SOURCE_SHA256,
            primary_reference: "https://tasvideos.org/10211S",
            status: "source_mechanism_reference_only",
            stages: vec![
                "entity_slot_overflow",
                "out_of_range_dispatch",
                "controller_fireball_payload",
                "game_end_state",
            ],
        },
    ]
}

fn ace_candidate_target_region(cartridge: &Cartridge, address: u16) -> CpuAddressRegion {
    if cartridge.header.mapper == 40 && (0x6000..=0x7FFF).contains(&address) {
        return CpuAddressRegion::CartridgePrg;
    }
    if cartridge.header.mapper == 0
        && (0x6000..=0x7FFF).contains(&address)
        && cartridge.header.prg_ram_size + cartridge.header.prg_nvram_size == 0
    {
        return CpuAddressRegion::Unmapped;
    }
    CpuAddressRegion::from_address(address)
}

fn ace_candidate_target_kind(region: CpuAddressRegion) -> &'static str {
    match region {
        CpuAddressRegion::InternalRam => "internal_ram",
        CpuAddressRegion::PpuRegisters => "ppu_registers_or_io",
        CpuAddressRegion::ApuIo => "apu_io",
        CpuAddressRegion::Unmapped => "unmapped_open_bus",
        CpuAddressRegion::PrgRam => "writable_prg_ram",
        CpuAddressRegion::CartridgePrg => "cartridge_prg",
    }
}

fn ace_candidate_status(mapper: u16) -> &'static str {
    match mapper {
        0 => "requires_new_nrom_discovery",
        1 => "requires_mmc1_mapper_aware_replay",
        40 => "requires_variant_specific_replay",
        _ => "unsupported_mapper",
    }
}

fn ace_candidate_sources_for_mapper(mapper: u16) -> (Vec<&'static str>, Vec<&'static str>) {
    match mapper {
        40 => (
            vec!["smb2j_fds"],
            vec![
                "entity_slot_overflow",
                "out_of_range_dispatch",
                "controller_fireball_payload",
                "game_end_state",
            ],
        ),
        _ => (
            vec!["smb1_fds"],
            vec![
                "ppu_oam_alignment",
                "writable_code_mutation",
                "controller_payload_loader",
                "game_end_state",
            ],
        ),
    }
}

fn ace_candidate_evidence_required(mapper: u16, target_region: CpuAddressRegion) -> &'static str {
    match mapper {
        1 => "MMC1 bank-aware clean-reset replay with legal inputs, selected-bank provenance, repeatable target selection, controlled bytes in the target region, and a separate game-end effect",
        40 => {
            "clean-reset own-core replay with legal inputs, mapper-bank/IRQ provenance, repeatable target selection, target-specific controlled bytes, and a separate game-end effect"
        }
        0 if matches!(target_region, CpuAddressRegion::Unmapped) => {
            "clean-reset own-core replay with legal inputs, repeatable target selection, controlled bytes after the open-bus/IO boundary, and a separate game-end effect"
        }
        0 => {
            "clean-reset own-core replay with legal inputs, repeatable target selection, executed target bytes, controlled payload bytes, and a separate game-end effect"
        }
        _ => "mapper-specific clean-reset replay, legal-input provenance, repeatability, controlled target bytes, and a separate game-end effect",
    }
}

fn ace_candidate_id(
    mapper: u16,
    physical_prg_offset: Option<usize>,
    call_address: u16,
    table_index: usize,
    raw_target: u16,
) -> String {
    let physical_suffix =
        physical_prg_offset.map_or_else(String::new, |offset| format!("-prg-off-{offset:05x}"));
    format!(
        "m{mapper}-dispatch-{call_address:04x}{physical_suffix}-index-{table_index:02x}-target-{raw_target:04x}"
    )
}

/// Build a bounded static candidate manifest for a cartridge.
///
/// The manifest is intentionally a hypothesis generator. It never executes a
/// candidate, never seeds RAM, and never promotes a pointer or PC escape to
/// ACE. Static scanning is limited to the already verified stack-table helper
/// shape used by SMB1/SMB2J-family code.
pub fn build_ace_candidate_manifest(bytes: &[u8]) -> Result<AceCandidateManifest, String> {
    let cartridge = Cartridge::from_bytes(bytes).map_err(|error| error.to_string())?;
    let sites = scan_stack_table_dispatches(&cartridge);
    let mapper = cartridge.header.mapper;
    let status = ace_candidate_status(mapper);
    let (source_variants, source_stages) = ace_candidate_sources_for_mapper(mapper);
    let static_dispatch_sites = sites
        .iter()
        .map(|site| {
            let first_non_static_target_index =
                (site.raw_targets.len() > site.targets.len()).then_some(site.targets.len());
            AceCandidateStaticDispatch {
                call_address: site.call_address,
                helper_address: site.helper_address,
                table_address: site.table_address,
                static_targets: site.targets.clone(),
                raw_targets: site.raw_targets.clone(),
                first_non_static_target: first_non_static_target_index
                    .and_then(|index| site.raw_targets.get(index).copied()),
                first_non_static_target_index,
                physical_prg_offset: site.physical_prg_offset,
            }
        })
        .collect::<Vec<_>>();
    let candidates = sites
        .iter()
        .filter_map(|site| {
            let table_index =
                (site.raw_targets.len() > site.targets.len()).then_some(site.targets.len())?;
            let raw_target = site.raw_targets.get(table_index).copied()?;
            let target_region = ace_candidate_target_region(&cartridge, raw_target);
            Some(AceCandidate {
                candidate_id: ace_candidate_id(
                    mapper,
                    site.physical_prg_offset,
                    site.call_address,
                    table_index,
                    raw_target,
                ),
                source_variants: source_variants.clone(),
                source_stages: source_stages.clone(),
                target_mapper: mapper,
                call_address: site.call_address,
                helper_address: site.helper_address,
                table_address: site.table_address,
                physical_prg_offset: site.physical_prg_offset,
                table_index,
                raw_target,
                target_region: target_region.label(),
                target_kind: ace_candidate_target_kind(target_region),
                status,
                evidence_required: ace_candidate_evidence_required(mapper, target_region),
                promotion_verdict: "fail_closed_static_only",
            })
        })
        .collect::<Vec<_>>();
    let mut candidates_by_status = BTreeMap::new();
    for candidate in &candidates {
        *candidates_by_status.entry(candidate.status).or_insert(0) += 1;
    }
    Ok(AceCandidateManifest {
        schema: ACE_CANDIDATE_MANIFEST_SCHEMA,
        schema_version: ACE_CANDIDATE_MANIFEST_SCHEMA_VERSION,
        target: AceCandidateTarget {
            rom_sha256: Cartridge::compute_sha256(bytes),
            mapper,
            submapper: cartridge.header.submapper,
            prg_rom_bytes: cartridge.header.prg_rom_size,
            chr_rom_bytes: cartridge.header.chr_rom_size,
            prg_ram_bytes: cartridge.header.prg_ram_size,
            prg_nvram_bytes: cartridge.header.prg_nvram_size,
        },
        sources: ace_candidate_sources(),
        translation_matrix: fds_to_nrom_translation_matrix(),
        static_dispatch_sites,
        summary: AceCandidateSummary {
            static_dispatch_site_count: sites.len(),
            candidate_count: candidates.len(),
            candidates_by_status,
        },
        candidates,
        applicability: "static_target_manifest_diagnostic_only",
        promotion: "fail_closed_static_only_no_ace_or_speedrun_promotion",
    })
}

#[derive(Debug, Serialize)]
struct ExecutionEventReport {
    instruction_index: u64,
    cpu_cycles: u64,
    source_pc: u16,
    target_pc: u16,
    source_region: &'static str,
    target_region: &'static str,
    opcode: u8,
    mapper: MapperTraceReport,
}

#[derive(Debug, Serialize)]
struct MapperTraceReport {
    mapper_id: u16,
    prg_bank: Option<u8>,
    irq_enabled: bool,
    irq_pending: bool,
    irq_counter: u16,
}

#[derive(Debug, Serialize)]
struct ExecutionBusAccessReport {
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    address: u16,
    value: u8,
    kind: &'static str,
}

#[derive(Debug, Serialize)]
struct Smb1DispatchContextReport {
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

#[derive(Debug, Serialize)]
struct SelectorOriginReport {
    source_kind: &'static str,
    source_pc: Option<u16>,
    source_opcode: Option<u8>,
    source_address: Option<u16>,
    source_value: Option<u8>,
    mask: Option<u8>,
    controller_lineage: &'static str,
    source_instruction_index: Option<u64>,
    source_input_frame: Option<usize>,
    source_ppu_frame: Option<u64>,
    source_scanline: Option<u16>,
    source_dot: Option<u16>,
}

#[derive(Debug, Serialize)]
struct StackTableDispatchEventReport {
    input_frame: Option<usize>,
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    smb1_context: Smb1DispatchContextReport,
    call_address: u16,
    helper_address: u16,
    table_address: u16,
    selector_a: u8,
    table_index: u8,
    target_pc: u16,
    target_region: &'static str,
    target_kind: &'static str,
    static_target: Option<u16>,
    raw_target: Option<u16>,
    selector_origin: SelectorOriginReport,
}

#[derive(Debug, Serialize)]
struct StackTableDispatchFetchEventReport {
    input_frame: Option<usize>,
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    source_pc: u16,
    target_pc: u16,
    source_region: &'static str,
    target_region: &'static str,
    opcode: u8,
    fetched_dispatch_target: bool,
}

#[derive(Debug, Serialize)]
struct StackTableDispatchFollowupEventReport {
    dispatch: StackTableDispatchEventReport,
    next_fetch: StackTableDispatchFetchEventReport,
}

#[derive(Debug, Serialize)]
struct StackTableDispatchSiteHistogramEntryReport {
    call_address: u16,
    helper_address: u16,
    table_address: u16,
    total_dispatches: u64,
    max_selector_a: u8,
    max_table_index: u8,
    first_event: StackTableDispatchEventReport,
    max_index_event: StackTableDispatchEventReport,
    first_non_static_target: Option<StackTableDispatchEventReport>,
    first_non_static_followup: Option<StackTableDispatchFollowupEventReport>,
}

#[derive(Debug, Serialize)]
struct StackTableDispatchHistogramEntryReport {
    count: u64,
    first_event: StackTableDispatchEventReport,
    last_input_frame: Option<usize>,
    last_instruction_index: u64,
    last_frame: u64,
}

#[derive(Debug, Serialize)]
struct StackTableDispatchLevelHistogramEntryReport {
    world_number: u8,
    level_number: u8,
    area_number: u8,
    area_type: u8,
    total_dispatches: u64,
    static_prg_dispatches: u64,
    prg_outside_static_dispatches: u64,
    non_prg_dispatches: u64,
    writable_dispatches: u64,
    open_bus_dispatches: u64,
    first_event: StackTableDispatchEventReport,
    first_non_static_target: Option<StackTableDispatchEventReport>,
    last_input_frame: Option<usize>,
    last_instruction_index: u64,
    last_frame: u64,
}

#[derive(Debug, Serialize)]
struct StackTableDispatchRuntimeReport {
    total_dispatches: u64,
    static_prg_dispatches: u64,
    prg_outside_static_dispatches: u64,
    non_prg_dispatches: u64,
    writable_dispatches: u64,
    open_bus_dispatches: u64,
    first_non_prg: Option<StackTableDispatchEventReport>,
    first_writable: Option<StackTableDispatchEventReport>,
    first_open_bus: Option<StackTableDispatchEventReport>,
    samples: Vec<StackTableDispatchEventReport>,
    identity_histogram: Vec<StackTableDispatchHistogramEntryReport>,
    identity_histogram_omitted_events: u64,
    level_identity_histogram: Vec<StackTableDispatchLevelHistogramEntryReport>,
    level_identity_histogram_omitted_events: u64,
    post_dispatch_followups: Vec<StackTableDispatchFollowupEventReport>,
    post_dispatch_followups_omitted_events: u64,
    post_dispatch_followups_unobserved: u64,
    site_histogram: Vec<StackTableDispatchSiteHistogramEntryReport>,
    site_histogram_omitted_events: u64,
    exceptional_identity_histogram: Vec<StackTableDispatchHistogramEntryReport>,
    exceptional_identity_histogram_omitted_events: u64,
}

#[derive(Debug, Serialize)]
struct ControlFlowTransferEventReport {
    input_frame: Option<usize>,
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    source_pc: u16,
    target_pc: u16,
    boundary_pc: u16,
    source_region: &'static str,
    target_region: &'static str,
    kind: &'static str,
    indirect_pointer: Option<u16>,
    mapper: MapperTraceReport,
}

#[derive(Debug, Serialize)]
struct ControlFlowTransferRuntimeReport {
    total_transfers: u64,
    indirect_jump_transfers: u64,
    rts_transfers: u64,
    rti_transfers: u64,
    non_prg_transfers: u64,
    writable_transfers: u64,
    open_bus_transfers: u64,
    first_non_prg: Option<ControlFlowTransferEventReport>,
    first_writable: Option<ControlFlowTransferEventReport>,
    first_open_bus: Option<ControlFlowTransferEventReport>,
    samples: Vec<ControlFlowTransferEventReport>,
}

#[derive(Debug, Serialize)]
/// Bounded runtime portion of an execution-surface report.
pub struct ExecutionSurfaceRuntimeReport {
    instruction_limit: u64,
    instructions_executed: u64,
    termination: &'static str,
    status: &'static str,
    ace_discovery_status: &'static str,
    speedrun_route_status: &'static str,
    region_instruction_counts: BTreeMap<&'static str, u64>,
    first_pc_escape: Option<ExecutionEventReport>,
    first_writable_execution: Option<ExecutionEventReport>,
    first_open_bus_execution: Option<ExecutionEventReport>,
    first_non_prg_execution: Option<ExecutionEventReport>,
    first_write: Option<ExecutionBusAccessReport>,
    bus_accesses: Vec<ExecutionBusAccessReport>,
    samples: Vec<ExecutionEventReport>,
    stack_table_dispatches: StackTableDispatchRuntimeReport,
    control_flow_transfers: ControlFlowTransferRuntimeReport,
}

/// Backward-compatible name for the runtime portion of the NROM probe.
pub type NromRuntimeReport = ExecutionSurfaceRuntimeReport;

/// JSON/console report for one explicitly seeded cartridge-side probe.
#[derive(Debug, Serialize)]
pub struct NromAceProbeReport {
    /// Stable report family.
    pub schema: &'static str,
    /// Schema version for downstream AI tooling.
    pub schema_version: u32,
    /// Exact raw cartridge SHA-256.
    pub rom_sha256: String,
    /// Parsed mapper number.
    pub mapper: u16,
    /// Explicit seed provenance.
    pub provenance: &'static str,
    /// First seeded CPU program counter.
    pub entry_pc: u16,
    /// Address-space region containing the first seeded PC.
    pub entry_region: &'static str,
    /// First internal-RAM payload address.
    pub payload_address: u16,
    /// Number of seeded bytes.
    pub payload_bytes: usize,
    /// SHA-256 of the supplied payload bytes.
    pub payload_sha256: String,
    /// Number of discontiguous stale-RAM segments supplied with the payload.
    pub additional_ram_segments: usize,
    /// Seeded CPU open-bus value.
    pub cpu_open_bus: u8,
    /// Runtime surface evidence.
    pub runtime: NromRuntimeReport,
    /// Explicitly prevents clean-reset interpretation.
    pub applicability: &'static str,
    /// Normal debugger behavior remains fail-closed for this seeded state.
    pub ordinary_debugger_policy: &'static str,
    /// Stable translation comparison rows.
    pub fds_to_nrom_translation: Vec<FdsToNromTranslationRow>,
}

/// Build a bounded report from an explicit internal-RAM cartridge seed.
pub fn build_nrom_ace_probe_report(
    bytes: &[u8],
    seed: &NromAceSeed,
    instruction_limit: u64,
) -> Result<NromAceProbeReport, String> {
    let cartridge = Cartridge::from_bytes(bytes).map_err(|error| error.to_string())?;
    let mut machine = NesMachine::new(cartridge.clone()).map_err(|error| error.to_string())?;
    machine.reset_pristine();
    machine
        .apply_nrom_ace_seed(seed)
        .map_err(|error| error.to_string())?;
    let runtime = trace_execution_surface(&mut machine, instruction_limit);
    Ok(NromAceProbeReport {
        schema: "nes-nrom-ace-probe",
        schema_version: 10,
        rom_sha256: Cartridge::compute_sha256(bytes),
        mapper: cartridge.header.mapper,
        provenance: seed.provenance.label(),
        entry_pc: seed.cpu.pc,
        entry_region: CpuAddressRegion::from_address(seed.cpu.pc).label(),
        payload_address: seed.payload_address,
        payload_bytes: seed.payload.len(),
        payload_sha256: Cartridge::compute_sha256(&seed.payload),
        additional_ram_segments: seed.additional_ram.len(),
        cpu_open_bus: seed.cpu_open_bus,
        runtime: nrom_runtime_report(&runtime),
        applicability: "diagnostic_only_explicit_preseed_not_clean_reset",
        ordinary_debugger_policy: "debugger_stops_before_non_cartridge_fetch",
        fds_to_nrom_translation: fds_to_nrom_translation_matrix(),
    })
}

/// JSON/console report for a bounded Mapper 40 player-state dispatch probe.
///
/// The probe enters an exact, statically recognized `JSR` caller with an
/// explicit accumulator value. It is a diagnostic transition probe, not a
/// clean-reset replay or a claim that the selected state is reachable or
/// legal in a speedrun.
#[derive(Debug, Serialize)]
pub struct Mapper40AceProbeReport {
    /// Stable report family.
    pub schema: &'static str,
    /// Schema version for downstream AI tooling.
    pub schema_version: u32,
    /// Exact raw cartridge SHA-256.
    pub rom_sha256: String,
    /// Parsed mapper number.
    pub mapper: u16,
    /// Explicit diagnostic provenance.
    pub provenance: &'static str,
    /// Address of the recognized direct `JSR` dispatch caller.
    pub dispatch_entry: u16,
    /// Address of the exact stack-popped helper.
    pub helper_address: u16,
    /// Address immediately after the caller's `JSR`.
    pub table_address: u16,
    /// Explicit accumulator/player-state byte supplied to the caller.
    pub player_state: u8,
    /// Pointer-table entry selected by the helper's wrapping `ASL A`.
    pub table_index: usize,
    /// Static PRG-looking pointer prefix.
    pub static_targets: Vec<u16>,
    /// Raw pointer entries retained through the first non-PRG entry.
    pub raw_targets: Vec<u16>,
    /// First raw pointer outside the statically mapped cartridge PRG prefix.
    pub first_non_static_target: Option<u16>,
    /// Entry index of [`Self::first_non_static_target`].
    pub first_non_static_target_index: Option<usize>,
    /// Target selected by the explicit player-state diagnostic.
    pub expected_target_pc: Option<u16>,
    /// Address-space region of the expected target under Mapper 40.
    pub expected_target_region: Option<&'static str>,
    /// Bounded own-core execution evidence.
    pub runtime: ExecutionSurfaceRuntimeReport,
    /// Explicitly prevents clean-reset interpretation.
    pub applicability: &'static str,
    /// Ordinary debugger behavior remains fail-closed outside cartridge PRG.
    pub ordinary_debugger_policy: &'static str,
    /// Explicitly prevents record promotion.
    pub promotion: &'static str,
    /// Stable translation comparison rows.
    pub fds_to_nrom_translation: Vec<FdsToNromTranslationRow>,
}

/// Build a bounded own-core diagnostic for the Lost Levels Mapper 40
/// stack-table/player-state transition.
pub fn build_mapper40_ace_probe_report(
    bytes: &[u8],
    dispatch_entry: u16,
    player_state: u8,
    instruction_limit: u64,
) -> Result<Mapper40AceProbeReport, String> {
    const EXPECTED_HELPER: u16 = 0x6C7D;
    const EXPECTED_TABLE_PREFIX: [u16; 4] = [0x7EC1, 0x7EE5, 0x7EDC, 0x7F3B];
    let cartridge = Cartridge::from_bytes(bytes).map_err(|error| error.to_string())?;
    if cartridge.header.mapper != 40 {
        return Err(format!(
            "Mapper 40 ACE probe requires mapper 40, found {}",
            cartridge.header.mapper
        ));
    }
    let site = scan_stack_table_dispatches(&cartridge)
        .into_iter()
        .find(|site| site.call_address == dispatch_entry)
        .ok_or_else(|| {
            format!("no recognized Mapper 40 stack-table dispatch at ${dispatch_entry:04X}")
        })?;
    if site.helper_address != EXPECTED_HELPER {
        return Err(format!(
            "dispatch ${dispatch_entry:04X} uses helper ${:04X}, expected ${EXPECTED_HELPER:04X}",
            site.helper_address
        ));
    }
    if site.table_address != dispatch_entry.wrapping_add(3)
        || site.targets.get(..EXPECTED_TABLE_PREFIX.len()) != Some(EXPECTED_TABLE_PREFIX.as_slice())
    {
        return Err(format!(
            "dispatch ${dispatch_entry:04X} does not match the expected player-state table signature"
        ));
    }

    // The helper performs `ASL A` before using A as a byte offset into a
    // little-endian pointer table. Wrapping 8-bit arithmetic therefore makes
    // the selected pointer-table entry player_state & 0x7F.
    let table_index = usize::from(player_state & 0x7F);
    let expected_target_pc = site.raw_targets.get(table_index).copied();
    let Some(expected_target_pc) = expected_target_pc else {
        return Err(format!(
            "player state ${player_state:02X} selects table index {table_index}, but only {} raw entries were retained",
            site.raw_targets.len()
        ));
    };
    let first_non_static_target_index =
        (site.raw_targets.len() > site.targets.len()).then_some(site.targets.len());
    let first_non_static_target =
        first_non_static_target_index.and_then(|index| site.raw_targets.get(index).copied());

    let mut machine = NesMachine::new(cartridge.clone()).map_err(|error| error.to_string())?;
    machine.reset_pristine();
    machine.state.cpu.pc = dispatch_entry;
    machine.state.cpu.a = player_state;
    let expected_target_region =
        Some(CpuAddressRegion::from_machine(&machine, expected_target_pc).label());
    let runtime = trace_execution_surface(&mut machine, instruction_limit);
    Ok(Mapper40AceProbeReport {
        schema: "nes-mapper40-ace-probe",
        schema_version: 9,
        rom_sha256: Cartridge::compute_sha256(bytes),
        mapper: cartridge.header.mapper,
        provenance: "explicit_mapper40_player_state_dispatch_diagnostic",
        dispatch_entry,
        helper_address: site.helper_address,
        table_address: site.table_address,
        player_state,
        table_index,
        static_targets: site.targets,
        raw_targets: site.raw_targets,
        first_non_static_target,
        first_non_static_target_index,
        expected_target_pc: Some(expected_target_pc),
        expected_target_region,
        runtime: execution_surface_runtime_report(&runtime, mapper40_runtime_status(&runtime)),
        applicability: "diagnostic_only_explicit_dispatch_entry_not_clean_reset",
        ordinary_debugger_policy: "debugger_stops_before_non_cartridge_fetch",
        promotion: "no_record_promotion_from_static_or_explicit_dispatch_probe",
        fds_to_nrom_translation: fds_to_nrom_translation_matrix(),
    })
}

/// One out-of-range write observed while probing the Mapper 40 duplicate-enemy
/// scan. This is mutation evidence, not proof that the written bytes become
/// executable or that the scan is reachable from a clean reset.
#[derive(Debug, Serialize)]
pub struct Mapper40OverrunWriteReport {
    /// Zero-based instruction index within the trigger probe.
    pub instruction_index: u64,
    /// CPU cycles at the write boundary.
    pub cpu_cycles: u64,
    /// CPU address written by the overrun.
    pub address: u16,
    /// Value put on the CPU data bus.
    pub value: u8,
    /// Stable access direction label.
    pub kind: &'static str,
}

/// Multi-stage evidence for the Lost Levels/SMB2J-family ACE candidate in the
/// supplied Mapper 40 conversion.
///
/// The trigger stage is deliberately seeded with occupied enemy flags and an
/// explicit PC so the report can prove the duplicate-enemy loop's memory
/// effect without claiming clean-reset reachability. The dispatch stage then
/// reuses the separately validated `$84 -> $2060` diagnostic. These stages
/// are related research evidence, not one end-to-end exploit replay.
#[derive(Debug, Serialize)]
pub struct Mapper40AceChainReport {
    /// Stable report family.
    pub schema: &'static str,
    /// Schema version for downstream AI consumers.
    pub schema_version: u32,
    /// Exact raw cartridge SHA-256.
    pub rom_sha256: String,
    /// Parsed mapper number.
    pub mapper: u16,
    /// Source-variant identity kept separate from SMB1 FDS and NROM.
    pub source_variant: &'static str,
    /// Entry of the duplicate-enemy scan in the local conversion.
    pub trigger_entry: u16,
    /// Signature label for the validated unbounded enemy-flag scan.
    pub trigger_signature: &'static str,
    /// Stage-1 status: explicit synthetic mutation only, never a clean-reset claim.
    pub trigger_status: &'static str,
    /// First write outside the ordinary six-slot enemy flag range.
    pub first_overrun_write: Option<Mapper40OverrunWriteReport>,
    /// Bounded trigger-stage own-core evidence.
    pub trigger_runtime: ExecutionSurfaceRuntimeReport,
    /// Stage-2 dispatch diagnostic, including its full bounded runtime report.
    pub dispatch: Mapper40AceProbeReport,
    /// Stage-2 destination classification.
    pub dispatch_target_region: &'static str,
    /// Stage-3 payload-control classification.
    pub payload_status: &'static str,
    /// Stage-4 promotion decision.
    pub promotion_verdict: &'static str,
    /// Explicit applicability boundary.
    pub applicability: &'static str,
}

/// Build the bounded, stage-separated Lost Levels/SMB2J-family ACE chain
/// diagnostic for the supplied Mapper 40 conversion.
pub fn build_mapper40_ace_chain_report(
    bytes: &[u8],
    instruction_limit: u64,
) -> Result<Mapper40AceChainReport, String> {
    const TRIGGER_ENTRY: u16 = 0x9186;
    const TRIGGER_LENGTH: u16 = 17;
    // Digest of the routine at that address, so that its code is not repeated
    // here.
    const TRIGGER_SHA256: &str = "ef613991f7aab9dda431876b2786075474e952f8656db1ae192d2b2662070966";
    const FIRST_OUT_OF_RANGE_FLAG: u16 = 0x15;
    const LAST_OUT_OF_RANGE_FLAG_SAMPLE: u16 = 0x1F;

    let cartridge = Cartridge::from_bytes(bytes).map_err(|error| error.to_string())?;
    if cartridge.header.mapper != 40 {
        return Err(format!(
            "Mapper 40 ACE chain probe requires mapper 40, found {}",
            cartridge.header.mapper
        ));
    }

    let mut signature_machine =
        NesMachine::new(cartridge.clone()).map_err(|error| error.to_string())?;
    signature_machine.reset_pristine();
    let trigger = (0..TRIGGER_LENGTH)
        .map(|offset| signature_machine.peek_cpu(TRIGGER_ENTRY.wrapping_add(offset)))
        .collect::<Vec<_>>();
    let signature_matches = Cartridge::compute_sha256(&trigger) == TRIGGER_SHA256;
    if !signature_matches {
        return Err(format!(
            "Mapper 40 conversion does not match the duplicate-enemy scan signature at ${TRIGGER_ENTRY:04X}"
        ));
    }

    // Occupy the six normal flag slots and leave the first adjacent byte clear.
    // The explicit trigger then reproduces the first out-of-range write at $15.
    let mut trigger_machine = signature_machine;
    for address in 0x000F_u16..=0x0014 {
        trigger_machine.state.ram[usize::from(address)] = 1;
    }
    trigger_machine.state.ram[usize::from(FIRST_OUT_OF_RANGE_FLAG)] = 0;
    trigger_machine.state.cpu.pc = TRIGGER_ENTRY;
    trigger_machine.state.cpu.x = 0;
    let mut overrun_probe_machine = trigger_machine.clone();
    let first_overrun_write = trace_first_mapper40_overrun_write(
        &mut overrun_probe_machine,
        instruction_limit,
        FIRST_OUT_OF_RANGE_FLAG,
        LAST_OUT_OF_RANGE_FLAG_SAMPLE,
    );
    let raw_trigger_runtime = trace_execution_surface(&mut trigger_machine, instruction_limit);
    let trigger_status = if first_overrun_write.is_some() {
        "synthetic_overrun_observed"
    } else {
        "synthetic_overrun_not_observed"
    };
    let trigger_runtime = execution_surface_runtime_report(&raw_trigger_runtime, trigger_status);

    let dispatch = build_mapper40_ace_probe_report(bytes, 0x7EB5, 0x84, instruction_limit)?;
    let dispatch_target_region = dispatch
        .expected_target_region
        .unwrap_or("unknown_target_region");
    let payload_status = if matches!(dispatch_target_region, "internal_ram" | "prg_ram")
        && dispatch.runtime.first_writable_execution.is_some()
    {
        "writable_execution_observed_not_controlled_payload"
    } else if dispatch.runtime.first_non_prg_execution.is_some() {
        "uncontrolled_open_bus_or_io"
    } else {
        "no_writable_payload_observed"
    };

    Ok(Mapper40AceChainReport {
        schema: "nes-mapper40-ace-chain",
        schema_version: 8,
        rom_sha256: Cartridge::compute_sha256(bytes),
        mapper: cartridge.header.mapper,
        source_variant: "lost_levels_non_fds_mapper40_conversion",
        trigger_entry: TRIGGER_ENTRY,
        trigger_signature: "unbounded_duplicate_enemy_flag_scan",
        trigger_status,
        first_overrun_write,
        trigger_runtime,
        dispatch_target_region,
        payload_status,
        promotion_verdict: "fail_closed_diagnostic_only",
        applicability: "diagnostic_only_explicit_ram_slot_seed_and_dispatch_entry",
        dispatch,
    })
}

/// JSON/console report for the canonical SMB1 NROM stack-table dispatch lead.
///
/// This enters a statically verified call site explicitly after pristine reset.
/// It is intentionally separate from [`NromAceProbeReport`], whose seed can
/// begin execution from a supplied RAM payload.
#[derive(Debug, Serialize)]
pub struct Smb1NromDispatchProbeReport {
    /// Stable report family.
    pub schema: &'static str,
    /// Schema version for downstream AI tooling.
    pub schema_version: u32,
    /// Exact raw cartridge SHA-256.
    pub rom_sha256: String,
    /// Parsed mapper number.
    pub mapper: u16,
    /// Explicit diagnostic provenance.
    pub provenance: &'static str,
    /// Address of the direct `JSR` that calls the stack-table helper.
    pub dispatch_entry: u16,
    /// Address of the exact stack-popped helper.
    pub helper_address: u16,
    /// Address immediately after the caller's `JSR`.
    pub table_address: u16,
    /// Explicit accumulator/player-state byte supplied to the caller.
    pub player_state: u8,
    /// Pointer-table entry selected by the helper's wrapping `ASL A`.
    pub table_index: usize,
    /// Static PRG-looking pointer prefix.
    pub static_targets: Vec<u16>,
    /// Raw pointer entries retained through the first non-PRG entry.
    pub raw_targets: Vec<u16>,
    /// First raw pointer outside the statically mapped cartridge PRG prefix.
    pub first_non_static_target: Option<u16>,
    /// Entry index of [`Self::first_non_static_target`].
    pub first_non_static_target_index: Option<usize>,
    /// Target selected by the explicit player-state diagnostic.
    pub expected_target_pc: Option<u16>,
    /// Address-space region of the expected target under NROM.
    pub expected_target_region: Option<&'static str>,
    /// Opcode fetched at the first expected open-bus target, if reached.
    pub target_opcode: Option<u8>,
    /// Whether the selected target was reached as a PC transition.
    pub dispatch_outcome: &'static str,
    /// Whether the bounded probe observed execution from a writable surface.
    pub payload_outcome: &'static str,
    /// Bounded own-core execution evidence.
    pub runtime: ExecutionSurfaceRuntimeReport,
    /// Explicitly prevents clean-reset interpretation.
    pub applicability: &'static str,
    /// Ordinary debugger behavior remains fail-closed outside cartridge PRG.
    pub ordinary_debugger_policy: &'static str,
    /// Explicitly prevents record promotion.
    pub promotion: &'static str,
    /// Stable translation comparison rows.
    pub fds_to_nrom_translation: Vec<FdsToNromTranslationRow>,
}

/// Build a bounded own-core diagnostic for the canonical SMB1 NROM
/// stack-table/open-bus candidate at `$AEDF`.
pub fn build_smb1_nrom_dispatch_probe_report(
    bytes: &[u8],
    dispatch_entry: u16,
    player_state: u8,
    instruction_limit: u64,
) -> Result<Smb1NromDispatchProbeReport, String> {
    const EXPECTED_HELPER: u16 = 0x8E04;
    const EXPECTED_TABLE_PREFIX: [u16; 4] = [0x8FE4, 0x8567, 0x9071, 0xAEEA];
    let cartridge = Cartridge::from_bytes(bytes).map_err(|error| error.to_string())?;
    if cartridge.header.mapper != 0 {
        return Err(format!(
            "SMB1 NROM dispatch probe requires mapper 0, found {}",
            cartridge.header.mapper
        ));
    }
    let site = scan_stack_table_dispatches(&cartridge)
        .into_iter()
        .find(|site| site.call_address == dispatch_entry)
        .ok_or_else(|| {
            format!("no recognized NROM stack-table dispatch at ${dispatch_entry:04X}")
        })?;
    if site.helper_address != EXPECTED_HELPER {
        return Err(format!(
            "dispatch ${dispatch_entry:04X} uses helper ${:04X}, expected ${EXPECTED_HELPER:04X}",
            site.helper_address
        ));
    }
    if site.table_address != dispatch_entry.wrapping_add(3)
        || site.targets.get(..EXPECTED_TABLE_PREFIX.len()) != Some(EXPECTED_TABLE_PREFIX.as_slice())
        || site.raw_targets.get(4).copied() != Some(0x53AE)
    {
        return Err(format!(
            "dispatch ${dispatch_entry:04X} does not match the expected SMB1 NROM table/raw-target signature"
        ));
    }

    // The helper performs `ASL A` before using A as a byte offset into a
    // little-endian pointer table. Wrapping 8-bit arithmetic therefore makes
    // the selected pointer-table entry player_state & 0x7F.
    let table_index = usize::from(player_state & 0x7F);
    let expected_target_pc = site.raw_targets.get(table_index).copied();
    let Some(expected_target_pc) = expected_target_pc else {
        return Err(format!(
            "player state ${player_state:02X} selects table index {table_index}, but only {} raw entries were retained",
            site.raw_targets.len()
        ));
    };
    let first_non_static_target_index =
        (site.raw_targets.len() > site.targets.len()).then_some(site.targets.len());
    let first_non_static_target =
        first_non_static_target_index.and_then(|index| site.raw_targets.get(index).copied());

    let mut machine = NesMachine::new(cartridge.clone()).map_err(|error| error.to_string())?;
    machine.reset_pristine();
    machine.state.cpu.pc = dispatch_entry;
    machine.state.cpu.a = player_state;
    let expected_target_region =
        Some(CpuAddressRegion::from_machine(&machine, expected_target_pc).label());
    let raw_runtime = trace_execution_surface(&mut machine, instruction_limit);
    let target_opcode = raw_runtime
        .first_open_bus_execution
        .filter(|event| event.source_pc == expected_target_pc)
        .map(|event| event.opcode);
    let dispatch_outcome = nrom_dispatch_outcome(&raw_runtime, expected_target_pc);
    let payload_outcome = if raw_runtime.first_writable_execution.is_some() {
        "writable_execution_observed_not_controlled_payload"
    } else {
        "no_writable_payload_observed"
    };
    Ok(Smb1NromDispatchProbeReport {
        schema: "nes-smb1-nrom-dispatch-probe",
        schema_version: 9,
        rom_sha256: Cartridge::compute_sha256(bytes),
        mapper: cartridge.header.mapper,
        provenance: "explicit_smb1_nrom_stack_table_dispatch_diagnostic",
        dispatch_entry,
        helper_address: site.helper_address,
        table_address: site.table_address,
        player_state,
        table_index,
        static_targets: site.targets,
        raw_targets: site.raw_targets,
        first_non_static_target,
        first_non_static_target_index,
        expected_target_pc: Some(expected_target_pc),
        expected_target_region,
        target_opcode,
        dispatch_outcome,
        payload_outcome,
        runtime: execution_surface_runtime_report(&raw_runtime, dispatch_outcome),
        applicability: "diagnostic_only_explicit_dispatch_entry_not_clean_reset",
        ordinary_debugger_policy: "debugger_stops_before_non_cartridge_fetch",
        promotion: "no_record_promotion_from_static_or_explicit_dispatch_probe",
        fds_to_nrom_translation: fds_to_nrom_translation_matrix(),
    })
}

#[derive(Debug, Serialize)]
struct FdsExecutionEventReport {
    instruction_index: u64,
    cpu_cycles: u64,
    frame: u64,
    scanline: u16,
    dot: u16,
    source_pc: u16,
    target_pc: u16,
    source_region: &'static str,
    target_region: &'static str,
    opcode: u8,
}

#[derive(Debug, Serialize)]
struct FdsPpuReadReport {
    address: u16,
    frame: u64,
    scanline: u16,
    dot: u16,
    cpu_cycles: u64,
    oam_address: u8,
    raw_value: u8,
    returned_value: u8,
    ppu_open_bus: u8,
}

#[derive(Debug, Serialize)]
struct FdsBusAccessReport {
    address: u16,
    value: u8,
    kind: &'static str,
    frame: u64,
    scanline: u16,
    dot: u16,
}

#[derive(Debug, Serialize)]
/// Bounded runtime portion of an FDS report.
pub struct FdsRuntimeReport {
    instruction_limit: u64,
    instructions_executed: u64,
    termination: &'static str,
    status: &'static str,
    region_instruction_counts: BTreeMap<&'static str, u64>,
    first_pc_escape: Option<FdsExecutionEventReport>,
    first_writable_execution: Option<FdsExecutionEventReport>,
    first_bios_execution: Option<FdsExecutionEventReport>,
    first_open_bus_execution: Option<FdsExecutionEventReport>,
    first_non_prg_execution: Option<FdsExecutionEventReport>,
    first_write: Option<FdsBusAccessReport>,
    bus_accesses: Vec<FdsBusAccessReport>,
    first_ppu_read: Option<FdsPpuReadReport>,
    ppu_reads: Vec<FdsPpuReadReport>,
    samples: Vec<FdsExecutionEventReport>,
}

#[derive(Debug, Serialize)]
/// Selected FDS file metadata in an audit report.
pub struct FdsFileReport {
    file_number: u8,
    file_id: u8,
    name: String,
    address: u16,
    declared_size: u16,
    loaded_size: usize,
    file_type: u8,
}

/// JSON/console report for one bounded FDS file execution probe.
#[derive(Debug, Serialize)]
pub struct FdsAceAuditReport {
    /// Stable report family.
    pub schema: &'static str,
    /// Schema version for downstream AI tooling.
    pub schema_version: u32,
    /// Exact raw FDS input SHA-256.
    pub image_sha256: String,
    /// Whether a 16-byte FDS container header was present.
    pub headered_container: bool,
    /// Number of parsed disk sides.
    pub side_count: usize,
    /// Selected zero-based side.
    pub side: usize,
    /// Selected FDS file metadata.
    pub file: FdsFileReport,
    /// BIOS provenance; zero BIOS is a bounded fixture, not a boot claim.
    pub bios_source: String,
    /// Explicit execution entry point.
    pub entry_pc: u16,
    /// Bounded own-core FDS runtime evidence.
    pub runtime: FdsRuntimeReport,
    /// Stable non-FDS comparison rows.
    pub fds_to_nrom_translation: Vec<FdsToNromTranslationRow>,
    /// Limitations that must remain visible to AI consumers.
    pub limitations: Vec<&'static str>,
}

/// Build a bounded report for a parsed FDS CPU file.
pub fn build_fds_ace_audit_report(
    image: &FdsImage,
    side: usize,
    file_id: u8,
    bios: [u8; 0x2000],
    bios_source: String,
    entry_pc: Option<u16>,
    instruction_limit: u64,
) -> Result<FdsAceAuditReport, String> {
    let file = image
        .file(side, file_id)
        .ok_or_else(|| format!("FDS side {side} has no file with ID {file_id}"))?;
    let entry_pc = entry_pc.unwrap_or(file.header.address);
    let machine =
        FdsMachine::from_image(image, side, file_id, bios).map_err(|error| error.to_string())?;
    let mut machine = machine;
    let entry = FdsEntryState::at(entry_pc);
    machine.set_entry_state(entry);
    let runtime = trace_fds_execution_surface(&mut machine, instruction_limit);
    let name = String::from_utf8_lossy(&file.header.name)
        .trim_end_matches('\0')
        .trim_end()
        .to_string();
    Ok(FdsAceAuditReport {
        schema: "nes-fds-ace-audit",
        schema_version: 1,
        image_sha256: image.raw_sha256.clone(),
        headered_container: image.header.is_some(),
        side_count: image.sides.len(),
        side,
        file: FdsFileReport {
            file_number: file.header.file_number,
            file_id: file.header.file_id,
            name,
            address: file.header.address,
            declared_size: file.header.size,
            loaded_size: file.data.len(),
            file_type: file.header.file_type,
        },
        bios_source,
        entry_pc,
        runtime: fds_runtime_report(&runtime),
        fds_to_nrom_translation: fds_to_nrom_translation_matrix(),
        limitations: vec![
            "This bounded substrate executes supplied CPU/FDS-memory fixtures; it is not yet a complete FDS BIOS, disk-I/O, audio, or PPU renderer implementation.",
            "The FDS $2007 PPUDATA read-buffer delay is not modeled; current PPU evidence is intended for explicit $2004/$2064 OAM-read alignment probes.",
            "A zero-BIOS or synthetic entry report is not evidence of a full commercial FDS boot path.",
            "FDS writable PRG-RAM and BIOS stages are not assumed to have a clean-reset NROM equivalent.",
        ],
    })
}

fn nrom_runtime_report(report: &ExecutionSurfaceReport) -> NromRuntimeReport {
    execution_surface_runtime_report(report, nrom_runtime_status(report))
}

fn execution_surface_runtime_report(
    report: &ExecutionSurfaceReport,
    status: &'static str,
) -> ExecutionSurfaceRuntimeReport {
    let mut region_instruction_counts = BTreeMap::new();
    for region in [
        CpuAddressRegion::InternalRam,
        CpuAddressRegion::PpuRegisters,
        CpuAddressRegion::ApuIo,
        CpuAddressRegion::Unmapped,
        CpuAddressRegion::PrgRam,
        CpuAddressRegion::CartridgePrg,
    ] {
        region_instruction_counts.insert(
            region.label(),
            report.region_instruction_counts[region.index()],
        );
    }
    ExecutionSurfaceRuntimeReport {
        instruction_limit: report.instruction_limit,
        instructions_executed: report.instructions_executed,
        termination: report.termination.label(),
        status,
        ace_discovery_status: execution_surface_discovery_status(report),
        speedrun_route_status: "not_evaluated_by_ace_probe",
        region_instruction_counts,
        first_pc_escape: report.first_pc_escape.map(nrom_event_report),
        first_writable_execution: report.first_writable_execution.map(nrom_event_report),
        first_open_bus_execution: report.first_open_bus_execution.map(nrom_event_report),
        first_non_prg_execution: report.first_non_prg_execution.map(nrom_event_report),
        first_write: report.first_write.map(nrom_bus_access_report),
        bus_accesses: report
            .bus_accesses
            .iter()
            .copied()
            .map(nrom_bus_access_report)
            .collect(),
        samples: report
            .samples
            .iter()
            .copied()
            .map(nrom_event_report)
            .collect(),
        stack_table_dispatches: stack_table_dispatch_report(&report.stack_table_dispatches),
        control_flow_transfers: control_flow_transfer_report(&report.control_flow_transfers),
    }
}

fn stack_table_dispatch_report(
    report: &StackTableDispatchReport,
) -> StackTableDispatchRuntimeReport {
    StackTableDispatchRuntimeReport {
        total_dispatches: report.total_dispatches,
        static_prg_dispatches: report.static_prg_dispatches,
        prg_outside_static_dispatches: report.prg_outside_static_dispatches,
        non_prg_dispatches: report.non_prg_dispatches,
        writable_dispatches: report.writable_dispatches,
        open_bus_dispatches: report.open_bus_dispatches,
        first_non_prg: report.first_non_prg.map(stack_table_dispatch_event_report),
        first_writable: report.first_writable.map(stack_table_dispatch_event_report),
        first_open_bus: report.first_open_bus.map(stack_table_dispatch_event_report),
        samples: report
            .samples
            .iter()
            .copied()
            .map(stack_table_dispatch_event_report)
            .collect(),
        identity_histogram: report
            .identity_histogram
            .iter()
            .copied()
            .map(stack_table_dispatch_histogram_entry_report)
            .collect(),
        identity_histogram_omitted_events: report.identity_histogram_omitted_events,
        level_identity_histogram: report
            .level_identity_histogram
            .iter()
            .map(stack_table_dispatch_level_histogram_entry_report)
            .collect(),
        level_identity_histogram_omitted_events: report.level_identity_histogram_omitted_events,
        post_dispatch_followups: report
            .post_dispatch_followups
            .iter()
            .map(stack_table_dispatch_followup_event_report)
            .collect(),
        post_dispatch_followups_omitted_events: report.post_dispatch_followups_omitted_events,
        post_dispatch_followups_unobserved: report.post_dispatch_followups_unobserved,
        site_histogram: report
            .site_histogram
            .iter()
            .map(stack_table_dispatch_site_histogram_entry_report)
            .collect(),
        site_histogram_omitted_events: report.site_histogram_omitted_events,
        exceptional_identity_histogram: report
            .exceptional_identity_histogram
            .iter()
            .copied()
            .map(stack_table_dispatch_histogram_entry_report)
            .collect(),
        exceptional_identity_histogram_omitted_events: report
            .exceptional_identity_histogram_omitted_events,
    }
}

fn stack_table_dispatch_histogram_entry_report(
    entry: StackTableDispatchHistogramEntry,
) -> StackTableDispatchHistogramEntryReport {
    StackTableDispatchHistogramEntryReport {
        count: entry.count,
        first_event: stack_table_dispatch_event_report(entry.first_event),
        last_input_frame: entry.last_input_frame,
        last_instruction_index: entry.last_instruction_index,
        last_frame: entry.last_frame,
    }
}

fn stack_table_dispatch_level_histogram_entry_report(
    entry: &StackTableDispatchLevelHistogramEntry,
) -> StackTableDispatchLevelHistogramEntryReport {
    StackTableDispatchLevelHistogramEntryReport {
        world_number: entry.world_number,
        level_number: entry.level_number,
        area_number: entry.area_number,
        area_type: entry.area_type,
        total_dispatches: entry.total_dispatches,
        static_prg_dispatches: entry.static_prg_dispatches,
        prg_outside_static_dispatches: entry.prg_outside_static_dispatches,
        non_prg_dispatches: entry.non_prg_dispatches,
        writable_dispatches: entry.writable_dispatches,
        open_bus_dispatches: entry.open_bus_dispatches,
        first_event: stack_table_dispatch_event_report(entry.first_event),
        first_non_static_target: entry
            .first_non_static_target
            .map(stack_table_dispatch_event_report),
        last_input_frame: entry.last_input_frame,
        last_instruction_index: entry.last_instruction_index,
        last_frame: entry.last_frame,
    }
}

fn stack_table_dispatch_followup_event_report(
    event: &StackTableDispatchFollowupEvent,
) -> StackTableDispatchFollowupEventReport {
    StackTableDispatchFollowupEventReport {
        dispatch: stack_table_dispatch_event_report(event.dispatch),
        next_fetch: stack_table_dispatch_fetch_event_report(event.next_fetch),
    }
}

fn stack_table_dispatch_fetch_event_report(
    event: StackTableDispatchFetchEvent,
) -> StackTableDispatchFetchEventReport {
    StackTableDispatchFetchEventReport {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        frame: event.frame,
        scanline: event.scanline,
        dot: event.dot,
        source_pc: event.source_pc,
        target_pc: event.target_pc,
        source_region: event.source_region.label(),
        target_region: event.target_region.label(),
        opcode: event.opcode,
        fetched_dispatch_target: event.fetched_dispatch_target,
    }
}

fn stack_table_dispatch_site_histogram_entry_report(
    entry: &StackTableDispatchSiteHistogramEntry,
) -> StackTableDispatchSiteHistogramEntryReport {
    StackTableDispatchSiteHistogramEntryReport {
        call_address: entry.call_address,
        helper_address: entry.helper_address,
        table_address: entry.table_address,
        total_dispatches: entry.total_dispatches,
        max_selector_a: entry.max_selector_a,
        max_table_index: entry.max_table_index,
        first_event: stack_table_dispatch_event_report(entry.first_event),
        max_index_event: stack_table_dispatch_event_report(entry.max_index_event),
        first_non_static_target: entry
            .first_non_static_target
            .map(stack_table_dispatch_event_report),
        first_non_static_followup: entry
            .first_non_static_followup
            .as_ref()
            .map(stack_table_dispatch_followup_event_report),
    }
}

fn stack_table_dispatch_event_report(
    event: StackTableDispatchEvent,
) -> StackTableDispatchEventReport {
    StackTableDispatchEventReport {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        frame: event.frame,
        scanline: event.scanline,
        dot: event.dot,
        smb1_context: Smb1DispatchContextReport {
            operation_mode: event.smb1_context.operation_mode,
            operation_mode_task: event.smb1_context.operation_mode_task,
            level_number: event.smb1_context.level_number,
            world_number: event.smb1_context.world_number,
            area_number: event.smb1_context.area_number,
            area_type: event.smb1_context.area_type,
            engine_subroutine: event.smb1_context.engine_subroutine,
            player_state: event.smb1_context.player_state,
            frame_rule: event.smb1_context.frame_rule,
        },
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
        selector_origin: SelectorOriginReport {
            source_kind: event.selector_origin.source_kind.label(),
            source_pc: event.selector_origin.source_pc,
            source_opcode: event.selector_origin.source_opcode,
            source_address: event.selector_origin.source_address,
            source_value: event.selector_origin.source_value,
            mask: event.selector_origin.mask,
            controller_lineage: event.selector_origin.controller_lineage.label(),
            source_instruction_index: event.selector_origin.source_instruction_index,
            source_input_frame: event.selector_origin.source_input_frame,
            source_ppu_frame: event.selector_origin.source_ppu_frame,
            source_scanline: event.selector_origin.source_scanline,
            source_dot: event.selector_origin.source_dot,
        },
    }
}

fn control_flow_transfer_report(
    report: &ControlFlowTransferReport,
) -> ControlFlowTransferRuntimeReport {
    ControlFlowTransferRuntimeReport {
        total_transfers: report.total_transfers,
        indirect_jump_transfers: report.indirect_jump_transfers,
        rts_transfers: report.rts_transfers,
        rti_transfers: report.rti_transfers,
        non_prg_transfers: report.non_prg_transfers,
        writable_transfers: report.writable_transfers,
        open_bus_transfers: report.open_bus_transfers,
        first_non_prg: report.first_non_prg.map(control_flow_transfer_event_report),
        first_writable: report
            .first_writable
            .map(control_flow_transfer_event_report),
        first_open_bus: report
            .first_open_bus
            .map(control_flow_transfer_event_report),
        samples: report
            .samples
            .iter()
            .copied()
            .map(control_flow_transfer_event_report)
            .collect(),
    }
}

fn control_flow_transfer_event_report(
    event: ControlFlowTransferEvent,
) -> ControlFlowTransferEventReport {
    ControlFlowTransferEventReport {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        frame: event.frame,
        scanline: event.scanline,
        dot: event.dot,
        source_pc: event.source_pc,
        target_pc: event.target_pc,
        boundary_pc: event.boundary_pc,
        source_region: event.source_region.label(),
        target_region: event.target_region.label(),
        kind: event.kind.label(),
        indirect_pointer: event.indirect_pointer,
        mapper: mapper_trace_report(event.mapper),
    }
}

fn mapper40_runtime_status(report: &ExecutionSurfaceReport) -> &'static str {
    if let Some(event) = report.first_pc_escape {
        return match event.target_region {
            CpuAddressRegion::PpuRegisters => "reached_ppu_register_dispatch",
            CpuAddressRegion::ApuIo => "reached_apu_io_dispatch",
            CpuAddressRegion::Unmapped => "reached_unmapped_open_bus_dispatch",
            CpuAddressRegion::PrgRam => "reached_prg_ram_dispatch",
            CpuAddressRegion::InternalRam => "reached_internal_ram_dispatch",
            CpuAddressRegion::CartridgePrg => "cartridge_prg_only_observed",
        };
    }
    if let Some(event) = report.first_non_prg_execution {
        return match event.source_region {
            CpuAddressRegion::PpuRegisters => "executed_ppu_register_dispatch",
            CpuAddressRegion::ApuIo => "executed_apu_io_dispatch",
            CpuAddressRegion::Unmapped => "executed_unmapped_open_bus_dispatch",
            CpuAddressRegion::InternalRam => "executed_internal_ram_dispatch",
            CpuAddressRegion::PrgRam => "executed_prg_ram_dispatch",
            CpuAddressRegion::CartridgePrg => "cartridge_prg_only_observed",
        };
    }
    match report.termination.label() {
        "halted" => "halted_before_non_prg_dispatch",
        _ => "limit_reached_before_non_prg_dispatch",
    }
}

fn execution_surface_discovery_status(report: &ExecutionSurfaceReport) -> &'static str {
    if report.first_writable_execution.is_some() {
        "writable_code_execution_observed"
    } else if report.first_pc_escape.is_some() {
        "pc_escape_only"
    } else {
        "not_found_in_bounded_trace"
    }
}

fn nrom_dispatch_outcome(report: &ExecutionSurfaceReport, expected_target_pc: u16) -> &'static str {
    if report
        .first_non_prg_execution
        .is_some_and(|event| event.source_pc == expected_target_pc)
    {
        return "executed_unmapped_open_bus_target";
    }
    if report
        .first_pc_escape
        .is_some_and(|event| event.target_pc == expected_target_pc)
    {
        return "reached_unmapped_open_bus_target";
    }
    if report.first_pc_escape.is_some() {
        return "escaped_without_selected_target";
    }
    "selected_target_not_reached"
}

fn nrom_event_report(event: nes_debugger::ExecutionSurfaceEvent) -> ExecutionEventReport {
    ExecutionEventReport {
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        source_pc: event.source_pc,
        target_pc: event.target_pc,
        source_region: event.source_region.label(),
        target_region: event.target_region.label(),
        opcode: event.opcode,
        mapper: mapper_trace_report(event.mapper),
    }
}

fn mapper_trace_report(state: nes_debugger::MapperTraceState) -> MapperTraceReport {
    MapperTraceReport {
        mapper_id: state.mapper_id,
        prg_bank: state.prg_bank,
        irq_enabled: state.irq_enabled,
        irq_pending: state.irq_pending,
        irq_counter: state.irq_counter,
    }
}

fn nrom_bus_access_report(
    access: nes_debugger::ExecutionSurfaceBusEvent,
) -> ExecutionBusAccessReport {
    ExecutionBusAccessReport {
        instruction_index: access.instruction_index,
        cpu_cycles: access.cpu_cycles,
        frame: access.frame,
        scanline: access.scanline,
        dot: access.dot,
        address: access.address,
        value: access.value,
        kind: match access.kind {
            BusAccessKind::Read => "read",
            BusAccessKind::Write => "write",
        },
    }
}

fn mapper40_overrun_write_report(access: ExecutionSurfaceBusEvent) -> Mapper40OverrunWriteReport {
    Mapper40OverrunWriteReport {
        instruction_index: access.instruction_index,
        cpu_cycles: access.cpu_cycles,
        address: access.address,
        value: access.value,
        kind: match access.kind {
            BusAccessKind::Read => "read",
            BusAccessKind::Write => "write",
        },
    }
}

fn trace_first_mapper40_overrun_write(
    machine: &mut NesMachine,
    instruction_limit: u64,
    first_address: u16,
    last_address: u16,
) -> Option<Mapper40OverrunWriteReport> {
    for instruction_index in 0..instruction_limit {
        if machine.state.cpu.halted {
            break;
        }
        machine.step_instruction();
        let Some(access) = machine.last_accesses.iter().copied().find(|access| {
            access.kind == BusAccessKind::Write
                && (first_address..=last_address).contains(&access.address)
        }) else {
            continue;
        };
        return Some(mapper40_overrun_write_report(ExecutionSurfaceBusEvent {
            instruction_index,
            cpu_cycles: machine.state.cpu.cycles,
            frame: machine.state.ppu.frame,
            scanline: machine.state.ppu.scanline,
            dot: machine.state.ppu.dot,
            address: access.address,
            value: access.value,
            kind: access.kind,
        }));
    }
    None
}

fn nrom_runtime_status(report: &ExecutionSurfaceReport) -> &'static str {
    if let Some(event) = report.first_writable_execution {
        return match event.source_region {
            CpuAddressRegion::InternalRam => "executed_seeded_internal_ram",
            CpuAddressRegion::PrgRam => "executed_prg_ram",
            _ => "executed_writable_region",
        };
    }
    if report.first_pc_escape.is_some() {
        return "escaped_from_cartridge_prg";
    }
    "no_writable_execution_observed"
}

fn fds_runtime_report(report: &FdsExecutionSurfaceReport) -> FdsRuntimeReport {
    let mut region_instruction_counts = BTreeMap::new();
    for region in [
        FdsAddressRegion::InternalRam,
        FdsAddressRegion::PpuRegisters,
        FdsAddressRegion::ApuIo,
        FdsAddressRegion::FdsRegisters,
        FdsAddressRegion::Unmapped,
        FdsAddressRegion::PrgRam,
        FdsAddressRegion::Bios,
    ] {
        region_instruction_counts.insert(
            region.label(),
            report.region_instruction_counts[region.index()],
        );
    }
    FdsRuntimeReport {
        instruction_limit: report.instruction_limit,
        instructions_executed: report.instructions_executed,
        termination: report.termination.label(),
        status: fds_runtime_status(report),
        region_instruction_counts,
        first_pc_escape: report.first_pc_escape.map(fds_event_report),
        first_writable_execution: report.first_writable_execution.map(fds_event_report),
        first_bios_execution: report.first_bios_execution.map(fds_event_report),
        first_open_bus_execution: report.first_open_bus_execution.map(fds_event_report),
        first_non_prg_execution: report.first_non_prg_execution.map(fds_event_report),
        first_write: report.first_write.map(fds_bus_access_report),
        bus_accesses: report
            .bus_accesses
            .iter()
            .copied()
            .map(fds_bus_access_report)
            .collect(),
        first_ppu_read: report.first_ppu_read.map(fds_ppu_read_report),
        ppu_reads: report
            .ppu_reads
            .iter()
            .copied()
            .map(fds_ppu_read_report)
            .collect(),
        samples: report
            .samples
            .iter()
            .copied()
            .map(fds_event_report)
            .collect(),
    }
}

fn fds_bus_access_report(access: nes_core::FdsBusAccess) -> FdsBusAccessReport {
    FdsBusAccessReport {
        address: access.address,
        value: access.value,
        kind: match access.kind {
            BusAccessKind::Read => "read",
            BusAccessKind::Write => "write",
        },
        frame: access.frame,
        scanline: access.scanline,
        dot: access.dot,
    }
}

fn fds_event_report(event: nes_debugger::FdsExecutionSurfaceEvent) -> FdsExecutionEventReport {
    FdsExecutionEventReport {
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        frame: event.frame,
        scanline: event.scanline,
        dot: event.dot,
        source_pc: event.source_pc,
        target_pc: event.target_pc,
        source_region: event.source_region.label(),
        target_region: event.target_region.label(),
        opcode: event.opcode,
    }
}

fn fds_ppu_read_report(evidence: nes_core::FdsPpuReadEvidence) -> FdsPpuReadReport {
    FdsPpuReadReport {
        address: evidence.address,
        frame: evidence.frame,
        scanline: evidence.scanline,
        dot: evidence.dot,
        cpu_cycles: evidence.cpu_cycles,
        oam_address: evidence.oam_address,
        raw_value: evidence.raw_value,
        returned_value: evidence.returned_value,
        ppu_open_bus: evidence.ppu_open_bus,
    }
}

fn fds_runtime_status(report: &FdsExecutionSurfaceReport) -> &'static str {
    if report.first_writable_execution.is_some() {
        return "executed_writable_fds_surface";
    }
    if report.first_bios_execution.is_some() {
        return "executed_fds_bios";
    }
    if report.first_open_bus_execution.is_some() {
        return "executed_fds_open_bus";
    }
    "no_non_prg_execution_observed"
}

#[cfg(test)]
mod tests {
    use super::{
        build_ace_candidate_manifest, build_mapper40_ace_chain_report,
        build_mapper40_ace_probe_report, build_smb1_nrom_dispatch_probe_report,
        ACE_CANDIDATE_MANIFEST_SCHEMA,
    };
    use nes_disasm::{StackDispatcher, StackDispatcherPointers};

    #[test]
    fn nrom_dispatch_probe_reports_unmapped_target_and_bus_opcode() {
        let mut bytes = vec![0_u8; 16 + 2 * 16 * 1024 + 8 * 1024];
        bytes[0..4].copy_from_slice(b"NES\x1A");
        bytes[4] = 2;
        bytes[5] = 1;
        let prg_start = 16;
        let reset_vector = prg_start + 0x7FFC;
        bytes[reset_vector..reset_vector + 2].copy_from_slice(&[0x00, 0x80]);
        let helper =
            StackDispatcher::TWO_POINTERS.assemble(StackDispatcherPointers::new(0x04, 0x06));
        let helper_offset = usize::from(0x8E04_u16 - 0x8000);
        bytes[prg_start + helper_offset..prg_start + helper_offset + helper.len()]
            .copy_from_slice(&helper);
        let dispatch_offset = usize::from(0xAEDF_u16 - 0x8000);
        bytes[prg_start + dispatch_offset..prg_start + dispatch_offset + 3]
            .copy_from_slice(&[0x20, 0x04, 0x8E]);
        let targets = [0x8FE4_u16, 0x8567, 0x9071, 0xAEEA, 0x53AE];
        for (index, target) in targets.into_iter().enumerate() {
            let offset = prg_start + dispatch_offset + 3 + index * 2;
            bytes[offset..offset + 2].copy_from_slice(&target.to_le_bytes());
        }

        let report = build_smb1_nrom_dispatch_probe_report(&bytes, 0xAEDF, 0x04, 32).unwrap();
        assert_eq!(report.table_address, 0xAEE2);
        assert_eq!(report.table_index, 4);
        assert_eq!(report.static_targets, vec![0x8FE4, 0x8567, 0x9071, 0xAEEA]);
        assert_eq!(report.raw_targets, targets);
        assert_eq!(report.first_non_static_target, Some(0x53AE));
        assert_eq!(report.first_non_static_target_index, Some(4));
        assert_eq!(report.expected_target_pc, Some(0x53AE));
        assert_eq!(report.expected_target_region, Some("unmapped_open_bus"));
        assert_eq!(report.target_opcode, Some(0x53));
        assert_eq!(report.dispatch_outcome, "executed_unmapped_open_bus_target");
        assert_eq!(
            report.payload_outcome,
            "writable_execution_observed_not_controlled_payload"
        );
        assert_eq!(
            report.runtime.first_pc_escape.as_ref().map(|event| (
                event.source_pc,
                event.target_pc,
                event.target_region
            )),
            Some((0x8E16, 0x53AE, "unmapped_open_bus"))
        );
        assert_eq!(
            report
                .runtime
                .first_non_prg_execution
                .as_ref()
                .map(|event| (event.source_pc, event.opcode)),
            Some((0x53AE, 0x53))
        );
        assert_eq!(
            report
                .runtime
                .first_writable_execution
                .as_ref()
                .map(|event| (event.source_pc, event.target_pc, event.opcode)),
            Some((0x0000, 0x0000, 0x00))
        );

        let manifest = build_ace_candidate_manifest(&bytes).unwrap();
        assert_eq!(manifest.schema, ACE_CANDIDATE_MANIFEST_SCHEMA);
        assert_eq!(manifest.target.mapper, 0);
        assert!(manifest
            .sources
            .iter()
            .any(|source| source.source_variant == "smb1_fds"));
        let candidate = manifest
            .candidates
            .iter()
            .find(|candidate| candidate.raw_target == 0x53AE)
            .expect("synthetic NROM candidate");
        assert_eq!(candidate.target_region, "unmapped_open_bus");
        assert_eq!(candidate.target_kind, "unmapped_open_bus");
        assert_eq!(candidate.status, "requires_new_nrom_discovery");
        assert_eq!(candidate.promotion_verdict, "fail_closed_static_only");

        let mut wrong_target_bytes = bytes;
        let wrong_target_offset = prg_start + dispatch_offset + 3 + 4 * 2;
        wrong_target_bytes[wrong_target_offset..wrong_target_offset + 2]
            .copy_from_slice(&0x6000_u16.to_le_bytes());
        wrong_target_bytes[7] = 0x08;
        assert!(
            build_smb1_nrom_dispatch_probe_report(&wrong_target_bytes, 0xAEDF, 0x04, 32).is_err()
        );
        let manifest = build_ace_candidate_manifest(&wrong_target_bytes).unwrap();
        let no_prg_ram_candidate = manifest
            .candidates
            .iter()
            .find(|candidate| candidate.raw_target == 0x6000)
            .expect("synthetic NROM no-RAM candidate");
        assert_eq!(no_prg_ram_candidate.target_region, "unmapped_open_bus");
    }

    #[test]
    fn mapper40_probe_reports_wrapping_state_dispatch_to_ppu_registers() {
        let mut bytes = vec![0_u8; 16 + 4 * 16 * 1024 + 8 * 1024];
        bytes[0..4].copy_from_slice(b"NES\x1A");
        bytes[4] = 4;
        bytes[5] = 1;
        bytes[6] = 0x80;
        bytes[7] = 0x20;
        let prg_start = 16;
        for bank in 0..8 {
            let start = prg_start + bank * 0x2000;
            bytes[start..start + 0x2000].fill(u8::try_from(bank).unwrap_or_default());
        }
        let helper =
            StackDispatcher::TWO_POINTERS.assemble(StackDispatcherPointers::new(0x04, 0x06));
        let bank6 = prg_start + 6 * 0x2000;
        bytes[bank6 + 0x0C7D..bank6 + 0x0C7D + helper.len()].copy_from_slice(&helper);
        let call_offset = 0x1EB5;
        bytes[bank6 + call_offset..bank6 + call_offset + 3].copy_from_slice(&[0x20, 0x7D, 0x6C]);
        bytes[bank6 + call_offset + 3..bank6 + call_offset + 13]
            .copy_from_slice(&[0xC1, 0x7E, 0xE5, 0x7E, 0xDC, 0x7E, 0x3B, 0x7F, 0x60, 0x20]);

        let duplicate_enemy_scan = [
            // Find the first empty slot, with no upper bound, and mark it.
            0xA0, 0xFF, 0xC8, 0xB9, 0x0F, 0x00, 0xD0, 0xFA, // ldy, iny, lda, bne
            0x8C, 0xCF, 0x06, 0x8A, 0x09, 0x80, // sty, txa, ora
            0x99, 0x0F, 0x00, // sta
        ];
        let bank4 = prg_start + 4 * 0x2000;
        bytes[bank4 + 0x1186..bank4 + 0x1186 + duplicate_enemy_scan.len()]
            .copy_from_slice(&duplicate_enemy_scan);

        let report = build_mapper40_ace_probe_report(&bytes, 0x7EB5, 0x84, 32).unwrap();
        assert_eq!(report.table_address, 0x7EB8);
        assert_eq!(report.table_index, 4);
        assert_eq!(report.static_targets, vec![0x7EC1, 0x7EE5, 0x7EDC, 0x7F3B]);
        assert_eq!(
            report.raw_targets,
            vec![0x7EC1, 0x7EE5, 0x7EDC, 0x7F3B, 0x2060]
        );
        assert_eq!(report.first_non_static_target, Some(0x2060));
        assert_eq!(report.first_non_static_target_index, Some(4));
        assert_eq!(report.expected_target_pc, Some(0x2060));
        assert_eq!(report.expected_target_region, Some("ppu_registers"));
        assert_eq!(
            report.runtime.first_pc_escape.as_ref().map(|event| (
                event.source_pc,
                event.target_pc,
                event.target_region
            )),
            Some((0x6C8F, 0x2060, "ppu_registers"))
        );
        assert_eq!(
            report
                .runtime
                .first_non_prg_execution
                .as_ref()
                .map(|event| event.source_pc),
            Some(0x2060)
        );
        assert_eq!(report.runtime.status, "reached_ppu_register_dispatch");

        let manifest = build_ace_candidate_manifest(&bytes).unwrap();
        assert_eq!(manifest.target.mapper, 40);
        let candidate = manifest
            .candidates
            .iter()
            .find(|candidate| candidate.raw_target == 0x2060)
            .expect("synthetic Mapper 40 candidate");
        assert_eq!(candidate.target_region, "ppu_registers");
        assert_eq!(candidate.status, "requires_variant_specific_replay");
        assert_eq!(candidate.promotion_verdict, "fail_closed_static_only");
        assert!(manifest
            .candidates
            .iter()
            .all(|candidate| candidate.promotion_verdict == "fail_closed_static_only"));

        let chain = build_mapper40_ace_chain_report(&bytes, 32).unwrap();
        assert_eq!(chain.schema, "nes-mapper40-ace-chain");
        assert_eq!(chain.trigger_status, "synthetic_overrun_observed");
        assert_eq!(
            chain
                .first_overrun_write
                .as_ref()
                .map(|write| (write.address, write.value)),
            Some((0x0015, 0x80))
        );
        assert_eq!(chain.dispatch_target_region, "ppu_registers");
        assert_eq!(chain.payload_status, "uncontrolled_open_bus_or_io");
        assert_eq!(chain.promotion_verdict, "fail_closed_diagnostic_only");
    }
}
