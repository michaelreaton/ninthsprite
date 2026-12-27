//! Own-core ACE evidence for real replay/movie inputs.

use std::collections::BTreeMap;

use nes_cartridge::Cartridge;
use nes_core::{BusAccessKind, ExecutionEngine, NesMachine};
use nes_debugger::{
    trace_replay_execution_surface, ControlFlowTransferEvent, ControlFlowTransferReport,
    CpuAddressRegion, MapperTraceState, ReplayExecutionSurfaceBusEvent,
    ReplayExecutionSurfaceError, ReplayExecutionSurfaceEvent, ReplayExecutionSurfaceReport,
    StackTableDispatchEvent, StackTableDispatchFetchEvent, StackTableDispatchFollowupEvent,
    StackTableDispatchHistogramEntry, StackTableDispatchLevelHistogramEntry,
    StackTableDispatchReport, StackTableDispatchSiteHistogramEntry,
};
use serde::Serialize;

/// Stable schema identifier for replay ACE observations.
pub const ACE_REPLAY_SCHEMA: &str = "nes-ace-replay";

#[derive(Debug, Serialize)]
/// Serialized startup provenance in a replay ACE report.
pub struct AceReplayInitialStateReport {
    applied: &'static str,
    embedded_sha256: Option<String>,
}

#[derive(Debug, Serialize)]
/// Serialized execution transition in a replay ACE report.
pub struct AceReplayEventReport {
    input_frame: usize,
    instruction_index: u64,
    cpu_cycles: u64,
    ppu_frame: u64,
    scanline: u16,
    dot: u16,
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
/// Serialized CPU-bus access in a replay ACE report.
pub struct AceReplayBusEventReport {
    input_frame: usize,
    instruction_index: u64,
    cpu_cycles: u64,
    ppu_frame: u64,
    scanline: u16,
    dot: u16,
    address: u16,
    value: u8,
    kind: &'static str,
}

#[derive(Debug, Serialize)]
struct StackTableDispatchContextReport {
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
struct StackTableSelectorOriginReport {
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
    smb1_context: StackTableDispatchContextReport,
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
    selector_origin: StackTableSelectorOriginReport,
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
/// Serialized bounded runtime evidence in a replay ACE report.
pub struct AceReplayRuntimeReport {
    input_frames: usize,
    startup_frames: usize,
    startup_frames_applied: usize,
    input_frame_limit: Option<usize>,
    input_frames_executed: usize,
    instruction_limit_per_frame: u64,
    instructions_executed: u64,
    termination: &'static str,
    status: &'static str,
    ace_discovery_status: &'static str,
    speedrun_route_status: &'static str,
    region_instruction_counts: BTreeMap<&'static str, u64>,
    first_pc_escape: Option<AceReplayEventReport>,
    first_writable_execution: Option<AceReplayEventReport>,
    first_open_bus_execution: Option<AceReplayEventReport>,
    first_non_prg_execution: Option<AceReplayEventReport>,
    first_write: Option<AceReplayBusEventReport>,
    bus_accesses: Vec<AceReplayBusEventReport>,
    samples: Vec<AceReplayEventReport>,
    stack_table_dispatches: StackTableDispatchRuntimeReport,
    control_flow_transfers: ControlFlowTransferRuntimeReport,
}

/// Versioned machine-readable ACE evidence for a real replay source.
#[derive(Debug, Serialize)]
pub struct AceReplayReport {
    /// Stable report family.
    pub schema: &'static str,
    /// Schema version for downstream AI consumers.
    pub schema_version: u32,
    /// Raw loaded ROM SHA-256.
    pub rom_sha256: String,
    /// Raw source movie SHA-256.
    pub source_sha256: String,
    /// Source container format.
    pub movie_format: &'static str,
    /// Legality policy actually bound to the normalized replay.
    pub legality_mode: &'static str,
    /// Startup provenance retained from the source loader.
    pub initial_state_provenance: AceReplayInitialStateReport,
    /// Bounded own-core runtime evidence.
    pub runtime: AceReplayRuntimeReport,
    /// Prevents interpreting this as a speedrun or ACE promotion result.
    pub applicability: &'static str,
    /// Route-independent discovery status for the bounded replay evidence.
    pub ace_discovery_status: &'static str,
    /// Speedrun timing/promotion is not evaluated by this report.
    pub speedrun_route_status: &'static str,
    /// Normal debugger policy remains fail-closed outside cartridge PRG.
    pub ordinary_debugger_policy: &'static str,
}

/// Replay one normalized source movie and build an own-core ACE report.
pub fn build_ace_replay_report(
    rom_bytes: &[u8],
    loaded: &crate::LoadedMovie,
    instruction_limit_per_frame: u64,
    input_frame_limit: Option<usize>,
) -> Result<AceReplayReport, String> {
    build_ace_replay_report_with_engine(
        rom_bytes,
        loaded,
        instruction_limit_per_frame,
        input_frame_limit,
        ExecutionEngine::Interpreter,
    )
}

/// Replay one normalized source movie with a selected CPU engine and build an
/// own-core ACE report.
pub fn build_ace_replay_report_with_engine(
    rom_bytes: &[u8],
    loaded: &crate::LoadedMovie,
    instruction_limit_per_frame: u64,
    input_frame_limit: Option<usize>,
    execution_engine: ExecutionEngine,
) -> Result<AceReplayReport, String> {
    let cartridge = Cartridge::from_bytes(rom_bytes).map_err(|error| error.to_string())?;
    let mut machine = NesMachine::new(cartridge).map_err(|error| error.to_string())?;
    machine
        .set_execution_engine(execution_engine)
        .map_err(|error| error.to_string())?;
    let rom_sha256 = nes_cartridge::sha256::sha256(rom_bytes);
    let runtime = trace_replay_execution_surface(
        &mut machine,
        &loaded.replay,
        &rom_sha256,
        instruction_limit_per_frame,
        input_frame_limit,
    )
    .map_err(|error| match error {
        ReplayExecutionSurfaceError::Replay(replay_error) => replay_error.to_string(),
        ReplayExecutionSurfaceError::ZeroInstructionLimit => {
            "replay execution-surface instruction limit must be positive".to_string()
        }
    })?;

    Ok(AceReplayReport {
        schema: ACE_REPLAY_SCHEMA,
        schema_version: 10,
        rom_sha256: Cartridge::compute_sha256(rom_bytes),
        source_sha256: hex_bytes(&loaded.source_sha256),
        movie_format: movie_format_label(loaded.format),
        legality_mode: legality_mode_label(loaded.replay.header.legality_mode),
        initial_state_provenance: initial_state_report(&loaded.initial_state_provenance),
        runtime: runtime_report(&runtime),
        applicability: "diagnostic_only_clean_reset_replay_observation",
        ace_discovery_status: replay_discovery_status(&runtime),
        speedrun_route_status: "not_evaluated_by_ace_replay",
        ordinary_debugger_policy: "unchanged_fail_closed_before_non_cartridge_fetch",
    })
}

impl AceReplayReport {
    /// Return a compact human-readable summary while the JSON remains the
    /// machine/AI contract.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "schema={} schema_version={} movie_format={} rom_sha256={} source_sha256={} \
             input_frames={} executed_frames={} instructions={} termination={} status={} \
             first_pc_escape={} first_writable_execution={} first_open_bus_execution={} \
             dispatches={} level_dispatch_identities={} level_dispatch_identities_omitted={} \
             post_dispatch_followups={} post_dispatch_followups_omitted={} post_dispatch_followups_unobserved={} \
             dispatch_sites={} dispatch_sites_omitted={} \
             control_flow_transfers={} ace_discovery_status={} speedrun_route_status={} legality={} applicability={}",
            self.schema,
            self.schema_version,
            self.movie_format,
            self.rom_sha256,
            self.source_sha256,
            self.runtime.input_frames,
            self.runtime.input_frames_executed,
            self.runtime.instructions_executed,
            self.runtime.termination,
            self.runtime.status,
            self.runtime.first_pc_escape.is_some(),
            self.runtime.first_writable_execution.is_some(),
            self.runtime.first_open_bus_execution.is_some(),
            self.runtime.stack_table_dispatches.total_dispatches,
            self.runtime
                .stack_table_dispatches
                .level_identity_histogram
                .len(),
            self.runtime
                .stack_table_dispatches
                .level_identity_histogram_omitted_events,
            self.runtime.stack_table_dispatches.post_dispatch_followups.len(),
            self.runtime
                .stack_table_dispatches
                .post_dispatch_followups_omitted_events,
            self.runtime
                .stack_table_dispatches
                .post_dispatch_followups_unobserved,
            self.runtime.stack_table_dispatches.site_histogram.len(),
            self.runtime.stack_table_dispatches.site_histogram_omitted_events,
            self.runtime.control_flow_transfers.total_transfers,
            self.ace_discovery_status,
            self.speedrun_route_status,
            self.legality_mode,
            self.applicability,
        )
    }
}

fn runtime_report(runtime: &ReplayExecutionSurfaceReport) -> AceReplayRuntimeReport {
    let status = if runtime.first_writable_execution.is_some() {
        "writable_non_prg_execution_observed"
    } else if runtime.first_open_bus_execution.is_some() {
        "unmapped_open_bus_execution_observed"
    } else if runtime.first_pc_escape.is_some() {
        "non_prg_execution_observed"
    } else {
        "prg_only_observed"
    };
    AceReplayRuntimeReport {
        input_frames: runtime.input_frames,
        startup_frames: runtime.startup_frames,
        startup_frames_applied: runtime.startup_frames_applied,
        input_frame_limit: runtime.input_frame_limit,
        input_frames_executed: runtime.input_frames_executed,
        instruction_limit_per_frame: runtime.instruction_limit_per_frame,
        instructions_executed: runtime.instructions_executed,
        termination: runtime.termination.label(),
        status,
        ace_discovery_status: replay_discovery_status(runtime),
        speedrun_route_status: "not_evaluated_by_ace_replay",
        region_instruction_counts: region_counts(runtime.region_instruction_counts),
        first_pc_escape: runtime.first_pc_escape.as_ref().map(event_report),
        first_writable_execution: runtime.first_writable_execution.as_ref().map(event_report),
        first_open_bus_execution: runtime.first_open_bus_execution.as_ref().map(event_report),
        first_non_prg_execution: runtime.first_non_prg_execution.as_ref().map(event_report),
        first_write: runtime.first_write.as_ref().map(bus_event_report),
        bus_accesses: runtime.bus_accesses.iter().map(bus_event_report).collect(),
        samples: runtime.samples.iter().map(event_report).collect(),
        stack_table_dispatches: stack_table_dispatch_report(&runtime.stack_table_dispatches),
        control_flow_transfers: control_flow_transfer_report(&runtime.control_flow_transfers),
    }
}

fn replay_discovery_status(runtime: &ReplayExecutionSurfaceReport) -> &'static str {
    if runtime.first_writable_execution.is_some() {
        "writable_code_execution_observed"
    } else if runtime.first_pc_escape.is_some() {
        "pc_escape_only"
    } else {
        "not_found_in_bounded_replay"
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
        smb1_context: StackTableDispatchContextReport {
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
        selector_origin: StackTableSelectorOriginReport {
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

fn event_report(event: &ReplayExecutionSurfaceEvent) -> AceReplayEventReport {
    AceReplayEventReport {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        ppu_frame: event.ppu_frame,
        scanline: event.scanline,
        dot: event.dot,
        source_pc: event.source_pc,
        target_pc: event.target_pc,
        source_region: event.source_region.label(),
        target_region: event.target_region.label(),
        opcode: event.opcode,
        mapper: mapper_trace_report(event.mapper),
    }
}

fn mapper_trace_report(state: MapperTraceState) -> MapperTraceReport {
    MapperTraceReport {
        mapper_id: state.mapper_id,
        prg_bank: state.prg_bank,
        irq_enabled: state.irq_enabled,
        irq_pending: state.irq_pending,
        irq_counter: state.irq_counter,
    }
}

fn bus_event_report(event: &ReplayExecutionSurfaceBusEvent) -> AceReplayBusEventReport {
    AceReplayBusEventReport {
        input_frame: event.input_frame,
        instruction_index: event.instruction_index,
        cpu_cycles: event.cpu_cycles,
        ppu_frame: event.ppu_frame,
        scanline: event.scanline,
        dot: event.dot,
        address: event.address,
        value: event.value,
        kind: match event.kind {
            BusAccessKind::Read => "read",
            BusAccessKind::Write => "write",
        },
    }
}

fn region_counts(counts: [u64; 6]) -> BTreeMap<&'static str, u64> {
    [
        CpuAddressRegion::InternalRam,
        CpuAddressRegion::PpuRegisters,
        CpuAddressRegion::ApuIo,
        CpuAddressRegion::Unmapped,
        CpuAddressRegion::PrgRam,
        CpuAddressRegion::CartridgePrg,
    ]
    .into_iter()
    .map(|region| (region.label(), counts[region.index()]))
    .collect()
}

fn movie_format_label(format: crate::MovieFormat) -> &'static str {
    match format {
        crate::MovieFormat::NesReplay => "nesreplay",
        crate::MovieFormat::Fm2 => "fm2",
        crate::MovieFormat::Bk2 => "bk2",
        crate::MovieFormat::Fm3 => "fm3_registered_only",
        crate::MovieFormat::Fcm => "fcm",
        crate::MovieFormat::Fmv => "fmv_registered_only",
        crate::MovieFormat::Vmv => "vmv_registered_only",
        crate::MovieFormat::Lsmv => "lsmv_registered_only",
        crate::MovieFormat::Bkm => "bkm_registered_only",
    }
}

fn legality_mode_label(mode: nes_core::LegalityMode) -> &'static str {
    match mode {
        nes_core::LegalityMode::StrictNoContradictoryDirections => {
            "strict_no_contradictory_directions"
        }
        nes_core::LegalityMode::Permissive => "permissive_diagnostic",
    }
}

fn initial_state_report(provenance: &crate::InitialStateProvenance) -> AceReplayInitialStateReport {
    AceReplayInitialStateReport {
        applied: match provenance.applied {
            crate::AppliedInitialState::CleanReset => "clean_reset",
            crate::AppliedInitialState::AppliedStateSha256(_) => "applied_state_sha256",
        },
        embedded_sha256: provenance.embedded_sha256.as_ref().map(hex_bytes),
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
