//! Bounded own-core SMB1 parser/object lineage tracing.
//!
//! This diagnostic observer follows selected internal-RAM writes until the
//! first later read of the same address. It is deliberately narrower than a
//! full instruction log: it retains only the parser, timer/course, mode-task,
//! collision, and six object-slot fields that are useful for distinguishing a
//! rare collision route from an ordinary timing change or an ACE precursor.
//! It never changes emulator semantics and never treats a static relationship
//! as a runtime discovery.

use std::fmt::Write as _;

use nes_core::{BusAccessKind, CpuStep, NesMachine, Operation, Replay, ReplayError};
use serde::Serialize;

use crate::frame_driver::{run_frame_with_phase, FrameDriverConfig, FramePhaseSummary};
use crate::smb1::{
    Smb1CourseIdentity, Smb1EnemySlotState, Smb1FrameState, Smb1InitialStateProvenance,
    Smb1ObjectEvidence, AREA_NUMBER, AREA_TYPE, ENEMY_COLLISION_BITS, ENEMY_FLAG, ENEMY_ID,
    ENEMY_PAGE, ENEMY_REL_X, ENEMY_REL_Y, ENEMY_STATE, ENEMY_X, ENEMY_X_SPEED, ENEMY_Y,
    ENEMY_Y_HIGH, ENEMY_Y_SPEED, LEVEL_NUMBER, OPER_MODE_TASK, WORLD_NUMBER,
};
use crate::smb1_trace::{Smb1TraceError, Smb1TraceOptions};

/// Stable report schema for the opt-in parser/object lineage trace.
pub const SMB1_LINEAGE_TRACE_SCHEMA: &str = "nes-smb1-lineage-trace";
/// Current schema version for [`Smb1LineageTraceReport`].
pub const SMB1_LINEAGE_TRACE_SCHEMA_VERSION: u32 = 3;
/// Maximum retained writer/first-consumer events.
pub const MAX_SMB1_LINEAGE_EVENTS: usize = 256;
/// Maximum retained events for one course identity, preventing startup or a
/// busy level from consuming the entire bounded event list.
pub const MAX_SMB1_LINEAGE_EVENTS_PER_COURSE: usize = 8;
/// Maximum distinct course identities retained in one report.
pub const MAX_SMB1_LINEAGE_COURSES: usize = 64;

// Keep these ranges in ascending address order. `target_for_address` assigns
// private fixed-array offsets from this declaration order; adding the
// AreaPointer target therefore intentionally bumps the lineage schema and
// every later target offset rather than creating a non-monotonic index map.
const PARSER_RANGES: [(u16, u16); 6] = [
    (0x0720, 0x0729),
    (0x0730, 0x0733),
    (0x0741, 0x0745),
    (0x0750, 0x0750),
    (0x0751, 0x0759),
    (0x0760, 0x0769),
];
const TIMER_RANGES: [(u16, u16); 2] = [(0x0747, 0x0747), (0x0776, 0x0779)];
const COURSE_ADDRESSES: [u16; 4] = [AREA_TYPE, WORLD_NUMBER, AREA_NUMBER, LEVEL_NUMBER];
const COLLISION_RANGES: [(u16, u16); 2] = [(0x0704, 0x0704), (0x070F, 0x0719)];
const OBJECT_FIELDS: [(u16, Smb1LineageField); 12] = [
    (ENEMY_FLAG, Smb1LineageField::ObjectActive),
    (ENEMY_ID, Smb1LineageField::ObjectId),
    (ENEMY_STATE, Smb1LineageField::ObjectState),
    (ENEMY_X_SPEED, Smb1LineageField::ObjectXSpeed),
    (ENEMY_PAGE, Smb1LineageField::ObjectPage),
    (ENEMY_X, Smb1LineageField::ObjectX),
    (ENEMY_Y_SPEED, Smb1LineageField::ObjectYSpeed),
    (ENEMY_Y_HIGH, Smb1LineageField::ObjectYHigh),
    (ENEMY_Y, Smb1LineageField::ObjectY),
    (ENEMY_REL_X, Smb1LineageField::ObjectRelativeX),
    (ENEMY_REL_Y, Smb1LineageField::ObjectRelativeY),
    (ENEMY_COLLISION_BITS, Smb1LineageField::ObjectCollisionBits),
];

const PARSER_TARGET_COUNT: usize = 39;
const TIMER_TARGET_COUNT: usize = 5;
const COURSE_TARGET_COUNT: usize = COURSE_ADDRESSES.len();
const MODE_TASK_TARGET_COUNT: usize = 1;
const COLLISION_TARGET_COUNT: usize = 12;
const OBJECT_TARGET_COUNT: usize = OBJECT_FIELDS.len() * 6;
const MAX_LINEAGE_TARGETS: usize = PARSER_TARGET_COUNT
    + TIMER_TARGET_COUNT
    + COURSE_TARGET_COUNT
    + MODE_TASK_TARGET_COUNT
    + COLLISION_TARGET_COUNT
    + OBJECT_TARGET_COUNT;

/// Broad producer/consumer family for one selected RAM address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum Smb1LineageDomain {
    Parser,
    Timer,
    CourseState,
    ModeTask,
    CollisionLatch,
    ObjectSlot,
}

/// Stable semantic label for one selected address family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum Smb1LineageField {
    ParserRam,
    FrameRuleTimer,
    CourseIdentity,
    OperModeTask,
    CollisionRam,
    ObjectActive,
    ObjectId,
    ObjectState,
    ObjectXSpeed,
    ObjectPage,
    ObjectX,
    ObjectYSpeed,
    ObjectYHigh,
    ObjectY,
    ObjectRelativeX,
    ObjectRelativeY,
    ObjectCollisionBits,
}

/// Conservative control-flow class observed after a selected value's first
/// later read. This is a downstream context hint, not proof that the value
/// controlled the transfer or that execution escaped cartridge PRG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1LineageControlFlowKind {
    /// Conditional branch instruction.
    Branch,
    /// Absolute or indirect jump instruction.
    Jmp,
    /// Subroutine call instruction.
    Jsr,
    /// Subroutine return instruction.
    Rts,
    /// Interrupt return instruction.
    Rti,
    /// Software interrupt instruction.
    Brk,
}

/// Address identity retained on every lineage event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1LineageTarget {
    /// CPU address after internal-RAM mirroring is normalized.
    pub address: u16,
    /// Producer/consumer family.
    pub domain: Smb1LineageDomain,
    /// Stable field label.
    pub field: Smb1LineageField,
    /// Object slot for object fields, otherwise absent.
    pub slot: Option<u8>,
}

/// Internal SMB1 state retained at a writer or first-reader point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1LineagePoint {
    /// Absolute own-core PPU frame after the instruction.
    pub frame: u64,
    /// Source input record that produced this instruction, if applicable.
    pub source_frame: Option<usize>,
    /// Own-core instruction counter after the instruction.
    pub instruction_index: u64,
    /// CPU PC before the instruction.
    pub pc: u16,
    /// Opcode byte.
    pub opcode: u8,
    /// Bus address as observed, including any internal-RAM mirror.
    pub bus_address: u16,
    /// Value written or read.
    pub value: u8,
    /// Previous selected-address value for a writer, absent for a reader.
    pub previous_value: Option<u8>,
    /// Whether the first read was also an instruction fetch at the current PC.
    pub instruction_fetch: bool,
    /// Typed SMB1 state at the point; no rendered pixels are included.
    pub state: Smb1FrameState,
    /// Relevant object-slot state when the target is an object field.
    pub slot_state: Option<Smb1EnemySlotState>,
}

/// First control-flow instruction observed after a selected value's first
/// later read. The field deliberately carries only fixed-width typed state;
/// it is not an instruction trace or an ACE promotion signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1LineageControlFlow {
    /// Absolute own-core PPU frame after the instruction.
    pub frame: u64,
    /// Source input record that produced this instruction, if applicable.
    pub source_frame: Option<usize>,
    /// Own-core instruction counter after the instruction.
    pub instruction_index: u64,
    /// CPU PC before the instruction.
    pub pc: u16,
    /// Opcode byte.
    pub opcode: u8,
    /// CPU PC after the instruction and any interrupt handoff.
    pub target_pc: u16,
    /// Number of completed instructions after the first consumer.
    pub instruction_distance: u64,
    /// Conservative control-flow class.
    pub kind: Smb1LineageControlFlowKind,
    /// Whether a conditional branch was taken.
    pub branch_taken: bool,
    /// Typed SMB1 state at the point; no rendered pixels are included.
    pub state: Smb1FrameState,
}

/// One selected write and its first later consumer, if observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1LineageEvent {
    /// Selected internal-RAM field.
    pub target: Smb1LineageTarget,
    /// Producer write evidence.
    pub writer: Smb1LineagePoint,
    /// First later read of the same normalized address, if observed in the
    /// retained execution prefix.
    pub first_consumer: Option<Smb1LineagePoint>,
    /// First control-flow instruction after the first consumer, if observed.
    /// This does not prove data dependence or arbitrary code execution.
    pub first_control_flow: Option<Smb1LineageControlFlow>,
}

/// Per-domain write counts retained for AI prioritization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[allow(missing_docs)]
pub struct Smb1LineageDomainCounts {
    pub parser_writes: u32,
    pub timer_writes: u32,
    pub course_state_writes: u32,
    pub mode_task_writes: u32,
    pub collision_latch_writes: u32,
    pub object_slot_writes: u32,
}

impl Smb1LineageDomainCounts {
    fn observe(&mut self, domain: Smb1LineageDomain) {
        match domain {
            Smb1LineageDomain::Parser => self.parser_writes = self.parser_writes.saturating_add(1),
            Smb1LineageDomain::Timer => self.timer_writes = self.timer_writes.saturating_add(1),
            Smb1LineageDomain::CourseState => {
                self.course_state_writes = self.course_state_writes.saturating_add(1);
            }
            Smb1LineageDomain::ModeTask => {
                self.mode_task_writes = self.mode_task_writes.saturating_add(1);
            }
            Smb1LineageDomain::CollisionLatch => {
                self.collision_latch_writes = self.collision_latch_writes.saturating_add(1);
            }
            Smb1LineageDomain::ObjectSlot => {
                self.object_slot_writes = self.object_slot_writes.saturating_add(1);
            }
        }
    }
}

/// Aggregate selected-address evidence grouped by one SMB1 course identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[allow(missing_docs)]
pub struct Smb1LineageCourseEvidence {
    pub course: Smb1CourseIdentity,
    pub writes_observed: u32,
    pub first_consumers_observed: u32,
    pub first_consumer_instruction_fetches: u32,
    pub retained_events: u16,
    pub retained_domain_mask: u8,
    pub downstream_control_flow_observed: u32,
    pub object_slot_write_mask: u8,
    pub object_field_write_mask: u16,
    pub domain_counts: Smb1LineageDomainCounts,
}

impl Default for Smb1LineageCourseEvidence {
    fn default() -> Self {
        Self {
            course: Smb1CourseIdentity {
                world: u8::MAX,
                level: u8::MAX,
                area: u8::MAX,
                area_type: u8::MAX,
            },
            writes_observed: 0,
            first_consumers_observed: 0,
            first_consumer_instruction_fetches: 0,
            retained_events: 0,
            retained_domain_mask: 0,
            downstream_control_flow_observed: 0,
            object_slot_write_mask: 0,
            object_field_write_mask: 0,
            domain_counts: Smb1LineageDomainCounts::default(),
        }
    }
}

/// Bounded aggregate evidence for one lineage trace.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Smb1LineageSummary {
    /// Total selected-address writes in the executed prefix.
    pub writes_observed: u32,
    /// First later reads observed after selected-address writes.
    pub first_consumers_observed: u32,
    /// Selected writes that were overwritten or ended without a first read.
    pub writes_without_first_consumer: u32,
    /// First-consumer reads that were instruction fetches from a selected
    /// internal-RAM address. This is a diagnostic ACE-adjacent signal only.
    pub first_consumer_instruction_fetches: u32,
    /// Retained events whose first consumer was followed by a control-flow
    /// instruction in the bounded execution prefix.
    pub downstream_control_flow_observed: u32,
    /// Number of retained events replaced to maintain per-course domain
    /// coverage instead of chronological bias.
    pub retained_event_replacements: u32,
    /// Number of distinct selected addresses that were written.
    pub distinct_targets_observed: u16,
    /// Object slots that received at least one selected write.
    pub object_slot_write_mask: u8,
    /// Object fields that received at least one selected write.
    pub object_field_write_mask: u16,
    /// Bounded event-list overflow indicator.
    pub events_truncated: bool,
    /// Per-domain write counts.
    pub domain_counts: Smb1LineageDomainCounts,
}

/// Replay provenance and execution bounds for a lineage trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[allow(missing_docs)]
pub struct Smb1LineageRunMetadata {
    pub source_sha256: String,
    pub source_initial_state_sha256: Option<String>,
    pub initial_state_provenance: Smb1InitialStateProvenance,
    pub input_frames: usize,
    pub input_stream_sha256: String,
    pub startup_frame_count: u16,
    pub ram_init_mode: String,
    pub legality_mode: String,
    pub frame_phase: FramePhaseSummary,
    pub captured_events: usize,
    pub source_exhausted: bool,
    pub last_absolute_frame: u64,
}

/// Bounded own-core parser/object lineage report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[allow(missing_docs)]
pub struct Smb1LineageTraceReport {
    pub schema: &'static str,
    pub schema_version: u32,
    pub profile_version: u32,
    pub start_frame: u64,
    pub end_frame: u64,
    pub requested_frames: usize,
    pub metadata: Smb1LineageRunMetadata,
    /// Distinct course identities encountered in the executed prefix.
    pub courses: Vec<Smb1CourseIdentity>,
    /// Aggregate parser/object evidence keyed by course identity.
    pub course_evidence: Vec<Smb1LineageCourseEvidence>,
    pub courses_truncated: bool,
    pub summary: Smb1LineageSummary,
    pub events: Vec<Smb1LineageEvent>,
}

#[derive(Debug, Clone, Copy, Default)]
struct PendingLineage {
    writer: Option<Smb1LineagePoint>,
    event_index: Option<usize>,
    first_consumer_seen: bool,
    control_flow_seen: bool,
}

struct LineageSnapshot {
    frame: u64,
    instruction_index: u64,
    state: Smb1FrameState,
    object_evidence: Smb1ObjectEvidence,
}

impl LineageSnapshot {
    fn from_machine(machine: &NesMachine) -> Self {
        Self {
            frame: machine.state.ppu.frame,
            instruction_index: machine.state.cpu.instructions,
            state: Smb1FrameState::from_machine(machine),
            object_evidence: Smb1ObjectEvidence::from_machine(machine),
        }
    }
}

struct LineageTracker {
    start_frame: u64,
    end_frame: u64,
    last_values: [u8; MAX_LINEAGE_TARGETS],
    pending: Box<[PendingLineage]>,
    observed_targets: [bool; MAX_LINEAGE_TARGETS],
    events: Vec<Smb1LineageEvent>,
    courses: Vec<Smb1CourseIdentity>,
    course_evidence: Vec<Smb1LineageCourseEvidence>,
    courses_truncated: bool,
    summary: Smb1LineageSummary,
}

impl LineageTracker {
    fn new(machine: &NesMachine, start_frame: u64, end_frame: u64) -> Self {
        let mut last_values = [0_u8; MAX_LINEAGE_TARGETS];
        for address in 0..=0x07ff {
            if let Some((index, target)) = target_for_address(address) {
                last_values[index] = machine.peek_cpu(target.address);
            }
        }
        Self {
            start_frame,
            end_frame,
            last_values,
            pending: vec![PendingLineage::default(); MAX_LINEAGE_TARGETS].into_boxed_slice(),
            observed_targets: [false; MAX_LINEAGE_TARGETS],
            events: Vec::with_capacity(MAX_SMB1_LINEAGE_EVENTS),
            courses: Vec::with_capacity(MAX_SMB1_LINEAGE_COURSES),
            course_evidence: Vec::with_capacity(MAX_SMB1_LINEAGE_COURSES),
            courses_truncated: false,
            summary: Smb1LineageSummary::default(),
        }
    }

    fn observe(&mut self, machine: &NesMachine, step: CpuStep, source_frame: Option<usize>) {
        let has_target_access = machine
            .last_accesses
            .iter()
            .any(|access| target_for_address(access.address).is_some());
        if has_target_access {
            let snapshot = LineageSnapshot::from_machine(machine);
            for access in machine.last_accesses.iter().copied() {
                let Some((index, target)) = target_for_address(access.address) else {
                    continue;
                };
                if access.kind == BusAccessKind::Write {
                    self.observe_write(
                        &snapshot,
                        step,
                        source_frame,
                        index,
                        target,
                        access.address,
                        access.value,
                    );
                } else if access.kind == BusAccessKind::Read {
                    self.observe_read(
                        &snapshot,
                        step,
                        source_frame,
                        index,
                        target,
                        access.address,
                        access.value,
                    );
                }
            }
        }
        self.observe_control_flow(machine, step, source_frame);
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_write(
        &mut self,
        snapshot: &LineageSnapshot,
        step: CpuStep,
        source_frame: Option<usize>,
        index: usize,
        target: Smb1LineageTarget,
        bus_address: u16,
        value: u8,
    ) {
        let previous_pending = self.pending[index];
        if previous_pending.writer.is_some() && !previous_pending.first_consumer_seen {
            self.summary.writes_without_first_consumer =
                self.summary.writes_without_first_consumer.saturating_add(1);
        }
        let previous_value = self.last_values[index];
        let point = Self::point(
            snapshot,
            step,
            source_frame,
            bus_address,
            value,
            false,
            Some(previous_value),
            target,
        );
        self.observe_course_write(point.state, target);
        let event_index = if self.in_window(point.frame) {
            let event = Smb1LineageEvent {
                target,
                writer: point,
                first_consumer: None,
                first_control_flow: None,
            };
            self.push_event(&event, course_identity(point.state))
        } else {
            None
        };
        self.pending[index] = PendingLineage {
            writer: Some(point),
            event_index,
            first_consumer_seen: false,
            control_flow_seen: false,
        };
        self.last_values[index] = value;

        self.summary.writes_observed = self.summary.writes_observed.saturating_add(1);
        self.summary.domain_counts.observe(target.domain);
        if !self.observed_targets[index] {
            self.observed_targets[index] = true;
            self.summary.distinct_targets_observed =
                self.summary.distinct_targets_observed.saturating_add(1);
        }
        if let Some(slot) = target.slot {
            self.summary.object_slot_write_mask |= 1_u8 << slot;
        }
        self.summary.object_field_write_mask |= lineage_object_field_mask(target.field);
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_read(
        &mut self,
        snapshot: &LineageSnapshot,
        step: CpuStep,
        source_frame: Option<usize>,
        index: usize,
        target: Smb1LineageTarget,
        bus_address: u16,
        value: u8,
    ) {
        let instruction_index = snapshot.instruction_index;
        let pending = self.pending[index];
        let Some(writer) = pending.writer else {
            return;
        };
        if pending.first_consumer_seen || writer.instruction_index >= instruction_index {
            return;
        }
        let instruction_fetch = bus_address == step.pc_before;
        let point = Self::point(
            snapshot,
            step,
            source_frame,
            bus_address,
            value,
            instruction_fetch,
            None,
            target,
        );
        self.observe_course_consumer(point.state, instruction_fetch);
        self.pending[index].first_consumer_seen = true;
        self.summary.first_consumers_observed =
            self.summary.first_consumers_observed.saturating_add(1);
        if instruction_fetch {
            self.summary.first_consumer_instruction_fetches = self
                .summary
                .first_consumer_instruction_fetches
                .saturating_add(1);
        }
        if let Some(event_index) = pending.event_index {
            if let Some(event) = self.events.get_mut(event_index) {
                event.first_consumer = Some(point);
                return;
            }
        }
        if self.in_window(point.frame) {
            let event = Smb1LineageEvent {
                target,
                writer,
                first_consumer: Some(point),
                first_control_flow: None,
            };
            self.pending[index].event_index = self.push_event(&event, course_identity(point.state));
        }
    }

    fn observe_control_flow(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        source_frame: Option<usize>,
    ) {
        let Some(kind) = lineage_control_flow_kind(step.info.operation) else {
            return;
        };
        let instruction_index = machine.state.cpu.instructions;
        let mut snapshot = None;
        for index in 0..self.pending.len() {
            let pending = self.pending[index];
            if !pending.first_consumer_seen || pending.control_flow_seen {
                continue;
            }
            let Some(event_index) = pending.event_index else {
                self.pending[index].control_flow_seen = true;
                continue;
            };
            let Some(event) = self.events.get(event_index) else {
                self.pending[index].control_flow_seen = true;
                continue;
            };
            let Some(first_consumer) = event.first_consumer else {
                continue;
            };
            if first_consumer.instruction_index >= instruction_index {
                continue;
            }
            let snapshot_ref =
                snapshot.get_or_insert_with(|| LineageSnapshot::from_machine(machine));
            let control_flow = Smb1LineageControlFlow {
                frame: snapshot_ref.frame,
                source_frame,
                instruction_index,
                pc: step.pc_before,
                opcode: step.opcode,
                target_pc: step.pc_after,
                instruction_distance: instruction_index
                    .saturating_sub(first_consumer.instruction_index),
                kind,
                branch_taken: step.branch_taken,
                state: snapshot_ref.state,
            };
            self.pending[index].control_flow_seen = true;
            let mut course = None;
            if let Some(event) = self.events.get_mut(event_index) {
                if event.first_control_flow.is_none() {
                    event.first_control_flow = Some(control_flow);
                    course = course_identity(control_flow.state);
                    self.summary.downstream_control_flow_observed = self
                        .summary
                        .downstream_control_flow_observed
                        .saturating_add(1);
                }
            }
            if let Some(course) = course {
                self.observe_course_control_flow(course);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn point(
        snapshot: &LineageSnapshot,
        step: CpuStep,
        source_frame: Option<usize>,
        bus_address: u16,
        value: u8,
        instruction_fetch: bool,
        previous_value: Option<u8>,
        target: Smb1LineageTarget,
    ) -> Smb1LineagePoint {
        let slot_state = target.slot.and_then(|slot| {
            snapshot
                .object_evidence
                .enemy_slots
                .get(usize::from(slot))
                .copied()
        });
        Smb1LineagePoint {
            frame: snapshot.frame,
            source_frame,
            instruction_index: snapshot.instruction_index,
            pc: step.pc_before,
            opcode: step.opcode,
            bus_address,
            value,
            previous_value,
            instruction_fetch,
            state: snapshot.state,
            slot_state,
        }
    }

    fn observe_course_index(&mut self, state: Smb1FrameState) -> Option<usize> {
        let course = course_identity(state)?;
        if let Some(index) = self
            .courses
            .iter()
            .position(|candidate| *candidate == course)
        {
            return Some(index);
        }
        if self.courses.len() >= MAX_SMB1_LINEAGE_COURSES {
            self.courses_truncated = true;
            return None;
        }
        self.courses.push(course);
        self.course_evidence.push(Smb1LineageCourseEvidence {
            course,
            ..Smb1LineageCourseEvidence::default()
        });
        Some(self.courses.len() - 1)
    }

    fn observe_course_write(&mut self, state: Smb1FrameState, target: Smb1LineageTarget) {
        let Some(index) = self.observe_course_index(state) else {
            return;
        };
        let evidence = &mut self.course_evidence[index];
        evidence.writes_observed = evidence.writes_observed.saturating_add(1);
        evidence.domain_counts.observe(target.domain);
        if let Some(slot) = target.slot {
            evidence.object_slot_write_mask |= 1_u8 << slot;
        }
        evidence.object_field_write_mask |= lineage_object_field_mask(target.field);
    }

    fn observe_course_consumer(&mut self, state: Smb1FrameState, instruction_fetch: bool) {
        let Some(index) = self.observe_course_index(state) else {
            return;
        };
        let evidence = &mut self.course_evidence[index];
        evidence.first_consumers_observed = evidence.first_consumers_observed.saturating_add(1);
        if instruction_fetch {
            evidence.first_consumer_instruction_fetches = evidence
                .first_consumer_instruction_fetches
                .saturating_add(1);
        }
    }

    fn observe_course_control_flow(&mut self, course: Smb1CourseIdentity) {
        let Some(index) = self
            .courses
            .iter()
            .position(|candidate| *candidate == course)
        else {
            return;
        };
        self.course_evidence[index].downstream_control_flow_observed = self.course_evidence[index]
            .downstream_control_flow_observed
            .saturating_add(1);
    }

    fn push_event(
        &mut self,
        event: &Smb1LineageEvent,
        course: Option<Smb1CourseIdentity>,
    ) -> Option<usize> {
        let Some(course) = course else {
            self.summary.events_truncated = true;
            return None;
        };
        let Some(course_index) = self
            .courses
            .iter()
            .position(|candidate| *candidate == course)
        else {
            self.summary.events_truncated = true;
            return None;
        };
        if usize::from(self.course_evidence[course_index].retained_events)
            < MAX_SMB1_LINEAGE_EVENTS_PER_COURSE
            && self.events.len() < MAX_SMB1_LINEAGE_EVENTS
        {
            self.events.push(*event);
            self.course_evidence[course_index].retained_events = self.course_evidence[course_index]
                .retained_events
                .saturating_add(1);
            self.course_evidence[course_index].retained_domain_mask |=
                lineage_domain_mask(event.target.domain);
            return Some(self.events.len() - 1);
        }

        // Once a course reaches its cap, replace the oldest event from a
        // duplicated domain when the new event contributes a domain that is
        // not represented. This removes chronological parser bias while
        // keeping the event list fixed-width and deterministic.
        let new_domain = event.target.domain;
        let mut domain_counts = [0_u8; 6];
        let mut represented = 0_u8;
        let target_already_retained = self.events.iter().any(|retained| {
            course_identity(retained.writer.state) == Some(course)
                && retained.target == event.target
        });
        if target_already_retained {
            self.summary.events_truncated = true;
            return None;
        }
        for retained in &self.events {
            if course_identity(retained.writer.state) != Some(course) {
                continue;
            }
            let domain_index = lineage_domain_index(retained.target.domain);
            domain_counts[domain_index] = domain_counts[domain_index].saturating_add(1);
            represented |= lineage_domain_mask(retained.target.domain);
        }
        let new_domain_mask = lineage_domain_mask(new_domain);
        let domain_is_missing = represented & new_domain_mask == 0;
        let promote_existing_domain = matches!(
            new_domain,
            Smb1LineageDomain::ObjectSlot | Smb1LineageDomain::CollisionLatch
        );
        if !domain_is_missing && !promote_existing_domain {
            self.summary.events_truncated = true;
            return None;
        }
        let Some((replacement_index, _)) = self
            .events
            .iter()
            .enumerate()
            .filter(|(_, retained)| course_identity(retained.writer.state) == Some(course))
            .filter(|(_, retained)| domain_counts[lineage_domain_index(retained.target.domain)] > 1)
            .min_by_key(|(index, retained)| {
                (lineage_domain_priority(retained.target.domain), *index)
            })
        else {
            self.summary.events_truncated = true;
            return None;
        };

        self.detach_event_from_pending(replacement_index);
        self.events[replacement_index] = *event;
        self.course_evidence[course_index].retained_domain_mask |= new_domain_mask;
        self.summary.retained_event_replacements =
            self.summary.retained_event_replacements.saturating_add(1);
        Some(replacement_index)
    }

    fn detach_event_from_pending(&mut self, event_index: usize) {
        for pending in &mut self.pending {
            if pending.event_index == Some(event_index) {
                pending.event_index = None;
            }
        }
    }

    fn in_window(&self, frame: u64) -> bool {
        frame >= self.start_frame && frame <= self.end_frame
    }

    fn finish(
        mut self,
    ) -> (
        Smb1LineageSummary,
        Vec<Smb1LineageEvent>,
        Vec<Smb1CourseIdentity>,
        Vec<Smb1LineageCourseEvidence>,
        bool,
    ) {
        let pending_without_consumer = self
            .pending
            .iter()
            .filter(|pending| pending.writer.is_some() && !pending.first_consumer_seen)
            .count();
        self.summary.writes_without_first_consumer = self
            .summary
            .writes_without_first_consumer
            .saturating_add(u32::try_from(pending_without_consumer).unwrap_or(u32::MAX));
        (
            self.summary,
            self.events,
            self.courses,
            self.course_evidence,
            self.courses_truncated,
        )
    }
}

/// Trace selected parser/object lineage for a replay using the default frame
/// handoff phase.
pub fn trace_smb1_lineage(
    base_machine: &NesMachine,
    replay: &Replay,
    request: Smb1LineageTraceRequest,
) -> Result<Smb1LineageTraceReport, Smb1TraceError> {
    trace_smb1_lineage_with_provenance_and_frame_driver(
        base_machine,
        replay,
        request,
        &Smb1InitialStateProvenance::from_replay(replay),
        FrameDriverConfig::default(),
    )
}

/// Trace selected parser/object lineage with loader provenance and a frame
/// handoff phase explicitly supplied by the caller.
pub fn trace_smb1_lineage_with_provenance_and_frame_driver(
    base_machine: &NesMachine,
    replay: &Replay,
    request: Smb1LineageTraceRequest,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1LineageTraceReport, Smb1TraceError> {
    validate_lineage_options(request.options)?;
    replay.validate(&request.rom_sha256)?;
    let actual_mapper = base_machine.state.mapper.mapper_type().id();
    if replay.header.mapper != 0 && replay.header.mapper != actual_mapper {
        return Err(Smb1TraceError::Replay(ReplayError::MapperMismatch {
            expected: replay.header.mapper,
            actual: actual_mapper,
        }));
    }

    let mut machine = base_machine.clone();
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    let mut tracker = LineageTracker::new(
        &machine,
        request.options.start_frame,
        request.options.end_frame,
    );
    let startup_frames = usize::from(replay.header.startup_frame_count);
    // An already-satisfied window does not consume input, so a non-empty
    // replay is not exhausted at end_frame == 0. An actually empty replay is
    // still reported as exhausted, matching the generic trace contract.
    let mut source_exhausted = replay.inputs.is_empty();
    if machine.state.ppu.frame < request.options.end_frame {
        for (source_frame, input) in replay.inputs.iter().copied().enumerate() {
            if source_frame < startup_frames {
                machine.clock_ppu_frame();
            } else {
                run_frame_with_phase(
                    &mut machine,
                    input,
                    request.instruction_limit_per_frame,
                    frame_driver,
                    |machine, step| tracker.observe(machine, step, Some(source_frame)),
                )?;
            }
            if machine.state.ppu.frame >= request.options.end_frame {
                source_exhausted = source_frame.saturating_add(1) >= replay.inputs.len();
                break;
            }
        }
        if machine.state.ppu.frame < request.options.end_frame {
            source_exhausted = true;
        }
    }

    let (summary, events, courses, course_evidence, courses_truncated) = tracker.finish();
    Ok(Smb1LineageTraceReport {
        schema: SMB1_LINEAGE_TRACE_SCHEMA,
        schema_version: SMB1_LINEAGE_TRACE_SCHEMA_VERSION,
        profile_version: crate::smb1::SMB1_TIMING_PROFILE_VERSION,
        start_frame: request.options.start_frame,
        end_frame: request.options.end_frame,
        requested_frames: requested_frame_count(request.options),
        metadata: Smb1LineageRunMetadata {
            source_sha256: hex_bytes(&request.source_sha256),
            source_initial_state_sha256: initial_state_provenance
                .embedded_initial_state_sha256
                .clone(),
            initial_state_provenance: initial_state_provenance.clone(),
            input_frames: replay.inputs.len(),
            input_stream_sha256: input_stream_sha256(replay),
            startup_frame_count: replay.header.startup_frame_count,
            ram_init_mode: ram_init_name(replay.header.ram_init_mode),
            legality_mode: legality_name(replay.header.legality_mode),
            frame_phase: frame_driver.phase_summary(),
            captured_events: events.len(),
            source_exhausted,
            last_absolute_frame: machine.state.ppu.frame,
        },
        courses,
        course_evidence,
        courses_truncated,
        summary,
        events,
    })
}

/// Request for one bounded own-core lineage trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct Smb1LineageTraceRequest {
    pub rom_sha256: [u8; 32],
    pub source_sha256: [u8; 32],
    pub options: Smb1TraceOptions,
    pub instruction_limit_per_frame: u64,
}

fn validate_lineage_options(options: Smb1TraceOptions) -> Result<(), Smb1TraceError> {
    if options.start_frame > options.end_frame {
        return Err(Smb1TraceError::InvalidWindow {
            start_frame: options.start_frame,
            end_frame: options.end_frame,
        });
    }
    if options.end_frame > crate::smb1_trace::MAX_SMB1_TRACE_END_FRAME {
        return Err(Smb1TraceError::EndFrameTooLarge {
            requested: options.end_frame,
            maximum: crate::smb1_trace::MAX_SMB1_TRACE_END_FRAME,
        });
    }
    Ok(())
}

fn requested_frame_count(options: Smb1TraceOptions) -> usize {
    usize::try_from(options.end_frame - options.start_frame + 1)
        .unwrap_or(crate::smb1_trace::MAX_SMB1_TRACE_FRAMES)
}

fn course_identity(state: Smb1FrameState) -> Option<Smb1CourseIdentity> {
    let course = Smb1CourseIdentity {
        world: state.world_number,
        level: state.level_number,
        area: state.area_number,
        area_type: state.area_type,
    };
    (course.world != u8::MAX
        && course.level != u8::MAX
        && course.area != u8::MAX
        && course.area_type != u8::MAX)
        .then_some(course)
}

fn lineage_control_flow_kind(operation: Operation) -> Option<Smb1LineageControlFlowKind> {
    Some(match operation {
        Operation::Bcc
        | Operation::Bcs
        | Operation::Beq
        | Operation::Bmi
        | Operation::Bne
        | Operation::Bpl
        | Operation::Bvc
        | Operation::Bvs => Smb1LineageControlFlowKind::Branch,
        Operation::Jmp => Smb1LineageControlFlowKind::Jmp,
        Operation::Jsr => Smb1LineageControlFlowKind::Jsr,
        Operation::Rts => Smb1LineageControlFlowKind::Rts,
        Operation::Rti => Smb1LineageControlFlowKind::Rti,
        Operation::Brk => Smb1LineageControlFlowKind::Brk,
        _ => return None,
    })
}

fn lineage_domain_index(domain: Smb1LineageDomain) -> usize {
    match domain {
        Smb1LineageDomain::Parser => 0,
        Smb1LineageDomain::Timer => 1,
        Smb1LineageDomain::CourseState => 2,
        Smb1LineageDomain::ModeTask => 3,
        Smb1LineageDomain::CollisionLatch => 4,
        Smb1LineageDomain::ObjectSlot => 5,
    }
}

fn lineage_domain_mask(domain: Smb1LineageDomain) -> u8 {
    1_u8 << lineage_domain_index(domain)
}

fn lineage_domain_priority(domain: Smb1LineageDomain) -> u8 {
    // Lower-priority domains are replaced first when a course needs to make
    // room for a previously unseen domain. Object and collision evidence are
    // intentionally protected from parser/timer volume.
    match domain {
        Smb1LineageDomain::Parser => 0,
        Smb1LineageDomain::Timer => 1,
        Smb1LineageDomain::CourseState => 2,
        Smb1LineageDomain::ModeTask => 3,
        Smb1LineageDomain::CollisionLatch => 4,
        Smb1LineageDomain::ObjectSlot => 5,
    }
}

fn lineage_object_field_mask(field: Smb1LineageField) -> u16 {
    match field {
        Smb1LineageField::ObjectActive => 1 << 0,
        Smb1LineageField::ObjectId => 1 << 1,
        Smb1LineageField::ObjectState => 1 << 2,
        Smb1LineageField::ObjectXSpeed => 1 << 3,
        Smb1LineageField::ObjectPage => 1 << 4,
        Smb1LineageField::ObjectX => 1 << 5,
        Smb1LineageField::ObjectYSpeed => 1 << 6,
        Smb1LineageField::ObjectYHigh => 1 << 7,
        Smb1LineageField::ObjectY => 1 << 8,
        Smb1LineageField::ObjectRelativeX => 1 << 9,
        Smb1LineageField::ObjectRelativeY => 1 << 10,
        Smb1LineageField::ObjectCollisionBits => 1 << 11,
        _ => 0,
    }
}

fn target_for_address(address: u16) -> Option<(usize, Smb1LineageTarget)> {
    let address = (address < 0x2000).then_some(address & 0x07ff)?;
    let mut index = 0;
    for (start, end) in PARSER_RANGES {
        if (start..=end).contains(&address) {
            return Some((
                index + usize::from(address - start),
                Smb1LineageTarget {
                    address,
                    domain: Smb1LineageDomain::Parser,
                    field: Smb1LineageField::ParserRam,
                    slot: None,
                },
            ));
        }
        index += usize::from(end - start + 1);
    }
    for (start, end) in TIMER_RANGES {
        if (start..=end).contains(&address) {
            return Some((
                index + usize::from(address - start),
                Smb1LineageTarget {
                    address,
                    domain: Smb1LineageDomain::Timer,
                    field: Smb1LineageField::FrameRuleTimer,
                    slot: None,
                },
            ));
        }
        index += usize::from(end - start + 1);
    }
    for (offset, course_address) in COURSE_ADDRESSES.into_iter().enumerate() {
        if address == course_address {
            return Some((
                index + offset,
                Smb1LineageTarget {
                    address,
                    domain: Smb1LineageDomain::CourseState,
                    field: Smb1LineageField::CourseIdentity,
                    slot: None,
                },
            ));
        }
    }
    index += COURSE_TARGET_COUNT;
    if address == OPER_MODE_TASK {
        return Some((
            index,
            Smb1LineageTarget {
                address,
                domain: Smb1LineageDomain::ModeTask,
                field: Smb1LineageField::OperModeTask,
                slot: None,
            },
        ));
    }
    index += MODE_TASK_TARGET_COUNT;
    for (start, end) in COLLISION_RANGES {
        if (start..=end).contains(&address) {
            return Some((
                index + usize::from(address - start),
                Smb1LineageTarget {
                    address,
                    domain: Smb1LineageDomain::CollisionLatch,
                    field: Smb1LineageField::CollisionRam,
                    slot: None,
                },
            ));
        }
        index += usize::from(end - start + 1);
    }
    let object_start = index;
    for (field_index, (base, field)) in OBJECT_FIELDS.into_iter().enumerate() {
        if address >= base && address < base.saturating_add(6) {
            let slot = u8::try_from(address - base).ok()?;
            return Some((
                object_start + field_index * 6 + usize::from(slot),
                Smb1LineageTarget {
                    address,
                    domain: Smb1LineageDomain::ObjectSlot,
                    field,
                    slot: Some(slot),
                },
            ));
        }
    }
    None
}

fn input_stream_sha256(replay: &Replay) -> String {
    let mut bytes = Vec::with_capacity(replay.inputs.len().saturating_mul(2));
    for input in &replay.inputs {
        bytes.push(input.port1);
        bytes.push(input.port2);
    }
    hex_bytes(&nes_cartridge::sha256::sha256(&bytes))
}

fn legality_name(mode: nes_core::LegalityMode) -> String {
    match mode {
        nes_core::LegalityMode::StrictNoContradictoryDirections => {
            "strict-no-contradictory-directions".to_string()
        }
        nes_core::LegalityMode::Permissive => "permissive".to_string(),
    }
}

fn ram_init_name(mode: nes_core::RamInitMode) -> String {
    match mode {
        nes_core::RamInitMode::Zero => "zero".to_string(),
        nes_core::RamInitMode::FceuxDefaultPattern => "fceux-default-pattern".to_string(),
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
        target_for_address, LineageTracker, Smb1LineageDomain, Smb1LineageField,
        MAX_LINEAGE_TARGETS, MAX_SMB1_LINEAGE_EVENTS_PER_COURSE,
    };
    use crate::smb1::{AREA_NUMBER, AREA_TYPE, LEVEL_NUMBER, WORLD_NUMBER};
    use nes_core::{decode_opcode, BusAccess, BusAccessKind, CpuStep, NesMachine};

    fn test_machine() -> NesMachine {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1a");
        rom[4] = 2;
        rom[5] = 1;
        rom[6] = 1;
        NesMachine::new(nes_cartridge::Cartridge::from_bytes(&rom).unwrap()).unwrap()
    }

    fn step(pc: u16, opcode: u8) -> CpuStep {
        CpuStep {
            pc_before: pc,
            opcode,
            info: decode_opcode(opcode),
            cycles: 2,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: pc.wrapping_add(1),
        }
    }

    #[test]
    fn target_mapping_normalizes_internal_ram_mirrors_and_slots() {
        let (parser_index, parser) = target_for_address(0x1724).unwrap();
        assert_eq!(parser.address, 0x0724);
        assert_eq!(parser.domain, Smb1LineageDomain::Parser);
        assert_eq!(parser.field, Smb1LineageField::ParserRam);
        let (pointer_index, pointer) = target_for_address(0x0750).unwrap();
        assert_eq!(pointer.address, 0x0750);
        assert_eq!(pointer.domain, Smb1LineageDomain::Parser);
        assert!(parser_index < pointer_index);
        let (later_parser_index, later_parser) = target_for_address(0x0751).unwrap();
        assert_eq!(later_parser.field, Smb1LineageField::ParserRam);
        assert!(pointer_index < later_parser_index);
        let (object_index, object) = target_for_address(0x0494).unwrap();
        assert_eq!(object.domain, Smb1LineageDomain::ObjectSlot);
        assert_eq!(object.field, Smb1LineageField::ObjectCollisionBits);
        assert_eq!(object.slot, Some(3));
        assert_ne!(parser_index, object_index);
        assert!(target_for_address(0x2000).is_none());
        assert_eq!(MAX_LINEAGE_TARGETS, 133);
    }

    #[test]
    fn observer_links_a_parser_write_to_its_first_later_read() {
        let mut machine = test_machine();
        machine.state.ppu.frame = 10;
        machine.state.cpu.instructions = 1;
        let mut tracker = LineageTracker::new(&machine, 0, 20);
        machine.last_accesses = vec![BusAccess {
            address: 0x0724,
            value: 0x42,
            kind: BusAccessKind::Write,
        }];
        tracker.observe(&machine, step(0x9000, 0x8d), Some(10));
        machine.state.cpu.instructions = 2;
        machine.last_accesses = vec![BusAccess {
            address: 0x1724,
            value: 0x42,
            kind: BusAccessKind::Read,
        }];
        tracker.observe(&machine, step(0x9010, 0xad), Some(11));
        let (summary, events, courses, course_evidence, _) = tracker.finish();
        assert_eq!(summary.writes_observed, 1);
        assert_eq!(summary.first_consumers_observed, 1);
        assert_eq!(events.len(), 1);
        assert_eq!(courses.len(), 1);
        assert_eq!(course_evidence[0].writes_observed, 1);
        assert_eq!(course_evidence[0].first_consumers_observed, 1);
        assert_eq!(course_evidence[0].retained_events, 1);
        assert_eq!(events[0].writer.pc, 0x9000);
        assert_eq!(events[0].first_consumer.unwrap().pc, 0x9010);
        assert_eq!(events[0].target.address, 0x0724);
    }

    #[test]
    fn cross_window_consumer_uses_reader_course_identity() {
        let mut machine = test_machine();
        machine.state.ppu.frame = 10;
        machine.write_cpu(AREA_TYPE, u8::MAX);
        machine.write_cpu(WORLD_NUMBER, u8::MAX);
        machine.write_cpu(LEVEL_NUMBER, u8::MAX);
        machine.write_cpu(AREA_NUMBER, u8::MAX);
        machine.state.cpu.instructions = 1;
        let mut tracker = LineageTracker::new(&machine, 11, 20);
        machine.last_accesses = vec![BusAccess {
            address: 0x0724,
            value: 0x42,
            kind: BusAccessKind::Write,
        }];
        tracker.observe(&machine, step(0x9000, 0x8d), Some(10));

        machine.write_cpu(AREA_TYPE, 1);
        machine.write_cpu(WORLD_NUMBER, 2);
        machine.write_cpu(LEVEL_NUMBER, 3);
        machine.write_cpu(AREA_NUMBER, 4);
        machine.state.ppu.frame = 11;
        machine.state.cpu.instructions = 2;
        machine.last_accesses = vec![BusAccess {
            address: 0x1724,
            value: 0x42,
            kind: BusAccessKind::Read,
        }];
        tracker.observe(&machine, step(0x9010, 0xad), Some(11));

        let (summary, events, courses, _, _) = tracker.finish();
        assert_eq!(summary.first_consumers_observed, 1);
        assert_eq!(events.len(), 1);
        assert_eq!(courses[0].world, 2);
        assert_eq!(courses[0].level, 3);
        assert_eq!(courses[0].area, 4);
        assert_eq!(courses[0].area_type, 1);
        assert_eq!(events[0].writer.state.world_number, u8::MAX);
        assert_eq!(events[0].first_consumer.unwrap().state.world_number, 2);
    }

    #[test]
    fn observer_marks_internal_ram_instruction_fetch_as_ace_adjacent_only() {
        let mut machine = test_machine();
        machine.state.ppu.frame = 10;
        machine.state.cpu.instructions = 1;
        let mut tracker = LineageTracker::new(&machine, 0, 20);
        machine.last_accesses = vec![BusAccess {
            address: 0x0730,
            value: 0xa9,
            kind: BusAccessKind::Write,
        }];
        tracker.observe(&machine, step(0x9000, 0x8d), Some(10));
        machine.state.cpu.instructions = 2;
        machine.last_accesses = vec![BusAccess {
            address: 0x0730,
            value: 0xa9,
            kind: BusAccessKind::Read,
        }];
        tracker.observe(&machine, step(0x0730, 0xa9), Some(11));
        let (summary, events, _, _, _) = tracker.finish();
        assert_eq!(summary.first_consumer_instruction_fetches, 1);
        assert!(events[0].first_consumer.unwrap().instruction_fetch);
    }

    #[test]
    fn event_retention_reserves_a_new_domain_for_each_course() {
        let mut machine = test_machine();
        machine.state.ppu.frame = 10;
        let mut tracker = LineageTracker::new(&machine, 0, 20);
        for iteration in 0..8_u16 {
            machine.state.cpu.instructions = u64::from(iteration) + 1;
            machine.last_accesses = vec![BusAccess {
                address: 0x0720 + iteration,
                value: u8::try_from(iteration).unwrap_or(0),
                kind: BusAccessKind::Write,
            }];
            tracker.observe(&machine, step(0x9000, 0x8d), None);
        }

        machine.state.cpu.instructions = 9;
        machine.last_accesses = vec![BusAccess {
            address: 0x000f,
            value: 1,
            kind: BusAccessKind::Write,
        }];
        tracker.observe(&machine, step(0x9010, 0x85), None);

        machine.state.cpu.instructions = 10;
        machine.last_accesses = vec![BusAccess {
            address: 0x0016,
            value: 0x2e,
            kind: BusAccessKind::Write,
        }];
        tracker.observe(&machine, step(0x9010, 0x85), None);

        let (summary, events, _, course_evidence, _) = tracker.finish();
        assert_eq!(events.len(), MAX_SMB1_LINEAGE_EVENTS_PER_COURSE);
        assert_eq!(summary.retained_event_replacements, 2);
        assert!(events.iter().any(|event| {
            event.target.domain == Smb1LineageDomain::ObjectSlot
                && event.target.field == Smb1LineageField::ObjectActive
        }));
        assert!(events.iter().any(|event| {
            event.target.domain == Smb1LineageDomain::ObjectSlot
                && event.target.field == Smb1LineageField::ObjectId
        }));
        assert_eq!(course_evidence[0].retained_domain_mask, 0b10_0001);
        assert_eq!(course_evidence[0].object_field_write_mask, 0b11);
    }

    #[test]
    fn event_records_first_control_flow_after_consumption() {
        let mut machine = test_machine();
        machine.state.ppu.frame = 10;
        machine.state.cpu.instructions = 1;
        let mut tracker = LineageTracker::new(&machine, 0, 20);
        machine.last_accesses = vec![BusAccess {
            address: 0x0724,
            value: 0x42,
            kind: BusAccessKind::Write,
        }];
        tracker.observe(&machine, step(0x9000, 0x8d), None);

        machine.state.cpu.instructions = 2;
        machine.last_accesses = vec![BusAccess {
            address: 0x1724,
            value: 0x42,
            kind: BusAccessKind::Read,
        }];
        tracker.observe(&machine, step(0x9010, 0xad), None);

        machine.state.cpu.instructions = 3;
        machine.last_accesses.clear();
        tracker.observe(&machine, step(0x9020, 0xd0), None);

        let (summary, events, _, course_evidence, _) = tracker.finish();
        assert_eq!(summary.downstream_control_flow_observed, 1);
        assert_eq!(course_evidence[0].downstream_control_flow_observed, 1);
        let control_flow = events[0].first_control_flow.unwrap();
        assert_eq!(control_flow.kind, super::Smb1LineageControlFlowKind::Branch);
        assert_eq!(control_flow.pc, 0x9020);
        assert_eq!(control_flow.instruction_index, 3);
        assert_eq!(control_flow.instruction_distance, 1);
    }

    #[test]
    fn event_retention_is_bounded_per_course() {
        let mut machine = test_machine();
        machine.state.ppu.frame = 10;
        let mut tracker = LineageTracker::new(&machine, 0, 20);
        for iteration in 0..12_u64 {
            let value = u8::try_from(iteration).unwrap_or(0);
            machine.state.cpu.instructions = 1 + iteration * 2;
            machine.last_accesses = vec![BusAccess {
                address: 0x0724,
                value,
                kind: BusAccessKind::Write,
            }];
            tracker.observe(&machine, step(0x9000, 0x8d), None);
            machine.state.cpu.instructions += 1;
            machine.last_accesses = vec![BusAccess {
                address: 0x0724,
                value,
                kind: BusAccessKind::Read,
            }];
            tracker.observe(&machine, step(0x9010, 0xad), None);
        }
        let (summary, events, _, course_evidence, _) = tracker.finish();
        assert_eq!(summary.writes_observed, 12);
        assert_eq!(summary.first_consumers_observed, 12);
        assert!(summary.events_truncated);
        assert_eq!(events.len(), MAX_SMB1_LINEAGE_EVENTS_PER_COURSE);
        assert_eq!(course_evidence[0].retained_events as usize, events.len());
    }
}
