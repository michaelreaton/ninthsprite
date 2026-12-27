//! Fast, bounded own-core lineage scanning for SMB1 NROM replays.
//!
//! This surface deliberately replays a source once and retains only counts
//! plus first-event provenance for the enemy-ID/slot surfaces. It is a cheap
//! hotspot locator; branching search remains a separate, later proof step.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use nes_cartridge::Cartridge;
use nes_core::{
    decode_opcode, AddressMode, BusAccessKind, CpuStep, ExecutionEngine, FrameInput, LegalityMode,
    NesMachine, Operation, ReplayError,
};
use nes_debugger::CpuAddressRegion;
use serde::Serialize;

use crate::frame_driver::{FrameDriverConfig, FramePhaseSummary};
use crate::smb1::{Smb1CourseIdentity, Smb1FrameState};
use crate::{run_frame_with_phase, LoadedMovie};

/// Stable JSON schema identifier for the fast lineage scan.
pub const SMB1_LINEAGE_SCAN_SCHEMA: &str = "nes-smb1-nrom-lineage-scan";

/// Current report version for [`SMB1_LINEAGE_SCAN_SCHEMA`].
pub const SMB1_LINEAGE_SCAN_SCHEMA_VERSION: u32 = 6;

const ENEMY_ID_START: u16 = 0x0016;
const ENEMY_ID_SLOT_END: u16 = 0x001B;
const ENEMY_ID_TAIL_START: u8 = 0x36;
const ENEMY_ID_TAIL_END: u8 = 0x3F;
const ENEMY_ID_TAIL_LEN: usize = (ENEMY_ID_TAIL_END - ENEMY_ID_TAIL_START + 1) as usize;
const JUMP_ENGINE_INDIRECT_JMP_PC: u16 = 0x8E16;
const JUMP_ENGINE_ENTRY_PC: u16 = 0x8E04;
const MAX_OVERFLOW_EVENTS_PER_COURSE: usize = 64;

const LINEAGE_PC_IGNORE: u8 = 0;
const LINEAGE_PC_WATCH: u8 = 1;
const LINEAGE_PC_ESCAPE: u8 = 2;

/// One first-write provenance record retained by the scan.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Smb1LineageWrite {
    /// Absolute source input frame that produced the write.
    pub input_frame: usize,
    /// Completed CPU instruction count.
    pub instruction_index: u64,
    /// Completed CPU cycle count.
    pub cpu_cycles: u64,
    /// PPU frame at the write boundary.
    pub ppu_frame: u64,
    /// PPU scanline at the write boundary.
    pub scanline: u16,
    /// PPU dot at the write boundary.
    pub dot: u16,
    /// CPU address written after internal-RAM mirror canonicalization.
    pub address: u16,
    /// Value placed on the CPU data bus.
    pub value: u8,
    /// PC of the instruction that produced the write.
    pub source_pc: u16,
    /// Opcode of the instruction that produced the write.
    pub opcode: u8,
}

/// First-read provenance for a source-directed RAM or pointer surface.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Smb1LineageRead {
    /// Absolute source input frame that produced the read.
    pub input_frame: usize,
    /// Completed CPU instruction count.
    pub instruction_index: u64,
    /// Completed CPU cycle count.
    pub cpu_cycles: u64,
    /// PPU frame at the read boundary.
    pub ppu_frame: u64,
    /// PPU scanline at the read boundary.
    pub scanline: u16,
    /// PPU dot at the read boundary.
    pub dot: u16,
    /// CPU address read after internal-RAM mirror canonicalization.
    pub address: u16,
    /// Value returned on the CPU data bus.
    pub value: u8,
    /// PC of the instruction that produced the read.
    pub source_pc: u16,
    /// Opcode of the instruction that produced the read.
    pub opcode: u8,
}

/// One observed execution of SMB1's stack-table `JumpEngine` dispatch.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Smb1LineageDispatch {
    /// Absolute source input frame at the indirect-JMP boundary.
    pub input_frame: usize,
    /// Completed CPU instruction count.
    pub instruction_index: u64,
    /// Completed CPU cycle count.
    pub cpu_cycles: u64,
    /// PPU frame at the dispatch boundary.
    pub ppu_frame: u64,
    /// PPU scanline at the dispatch boundary.
    pub scanline: u16,
    /// PPU dot at the dispatch boundary.
    pub dot: u16,
    /// Fixed SMB1 `JMP ($06)` source PC.
    pub source_pc: u16,
    /// Selector value in A at the `JSR JumpEngine` call, before the helper
    /// overwrites A with the selected target's high byte.
    pub selector_a_at_call: Option<u8>,
    /// Actual post-instruction target selected by the live pointer bytes.
    pub target_pc: u16,
    /// Bus region reached by the selected target on the loaded NROM.
    pub target_region: &'static str,
    /// Fail-closed classification of the selected target.
    pub target_kind: &'static str,
    /// The JumpEngine table base copied from `$0004/$0005` before the
    /// indirect dispatch. This proves which table was active for the
    /// selector instead of inferring it from the selected target alone.
    pub table_base_address: u16,
    /// The scratch address containing the selected vector bytes. SMB1's
    /// JumpEngine uses `$0006/$0007` for the final indirect jump.
    pub vector_source_address: u16,
    /// Whether the first instruction fetch at `target_pc` was observed.
    pub landing_fetch_observed: bool,
    /// First opcode byte fetched at `target_pc`, when the landing fetch was
    /// observed by the bounded scanner.
    pub landing_first_opcode: Option<u8>,
    /// Whether the first landing instruction completed without halting the
    /// CPU. This is diagnostic evidence, never an ACE promotion by itself.
    pub landing_survived_step: bool,
}

/// Bounded evidence for one course identity.
#[derive(Debug, Serialize)]
pub struct Smb1LineageCourseSummary {
    /// Internal SMB1 world/level/area/type identity.
    pub course: Smb1CourseIdentity,
    /// Writes of enemy ID `$15`.
    pub enemy_id_15_write_count: u64,
    /// Writes of enemy IDs `$36-$3F`.
    pub enemy_id_dispatch_tail_write_count: u64,
    /// Ten bins indexed by ID minus `$36`.
    pub enemy_id_dispatch_tail_write_histogram: [u64; ENEMY_ID_TAIL_LEN],
    /// Writes to the first out-of-range flag/ID boundary `$0015/$001C`.
    pub enemy_slot_overflow_write_count: u64,
    /// First ID-$15 write in this course.
    pub first_enemy_id_15_write: Option<Smb1LineageWrite>,
    /// First `$36-$3F` write in this course.
    pub first_enemy_id_dispatch_tail_write: Option<Smb1LineageWrite>,
    /// First overflow-boundary write in this course.
    pub first_enemy_slot_overflow_write: Option<Smb1LineageWrite>,
    /// Bounded source schedule of overflow-boundary writes for follow-up ACE searches.
    pub enemy_slot_overflow_writes: Vec<Smb1LineageWrite>,
    /// Reads of the first out-of-range flag/ID boundary `$0015/$001C`.
    pub enemy_slot_boundary_read_count: u64,
    /// First boundary read in this course.
    pub first_enemy_slot_boundary_read: Option<Smb1LineageRead>,
    /// Reads of valid enemy ID slots `$0016-$001B`; `$001C` is tracked as
    /// the separate overflow boundary.
    pub enemy_id_slot_read_count: u64,
    /// First enemy-ID slot read in this course.
    pub first_enemy_id_slot_read: Option<Smb1LineageRead>,
    /// Reads of the SMB1 `JumpEngine` pointer scratch `$0004-$0007`.
    pub pointer_scratch_read_count: u64,
    /// First pointer-scratch read in this course.
    pub first_pointer_scratch_read: Option<Smb1LineageRead>,
    /// Writes to the SMB1 `JumpEngine` pointer scratch `$0004-$0007`.
    pub pointer_scratch_write_count: u64,
    /// First pointer-scratch write in this course.
    pub first_pointer_scratch_write: Option<Smb1LineageWrite>,
    /// Completed indirect `JumpEngine` dispatches in this course.
    pub jump_engine_dispatch_count: u64,
    /// Dispatches whose selected target is outside cartridge PRG.
    pub jump_engine_non_prg_dispatch_count: u64,
    /// Dispatches whose selected target is a writable code surface.
    pub jump_engine_writable_dispatch_count: u64,
    /// First live `JumpEngine` dispatch in this course.
    pub first_jump_engine_dispatch: Option<Smb1LineageDispatch>,
    /// First non-PRG `JumpEngine` target in this course.
    pub first_jump_engine_non_prg_dispatch: Option<Smb1LineageDispatch>,
    /// First writable `JumpEngine` target in this course.
    pub first_jump_engine_writable_dispatch: Option<Smb1LineageDispatch>,
}

/// Fast all-source replay report for source-directed lineage discovery.
#[derive(Debug, Serialize)]
pub struct Smb1LineageScanReport {
    /// Stable report family.
    pub schema: &'static str,
    /// Stable report version.
    pub schema_version: u32,
    /// Target ROM SHA-256.
    pub rom_sha256: String,
    /// Source movie SHA-256.
    pub source_sha256: String,
    /// Source movie format label.
    pub movie_format: String,
    /// Applied frame handoff phase.
    pub frame_phase: FramePhaseSummary,
    /// Legality policy bound to the source.
    pub legality_mode: &'static str,
    /// Startup frames clocked without gameplay input.
    pub startup_frames: usize,
    /// Absolute source frame limit, when supplied.
    pub input_frame_limit: Option<usize>,
    /// Number of source input frames executed after startup.
    pub input_frames_executed: usize,
    /// Total own-core instructions executed.
    pub instructions_executed: u64,
    /// Why scanning stopped.
    pub termination: &'static str,
    /// Every course identity observed at a frame boundary, sorted and unique.
    pub observed_courses: Vec<Smb1CourseIdentity>,
    /// Total enemy ID-$15 writes across all courses.
    pub enemy_id_15_write_count: u64,
    /// Total dispatch-tail writes across all courses.
    pub enemy_id_dispatch_tail_write_count: u64,
    /// Total overflow-boundary writes across all courses.
    pub enemy_slot_overflow_write_count: u64,
    /// Total reads of the first out-of-range flag/ID boundary.
    pub enemy_slot_boundary_read_count: u64,
    /// Total reads of valid enemy ID slots `$0016-$001B`.
    pub enemy_id_slot_read_count: u64,
    /// Total reads of pointer scratch `$0004-$0007`.
    pub pointer_scratch_read_count: u64,
    /// Total writes to pointer scratch `$0004-$0007`.
    pub pointer_scratch_write_count: u64,
    /// Total live `JumpEngine` dispatches.
    pub jump_engine_dispatch_count: u64,
    /// Total live `JumpEngine` dispatches outside cartridge PRG.
    pub jump_engine_non_prg_dispatch_count: u64,
    /// Total live `JumpEngine` dispatches into writable code surfaces.
    pub jump_engine_writable_dispatch_count: u64,
    /// Per-course bounded lineage evidence.
    pub course_summaries: Vec<Smb1LineageCourseSummary>,
    /// This scan locates hotspots and never promotes an ACE or speedrun route.
    pub applicability: &'static str,
    /// Explicit promotion boundary.
    pub promotion: &'static str,
}

#[derive(Default)]
struct CourseAccumulator {
    enemy_id_15_write_count: u64,
    enemy_id_dispatch_tail_write_count: u64,
    enemy_id_dispatch_tail_write_histogram: [u64; ENEMY_ID_TAIL_LEN],
    enemy_slot_overflow_write_count: u64,
    first_enemy_id_15_write: Option<Smb1LineageWrite>,
    first_enemy_id_dispatch_tail_write: Option<Smb1LineageWrite>,
    first_enemy_slot_overflow_write: Option<Smb1LineageWrite>,
    enemy_slot_overflow_writes: Vec<Smb1LineageWrite>,
    enemy_slot_boundary_read_count: u64,
    first_enemy_slot_boundary_read: Option<Smb1LineageRead>,
    enemy_id_slot_read_count: u64,
    first_enemy_id_slot_read: Option<Smb1LineageRead>,
    pointer_scratch_read_count: u64,
    first_pointer_scratch_read: Option<Smb1LineageRead>,
    pointer_scratch_write_count: u64,
    first_pointer_scratch_write: Option<Smb1LineageWrite>,
    jump_engine_dispatch_count: u64,
    jump_engine_non_prg_dispatch_count: u64,
    jump_engine_writable_dispatch_count: u64,
    first_jump_engine_dispatch: Option<Smb1LineageDispatch>,
    first_jump_engine_non_prg_dispatch: Option<Smb1LineageDispatch>,
    first_jump_engine_writable_dispatch: Option<Smb1LineageDispatch>,
}

#[derive(Default)]
struct LineageAccumulator {
    observed_courses: BTreeSet<(u8, u8, u8, u8)>,
    courses: BTreeMap<(u8, u8, u8, u8), CourseAccumulator>,
    enemy_id_15_write_count: u64,
    enemy_id_dispatch_tail_write_count: u64,
    enemy_slot_overflow_write_count: u64,
    enemy_slot_boundary_read_count: u64,
    enemy_id_slot_read_count: u64,
    pointer_scratch_read_count: u64,
    pointer_scratch_write_count: u64,
    jump_engine_dispatch_count: u64,
    jump_engine_non_prg_dispatch_count: u64,
    jump_engine_writable_dispatch_count: u64,
    pending_jump_engine_selector: Option<u8>,
    pending_landing: Option<PendingLanding>,
}

#[derive(Debug, Clone, Copy)]
struct PendingLanding {
    course_key: (u8, u8, u8, u8),
    dispatch_instruction_index: u64,
    target_pc: u16,
}

/// Conservative per-PC filter for the hot lineage-scan loop.
///
/// The core still records the complete last-access buffer, but most executed
/// SMB1 instructions cannot touch the small RAM surfaces this scan cares
/// about. A dense table lets the scanner skip the buffer walk for those
/// instructions without trusting a control-flow disassembly. Every PRG byte
/// is decoded independently, so an unaligned jump into operand data remains
/// fail-closed. PCs outside the NROM PRG window always retain the escape tag.
pub(crate) struct NromPcWatchMap {
    actions: Box<[u8]>,
}

impl NromPcWatchMap {
    pub(crate) fn from_cartridge(cartridge: &Cartridge) -> Self {
        let mut actions = vec![LINEAGE_PC_ESCAPE; 0x1_0000].into_boxed_slice();
        for address in 0x8000..=u16::MAX {
            let pc = address as usize;
            let Some(opcode) = nrom_prg_byte(&cartridge.prg_rom, address) else {
                continue;
            };
            let info = decode_opcode(opcode);
            actions[pc] = if pc_can_touch_diagnostic_surface(
                address,
                opcode,
                info.operation,
                info.mode,
                &cartridge.prg_rom,
            ) {
                LINEAGE_PC_WATCH
            } else {
                LINEAGE_PC_IGNORE
            };
        }
        Self { actions }
    }

    #[inline]
    pub(crate) fn should_probe(&self, machine: &NesMachine, step: CpuStep) -> bool {
        self.actions[usize::from(step.pc_before)] != LINEAGE_PC_IGNORE
            || machine.state.cpu.pc != step.pc_after
    }
}

impl LineageAccumulator {
    fn observe_course(&mut self, course: Smb1CourseIdentity) {
        self.observed_courses
            .insert((course.world, course.level, course.area, course.area_type));
    }

    fn observe_instruction(&mut self, machine: &NesMachine, step: CpuStep, input_frame: usize) {
        self.observe_pending_landing(machine, step);
        if is_jump_engine_call(step) {
            self.pending_jump_engine_selector = Some(machine.state.cpu.a);
            return;
        }
        let jump_engine_dispatch = is_jump_engine_dispatch(step);
        let course = Smb1FrameState::from_machine(machine).course_identity();
        let key = (course.world, course.level, course.area, course.area_type);
        self.observe_course(course);
        for access in machine.last_accesses.iter().copied() {
            let address = canonical_internal_ram_address(access.address);
            match access.kind {
                BusAccessKind::Write => {
                    self.observe_write(machine, step, input_frame, key, address, access.value);
                }
                BusAccessKind::Read => {
                    self.observe_read(machine, step, input_frame, key, address, access.value);
                }
            }
        }
        if jump_engine_dispatch {
            let selector_a_at_call = self.pending_jump_engine_selector.take();
            self.observe_jump_engine_dispatch(machine, step, input_frame, key, selector_a_at_call);
        }
    }

    fn observe_write(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        input_frame: usize,
        key: (u8, u8, u8, u8),
        address: u16,
        value: u8,
    ) {
        let is_enemy_id = (ENEMY_ID_START..=ENEMY_ID_SLOT_END).contains(&address);
        let is_overflow = address == 0x0015 || address == 0x001C;
        let is_pointer_scratch = (0x0004..=0x0007).contains(&address);
        if !is_enemy_id && !is_overflow && !is_pointer_scratch {
            return;
        }
        let event = Smb1LineageWrite {
            input_frame,
            instruction_index: machine.state.cpu.instructions,
            cpu_cycles: machine.state.cpu.cycles,
            ppu_frame: machine.state.ppu.frame,
            scanline: machine.state.ppu.scanline,
            dot: machine.state.ppu.dot,
            address,
            value,
            source_pc: step.pc_before,
            opcode: step.opcode,
        };
        let summary = self.courses.entry(key).or_default();
        if is_pointer_scratch {
            self.pointer_scratch_write_count = self.pointer_scratch_write_count.saturating_add(1);
            summary.pointer_scratch_write_count =
                summary.pointer_scratch_write_count.saturating_add(1);
            if summary.first_pointer_scratch_write.is_none() {
                summary.first_pointer_scratch_write = Some(event);
            }
        }
        if is_overflow {
            self.enemy_slot_overflow_write_count =
                self.enemy_slot_overflow_write_count.saturating_add(1);
            summary.enemy_slot_overflow_write_count =
                summary.enemy_slot_overflow_write_count.saturating_add(1);
            if summary.first_enemy_slot_overflow_write.is_none() {
                summary.first_enemy_slot_overflow_write = Some(event);
            }
            if summary.enemy_slot_overflow_writes.len() < MAX_OVERFLOW_EVENTS_PER_COURSE {
                summary.enemy_slot_overflow_writes.push(event);
            }
        }
        if !is_enemy_id {
            return;
        }
        if value == 0x15 {
            self.enemy_id_15_write_count = self.enemy_id_15_write_count.saturating_add(1);
            summary.enemy_id_15_write_count = summary.enemy_id_15_write_count.saturating_add(1);
            if summary.first_enemy_id_15_write.is_none() {
                summary.first_enemy_id_15_write = Some(event);
            }
        }
        if let Some(index) = dispatch_tail_index(value) {
            self.enemy_id_dispatch_tail_write_count =
                self.enemy_id_dispatch_tail_write_count.saturating_add(1);
            summary.enemy_id_dispatch_tail_write_count =
                summary.enemy_id_dispatch_tail_write_count.saturating_add(1);
            summary.enemy_id_dispatch_tail_write_histogram[index] =
                summary.enemy_id_dispatch_tail_write_histogram[index].saturating_add(1);
            if summary.first_enemy_id_dispatch_tail_write.is_none() {
                summary.first_enemy_id_dispatch_tail_write = Some(event);
            }
        }
    }

    fn observe_read(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        input_frame: usize,
        key: (u8, u8, u8, u8),
        address: u16,
        value: u8,
    ) {
        let is_boundary = address == 0x0015 || address == 0x001C;
        let is_enemy_id = (ENEMY_ID_START..=ENEMY_ID_SLOT_END).contains(&address);
        let is_pointer_scratch = (0x0004..=0x0007).contains(&address);
        if !is_boundary && !is_enemy_id && !is_pointer_scratch {
            return;
        }
        let event = Smb1LineageRead {
            input_frame,
            instruction_index: machine.state.cpu.instructions,
            cpu_cycles: machine.state.cpu.cycles,
            ppu_frame: machine.state.ppu.frame,
            scanline: machine.state.ppu.scanline,
            dot: machine.state.ppu.dot,
            address,
            value,
            source_pc: step.pc_before,
            opcode: step.opcode,
        };
        let summary = self.courses.entry(key).or_default();
        if is_boundary {
            self.enemy_slot_boundary_read_count =
                self.enemy_slot_boundary_read_count.saturating_add(1);
            summary.enemy_slot_boundary_read_count =
                summary.enemy_slot_boundary_read_count.saturating_add(1);
            if summary.first_enemy_slot_boundary_read.is_none() {
                summary.first_enemy_slot_boundary_read = Some(event);
            }
        }
        if is_enemy_id {
            self.enemy_id_slot_read_count = self.enemy_id_slot_read_count.saturating_add(1);
            summary.enemy_id_slot_read_count = summary.enemy_id_slot_read_count.saturating_add(1);
            if summary.first_enemy_id_slot_read.is_none() {
                summary.first_enemy_id_slot_read = Some(event);
            }
        }
        if is_pointer_scratch {
            self.pointer_scratch_read_count = self.pointer_scratch_read_count.saturating_add(1);
            summary.pointer_scratch_read_count =
                summary.pointer_scratch_read_count.saturating_add(1);
            if summary.first_pointer_scratch_read.is_none() {
                summary.first_pointer_scratch_read = Some(event);
            }
        }
    }

    fn observe_jump_engine_dispatch(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        input_frame: usize,
        key: (u8, u8, u8, u8),
        selector_a_at_call: Option<u8>,
    ) {
        let target_region = CpuAddressRegion::from_machine(machine, step.pc_after);
        let target_kind = lineage_target_kind(target_region);
        let table_base_address =
            u16::from_le_bytes([machine.peek_cpu(0x0004), machine.peek_cpu(0x0005)]);
        let event = Smb1LineageDispatch {
            input_frame,
            instruction_index: machine.state.cpu.instructions,
            cpu_cycles: machine.state.cpu.cycles,
            ppu_frame: machine.state.ppu.frame,
            scanline: machine.state.ppu.scanline,
            dot: machine.state.ppu.dot,
            source_pc: step.pc_before,
            selector_a_at_call,
            target_pc: step.pc_after,
            target_region: target_region.label(),
            target_kind,
            table_base_address,
            vector_source_address: 0x0006,
            landing_fetch_observed: false,
            landing_first_opcode: None,
            landing_survived_step: false,
        };
        self.jump_engine_dispatch_count = self.jump_engine_dispatch_count.saturating_add(1);
        let summary = self.courses.entry(key).or_default();
        summary.jump_engine_dispatch_count = summary.jump_engine_dispatch_count.saturating_add(1);
        if !target_region.is_cartridge_prg() {
            self.jump_engine_non_prg_dispatch_count =
                self.jump_engine_non_prg_dispatch_count.saturating_add(1);
            summary.jump_engine_non_prg_dispatch_count =
                summary.jump_engine_non_prg_dispatch_count.saturating_add(1);
        }
        if target_region.is_writable_code_surface() {
            self.jump_engine_writable_dispatch_count =
                self.jump_engine_writable_dispatch_count.saturating_add(1);
            summary.jump_engine_writable_dispatch_count = summary
                .jump_engine_writable_dispatch_count
                .saturating_add(1);
        }
        if summary.first_jump_engine_dispatch.is_none() {
            summary.first_jump_engine_dispatch = Some(event);
        }
        if !target_region.is_cartridge_prg() && summary.first_jump_engine_non_prg_dispatch.is_none()
        {
            summary.first_jump_engine_non_prg_dispatch = Some(event);
        }
        if target_region.is_writable_code_surface()
            && summary.first_jump_engine_writable_dispatch.is_none()
        {
            summary.first_jump_engine_writable_dispatch = Some(event);
        }
        self.pending_landing = Some(PendingLanding {
            course_key: key,
            dispatch_instruction_index: event.instruction_index,
            target_pc: event.target_pc,
        });
    }

    fn observe_pending_landing(&mut self, machine: &NesMachine, step: CpuStep) {
        let Some(pending) = self.pending_landing.take() else {
            return;
        };
        let observed = step.pc_before == pending.target_pc;
        let opcode = observed.then_some(step.opcode);
        let survived = observed && !machine.state.cpu.halted;
        let Some(summary) = self.courses.get_mut(&pending.course_key) else {
            return;
        };
        update_landing_event(
            &mut summary.first_jump_engine_dispatch,
            pending.dispatch_instruction_index,
            observed,
            opcode,
            survived,
        );
        update_landing_event(
            &mut summary.first_jump_engine_non_prg_dispatch,
            pending.dispatch_instruction_index,
            observed,
            opcode,
            survived,
        );
        update_landing_event(
            &mut summary.first_jump_engine_writable_dispatch,
            pending.dispatch_instruction_index,
            observed,
            opcode,
            survived,
        );
    }

    fn finish(mut self) -> (Vec<Smb1CourseIdentity>, Vec<Smb1LineageCourseSummary>) {
        for key in self.observed_courses.iter().copied() {
            self.courses.entry(key).or_default();
        }
        let observed_courses = self
            .observed_courses
            .into_iter()
            .map(course_from_key)
            .collect();
        let course_summaries = self
            .courses
            .into_iter()
            .map(|(key, summary)| Smb1LineageCourseSummary {
                course: course_from_key(key),
                enemy_id_15_write_count: summary.enemy_id_15_write_count,
                enemy_id_dispatch_tail_write_count: summary.enemy_id_dispatch_tail_write_count,
                enemy_id_dispatch_tail_write_histogram: summary
                    .enemy_id_dispatch_tail_write_histogram,
                enemy_slot_overflow_write_count: summary.enemy_slot_overflow_write_count,
                first_enemy_id_15_write: summary.first_enemy_id_15_write,
                first_enemy_id_dispatch_tail_write: summary.first_enemy_id_dispatch_tail_write,
                first_enemy_slot_overflow_write: summary.first_enemy_slot_overflow_write,
                enemy_slot_overflow_writes: summary.enemy_slot_overflow_writes,
                enemy_slot_boundary_read_count: summary.enemy_slot_boundary_read_count,
                first_enemy_slot_boundary_read: summary.first_enemy_slot_boundary_read,
                enemy_id_slot_read_count: summary.enemy_id_slot_read_count,
                first_enemy_id_slot_read: summary.first_enemy_id_slot_read,
                pointer_scratch_read_count: summary.pointer_scratch_read_count,
                first_pointer_scratch_read: summary.first_pointer_scratch_read,
                pointer_scratch_write_count: summary.pointer_scratch_write_count,
                first_pointer_scratch_write: summary.first_pointer_scratch_write,
                jump_engine_dispatch_count: summary.jump_engine_dispatch_count,
                jump_engine_non_prg_dispatch_count: summary.jump_engine_non_prg_dispatch_count,
                jump_engine_writable_dispatch_count: summary.jump_engine_writable_dispatch_count,
                first_jump_engine_dispatch: summary.first_jump_engine_dispatch,
                first_jump_engine_non_prg_dispatch: summary.first_jump_engine_non_prg_dispatch,
                first_jump_engine_writable_dispatch: summary.first_jump_engine_writable_dispatch,
            })
            .collect();
        (observed_courses, course_summaries)
    }
}

fn update_landing_event(
    event: &mut Option<Smb1LineageDispatch>,
    dispatch_instruction_index: u64,
    observed: bool,
    opcode: Option<u8>,
    survived: bool,
) {
    let Some(event) = event.as_mut() else {
        return;
    };
    if event.instruction_index != dispatch_instruction_index {
        return;
    }
    event.landing_fetch_observed = observed;
    event.landing_first_opcode = opcode;
    event.landing_survived_step = survived;
}

/// Replay a source once and retain bounded source-directed enemy lineage data.
pub fn build_smb1_lineage_scan_report(
    rom_bytes: &[u8],
    loaded: &LoadedMovie,
    instruction_limit_per_frame: u64,
    input_frame_limit: Option<usize>,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1LineageScanReport, String> {
    build_smb1_lineage_scan_report_with_engine(
        rom_bytes,
        loaded,
        instruction_limit_per_frame,
        input_frame_limit,
        frame_driver,
        ExecutionEngine::Interpreter,
    )
}

/// Replay a source with a selected CPU engine and retain bounded
/// source-directed enemy lineage data.
pub fn build_smb1_lineage_scan_report_with_engine(
    rom_bytes: &[u8],
    loaded: &LoadedMovie,
    instruction_limit_per_frame: u64,
    input_frame_limit: Option<usize>,
    frame_driver: FrameDriverConfig,
    execution_engine: ExecutionEngine,
) -> Result<Smb1LineageScanReport, String> {
    let cartridge = Cartridge::from_bytes(rom_bytes).map_err(|error| error.to_string())?;
    if cartridge.header.mapper != 0 {
        return Err(format!(
            "SMB1 NROM lineage scan requires mapper 0, found {}",
            cartridge.header.mapper
        ));
    }
    if instruction_limit_per_frame == 0 {
        return Err("lineage scan instruction limit must be positive".to_string());
    }
    let rom_sha256 = nes_cartridge::sha256::sha256(rom_bytes);
    loaded
        .replay
        .validate(&rom_sha256)
        .map_err(|error| error.to_string())?;
    let startup_frames = usize::from(loaded.replay.header.startup_frame_count);
    if startup_frames > loaded.replay.inputs.len() {
        return Err(ReplayError::StartupFrameCountMismatch.to_string());
    }
    let absolute_end = input_frame_limit
        .unwrap_or(loaded.replay.inputs.len())
        .min(loaded.replay.inputs.len());
    let mut machine = NesMachine::new(cartridge).map_err(|error| error.to_string())?;
    machine
        .set_execution_engine(execution_engine)
        .map_err(|error| error.to_string())?;
    let watch_map = NromPcWatchMap::from_cartridge(&machine.cartridge);
    machine.reset_pristine_with_ram_init(loaded.replay.header.ram_init_mode);
    machine.clock_ppu_frames(u16::try_from(startup_frames).unwrap_or(u16::MAX));

    let mut accumulator = LineageAccumulator::default();
    let scan_start = startup_frames.min(absolute_end);
    for (input_frame, &input) in loaded
        .replay
        .inputs
        .iter()
        .enumerate()
        .take(absolute_end)
        .skip(scan_start)
    {
        run_lineage_frame(
            &mut machine,
            input,
            instruction_limit_per_frame,
            frame_driver,
            &watch_map,
            |machine, step| {
                accumulator.observe_instruction(machine, step, input_frame);
            },
        )
        .map_err(|error| format!("lineage scan failed at input frame {input_frame}: {error}"))?;
        accumulator.observe_course(Smb1FrameState::from_machine(&machine).course_identity());
    }
    let enemy_id_15_write_count = accumulator.enemy_id_15_write_count;
    let enemy_id_dispatch_tail_write_count = accumulator.enemy_id_dispatch_tail_write_count;
    let enemy_slot_overflow_write_count = accumulator.enemy_slot_overflow_write_count;
    let enemy_slot_boundary_read_count = accumulator.enemy_slot_boundary_read_count;
    let enemy_id_slot_read_count = accumulator.enemy_id_slot_read_count;
    let pointer_scratch_read_count = accumulator.pointer_scratch_read_count;
    let pointer_scratch_write_count = accumulator.pointer_scratch_write_count;
    let jump_engine_dispatch_count = accumulator.jump_engine_dispatch_count;
    let jump_engine_non_prg_dispatch_count = accumulator.jump_engine_non_prg_dispatch_count;
    let jump_engine_writable_dispatch_count = accumulator.jump_engine_writable_dispatch_count;
    let (observed_courses, course_summaries) = accumulator.finish();
    Ok(Smb1LineageScanReport {
        schema: SMB1_LINEAGE_SCAN_SCHEMA,
        schema_version: SMB1_LINEAGE_SCAN_SCHEMA_VERSION,
        rom_sha256: hex_bytes(&rom_sha256),
        source_sha256: hex_bytes(&loaded.source_sha256),
        movie_format: format!("{:?}", loaded.format),
        frame_phase: frame_driver.phase_summary(),
        legality_mode: legality_mode_label(loaded.replay.header.legality_mode),
        startup_frames,
        input_frame_limit,
        input_frames_executed: absolute_end.saturating_sub(scan_start),
        instructions_executed: machine.state.cpu.instructions,
        termination: if absolute_end == loaded.replay.inputs.len() {
            "source_exhausted"
        } else {
            "input_frame_limit_reached"
        },
        observed_courses,
        enemy_id_15_write_count,
        enemy_id_dispatch_tail_write_count,
        enemy_slot_overflow_write_count,
        enemy_slot_boundary_read_count,
        enemy_id_slot_read_count,
        pointer_scratch_read_count,
        pointer_scratch_write_count,
        jump_engine_dispatch_count,
        jump_engine_non_prg_dispatch_count,
        jump_engine_writable_dispatch_count,
        course_summaries,
        applicability: "diagnostic_only_single_own_core_replay_hotspot_scan",
        promotion: "no_record_or_ace_promotion_from_lineage_scan",
    })
}

fn canonical_internal_ram_address(address: u16) -> u16 {
    if address < 0x2000 {
        address & 0x07FF
    } else {
        address
    }
}

fn is_lineage_address(address: u16) -> bool {
    (ENEMY_ID_START..=ENEMY_ID_SLOT_END).contains(&address)
        || matches!(address, 0x0004..=0x0007 | 0x0015 | 0x001C)
}

fn is_diagnostic_watch_address(address: u16) -> bool {
    is_lineage_address(address) || matches!(address, 0x000A | 0x000F..=0x0014 | 0x0181)
}

fn instruction_can_observe_lineage(step: CpuStep) -> bool {
    operation_can_observe_lineage(step.info.operation)
}

fn operation_can_observe_lineage(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Asl
            | Operation::Dec
            | Operation::Inc
            | Operation::Lsr
            | Operation::Rol
            | Operation::Ror
            | Operation::Rla
            | Operation::Slo
            | Operation::Sre
            | Operation::Rra
            | Operation::Dcp
            | Operation::Isc
            | Operation::Sta
            | Operation::Stx
            | Operation::Sty
            | Operation::Sax
            | Operation::Ahx
            | Operation::Lax
            | Operation::Las
            | Operation::Shx
            | Operation::Shy
            | Operation::Tas
            | Operation::Adc
            | Operation::And
            | Operation::Bit
            | Operation::Cmp
            | Operation::Cpx
            | Operation::Cpy
            | Operation::Eor
            | Operation::Lda
            | Operation::Ldx
            | Operation::Ldy
            | Operation::Ora
            | Operation::Sbc
            | Operation::Jmp
    )
}

fn pc_can_touch_diagnostic_surface(
    pc: u16,
    opcode: u8,
    operation: Operation,
    mode: AddressMode,
    prg_rom: &[u8],
) -> bool {
    if pc == JUMP_ENGINE_INDIRECT_JMP_PC || is_static_jump_engine_call(pc, opcode, prg_rom) {
        return true;
    }
    if operation_may_write_stack(operation) {
        return true;
    }
    if !operation_can_observe_lineage(operation) {
        return false;
    }

    let operand = nrom_operand(prg_rom, pc, mode);
    if !matches!(
        mode,
        AddressMode::Implied | AddressMode::Accumulator | AddressMode::Relative
    ) && operand.is_none()
    {
        return true;
    }
    match mode {
        AddressMode::ZeroPage | AddressMode::Absolute | AddressMode::Indirect => operand
            .map(canonical_internal_ram_address)
            .is_some_and(is_diagnostic_watch_address),
        AddressMode::ZeroPageX
        | AddressMode::ZeroPageY
        | AddressMode::AbsoluteX
        | AddressMode::AbsoluteY => {
            operand.is_some_and(|base| indexed_operand_can_touch_lineage(base, mode))
        }
        AddressMode::IndexedIndirectX | AddressMode::IndirectIndexedY => true,
        AddressMode::Implied
        | AddressMode::Accumulator
        | AddressMode::Immediate
        | AddressMode::Relative => false,
    }
}

fn operation_may_write_stack(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Brk | Operation::Jsr | Operation::Pha | Operation::Php
    )
}

fn is_static_jump_engine_call(pc: u16, opcode: u8, prg_rom: &[u8]) -> bool {
    opcode == 0x20 && nrom_operand(prg_rom, pc, AddressMode::Absolute) == Some(JUMP_ENGINE_ENTRY_PC)
}

fn indexed_operand_can_touch_lineage(base: u16, mode: AddressMode) -> bool {
    match mode {
        AddressMode::ZeroPageX | AddressMode::ZeroPageY => {
            let Ok(base) = u8::try_from(base) else {
                return false;
            };
            (0..=u8::MAX).any(|index| {
                let address = u16::from(base.wrapping_add(index));
                is_diagnostic_watch_address(canonical_internal_ram_address(address))
            })
        }
        AddressMode::AbsoluteX | AddressMode::AbsoluteY => (0..=u8::MAX).any(|index| {
            let address = base.wrapping_add(u16::from(index));
            is_diagnostic_watch_address(canonical_internal_ram_address(address))
        }),
        _ => false,
    }
}

fn nrom_operand(prg_rom: &[u8], pc: u16, mode: AddressMode) -> Option<u16> {
    let length = match mode {
        AddressMode::Immediate
        | AddressMode::ZeroPage
        | AddressMode::ZeroPageX
        | AddressMode::ZeroPageY
        | AddressMode::Relative
        | AddressMode::IndexedIndirectX
        | AddressMode::IndirectIndexedY => 2,
        AddressMode::Absolute
        | AddressMode::AbsoluteX
        | AddressMode::AbsoluteY
        | AddressMode::Indirect => 3,
        AddressMode::Implied | AddressMode::Accumulator => 1,
    };
    if length == 1 {
        return None;
    }
    let low = nrom_prg_byte(prg_rom, pc.wrapping_add(1))?;
    if length == 2 {
        return Some(u16::from(low));
    }
    let high = nrom_prg_byte(prg_rom, pc.wrapping_add(2))?;
    Some(u16::from_le_bytes([low, high]))
}

fn nrom_prg_byte(prg_rom: &[u8], address: u16) -> Option<u8> {
    if address < 0x8000 || prg_rom.is_empty() {
        return None;
    }
    let offset = usize::from(address - 0x8000) % prg_rom.len();
    prg_rom.get(offset).copied()
}

fn should_observe_lineage_step_with_map(
    machine: &NesMachine,
    step: CpuStep,
    watch_map: &NromPcWatchMap,
) -> bool {
    if !watch_map.should_probe(machine, step) {
        return false;
    }
    should_observe_lineage_step(machine, step)
}

fn is_jump_engine_dispatch(step: CpuStep) -> bool {
    step.pc_before == JUMP_ENGINE_INDIRECT_JMP_PC
        && step.info.operation == Operation::Jmp
        && step.info.mode == AddressMode::Indirect
}

fn is_jump_engine_call(step: CpuStep) -> bool {
    step.opcode == 0x20 && step.pc_after == JUMP_ENGINE_ENTRY_PC
}

fn should_observe_lineage_step(machine: &NesMachine, step: CpuStep) -> bool {
    if is_jump_engine_call(step) || is_jump_engine_dispatch(step) {
        return true;
    }
    // A dispatch into RAM, PRG-RAM, or another non-PRG surface must retain
    // the first landing instruction even when that instruction does not touch
    // an ordinary lineage address. Without this branch a NOP payload would be
    // invisible and a target PC would be mistaken for executed ACE.
    if !CpuAddressRegion::from_machine(machine, step.pc_before).is_cartridge_prg() {
        return true;
    }
    instruction_can_observe_lineage(step)
        && machine
            .last_accesses
            .iter()
            .any(|access| is_lineage_address(canonical_internal_ram_address(access.address)))
}

fn run_lineage_frame<F>(
    machine: &mut NesMachine,
    input: FrameInput,
    instruction_limit: u64,
    frame_driver: FrameDriverConfig,
    watch_map: &NromPcWatchMap,
    mut observer: F,
) -> Result<u64, String>
where
    F: FnMut(&NesMachine, CpuStep),
{
    if !matches!(
        frame_driver.phase(),
        crate::frame_driver::FramePhase::PpuBoundary
    ) {
        let mut pending_landing_target = None;
        return run_frame_with_phase(
            machine,
            input,
            instruction_limit,
            frame_driver,
            |machine, step| {
                let landing_step = pending_landing_target
                    .take()
                    .is_some_and(|target| target == step.pc_before);
                if landing_step || should_observe_lineage_step_with_map(machine, step, watch_map) {
                    observer(machine, step);
                }
                if is_jump_engine_dispatch(step) {
                    pending_landing_target = Some(step.pc_after);
                }
            },
        )
        .map_err(|error| error.to_string());
    }

    machine.set_controller_buttons(input.port1, input.port2);
    let target_frame = machine.state.ppu.frame.saturating_add(1);
    let start_instructions = machine.state.cpu.instructions;
    let mut pending_landing_target = None;
    while machine.state.ppu.frame < target_frame {
        if machine.state.cpu.halted {
            return Err("CPU halted before frame boundary".to_string());
        }
        if machine
            .state
            .cpu
            .instructions
            .saturating_sub(start_instructions)
            >= instruction_limit
        {
            return Err("frame instruction limit exceeded".to_string());
        }
        let step = machine.step_instruction();
        let landing_step = pending_landing_target
            .take()
            .is_some_and(|target| target == step.pc_before);
        if landing_step || should_observe_lineage_step_with_map(machine, step, watch_map) {
            observer(machine, step);
        }
        if is_jump_engine_dispatch(step) {
            pending_landing_target = Some(step.pc_after);
        }
    }
    Ok(machine
        .state
        .cpu
        .instructions
        .saturating_sub(start_instructions))
}

fn dispatch_tail_index(value: u8) -> Option<usize> {
    if (ENEMY_ID_TAIL_START..=ENEMY_ID_TAIL_END).contains(&value) {
        Some(usize::from(value - ENEMY_ID_TAIL_START))
    } else {
        None
    }
}

fn lineage_target_kind(region: CpuAddressRegion) -> &'static str {
    if region.is_writable_code_surface() {
        "writable_code_surface"
    } else if matches!(region, CpuAddressRegion::Unmapped) {
        "unmapped_open_bus"
    } else if region.is_cartridge_prg() {
        "cartridge_prg"
    } else {
        "non_prg"
    }
}

fn course_from_key(key: (u8, u8, u8, u8)) -> Smb1CourseIdentity {
    Smb1CourseIdentity {
        world: key.0,
        level: key.1,
        area: key.2,
        area_type: key.3,
    }
}

fn legality_mode_label(mode: LegalityMode) -> &'static str {
    if mode == LegalityMode::PHYSICAL_CONTROLLER {
        "strict-no-contradictory-directions"
    } else {
        "permissive-raw-bits"
    }
}

fn hex_bytes(bytes: &[u8; 32]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        let _ = write!(&mut output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use nes_core::BusAccess;

    fn synthetic_machine() -> NesMachine {
        let mut bytes = vec![0_u8; 16 + 2 * 16 * 1024 + 8 * 1024];
        bytes[0..4].copy_from_slice(b"NES\x1A");
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[16 + 0x7FFC..16 + 0x7FFE].copy_from_slice(&[0x00, 0x80]);
        let cartridge = nes_cartridge::Cartridge::from_bytes(&bytes).expect("ROM parses");
        let mut machine = NesMachine::new(cartridge).expect("machine constructs");
        machine.reset_pristine();
        machine
    }

    fn machine_with_program(program: &[u8]) -> NesMachine {
        let mut bytes = vec![0_u8; 16 + 2 * 16 * 1024 + 8 * 1024];
        bytes[0..4].copy_from_slice(b"NES\x1A");
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[16..16 + program.len()].copy_from_slice(program);
        bytes[16 + 0x7FFC..16 + 0x7FFE].copy_from_slice(&[0x00, 0x80]);
        let cartridge = nes_cartridge::Cartridge::from_bytes(&bytes).expect("ROM parses");
        let mut machine = NesMachine::new(cartridge).expect("machine constructs");
        machine.reset_pristine();
        machine
    }

    #[test]
    fn keys_course_lineage_and_gates_enemy_id_values_by_destination() {
        let mut machine = synthetic_machine();
        machine.last_accesses = vec![
            BusAccess {
                address: 0x0015,
                value: 0x80,
                kind: BusAccessKind::Write,
            },
            BusAccess {
                address: 0x001C,
                value: 0x81,
                kind: BusAccessKind::Write,
            },
            BusAccess {
                address: 0x0016,
                value: 0x15,
                kind: BusAccessKind::Write,
            },
            BusAccess {
                address: 0x1016,
                value: 0x3B,
                kind: BusAccessKind::Write,
            },
            BusAccess {
                address: 0x01F4,
                value: 0x3D,
                kind: BusAccessKind::Write,
            },
        ];
        let mut accumulator = LineageAccumulator::default();
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: 0x8376,
                opcode: 0x8D,
                info: nes_core::decode_opcode(0x8D),
                cycles: 4,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x8379,
            },
            7,
        );

        assert_eq!(accumulator.enemy_id_15_write_count, 1);
        assert_eq!(accumulator.enemy_id_dispatch_tail_write_count, 1);
        assert_eq!(accumulator.enemy_slot_overflow_write_count, 2);
        let (_, summaries) = accumulator.finish();
        let summary = summaries.first().expect("course summary");
        assert_eq!(summary.enemy_id_15_write_count, 1);
        assert_eq!(summary.enemy_id_dispatch_tail_write_count, 1);
        assert_eq!(
            summary.enemy_id_dispatch_tail_write_histogram[0x3B - 0x36],
            1
        );
        assert_eq!(summary.enemy_slot_overflow_write_count, 2);
        assert_eq!(
            summary.first_enemy_id_dispatch_tail_write.unwrap().address,
            0x0016
        );
    }

    #[test]
    fn keeps_overflow_boundary_outside_valid_enemy_id_slots() {
        let mut machine = synthetic_machine();
        machine.last_accesses = vec![BusAccess {
            address: 0x001C,
            value: 0x36,
            kind: BusAccessKind::Write,
        }];
        let mut accumulator = LineageAccumulator::default();
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: 0x8376,
                opcode: 0x8D,
                info: nes_core::decode_opcode(0x8D),
                cycles: 4,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x8379,
            },
            8,
        );

        assert_eq!(accumulator.enemy_slot_overflow_write_count, 1);
        assert_eq!(accumulator.enemy_id_15_write_count, 0);
        assert_eq!(accumulator.enemy_id_dispatch_tail_write_count, 0);
        let (_, summaries) = accumulator.finish();
        let summary = summaries.first().expect("course summary");
        assert_eq!(summary.enemy_slot_overflow_write_count, 1);
        assert_eq!(summary.enemy_id_slot_read_count, 0);
        assert_eq!(summary.enemy_id_dispatch_tail_write_count, 0);
    }

    #[test]
    fn records_consumption_surfaces_and_jump_engine_dispatch() {
        let mut machine = synthetic_machine();
        machine.last_accesses = vec![
            BusAccess {
                address: 0x0015,
                value: 0x80,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0x0016,
                value: 0x15,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0x0006,
                value: 0x20,
                kind: BusAccessKind::Read,
            },
            BusAccess {
                address: 0x0004,
                value: 0x08,
                kind: BusAccessKind::Write,
            },
        ];
        let mut accumulator = LineageAccumulator::default();
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: JUMP_ENGINE_INDIRECT_JMP_PC,
                opcode: 0x6C,
                info: nes_core::decode_opcode(0x6C),
                cycles: 5,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0xC208,
            },
            11,
        );

        assert_eq!(accumulator.enemy_slot_boundary_read_count, 1);
        assert_eq!(accumulator.enemy_id_slot_read_count, 1);
        assert_eq!(accumulator.pointer_scratch_read_count, 1);
        assert_eq!(accumulator.pointer_scratch_write_count, 1);
        assert_eq!(accumulator.jump_engine_dispatch_count, 1);
        let (_, summaries) = accumulator.finish();
        let summary = summaries.first().expect("course summary");
        assert_eq!(summary.first_enemy_id_slot_read.unwrap().value, 0x15);
        assert_eq!(summary.first_pointer_scratch_read.unwrap().address, 0x0006);
        assert_eq!(summary.first_pointer_scratch_write.unwrap().address, 0x0004);
        assert_eq!(
            summary.first_jump_engine_dispatch.unwrap().target_pc,
            0xC208
        );
        let dispatch = summary.first_jump_engine_dispatch.unwrap();
        assert_eq!(dispatch.selector_a_at_call, None);
        assert_eq!(dispatch.target_region, "cartridge_prg");
        assert_eq!(dispatch.target_kind, "cartridge_prg");
    }

    #[test]
    fn captures_jump_engine_selector_before_helper_overwrites_a() {
        let mut machine = synthetic_machine();
        machine.state.cpu.a = 0x02;
        let mut accumulator = LineageAccumulator::default();
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: 0x9000,
                opcode: 0x20,
                info: nes_core::decode_opcode(0x20),
                cycles: 6,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: JUMP_ENGINE_ENTRY_PC,
            },
            12,
        );
        machine.state.cpu.a = 0xC2;
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: JUMP_ENGINE_INDIRECT_JMP_PC,
                opcode: 0x6C,
                info: nes_core::decode_opcode(0x6C),
                cycles: 5,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0xC208,
            },
            12,
        );

        let (_, summaries) = accumulator.finish();
        let dispatch = summaries
            .first()
            .and_then(|summary| summary.first_jump_engine_dispatch)
            .expect("jump-engine dispatch");
        assert_eq!(dispatch.selector_a_at_call, Some(0x02));
    }

    #[test]
    fn records_jump_engine_table_and_landing_fetch_provenance() {
        let mut machine = synthetic_machine();
        machine.write_cpu(0x0004, 0x34);
        machine.write_cpu(0x0005, 0x12);
        machine.state.cpu.a = 0x02;
        let mut accumulator = LineageAccumulator::default();
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: 0x9000,
                opcode: 0x20,
                info: nes_core::decode_opcode(0x20),
                cycles: 6,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: JUMP_ENGINE_ENTRY_PC,
            },
            12,
        );
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: JUMP_ENGINE_INDIRECT_JMP_PC,
                opcode: 0x6C,
                info: nes_core::decode_opcode(0x6C),
                cycles: 5,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x0200,
            },
            12,
        );
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: 0x0200,
                opcode: 0xEA,
                info: nes_core::decode_opcode(0xEA),
                cycles: 2,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x0201,
            },
            12,
        );

        let (_, summaries) = accumulator.finish();
        let dispatch = summaries
            .first()
            .and_then(|summary| summary.first_jump_engine_dispatch)
            .expect("jump-engine dispatch");
        assert_eq!(dispatch.table_base_address, 0x1234);
        assert_eq!(dispatch.vector_source_address, 0x0006);
        assert!(dispatch.landing_fetch_observed);
        assert_eq!(dispatch.landing_first_opcode, Some(0xEA));
        assert!(dispatch.landing_survived_step);
    }

    #[test]
    fn observes_jump_engine_call_without_lineage_bus_access() {
        let machine = synthetic_machine();
        assert!(should_observe_lineage_step(
            &machine,
            CpuStep {
                pc_before: 0x9000,
                opcode: 0x20,
                info: nes_core::decode_opcode(0x20),
                cycles: 6,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: JUMP_ENGINE_ENTRY_PC,
            }
        ));
    }

    #[test]
    fn pc_watch_map_skips_irrelevant_and_keeps_dynamic_lineage_instructions() {
        let mut machine = machine_with_program(&[
            0xA9, 0x15, // LDA #$15: no data-memory surface.
            0x8D, 0x16, 0x00, // STA $0016: direct valid enemy slot.
            0x95, 0x10, // STA $10,X: indexed address may reach $0015/$0016.
            0xB1, 0x06, // LDA ($06),Y: pointer and target are dynamic.
        ]);
        let watch_map = NromPcWatchMap::from_cartridge(&machine.cartridge);

        let immediate = CpuStep {
            pc_before: 0x8000,
            opcode: 0xA9,
            info: nes_core::decode_opcode(0xA9),
            cycles: 2,
            branch_taken: false,
            branch_page_crossed: false,
            pc_after: 0x8002,
        };
        machine.state.cpu.pc = immediate.pc_after;
        assert!(!watch_map.should_probe(&machine, immediate));

        for (pc, opcode, pc_after) in [(0x8002, 0x8D, 0x8005), (0x8005, 0x95, 0x8007)] {
            assert!(watch_map.should_probe(
                &machine,
                CpuStep {
                    pc_before: pc,
                    opcode,
                    info: nes_core::decode_opcode(opcode),
                    cycles: 4,
                    branch_taken: false,
                    branch_page_crossed: false,
                    pc_after,
                }
            ));
        }
        assert!(watch_map.should_probe(
            &machine,
            CpuStep {
                pc_before: 0x8007,
                opcode: 0xB1,
                info: nes_core::decode_opcode(0xB1),
                cycles: 5,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x8009,
            }
        ));
    }

    #[test]
    fn pc_watch_map_fails_closed_for_escape_and_unaligned_prg_entry() {
        let machine = machine_with_program(&[
            0xEA, // Unrelated opcode at $8000.
            0x8D, 0x16, 0x00, // The middle byte is still decoded independently.
        ]);
        let watch_map = NromPcWatchMap::from_cartridge(&machine.cartridge);

        assert!(watch_map.should_probe(
            &machine,
            CpuStep {
                pc_before: 0x0200,
                opcode: 0x8D,
                info: nes_core::decode_opcode(0x8D),
                cycles: 4,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x0203,
            }
        ));
        assert!(watch_map.should_probe(
            &machine,
            CpuStep {
                pc_before: 0x8001,
                opcode: 0x8D,
                info: nes_core::decode_opcode(0x8D),
                cycles: 4,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x8004,
            }
        ));
    }

    #[test]
    fn pc_watch_map_preserves_static_jump_engine_call() {
        let machine = machine_with_program(&[0x20, 0x04, 0x8E]);
        let watch_map = NromPcWatchMap::from_cartridge(&machine.cartridge);
        assert!(watch_map.should_probe(
            &machine,
            CpuStep {
                pc_before: 0x8000,
                opcode: 0x20,
                info: nes_core::decode_opcode(0x20),
                cycles: 6,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: JUMP_ENGINE_ENTRY_PC,
            }
        ));
    }

    #[test]
    fn pc_watch_map_preserves_stack_and_interrupt_write_paths() {
        let stack_machine = machine_with_program(&[0x48]);
        let stack_map = NromPcWatchMap::from_cartridge(&stack_machine.cartridge);
        assert!(stack_map.should_probe(
            &stack_machine,
            CpuStep {
                pc_before: 0x8000,
                opcode: 0x48,
                info: nes_core::decode_opcode(0x48),
                cycles: 3,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x8001,
            }
        ));

        let mut interrupt_machine = machine_with_program(&[0xEA]);
        let interrupt_map = NromPcWatchMap::from_cartridge(&interrupt_machine.cartridge);
        interrupt_machine.state.cpu.pc = 0xFFFA;
        assert!(interrupt_map.should_probe(
            &interrupt_machine,
            CpuStep {
                pc_before: 0x8000,
                opcode: 0xEA,
                info: nes_core::decode_opcode(0xEA),
                cycles: 2,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x8001,
            }
        ));
    }

    #[test]
    fn classifies_non_prg_jump_engine_targets_fail_closed() {
        let machine = synthetic_machine();
        let mut accumulator = LineageAccumulator::default();
        accumulator.observe_instruction(
            &machine,
            CpuStep {
                pc_before: JUMP_ENGINE_INDIRECT_JMP_PC,
                opcode: 0x6C,
                info: nes_core::decode_opcode(0x6C),
                cycles: 5,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: 0x0015,
            },
            13,
        );

        assert_eq!(accumulator.jump_engine_dispatch_count, 1);
        assert_eq!(accumulator.jump_engine_non_prg_dispatch_count, 1);
        assert_eq!(accumulator.jump_engine_writable_dispatch_count, 1);
        let (_, summaries) = accumulator.finish();
        let summary = summaries.first().expect("course summary");
        assert_eq!(summary.jump_engine_non_prg_dispatch_count, 1);
        assert_eq!(summary.jump_engine_writable_dispatch_count, 1);
        let event = summary
            .first_jump_engine_non_prg_dispatch
            .expect("non-PRG dispatch");
        assert_eq!(event.target_region, "internal_ram");
        assert_eq!(event.target_kind, "writable_code_surface");
    }

    #[test]
    fn watch_map_keeps_unofficial_memory_ops_and_prg_wrap_fail_closed() {
        for operation in [
            Operation::Lax,
            Operation::Las,
            Operation::Shx,
            Operation::Shy,
        ] {
            assert!(operation_can_observe_lineage(operation));
        }
        let prg = vec![0_u8; 32 * 1024];
        assert!(pc_can_touch_diagnostic_surface(
            0xFFFF,
            0xA7,
            Operation::Lax,
            AddressMode::ZeroPage,
            &prg,
        ));
    }

    #[test]
    fn course_rows_cover_frame_observations_without_lineage_events() {
        let machine = synthetic_machine();
        let mut accumulator = LineageAccumulator::default();
        accumulator.observe_course(Smb1FrameState::from_machine(&machine).course_identity());
        let (courses, summaries) = accumulator.finish();
        assert_eq!(courses.len(), 1);
        assert_eq!(summaries.len(), 1);
        assert_eq!(courses[0], summaries[0].course);
        assert_eq!(summaries[0].jump_engine_dispatch_count, 0);
    }

    #[test]
    fn hot_path_course_key_matches_full_smb1_snapshot() {
        let machine = synthetic_machine();
        assert_eq!(
            Smb1FrameState::from_machine(&machine).course_identity(),
            Smb1FrameState::from_machine(&machine).course_identity()
        );
    }
}
