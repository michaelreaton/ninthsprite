//! Deterministic, headless NES debugger primitives.

use std::collections::VecDeque;
use std::fmt;

use nes_cartridge::{mmc1_prg_index, MapperState};
use nes_core::{
    AddressMode, BusAccess, BusAccessKind, CpuState, CpuStep, FdsAddressRegion, FdsMachine,
    FdsPpuReadEvidence, FrameBuffer, FrameRunError, NesMachine, NesState, Operation, Replay,
    ReplayError,
};
use nes_disasm::{
    decode_at_machine, scan_stack_table_dispatches, DecodedInstruction, StackTableDispatchSite,
    SymbolTable,
};

/// Unit used by a debugger step command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepUnit {
    /// Advance one exact PPU dot.
    PpuDot,
    /// Advance one CPU cycle without fetching an instruction.
    CpuCycle,
    /// Execute one CPU instruction.
    Instruction,
    /// Advance until the scanline changes.
    Scanline,
    /// Advance until the frame counter changes.
    Frame,
}

/// Access direction matched by a breakpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakpointKind {
    /// Match an instruction fetch at the address.
    Execute,
    /// Match a bus read at the address.
    Read,
    /// Match a bus write at the address.
    Write,
}

/// A debugger breakpoint or watchpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Breakpoint {
    /// Stable debugger-local identifier.
    pub id: u64,
    /// Address to match.
    pub address: u16,
    /// Execute/read/write match mode.
    pub kind: BreakpointKind,
    /// Whether this breakpoint is active.
    pub enabled: bool,
    /// Optional condition evaluated against the current machine.
    pub condition: Option<Condition>,
    /// Number of times the breakpoint has stopped execution.
    pub hit_count: u64,
}

/// Small condition expression supported by breakpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Condition {
    lhs: ValueRef,
    comparison: Comparison,
    rhs: ValueRef,
}

/// Value source in a breakpoint condition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueRef {
    /// CPU register or timing field.
    Register(Register),
    /// CPU memory byte.
    Memory(u16),
    /// Unsigned literal.
    Literal(u64),
}

/// Register names supported by the expression evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Register {
    /// Accumulator.
    A,
    /// X index.
    X,
    /// Y index.
    Y,
    /// Program counter.
    Pc,
    /// Stack pointer.
    Sp,
    /// Processor status.
    P,
    /// Total CPU cycles.
    Cycles,
    /// Current frame.
    Frame,
    /// Current scanline.
    Scanline,
    /// Current PPU dot.
    Dot,
}

/// Binary comparison supported by the bounded condition language.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Comparison {
    /// Equal.
    Equal,
    /// Not equal.
    NotEqual,
    /// Less than.
    Less,
    /// Less than or equal.
    LessOrEqual,
    /// Greater than.
    Greater,
    /// Greater than or equal.
    GreaterOrEqual,
}

/// Errors returned while parsing a breakpoint condition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConditionError {
    /// No supported comparison operator was found.
    MissingOperator,
    /// One side of the comparison was empty or invalid.
    InvalidOperand(String),
}

impl fmt::Display for ConditionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOperator => formatter.write_str("condition has no supported comparison"),
            Self::InvalidOperand(operand) => {
                write!(formatter, "invalid condition operand: {operand}")
            }
        }
    }
}

impl std::error::Error for ConditionError {}

impl Condition {
    /// Parse a condition such as A == 0x00 or [0x00FE] != 0.
    pub fn parse(input: &str) -> Result<Self, ConditionError> {
        let operators = [
            ("==", Comparison::Equal),
            ("!=", Comparison::NotEqual),
            (">=", Comparison::GreaterOrEqual),
            ("<=", Comparison::LessOrEqual),
            (">", Comparison::Greater),
            ("<", Comparison::Less),
        ];
        for (operator, comparison) in operators {
            if let Some((lhs, rhs)) = input.split_once(operator) {
                return Ok(Self {
                    lhs: parse_value_ref(lhs.trim())?,
                    comparison,
                    rhs: parse_value_ref(rhs.trim())?,
                });
            }
        }
        Err(ConditionError::MissingOperator)
    }

    /// Evaluate this condition against a machine snapshot.
    pub fn evaluate(&self, machine: &NesMachine) -> bool {
        let lhs = self.lhs.value(machine);
        let rhs = self.rhs.value(machine);
        match self.comparison {
            Comparison::Equal => lhs == rhs,
            Comparison::NotEqual => lhs != rhs,
            Comparison::Less => lhs < rhs,
            Comparison::LessOrEqual => lhs <= rhs,
            Comparison::Greater => lhs > rhs,
            Comparison::GreaterOrEqual => lhs >= rhs,
        }
    }
}

impl ValueRef {
    fn value(&self, machine: &NesMachine) -> u64 {
        match self {
            Self::Register(register) => match register {
                Register::A => u64::from(machine.state.cpu.a),
                Register::X => u64::from(machine.state.cpu.x),
                Register::Y => u64::from(machine.state.cpu.y),
                Register::Pc => u64::from(machine.state.cpu.pc),
                Register::Sp => u64::from(machine.state.cpu.sp),
                Register::P => u64::from(machine.state.cpu.status),
                Register::Cycles => machine.state.cpu.cycles,
                Register::Frame => machine.state.ppu.frame,
                Register::Scanline => u64::from(machine.state.ppu.scanline),
                Register::Dot => u64::from(machine.state.ppu.dot),
            },
            Self::Memory(address) => u64::from(machine.peek_cpu(*address)),
            Self::Literal(value) => *value,
        }
    }
}

/// Reason a debugger run stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// A breakpoint or watchpoint matched.
    Breakpoint(u64),
    /// The CPU executed a halting undocumented opcode.
    Halted,
    /// The caller's bounded step/run limit was reached.
    Limit,
    /// A direct step completed without a stop condition.
    Completed,
    /// The debugger observed a CPU program counter outside the cartridge PRG
    /// address space before executing another instruction.
    ExecutionOutsideCartridge,
}

/// CPU address-space region used by the opt-in execution-surface audit.
///
/// This is a bus-address classification, not a claim about whether every
/// address in a region currently returns useful data. In particular, the
/// unmapped region is the open-bus boundary relevant to SMB1 ACE research.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuAddressRegion {
    /// Internal 2 KiB work RAM and its mirrors.
    InternalRam,
    /// PPU register mirrors.
    PpuRegisters,
    /// APU, controller, and test-register range.
    ApuIo,
    /// Unmapped/open-bus CPU range.
    Unmapped,
    /// Cartridge PRG-RAM/NVRAM window.
    PrgRam,
    /// Cartridge PRG-ROM/banked code window.
    CartridgePrg,
}

impl CpuAddressRegion {
    /// Classify a 16-bit CPU address.
    #[must_use]
    pub const fn from_address(address: u16) -> Self {
        match address {
            0x0000..=0x1FFF => Self::InternalRam,
            0x2000..=0x3FFF => Self::PpuRegisters,
            0x4000..=0x4017 => Self::ApuIo,
            0x4018..=0x5FFF => Self::Unmapped,
            0x6000..=0x7FFF => Self::PrgRam,
            0x8000..=0xFFFF => Self::CartridgePrg,
        }
    }

    /// Classify an address using the loaded cartridge's initial mapping.
    ///
    /// Mapper 40 is the important exception to the address-only table: its
    /// fixed bank 6 occupies `$6000-$7FFF`, so that range is immutable
    /// cartridge PRG rather than PRG-RAM. Dynamic bank selection is still
    /// reported as cartridge PRG; the mapper trace carries the selected bank.
    #[must_use]
    pub fn from_machine(machine: &NesMachine, address: u16) -> Self {
        if machine.cartridge.header.mapper == 40 && (0x6000..=0x7FFF).contains(&address) {
            Self::CartridgePrg
        } else {
            Self::from_address(address)
        }
    }

    /// Return the stable machine-readable report label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::InternalRam => "internal_ram",
            Self::PpuRegisters => "ppu_registers",
            Self::ApuIo => "apu_io",
            Self::Unmapped => "unmapped_open_bus",
            Self::PrgRam => "prg_ram",
            Self::CartridgePrg => "cartridge_prg",
        }
    }

    /// Return the fixed counter slot for this region.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::InternalRam => 0,
            Self::PpuRegisters => 1,
            Self::ApuIo => 2,
            Self::Unmapped => 3,
            Self::PrgRam => 4,
            Self::CartridgePrg => 5,
        }
    }

    /// Whether instruction bytes fetched from this region are writable code
    /// surface candidates rather than immutable cartridge PRG.
    #[must_use]
    pub const fn is_writable_code_surface(self) -> bool {
        matches!(self, Self::InternalRam | Self::PrgRam)
    }

    /// Whether this is the normal immutable/banked cartridge code region.
    #[must_use]
    pub const fn is_cartridge_prg(self) -> bool {
        matches!(self, Self::CartridgePrg)
    }
}

/// Compact mapper state attached to instruction-boundary diagnostics.
///
/// The snapshot is intentionally fixed-width and copyable. It exposes the
/// bank/IRQ facts needed to interpret a live Mapper 40 trace without making
/// the emulator hot path allocate or retaining the full mapper enum in every
/// report event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapperTraceState {
    /// Numeric mapper ID.
    pub mapper_id: u16,
    /// Selected PRG bank when the mapper has one directly relevant to code.
    pub prg_bank: Option<u8>,
    /// Whether the mapper IRQ counter is enabled.
    pub irq_enabled: bool,
    /// Whether the mapper currently asserts an IRQ.
    pub irq_pending: bool,
    /// Mapper IRQ counter, where applicable.
    pub irq_counter: u16,
}

impl MapperTraceState {
    /// Snapshot the mapper state at the current machine boundary.
    #[must_use]
    pub const fn from_machine(machine: &NesMachine) -> Self {
        Self::from_mapper(machine.state.mapper)
    }

    /// Convert the copyable mapper enum into the compact trace contract.
    #[must_use]
    pub const fn from_mapper(mapper: MapperState) -> Self {
        let (prg_bank, irq_enabled, irq_pending, irq_counter) = match mapper {
            MapperState::Nrom | MapperState::Cnrom { .. } => (None, false, false, 0),
            MapperState::Uxrom { prg_bank }
            | MapperState::Axrom { prg_bank }
            | MapperState::ColorDreams { prg_bank, .. }
            | MapperState::Mapper34 { prg_bank, .. }
            | MapperState::Mmc1 { prg_bank, .. } => (Some(prg_bank), false, false, 0),
            MapperState::Mmc3 {
                irq_counter,
                irq_enabled,
                irq_pending,
                ..
            } => (None, irq_enabled, irq_pending, irq_counter as u16),
            MapperState::Mmc5 {
                prg_banks,
                irq_enabled,
                irq_pending,
                scanline_counter,
                ..
            } => (
                Some(prg_banks[4]),
                irq_enabled,
                irq_pending,
                scanline_counter as u16,
            ),
            MapperState::Vrc2a { prg_bank0, .. } => (Some(prg_bank0), false, false, 0),
            MapperState::Action53 { prg_bank0, .. } => {
                (Some(prg_bank0.to_le_bytes()[0]), false, false, 0)
            }
            MapperState::Mapper40 {
                prg_bank,
                irq_enabled,
                irq_pending,
                irq_counter,
            } => (Some(prg_bank), irq_enabled, irq_pending, irq_counter),
        };
        Self {
            mapper_id: mapper.mapper_type().id(),
            prg_bank,
            irq_enabled,
            irq_pending,
            irq_counter,
        }
    }
}

/// Dynamic classification of a stack-table dispatch target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StackTableTargetKind {
    /// Target matches the statically recognized PRG pointer-table prefix.
    StaticPrg,
    /// Target remains in PRG but was outside the statically retained prefix.
    PrgOutsideStaticTable,
    /// Target is internal or cartridge-backed writable RAM.
    WritableRam,
    /// Target is an unmapped/open-bus CPU address.
    UnmappedOpenBus,
    /// Target is a PPU/APU/controller register.
    IoRegister,
}

impl StackTableTargetKind {
    /// Stable machine-readable label for AI/report consumers.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::StaticPrg => "static_prg",
            Self::PrgOutsideStaticTable => "prg_outside_static_table",
            Self::WritableRam => "writable_ram",
            Self::UnmappedOpenBus => "unmapped_open_bus",
            Self::IoRegister => "io_register",
        }
    }
}

/// Classification of the last instruction that produced a JumpEngine
/// selector accumulator value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StackTableSelectorSourceKind {
    /// A load-like instruction supplied the accumulator value.
    DirectLoad,
    /// An arithmetic, shift, rotate, or unofficial ALU instruction produced
    /// the value.
    ComputedAlu,
    /// An immediate logical mask transformed the prior accumulator value.
    MaskedBitwise,
    /// A stack pull supplied the accumulator value.
    StackPull,
    /// A register-transfer instruction supplied the accumulator value.
    Transfer,
    /// The observer has not seen an accumulator-producing instruction yet.
    Unknown,
}

impl StackTableSelectorSourceKind {
    /// Stable machine-readable label for AI/report consumers.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DirectLoad => "direct_load",
            Self::ComputedAlu => "computed_alu",
            Self::MaskedBitwise => "masked_bitwise",
            Self::StackPull => "stack_pull",
            Self::Transfer => "transfer",
            Self::Unknown => "unknown",
        }
    }
}

/// Conservative controller-lineage classification for a JumpEngine selector.
///
/// This is a bounded dynamic data-flow hint, not a proof that a selector can
/// be chosen arbitrarily. In particular, `autonomous_state` means that the
/// observed source was not on the tracked controller path; it does not prove
/// that every other machine input is independent of the controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StackTableControllerLineage {
    /// The value was read directly from controller port 1 or port 2.
    DirectJoypadRead,
    /// The value came from a controller buffer or normalized button byte.
    BufferedControllerState,
    /// The value was derived from a value that carried controller lineage.
    InputDerivedState,
    /// The observed value came from a constant or non-controller source.
    AutonomousState,
    /// Controller and non-controller/unknown sources were combined.
    MixedOrUnverified,
    /// No bounded lineage could be established.
    Unverified,
}

impl StackTableControllerLineage {
    /// Stable machine-readable label for AI/report consumers.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DirectJoypadRead => "direct_joypad_read",
            Self::BufferedControllerState => "buffered_controller_state",
            Self::InputDerivedState => "input_derived_state",
            Self::AutonomousState => "autonomous_state",
            Self::MixedOrUnverified => "mixed_or_unverified",
            Self::Unverified => "unverified",
        }
    }

    const fn is_input_lineage(self) -> bool {
        matches!(
            self,
            Self::DirectJoypadRead | Self::BufferedControllerState | Self::InputDerivedState
        )
    }

    const fn is_unknown(self) -> bool {
        matches!(self, Self::MixedOrUnverified | Self::Unverified)
    }

    /// Combine two byte lineages without claiming more control than the
    /// observed data-flow proves.
    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        if matches!(self, Self::MixedOrUnverified) || matches!(other, Self::MixedOrUnverified) {
            return Self::MixedOrUnverified;
        }
        if self.is_unknown() || other.is_unknown() {
            return if matches!(self, Self::Unverified) && matches!(other, Self::Unverified) {
                Self::Unverified
            } else {
                Self::MixedOrUnverified
            };
        }
        if self.is_input_lineage() && other.is_input_lineage() {
            return if matches!(self, Self::DirectJoypadRead)
                && matches!(other, Self::DirectJoypadRead)
            {
                Self::DirectJoypadRead
            } else if matches!(self, Self::BufferedControllerState)
                && matches!(other, Self::BufferedControllerState)
            {
                Self::BufferedControllerState
            } else {
                Self::InputDerivedState
            };
        }
        if self.is_input_lineage() || other.is_input_lineage() {
            return Self::InputDerivedState;
        }
        Self::AutonomousState
    }
}

/// Fixed-width provenance for the accumulator value captured at a recognized
/// JumpEngine caller. This is diagnostic source information, not a proof that
/// the value is controllable from a legal input stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTableSelectorOrigin {
    /// Address of the last instruction that produced the accumulator value.
    pub source_pc: Option<u16>,
    /// Opcode of the last accumulator-producing instruction.
    pub source_opcode: Option<u8>,
    /// How the source instruction produced the accumulator value.
    pub source_kind: StackTableSelectorSourceKind,
    /// Effective bus address read by a load/pull, when identifiable.
    pub source_address: Option<u16>,
    /// Prior accumulator value before the final ALU/mask operation, or the
    /// loaded/pulled value for a direct source.
    pub source_value: Option<u8>,
    /// Immediate logical mask applied by the source instruction, when one is
    /// directly observable.
    pub mask: Option<u8>,
    /// Conservative controller/input lineage for the selector value.
    pub controller_lineage: StackTableControllerLineage,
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

impl Default for StackTableSelectorOrigin {
    fn default() -> Self {
        Self {
            source_pc: None,
            source_opcode: None,
            source_kind: StackTableSelectorSourceKind::Unknown,
            source_address: None,
            source_value: None,
            mask: None,
            controller_lineage: StackTableControllerLineage::Unverified,
            source_instruction_index: None,
            source_input_frame: None,
            source_ppu_frame: None,
            source_scanline: None,
            source_dot: None,
        }
    }
}

/// Raw SMB1/SMB2J-like course state sampled at a completed stack-table
/// dispatch. These addresses are a diagnostic context hint, not a universal
/// NES memory-map contract; consumers must not interpret them as course data
/// for an unrelated ROM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StackTableDispatchContext {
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

impl StackTableDispatchContext {
    fn from_machine(machine: &NesMachine) -> Self {
        Self {
            operation_mode: machine.peek_cpu(0x0770),
            operation_mode_task: machine.peek_cpu(0x0772),
            level_number: machine.peek_cpu(0x075C),
            world_number: machine.peek_cpu(0x075F),
            area_number: machine.peek_cpu(0x0760),
            area_type: machine.peek_cpu(0x074E),
            engine_subroutine: machine.peek_cpu(0x000E),
            player_state: machine.peek_cpu(0x001D),
            frame_rule: machine.peek_cpu(0x077F),
        }
    }

    fn level_identity(self) -> (u8, u8, u8, u8) {
        (
            self.world_number,
            self.level_number,
            self.area_number,
            self.area_type,
        )
    }
}

/// One dynamically observed SMB1/SMB2J-style stack-table dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTableDispatchEvent {
    /// Source input frame, or `None` for a clean-reset instruction audit.
    pub input_frame: Option<usize>,
    /// Zero-based instruction index in the bounded audit.
    pub instruction_index: u64,
    /// CPU cycles after the terminal indirect jump instruction.
    pub cpu_cycles: u64,
    /// PPU frame at the terminal indirect jump instruction.
    pub frame: u64,
    /// PPU scanline at the terminal indirect jump instruction.
    pub scanline: u16,
    /// PPU dot at the terminal indirect jump instruction.
    pub dot: u16,
    /// SMB1/SMB2J-like course and execution context at this dispatch.
    pub smb1_context: StackTableDispatchContext,
    /// Direct JSR caller recognized by static analysis.
    pub call_address: u16,
    /// Stack-table helper address.
    pub helper_address: u16,
    /// Pointer-table base immediately after the JSR caller.
    pub table_address: u16,
    /// Accumulator value at helper entry.
    pub selector_a: u8,
    /// Effective pointer-table entry after the helper's wrapping ASL.
    pub table_index: u8,
    /// Actual target pointer loaded by the helper.
    pub target_pc: u16,
    /// Address-space region of the selected target.
    pub target_region: CpuAddressRegion,
    /// Fail-closed target classification.
    pub target_kind: StackTableTargetKind,
    /// Statically retained target at the selected index, if any.
    pub static_target: Option<u16>,
    /// Raw target retained by the bounded static scan, if any.
    pub raw_target: Option<u16>,
    /// Accumulator-source provenance retained at the caller boundary.
    pub selector_origin: StackTableSelectorOrigin,
}

/// The instruction boundary immediately following a non-static stack-table
/// dispatch. This is the decisive runtime distinction between a pointer or
/// target observation and an actual CPU fetch from that target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTableDispatchFetchEvent {
    /// Source input frame, or `None` for a clean-reset instruction audit.
    pub input_frame: Option<usize>,
    /// Zero-based instruction index of the instruction after the dispatch.
    pub instruction_index: u64,
    /// CPU cycles after the follow-up instruction and any interrupt service.
    pub cpu_cycles: u64,
    /// PPU frame at the follow-up instruction boundary.
    pub frame: u64,
    /// PPU scanline at the follow-up instruction boundary.
    pub scanline: u16,
    /// PPU dot at the follow-up instruction boundary.
    pub dot: u16,
    /// PC that fetched the follow-up opcode.
    pub source_pc: u16,
    /// PC after the follow-up instruction and any interrupt service.
    pub target_pc: u16,
    /// Region containing the follow-up opcode fetch.
    pub source_region: CpuAddressRegion,
    /// Region containing the next PC after the follow-up instruction.
    pub target_region: CpuAddressRegion,
    /// Opcode fetched by the follow-up instruction.
    pub opcode: u8,
    /// Whether the follow-up fetched from the dispatch's reported target PC.
    pub fetched_dispatch_target: bool,
}

/// A completed non-static dispatch plus its first observed follow-up fetch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTableDispatchFollowupEvent {
    /// The dispatch that established the candidate target.
    pub dispatch: StackTableDispatchEvent,
    /// The next observed CPU instruction boundary.
    pub next_fetch: StackTableDispatchFetchEvent,
}

/// A bounded per-caller aggregate that keeps selector reachability visible
/// even when the detailed dispatch identity table is saturated. The first
/// high-index and first non-static follow-up retain the evidence needed to
/// prioritize a candidate without logging every ordinary dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTableDispatchSiteHistogramEntry {
    /// Direct JSR caller address.
    pub call_address: u16,
    /// Stack-table helper address.
    pub helper_address: u16,
    /// Pointer-table base address.
    pub table_address: u16,
    /// Number of completed dispatches from this caller/table site.
    pub total_dispatches: u64,
    /// Maximum raw accumulator selector observed at this site.
    pub max_selector_a: u8,
    /// Maximum effective table index observed at this site.
    pub max_table_index: u8,
    /// First dispatch observed for the site.
    pub first_event: StackTableDispatchEvent,
    /// First dispatch that reached the maximum effective index.
    pub max_index_event: StackTableDispatchEvent,
    /// First non-static target observed for the site.
    pub first_non_static_target: Option<StackTableDispatchEvent>,
    /// First observed next fetch after a non-static target at the site.
    pub first_non_static_followup: Option<StackTableDispatchFollowupEvent>,
}

impl StackTableDispatchSiteHistogramEntry {
    fn new(event: StackTableDispatchEvent) -> Self {
        let mut entry = Self {
            call_address: event.call_address,
            helper_address: event.helper_address,
            table_address: event.table_address,
            total_dispatches: 0,
            max_selector_a: event.selector_a,
            max_table_index: event.table_index,
            first_event: event,
            max_index_event: event,
            first_non_static_target: None,
            first_non_static_followup: None,
        };
        entry.record(event);
        entry
    }

    fn matches_site(&self, event: StackTableDispatchEvent) -> bool {
        self.call_address == event.call_address
            && self.helper_address == event.helper_address
            && self.table_address == event.table_address
    }

    fn record(&mut self, event: StackTableDispatchEvent) {
        self.total_dispatches = self.total_dispatches.saturating_add(1);
        if event.selector_a > self.max_selector_a {
            self.max_selector_a = event.selector_a;
        }
        if event.table_index > self.max_table_index {
            self.max_table_index = event.table_index;
            self.max_index_event = event;
        }
        if !matches!(event.target_kind, StackTableTargetKind::StaticPrg)
            && self.first_non_static_target.is_none()
        {
            self.first_non_static_target = Some(event);
        }
    }
}

/// A bounded identity aggregate for completed stack-table dispatches.
///
/// The first event retains the full call/selector/target provenance. Later
/// occurrences update only the count and compact last-seen location so the
/// report remains useful without retaining an instruction log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTableDispatchHistogramEntry {
    /// Number of completed dispatches with the same call/selector/target
    /// identity.
    pub count: u64,
    /// First full event observed for this identity.
    pub first_event: StackTableDispatchEvent,
    /// Replay input frame of the most recent occurrence, if applicable.
    pub last_input_frame: Option<usize>,
    /// Instruction index of the most recent occurrence.
    pub last_instruction_index: u64,
    /// PPU frame of the most recent occurrence.
    pub last_frame: u64,
}

impl StackTableDispatchHistogramEntry {
    fn new(event: StackTableDispatchEvent) -> Self {
        Self {
            count: 1,
            first_event: event,
            last_input_frame: event.input_frame,
            last_instruction_index: event.instruction_index,
            last_frame: event.frame,
        }
    }

    fn matches_identity(&self, event: StackTableDispatchEvent) -> bool {
        let first = self.first_event;
        first.smb1_context.level_identity() == event.smb1_context.level_identity()
            && first.call_address == event.call_address
            && first.helper_address == event.helper_address
            && first.table_address == event.table_address
            && first.selector_a == event.selector_a
            && first.table_index == event.table_index
            && first.target_pc == event.target_pc
            && first.target_region == event.target_region
            && first.target_kind == event.target_kind
    }

    fn record(&mut self, event: StackTableDispatchEvent) {
        self.count = self.count.saturating_add(1);
        self.last_input_frame = event.input_frame;
        self.last_instruction_index = event.instruction_index;
        self.last_frame = event.frame;
    }
}

/// A bounded aggregate of completed stack-table dispatches for one SMB1-like
/// level identity. The first event and first non-static target preserve
/// enough provenance to investigate a rare level-specific candidate without
/// retaining every dispatch identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTableDispatchLevelHistogramEntry {
    /// SMB1 world identity sampled at dispatch time.
    pub world_number: u8,
    /// SMB1 level identity sampled at dispatch time.
    pub level_number: u8,
    /// SMB1 area identity sampled at dispatch time.
    pub area_number: u8,
    /// SMB1 area-type identity sampled at dispatch time.
    pub area_type: u8,
    /// Number of completed dispatches in this level identity.
    pub total_dispatches: u64,
    /// Dispatches whose selected target was in the static PRG prefix.
    pub static_prg_dispatches: u64,
    /// Dispatches whose selected target was PRG outside the static prefix.
    pub prg_outside_static_dispatches: u64,
    /// Dispatches whose selected target was outside cartridge PRG.
    pub non_prg_dispatches: u64,
    /// Dispatches whose selected target was a writable code surface.
    pub writable_dispatches: u64,
    /// Dispatches whose selected target was unmapped/open bus.
    pub open_bus_dispatches: u64,
    /// First full event observed for this level identity.
    pub first_event: StackTableDispatchEvent,
    /// First event whose target was not a statically retained PRG target.
    pub first_non_static_target: Option<StackTableDispatchEvent>,
    /// Replay input frame of the most recent occurrence, if applicable.
    pub last_input_frame: Option<usize>,
    /// Instruction index of the most recent occurrence.
    pub last_instruction_index: u64,
    /// PPU frame of the most recent occurrence.
    pub last_frame: u64,
}

impl StackTableDispatchLevelHistogramEntry {
    fn new(event: StackTableDispatchEvent) -> Self {
        let mut entry = Self {
            world_number: event.smb1_context.world_number,
            level_number: event.smb1_context.level_number,
            area_number: event.smb1_context.area_number,
            area_type: event.smb1_context.area_type,
            total_dispatches: 0,
            static_prg_dispatches: 0,
            prg_outside_static_dispatches: 0,
            non_prg_dispatches: 0,
            writable_dispatches: 0,
            open_bus_dispatches: 0,
            first_event: event,
            first_non_static_target: None,
            last_input_frame: event.input_frame,
            last_instruction_index: event.instruction_index,
            last_frame: event.frame,
        };
        entry.record(event);
        entry
    }

    fn matches_level(&self, event: StackTableDispatchEvent) -> bool {
        self.world_number == event.smb1_context.world_number
            && self.level_number == event.smb1_context.level_number
            && self.area_number == event.smb1_context.area_number
            && self.area_type == event.smb1_context.area_type
    }

    fn record(&mut self, event: StackTableDispatchEvent) {
        self.total_dispatches = self.total_dispatches.saturating_add(1);
        if matches!(event.target_kind, StackTableTargetKind::StaticPrg) {
            self.static_prg_dispatches = self.static_prg_dispatches.saturating_add(1);
        } else if matches!(
            event.target_kind,
            StackTableTargetKind::PrgOutsideStaticTable
        ) {
            self.prg_outside_static_dispatches =
                self.prg_outside_static_dispatches.saturating_add(1);
        }
        if !event.target_region.is_cartridge_prg() {
            self.non_prg_dispatches = self.non_prg_dispatches.saturating_add(1);
        }
        if matches!(event.target_kind, StackTableTargetKind::WritableRam) {
            self.writable_dispatches = self.writable_dispatches.saturating_add(1);
        }
        if matches!(event.target_kind, StackTableTargetKind::UnmappedOpenBus) {
            self.open_bus_dispatches = self.open_bus_dispatches.saturating_add(1);
        }
        if !matches!(event.target_kind, StackTableTargetKind::StaticPrg)
            && self.first_non_static_target.is_none()
        {
            self.first_non_static_target = Some(event);
        }
        self.last_input_frame = event.input_frame;
        self.last_instruction_index = event.instruction_index;
        self.last_frame = event.frame;
    }
}

/// Fixed-capacity dynamic stack-table evidence for one bounded audit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackTableDispatchReport {
    /// Total completed helper dispatches observed.
    pub total_dispatches: u64,
    /// Dispatches whose selected target was in the static PRG prefix.
    pub static_prg_dispatches: u64,
    /// Dispatches whose selected target was PRG outside the static prefix.
    pub prg_outside_static_dispatches: u64,
    /// Dispatches whose selected target was outside cartridge PRG.
    pub non_prg_dispatches: u64,
    /// Dispatches whose selected target was a writable code surface.
    pub writable_dispatches: u64,
    /// Dispatches whose selected target was unmapped/open bus.
    pub open_bus_dispatches: u64,
    /// First target outside cartridge PRG.
    pub first_non_prg: Option<StackTableDispatchEvent>,
    /// First target in a writable code surface.
    pub first_writable: Option<StackTableDispatchEvent>,
    /// First target in unmapped/open-bus space.
    pub first_open_bus: Option<StackTableDispatchEvent>,
    /// Bounded event samples retained for AI consumers.
    pub samples: Vec<StackTableDispatchEvent>,
    /// Bounded identity aggregates for all completed dispatches.
    pub identity_histogram: Vec<StackTableDispatchHistogramEntry>,
    /// Dispatch events whose new identities could not fit in the histogram.
    pub identity_histogram_omitted_events: u64,
    /// Bounded aggregates keyed only by SMB1-like level identity. This keeps
    /// rare per-level evidence visible even after the detailed identity table
    /// reaches its cap.
    pub level_identity_histogram: Vec<StackTableDispatchLevelHistogramEntry>,
    /// New level identities omitted after the level aggregate reaches its cap.
    pub level_identity_histogram_omitted_events: u64,
    /// Bounded follow-ups for non-static dispatches. A follow-up proves what
    /// the CPU fetched next; it does not by itself prove useful payload
    /// control or ACE.
    pub post_dispatch_followups: Vec<StackTableDispatchFollowupEvent>,
    /// Non-static follow-ups omitted after the follow-up cap was reached.
    pub post_dispatch_followups_omitted_events: u64,
    /// Non-static dispatches for which no next instruction was observed before
    /// the bounded trace ended or halted.
    pub post_dispatch_followups_unobserved: u64,
    /// Bounded caller/table aggregates for selector reachability and target
    /// provenance.
    pub site_histogram: Vec<StackTableDispatchSiteHistogramEntry>,
    /// Dispatches from new caller/table sites omitted after the site cap.
    pub site_histogram_omitted_events: u64,
    /// Bounded identity aggregates for every non-static-PRG dispatch. This
    /// separate cap prevents ordinary PRG traffic from hiding rare targets.
    pub exceptional_identity_histogram: Vec<StackTableDispatchHistogramEntry>,
    /// Non-static-PRG dispatch events omitted from the exceptional histogram.
    pub exceptional_identity_histogram_omitted_events: u64,
}

/// Maximum number of dynamic stack-table events retained by an audit.
pub const STACK_TABLE_DISPATCH_SAMPLE_CAPACITY: usize = 32;
/// Maximum number of distinct dispatch identities retained by an audit.
pub const STACK_TABLE_DISPATCH_HISTOGRAM_CAPACITY: usize = 128;
/// Maximum number of distinct SMB1-like level identities retained by an audit.
pub const STACK_TABLE_DISPATCH_LEVEL_HISTOGRAM_CAPACITY: usize = 64;
/// Maximum number of non-static dispatch follow-ups retained by an audit.
pub const STACK_TABLE_DISPATCH_POST_FETCH_CAPACITY: usize = 128;
/// Maximum number of distinct caller/table sites retained by an audit.
pub const STACK_TABLE_DISPATCH_SITE_HISTOGRAM_CAPACITY: usize = 32;
/// Maximum number of distinct non-static-PRG dispatch identities retained by
/// an audit. This cap is independent of ordinary static-PRG traffic.
pub const STACK_TABLE_DISPATCH_EXCEPTIONAL_HISTOGRAM_CAPACITY: usize = 32;

impl Default for StackTableDispatchReport {
    fn default() -> Self {
        Self {
            total_dispatches: 0,
            static_prg_dispatches: 0,
            prg_outside_static_dispatches: 0,
            non_prg_dispatches: 0,
            writable_dispatches: 0,
            open_bus_dispatches: 0,
            first_non_prg: None,
            first_writable: None,
            first_open_bus: None,
            samples: Vec::with_capacity(STACK_TABLE_DISPATCH_SAMPLE_CAPACITY),
            identity_histogram: Vec::with_capacity(STACK_TABLE_DISPATCH_HISTOGRAM_CAPACITY),
            identity_histogram_omitted_events: 0,
            level_identity_histogram: Vec::with_capacity(
                STACK_TABLE_DISPATCH_LEVEL_HISTOGRAM_CAPACITY,
            ),
            level_identity_histogram_omitted_events: 0,
            post_dispatch_followups: Vec::with_capacity(STACK_TABLE_DISPATCH_POST_FETCH_CAPACITY),
            post_dispatch_followups_omitted_events: 0,
            post_dispatch_followups_unobserved: 0,
            site_histogram: Vec::with_capacity(STACK_TABLE_DISPATCH_SITE_HISTOGRAM_CAPACITY),
            site_histogram_omitted_events: 0,
            exceptional_identity_histogram: Vec::with_capacity(
                STACK_TABLE_DISPATCH_EXCEPTIONAL_HISTOGRAM_CAPACITY,
            ),
            exceptional_identity_histogram_omitted_events: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveStackTableDispatch {
    site_index: usize,
    selector_a: u8,
    selector_origin: StackTableSelectorOrigin,
}

#[derive(Debug, Clone, Copy)]
struct StackTableLineageSnapshot {
    a: StackTableControllerLineage,
    x: StackTableControllerLineage,
    y: StackTableControllerLineage,
    carry: StackTableControllerLineage,
}

#[derive(Debug, Clone)]
struct StackTableDispatchTracker {
    sites: Vec<StackTableDispatchSite>,
    active: Option<ActiveStackTableDispatch>,
    pending_non_static_dispatch: Option<StackTableDispatchEvent>,
    selector_origin: StackTableSelectorOrigin,
    last_a: u8,
    a_lineage: StackTableControllerLineage,
    x_lineage: StackTableControllerLineage,
    y_lineage: StackTableControllerLineage,
    carry_lineage: StackTableControllerLineage,
    /// One byte of conservative lineage per mirrored internal-RAM byte. The
    /// fixed array keeps this observer allocation-free and bounded while
    /// allowing selector state outside the usual SMB1 control bytes.
    memory_lineage: [StackTableControllerLineage; 0x0800],
}

impl StackTableDispatchTracker {
    fn new(machine: &NesMachine) -> Self {
        Self {
            sites: scan_stack_table_dispatches(&machine.cartridge),
            active: None,
            pending_non_static_dispatch: None,
            selector_origin: StackTableSelectorOrigin::default(),
            last_a: machine.state.cpu.a,
            a_lineage: StackTableControllerLineage::Unverified,
            x_lineage: StackTableControllerLineage::Unverified,
            y_lineage: StackTableControllerLineage::Unverified,
            carry_lineage: StackTableControllerLineage::Unverified,
            memory_lineage: [StackTableControllerLineage::Unverified; 0x0800],
        }
    }

    fn observe_observation(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) -> Option<(StackTableDispatchEvent, StackTableSelectorOrigin)> {
        self.observe_observation_with_mode(machine, step, instruction_index, input_frame, true)
    }

    fn observe_observation_without_lineage(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) -> Option<StackTableDispatchEvent> {
        self.observe_observation_with_mode(machine, step, instruction_index, input_frame, false)
            .map(|(event, _origin)| event)
    }

    fn observe_observation_with_mode(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
        track_lineage: bool,
    ) -> Option<(StackTableDispatchEvent, StackTableSelectorOrigin)> {
        if track_lineage {
            self.update_dataflow(machine, step, instruction_index, input_frame);
        } else if self.active.is_none() && step.opcode != 0x20 {
            // A fast index only needs to inspect recognized JSR callers and
            // the helper instructions of an active dispatch. Avoid scanning
            // the static site list for every ordinary CPU instruction.
            return None;
        }

        if let Some(active) = self.active {
            let site = &self.sites[active.site_index];
            let helper_exit = site
                .helper_address
                .wrapping_add(u16::from(site.helper_exit_offset));
            if step.pc_before == helper_exit && step.opcode == 0x6C {
                // Some games reuse the same zero-page pair for the
                // popped return/table pointer and the selected target. By
                // the terminal JMP the source pointer has been overwritten,
                // so the static caller address is the authoritative table
                // identity for that helper shape.
                let table_address = if site.table_pointer_address == site.target_pointer_address {
                    site.table_address
                } else {
                    u16::from_le_bytes([
                        machine.peek_cpu(site.table_pointer_address),
                        machine.peek_cpu(site.table_pointer_address.wrapping_add(1)),
                    ])
                    .wrapping_add(1)
                };
                if table_address == site.table_address {
                    let table_index = active.selector_a & 0x7F;
                    let target_pc = u16::from_le_bytes([
                        machine.peek_cpu(site.target_pointer_address),
                        machine.peek_cpu(site.target_pointer_address.wrapping_add(1)),
                    ]);
                    let target_region = CpuAddressRegion::from_machine(machine, target_pc);
                    let static_target = site.targets.get(usize::from(table_index)).copied();
                    let raw_target = site.raw_targets.get(usize::from(table_index)).copied();
                    let target_kind = stack_table_target_kind(
                        target_region,
                        static_target,
                        raw_target,
                        target_pc,
                    );
                    let event = StackTableDispatchEvent {
                        input_frame,
                        instruction_index,
                        cpu_cycles: machine.state.cpu.cycles,
                        frame: machine.state.ppu.frame,
                        scanline: machine.state.ppu.scanline,
                        dot: machine.state.ppu.dot,
                        smb1_context: StackTableDispatchContext::from_machine(machine),
                        call_address: site.call_address,
                        helper_address: site.helper_address,
                        table_address,
                        selector_a: active.selector_a,
                        table_index,
                        target_pc,
                        target_region,
                        target_kind,
                        static_target,
                        raw_target,
                        selector_origin: active.selector_origin,
                    };
                    self.active = None;
                    self.selector_origin = StackTableSelectorOrigin::default();
                    self.a_lineage = StackTableControllerLineage::Unverified;
                    self.x_lineage = StackTableControllerLineage::Unverified;
                    self.y_lineage = StackTableControllerLineage::Unverified;
                    self.carry_lineage = StackTableControllerLineage::Unverified;
                    return Some((event, active.selector_origin));
                }
                self.active = None;
                return None;
            }
            let helper_end = site
                .helper_address
                .wrapping_add(u16::from(site.helper_length));
            if !(site.helper_address..helper_end).contains(&step.pc_before) {
                self.active = None;
            }
        }

        if self.active.is_none() && step.opcode == 0x20 {
            if let Some((site_index, _site)) = self.sites.iter().enumerate().find(|(_, site)| {
                site.call_address == step.pc_before
                    && step.pc_after == site.helper_address
                    && stack_table_site_is_current_mapper(machine, site)
            }) {
                self.active = Some(ActiveStackTableDispatch {
                    site_index,
                    selector_a: machine.state.cpu.a,
                    selector_origin: if track_lineage {
                        self.selector_origin
                    } else {
                        StackTableSelectorOrigin::default()
                    },
                });
            }
        }
        None
    }

    fn observe_event(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) -> Option<StackTableDispatchEvent> {
        self.observe_observation(machine, step, instruction_index, input_frame)
            .map(|(event, _origin)| event)
    }

    fn observe_event_without_lineage(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) -> Option<StackTableDispatchEvent> {
        self.observe_observation_without_lineage(machine, step, instruction_index, input_frame)
    }

    fn update_dataflow(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) {
        let before = StackTableLineageSnapshot {
            a: self.a_lineage,
            x: self.x_lineage,
            y: self.y_lineage,
            carry: self.carry_lineage,
        };
        let interrupt_boundary = machine.state.cpu.pc != step.pc_after;
        let operand_lineage = self.operand_lineage(machine, step);
        // A wrapper-level interrupt appends stack accesses and changes SP
        // after the observed instruction. Do not use that post-interrupt SP
        // to attribute a pull from the preceding instruction.
        let stack_pull_lineage = if interrupt_boundary {
            StackTableControllerLineage::Unverified
        } else {
            self.stack_pull_lineage(machine, step)
        };

        self.update_register_lineage(step, operand_lineage, stack_pull_lineage, before);
        self.update_carry_lineage(step, operand_lineage, stack_pull_lineage, before);

        if interrupt_boundary {
            self.selector_origin = StackTableSelectorOrigin::default();
        } else if step.info.operation == Operation::Rti {
            self.selector_origin = StackTableSelectorOrigin::default();
            self.a_lineage = StackTableControllerLineage::Unverified;
            self.x_lineage = StackTableControllerLineage::Unverified;
            self.y_lineage = StackTableControllerLineage::Unverified;
            self.carry_lineage = stack_pull_lineage;
        } else if accumulator_is_written(step) {
            self.selector_origin = selector_origin_for_step(
                machine,
                step,
                self.last_a,
                self.a_lineage,
                instruction_index,
                input_frame,
            );
        }
        if !interrupt_boundary {
            self.record_memory_lineage(machine, step, before.carry);
        }
        self.last_a = machine.state.cpu.a;
    }

    fn update_register_lineage(
        &mut self,
        step: CpuStep,
        operand_lineage: StackTableControllerLineage,
        stack_pull_lineage: StackTableControllerLineage,
        before: StackTableLineageSnapshot,
    ) {
        match step.info.operation {
            Operation::Lda => self.a_lineage = operand_lineage,
            Operation::Las | Operation::Lax => {
                self.a_lineage = operand_lineage;
                self.x_lineage = operand_lineage;
            }
            Operation::Pla => self.a_lineage = stack_pull_lineage,
            Operation::Ldx => self.x_lineage = operand_lineage,
            Operation::Ldy => self.y_lineage = operand_lineage,
            Operation::Tax => self.x_lineage = before.a,
            Operation::Tay => self.y_lineage = before.a,
            Operation::Tsx => self.x_lineage = StackTableControllerLineage::Unverified,
            Operation::Txa => self.a_lineage = before.x,
            Operation::Tya => self.a_lineage = before.y,
            Operation::Adc
            | Operation::Sbc
            | Operation::Arr
            | Operation::Rla
            | Operation::Rra
            | Operation::Isc => {
                self.a_lineage = before.a.combine(operand_lineage).combine(before.carry);
            }
            Operation::And
            | Operation::Eor
            | Operation::Ora
            | Operation::Anc
            | Operation::Alr
            | Operation::Slo
            | Operation::Sre => {
                self.a_lineage = before.a.combine(operand_lineage);
            }
            Operation::Asl | Operation::Lsr if step.info.mode == AddressMode::Accumulator => {}
            Operation::Rol | Operation::Ror if step.info.mode == AddressMode::Accumulator => {
                self.a_lineage = before.a.combine(before.carry);
            }
            Operation::Xaa => self.a_lineage = before.x.combine(operand_lineage),
            Operation::Axs => {
                self.x_lineage = before.a.combine(before.x).combine(operand_lineage);
            }
            _ => {}
        }
    }

    fn update_carry_lineage(
        &mut self,
        step: CpuStep,
        operand_lineage: StackTableControllerLineage,
        stack_pull_lineage: StackTableControllerLineage,
        before: StackTableLineageSnapshot,
    ) {
        match step.info.operation {
            Operation::Adc
            | Operation::Sbc
            | Operation::Arr
            | Operation::Rra
            | Operation::Isc
            | Operation::Anc
            | Operation::Alr => self.carry_lineage = self.a_lineage,
            Operation::Asl | Operation::Lsr | Operation::Rol | Operation::Ror
                if step.info.mode == AddressMode::Accumulator =>
            {
                self.carry_lineage = before.a;
            }
            Operation::Asl
            | Operation::Lsr
            | Operation::Rol
            | Operation::Ror
            | Operation::Slo
            | Operation::Sre
            | Operation::Rla => self.carry_lineage = operand_lineage,
            Operation::Cmp | Operation::Dcp => {
                self.carry_lineage = before.a.combine(operand_lineage);
            }
            Operation::Cpx => self.carry_lineage = before.x.combine(operand_lineage),
            Operation::Cpy => self.carry_lineage = before.y.combine(operand_lineage),
            Operation::Clc | Operation::Sec => {
                self.carry_lineage = StackTableControllerLineage::AutonomousState;
            }
            Operation::Plp | Operation::Rti => self.carry_lineage = stack_pull_lineage,
            Operation::Axs => self.carry_lineage = self.x_lineage,
            _ => {}
        }
    }

    fn operand_lineage(&self, machine: &NesMachine, step: CpuStep) -> StackTableControllerLineage {
        if let Some(address) = selector_memory_address(machine, step) {
            if matches!(address, 0x4016 | 0x4017)
                && machine
                    .last_accesses
                    .iter()
                    .any(|access| access.kind == BusAccessKind::Read && access.address == address)
            {
                return StackTableControllerLineage::DirectJoypadRead;
            }
            if address < 0x2000 {
                let lineage = self.memory_lineage[usize::from(address & 0x07FF)];
                if Self::is_controller_buffer_address(address) {
                    return match lineage {
                        StackTableControllerLineage::DirectJoypadRead
                        | StackTableControllerLineage::BufferedControllerState => {
                            StackTableControllerLineage::BufferedControllerState
                        }
                        _ => lineage,
                    };
                }
                return lineage;
            }
            return StackTableControllerLineage::Unverified;
        }
        if step.info.mode == AddressMode::Immediate {
            StackTableControllerLineage::AutonomousState
        } else {
            StackTableControllerLineage::Unverified
        }
    }

    fn stack_pull_lineage(
        &self,
        machine: &NesMachine,
        step: CpuStep,
    ) -> StackTableControllerLineage {
        let Some(address) = (match step.info.operation {
            Operation::Pla | Operation::Plp => Some(0x0100 | u16::from(machine.state.cpu.sp)),
            Operation::Rti => Some(0x0100 | u16::from(machine.state.cpu.sp.wrapping_sub(2))),
            _ => None,
        }) else {
            return StackTableControllerLineage::Unverified;
        };
        machine
            .last_accesses
            .iter()
            .rev()
            .find(|access| access.kind == BusAccessKind::Read && access.address == address)
            .map_or(StackTableControllerLineage::Unverified, |_| {
                self.memory_lineage[usize::from(address & 0x07FF)]
            })
    }

    fn is_controller_buffer_address(address: u16) -> bool {
        matches!(
            address & 0x07FF,
            0x000A..=0x000D | 0x074A | 0x074B | 0x06FC | 0x06FD
        )
    }

    fn record_memory_lineage(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        previous_carry_lineage: StackTableControllerLineage,
    ) {
        let store_lineage = match step.info.operation {
            Operation::Sta | Operation::Pha => Some(self.a_lineage),
            Operation::Stx | Operation::Shx => Some(self.x_lineage),
            Operation::Sty | Operation::Shy => Some(self.y_lineage),
            Operation::Sax | Operation::Ahx | Operation::Tas => {
                Some(self.a_lineage.combine(self.x_lineage))
            }
            Operation::Php => Some(self.carry_lineage),
            Operation::Jsr | Operation::Brk => Some(StackTableControllerLineage::AutonomousState),
            _ => None,
        };
        let modify_lineage = match step.info.operation {
            Operation::Inc
            | Operation::Dec
            | Operation::Asl
            | Operation::Lsr
            | Operation::Dcp
            | Operation::Slo
            | Operation::Sre
            | Operation::Isc => Some(self.operand_lineage(machine, step)),
            Operation::Rol | Operation::Ror | Operation::Rla | Operation::Rra => Some(
                self.operand_lineage(machine, step)
                    .combine(previous_carry_lineage),
            ),
            _ => None,
        };
        for access in machine.last_accesses.iter().copied() {
            if access.kind != BusAccessKind::Write || access.address >= 0x2000 {
                continue;
            }
            let lineage = store_lineage
                .or(modify_lineage)
                .unwrap_or(StackTableControllerLineage::Unverified);
            self.memory_lineage[usize::from(access.address & 0x07FF)] = lineage;
        }
    }

    fn observe(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
        report: &mut StackTableDispatchReport,
    ) {
        if let Some(dispatch) = self.pending_non_static_dispatch.take() {
            let next_fetch = StackTableDispatchFetchEvent {
                input_frame,
                instruction_index,
                cpu_cycles: machine.state.cpu.cycles,
                frame: machine.state.ppu.frame,
                scanline: machine.state.ppu.scanline,
                dot: machine.state.ppu.dot,
                source_pc: step.pc_before,
                target_pc: machine.state.cpu.pc,
                source_region: CpuAddressRegion::from_machine(machine, step.pc_before),
                target_region: CpuAddressRegion::from_machine(machine, machine.state.cpu.pc),
                opcode: step.opcode,
                fetched_dispatch_target: step.pc_before == dispatch.target_pc,
            };
            report.record_post_dispatch_followup(StackTableDispatchFollowupEvent {
                dispatch,
                next_fetch,
            });
        }
        if let Some(event) = self.observe_event(machine, step, instruction_index, input_frame) {
            report.record(event);
            if !matches!(event.target_kind, StackTableTargetKind::StaticPrg) {
                self.pending_non_static_dispatch = Some(event);
            }
        }
    }

    fn finish(&mut self, report: &mut StackTableDispatchReport) {
        if self.pending_non_static_dispatch.take().is_some() {
            report.post_dispatch_followups_unobserved =
                report.post_dispatch_followups_unobserved.saturating_add(1);
        }
    }
}

fn stack_table_site_is_current_mapper(machine: &NesMachine, site: &StackTableDispatchSite) -> bool {
    let Some(physical_offset) = site.physical_prg_offset else {
        return true;
    };
    if machine.cartridge.header.mapper != 1 {
        return true;
    }
    let MapperState::Mmc1 {
        control, prg_bank, ..
    } = machine.state.mapper
    else {
        return false;
    };
    mmc1_prg_index(&machine.cartridge, site.call_address, control, prg_bank) == physical_offset
}

fn accumulator_is_written(step: CpuStep) -> bool {
    match step.info.operation {
        Operation::Adc
        | Operation::And
        | Operation::Eor
        | Operation::Lda
        | Operation::Lax
        | Operation::Las
        | Operation::Ora
        | Operation::Pla
        | Operation::Rla
        | Operation::Rra
        | Operation::Sbc
        | Operation::Slo
        | Operation::Sre
        | Operation::Isc
        | Operation::Txa
        | Operation::Tya
        | Operation::Xaa
        | Operation::Anc
        | Operation::Alr
        | Operation::Arr => true,
        Operation::Asl | Operation::Lsr | Operation::Rol | Operation::Ror => {
            step.info.mode == AddressMode::Accumulator
        }
        _ => false,
    }
}

fn selector_source_kind(step: CpuStep) -> StackTableSelectorSourceKind {
    match step.info.operation {
        Operation::Lda | Operation::Lax | Operation::Las => {
            StackTableSelectorSourceKind::DirectLoad
        }
        Operation::Pla => StackTableSelectorSourceKind::StackPull,
        Operation::Txa | Operation::Tya => StackTableSelectorSourceKind::Transfer,
        Operation::And | Operation::Anc | Operation::Alr | Operation::Arr
            if step.info.mode == AddressMode::Immediate =>
        {
            StackTableSelectorSourceKind::MaskedBitwise
        }
        _ => StackTableSelectorSourceKind::ComputedAlu,
    }
}

fn operand_word(machine: &NesMachine, step: CpuStep) -> Option<u16> {
    let low = read_bus_byte(&machine.last_accesses, step.pc_before.wrapping_add(1))?;
    let high = read_bus_byte(&machine.last_accesses, step.pc_before.wrapping_add(2))?;
    Some(u16::from_le_bytes([low, high]))
}

fn selector_memory_address(machine: &NesMachine, step: CpuStep) -> Option<u16> {
    match step.info.mode {
        AddressMode::ZeroPage => Some(u16::from(read_bus_byte(
            &machine.last_accesses,
            step.pc_before.wrapping_add(1),
        )?)),
        AddressMode::ZeroPageX => Some(u16::from(
            read_bus_byte(&machine.last_accesses, step.pc_before.wrapping_add(1))?
                .wrapping_add(machine.state.cpu.x),
        )),
        AddressMode::ZeroPageY => Some(u16::from(
            read_bus_byte(&machine.last_accesses, step.pc_before.wrapping_add(1))?
                .wrapping_add(machine.state.cpu.y),
        )),
        AddressMode::Absolute => operand_word(machine, step),
        AddressMode::AbsoluteX => {
            Some(operand_word(machine, step)?.wrapping_add(u16::from(machine.state.cpu.x)))
        }
        AddressMode::AbsoluteY => {
            Some(operand_word(machine, step)?.wrapping_add(u16::from(machine.state.cpu.y)))
        }
        AddressMode::IndexedIndirectX => {
            let zero_page = read_bus_byte(&machine.last_accesses, step.pc_before.wrapping_add(1))?
                .wrapping_add(machine.state.cpu.x);
            let low = read_bus_byte(&machine.last_accesses, u16::from(zero_page))?;
            let high = read_bus_byte(&machine.last_accesses, u16::from(zero_page.wrapping_add(1)))?;
            Some(u16::from_le_bytes([low, high]))
        }
        AddressMode::IndirectIndexedY => {
            let zero_page = read_bus_byte(&machine.last_accesses, step.pc_before.wrapping_add(1))?;
            let low = read_bus_byte(&machine.last_accesses, u16::from(zero_page))?;
            let high = read_bus_byte(&machine.last_accesses, u16::from(zero_page.wrapping_add(1)))?;
            Some(u16::from_le_bytes([low, high]).wrapping_add(u16::from(machine.state.cpu.y)))
        }
        AddressMode::Immediate
        | AddressMode::Implied
        | AddressMode::Accumulator
        | AddressMode::Relative
        | AddressMode::Indirect => None,
    }
}

fn immediate_operand(machine: &NesMachine, step: CpuStep) -> Option<u8> {
    let operand_address = step.pc_before.wrapping_add(1);
    machine
        .last_accesses
        .iter()
        .rev()
        .find(|access| access.kind == BusAccessKind::Read && access.address == operand_address)
        .map(|access| access.value)
}

fn selector_origin_for_step(
    machine: &NesMachine,
    step: CpuStep,
    previous_a: u8,
    controller_lineage: StackTableControllerLineage,
    instruction_index: u64,
    input_frame: Option<usize>,
) -> StackTableSelectorOrigin {
    let source_kind = selector_source_kind(step);
    let mask = (step.info.mode == AddressMode::Immediate
        && matches!(
            step.info.operation,
            Operation::And | Operation::Anc | Operation::Alr | Operation::Arr
        ))
    .then(|| immediate_operand(machine, step))
    .flatten();
    let source_value = match step.info.operation {
        Operation::Txa => Some(machine.state.cpu.x),
        Operation::Tya => Some(machine.state.cpu.y),
        _ => match source_kind {
            StackTableSelectorSourceKind::DirectLoad | StackTableSelectorSourceKind::StackPull => {
                Some(machine.state.cpu.a)
            }
            StackTableSelectorSourceKind::MaskedBitwise
            | StackTableSelectorSourceKind::ComputedAlu
            | StackTableSelectorSourceKind::Transfer
            | StackTableSelectorSourceKind::Unknown => Some(previous_a),
        },
    };
    let source_address = match source_kind {
        StackTableSelectorSourceKind::DirectLoad => selector_memory_address(machine, step),
        StackTableSelectorSourceKind::StackPull => Some(0x0100 | u16::from(machine.state.cpu.sp)),
        StackTableSelectorSourceKind::ComputedAlu
        | StackTableSelectorSourceKind::MaskedBitwise
        | StackTableSelectorSourceKind::Transfer
        | StackTableSelectorSourceKind::Unknown => None,
    };
    StackTableSelectorOrigin {
        source_pc: Some(step.pc_before),
        source_opcode: Some(step.opcode),
        source_kind,
        source_address,
        source_value,
        mask,
        controller_lineage,
        source_instruction_index: Some(instruction_index),
        source_input_frame: input_frame,
        source_ppu_frame: Some(machine.state.ppu.frame),
        source_scanline: Some(machine.state.ppu.scanline),
        source_dot: Some(machine.state.ppu.dot),
    }
}

/// Lightweight dynamic observer for SMB1/SMB2J-style stack-table dispatches.
///
/// This is intended for bounded search branches that need the completed
/// dispatch event but do not need the full execution-surface report. The
/// observer retains only the static site list and one in-flight helper call;
/// callers own the returned fixed-width events.
#[derive(Debug, Clone)]
pub struct StackTableDispatchObserver {
    tracker: StackTableDispatchTracker,
}

impl StackTableDispatchObserver {
    /// Build an observer from the machine's loaded cartridge mapping.
    #[must_use]
    pub fn new(machine: &NesMachine) -> Self {
        Self {
            tracker: StackTableDispatchTracker::new(machine),
        }
    }

    /// Observe one completed CPU instruction and return a dispatch event when
    /// the recognized helper reaches its terminal indirect jump.
    #[must_use]
    pub fn observe(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) -> Option<StackTableDispatchEvent> {
        self.tracker
            .observe_event(machine, step, instruction_index, input_frame)
    }

    /// Observe one CPU instruction for a replay-wide dispatch index without
    /// running selector lineage tracking. The recognizer and event fields are
    /// identical to [`Self::observe`]; only `selector_origin` is intentionally
    /// left at its default/unverified value. Short detailed branches should
    /// use [`Self::observe`] when provenance is required.
    #[must_use]
    pub fn observe_without_lineage(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) -> Option<StackTableDispatchEvent> {
        self.tracker
            .observe_event_without_lineage(machine, step, instruction_index, input_frame)
    }

    /// Observe one completed CPU instruction and return the completed
    /// dispatch plus the selector's last accumulator-source provenance.
    #[must_use]
    pub fn observe_with_origin(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) -> Option<(StackTableDispatchEvent, StackTableSelectorOrigin)> {
        self.tracker
            .observe_observation(machine, step, instruction_index, input_frame)
    }
}

impl StackTableDispatchReport {
    fn record(&mut self, event: StackTableDispatchEvent) {
        self.total_dispatches = self.total_dispatches.saturating_add(1);
        record_site_histogram_entry(
            &mut self.site_histogram,
            &mut self.site_histogram_omitted_events,
            event,
            STACK_TABLE_DISPATCH_SITE_HISTOGRAM_CAPACITY,
        );
        record_level_histogram_entry(
            &mut self.level_identity_histogram,
            &mut self.level_identity_histogram_omitted_events,
            event,
            STACK_TABLE_DISPATCH_LEVEL_HISTOGRAM_CAPACITY,
        );
        record_histogram_entry(
            &mut self.identity_histogram,
            &mut self.identity_histogram_omitted_events,
            event,
            STACK_TABLE_DISPATCH_HISTOGRAM_CAPACITY,
        );
        if !matches!(event.target_kind, StackTableTargetKind::StaticPrg) {
            record_histogram_entry(
                &mut self.exceptional_identity_histogram,
                &mut self.exceptional_identity_histogram_omitted_events,
                event,
                STACK_TABLE_DISPATCH_EXCEPTIONAL_HISTOGRAM_CAPACITY,
            );
        }
        if matches!(event.target_kind, StackTableTargetKind::StaticPrg) {
            self.static_prg_dispatches = self.static_prg_dispatches.saturating_add(1);
        } else if matches!(
            event.target_kind,
            StackTableTargetKind::PrgOutsideStaticTable
        ) {
            self.prg_outside_static_dispatches =
                self.prg_outside_static_dispatches.saturating_add(1);
        } else if !event.target_region.is_cartridge_prg() {
            self.non_prg_dispatches = self.non_prg_dispatches.saturating_add(1);
        }
        if matches!(event.target_kind, StackTableTargetKind::WritableRam) {
            self.writable_dispatches = self.writable_dispatches.saturating_add(1);
            if self.first_writable.is_none() {
                self.first_writable = Some(event);
            }
        }
        if matches!(event.target_kind, StackTableTargetKind::UnmappedOpenBus) {
            self.open_bus_dispatches = self.open_bus_dispatches.saturating_add(1);
            if self.first_open_bus.is_none() {
                self.first_open_bus = Some(event);
            }
        }
        if !matches!(event.target_region, CpuAddressRegion::CartridgePrg)
            && self.first_non_prg.is_none()
        {
            self.first_non_prg = Some(event);
        }
        if self.samples.len() < STACK_TABLE_DISPATCH_SAMPLE_CAPACITY {
            self.samples.push(event);
        }
    }

    fn record_post_dispatch_followup(&mut self, event: StackTableDispatchFollowupEvent) {
        if let Some(site) = self
            .site_histogram
            .iter_mut()
            .find(|site| site.matches_site(event.dispatch))
        {
            if site.first_non_static_followup.is_none() {
                site.first_non_static_followup = Some(event);
            }
        }
        if self.post_dispatch_followups.len() < STACK_TABLE_DISPATCH_POST_FETCH_CAPACITY {
            self.post_dispatch_followups.push(event);
        } else {
            self.post_dispatch_followups_omitted_events = self
                .post_dispatch_followups_omitted_events
                .saturating_add(1);
        }
    }
}

fn record_site_histogram_entry(
    entries: &mut Vec<StackTableDispatchSiteHistogramEntry>,
    omitted_events: &mut u64,
    event: StackTableDispatchEvent,
    capacity: usize,
) {
    if let Some(entry) = entries.iter_mut().find(|entry| entry.matches_site(event)) {
        entry.record(event);
    } else if entries.len() < capacity {
        entries.push(StackTableDispatchSiteHistogramEntry::new(event));
    } else {
        *omitted_events = omitted_events.saturating_add(1);
    }
}

fn record_level_histogram_entry(
    entries: &mut Vec<StackTableDispatchLevelHistogramEntry>,
    omitted_events: &mut u64,
    event: StackTableDispatchEvent,
    capacity: usize,
) {
    if let Some(entry) = entries.iter_mut().find(|entry| entry.matches_level(event)) {
        entry.record(event);
    } else if entries.len() < capacity {
        entries.push(StackTableDispatchLevelHistogramEntry::new(event));
    } else {
        *omitted_events = omitted_events.saturating_add(1);
    }
}

fn record_histogram_entry(
    entries: &mut Vec<StackTableDispatchHistogramEntry>,
    omitted_events: &mut u64,
    event: StackTableDispatchEvent,
    capacity: usize,
) {
    if let Some(entry) = entries
        .iter_mut()
        .find(|entry| entry.matches_identity(event))
    {
        entry.record(event);
    } else if entries.len() < capacity {
        entries.push(StackTableDispatchHistogramEntry::new(event));
    } else {
        *omitted_events = omitted_events.saturating_add(1);
    }
}

fn stack_table_target_kind(
    target_region: CpuAddressRegion,
    static_target: Option<u16>,
    raw_target: Option<u16>,
    target_pc: u16,
) -> StackTableTargetKind {
    match target_region {
        CpuAddressRegion::CartridgePrg if static_target == Some(target_pc) => {
            StackTableTargetKind::StaticPrg
        }
        CpuAddressRegion::CartridgePrg if raw_target == Some(target_pc) => {
            StackTableTargetKind::PrgOutsideStaticTable
        }
        CpuAddressRegion::CartridgePrg => StackTableTargetKind::PrgOutsideStaticTable,
        CpuAddressRegion::InternalRam | CpuAddressRegion::PrgRam => {
            StackTableTargetKind::WritableRam
        }
        CpuAddressRegion::Unmapped => StackTableTargetKind::UnmappedOpenBus,
        CpuAddressRegion::PpuRegisters | CpuAddressRegion::ApuIo => {
            StackTableTargetKind::IoRegister
        }
    }
}

/// A 6502 control-flow instruction whose destination can consume mutable or
/// bus-supplied state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlFlowTransferKind {
    /// `JMP ($xxxx)` loaded its destination through an indirect pointer.
    IndirectJump,
    /// `RTS` loaded its destination from the CPU stack.
    ReturnFromSubroutine,
    /// `RTI` loaded its destination and status from the CPU stack.
    ReturnFromInterrupt,
}

impl ControlFlowTransferKind {
    /// Stable machine-readable label for AI/report consumers.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::IndirectJump => "indirect_jmp",
            Self::ReturnFromSubroutine => "rts",
            Self::ReturnFromInterrupt => "rti",
        }
    }
}

/// One bounded runtime control-flow transfer with its source and destination
/// provenance. `target_pc` is the semantic destination returned by the CPU
/// instruction; `boundary_pc` is the actual machine PC after wrapper-level
/// NMI/IRQ service, so an interrupt cannot be mistaken for the transfer target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlFlowTransferEvent {
    /// Source input frame, or `None` for a clean-reset instruction audit.
    pub input_frame: Option<usize>,
    /// Zero-based instruction index within this audit run.
    pub instruction_index: u64,
    /// CPU cycle count after the instruction and any wrapper-level interrupt.
    pub cpu_cycles: u64,
    /// PPU frame at the instruction boundary.
    pub frame: u64,
    /// PPU scanline at the instruction boundary.
    pub scanline: u16,
    /// PPU dot at the instruction boundary.
    pub dot: u16,
    /// PC used to fetch the transfer instruction.
    pub source_pc: u16,
    /// Semantic destination returned by the transfer instruction.
    pub target_pc: u16,
    /// Actual machine PC after any wrapper-level interrupt service.
    pub boundary_pc: u16,
    /// Address-space region containing the transfer instruction.
    pub source_region: CpuAddressRegion,
    /// Address-space region containing the semantic destination.
    pub target_region: CpuAddressRegion,
    /// Transfer instruction family.
    pub kind: ControlFlowTransferKind,
    /// Indirect pointer operand for `JMP ($xxxx)`, if applicable.
    pub indirect_pointer: Option<u16>,
    /// Mapper state at the post-instruction machine boundary.
    pub mapper: MapperTraceState,
}

/// Fixed-capacity aggregate control-flow evidence for a bounded audit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlFlowTransferReport {
    /// Total recognized indirect/stack transfers.
    pub total_transfers: u64,
    /// Recognized indirect `JMP` transfers.
    pub indirect_jump_transfers: u64,
    /// Recognized `RTS` transfers.
    pub rts_transfers: u64,
    /// Recognized `RTI` transfers.
    pub rti_transfers: u64,
    /// Transfers whose semantic destination is outside cartridge PRG.
    pub non_prg_transfers: u64,
    /// Transfers whose semantic destination is a writable code surface.
    pub writable_transfers: u64,
    /// Transfers whose semantic destination is unmapped/open-bus space.
    pub open_bus_transfers: u64,
    /// First transfer whose semantic destination is outside cartridge PRG.
    pub first_non_prg: Option<ControlFlowTransferEvent>,
    /// First transfer whose semantic destination is writable RAM.
    pub first_writable: Option<ControlFlowTransferEvent>,
    /// First transfer whose semantic destination is unmapped/open bus.
    pub first_open_bus: Option<ControlFlowTransferEvent>,
    /// Bounded transfer samples retained for AI consumers.
    pub samples: Vec<ControlFlowTransferEvent>,
}

/// Maximum number of control-flow transfer samples retained by one audit.
pub const CONTROL_FLOW_TRANSFER_SAMPLE_CAPACITY: usize = 32;

impl Default for ControlFlowTransferReport {
    fn default() -> Self {
        Self {
            total_transfers: 0,
            indirect_jump_transfers: 0,
            rts_transfers: 0,
            rti_transfers: 0,
            non_prg_transfers: 0,
            writable_transfers: 0,
            open_bus_transfers: 0,
            first_non_prg: None,
            first_writable: None,
            first_open_bus: None,
            samples: Vec::with_capacity(CONTROL_FLOW_TRANSFER_SAMPLE_CAPACITY),
        }
    }
}

impl ControlFlowTransferReport {
    fn record(&mut self, event: ControlFlowTransferEvent) {
        self.total_transfers = self.total_transfers.saturating_add(1);
        match event.kind {
            ControlFlowTransferKind::IndirectJump => {
                self.indirect_jump_transfers = self.indirect_jump_transfers.saturating_add(1);
            }
            ControlFlowTransferKind::ReturnFromSubroutine => {
                self.rts_transfers = self.rts_transfers.saturating_add(1);
            }
            ControlFlowTransferKind::ReturnFromInterrupt => {
                self.rti_transfers = self.rti_transfers.saturating_add(1);
            }
        }
        if !event.target_region.is_cartridge_prg() {
            self.non_prg_transfers = self.non_prg_transfers.saturating_add(1);
            if self.first_non_prg.is_none() {
                self.first_non_prg = Some(event);
            }
        }
        if event.target_region.is_writable_code_surface() {
            self.writable_transfers = self.writable_transfers.saturating_add(1);
            if self.first_writable.is_none() {
                self.first_writable = Some(event);
            }
        }
        if matches!(event.target_region, CpuAddressRegion::Unmapped) {
            self.open_bus_transfers = self.open_bus_transfers.saturating_add(1);
            if self.first_open_bus.is_none() {
                self.first_open_bus = Some(event);
            }
        }
        if self.samples.len() < CONTROL_FLOW_TRANSFER_SAMPLE_CAPACITY {
            self.samples.push(event);
        }
    }
}

fn read_bus_byte(accesses: &[BusAccess], address: u16) -> Option<u8> {
    accesses
        .iter()
        .find(|access| access.kind == BusAccessKind::Read && access.address == address)
        .map(|access| access.value)
}

fn control_flow_transfer_event(
    machine: &NesMachine,
    step: CpuStep,
    instruction_index: u64,
    input_frame: Option<usize>,
) -> Option<ControlFlowTransferEvent> {
    let (kind, indirect_pointer) = match step.opcode {
        0x6C => {
            let low = read_bus_byte(&machine.last_accesses, step.pc_before.wrapping_add(1))?;
            let high = read_bus_byte(&machine.last_accesses, step.pc_before.wrapping_add(2))?;
            (
                ControlFlowTransferKind::IndirectJump,
                Some(u16::from_le_bytes([low, high])),
            )
        }
        0x60 => (ControlFlowTransferKind::ReturnFromSubroutine, None),
        0x40 => (ControlFlowTransferKind::ReturnFromInterrupt, None),
        _ => return None,
    };
    let source_region = CpuAddressRegion::from_machine(machine, step.pc_before);
    let target_region = CpuAddressRegion::from_machine(machine, step.pc_after);
    Some(ControlFlowTransferEvent {
        input_frame,
        instruction_index,
        cpu_cycles: machine.state.cpu.cycles,
        frame: machine.state.ppu.frame,
        scanline: machine.state.ppu.scanline,
        dot: machine.state.ppu.dot,
        source_pc: step.pc_before,
        target_pc: step.pc_after,
        boundary_pc: machine.state.cpu.pc,
        source_region,
        target_region,
        kind,
        indirect_pointer,
        mapper: MapperTraceState::from_machine(machine),
    })
}

/// One bounded execution-surface transition or non-PRG instruction sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionSurfaceEvent {
    /// Zero-based instruction index within this audit run.
    pub instruction_index: u64,
    /// CPU cycle count after the observed instruction and any interrupt
    /// service performed by the machine wrapper.
    pub cpu_cycles: u64,
    /// PC used to fetch the observed opcode.
    pub source_pc: u16,
    /// Actual next PC after the machine completed the instruction boundary.
    pub target_pc: u16,
    /// Address-space region containing the fetched opcode.
    pub source_region: CpuAddressRegion,
    /// Address-space region containing the next PC.
    pub target_region: CpuAddressRegion,
    /// Opcode fetched by the CPU.
    pub opcode: u8,
    /// Mapper state at the post-instruction machine boundary.
    pub mapper: MapperTraceState,
}

/// One bounded CPU-bus access associated with an execution-surface step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionSurfaceBusEvent {
    /// Zero-based instruction index that generated the access.
    pub instruction_index: u64,
    /// CPU cycles after the observed instruction.
    pub cpu_cycles: u64,
    /// PPU frame at the instruction boundary.
    pub frame: u64,
    /// PPU scanline at the instruction boundary.
    pub scanline: u16,
    /// PPU dot at the instruction boundary.
    pub dot: u16,
    /// CPU address observed on the bus.
    pub address: u16,
    /// Byte transferred on the bus.
    pub value: u8,
    /// Read or write direction.
    pub kind: BusAccessKind,
}

/// Terminal condition of a bounded execution-surface run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionSurfaceTermination {
    /// The requested instruction limit was reached.
    LimitReached,
    /// A halting opcode stopped the CPU before the limit.
    Halted,
}

impl ExecutionSurfaceTermination {
    /// Return the stable machine-readable report label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LimitReached => "limit_reached",
            Self::Halted => "halted",
        }
    }
}

/// Bounded runtime evidence about where the CPU fetched instructions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionSurfaceReport {
    /// Requested maximum number of instructions.
    pub instruction_limit: u64,
    /// Number of instructions actually executed.
    pub instructions_executed: u64,
    /// Fixed-width counts indexed by [`CpuAddressRegion::index`].
    pub region_instruction_counts: [u64; 6],
    /// First transition whose next PC was outside cartridge PRG.
    pub first_pc_escape: Option<ExecutionSurfaceEvent>,
    /// First instruction fetched from writable internal or cartridge RAM.
    pub first_writable_execution: Option<ExecutionSurfaceEvent>,
    /// First instruction fetched from unmapped/open-bus space.
    pub first_open_bus_execution: Option<ExecutionSurfaceEvent>,
    /// First instruction fetched from any non-PRG region, including an audit
    /// that starts with a caller-supplied non-PRG PC.
    pub first_non_prg_execution: Option<ExecutionSurfaceEvent>,
    /// First CPU-bus write observed during the bounded run.
    pub first_write: Option<ExecutionSurfaceBusEvent>,
    /// Capped CPU-bus accesses retained for payload/mutation diagnosis.
    pub bus_accesses: Vec<ExecutionSurfaceBusEvent>,
    /// Capped samples retained for human/AI diagnosis.
    pub samples: Vec<ExecutionSurfaceEvent>,
    /// Dynamic stack-table dispatch evidence observed during the run.
    pub stack_table_dispatches: StackTableDispatchReport,
    /// Generic indirect/stack control-flow evidence observed during the run.
    pub control_flow_transfers: ControlFlowTransferReport,
    /// Why the bounded run stopped.
    pub termination: ExecutionSurfaceTermination,
}

/// Maximum number of non-PRG transition/instruction samples retained by the
/// runtime audit. Aggregate counters remain the primary evidence.
pub const EXECUTION_SURFACE_SAMPLE_CAPACITY: usize = 32;

/// Maximum number of CPU-bus accesses retained by an execution-surface audit.
pub const EXECUTION_SURFACE_ACCESS_CAPACITY: usize = 64;

/// Execute a machine through a bounded, opt-in execution-surface audit.
///
/// This deliberately bypasses the ordinary debugger's fail-closed decode
/// guard. It does not change CPU semantics, add observers to the core hot
/// path, or retain a full instruction log. The actual machine PC after
/// [`NesMachine::step_instruction`] is used so an interrupt vector is not
/// confused with the pre-interrupt [`CpuStep::pc_after`] value.
#[must_use]
pub fn trace_execution_surface(
    machine: &mut NesMachine,
    instruction_limit: u64,
) -> ExecutionSurfaceReport {
    let mut stack_table_tracker = StackTableDispatchTracker::new(machine);
    let mut report = ExecutionSurfaceReport {
        instruction_limit,
        instructions_executed: 0,
        region_instruction_counts: [0; 6],
        first_pc_escape: None,
        first_writable_execution: None,
        first_open_bus_execution: None,
        first_non_prg_execution: None,
        first_write: None,
        bus_accesses: Vec::with_capacity(EXECUTION_SURFACE_ACCESS_CAPACITY),
        samples: Vec::with_capacity(EXECUTION_SURFACE_SAMPLE_CAPACITY),
        stack_table_dispatches: StackTableDispatchReport::default(),
        control_flow_transfers: ControlFlowTransferReport::default(),
        termination: ExecutionSurfaceTermination::LimitReached,
    };

    for instruction_index in 0..instruction_limit {
        if machine.state.cpu.halted {
            report.termination = ExecutionSurfaceTermination::Halted;
            break;
        }
        let source_pc = machine.state.cpu.pc;
        let source_region = CpuAddressRegion::from_machine(machine, source_pc);
        let step = machine.step_instruction();
        let target_pc = machine.state.cpu.pc;
        let target_region = CpuAddressRegion::from_machine(machine, target_pc);
        report.region_instruction_counts[source_region.index()] += 1;
        report.instructions_executed = instruction_index.saturating_add(1);

        let event = ExecutionSurfaceEvent {
            instruction_index,
            cpu_cycles: machine.state.cpu.cycles,
            source_pc,
            target_pc,
            source_region,
            target_region,
            opcode: step.opcode,
            mapper: MapperTraceState::from_machine(machine),
        };
        if (!source_region.is_cartridge_prg() || !target_region.is_cartridge_prg())
            && report.samples.len() < EXECUTION_SURFACE_SAMPLE_CAPACITY
        {
            report.samples.push(event);
        }
        if !target_region.is_cartridge_prg() && report.first_pc_escape.is_none() {
            report.first_pc_escape = Some(event);
        }
        if !source_region.is_cartridge_prg() && report.first_non_prg_execution.is_none() {
            report.first_non_prg_execution = Some(event);
        }
        if source_region.is_writable_code_surface() && report.first_writable_execution.is_none() {
            report.first_writable_execution = Some(event);
        }
        if matches!(source_region, CpuAddressRegion::Unmapped)
            && report.first_open_bus_execution.is_none()
        {
            report.first_open_bus_execution = Some(event);
        }
        stack_table_tracker.observe(
            machine,
            step,
            instruction_index,
            None,
            &mut report.stack_table_dispatches,
        );
        if let Some(event) = control_flow_transfer_event(machine, step, instruction_index, None) {
            report.control_flow_transfers.record(event);
        }
        for access in machine.last_accesses.iter().copied() {
            let bus_event = ExecutionSurfaceBusEvent {
                instruction_index,
                cpu_cycles: machine.state.cpu.cycles,
                frame: machine.state.ppu.frame,
                scanline: machine.state.ppu.scanline,
                dot: machine.state.ppu.dot,
                address: access.address,
                value: access.value,
                kind: access.kind,
            };
            if access.kind == BusAccessKind::Write && report.first_write.is_none() {
                report.first_write = Some(bus_event);
            }
            if report.bus_accesses.len() < EXECUTION_SURFACE_ACCESS_CAPACITY {
                report.bus_accesses.push(bus_event);
            }
        }
        if machine.state.cpu.halted {
            report.termination = ExecutionSurfaceTermination::Halted;
            break;
        }
    }
    stack_table_tracker.finish(&mut report.stack_table_dispatches);
    report
}

/// Terminal condition of a bounded replay execution-surface run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayExecutionSurfaceTermination {
    /// Every selected replay input frame completed.
    InputExhausted,
    /// The optional input-frame bound stopped the audit before source end.
    InputFrameLimit,
    /// The CPU halted while executing a selected input frame.
    Halted,
    /// One selected input frame exceeded its instruction safety bound.
    FrameInstructionLimit,
}

impl ReplayExecutionSurfaceTermination {
    /// Return the stable machine-readable report label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::InputExhausted => "input_exhausted",
            Self::InputFrameLimit => "input_frame_limit",
            Self::Halted => "halted",
            Self::FrameInstructionLimit => "frame_instruction_limit",
        }
    }
}

/// An error that prevents a replay execution-surface audit from starting.
#[derive(Debug)]
pub enum ReplayExecutionSurfaceError {
    /// Replay metadata, ROM identity, or physical-input validation failed.
    Replay(ReplayError),
    /// A zero per-frame instruction limit cannot make progress.
    ZeroInstructionLimit,
}

impl fmt::Display for ReplayExecutionSurfaceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Replay(error) => write!(formatter, "replay validation failed: {error}"),
            Self::ZeroInstructionLimit => {
                formatter.write_str("replay execution-surface instruction limit must be positive")
            }
        }
    }
}

impl std::error::Error for ReplayExecutionSurfaceError {}

impl From<ReplayError> for ReplayExecutionSurfaceError {
    fn from(error: ReplayError) -> Self {
        Self::Replay(error)
    }
}

/// One bounded replay execution transition with the source input frame that
/// produced it. The target PC is taken from the machine after interrupt
/// service, matching [`trace_execution_surface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayExecutionSurfaceEvent {
    /// Zero-based source input frame.
    pub input_frame: usize,
    /// Zero-based instruction index within the audit.
    pub instruction_index: u64,
    /// CPU cycle count after the instruction and any interrupt service.
    pub cpu_cycles: u64,
    /// PPU frame at the instruction boundary.
    pub ppu_frame: u64,
    /// PPU scanline at the instruction boundary.
    pub scanline: u16,
    /// PPU dot at the instruction boundary.
    pub dot: u16,
    /// PC used to fetch the observed opcode.
    pub source_pc: u16,
    /// Actual next PC after the instruction boundary.
    pub target_pc: u16,
    /// Region containing the fetched opcode.
    pub source_region: CpuAddressRegion,
    /// Region containing the next PC.
    pub target_region: CpuAddressRegion,
    /// Opcode fetched by the CPU.
    pub opcode: u8,
    /// Mapper state at the post-instruction machine boundary.
    pub mapper: MapperTraceState,
}

/// One bounded replay CPU-bus access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayExecutionSurfaceBusEvent {
    /// Zero-based source input frame.
    pub input_frame: usize,
    /// Zero-based instruction index within the audit.
    pub instruction_index: u64,
    /// CPU cycle count after the instruction and any interrupt service.
    pub cpu_cycles: u64,
    /// PPU frame at the instruction boundary.
    pub ppu_frame: u64,
    /// PPU scanline at the instruction boundary.
    pub scanline: u16,
    /// PPU dot at the instruction boundary.
    pub dot: u16,
    /// CPU address observed on the bus.
    pub address: u16,
    /// Byte transferred on the bus.
    pub value: u8,
    /// Read or write direction.
    pub kind: BusAccessKind,
}

/// Bounded runtime evidence collected while replaying a source movie.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayExecutionSurfaceReport {
    /// Total source input entries in the replay.
    pub input_frames: usize,
    /// Startup entries consumed while the CPU is held in reset.
    pub startup_frames: usize,
    /// Startup entries actually applied when an input bound is shorter than
    /// the source prelude.
    pub startup_frames_applied: usize,
    /// Optional maximum number of source input entries considered.
    pub input_frame_limit: Option<usize>,
    /// Number of input frames that completed CPU execution.
    pub input_frames_executed: usize,
    /// Per-frame CPU instruction safety bound.
    pub instruction_limit_per_frame: u64,
    /// Total CPU instructions observed.
    pub instructions_executed: u64,
    /// Fixed-width counts indexed by [`CpuAddressRegion::index`].
    pub region_instruction_counts: [u64; 6],
    /// First transition whose target PC was outside cartridge PRG.
    pub first_pc_escape: Option<ReplayExecutionSurfaceEvent>,
    /// First instruction fetched from writable internal or cartridge RAM.
    pub first_writable_execution: Option<ReplayExecutionSurfaceEvent>,
    /// First instruction fetched from unmapped/open-bus space.
    pub first_open_bus_execution: Option<ReplayExecutionSurfaceEvent>,
    /// First instruction fetched from any non-PRG region.
    pub first_non_prg_execution: Option<ReplayExecutionSurfaceEvent>,
    /// First CPU-bus write observed during the replay.
    pub first_write: Option<ReplayExecutionSurfaceBusEvent>,
    /// Capped CPU-bus accesses retained for mutation diagnosis.
    pub bus_accesses: Vec<ReplayExecutionSurfaceBusEvent>,
    /// Capped non-PRG transition/instruction samples.
    pub samples: Vec<ReplayExecutionSurfaceEvent>,
    /// Dynamic stack-table dispatch evidence observed during the replay.
    pub stack_table_dispatches: StackTableDispatchReport,
    /// Generic indirect/stack control-flow evidence observed during the replay.
    pub control_flow_transfers: ControlFlowTransferReport,
    /// Why the audit stopped.
    pub termination: ReplayExecutionSurfaceTermination,
}

/// Maximum number of replay execution samples retained.
pub const REPLAY_EXECUTION_SURFACE_SAMPLE_CAPACITY: usize = 32;

/// Maximum number of replay bus accesses retained.
pub const REPLAY_EXECUTION_SURFACE_ACCESS_CAPACITY: usize = 64;

/// Replay a bounded source input stream through the own NES machine and
/// collect PC-region and bus evidence without changing emulation semantics.
///
/// The normal debugger remains fail-closed outside cartridge PRG. This is an
/// explicitly permissive diagnostic observer: it continues the real replay
/// after an escape so the report can distinguish a transient transition from
/// writable-code execution. Startup provenance and the replay's own legality
/// declaration are validated before any CPU input frame runs.
pub fn trace_replay_execution_surface(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    input_frame_limit: Option<usize>,
) -> Result<ReplayExecutionSurfaceReport, ReplayExecutionSurfaceError> {
    replay.validate(rom_sha256)?;
    if instruction_limit_per_frame == 0 {
        return Err(ReplayExecutionSurfaceError::ZeroInstructionLimit);
    }

    let input_frames = replay.inputs.len();
    let startup_frames = usize::from(replay.header.startup_frame_count);
    let considered_frames = input_frame_limit.map_or(input_frames, |limit| limit.min(input_frames));
    let startup_frames_applied = startup_frames.min(considered_frames);
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    machine.clock_ppu_frames(u16::try_from(startup_frames_applied).unwrap_or(u16::MAX));
    let mut stack_table_tracker = StackTableDispatchTracker::new(machine);

    let mut report = ReplayExecutionSurfaceReport {
        input_frames,
        startup_frames,
        startup_frames_applied,
        input_frame_limit,
        input_frames_executed: 0,
        instruction_limit_per_frame,
        instructions_executed: 0,
        region_instruction_counts: [0; 6],
        first_pc_escape: None,
        first_writable_execution: None,
        first_open_bus_execution: None,
        first_non_prg_execution: None,
        first_write: None,
        bus_accesses: Vec::with_capacity(REPLAY_EXECUTION_SURFACE_ACCESS_CAPACITY),
        samples: Vec::with_capacity(REPLAY_EXECUTION_SURFACE_SAMPLE_CAPACITY),
        stack_table_dispatches: StackTableDispatchReport::default(),
        control_flow_transfers: ControlFlowTransferReport::default(),
        termination: if considered_frames < input_frames {
            ReplayExecutionSurfaceTermination::InputFrameLimit
        } else {
            ReplayExecutionSurfaceTermination::InputExhausted
        },
    };

    for (input_frame, input) in replay
        .inputs
        .iter()
        .enumerate()
        .skip(startup_frames)
        .take(considered_frames.saturating_sub(startup_frames))
    {
        let frame_result = machine.run_frame_with_observer(
            *input,
            instruction_limit_per_frame,
            |machine, step| {
                record_replay_instruction(&mut report, machine, input_frame, step);
                stack_table_tracker.observe(
                    machine,
                    step,
                    report.instructions_executed.saturating_sub(1),
                    Some(input_frame),
                    &mut report.stack_table_dispatches,
                );
            },
        );
        match frame_result {
            Ok(_) => report.input_frames_executed = report.input_frames_executed.saturating_add(1),
            Err(FrameRunError::Halted) => {
                report.termination = ReplayExecutionSurfaceTermination::Halted;
                break;
            }
            Err(FrameRunError::InstructionLimit) => {
                report.termination = ReplayExecutionSurfaceTermination::FrameInstructionLimit;
                break;
            }
        }
    }

    stack_table_tracker.finish(&mut report.stack_table_dispatches);

    Ok(report)
}

fn record_replay_instruction(
    report: &mut ReplayExecutionSurfaceReport,
    machine: &NesMachine,
    input_frame: usize,
    step: CpuStep,
) {
    let instruction_index = report.instructions_executed;
    let source_region = CpuAddressRegion::from_machine(machine, step.pc_before);
    let target_pc = machine.state.cpu.pc;
    let target_region = CpuAddressRegion::from_machine(machine, target_pc);
    report.region_instruction_counts[source_region.index()] =
        report.region_instruction_counts[source_region.index()].saturating_add(1);
    report.instructions_executed = report.instructions_executed.saturating_add(1);

    let event = ReplayExecutionSurfaceEvent {
        input_frame,
        instruction_index,
        cpu_cycles: machine.state.cpu.cycles,
        ppu_frame: machine.state.ppu.frame,
        scanline: machine.state.ppu.scanline,
        dot: machine.state.ppu.dot,
        source_pc: step.pc_before,
        target_pc,
        source_region,
        target_region,
        opcode: step.opcode,
        mapper: MapperTraceState::from_machine(machine),
    };
    if (!source_region.is_cartridge_prg() || !target_region.is_cartridge_prg())
        && report.samples.len() < REPLAY_EXECUTION_SURFACE_SAMPLE_CAPACITY
    {
        report.samples.push(event);
    }
    if !target_region.is_cartridge_prg() && report.first_pc_escape.is_none() {
        report.first_pc_escape = Some(event);
    }
    if source_region.is_writable_code_surface() && report.first_writable_execution.is_none() {
        report.first_writable_execution = Some(event);
    }
    if matches!(source_region, CpuAddressRegion::Unmapped)
        && report.first_open_bus_execution.is_none()
    {
        report.first_open_bus_execution = Some(event);
    }
    if !source_region.is_cartridge_prg() && report.first_non_prg_execution.is_none() {
        report.first_non_prg_execution = Some(event);
    }
    record_replay_bus_accesses(report, machine, input_frame, instruction_index);
    if let Some(event) =
        control_flow_transfer_event(machine, step, instruction_index, Some(input_frame))
    {
        report.control_flow_transfers.record(event);
    }
}

fn record_replay_bus_accesses(
    report: &mut ReplayExecutionSurfaceReport,
    machine: &NesMachine,
    input_frame: usize,
    instruction_index: u64,
) {
    for access in machine.last_accesses.iter().copied() {
        let bus_event = ReplayExecutionSurfaceBusEvent {
            input_frame,
            instruction_index,
            cpu_cycles: machine.state.cpu.cycles,
            ppu_frame: machine.state.ppu.frame,
            scanline: machine.state.ppu.scanline,
            dot: machine.state.ppu.dot,
            address: access.address,
            value: access.value,
            kind: access.kind,
        };
        if access.kind == BusAccessKind::Write && report.first_write.is_none() {
            report.first_write = Some(bus_event);
        }
        if report.bus_accesses.len() < REPLAY_EXECUTION_SURFACE_ACCESS_CAPACITY {
            report.bus_accesses.push(bus_event);
        }
    }
}

/// One bounded FDS execution-surface transition or internal-state sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdsExecutionSurfaceEvent {
    /// Zero-based instruction index within this audit run.
    pub instruction_index: u64,
    /// CPU cycles after the observed instruction.
    pub cpu_cycles: u64,
    /// PPU frame at the instruction boundary.
    pub frame: u64,
    /// PPU scanline at the instruction boundary.
    pub scanline: u16,
    /// PPU dot at the instruction boundary.
    pub dot: u16,
    /// PC used to fetch the observed opcode.
    pub source_pc: u16,
    /// Actual next PC after the instruction.
    pub target_pc: u16,
    /// Region containing the fetched opcode.
    pub source_region: FdsAddressRegion,
    /// Region containing the next PC.
    pub target_region: FdsAddressRegion,
    /// Opcode fetched by the CPU.
    pub opcode: u8,
}

/// Terminal condition of a bounded FDS execution-surface run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FdsExecutionSurfaceTermination {
    /// The requested instruction limit was reached.
    LimitReached,
    /// A halting undocumented opcode stopped the CPU before the limit.
    Halted,
}

impl FdsExecutionSurfaceTermination {
    /// Return the stable machine-readable report label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LimitReached => "limit_reached",
            Self::Halted => "halted",
        }
    }
}

/// Bounded runtime evidence about an FDS CPU's executable surfaces and PPU
/// reads. It is intentionally machine-state oriented and does not retain
/// rendered video frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdsExecutionSurfaceReport {
    /// Requested maximum number of instructions.
    pub instruction_limit: u64,
    /// Number of instructions actually executed.
    pub instructions_executed: u64,
    /// Fixed-width counts indexed by [`FdsAddressRegion::index`].
    pub region_instruction_counts: [u64; 7],
    /// First transition from FDS PRG-RAM into another CPU region.
    pub first_pc_escape: Option<FdsExecutionSurfaceEvent>,
    /// First instruction fetched from internal RAM or FDS PRG-RAM.
    pub first_writable_execution: Option<FdsExecutionSurfaceEvent>,
    /// First instruction fetched from the FDS BIOS.
    pub first_bios_execution: Option<FdsExecutionSurfaceEvent>,
    /// First instruction fetched from unmapped/open-bus space.
    pub first_open_bus_execution: Option<FdsExecutionSurfaceEvent>,
    /// First instruction fetched outside FDS PRG-RAM.
    pub first_non_prg_execution: Option<FdsExecutionSurfaceEvent>,
    /// First CPU-bus write observed during the bounded run.
    pub first_write: Option<nes_core::FdsBusAccess>,
    /// Capped CPU-bus accesses retained for mutation/loader diagnosis.
    pub bus_accesses: Vec<nes_core::FdsBusAccess>,
    /// First observed `$2004` OAM-data read.
    pub first_ppu_read: Option<FdsPpuReadEvidence>,
    /// Capped PPU-read samples retained for AI/debugger diagnosis.
    pub ppu_reads: Vec<FdsPpuReadEvidence>,
    /// Capped execution samples retained for AI/debugger diagnosis.
    pub samples: Vec<FdsExecutionSurfaceEvent>,
    /// Why the bounded run stopped.
    pub termination: FdsExecutionSurfaceTermination,
}

/// Maximum number of FDS execution and PPU-read samples retained by an audit.
pub const FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY: usize = 32;

/// Execute an FDS machine through a bounded, opt-in execution-surface audit.
///
/// The FDS machine is already an explicit research substrate; this tracer
/// adds aggregate and first-occurrence evidence without retaining a full
/// instruction log or any rendered frames.
#[must_use]
pub fn trace_fds_execution_surface(
    machine: &mut FdsMachine,
    instruction_limit: u64,
) -> FdsExecutionSurfaceReport {
    let mut report = FdsExecutionSurfaceReport {
        instruction_limit,
        instructions_executed: 0,
        region_instruction_counts: [0; 7],
        first_pc_escape: None,
        first_writable_execution: None,
        first_bios_execution: None,
        first_open_bus_execution: None,
        first_non_prg_execution: None,
        first_write: None,
        bus_accesses: Vec::with_capacity(FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY),
        first_ppu_read: None,
        ppu_reads: Vec::with_capacity(FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY),
        samples: Vec::with_capacity(FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY),
        termination: FdsExecutionSurfaceTermination::LimitReached,
    };

    for instruction_index in 0..instruction_limit {
        if machine.cpu.halted {
            report.termination = FdsExecutionSurfaceTermination::Halted;
            break;
        }
        let source_pc = machine.cpu.pc;
        let source_region = FdsAddressRegion::from_address(source_pc);
        let step = machine.step_instruction();
        let target_pc = machine.cpu.pc;
        let target_region = FdsAddressRegion::from_address(target_pc);
        report.region_instruction_counts[source_region.index()] += 1;
        report.instructions_executed = instruction_index.saturating_add(1);

        let event = FdsExecutionSurfaceEvent {
            instruction_index,
            cpu_cycles: machine.cpu.cycles,
            frame: machine.ppu.frame,
            scanline: machine.ppu.scanline,
            dot: machine.ppu.dot,
            source_pc,
            target_pc,
            source_region,
            target_region,
            opcode: step.opcode,
        };
        if (source_region != FdsAddressRegion::PrgRam || target_region != FdsAddressRegion::PrgRam)
            && report.samples.len() < FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY
        {
            report.samples.push(event);
        }
        if source_region == FdsAddressRegion::PrgRam
            && target_region != FdsAddressRegion::PrgRam
            && report.first_pc_escape.is_none()
        {
            report.first_pc_escape = Some(event);
        }
        if source_region.is_writable_code_surface() && report.first_writable_execution.is_none() {
            report.first_writable_execution = Some(event);
        }
        if source_region == FdsAddressRegion::Bios && report.first_bios_execution.is_none() {
            report.first_bios_execution = Some(event);
        }
        if source_region == FdsAddressRegion::Unmapped && report.first_open_bus_execution.is_none()
        {
            report.first_open_bus_execution = Some(event);
        }
        if source_region != FdsAddressRegion::PrgRam && report.first_non_prg_execution.is_none() {
            report.first_non_prg_execution = Some(event);
        }
        for access in machine.last_accesses.iter().copied() {
            if access.kind == BusAccessKind::Write && report.first_write.is_none() {
                report.first_write = Some(access);
            }
            if report.bus_accesses.len() < FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY {
                report.bus_accesses.push(access);
            }
        }
        for evidence in machine.last_ppu_reads.iter().copied() {
            if report.first_ppu_read.is_none() {
                report.first_ppu_read = Some(evidence);
            }
            if report.ppu_reads.len() < FDS_EXECUTION_SURFACE_SAMPLE_CAPACITY {
                report.ppu_reads.push(evidence);
            }
        }
        if machine.cpu.halted {
            report.termination = FdsExecutionSurfaceTermination::Halted;
            break;
        }
    }
    report
}

/// State and context captured at a debugger stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugStop {
    /// Why execution stopped.
    pub reason: StopReason,
    /// Exact machine value state at the stop.
    pub state: NesState,
    /// Instruction associated with the stop, when one is available.
    pub instruction: Option<DecodedInstruction>,
    /// Bus accesses observed for the most recent instruction or DMA.
    pub accesses: Vec<BusAccess>,
}

/// Complete debugger checkpoint, including indexed visible output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugSnapshot {
    /// Copyable mutable machine state.
    pub state: NesState,
    /// Framebuffer at the checkpoint boundary.
    pub frame_buffer: FrameBuffer,
}

/// One ring-buffered execution trace event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceEvent {
    /// CPU step result.
    pub step: CpuStep,
    /// Machine state immediately after the step.
    pub state: CpuState,
    /// Bus accesses generated by the step.
    pub accesses: Vec<BusAccess>,
    /// Disassembly of the fetched instruction, if available.
    pub instruction: Option<DecodedInstruction>,
}

/// Headless debugger attached to a deterministic NES machine.
#[derive(Debug, Clone)]
pub struct Debugger {
    /// Machine being inspected.
    pub machine: NesMachine,
    /// Symbols used by disassembly and pseudo-source output.
    pub symbols: SymbolTable,
    breakpoints: Vec<Breakpoint>,
    trace: VecDeque<TraceEvent>,
    trace_capacity: usize,
    next_breakpoint_id: u64,
    saved_snapshot: Option<DebugSnapshot>,
}

impl Debugger {
    /// Create a debugger with a bounded default trace ring.
    #[must_use]
    pub fn new(machine: NesMachine) -> Self {
        Self {
            machine,
            symbols: SymbolTable::default(),
            breakpoints: Vec::new(),
            trace: VecDeque::with_capacity(1024),
            trace_capacity: 1024,
            next_breakpoint_id: 1,
            saved_snapshot: None,
        }
    }

    /// Replace the symbol table used by subsequent disassembly.
    pub fn set_symbols(&mut self, symbols: SymbolTable) {
        self.symbols = symbols;
    }

    /// Add a breakpoint or watchpoint.
    pub fn add_breakpoint(
        &mut self,
        address: u16,
        kind: BreakpointKind,
        condition: Option<&str>,
    ) -> Result<u64, ConditionError> {
        let id = self.next_breakpoint_id;
        self.next_breakpoint_id = self.next_breakpoint_id.saturating_add(1);
        self.breakpoints.push(Breakpoint {
            id,
            address,
            kind,
            enabled: true,
            condition: condition.map(Condition::parse).transpose()?,
            hit_count: 0,
        });
        Ok(id)
    }

    /// Delete a breakpoint by identifier.
    pub fn remove_breakpoint(&mut self, id: u64) -> bool {
        let before = self.breakpoints.len();
        self.breakpoints.retain(|breakpoint| breakpoint.id != id);
        before != self.breakpoints.len()
    }

    /// Return a read-only breakpoint listing.
    #[must_use]
    pub fn breakpoints(&self) -> &[Breakpoint] {
        &self.breakpoints
    }

    /// Configure the maximum number of trace events retained.
    pub fn set_trace_capacity(&mut self, capacity: usize) {
        self.trace_capacity = capacity;
        while self.trace.len() > capacity {
            self.trace.pop_front();
        }
    }

    /// Return the current trace ring in chronological order.
    pub fn trace(&self) -> impl DoubleEndedIterator<Item = &TraceEvent> + ExactSizeIterator {
        self.trace.iter()
    }

    /// Save the exact mutable machine state.
    #[must_use]
    pub fn snapshot(&self) -> NesState {
        self.machine.state
    }

    /// Restore a previously captured machine state.
    pub fn restore(&mut self, state: NesState) {
        self.machine.state = state;
        self.machine.last_accesses.clear();
    }

    /// Save a complete machine checkpoint for the REPL/UI restore action.
    pub fn save_snapshot(&mut self) {
        self.saved_snapshot = Some(self.snapshot_full());
    }

    /// Restore the saved checkpoint, returning whether one existed.
    pub fn restore_saved_snapshot(&mut self) -> bool {
        let Some(snapshot) = self.saved_snapshot.clone() else {
            return false;
        };
        self.restore_full(snapshot);
        true
    }

    /// Capture machine state and framebuffer together.
    #[must_use]
    pub fn snapshot_full(&self) -> DebugSnapshot {
        DebugSnapshot {
            state: self.machine.state,
            frame_buffer: self.machine.frame_buffer.clone(),
        }
    }

    /// Restore a complete machine checkpoint.
    pub fn restore_full(&mut self, snapshot: DebugSnapshot) {
        self.machine.state = snapshot.state;
        self.machine.frame_buffer = snapshot.frame_buffer;
        self.machine.last_accesses.clear();
    }

    /// Execute one debugger step unit.
    pub fn step(&mut self, unit: StepUnit) -> DebugStop {
        if self.decode_current().is_none() {
            return self.stop(StopReason::ExecutionOutsideCartridge, None);
        }
        let (frame, scanline) = (
            self.machine.state.ppu.frame,
            self.machine.state.ppu.scanline,
        );
        match unit {
            StepUnit::PpuDot => {
                self.machine.last_accesses.clear();
                self.machine.clock_ppu_dots(1);
            }
            StepUnit::CpuCycle => {
                self.machine.last_accesses.clear();
                self.machine.clock_cpu_cycles(1);
            }
            StepUnit::Instruction => return self.run_until(|_| true),
            StepUnit::Scanline => {
                return self.run_until(|machine| {
                    (machine.state.ppu.frame, machine.state.ppu.scanline) != (frame, scanline)
                });
            }
            StepUnit::Frame => {
                return self.run_until(|machine| machine.state.ppu.frame != frame);
            }
        }
        self.stop(StopReason::Completed, self.decode_current())
    }

    /// Run until a breakpoint, a halt, or the instruction limit.
    ///
    /// The first instruction always runs, even with a breakpoint on it, so that
    /// a second call continues from where the first one stopped.
    pub fn run(&mut self, instruction_limit: u64) -> DebugStop {
        if instruction_limit == 0 {
            return self.stop(StopReason::Limit, self.decode_current());
        }
        let mut left = instruction_limit;
        let mut stop = self.run_until(|_| {
            left -= 1;
            left == 0
        });
        if stop.reason == StopReason::Completed {
            stop.reason = StopReason::Limit;
        }
        stop
    }

    /// Run whole instructions until `done` holds after one, or something stops
    /// the program first.
    fn run_until(&mut self, mut done: impl FnMut(&NesMachine) -> bool) -> DebugStop {
        loop {
            let Some(instruction) = self.decode_current() else {
                return self.stop(StopReason::ExecutionOutsideCartridge, None);
            };
            self.machine.last_accesses.clear();
            let step = self.machine.step_instruction();
            self.record_trace(step, Some(instruction.clone()));
            if let Some(id) = self.match_access_breakpoint() {
                return self.stop(StopReason::Breakpoint(id), Some(instruction));
            }
            if self.machine.state.cpu.halted {
                return self.stop(StopReason::Halted, Some(instruction));
            }
            let done = done(&self.machine);
            if self.decode_current().is_none() {
                return self.stop(StopReason::ExecutionOutsideCartridge, None);
            }
            if let Some(id) = self.match_execute_breakpoint() {
                return self.stop(StopReason::Breakpoint(id), self.decode_current());
            }
            if done {
                return self.stop(StopReason::Completed, self.decode_current());
            }
        }
    }

    fn decode_current(&self) -> Option<DecodedInstruction> {
        decode_at_machine(&self.machine, self.machine.state.cpu.pc, &self.symbols)
    }

    fn record_trace(&mut self, step: CpuStep, instruction: Option<DecodedInstruction>) {
        if self.trace_capacity == 0 {
            return;
        }
        if self.trace.len() == self.trace_capacity {
            self.trace.pop_front();
        }
        self.trace.push_back(TraceEvent {
            step,
            state: self.machine.state.cpu,
            accesses: self.machine.last_accesses.clone(),
            instruction,
        });
    }

    fn match_execute_breakpoint(&mut self) -> Option<u64> {
        let address = self.machine.state.cpu.pc;
        self.match_breakpoint(BreakpointKind::Execute, address)
    }

    fn match_access_breakpoint(&mut self) -> Option<u64> {
        let accesses = self.machine.last_accesses.clone();
        for access in accesses {
            let kind = match access.kind {
                BusAccessKind::Read => BreakpointKind::Read,
                BusAccessKind::Write => BreakpointKind::Write,
            };
            if let Some(id) = self.match_breakpoint(kind, access.address) {
                return Some(id);
            }
        }
        None
    }

    fn match_breakpoint(&mut self, kind: BreakpointKind, address: u16) -> Option<u64> {
        for index in 0..self.breakpoints.len() {
            let matches = {
                let breakpoint = &self.breakpoints[index];
                breakpoint.enabled
                    && breakpoint.kind == kind
                    && breakpoint.address == address
                    && breakpoint
                        .condition
                        .as_ref()
                        .is_none_or(|condition| condition.evaluate(&self.machine))
            };
            if matches {
                let breakpoint = &mut self.breakpoints[index];
                breakpoint.hit_count = breakpoint.hit_count.saturating_add(1);
                return Some(breakpoint.id);
            }
        }
        None
    }

    fn stop(&self, reason: StopReason, instruction: Option<DecodedInstruction>) -> DebugStop {
        DebugStop {
            reason,
            state: self.machine.state,
            instruction,
            accesses: self.machine.last_accesses.clone(),
        }
    }
}

fn parse_value_ref(input: &str) -> Result<ValueRef, ConditionError> {
    if input.starts_with('[') && input.ends_with(']') {
        return parse_number(&input[1..input.len() - 1])
            .and_then(|value| u16::try_from(value).map_err(|_| invalid_operand(input)))
            .map(ValueRef::Memory);
    }
    if let Some(register) = parse_register(input) {
        return Ok(ValueRef::Register(register));
    }
    parse_number(input).map(ValueRef::Literal)
}

fn parse_register(input: &str) -> Option<Register> {
    match input.to_ascii_uppercase().as_str() {
        "A" => Some(Register::A),
        "X" => Some(Register::X),
        "Y" => Some(Register::Y),
        "PC" => Some(Register::Pc),
        "SP" => Some(Register::Sp),
        "P" => Some(Register::P),
        "CYC" | "CYCLES" => Some(Register::Cycles),
        "FRAME" => Some(Register::Frame),
        "SCANLINE" => Some(Register::Scanline),
        "DOT" => Some(Register::Dot),
        _ => None,
    }
}

fn parse_number(input: &str) -> Result<u64, ConditionError> {
    let normalized = input.trim();
    let (digits, radix) = if let Some(value) = normalized.strip_prefix("0x") {
        (value, 16)
    } else if let Some(value) = normalized.strip_prefix("0X") {
        (value, 16)
    } else if let Some(value) = normalized.strip_prefix('$') {
        (value, 16)
    } else {
        (normalized, 10)
    };
    u64::from_str_radix(digits, radix).map_err(|_| invalid_operand(input))
}

fn invalid_operand(input: &str) -> ConditionError {
    ConditionError::InvalidOperand(input.to_string())
}

#[cfg(test)]
mod stack_table_dispatch_report_tests {
    use super::*;

    fn event(
        target_pc: u16,
        target_kind: StackTableTargetKind,
        instruction_index: u64,
        input_frame: Option<usize>,
    ) -> StackTableDispatchEvent {
        let target_region = match target_kind {
            StackTableTargetKind::StaticPrg | StackTableTargetKind::PrgOutsideStaticTable => {
                CpuAddressRegion::CartridgePrg
            }
            StackTableTargetKind::WritableRam => CpuAddressRegion::InternalRam,
            StackTableTargetKind::UnmappedOpenBus => CpuAddressRegion::Unmapped,
            StackTableTargetKind::IoRegister => CpuAddressRegion::PpuRegisters,
        };
        let selector_a = target_pc.to_le_bytes()[0];
        StackTableDispatchEvent {
            input_frame,
            instruction_index,
            cpu_cycles: instruction_index.saturating_mul(3),
            frame: instruction_index / 10,
            scanline: 20,
            dot: 40,
            smb1_context: StackTableDispatchContext::default(),
            call_address: 0x8002,
            helper_address: 0x8020,
            table_address: 0x8005,
            selector_a,
            table_index: selector_a & 0x7F,
            target_pc,
            target_region,
            target_kind,
            static_target: matches!(target_kind, StackTableTargetKind::StaticPrg)
                .then_some(target_pc),
            raw_target: Some(target_pc),
            selector_origin: StackTableSelectorOrigin::default(),
        }
    }

    fn followup(
        event: StackTableDispatchEvent,
        instruction_index: u64,
    ) -> StackTableDispatchFollowupEvent {
        StackTableDispatchFollowupEvent {
            dispatch: event,
            next_fetch: StackTableDispatchFetchEvent {
                input_frame: event.input_frame,
                instruction_index,
                cpu_cycles: instruction_index.saturating_mul(3),
                frame: instruction_index / 10,
                scanline: 20,
                dot: 40,
                source_pc: event.target_pc,
                target_pc: event.target_pc.wrapping_add(1),
                source_region: event.target_region,
                target_region: CpuAddressRegion::CartridgePrg,
                opcode: 0xEA,
                fetched_dispatch_target: true,
            },
        }
    }

    #[test]
    fn identity_histogram_aggregates_and_keeps_first_and_last_provenance() {
        let mut report = StackTableDispatchReport::default();
        report.record(event(0x8050, StackTableTargetKind::StaticPrg, 10, Some(4)));
        report.record(event(0x8050, StackTableTargetKind::StaticPrg, 40, Some(9)));

        assert_eq!(report.total_dispatches, 2);
        assert_eq!(report.identity_histogram.len(), 1);
        assert_eq!(report.identity_histogram_omitted_events, 0);
        let entry = report.identity_histogram[0];
        assert_eq!(entry.count, 2);
        assert_eq!(entry.first_event.input_frame, Some(4));
        assert_eq!(entry.first_event.instruction_index, 10);
        assert_eq!(entry.last_input_frame, Some(9));
        assert_eq!(entry.last_instruction_index, 40);
        assert_eq!(entry.last_frame, 4);
        assert!(report.exceptional_identity_histogram.is_empty());
    }

    #[test]
    fn identity_histogram_keeps_identical_dispatches_separate_by_course() {
        let mut report = StackTableDispatchReport::default();
        let first = event(0x8050, StackTableTargetKind::StaticPrg, 10, Some(4));
        let mut second = event(0x8050, StackTableTargetKind::StaticPrg, 40, Some(9));
        second.smb1_context.world_number = 7;
        second.smb1_context.level_number = 3;
        second.smb1_context.area_number = 2;
        report.record(first);
        report.record(second);

        assert_eq!(report.total_dispatches, 2);
        assert_eq!(report.identity_histogram.len(), 2);
        assert_eq!(
            report.identity_histogram[0]
                .first_event
                .smb1_context
                .world_number,
            0
        );
        assert_eq!(
            report.identity_histogram[1]
                .first_event
                .smb1_context
                .world_number,
            7
        );
    }

    #[test]
    fn level_histogram_retains_rare_target_provenance_after_identity_variation() {
        let mut report = StackTableDispatchReport::default();
        let first = event(0x8050, StackTableTargetKind::StaticPrg, 10, Some(4));
        let mut outside = event(
            0x9000,
            StackTableTargetKind::PrgOutsideStaticTable,
            40,
            Some(9),
        );
        outside.smb1_context = first.smb1_context;
        let mut writable = event(0x0200, StackTableTargetKind::WritableRam, 70, Some(12));
        writable.smb1_context = first.smb1_context;
        report.record(first);
        report.record(outside);
        report.record(writable);

        assert_eq!(report.level_identity_histogram.len(), 1);
        assert_eq!(report.level_identity_histogram_omitted_events, 0);
        let entry = report.level_identity_histogram[0];
        assert_eq!(entry.total_dispatches, 3);
        assert_eq!(entry.static_prg_dispatches, 1);
        assert_eq!(entry.prg_outside_static_dispatches, 1);
        assert_eq!(entry.non_prg_dispatches, 1);
        assert_eq!(entry.writable_dispatches, 1);
        assert_eq!(entry.open_bus_dispatches, 0);
        assert_eq!(entry.first_event.target_pc, 0x8050);
        assert_eq!(
            entry.first_non_static_target.map(|event| event.target_pc),
            Some(0x9000)
        );
        assert_eq!(entry.last_input_frame, Some(12));
        assert_eq!(entry.last_instruction_index, 70);
    }

    #[test]
    fn level_histogram_has_independent_bounded_capacity() {
        let mut report = StackTableDispatchReport::default();
        for index in 0..=STACK_TABLE_DISPATCH_LEVEL_HISTOGRAM_CAPACITY {
            let mut dispatch = event(
                0x8000,
                StackTableTargetKind::StaticPrg,
                u64::try_from(index).unwrap(),
                None,
            );
            dispatch.smb1_context.world_number = u8::try_from(index).unwrap();
            report.record(dispatch);
        }

        assert_eq!(
            report.level_identity_histogram.len(),
            STACK_TABLE_DISPATCH_LEVEL_HISTOGRAM_CAPACITY
        );
        assert_eq!(report.level_identity_histogram_omitted_events, 1);
        assert_eq!(report.total_dispatches, 65);
    }

    #[test]
    fn histogram_caps_are_bounded_and_exceptional_targets_have_separate_capacity() {
        let mut ordinary = StackTableDispatchReport::default();
        for index in 0..=STACK_TABLE_DISPATCH_HISTOGRAM_CAPACITY {
            ordinary.record(event(
                0x8000 + u16::try_from(index).unwrap(),
                StackTableTargetKind::StaticPrg,
                u64::try_from(index).unwrap(),
                None,
            ));
        }
        assert_eq!(
            ordinary.identity_histogram.len(),
            STACK_TABLE_DISPATCH_HISTOGRAM_CAPACITY
        );
        assert_eq!(ordinary.identity_histogram_omitted_events, 1);
        assert!(ordinary.exceptional_identity_histogram.is_empty());

        let mut exceptional = StackTableDispatchReport::default();
        for index in 0..=STACK_TABLE_DISPATCH_EXCEPTIONAL_HISTOGRAM_CAPACITY {
            exceptional.record(event(
                0x5000 + u16::try_from(index).unwrap(),
                StackTableTargetKind::UnmappedOpenBus,
                u64::try_from(index).unwrap(),
                Some(index),
            ));
        }
        assert_eq!(
            exceptional.exceptional_identity_histogram.len(),
            STACK_TABLE_DISPATCH_EXCEPTIONAL_HISTOGRAM_CAPACITY
        );
        assert_eq!(exceptional.exceptional_identity_histogram_omitted_events, 1);
        assert!(exceptional.first_open_bus.is_some());
    }

    #[test]
    fn post_dispatch_followup_retains_actual_next_fetch_and_is_bounded() {
        let mut report = StackTableDispatchReport::default();
        let dispatch = event(0x0200, StackTableTargetKind::WritableRam, 10, Some(4));
        report.record_post_dispatch_followup(followup(dispatch, 11));

        assert_eq!(report.post_dispatch_followups.len(), 1);
        assert_eq!(report.post_dispatch_followups_omitted_events, 0);
        assert_eq!(report.post_dispatch_followups_unobserved, 0);
        let retained = report.post_dispatch_followups[0];
        assert_eq!(retained.dispatch.target_pc, 0x0200);
        assert_eq!(retained.next_fetch.source_pc, 0x0200);
        assert!(retained.next_fetch.fetched_dispatch_target);

        for index in 1..=STACK_TABLE_DISPATCH_POST_FETCH_CAPACITY {
            report.record_post_dispatch_followup(followup(dispatch, index as u64 + 11));
        }
        assert_eq!(
            report.post_dispatch_followups.len(),
            STACK_TABLE_DISPATCH_POST_FETCH_CAPACITY
        );
        assert_eq!(report.post_dispatch_followups_omitted_events, 1);
    }

    #[test]
    fn site_histogram_retains_selector_maximum_and_first_followup() {
        let mut report = StackTableDispatchReport::default();
        let mut low = event(0x8050, StackTableTargetKind::StaticPrg, 10, Some(4));
        low.call_address = 0xB04C;
        low.helper_address = 0x8E04;
        low.table_address = 0xB04F;
        low.selector_a = 0;
        low.table_index = 0;
        let mut high = event(0x52AD, StackTableTargetKind::UnmappedOpenBus, 40, Some(9));
        high.call_address = low.call_address;
        high.helper_address = low.helper_address;
        high.table_address = low.table_address;
        high.selector_a = 13;
        high.table_index = 13;
        report.record(low);
        report.record(high);
        let next = followup(high, 41);
        report.record_post_dispatch_followup(next);

        assert_eq!(report.site_histogram.len(), 1);
        assert_eq!(report.site_histogram_omitted_events, 0);
        let site = report.site_histogram[0];
        assert_eq!(site.total_dispatches, 2);
        assert_eq!(site.max_selector_a, 13);
        assert_eq!(site.max_table_index, 13);
        assert_eq!(site.max_index_event.target_pc, 0x52AD);
        assert_eq!(
            site.first_non_static_target.map(|event| event.target_pc),
            Some(0x52AD)
        );
        assert_eq!(
            site.first_non_static_followup
                .map(|followup| followup.next_fetch.source_pc),
            Some(0x52AD)
        );
    }

    #[test]
    fn controller_lineage_combination_stays_conservative() {
        assert_eq!(
            StackTableControllerLineage::DirectJoypadRead
                .combine(StackTableControllerLineage::BufferedControllerState),
            StackTableControllerLineage::InputDerivedState
        );
        assert_eq!(
            StackTableControllerLineage::InputDerivedState
                .combine(StackTableControllerLineage::AutonomousState),
            StackTableControllerLineage::InputDerivedState
        );
        assert_eq!(
            StackTableControllerLineage::InputDerivedState
                .combine(StackTableControllerLineage::Unverified),
            StackTableControllerLineage::MixedOrUnverified
        );
        assert_eq!(
            StackTableControllerLineage::MixedOrUnverified.label(),
            "mixed_or_unverified"
        );
    }
}
