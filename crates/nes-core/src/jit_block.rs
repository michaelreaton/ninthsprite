//! Bounded native blocks for the unobserved NROM frame hot path.
//!
//! A block contains only official instructions whose program bytes and data
//! addresses are immutable PRG or internal RAM. It may trace through predicted
//! branches, direct jumps, calls, and guarded returns, with exact early exits
//! when a prediction differs at runtime. I/O, indirect addressing, mutable
//! executable memory, and interrupt-state changes terminate the trace before
//! mutation. The machine layer separately guards the PPU/APU/DMA event horizon
//! before entering generated code.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use cranelift_codegen::ir::{types, AbiParam, InstBuilder, MemFlags, UserFuncName, Value};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, Linkage, Module};

use crate::cpu::{
    decode_opcode, AddressMode, OpcodeInfo, OpcodeKind, Operation, FLAG_CARRY, FLAG_NEGATIVE,
    FLAG_OVERFLOW, FLAG_UNUSED, FLAG_ZERO,
};
use crate::jit::{lower, lower_memory, record_block_compilation, Registers};
use crate::state::CpuState;

const MAX_BLOCK_INSTRUCTIONS: usize = 24;
const MAX_CACHED_BLOCKS: usize = 4_096;

type NativeBlock = unsafe extern "C" fn(*mut u8, *mut u8, *const u8) -> u64;

/// Compiled blocks, shared by every thread in the process.
///
/// Cranelift's `JITModule` leaks its finalized code pages when it is dropped,
/// so one module per thread leaks once for every thread the caller spawns. A
/// search that expands its frontier on short-lived workers spawns them without
/// bound, so the cache is process-wide: its cost is capped by
/// [`MAX_CACHED_BLOCKS`] however many threads run, and a block one thread
/// compiled is reused by the rest instead of being compiled again.
static COMPILER: Mutex<Option<Result<SharedCompiler, String>>> = Mutex::new(None);

thread_local! {
    /// Per-thread dispatch from program counter into the shared blocks.
    ///
    /// Every instruction asks whether a block starts at its program counter,
    /// and the answer is usually no, so that question stays one index into
    /// thread-local memory and never reaches the lock above.
    static DISPATCH: RefCell<Dispatch> = RefCell::new(Dispatch::new());
}

#[derive(Clone, Copy)]
pub(crate) struct PreparedBlock {
    function: NativeBlock,
    pub(crate) instruction_count: u8,
    pub(crate) max_cycles: u16,
    requires_prg_return: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockResult {
    pub(crate) pc: u16,
    pub(crate) cycles: u16,
    pub(crate) instruction_count: u8,
    pub(crate) last_opcode: u8,
    pub(crate) open_bus: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BlockKey {
    rom_fingerprint: [u8; 32],
    pc: u16,
    signature: u64,
    read_only: bool,
}

#[derive(Clone, Copy)]
enum Operand {
    Constant(u8),
    Ram(u16),
    IndexedRam {
        base: u16,
        index: IndexRegister,
        mask: u16,
    },
    IndexedPrg {
        base: u16,
        index: IndexRegister,
        mask: u16,
    },
    /// `($zp),Y`, whose address is only known while the block runs.
    ///
    /// The pointer's two bytes live in the zero page, so the block reads them
    /// itself and guards where the indexed result lands before it touches
    /// anything. Internal RAM is always allowed; immutable PRG is allowed for
    /// a read, and `prg_mask` selects its window. Anything else leaves the
    /// block at an exact boundary.
    IndirectMemory {
        pointer: u8,
        prg_mask: u16,
        allow_prg: bool,
    },
}

#[derive(Clone, Copy)]
enum IndexRegister {
    X,
    Y,
}

#[derive(Clone, Copy)]
enum PageCross {
    Indexed(IndexRegister, u8),
    /// `($zp),Y`, whose base low byte is only known while the block runs.
    IndirectIndexed,
}

#[derive(Clone, Copy)]
struct PlannedInstruction {
    pc: u16,
    opcode: u8,
    cycles: u8,
    operation: Operation,
    operand: Operand,
    open_bus: Operand,
    page_cross: Option<PageCross>,
    control: Option<ControlFlow>,
    writes_memory: bool,
}

#[derive(Clone, Copy)]
enum ControlFlow {
    Branch {
        flag: u8,
        branch_if_set: bool,
        target: u16,
        fallthrough: u16,
        expected_taken: bool,
        extra_cycles: u8,
        taken_open_bus: u8,
    },
    Jump {
        target: u16,
    },
    Jsr {
        target: u16,
        return_address: u16,
    },
    Rts {
        prg_mask: u16,
    },
}

struct BlockPlan {
    key: BlockKey,
    instructions: Vec<PlannedInstruction>,
    pc_after: u16,
    max_cycles: u16,
    requires_prg_return: bool,
}

pub(crate) fn prepare(pc: u16, rom_fingerprint: [u8; 32], prg_rom: &[u8]) -> Option<PreparedBlock> {
    prepare_with_mode(pc, rom_fingerprint, prg_rom, false)
}

/// Prepare a trace that is guaranteed not to mutate internal CPU RAM.
pub(crate) fn prepare_read_only(
    pc: u16,
    rom_fingerprint: [u8; 32],
    prg_rom: &[u8],
) -> Option<PreparedBlock> {
    prepare_with_mode(pc, rom_fingerprint, prg_rom, true)
}

fn prepare_with_mode(
    pc: u16,
    rom_fingerprint: [u8; 32],
    prg_rom: &[u8],
    read_only: bool,
) -> Option<PreparedBlock> {
    DISPATCH.with(|dispatch| {
        let mut dispatch = dispatch.borrow_mut();
        dispatch.retarget(rom_fingerprint);
        let index = usize::from(pc);
        match dispatch.table(read_only)[index] {
            BlockSlot::Prepared(prepared) => return Some(prepared),
            BlockSlot::Unsupported => return None,
            BlockSlot::Unknown => {}
        }
        let prepared = compile_shared(pc, rom_fingerprint, prg_rom, read_only);
        dispatch.table_mut(read_only)[index] =
            prepared.map_or(BlockSlot::Unsupported, BlockSlot::Prepared);
        prepared
    })
}

/// Return the shared block for `pc`, compiling it if no thread has yet.
///
/// The plan is built before the lock is taken because it reads only immutable
/// PRG, so threads that miss at the same time still plan concurrently and
/// serialize on nothing but the module itself.
fn compile_shared(
    pc: u16,
    rom_fingerprint: [u8; 32],
    prg_rom: &[u8],
    read_only: bool,
) -> Option<PreparedBlock> {
    let plan = plan_block(pc, rom_fingerprint, prg_rom, read_only)?;
    let mut compiler = COMPILER.lock().unwrap_or_else(PoisonError::into_inner);
    let compiler = compiler.get_or_insert_with(|| BlockCompiler::new().map(SharedCompiler));
    compiler.as_mut().ok()?.0.prepare(&plan).ok()
}

pub(crate) fn apply(
    prepared: PreparedBlock,
    state: &mut CpuState,
    ram: &mut [u8; 0x800],
    prg_rom: &[u8],
) -> BlockResult {
    // SAFETY: the function is finalized with the declared three-pointer ABI.
    // The first pointer is derived from the complete repr(C) CpuState and the
    // second covers the full internal RAM array, and the third covers immutable
    // NROM PRG. Generated offsets are bounded to those three allocations.
    let packed = unsafe {
        let registers = std::ptr::from_mut::<CpuState>(state)
            .cast::<u8>()
            .add(std::mem::size_of::<u16>());
        (prepared.function)(registers, ram.as_mut_ptr(), prg_rom.as_ptr())
    };
    BlockResult {
        pc: u16::try_from(packed & 0xffff).unwrap_or_default(),
        cycles: u16::try_from((packed >> 16) & 0xffff).unwrap_or_default(),
        instruction_count: u8::try_from((packed >> 32) & 0xff).unwrap_or_default(),
        last_opcode: u8::try_from((packed >> 40) & 0xff).unwrap_or_default(),
        open_bus: u8::try_from((packed >> 48) & 0xff).unwrap_or_default(),
    }
}

pub(crate) fn can_apply(prepared: PreparedBlock, state: &CpuState, ram: &[u8; 0x800]) -> bool {
    if !prepared.requires_prg_return {
        return true;
    }
    let low_sp = state.sp.wrapping_add(1);
    let high_sp = low_sp.wrapping_add(1);
    let low = ram[0x100 + usize::from(low_sp)];
    let high = ram[0x100 + usize::from(high_sp)];
    u16::from_le_bytes([low, high]) >= 0x8000
}

fn plan_block(
    pc: u16,
    rom_fingerprint: [u8; 32],
    prg_rom: &[u8],
    read_only: bool,
) -> Option<BlockPlan> {
    if pc < 0x8000 || !matches!(prg_rom.len(), 0x4000 | 0x8000) {
        return None;
    }
    let mut cursor = pc;
    let mut max_cycles = 0_u16;
    let mut signature = 0xcbf2_9ce4_8422_2325_u64;
    let mut instructions = Vec::with_capacity(MAX_BLOCK_INSTRUCTIONS);
    let mut stack_may_change = false;
    for _ in 0..MAX_BLOCK_INSTRUCTIONS {
        let Some(opcode) = read_prg(prg_rom, cursor) else {
            break;
        };
        let info = decode_opcode(opcode);
        if info.operation == Operation::Rts && stack_may_change {
            break;
        }
        if read_only && mutates_ram(info) {
            break;
        }
        let Some((operand, open_bus, length)) = plan_instruction(prg_rom, cursor, info) else {
            break;
        };
        let control = plan_control_flow(prg_rom, cursor, info)?;
        for offset in 0..length {
            // `plan_instruction` already read every byte covered by its
            // declared length, so repeating the immutable PRG lookup cannot
            // fail here.
            let byte = read_prg(prg_rom, cursor.wrapping_add(u16::from(offset)))?;
            signature ^= u64::from(byte);
            signature = signature.wrapping_mul(0x100_0000_01b3);
        }
        instructions.push(PlannedInstruction {
            pc: cursor,
            opcode,
            cycles: info.cycles,
            operation: info.operation,
            operand,
            open_bus,
            page_cross: page_cross(info, prg_rom, cursor),
            control,
            writes_memory: writes_memory(info),
        });
        let extra_cycles = match control {
            Some(ControlFlow::Branch { extra_cycles, .. }) => u16::from(extra_cycles),
            Some(ControlFlow::Jump { .. } | ControlFlow::Jsr { .. } | ControlFlow::Rts { .. }) => 0,
            None => u16::from(info.page_penalty),
        };
        max_cycles = max_cycles.saturating_add(u16::from(info.cycles).saturating_add(extra_cycles));
        let fallthrough = cursor.wrapping_add(u16::from(length));
        cursor = match control {
            Some(ControlFlow::Branch {
                target,
                expected_taken,
                ..
            }) if expected_taken => target,
            Some(ControlFlow::Jump { target } | ControlFlow::Jsr { target, .. }) => target,
            _ => fallthrough,
        };
        stack_may_change |= writes_memory(info) || info.operation == Operation::Txs;
        stack_may_change |= matches!(
            info.operation,
            Operation::Pha | Operation::Php | Operation::Pla | Operation::Plp
        );
        if matches!(control, Some(ControlFlow::Rts { .. })) || info.operation == Operation::Plp {
            break;
        }
    }
    if instructions.is_empty() {
        return None;
    }
    let requires_prg_return = instructions
        .last()
        .is_some_and(|instruction| matches!(instruction.control, Some(ControlFlow::Rts { .. })));
    Some(BlockPlan {
        key: BlockKey {
            rom_fingerprint,
            pc,
            signature,
            read_only,
        },
        instructions,
        pc_after: cursor,
        max_cycles,
        requires_prg_return,
    })
}

#[allow(clippy::option_option)]
fn plan_control_flow(prg_rom: &[u8], pc: u16, info: OpcodeInfo) -> Option<Option<ControlFlow>> {
    let branch = match info.operation {
        Operation::Bcc => Some((FLAG_CARRY, false)),
        Operation::Bcs => Some((FLAG_CARRY, true)),
        Operation::Beq => Some((FLAG_ZERO, true)),
        Operation::Bmi => Some((FLAG_NEGATIVE, true)),
        Operation::Bne => Some((FLAG_ZERO, false)),
        Operation::Bpl => Some((FLAG_NEGATIVE, false)),
        Operation::Bvc => Some((FLAG_OVERFLOW, false)),
        Operation::Bvs => Some((FLAG_OVERFLOW, true)),
        _ => None,
    };
    if let Some((flag, branch_if_set)) = branch {
        let offset = i8::from_ne_bytes([read_prg(prg_rom, pc.wrapping_add(1))?]);
        let fallthrough = pc.wrapping_add(2);
        let target = fallthrough.wrapping_add_signed(i16::from(offset));
        if target < 0x8000 {
            return None;
        }
        let crossed = fallthrough & 0xff00 != target & 0xff00;
        let final_read = if crossed {
            (fallthrough & 0xff00) | (target & 0x00ff)
        } else {
            fallthrough
        };
        return Some(Some(ControlFlow::Branch {
            flag,
            branch_if_set,
            target,
            fallthrough,
            expected_taken: target < fallthrough,
            extra_cycles: if crossed { 2 } else { 1 },
            taken_open_bus: read_prg(prg_rom, final_read)?,
        }));
    }
    if info.operation == Operation::Jmp && info.mode == AddressMode::Absolute {
        let low = read_prg(prg_rom, pc.wrapping_add(1))?;
        let high = read_prg(prg_rom, pc.wrapping_add(2))?;
        return Some(Some(ControlFlow::Jump {
            target: u16::from_le_bytes([low, high]),
        }));
    }
    if info.operation == Operation::Jsr && info.mode == AddressMode::Absolute {
        let low = read_prg(prg_rom, pc.wrapping_add(1))?;
        let high = read_prg(prg_rom, pc.wrapping_add(2))?;
        let target = u16::from_le_bytes([low, high]);
        if target < 0x8000 {
            return None;
        }
        return Some(Some(ControlFlow::Jsr {
            target,
            return_address: pc.wrapping_add(2),
        }));
    }
    if info.operation == Operation::Rts && info.mode == AddressMode::Implied {
        return Some(Some(ControlFlow::Rts {
            prg_mask: u16::try_from(prg_rom.len().saturating_sub(1)).ok()?,
        }));
    }
    Some(None)
}

fn page_cross(info: OpcodeInfo, prg_rom: &[u8], pc: u16) -> Option<PageCross> {
    if !info.page_penalty {
        return None;
    }
    match info.mode {
        AddressMode::AbsoluteX => Some(PageCross::Indexed(
            IndexRegister::X,
            read_prg(prg_rom, pc.wrapping_add(1))?,
        )),
        AddressMode::AbsoluteY => Some(PageCross::Indexed(
            IndexRegister::Y,
            read_prg(prg_rom, pc.wrapping_add(1))?,
        )),
        AddressMode::IndirectIndexedY => Some(PageCross::IndirectIndexed),
        _ => None,
    }
}

fn writes_memory(info: OpcodeInfo) -> bool {
    matches!(
        info.operation,
        Operation::Sta
            | Operation::Stx
            | Operation::Sty
            | Operation::Inc
            | Operation::Dec
            | Operation::Asl
            | Operation::Lsr
            | Operation::Rol
            | Operation::Ror
    ) && info.mode != AddressMode::Accumulator
}

fn mutates_ram(info: OpcodeInfo) -> bool {
    writes_memory(info)
        || matches!(
            info.operation,
            Operation::Jsr | Operation::Pha | Operation::Php
        )
}

#[allow(clippy::too_many_lines)]
fn plan_instruction(prg_rom: &[u8], pc: u16, info: OpcodeInfo) -> Option<(Operand, Operand, u8)> {
    if info.kind != OpcodeKind::Official || !block_operation_supported(info.operation) {
        return None;
    }
    if matches!(
        info.operation,
        Operation::Bcc
            | Operation::Bcs
            | Operation::Beq
            | Operation::Bmi
            | Operation::Bne
            | Operation::Bpl
            | Operation::Bvc
            | Operation::Bvs
    ) && info.mode == AddressMode::Relative
    {
        let offset = read_prg(prg_rom, pc.wrapping_add(1))?;
        return Some((Operand::Constant(0), Operand::Constant(offset), 2));
    }
    if info.operation == Operation::Jmp && info.mode == AddressMode::Absolute {
        let high = read_prg(prg_rom, pc.wrapping_add(2))?;
        return Some((Operand::Constant(0), Operand::Constant(high), 3));
    }
    if info.operation == Operation::Rts && info.mode == AddressMode::Implied {
        return Some((Operand::Constant(0), Operand::Constant(0), 1));
    }
    if info.operation == Operation::Jsr && info.mode == AddressMode::Absolute {
        let high = read_prg(prg_rom, pc.wrapping_add(2))?;
        return Some((Operand::Constant(0), Operand::Constant(high), 3));
    }
    match info.mode {
        AddressMode::Implied | AddressMode::Accumulator => {
            let dummy = read_prg(prg_rom, pc.wrapping_add(1))?;
            Some((Operand::Constant(0), Operand::Constant(dummy), 1))
        }
        AddressMode::Immediate => {
            let value = read_prg(prg_rom, pc.wrapping_add(1))?;
            Some((Operand::Constant(value), Operand::Constant(value), 2))
        }
        AddressMode::ZeroPage => {
            let address = u16::from(read_prg(prg_rom, pc.wrapping_add(1))?);
            Some((Operand::Ram(address), Operand::Ram(address), 2))
        }
        AddressMode::IndirectIndexedY => {
            let pointer = read_prg(prg_rom, pc.wrapping_add(1))?;
            let prg_mask = u16::try_from(prg_rom.len().checked_sub(1)?).ok()?;
            let operand = Operand::IndirectMemory {
                pointer,
                prg_mask,
                allow_prg: !writes_memory(info),
            };
            Some((operand, operand, 2))
        }
        AddressMode::ZeroPageX | AddressMode::ZeroPageY => {
            let base = u16::from(read_prg(prg_rom, pc.wrapping_add(1))?);
            let index = if info.mode == AddressMode::ZeroPageX {
                IndexRegister::X
            } else {
                IndexRegister::Y
            };
            let operand = Operand::IndexedRam {
                base,
                index,
                mask: 0x00ff,
            };
            Some((operand, operand, 2))
        }
        AddressMode::Absolute => {
            let low = read_prg(prg_rom, pc.wrapping_add(1))?;
            let high = read_prg(prg_rom, pc.wrapping_add(2))?;
            let address = u16::from_le_bytes([low, high]);
            if address < 0x2000 {
                Some((
                    Operand::Ram(address & 0x07ff),
                    Operand::Ram(address & 0x07ff),
                    3,
                ))
            } else if address >= 0x8000 && !writes_memory(info) {
                let value = read_prg(prg_rom, address)?;
                Some((Operand::Constant(value), Operand::Constant(value), 3))
            } else {
                None
            }
        }
        AddressMode::AbsoluteX | AddressMode::AbsoluteY => {
            let low = read_prg(prg_rom, pc.wrapping_add(1))?;
            let high = read_prg(prg_rom, pc.wrapping_add(2))?;
            let base = u16::from_le_bytes([low, high]);
            let index = if info.mode == AddressMode::AbsoluteX {
                IndexRegister::X
            } else {
                IndexRegister::Y
            };
            let operand = if base <= 0x1f00 {
                Operand::IndexedRam {
                    base,
                    index,
                    mask: 0x07ff,
                }
            } else if (0x8000..=0xff00).contains(&base) && !writes_memory(info) {
                Operand::IndexedPrg {
                    base: base - 0x8000,
                    index,
                    mask: u16::try_from(prg_rom.len().saturating_sub(1)).ok()?,
                }
            } else {
                return None;
            };
            Some((operand, operand, 3))
        }
        AddressMode::Relative | AddressMode::Indirect | AddressMode::IndexedIndirectX => None,
    }
}

const fn block_operation_supported(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Adc
            | Operation::And
            | Operation::Asl
            | Operation::Bcc
            | Operation::Bcs
            | Operation::Beq
            | Operation::Bit
            | Operation::Bmi
            | Operation::Bne
            | Operation::Bpl
            | Operation::Bvc
            | Operation::Bvs
            | Operation::Clc
            | Operation::Cld
            | Operation::Clv
            | Operation::Cmp
            | Operation::Cpx
            | Operation::Cpy
            | Operation::Dec
            | Operation::Dex
            | Operation::Dey
            | Operation::Eor
            | Operation::Inc
            | Operation::Inx
            | Operation::Iny
            | Operation::Jmp
            | Operation::Jsr
            | Operation::Lda
            | Operation::Ldx
            | Operation::Ldy
            | Operation::Lsr
            | Operation::Nop
            | Operation::Ora
            | Operation::Pha
            | Operation::Php
            | Operation::Pla
            | Operation::Plp
            | Operation::Rol
            | Operation::Ror
            | Operation::Rts
            | Operation::Sbc
            | Operation::Sec
            | Operation::Sed
            | Operation::Sta
            | Operation::Stx
            | Operation::Sty
            | Operation::Tax
            | Operation::Tay
            | Operation::Tsx
            | Operation::Txa
            | Operation::Txs
            | Operation::Tya
    )
}

fn read_prg(prg_rom: &[u8], address: u16) -> Option<u8> {
    if address < 0x8000 || prg_rom.is_empty() {
        return None;
    }
    let index = usize::from(address - 0x8000) % prg_rom.len();
    prg_rom.get(index).copied()
}

struct BlockCompiler {
    module: JITModule,
    context: Context,
    builder_context: FunctionBuilderContext,
    functions: HashMap<BlockKey, PreparedBlock>,
    next_function: u32,
}

/// The process-wide compiler, reachable only through [`COMPILER`]'s lock.
struct SharedCompiler(BlockCompiler);

// SAFETY: `BlockCompiler` owns a Cranelift `JITModule`, which is not `Send`
// because it holds raw code pointers and boxed symbol-lookup closures. Nothing
// it owns is bound to the thread that built it: the pointers address memory
// mapped for the whole process, and the closures are the thread-agnostic
// defaults from `default_libcall_names` and `JITBuilder`. The only instance
// lives inside `COMPILER`, so exactly one thread ever touches it at a time.
unsafe impl Send for SharedCompiler {}

/// Per-thread answers to "does a block start here?", one entry per address.
///
/// The blocks themselves are shared, so this holds only copies of the
/// `PreparedBlock` handles: a thread that finds one here calls it without
/// taking any lock.
struct Dispatch {
    rom: Option<[u8; 32]>,
    any: Vec<BlockSlot>,
    read_only: Vec<BlockSlot>,
}

impl Dispatch {
    fn new() -> Self {
        Self {
            rom: None,
            any: vec![BlockSlot::Unknown; usize::from(u16::MAX) + 1],
            read_only: vec![BlockSlot::Unknown; usize::from(u16::MAX) + 1],
        }
    }

    /// Forget every answer that belonged to a different cartridge.
    ///
    /// Block keys carry the fingerprint, so the shared cache never confuses
    /// two cartridges; this table is indexed by address alone and must be
    /// cleared instead.
    fn retarget(&mut self, rom_fingerprint: [u8; 32]) {
        if self.rom == Some(rom_fingerprint) {
            return;
        }
        self.any.fill(BlockSlot::Unknown);
        self.read_only.fill(BlockSlot::Unknown);
        self.rom = Some(rom_fingerprint);
    }

    fn table(&self, read_only: bool) -> &[BlockSlot] {
        if read_only {
            &self.read_only
        } else {
            &self.any
        }
    }

    fn table_mut(&mut self, read_only: bool) -> &mut [BlockSlot] {
        if read_only {
            &mut self.read_only
        } else {
            &mut self.any
        }
    }
}

#[derive(Clone, Copy)]
enum BlockSlot {
    Unknown,
    Unsupported,
    Prepared(PreparedBlock),
}

impl BlockCompiler {
    fn new() -> Result<Self, String> {
        let mut flags = settings::builder();
        flags
            .set("use_colocated_libcalls", "false")
            .map_err(|error| error.to_string())?;
        flags
            .set("is_pic", "false")
            .map_err(|error| error.to_string())?;
        let isa_builder = cranelift_native::builder().map_err(std::string::ToString::to_string)?;
        let isa = isa_builder
            .finish(settings::Flags::new(flags))
            .map_err(|error| error.to_string())?;
        let module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));
        let context = module.make_context();
        Ok(Self {
            module,
            context,
            builder_context: FunctionBuilderContext::new(),
            functions: HashMap::new(),
            next_function: 0,
        })
    }

    fn prepare(&mut self, plan: &BlockPlan) -> Result<PreparedBlock, String> {
        if let Some(prepared) = self.functions.get(&plan.key).copied() {
            return Ok(prepared);
        }
        if self.functions.len() >= MAX_CACHED_BLOCKS {
            return Err("native block cache is full".to_string());
        }
        let started = Instant::now();
        let prepared = self.compile(plan)?;
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        record_block_compilation(nanos);
        self.functions.insert(plan.key, prepared);
        Ok(prepared)
    }

    #[allow(clippy::too_many_lines)]
    fn compile(&mut self, plan: &BlockPlan) -> Result<PreparedBlock, String> {
        let mut signature = self.module.make_signature();
        let pointer_type = self.module.target_config().pointer_type();
        signature.params.push(AbiParam::new(pointer_type));
        signature.params.push(AbiParam::new(pointer_type));
        signature.params.push(AbiParam::new(pointer_type));
        signature.returns.push(AbiParam::new(types::I64));
        let function_number = self.next_function;
        self.next_function = self.next_function.saturating_add(1);
        let function_id = self
            .module
            .declare_function(
                &format!("nes_2a03_block_{:04x}_{function_number}", plan.key.pc),
                Linkage::Local,
                &signature,
            )
            .map_err(|error| error.to_string())?;
        self.context.func.signature = signature;
        self.context.func.name = UserFuncName::user(1, function_id.as_u32());

        {
            let mut builder =
                FunctionBuilder::new(&mut self.context.func, &mut self.builder_context);
            let block = builder.create_block();
            builder.switch_to_block(block);
            builder.append_block_params_for_function_params(block);
            let register_pointer = builder.block_params(block)[0];
            let ram_pointer = builder.block_params(block)[1];
            let prg_pointer = builder.block_params(block)[2];
            let mut registers = Registers::load(&mut builder, register_pointer);
            let mut open_bus = builder.ins().iconst(types::I64, 0);
            let mut cycles = builder.ins().iconst(types::I64, 0);
            let mut pc_result = builder.ins().iconst(types::I64, i64::from(plan.pc_after));
            let mut previous_opcode = 0_u8;
            for (instruction_index, instruction) in plan.instructions.iter().enumerate() {
                // An exact exit taken before this instruction runs reports the
                // cycles and the last opcode from the instructions that did.
                let cycles_before = cycles;
                let previous = previous_opcode;
                previous_opcode = instruction.opcode;
                let previous_opcode = previous;
                cycles = builder
                    .ins()
                    .iadd_imm(cycles, i64::from(instruction.cycles));
                if let Some(control) = instruction.control {
                    match control {
                        ControlFlow::Branch {
                            flag,
                            branch_if_set,
                            target,
                            fallthrough,
                            expected_taken,
                            extra_cycles,
                            taken_open_bus,
                        } => {
                            let flag_value =
                                builder.ins().band_imm(registers.status, i64::from(flag));
                            let condition = builder.ins().icmp_imm(
                                if branch_if_set {
                                    cranelift_codegen::ir::condcodes::IntCC::NotEqual
                                } else {
                                    cranelift_codegen::ir::condcodes::IntCC::Equal
                                },
                                flag_value,
                                0,
                            );
                            let target_value = builder.ins().iconst(types::I64, i64::from(target));
                            let fallthrough_value =
                                builder.ins().iconst(types::I64, i64::from(fallthrough));
                            let extra = builder.ins().iconst(types::I64, i64::from(extra_cycles));
                            let taken_cycles = builder.ins().iadd(cycles, extra);
                            let taken_bus =
                                builder.ins().iconst(types::I64, i64::from(taken_open_bus));
                            let not_taken = load_operand(
                                &mut builder,
                                ram_pointer,
                                prg_pointer,
                                &registers,
                                instruction.open_bus,
                                None,
                            );
                            let continuation = builder.create_block();
                            let exit = builder.create_block();
                            if expected_taken {
                                builder.ins().brif(condition, continuation, &[], exit, &[]);
                            } else {
                                builder.ins().brif(condition, exit, &[], continuation, &[]);
                            }

                            builder.switch_to_block(exit);
                            let (exit_pc, exit_cycles, exit_bus) = if expected_taken {
                                (fallthrough_value, cycles, not_taken)
                            } else {
                                (target_value, taken_cycles, taken_bus)
                            };
                            emit_block_return(
                                &mut builder,
                                register_pointer,
                                registers,
                                exit_pc,
                                exit_cycles,
                                u8::try_from(instruction_index + 1).unwrap_or(u8::MAX),
                                instruction.opcode,
                                exit_bus,
                            );
                            builder.seal_block(exit);

                            builder.switch_to_block(continuation);
                            if expected_taken {
                                cycles = taken_cycles;
                                open_bus = taken_bus;
                            } else {
                                open_bus = not_taken;
                            }
                            builder.seal_block(continuation);
                        }
                        ControlFlow::Jump { target: _ } => {
                            open_bus = load_operand(
                                &mut builder,
                                ram_pointer,
                                prg_pointer,
                                &registers,
                                instruction.open_bus,
                                None,
                            );
                        }
                        ControlFlow::Jsr {
                            target: _,
                            return_address,
                        } => {
                            let stack_pointer = builder.ins().iadd(ram_pointer, registers.sp);
                            let high = builder
                                .ins()
                                .iconst(types::I8, i64::from(return_address.to_le_bytes()[1]));
                            builder
                                .ins()
                                .store(MemFlags::trusted(), high, stack_pointer, 0x100);
                            registers.sp = decrement_byte(&mut builder, registers.sp);
                            let stack_pointer = builder.ins().iadd(ram_pointer, registers.sp);
                            let low = builder
                                .ins()
                                .iconst(types::I8, i64::from(return_address.to_le_bytes()[0]));
                            builder
                                .ins()
                                .store(MemFlags::trusted(), low, stack_pointer, 0x100);
                            registers.sp = decrement_byte(&mut builder, registers.sp);
                            open_bus = load_operand(
                                &mut builder,
                                ram_pointer,
                                prg_pointer,
                                &registers,
                                instruction.open_bus,
                                None,
                            );
                        }
                        ControlFlow::Rts { prg_mask } => {
                            registers.sp = increment_byte(&mut builder, registers.sp);
                            let low = load_stack_byte(&mut builder, ram_pointer, registers.sp);
                            registers.sp = increment_byte(&mut builder, registers.sp);
                            let high = load_stack_byte(&mut builder, ram_pointer, registers.sp);
                            let high = builder.ins().ishl_imm(high, 8);
                            let return_address = builder.ins().bor(low, high);
                            let next_pc = builder.ins().iadd_imm(return_address, 1);
                            pc_result = builder.ins().band_imm(next_pc, 0xffff);
                            let offset = builder.ins().iadd_imm(return_address, -0x8000);
                            let offset = builder.ins().band_imm(offset, i64::from(prg_mask));
                            let pointer = builder.ins().iadd(prg_pointer, offset);
                            let byte =
                                builder
                                    .ins()
                                    .load(types::I8, MemFlags::trusted(), pointer, 0);
                            open_bus = builder.ins().uextend(types::I64, byte);
                        }
                    }
                    continue;
                }
                match instruction.operation {
                    Operation::Pha => {
                        push_stack_byte(&mut builder, ram_pointer, registers.sp, registers.a);
                        registers.sp = decrement_byte(&mut builder, registers.sp);
                        open_bus = registers.a;
                        continue;
                    }
                    Operation::Php => {
                        let value = builder
                            .ins()
                            .bor_imm(registers.status, i64::from(0x10 | FLAG_UNUSED));
                        push_stack_byte(&mut builder, ram_pointer, registers.sp, value);
                        registers.sp = decrement_byte(&mut builder, registers.sp);
                        open_bus = value;
                        continue;
                    }
                    Operation::Pla => {
                        registers.sp = increment_byte(&mut builder, registers.sp);
                        let value = load_stack_byte(&mut builder, ram_pointer, registers.sp);
                        registers = lower(&mut builder, Operation::Lda, registers, value);
                        open_bus = value;
                        continue;
                    }
                    Operation::Plp => {
                        registers.sp = increment_byte(&mut builder, registers.sp);
                        let value = load_stack_byte(&mut builder, ram_pointer, registers.sp);
                        let status = builder.ins().band_imm(value, !0x10_i64);
                        registers.status = builder.ins().bor_imm(status, i64::from(FLAG_UNUSED));
                        open_bus = value;
                        continue;
                    }
                    _ => {}
                }
                // `($zp),Y` reads its pointer from the zero page, so the
                // address is only known now. Everything this block may touch
                // has to be internal RAM; leave the block, before any
                // mutation, when the indexed address is not.
                let mut indirect_pointer = None;
                let mut indirect_low = None;
                if let Operand::IndirectMemory {
                    pointer,
                    prg_mask,
                    allow_prg,
                } = instruction.operand
                {
                    let low = load_zero_page_byte(&mut builder, ram_pointer, pointer);
                    let high =
                        load_zero_page_byte(&mut builder, ram_pointer, pointer.wrapping_add(1));
                    let base = builder.ins().ishl_imm(high, 8);
                    let base = builder.ins().bor(base, low);
                    let address = builder.ins().iadd(base, registers.y);
                    let internal = builder.ins().icmp_imm(
                        cranelift_codegen::ir::condcodes::IntCC::UnsignedLessThan,
                        address,
                        0x2000,
                    );
                    let admitted = if allow_prg {
                        let cartridge = builder.ins().icmp_imm(
                            cranelift_codegen::ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
                            address,
                            0x8000,
                        );
                        builder.ins().bor(internal, cartridge)
                    } else {
                        internal
                    };
                    let continuation = builder.create_block();
                    let exit = builder.create_block();
                    builder.ins().brif(admitted, continuation, &[], exit, &[]);

                    builder.switch_to_block(exit);
                    let exit_pc = builder.ins().iconst(types::I64, i64::from(instruction.pc));
                    emit_block_return(
                        &mut builder,
                        register_pointer,
                        registers,
                        exit_pc,
                        cycles_before,
                        u8::try_from(instruction_index).unwrap_or(u8::MAX),
                        previous_opcode,
                        open_bus,
                    );
                    builder.seal_block(exit);

                    builder.switch_to_block(continuation);
                    builder.seal_block(continuation);
                    let ram_offset = builder.ins().band_imm(address, 0x07ff);
                    let resolved = builder.ins().iadd(ram_pointer, ram_offset);
                    let resolved = if allow_prg {
                        let cartridge_offset = builder.ins().iadd_imm(address, -0x8000);
                        let cartridge_offset = builder
                            .ins()
                            .band_imm(cartridge_offset, i64::from(prg_mask));
                        let cartridge = builder.ins().iadd(prg_pointer, cartridge_offset);
                        builder.ins().select(internal, resolved, cartridge)
                    } else {
                        resolved
                    };
                    indirect_pointer = Some(resolved);
                    indirect_low = Some(low);
                }
                if let Some(page_cross) = instruction.page_cross {
                    let crossed = match page_cross {
                        PageCross::Indexed(index, low) => {
                            let index = index_value(&registers, index);
                            builder.ins().icmp_imm(
                                cranelift_codegen::ir::condcodes::IntCC::UnsignedGreaterThan,
                                index,
                                i64::from(u8::MAX - low),
                            )
                        }
                        PageCross::IndirectIndexed => {
                            let low = indirect_low.unwrap_or(registers.y);
                            let sum = builder.ins().iadd(low, registers.y);
                            builder.ins().icmp_imm(
                                cranelift_codegen::ir::condcodes::IntCC::UnsignedGreaterThan,
                                sum,
                                0xff,
                            )
                        }
                    };
                    let one = builder.ins().iconst(types::I64, 1);
                    let zero = builder.ins().iconst(types::I64, 0);
                    let extra = builder.ins().select(crossed, one, zero);
                    cycles = builder.ins().iadd(cycles, extra);
                }
                if matches!(
                    instruction.operation,
                    Operation::Sta | Operation::Stx | Operation::Sty
                ) {
                    let value = match instruction.operation {
                        Operation::Sta => registers.a,
                        Operation::Stx => registers.x,
                        Operation::Sty => registers.y,
                        _ => unreachable!(),
                    };
                    store_operand(
                        &mut builder,
                        ram_pointer,
                        &registers,
                        instruction.operand,
                        value,
                        indirect_pointer,
                    );
                    open_bus = value;
                } else if instruction.writes_memory {
                    let operand = load_operand(
                        &mut builder,
                        ram_pointer,
                        prg_pointer,
                        &registers,
                        instruction.operand,
                        indirect_pointer,
                    );
                    let (next_registers, value) =
                        lower_memory(&mut builder, instruction.operation, registers, operand);
                    registers = next_registers;
                    store_operand(
                        &mut builder,
                        ram_pointer,
                        &registers,
                        instruction.operand,
                        value,
                        indirect_pointer,
                    );
                    open_bus = value;
                } else {
                    let operand = load_operand(
                        &mut builder,
                        ram_pointer,
                        prg_pointer,
                        &registers,
                        instruction.operand,
                        indirect_pointer,
                    );
                    registers = lower(&mut builder, instruction.operation, registers, operand);
                    open_bus = load_operand(
                        &mut builder,
                        ram_pointer,
                        prg_pointer,
                        &registers,
                        instruction.open_bus,
                        indirect_pointer,
                    );
                }
            }
            let instruction_count = u8::try_from(plan.instructions.len()).unwrap_or(u8::MAX);
            let last_opcode = plan
                .instructions
                .last()
                .map_or(0, |instruction| instruction.opcode);
            emit_block_return(
                &mut builder,
                register_pointer,
                registers,
                pc_result,
                cycles,
                instruction_count,
                last_opcode,
                open_bus,
            );
            builder.seal_all_blocks();
            builder.finalize();
        }

        self.module
            .define_function(function_id, &mut self.context)
            .map_err(|error| error.to_string())?;
        self.module.clear_context(&mut self.context);
        self.module
            .finalize_definitions()
            .map_err(|error| error.to_string())?;
        let code = self.module.get_finalized_function(function_id);
        let function = unsafe { std::mem::transmute::<*const u8, NativeBlock>(code) };
        Ok(PreparedBlock {
            function,
            instruction_count: u8::try_from(plan.instructions.len()).unwrap_or(u8::MAX),
            max_cycles: plan.max_cycles,
            requires_prg_return: plan.requires_prg_return,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_block_return(
    builder: &mut FunctionBuilder<'_>,
    register_pointer: Value,
    registers: Registers,
    pc: Value,
    cycles: Value,
    instruction_count: u8,
    last_opcode: u8,
    open_bus: Value,
) {
    registers.store(builder, register_pointer);
    let metadata = (u64::from(instruction_count) << 32) | (u64::from(last_opcode) << 40);
    let metadata = builder
        .ins()
        .iconst(types::I64, i64::try_from(metadata).unwrap_or(i64::MAX));
    let metadata = builder.ins().bor(metadata, pc);
    let cycle_bits = builder.ins().ishl_imm(cycles, 16);
    let metadata = builder.ins().bor(metadata, cycle_bits);
    let open_bus = builder.ins().ishl_imm(open_bus, 48);
    let result = builder.ins().bor(metadata, open_bus);
    builder.ins().return_(&[result]);
}

fn load_operand(
    builder: &mut FunctionBuilder<'_>,
    ram_pointer: Value,
    prg_pointer: Value,
    registers: &Registers,
    operand: Operand,
    indirect: Option<Value>,
) -> Value {
    match operand {
        Operand::IndirectMemory { .. } => {
            let pointer = indirect.expect("the caller resolves an indirect address first");
            let byte = builder
                .ins()
                .load(types::I8, MemFlags::trusted(), pointer, 0);
            builder.ins().uextend(types::I64, byte)
        }
        Operand::Constant(value) => builder.ins().iconst(types::I64, i64::from(value)),
        Operand::Ram(address) => {
            let byte = builder.ins().load(
                types::I8,
                MemFlags::trusted(),
                ram_pointer,
                i32::from(address & 0x07ff),
            );
            builder.ins().uextend(types::I64, byte)
        }
        Operand::IndexedRam { base, index, mask } => {
            let pointer = indexed_ram_pointer(builder, ram_pointer, registers, base, index, mask);
            let byte = builder
                .ins()
                .load(types::I8, MemFlags::trusted(), pointer, 0);
            builder.ins().uextend(types::I64, byte)
        }
        Operand::IndexedPrg { base, index, mask } => {
            let index = index_value(registers, index);
            let offset = builder.ins().iadd_imm(index, i64::from(base));
            let offset = builder.ins().band_imm(offset, i64::from(mask));
            let pointer = builder.ins().iadd(prg_pointer, offset);
            let byte = builder
                .ins()
                .load(types::I8, MemFlags::trusted(), pointer, 0);
            builder.ins().uextend(types::I64, byte)
        }
    }
}

fn store_operand(
    builder: &mut FunctionBuilder<'_>,
    ram_pointer: Value,
    registers: &Registers,
    operand: Operand,
    value: Value,
    indirect: Option<Value>,
) {
    let value = builder.ins().ireduce(types::I8, value);
    match operand {
        Operand::IndirectMemory { .. } => {
            let pointer = indirect.expect("the caller resolves an indirect address first");
            builder.ins().store(MemFlags::trusted(), value, pointer, 0);
        }
        Operand::Constant(_) => unreachable!("stores never target a constant"),
        Operand::Ram(address) => {
            builder.ins().store(
                MemFlags::trusted(),
                value,
                ram_pointer,
                i32::from(address & 0x07ff),
            );
        }
        Operand::IndexedRam { base, index, mask } => {
            let pointer = indexed_ram_pointer(builder, ram_pointer, registers, base, index, mask);
            builder.ins().store(MemFlags::trusted(), value, pointer, 0);
        }
        Operand::IndexedPrg { .. } => unreachable!("stores never target PRG ROM"),
    }
}

fn load_zero_page_byte(
    builder: &mut FunctionBuilder<'_>,
    ram_pointer: Value,
    address: u8,
) -> Value {
    let byte = builder.ins().load(
        types::I8,
        MemFlags::trusted(),
        ram_pointer,
        i32::from(address),
    );
    builder.ins().uextend(types::I64, byte)
}

fn indexed_ram_pointer(
    builder: &mut FunctionBuilder<'_>,
    ram_pointer: Value,
    registers: &Registers,
    base: u16,
    index: IndexRegister,
    mask: u16,
) -> Value {
    let index = index_value(registers, index);
    let offset = builder.ins().iadd_imm(index, i64::from(base));
    let offset = builder.ins().band_imm(offset, i64::from(mask));
    builder.ins().iadd(ram_pointer, offset)
}

const fn index_value(registers: &Registers, index: IndexRegister) -> Value {
    match index {
        IndexRegister::X => registers.x,
        IndexRegister::Y => registers.y,
    }
}

fn decrement_byte(builder: &mut FunctionBuilder<'_>, value: Value) -> Value {
    let value = builder.ins().iadd_imm(value, -1);
    builder.ins().band_imm(value, 0xff)
}

fn increment_byte(builder: &mut FunctionBuilder<'_>, value: Value) -> Value {
    let value = builder.ins().iadd_imm(value, 1);
    builder.ins().band_imm(value, 0xff)
}

fn load_stack_byte(
    builder: &mut FunctionBuilder<'_>,
    ram_pointer: Value,
    stack_pointer: Value,
) -> Value {
    let pointer = builder.ins().iadd(ram_pointer, stack_pointer);
    let byte = builder
        .ins()
        .load(types::I8, MemFlags::trusted(), pointer, 0x100);
    builder.ins().uextend(types::I64, byte)
}

fn push_stack_byte(
    builder: &mut FunctionBuilder<'_>,
    ram_pointer: Value,
    stack_pointer: Value,
    value: Value,
) {
    let pointer = builder.ins().iadd(ram_pointer, stack_pointer);
    let value = builder.ins().ireduce(types::I8, value);
    builder
        .ins()
        .store(MemFlags::trusted(), value, pointer, 0x100);
}

#[cfg(test)]
mod tests {
    use super::plan_block;

    #[test]
    fn read_only_trace_stops_before_every_ram_mutation() {
        let mut prg = vec![0_u8; 0x8000];
        // LDA #$01; INX; STA $10; LDA #$02; BRK
        prg[..8].copy_from_slice(&[0xa9, 0x01, 0xe8, 0x85, 0x10, 0xa9, 0x02, 0x00]);

        let read_only = plan_block(0x8000, [0; 32], &prg, true)
            .expect("register-only prefix should form a trace");
        assert_eq!(read_only.instructions.len(), 2);

        let ordinary = plan_block(0x8000, [0; 32], &prg, false)
            .expect("ordinary trace should include the RAM store");
        assert_eq!(ordinary.instructions.len(), 4);

        // PHA mutates stack RAM and therefore cannot begin a read-only trace.
        prg[0] = 0x48;
        assert!(plan_block(0x8000, [0; 32], &prg, true).is_none());
    }
}
