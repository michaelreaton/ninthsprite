//! Feature-gated native lowering for bounded 2A03 ALU operations.
//!
//! Address calculation and every bus-visible cycle remain in [`crate::cpu`].
//! This tier only lowers the register/flag transform after the interpreter has
//! performed the exact operand reads. Keeping that boundary narrow makes an
//! unsupported opcode a pre-mutation fallback and prevents cartridge bytes
//! from becoming unchecked host addresses or control-flow targets.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use cranelift_codegen::ir::{types, AbiParam, InstBuilder, MemFlags, UserFuncName, Value};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, Linkage, Module};

use crate::cpu::{
    decode_opcode, AddressMode, OpcodeInfo, Operation, FLAG_CARRY, FLAG_DECIMAL,
    FLAG_INTERRUPT_DISABLE, FLAG_NEGATIVE, FLAG_OVERFLOW, FLAG_UNUSED, FLAG_ZERO,
};
use crate::execution::JitStats;
use crate::state::CpuState;

type NativeOperation = unsafe extern "C" fn(*mut u8, u64);

static COMPILED_FUNCTIONS: AtomicU64 = AtomicU64::new(0);
static COMPILED_BLOCKS: AtomicU64 = AtomicU64::new(0);
static EXECUTED_BLOCKS: AtomicU64 = AtomicU64::new(0);
static BLOCK_INSTRUCTIONS: AtomicU64 = AtomicU64::new(0);
static BATCHED_VISIBLE_PPU_RUNS: AtomicU64 = AtomicU64::new(0);
static BATCHED_VISIBLE_PPU_DOTS: AtomicU64 = AtomicU64::new(0);
static BATCHED_SPRITE_EVALUATION_PAIRS: AtomicU64 = AtomicU64::new(0);
static BATCHED_VISIBLE_PPU_TILES: AtomicU64 = AtomicU64::new(0);
static SCALAR_PPU_FALLBACK_RUNS: AtomicU64 = AtomicU64::new(0);
static SCALAR_PPU_FALLBACK_DOTS: AtomicU64 = AtomicU64::new(0);
static EXECUTIONS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static BACKEND_FAILURES: AtomicU64 = AtomicU64::new(0);
static COMPILATION_NANOS: AtomicU64 = AtomicU64::new(0);

static CACHE: OnceLock<Result<NativeCache, String>> = OnceLock::new();

thread_local! {
    static PENDING_STATS: Cell<PendingStats> = const { Cell::new(PendingStats::new()) };
}

#[derive(Clone, Copy)]
struct PendingStats {
    executions: u64,
    fallbacks: u64,
    executed_blocks: u64,
    block_instructions: u64,
    batched_visible_ppu_runs: u64,
    batched_visible_ppu_dots: u64,
    batched_sprite_evaluation_pairs: u64,
    batched_visible_ppu_tiles: u64,
    scalar_ppu_fallback_runs: u64,
    scalar_ppu_fallback_dots: u64,
}

impl PendingStats {
    const fn new() -> Self {
        Self {
            executions: 0,
            fallbacks: 0,
            executed_blocks: 0,
            block_instructions: 0,
            batched_visible_ppu_runs: 0,
            batched_visible_ppu_dots: 0,
            batched_sprite_evaluation_pairs: 0,
            batched_visible_ppu_tiles: 0,
            scalar_ppu_fallback_runs: 0,
            scalar_ppu_fallback_dots: 0,
        }
    }
}

// `CpuState` is `repr(C)` and begins with a `u16` program counter followed by
// the five byte-sized registers lowered here. Passing a pointer derived from
// the complete state allocation preserves provenance while keeping generated
// code independent of the rest of the Rust layout.
const REGISTER_WINDOW_OFFSET: usize = std::mem::size_of::<u16>();

/// Prepared native operation. Preparation is completed before operand-side
/// bus mutations, so a backend failure can still fall back safely.
#[derive(Clone, Copy)]
pub(crate) struct PreparedOperation(NativeOperation);

/// Return whether this build and host can execute the JIT tier.
#[must_use]
const fn host_is_supported() -> bool {
    cfg!(any(target_arch = "aarch64", target_arch = "x86_64"))
}

/// Prepare one opcode for native execution without changing emulator state.
pub(crate) fn prepare(opcode: u8, info: OpcodeInfo) -> Option<PreparedOperation> {
    if !host_is_supported() || !is_supported(info) {
        record_fallback();
        return None;
    }

    let cache = CACHE.get_or_init(initialize_cache);
    let operation = cache
        .as_ref()
        .ok()
        .and_then(|cache| cache.functions[usize::from(opcode)]);
    if let Some(operation) = operation {
        return Some(PreparedOperation(operation));
    }
    record_fallback();
    None
}

/// Apply a previously prepared operation to the CPU registers.
pub(crate) fn apply(prepared: PreparedOperation, state: &mut CpuState, operand: u8) {
    // SAFETY: `PreparedOperation` is created only from a finalized Cranelift
    // function with the exact `extern "C" fn(*mut u8, u64)` signature. The
    // deliberately leaked bounded `JITModule` outlives every call. The pointer
    // comes from the complete `CpuState` allocation and generated code accesses
    // only the five documented contiguous byte registers starting at `sp`.
    unsafe {
        let registers = std::ptr::from_mut::<CpuState>(state)
            .cast::<u8>()
            .add(REGISTER_WINDOW_OFFSET);
        (prepared.0)(registers, u64::from(operand));
    }
    record_execution(1);
}

/// Return the current JIT diagnostics.
#[must_use]
pub fn stats() -> JitStats {
    flush_thread_stats();
    JitStats {
        compiled_functions: COMPILED_FUNCTIONS.load(Ordering::Relaxed),
        compiled_blocks: COMPILED_BLOCKS.load(Ordering::Relaxed),
        executed_blocks: EXECUTED_BLOCKS.load(Ordering::Relaxed),
        block_instructions: BLOCK_INSTRUCTIONS.load(Ordering::Relaxed),
        batched_visible_ppu_runs: BATCHED_VISIBLE_PPU_RUNS.load(Ordering::Relaxed),
        batched_visible_ppu_dots: BATCHED_VISIBLE_PPU_DOTS.load(Ordering::Relaxed),
        batched_sprite_evaluation_pairs: BATCHED_SPRITE_EVALUATION_PAIRS.load(Ordering::Relaxed),
        batched_visible_ppu_tiles: BATCHED_VISIBLE_PPU_TILES.load(Ordering::Relaxed),
        scalar_ppu_fallback_runs: SCALAR_PPU_FALLBACK_RUNS.load(Ordering::Relaxed),
        scalar_ppu_fallback_dots: SCALAR_PPU_FALLBACK_DOTS.load(Ordering::Relaxed),
        executions: EXECUTIONS.load(Ordering::Relaxed),
        fallbacks: FALLBACKS.load(Ordering::Relaxed),
        backend_failures: BACKEND_FAILURES.load(Ordering::Relaxed),
        compilation_nanos: COMPILATION_NANOS.load(Ordering::Relaxed),
    }
}

/// Reset diagnostics without discarding already compiled native code.
pub fn reset_stats() {
    flush_thread_stats();
    COMPILED_FUNCTIONS.store(0, Ordering::Relaxed);
    COMPILED_BLOCKS.store(0, Ordering::Relaxed);
    EXECUTED_BLOCKS.store(0, Ordering::Relaxed);
    BLOCK_INSTRUCTIONS.store(0, Ordering::Relaxed);
    BATCHED_VISIBLE_PPU_RUNS.store(0, Ordering::Relaxed);
    BATCHED_VISIBLE_PPU_DOTS.store(0, Ordering::Relaxed);
    BATCHED_SPRITE_EVALUATION_PAIRS.store(0, Ordering::Relaxed);
    BATCHED_VISIBLE_PPU_TILES.store(0, Ordering::Relaxed);
    SCALAR_PPU_FALLBACK_RUNS.store(0, Ordering::Relaxed);
    SCALAR_PPU_FALLBACK_DOTS.store(0, Ordering::Relaxed);
    EXECUTIONS.store(0, Ordering::Relaxed);
    FALLBACKS.store(0, Ordering::Relaxed);
    BACKEND_FAILURES.store(0, Ordering::Relaxed);
    COMPILATION_NANOS.store(0, Ordering::Relaxed);
}

const fn is_supported(info: OpcodeInfo) -> bool {
    if matches!(
        info.operation,
        Operation::Asl | Operation::Lsr | Operation::Rol | Operation::Ror
    ) {
        return matches!(info.mode, AddressMode::Accumulator);
    }
    matches!(
        info.operation,
        Operation::Adc
            | Operation::And
            | Operation::Asl
            | Operation::Bit
            | Operation::Clc
            | Operation::Cld
            | Operation::Cli
            | Operation::Clv
            | Operation::Cmp
            | Operation::Cpx
            | Operation::Cpy
            | Operation::Dex
            | Operation::Dey
            | Operation::Eor
            | Operation::Inx
            | Operation::Iny
            | Operation::Lda
            | Operation::Ldx
            | Operation::Ldy
            | Operation::Lsr
            | Operation::Nop
            | Operation::Ora
            | Operation::Rol
            | Operation::Ror
            | Operation::Sbc
            | Operation::Sec
            | Operation::Sed
            | Operation::Sei
            | Operation::Tax
            | Operation::Tay
            | Operation::Tsx
            | Operation::Txa
            | Operation::Txs
            | Operation::Tya
    )
}

struct NativeCache {
    functions: [Option<NativeOperation>; 256],
}

fn initialize_cache() -> Result<NativeCache, String> {
    let started = Instant::now();
    let mut compiler = JitCompiler::new().inspect_err(|_error| {
        BACKEND_FAILURES.fetch_add(1, Ordering::Relaxed);
    })?;
    let mut compiled_count = 0_u64;
    for opcode in 0_u8..=u8::MAX {
        let info = decode_opcode(opcode);
        if !is_supported(info) {
            continue;
        }
        let function = compiler
            .compile(opcode, info.operation)
            .inspect_err(|_error| {
                BACKEND_FAILURES.fetch_add(1, Ordering::Relaxed);
            })?;
        compiler.functions[usize::from(opcode)] = Some(function);
        compiled_count += 1;
    }
    let functions = compiler.functions;
    // The cache is process-wide and bounded to at most 256 functions. Leaking
    // its module keeps Cranelift's finalized W^X allocation alive for every
    // thread without putting a non-Sync compiler behind a hot-path lock.
    std::mem::forget(compiler);
    let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    COMPILED_FUNCTIONS.fetch_add(compiled_count, Ordering::Relaxed);
    COMPILATION_NANOS.fetch_add(nanos, Ordering::Relaxed);
    Ok(NativeCache { functions })
}

struct JitCompiler {
    module: JITModule,
    context: Context,
    builder_context: FunctionBuilderContext,
    functions: [Option<NativeOperation>; 256],
}

impl JitCompiler {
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
            functions: [None; 256],
        })
    }

    fn compile(&mut self, opcode: u8, operation: Operation) -> Result<NativeOperation, String> {
        let mut signature = self.module.make_signature();
        let pointer_type = self.module.target_config().pointer_type();
        signature.params.push(AbiParam::new(pointer_type));
        signature.params.push(AbiParam::new(types::I64));
        let function_id = self
            .module
            .declare_function(
                &format!("nes_2a03_opcode_{opcode:02x}"),
                Linkage::Local,
                &signature,
            )
            .map_err(|error| error.to_string())?;
        self.context.func.signature = signature;
        self.context.func.name = UserFuncName::user(0, function_id.as_u32());

        {
            let mut builder =
                FunctionBuilder::new(&mut self.context.func, &mut self.builder_context);
            let block = builder.create_block();
            builder.switch_to_block(block);
            builder.append_block_params_for_function_params(block);
            let register_pointer = builder.block_params(block)[0];
            let operand = builder.block_params(block)[1];
            let registers = Registers::load(&mut builder, register_pointer);
            let registers = lower(&mut builder, operation, registers, operand);
            registers.store(&mut builder, register_pointer);
            builder.ins().return_(&[]);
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
        // SAFETY: the declared Cranelift signature above exactly matches
        // `NativeOperation`, and `self.module` owns the finalized executable
        // allocation for the lifetime of the returned pointer.
        Ok(unsafe { std::mem::transmute::<*const u8, NativeOperation>(code) })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Registers {
    pub(crate) a: Value,
    pub(crate) x: Value,
    pub(crate) y: Value,
    pub(crate) sp: Value,
    pub(crate) status: Value,
}

impl Registers {
    pub(crate) fn load(builder: &mut FunctionBuilder<'_>, pointer: Value) -> Self {
        Self {
            sp: load_byte(builder, pointer, 0),
            a: load_byte(builder, pointer, 1),
            x: load_byte(builder, pointer, 2),
            y: load_byte(builder, pointer, 3),
            status: load_byte(builder, pointer, 4),
        }
    }

    pub(crate) fn store(self, builder: &mut FunctionBuilder<'_>, pointer: Value) {
        store_byte(builder, pointer, 0, self.sp);
        store_byte(builder, pointer, 1, self.a);
        store_byte(builder, pointer, 2, self.x);
        store_byte(builder, pointer, 3, self.y);
        store_byte(builder, pointer, 4, self.status);
    }
}

fn load_byte(builder: &mut FunctionBuilder<'_>, pointer: Value, offset: i32) -> Value {
    let byte = builder
        .ins()
        .load(types::I8, MemFlags::trusted(), pointer, offset);
    builder.ins().uextend(types::I64, byte)
}

fn store_byte(builder: &mut FunctionBuilder<'_>, pointer: Value, offset: i32, value: Value) {
    let byte = builder.ins().ireduce(types::I8, value);
    builder
        .ins()
        .store(MemFlags::trusted(), byte, pointer, offset);
}

#[allow(clippy::too_many_lines)]
pub(crate) fn lower(
    builder: &mut FunctionBuilder<'_>,
    operation: Operation,
    mut registers: Registers,
    operand: Value,
) -> Registers {
    let operand = builder.ins().band_imm(operand, 0xFF);
    match operation {
        Operation::Adc => {
            let carry = builder.ins().band_imm(registers.status, 1);
            let partial = builder.ins().iadd(registers.a, operand);
            let sum = builder.ins().iadd(partial, carry);
            let result = builder.ins().band_imm(sum, 0xFF);
            let carry_out = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
                sum,
                0x100,
            );
            let a_xor_operand = builder.ins().bxor(registers.a, operand);
            let same_sign = builder.ins().bxor_imm(a_xor_operand, -1);
            let a_xor_result = builder.ins().bxor(registers.a, result);
            let overflow_bits = builder.ins().band(same_sign, a_xor_result);
            let overflow_bits = builder.ins().band_imm(overflow_bits, 0x80);
            let overflow = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                overflow_bits,
                0,
            );
            registers.a = result;
            registers.status = set_zn(builder, registers.status, result);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry_out);
            registers.status = set_flag(builder, registers.status, FLAG_OVERFLOW, overflow);
        }
        Operation::Sbc => {
            let inverted = builder.ins().bxor_imm(operand, 0xFF);
            let carry = builder.ins().band_imm(registers.status, 1);
            let partial = builder.ins().iadd(registers.a, inverted);
            let sum = builder.ins().iadd(partial, carry);
            let result = builder.ins().band_imm(sum, 0xFF);
            let carry_out = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
                sum,
                0x100,
            );
            let a_xor_inverted = builder.ins().bxor(registers.a, inverted);
            let same_sign = builder.ins().bxor_imm(a_xor_inverted, -1);
            let a_xor_result = builder.ins().bxor(registers.a, result);
            let overflow_bits = builder.ins().band(same_sign, a_xor_result);
            let overflow_bits = builder.ins().band_imm(overflow_bits, 0x80);
            let overflow = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                overflow_bits,
                0,
            );
            registers.a = result;
            registers.status = set_zn(builder, registers.status, result);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry_out);
            registers.status = set_flag(builder, registers.status, FLAG_OVERFLOW, overflow);
        }
        Operation::And => {
            registers.a = builder.ins().band(registers.a, operand);
            registers.status = set_zn(builder, registers.status, registers.a);
        }
        Operation::Eor => {
            registers.a = builder.ins().bxor(registers.a, operand);
            registers.status = set_zn(builder, registers.status, registers.a);
        }
        Operation::Ora => {
            registers.a = builder.ins().bor(registers.a, operand);
            registers.status = set_zn(builder, registers.status, registers.a);
        }
        Operation::Bit => {
            let tested = builder.ins().band(registers.a, operand);
            let is_zero =
                builder
                    .ins()
                    .icmp_imm(cranelift_codegen::ir::condcodes::IntCC::Equal, tested, 0);
            let cleared = builder.ins().band_imm(
                registers.status,
                i64::from(!(FLAG_ZERO | FLAG_OVERFLOW | FLAG_NEGATIVE)),
            );
            let zero = select_flag(builder, FLAG_ZERO, is_zero);
            let nv = builder
                .ins()
                .band_imm(operand, i64::from(FLAG_OVERFLOW | FLAG_NEGATIVE));
            let status = builder.ins().bor(cleared, zero);
            registers.status = builder.ins().bor(status, nv);
        }
        Operation::Cmp => {
            registers.status = compare(builder, registers.status, registers.a, operand);
        }
        Operation::Cpx => {
            registers.status = compare(builder, registers.status, registers.x, operand);
        }
        Operation::Cpy => {
            registers.status = compare(builder, registers.status, registers.y, operand);
        }
        Operation::Lda => {
            registers.a = operand;
            registers.status = set_zn(builder, registers.status, registers.a);
        }
        Operation::Ldx => {
            registers.x = operand;
            registers.status = set_zn(builder, registers.status, registers.x);
        }
        Operation::Ldy => {
            registers.y = operand;
            registers.status = set_zn(builder, registers.status, registers.y);
        }
        Operation::Dex => {
            registers.x = wrapping_add(builder, registers.x, -1);
            registers.status = set_zn(builder, registers.status, registers.x);
        }
        Operation::Dey => {
            registers.y = wrapping_add(builder, registers.y, -1);
            registers.status = set_zn(builder, registers.status, registers.y);
        }
        Operation::Inx => {
            registers.x = wrapping_add(builder, registers.x, 1);
            registers.status = set_zn(builder, registers.status, registers.x);
        }
        Operation::Iny => {
            registers.y = wrapping_add(builder, registers.y, 1);
            registers.status = set_zn(builder, registers.status, registers.y);
        }
        Operation::Tax => {
            registers.x = registers.a;
            registers.status = set_zn(builder, registers.status, registers.x);
        }
        Operation::Tay => {
            registers.y = registers.a;
            registers.status = set_zn(builder, registers.status, registers.y);
        }
        Operation::Tsx => {
            registers.x = registers.sp;
            registers.status = set_zn(builder, registers.status, registers.x);
        }
        Operation::Txa => {
            registers.a = registers.x;
            registers.status = set_zn(builder, registers.status, registers.a);
        }
        Operation::Txs => registers.sp = registers.x,
        Operation::Tya => {
            registers.a = registers.y;
            registers.status = set_zn(builder, registers.status, registers.a);
        }
        Operation::Clc => registers.status = clear_flag(builder, registers.status, FLAG_CARRY),
        Operation::Cld => registers.status = clear_flag(builder, registers.status, FLAG_DECIMAL),
        Operation::Cli => {
            registers.status = clear_flag(builder, registers.status, FLAG_INTERRUPT_DISABLE);
        }
        Operation::Clv => registers.status = clear_flag(builder, registers.status, FLAG_OVERFLOW),
        Operation::Sec => {
            registers.status = set_flag_unconditional(builder, registers.status, FLAG_CARRY);
        }
        Operation::Sed => {
            registers.status = set_flag_unconditional(builder, registers.status, FLAG_DECIMAL);
        }
        Operation::Sei => {
            registers.status =
                set_flag_unconditional(builder, registers.status, FLAG_INTERRUPT_DISABLE);
        }
        Operation::Asl => {
            let carry_bits = builder.ins().band_imm(registers.a, 0x80);
            let carry = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                carry_bits,
                0,
            );
            let shifted = builder.ins().ishl_imm(registers.a, 1);
            registers.a = builder.ins().band_imm(shifted, 0xFF);
            registers.status = set_zn(builder, registers.status, registers.a);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry);
        }
        Operation::Lsr => {
            let carry_bits = builder.ins().band_imm(registers.a, 1);
            let carry = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                carry_bits,
                0,
            );
            registers.a = builder.ins().ushr_imm(registers.a, 1);
            registers.status = set_zn(builder, registers.status, registers.a);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry);
        }
        Operation::Rol => {
            let old_carry = builder.ins().band_imm(registers.status, 1);
            let carry_bits = builder.ins().band_imm(registers.a, 0x80);
            let carry = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                carry_bits,
                0,
            );
            let shifted = builder.ins().ishl_imm(registers.a, 1);
            let rotated = builder.ins().bor(shifted, old_carry);
            registers.a = builder.ins().band_imm(rotated, 0xFF);
            registers.status = set_zn(builder, registers.status, registers.a);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry);
        }
        Operation::Ror => {
            let old_carry = builder.ins().band_imm(registers.status, 1);
            let old_carry = builder.ins().ishl_imm(old_carry, 7);
            let carry_bits = builder.ins().band_imm(registers.a, 1);
            let carry = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                carry_bits,
                0,
            );
            let shifted = builder.ins().ushr_imm(registers.a, 1);
            registers.a = builder.ins().bor(shifted, old_carry);
            registers.status = set_zn(builder, registers.status, registers.a);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry);
        }
        Operation::Nop => {}
        _ => unreachable!("unsupported operation reached native lowerer"),
    }
    registers.status = builder
        .ins()
        .bor_imm(registers.status, i64::from(FLAG_UNUSED));
    registers
}

pub(crate) fn lower_memory(
    builder: &mut FunctionBuilder<'_>,
    operation: Operation,
    mut registers: Registers,
    operand: Value,
) -> (Registers, Value) {
    let value = match operation {
        Operation::Inc => wrapping_add(builder, operand, 1),
        Operation::Dec => wrapping_add(builder, operand, -1),
        Operation::Asl => {
            let carry_bits = builder.ins().band_imm(operand, 0x80);
            let carry = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                carry_bits,
                0,
            );
            let value = builder.ins().ishl_imm(operand, 1);
            let value = builder.ins().band_imm(value, 0xff);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry);
            value
        }
        Operation::Lsr => {
            let carry_bits = builder.ins().band_imm(operand, 1);
            let carry = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                carry_bits,
                0,
            );
            let value = builder.ins().ushr_imm(operand, 1);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry);
            value
        }
        Operation::Rol => {
            let old_carry = builder.ins().band_imm(registers.status, 1);
            let carry_bits = builder.ins().band_imm(operand, 0x80);
            let carry = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                carry_bits,
                0,
            );
            let shifted = builder.ins().ishl_imm(operand, 1);
            let value = builder.ins().bor(shifted, old_carry);
            let value = builder.ins().band_imm(value, 0xff);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry);
            value
        }
        Operation::Ror => {
            let old_carry = builder.ins().band_imm(registers.status, 1);
            let old_carry = builder.ins().ishl_imm(old_carry, 7);
            let carry_bits = builder.ins().band_imm(operand, 1);
            let carry = builder.ins().icmp_imm(
                cranelift_codegen::ir::condcodes::IntCC::NotEqual,
                carry_bits,
                0,
            );
            let shifted = builder.ins().ushr_imm(operand, 1);
            let value = builder.ins().bor(shifted, old_carry);
            registers.status = set_flag(builder, registers.status, FLAG_CARRY, carry);
            value
        }
        _ => unreachable!("unsupported memory operation reached native lowerer"),
    };
    registers.status = set_zn(builder, registers.status, value);
    (registers, value)
}

pub(crate) fn record_block_compilation(compilation_nanos: u64) {
    COMPILED_FUNCTIONS.fetch_add(1, Ordering::Relaxed);
    COMPILED_BLOCKS.fetch_add(1, Ordering::Relaxed);
    COMPILATION_NANOS.fetch_add(compilation_nanos, Ordering::Relaxed);
}

/// One frame's worth of PPU batching counts, accumulated by the machine.
///
/// The scheduler reaches these several hundred times a frame, which is often
/// enough that a thread-local access per report costs more than the reports
/// are worth. The machine adds to plain fields instead and hands the frame's
/// totals over once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PpuBatchCounts {
    /// Batched visible dot runs.
    pub batched_visible_ppu_runs: u64,
    /// Dots advanced by those runs.
    pub batched_visible_ppu_dots: u64,
    /// Background tiles advanced as whole tiles.
    pub batched_visible_ppu_tiles: u64,
    /// Sprite-evaluator pairs advanced as pairs.
    pub batched_sprite_evaluation_pairs: u64,
    /// Dot runs that fell back to the per-dot scheduler.
    pub scalar_ppu_fallback_runs: u64,
    /// Dots advanced by those fallbacks.
    pub scalar_ppu_fallback_dots: u64,
    /// Native blocks executed.
    pub executed_blocks: u64,
    /// Instructions those blocks executed.
    pub block_instructions: u64,
}

impl PpuBatchCounts {
    /// Record one batched visible dot run.
    #[inline]
    pub fn add_visible_run(&mut self, dots: u16, tiles: u16) {
        self.batched_visible_ppu_runs += 1;
        self.batched_visible_ppu_dots += u64::from(dots);
        self.batched_visible_ppu_tiles += u64::from(tiles);
    }

    /// Record a run of batched sprite-evaluator pairs.
    #[inline]
    pub fn add_evaluation_pairs(&mut self, pairs: u16) {
        self.batched_sprite_evaluation_pairs += u64::from(pairs);
    }

    /// Record one dot run that used the per-dot scheduler.
    #[inline]
    pub fn add_scalar_run(&mut self, dots: u16) {
        self.scalar_ppu_fallback_runs += 1;
        self.scalar_ppu_fallback_dots += u64::from(dots);
    }

    /// Record one executed native block.
    #[inline]
    pub fn add_block(&mut self, instructions: u64) {
        self.executed_blocks += 1;
        self.block_instructions += instructions;
    }
}

/// Hand one frame's accumulated counts to the shared diagnostics.
pub(crate) fn record_frame_counts(counts: PpuBatchCounts) {
    let mut pending = PENDING_STATS.get();
    pending.executed_blocks = pending
        .executed_blocks
        .saturating_add(counts.executed_blocks);
    pending.block_instructions = pending
        .block_instructions
        .saturating_add(counts.block_instructions);
    pending.executions = pending.executions.saturating_add(counts.block_instructions);
    pending.batched_visible_ppu_runs = pending
        .batched_visible_ppu_runs
        .saturating_add(counts.batched_visible_ppu_runs);
    pending.batched_visible_ppu_dots = pending
        .batched_visible_ppu_dots
        .saturating_add(counts.batched_visible_ppu_dots);
    pending.batched_visible_ppu_tiles = pending
        .batched_visible_ppu_tiles
        .saturating_add(counts.batched_visible_ppu_tiles);
    pending.batched_sprite_evaluation_pairs = pending
        .batched_sprite_evaluation_pairs
        .saturating_add(counts.batched_sprite_evaluation_pairs);
    pending.scalar_ppu_fallback_runs = pending
        .scalar_ppu_fallback_runs
        .saturating_add(counts.scalar_ppu_fallback_runs);
    pending.scalar_ppu_fallback_dots = pending
        .scalar_ppu_fallback_dots
        .saturating_add(counts.scalar_ppu_fallback_dots);
    PENDING_STATS.set(pending);
}

fn record_execution(instructions: u64) {
    let mut pending = PENDING_STATS.get();
    pending.executions = pending.executions.saturating_add(instructions);
    PENDING_STATS.set(pending);
}

fn record_fallback() {
    let mut pending = PENDING_STATS.get();
    pending.fallbacks = pending.fallbacks.saturating_add(1);
    PENDING_STATS.set(pending);
}

pub(crate) fn flush_thread_stats() {
    let pending = PENDING_STATS.replace(PendingStats::new());
    if pending.executions != 0 {
        EXECUTIONS.fetch_add(pending.executions, Ordering::Relaxed);
    }
    if pending.fallbacks != 0 {
        FALLBACKS.fetch_add(pending.fallbacks, Ordering::Relaxed);
    }
    if pending.executed_blocks != 0 {
        EXECUTED_BLOCKS.fetch_add(pending.executed_blocks, Ordering::Relaxed);
    }
    if pending.block_instructions != 0 {
        BLOCK_INSTRUCTIONS.fetch_add(pending.block_instructions, Ordering::Relaxed);
    }
    if pending.batched_visible_ppu_runs != 0 {
        BATCHED_VISIBLE_PPU_RUNS.fetch_add(pending.batched_visible_ppu_runs, Ordering::Relaxed);
    }
    if pending.batched_visible_ppu_dots != 0 {
        BATCHED_VISIBLE_PPU_DOTS.fetch_add(pending.batched_visible_ppu_dots, Ordering::Relaxed);
    }
    if pending.batched_sprite_evaluation_pairs != 0 {
        BATCHED_SPRITE_EVALUATION_PAIRS
            .fetch_add(pending.batched_sprite_evaluation_pairs, Ordering::Relaxed);
    }
    if pending.batched_visible_ppu_tiles != 0 {
        BATCHED_VISIBLE_PPU_TILES.fetch_add(pending.batched_visible_ppu_tiles, Ordering::Relaxed);
    }
    if pending.scalar_ppu_fallback_runs != 0 {
        SCALAR_PPU_FALLBACK_RUNS.fetch_add(pending.scalar_ppu_fallback_runs, Ordering::Relaxed);
    }
    if pending.scalar_ppu_fallback_dots != 0 {
        SCALAR_PPU_FALLBACK_DOTS.fetch_add(pending.scalar_ppu_fallback_dots, Ordering::Relaxed);
    }
}

fn wrapping_add(builder: &mut FunctionBuilder<'_>, value: Value, amount: i64) -> Value {
    let result = builder.ins().iadd_imm(value, amount);
    builder.ins().band_imm(result, 0xFF)
}

fn compare(builder: &mut FunctionBuilder<'_>, status: Value, left: Value, right: Value) -> Value {
    let result = builder.ins().isub(left, right);
    let result = builder.ins().band_imm(result, 0xFF);
    let status = set_zn(builder, status, result);
    let carry = builder.ins().icmp(
        cranelift_codegen::ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
        left,
        right,
    );
    set_flag(builder, status, FLAG_CARRY, carry)
}

fn set_zn(builder: &mut FunctionBuilder<'_>, status: Value, value: Value) -> Value {
    let cleared = builder
        .ins()
        .band_imm(status, i64::from(!(FLAG_ZERO | FLAG_NEGATIVE)));
    let is_zero = builder
        .ins()
        .icmp_imm(cranelift_codegen::ir::condcodes::IntCC::Equal, value, 0);
    let zero = select_flag(builder, FLAG_ZERO, is_zero);
    let negative = builder.ins().band_imm(value, i64::from(FLAG_NEGATIVE));
    let status = builder.ins().bor(cleared, zero);
    builder.ins().bor(status, negative)
}

fn set_flag(builder: &mut FunctionBuilder<'_>, status: Value, flag: u8, condition: Value) -> Value {
    let cleared = clear_flag(builder, status, flag);
    let selected = select_flag(builder, flag, condition);
    builder.ins().bor(cleared, selected)
}

fn select_flag(builder: &mut FunctionBuilder<'_>, flag: u8, condition: Value) -> Value {
    let set = builder.ins().iconst(types::I64, i64::from(flag));
    let clear = builder.ins().iconst(types::I64, 0);
    builder.ins().select(condition, set, clear)
}

fn clear_flag(builder: &mut FunctionBuilder<'_>, status: Value, flag: u8) -> Value {
    builder.ins().band_imm(status, i64::from(!flag))
}

fn set_flag_unconditional(builder: &mut FunctionBuilder<'_>, status: Value, flag: u8) -> Value {
    builder.ins().bor_imm(status, i64::from(flag))
}
