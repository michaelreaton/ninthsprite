//! Ricoh 2A03 / NMOS 6502 instruction engine.
//!
//! The first implementation is instruction-stepped but preserves the exact
//! documented cycle count for each opcode. The bus receives one timing tick
//! after the instruction, which keeps the execution path deterministic while
//! allowing the machine layer to advance the PPU in a single place.

use crate::execution::ExecutionEngine;
use crate::state::CpuState;

/// Carry flag in the processor status register.
pub const FLAG_CARRY: u8 = 0x01;
/// Zero flag in the processor status register.
pub const FLAG_ZERO: u8 = 0x02;
/// Interrupt-disable flag in the processor status register.
pub const FLAG_INTERRUPT_DISABLE: u8 = 0x04;
/// Decimal flag; the Ricoh 2A03 ignores decimal arithmetic.
pub const FLAG_DECIMAL: u8 = 0x08;
/// Break flag representation used when pushing processor status.
pub const FLAG_BREAK: u8 = 0x10;
/// Unused status bit, always reads as one.
pub const FLAG_UNUSED: u8 = 0x20;
/// Overflow flag in the processor status register.
pub const FLAG_OVERFLOW: u8 = 0x40;
/// Negative flag in the processor status register.
pub const FLAG_NEGATIVE: u8 = 0x80;

/// Addressing mode used by a decoded 6502 instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressMode {
    /// No operand bytes.
    Implied,
    /// The accumulator is the operand.
    Accumulator,
    /// One immediate operand byte.
    Immediate,
    /// Zero-page address.
    ZeroPage,
    /// Zero-page address indexed by X with zero-page wrap.
    ZeroPageX,
    /// Zero-page address indexed by Y with zero-page wrap.
    ZeroPageY,
    /// Relative signed branch displacement.
    Relative,
    /// Absolute 16-bit address.
    Absolute,
    /// Absolute address indexed by X.
    AbsoluteX,
    /// Absolute address indexed by Y.
    AbsoluteY,
    /// Indirect pointer used by JMP.
    Indirect,
    /// Indexed-indirect pointer using X.
    IndexedIndirectX,
    /// Indirect pointer indexed by Y.
    IndirectIndexedY,
}

/// Classification of an opcode for analysis and debugger display.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpcodeKind {
    /// Documented MOS 6502 instruction.
    Official,
    /// Stable, commonly emulated undocumented instruction.
    Unofficial,
    /// Halting KIL/JAM family opcode.
    Jam,
}

/// Operation performed by a decoded instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    /// Add with carry.
    Adc,
    /// Logical AND.
    And,
    /// Arithmetic shift left.
    Asl,
    /// Branch if carry clear.
    Bcc,
    /// Branch if carry set.
    Bcs,
    /// Branch if equal.
    Beq,
    /// Test bits.
    Bit,
    /// Branch if minus.
    Bmi,
    /// Branch if not equal.
    Bne,
    /// Branch if plus.
    Bpl,
    /// Force interrupt.
    Brk,
    /// Branch if overflow clear.
    Bvc,
    /// Branch if overflow set.
    Bvs,
    /// Clear carry.
    Clc,
    /// Clear decimal mode.
    Cld,
    /// Clear interrupt disable.
    Cli,
    /// Clear overflow.
    Clv,
    /// Compare accumulator.
    Cmp,
    /// Compare X.
    Cpx,
    /// Compare Y.
    Cpy,
    /// Decrement memory.
    Dec,
    /// Decrement X.
    Dex,
    /// Decrement Y.
    Dey,
    /// Exclusive OR.
    Eor,
    /// Increment memory.
    Inc,
    /// Increment X.
    Inx,
    /// Increment Y.
    Iny,
    /// Jump.
    Jmp,
    /// Jump to subroutine.
    Jsr,
    /// Load accumulator.
    Lda,
    /// Load X.
    Ldx,
    /// Load Y.
    Ldy,
    /// Logical shift right.
    Lsr,
    /// No operation.
    Nop,
    /// Inclusive OR.
    Ora,
    /// Push accumulator.
    Pha,
    /// Push status.
    Php,
    /// Pull accumulator.
    Pla,
    /// Pull status.
    Plp,
    /// Rotate left.
    Rol,
    /// Rotate right.
    Ror,
    /// Return from interrupt.
    Rti,
    /// Return from subroutine.
    Rts,
    /// Subtract with carry.
    Sbc,
    /// Set carry.
    Sec,
    /// Set decimal mode.
    Sed,
    /// Set interrupt disable.
    Sei,
    /// Store accumulator.
    Sta,
    /// Store X.
    Stx,
    /// Store Y.
    Sty,
    /// Transfer accumulator to X.
    Tax,
    /// Transfer accumulator to Y.
    Tay,
    /// Transfer stack pointer to X.
    Tsx,
    /// Transfer X to accumulator.
    Txa,
    /// Transfer X to stack pointer.
    Txs,
    /// Transfer Y to accumulator.
    Tya,
    /// Unofficial AND then shift left.
    Slo,
    /// Unofficial rotate left then AND.
    Rla,
    /// Unofficial shift right then XOR.
    Sre,
    /// Unofficial rotate right then ADC.
    Rra,
    /// Unofficial DEC then CMP.
    Dcp,
    /// Unofficial INC then SBC.
    Isc,
    /// Unofficial load A and X.
    Lax,
    /// Unofficial immediate load used by the NMOS 6502's ATX opcode.
    ///
    /// Opcode `$AB` is electrically distinct from the memory-form LAX
    /// instructions.  On the Ricoh/NMOS part used by the NES it behaves as
    /// `LDA #imm` followed by `TAX`; unlike XAA, its result is not dependent
    /// on the unstable magic-mask behavior.
    Atx,
    /// Unofficial store A AND X.
    Sax,
    /// Unofficial ANC immediate.
    Anc,
    /// Unofficial ALR immediate.
    Alr,
    /// Unofficial ARR immediate.
    Arr,
    /// Unofficial AXS immediate.
    Axs,
    /// Unofficial LAS absolute indexed by Y.
    Las,
    /// Unofficial store A AND X AND high address mask.
    Ahx,
    /// Unofficial transfer A AND X to stack then store masked value.
    Tas,
    /// Unofficial store Y with high address mask.
    Shy,
    /// Unofficial store X with high address mask.
    Shx,
    /// Unofficial XAA immediate.
    Xaa,
    /// Halting undocumented instruction.
    Kil,
}

/// Static metadata for one opcode byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpcodeInfo {
    /// Operation semantics.
    pub operation: Operation,
    /// Operand addressing mode.
    pub mode: AddressMode,
    /// Base cycle count.
    pub cycles: u8,
    /// Whether a page crossing adds one cycle for this read operation.
    pub page_penalty: bool,
    /// Official/unofficial/JAM classification.
    pub kind: OpcodeKind,
    /// Conventional short mnemonic.
    pub mnemonic: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AccessKind {
    Read,
    Write,
    Modify,
}

const fn info(
    operation: Operation,
    mode: AddressMode,
    cycles: u8,
    page_penalty: bool,
    kind: OpcodeKind,
    mnemonic: &'static str,
) -> OpcodeInfo {
    OpcodeInfo {
        operation,
        mode,
        cycles,
        page_penalty,
        kind,
        mnemonic,
    }
}

fn unofficial(
    operation: Operation,
    mode: AddressMode,
    cycles: u8,
    page_penalty: bool,
    mnemonic: &'static str,
) -> OpcodeInfo {
    info(
        operation,
        mode,
        cycles,
        page_penalty,
        OpcodeKind::Unofficial,
        mnemonic,
    )
}

fn official(
    operation: Operation,
    mode: AddressMode,
    cycles: u8,
    page_penalty: bool,
    mnemonic: &'static str,
) -> OpcodeInfo {
    info(
        operation,
        mode,
        cycles,
        page_penalty,
        OpcodeKind::Official,
        mnemonic,
    )
}

fn jam() -> OpcodeInfo {
    info(
        Operation::Kil,
        AddressMode::Implied,
        2,
        false,
        OpcodeKind::Jam,
        "KIL",
    )
}

fn group1_mode(index: u8) -> AddressMode {
    match index {
        0 => AddressMode::IndexedIndirectX,
        1 => AddressMode::ZeroPage,
        2 => AddressMode::Immediate,
        3 => AddressMode::Absolute,
        4 => AddressMode::IndirectIndexedY,
        5 => AddressMode::ZeroPageX,
        6 => AddressMode::AbsoluteY,
        _ => AddressMode::AbsoluteX,
    }
}

fn group1_cycles(mode: AddressMode, operation: Operation) -> (u8, bool) {
    match mode {
        AddressMode::IndexedIndirectX => (6, false),
        AddressMode::ZeroPage => (3, false),
        AddressMode::Absolute | AddressMode::ZeroPageX => (4, false),
        AddressMode::IndirectIndexedY => {
            if matches!(operation, Operation::Sta) {
                (6, false)
            } else {
                (5, true)
            }
        }
        AddressMode::AbsoluteY | AddressMode::AbsoluteX => {
            if matches!(operation, Operation::Sta) {
                (5, false)
            } else {
                (4, true)
            }
        }
        _ => (2, false),
    }
}

fn decode_group1(opcode: u8) -> OpcodeInfo {
    let operation = match opcode >> 5 {
        0 => Operation::Ora,
        1 => Operation::And,
        2 => Operation::Eor,
        3 => Operation::Adc,
        4 => Operation::Sta,
        5 => Operation::Lda,
        6 => Operation::Cmp,
        _ => Operation::Sbc,
    };
    let mode = group1_mode((opcode >> 2) & 0x07);
    if matches!(operation, Operation::Sta) && mode == AddressMode::Immediate {
        return unofficial(Operation::Nop, mode, 2, false, "NOP");
    }
    let (cycles, page_penalty) = group1_cycles(mode, operation);
    official(
        operation,
        mode,
        cycles,
        page_penalty,
        match operation {
            Operation::Ora => "ORA",
            Operation::And => "AND",
            Operation::Eor => "EOR",
            Operation::Adc => "ADC",
            Operation::Sta => "STA",
            Operation::Lda => "LDA",
            Operation::Cmp => "CMP",
            Operation::Sbc => "SBC",
            _ => "???",
        },
    )
}

fn decode_group3(opcode: u8) -> OpcodeInfo {
    let group = opcode >> 5;
    let index = (opcode >> 2) & 0x07;
    if index == 2 {
        return match group {
            0 | 1 => unofficial(Operation::Anc, AddressMode::Immediate, 2, false, "ANC"),
            2 => unofficial(Operation::Alr, AddressMode::Immediate, 2, false, "ALR"),
            3 => unofficial(Operation::Arr, AddressMode::Immediate, 2, false, "ARR"),
            4 => unofficial(Operation::Xaa, AddressMode::Immediate, 2, false, "XAA"),
            5 => {
                if opcode == 0xAB {
                    unofficial(Operation::Atx, AddressMode::Immediate, 2, false, "ATX")
                } else {
                    unreachable!()
                }
            }
            6 => unofficial(Operation::Axs, AddressMode::Immediate, 2, false, "AXS"),
            _ => unofficial(Operation::Sbc, AddressMode::Immediate, 2, false, "SBC"),
        };
    }
    let operation = match group {
        0 => Operation::Slo,
        1 => Operation::Rla,
        2 => Operation::Sre,
        3 => Operation::Rra,
        4 => Operation::Sax,
        5 => Operation::Lax,
        6 => Operation::Dcp,
        _ => Operation::Isc,
    };
    if operation == Operation::Lax {
        let (mode, cycles, page_penalty) = match opcode {
            0xA3 => (AddressMode::IndexedIndirectX, 6, false),
            0xA7 => (AddressMode::ZeroPage, 3, false),
            0xAF => (AddressMode::Absolute, 4, false),
            0xB3 => (AddressMode::IndirectIndexedY, 5, true),
            0xB7 => (AddressMode::ZeroPageY, 4, false),
            0xBF => (AddressMode::AbsoluteY, 4, true),
            _ => (AddressMode::Implied, 2, false),
        };
        return unofficial(operation, mode, cycles, page_penalty, "LAX");
    }
    if operation == Operation::Sax {
        let (mode, cycles) = match opcode {
            0x83 => (AddressMode::IndexedIndirectX, 6),
            0x87 => (AddressMode::ZeroPage, 3),
            0x8F => (AddressMode::Absolute, 4),
            0x97 => (AddressMode::ZeroPageY, 4),
            _ => (AddressMode::Implied, 2),
        };
        return unofficial(operation, mode, cycles, false, "SAX");
    }
    let mode = match index {
        0 => AddressMode::IndexedIndirectX,
        1 => AddressMode::ZeroPage,
        3 => AddressMode::Absolute,
        4 => AddressMode::IndirectIndexedY,
        5 => AddressMode::ZeroPageX,
        6 => AddressMode::AbsoluteY,
        _ => AddressMode::AbsoluteX,
    };
    let cycles = match mode {
        AddressMode::IndexedIndirectX | AddressMode::IndirectIndexedY => 8,
        AddressMode::ZeroPage => 5,
        AddressMode::Absolute | AddressMode::ZeroPageX => 6,
        AddressMode::AbsoluteY | AddressMode::AbsoluteX => 7,
        _ => 2,
    };
    unofficial(
        operation,
        mode,
        cycles,
        false,
        match operation {
            Operation::Slo => "SLO",
            Operation::Rla => "RLA",
            Operation::Sre => "SRE",
            Operation::Rra => "RRA",
            Operation::Sax => "SAX",
            Operation::Lax => "LAX",
            Operation::Dcp => "DCP",
            Operation::Isc => "ISC",
            _ => "???",
        },
    )
}

/// Decode one byte using the full official and common undocumented NMOS table.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn decode_opcode(opcode: u8) -> OpcodeInfo {
    match opcode {
        0x01 | 0x05 | 0x09 | 0x0D | 0x11 | 0x15 | 0x19 | 0x1D | 0x21 | 0x25 | 0x29 | 0x2D
        | 0x31 | 0x35 | 0x39 | 0x3D | 0x41 | 0x45 | 0x49 | 0x4D | 0x51 | 0x55 | 0x59 | 0x5D
        | 0x61 | 0x65 | 0x69 | 0x6D | 0x71 | 0x75 | 0x79 | 0x7D | 0x81 | 0x85 | 0x89 | 0x8D
        | 0x91 | 0x95 | 0x99 | 0x9D | 0xA1 | 0xA5 | 0xA9 | 0xAD | 0xB1 | 0xB5 | 0xB9 | 0xBD
        | 0xC1 | 0xC5 | 0xC9 | 0xCD | 0xD1 | 0xD5 | 0xD9 | 0xDD | 0xE1 | 0xE5 | 0xE9 | 0xED
        | 0xF1 | 0xF5 | 0xF9 | 0xFD => decode_group1(opcode),
        0x03 | 0x07 | 0x0F | 0x13 | 0x17 | 0x1B | 0x1F | 0x23 | 0x27 | 0x2F | 0x33 | 0x37
        | 0x3B | 0x3F | 0x43 | 0x47 | 0x4F | 0x53 | 0x57 | 0x5B | 0x5F | 0x63 | 0x67 | 0x6F
        | 0x73 | 0x77 | 0x7B | 0x7F | 0x83 | 0x87 | 0x8F | 0x93 | 0x97 | 0x9B | 0x9F | 0xA3
        | 0xA7 | 0xAF | 0xB3 | 0xB7 | 0xBF | 0xC3 | 0xC7 | 0xCB | 0xCF | 0xD3 | 0xD7 | 0xDB
        | 0xDF | 0xE3 | 0xE7 | 0xEF | 0xF3 | 0xF7 | 0xFB | 0xFF => match opcode {
            0x93 => unofficial(
                Operation::Ahx,
                AddressMode::IndirectIndexedY,
                6,
                false,
                "AHX",
            ),
            0x9B => unofficial(Operation::Tas, AddressMode::AbsoluteY, 5, false, "TAS"),
            0x9C => unofficial(Operation::Shy, AddressMode::AbsoluteX, 5, false, "SHY"),
            0x9E => unofficial(Operation::Shx, AddressMode::AbsoluteY, 5, false, "SHX"),
            0x9F => unofficial(Operation::Ahx, AddressMode::AbsoluteY, 5, false, "AHX"),
            _ => decode_group3(opcode),
        },
        0x00 => official(Operation::Brk, AddressMode::Implied, 7, false, "BRK"),
        0x02 | 0x12 | 0x22 | 0x32 | 0x42 | 0x52 | 0x62 | 0x72 | 0x92 | 0xB2 | 0xD2 | 0xF2 => jam(),
        0x04 | 0x44 | 0x64 => unofficial(Operation::Nop, AddressMode::ZeroPage, 3, false, "NOP"),
        0x0C => unofficial(Operation::Nop, AddressMode::Absolute, 4, false, "NOP"),
        0x14 | 0x34 | 0x54 | 0x74 | 0xD4 | 0xF4 => {
            unofficial(Operation::Nop, AddressMode::ZeroPageX, 4, false, "NOP")
        }
        0x1A | 0x3A | 0x5A | 0x7A | 0xDA | 0xFA => {
            unofficial(Operation::Nop, AddressMode::Implied, 2, false, "NOP")
        }
        0x1C | 0x3C | 0x5C | 0x7C | 0xDC | 0xFC => {
            unofficial(Operation::Nop, AddressMode::AbsoluteX, 4, true, "NOP")
        }
        0x08 => official(Operation::Php, AddressMode::Implied, 3, false, "PHP"),
        0x0A => official(Operation::Asl, AddressMode::Accumulator, 2, false, "ASL"),
        0x0B | 0x2B => unofficial(Operation::Anc, AddressMode::Immediate, 2, false, "ANC"),
        0x10 => official(Operation::Bpl, AddressMode::Relative, 2, false, "BPL"),
        0x18 => official(Operation::Clc, AddressMode::Implied, 2, false, "CLC"),
        0x20 => official(Operation::Jsr, AddressMode::Absolute, 6, false, "JSR"),
        0x24 => official(Operation::Bit, AddressMode::ZeroPage, 3, false, "BIT"),
        0x28 => official(Operation::Plp, AddressMode::Implied, 4, false, "PLP"),
        0x2A => official(Operation::Rol, AddressMode::Accumulator, 2, false, "ROL"),
        0x2C => official(Operation::Bit, AddressMode::Absolute, 4, false, "BIT"),
        0x30 => official(Operation::Bmi, AddressMode::Relative, 2, false, "BMI"),
        0x38 => official(Operation::Sec, AddressMode::Implied, 2, false, "SEC"),
        0x40 => official(Operation::Rti, AddressMode::Implied, 6, false, "RTI"),
        0x48 => official(Operation::Pha, AddressMode::Implied, 3, false, "PHA"),
        0x4A => official(Operation::Lsr, AddressMode::Accumulator, 2, false, "LSR"),
        0x4B => unofficial(Operation::Alr, AddressMode::Immediate, 2, false, "ALR"),
        0x4C => official(Operation::Jmp, AddressMode::Absolute, 3, false, "JMP"),
        0x50 => official(Operation::Bvc, AddressMode::Relative, 2, false, "BVC"),
        0x58 => official(Operation::Cli, AddressMode::Implied, 2, false, "CLI"),
        0x60 => official(Operation::Rts, AddressMode::Implied, 6, false, "RTS"),
        0x68 => official(Operation::Pla, AddressMode::Implied, 4, false, "PLA"),
        0x6A => official(Operation::Ror, AddressMode::Accumulator, 2, false, "ROR"),
        0x6B => unofficial(Operation::Arr, AddressMode::Immediate, 2, false, "ARR"),
        0x6C => official(Operation::Jmp, AddressMode::Indirect, 5, false, "JMP"),
        0x70 => official(Operation::Bvs, AddressMode::Relative, 2, false, "BVS"),
        0x78 => official(Operation::Sei, AddressMode::Implied, 2, false, "SEI"),
        0x80 | 0x82 | 0xC2 | 0xE2 => {
            unofficial(Operation::Nop, AddressMode::Immediate, 2, false, "NOP")
        }
        0x84 => official(Operation::Sty, AddressMode::ZeroPage, 3, false, "STY"),
        0x86 => official(Operation::Stx, AddressMode::ZeroPage, 3, false, "STX"),
        0x88 => official(Operation::Dey, AddressMode::Implied, 2, false, "DEY"),
        0x8A => official(Operation::Txa, AddressMode::Implied, 2, false, "TXA"),
        0x8C => official(Operation::Sty, AddressMode::Absolute, 4, false, "STY"),
        0x8E => official(Operation::Stx, AddressMode::Absolute, 4, false, "STX"),
        0x8B => unofficial(Operation::Xaa, AddressMode::Immediate, 2, false, "XAA"),
        0x90 => official(Operation::Bcc, AddressMode::Relative, 2, false, "BCC"),
        0x94 => official(Operation::Sty, AddressMode::ZeroPageX, 4, false, "STY"),
        0x96 => official(Operation::Stx, AddressMode::ZeroPageY, 4, false, "STX"),
        0x98 => official(Operation::Tya, AddressMode::Implied, 2, false, "TYA"),
        0x9A => official(Operation::Txs, AddressMode::Implied, 2, false, "TXS"),
        0x9C => unofficial(Operation::Shy, AddressMode::AbsoluteX, 5, false, "SHY"),
        0x9E => unofficial(Operation::Shx, AddressMode::AbsoluteY, 5, false, "SHX"),
        0xA0 => official(Operation::Ldy, AddressMode::Immediate, 2, false, "LDY"),
        0xA2 => official(Operation::Ldx, AddressMode::Immediate, 2, false, "LDX"),
        0xA8 => official(Operation::Tay, AddressMode::Implied, 2, false, "TAY"),
        0xAA => official(Operation::Tax, AddressMode::Implied, 2, false, "TAX"),
        0xAB => unofficial(Operation::Atx, AddressMode::Immediate, 2, false, "ATX"),
        0xAC => official(Operation::Ldy, AddressMode::Absolute, 4, false, "LDY"),
        0xAE => official(Operation::Ldx, AddressMode::Absolute, 4, false, "LDX"),
        0xB0 => official(Operation::Bcs, AddressMode::Relative, 2, false, "BCS"),
        0xB4 => official(Operation::Ldy, AddressMode::ZeroPageX, 4, false, "LDY"),
        0xB6 => official(Operation::Ldx, AddressMode::ZeroPageY, 4, false, "LDX"),
        0xB8 => official(Operation::Clv, AddressMode::Implied, 2, false, "CLV"),
        0xBA => official(Operation::Tsx, AddressMode::Implied, 2, false, "TSX"),
        0xBB => unofficial(Operation::Las, AddressMode::AbsoluteY, 4, true, "LAS"),
        0xBC => official(Operation::Ldy, AddressMode::AbsoluteX, 4, true, "LDY"),
        0xBE => official(Operation::Ldx, AddressMode::AbsoluteY, 4, true, "LDX"),
        0xC0 => official(Operation::Cpy, AddressMode::Immediate, 2, false, "CPY"),
        0xC4 => official(Operation::Cpy, AddressMode::ZeroPage, 3, false, "CPY"),
        0xC8 => official(Operation::Iny, AddressMode::Implied, 2, false, "INY"),
        0xCA => official(Operation::Dex, AddressMode::Implied, 2, false, "DEX"),
        0xCC => official(Operation::Cpy, AddressMode::Absolute, 4, false, "CPY"),
        0xD0 => official(Operation::Bne, AddressMode::Relative, 2, false, "BNE"),
        0xD8 => official(Operation::Cld, AddressMode::Implied, 2, false, "CLD"),
        0xE0 => official(Operation::Cpx, AddressMode::Immediate, 2, false, "CPX"),
        0xE4 => official(Operation::Cpx, AddressMode::ZeroPage, 3, false, "CPX"),
        0xE8 => official(Operation::Inx, AddressMode::Implied, 2, false, "INX"),
        0xEA => official(Operation::Nop, AddressMode::Implied, 2, false, "NOP"),
        0xEB => unofficial(Operation::Sbc, AddressMode::Immediate, 2, false, "SBC"),
        0xEC => official(Operation::Cpx, AddressMode::Absolute, 4, false, "CPX"),
        0xF0 => official(Operation::Beq, AddressMode::Relative, 2, false, "BEQ"),
        0xF8 => official(Operation::Sed, AddressMode::Implied, 2, false, "SED"),
        _ => decode_group2_or_nop(opcode),
    }
}

#[allow(clippy::too_many_lines)]
fn decode_group2_or_nop(opcode: u8) -> OpcodeInfo {
    match opcode {
        0x06 | 0x26 | 0x46 | 0x66 => {
            let operation = match opcode & 0x60 {
                0x00 => Operation::Asl,
                0x20 => Operation::Rol,
                0x40 => Operation::Lsr,
                _ => Operation::Ror,
            };
            official(
                operation,
                AddressMode::ZeroPage,
                5,
                false,
                shift_mnemonic(operation),
            )
        }
        0x16 | 0x36 | 0x56 | 0x76 => {
            let operation = match opcode & 0x60 {
                0x00 => Operation::Asl,
                0x20 => Operation::Rol,
                0x40 => Operation::Lsr,
                _ => Operation::Ror,
            };
            official(
                operation,
                AddressMode::ZeroPageX,
                6,
                false,
                shift_mnemonic(operation),
            )
        }
        0x0E | 0x2E | 0x4E | 0x6E => {
            let operation = match opcode & 0x60 {
                0x00 => Operation::Asl,
                0x20 => Operation::Rol,
                0x40 => Operation::Lsr,
                _ => Operation::Ror,
            };
            official(
                operation,
                AddressMode::Absolute,
                6,
                false,
                shift_mnemonic(operation),
            )
        }
        0x1E | 0x3E | 0x5E | 0x7E => {
            let operation = match opcode & 0x60 {
                0x00 => Operation::Asl,
                0x20 => Operation::Rol,
                0x40 => Operation::Lsr,
                _ => Operation::Ror,
            };
            official(
                operation,
                AddressMode::AbsoluteX,
                7,
                false,
                shift_mnemonic(operation),
            )
        }
        0xA4 => official(Operation::Ldy, AddressMode::ZeroPage, 3, false, "LDY"),
        0xA6 => official(Operation::Ldx, AddressMode::ZeroPage, 3, false, "LDX"),
        0xB5 => official(Operation::Lda, AddressMode::ZeroPageX, 4, false, "LDA"),
        0xB9 => official(Operation::Lda, AddressMode::AbsoluteY, 4, true, "LDA"),
        0xBD => official(Operation::Lda, AddressMode::AbsoluteX, 4, true, "LDA"),
        0xAD => official(Operation::Lda, AddressMode::Absolute, 4, false, "LDA"),
        0xA5 => official(Operation::Lda, AddressMode::ZeroPage, 3, false, "LDA"),
        0xA1 => official(
            Operation::Lda,
            AddressMode::IndexedIndirectX,
            6,
            false,
            "LDA",
        ),
        0xB1 => official(
            Operation::Lda,
            AddressMode::IndirectIndexedY,
            5,
            true,
            "LDA",
        ),
        0xA7 => unofficial(Operation::Lax, AddressMode::ZeroPage, 3, false, "LAX"),
        0xAF => unofficial(Operation::Lax, AddressMode::Absolute, 4, false, "LAX"),
        0xB3 => unofficial(
            Operation::Lax,
            AddressMode::IndirectIndexedY,
            5,
            true,
            "LAX",
        ),
        0xB7 => unofficial(Operation::Lax, AddressMode::ZeroPageY, 4, false, "LAX"),
        0xBF => unofficial(Operation::Lax, AddressMode::AbsoluteY, 4, true, "LAX"),
        0xC6 => official(Operation::Dec, AddressMode::ZeroPage, 5, false, "DEC"),
        0xD6 => official(Operation::Dec, AddressMode::ZeroPageX, 6, false, "DEC"),
        0xCE => official(Operation::Dec, AddressMode::Absolute, 6, false, "DEC"),
        0xDE => official(Operation::Dec, AddressMode::AbsoluteX, 7, false, "DEC"),
        0xE6 => official(Operation::Inc, AddressMode::ZeroPage, 5, false, "INC"),
        0xF6 => official(Operation::Inc, AddressMode::ZeroPageX, 6, false, "INC"),
        0xEE => official(Operation::Inc, AddressMode::Absolute, 6, false, "INC"),
        0xFE => official(Operation::Inc, AddressMode::AbsoluteX, 7, false, "INC"),
        0xC5 => official(Operation::Cmp, AddressMode::ZeroPage, 3, false, "CMP"),
        0xD5 => official(Operation::Cmp, AddressMode::ZeroPageX, 4, false, "CMP"),
        0xCD => official(Operation::Cmp, AddressMode::Absolute, 4, false, "CMP"),
        0xDD => official(Operation::Cmp, AddressMode::AbsoluteX, 4, true, "CMP"),
        0xD9 => official(Operation::Cmp, AddressMode::AbsoluteY, 4, true, "CMP"),
        0xC1 => official(
            Operation::Cmp,
            AddressMode::IndexedIndirectX,
            6,
            false,
            "CMP",
        ),
        0xD1 => official(
            Operation::Cmp,
            AddressMode::IndirectIndexedY,
            5,
            true,
            "CMP",
        ),
        0xE5 => official(Operation::Sbc, AddressMode::ZeroPage, 3, false, "SBC"),
        0xF5 => official(Operation::Sbc, AddressMode::ZeroPageX, 4, false, "SBC"),
        0xED => official(Operation::Sbc, AddressMode::Absolute, 4, false, "SBC"),
        0xFD => official(Operation::Sbc, AddressMode::AbsoluteX, 4, true, "SBC"),
        0xF9 => official(Operation::Sbc, AddressMode::AbsoluteY, 4, true, "SBC"),
        0xE1 => official(
            Operation::Sbc,
            AddressMode::IndexedIndirectX,
            6,
            false,
            "SBC",
        ),
        0xF1 => official(
            Operation::Sbc,
            AddressMode::IndirectIndexedY,
            5,
            true,
            "SBC",
        ),
        0xA3 => unofficial(
            Operation::Lax,
            AddressMode::IndexedIndirectX,
            6,
            false,
            "LAX",
        ),
        0xA9 => official(Operation::Lda, AddressMode::Immediate, 2, false, "LDA"),
        0xAE => official(Operation::Ldx, AddressMode::Absolute, 4, false, "LDX"),
        0xBE => official(Operation::Ldx, AddressMode::AbsoluteY, 4, true, "LDX"),
        0xAC => official(Operation::Ldy, AddressMode::Absolute, 4, false, "LDY"),
        0xBC => official(Operation::Ldy, AddressMode::AbsoluteX, 4, true, "LDY"),
        0xA0 => official(Operation::Ldy, AddressMode::Immediate, 2, false, "LDY"),
        0xA2 => official(Operation::Ldx, AddressMode::Immediate, 2, false, "LDX"),
        0xC9 => official(Operation::Cmp, AddressMode::Immediate, 2, false, "CMP"),
        0xE9 => official(Operation::Sbc, AddressMode::Immediate, 2, false, "SBC"),
        0xE4 => official(Operation::Cpx, AddressMode::ZeroPage, 3, false, "CPX"),
        0xCC => official(Operation::Cpy, AddressMode::Absolute, 4, false, "CPY"),
        0xEC => official(Operation::Cpx, AddressMode::Absolute, 4, false, "CPX"),
        0x8D => official(Operation::Sta, AddressMode::Absolute, 4, false, "STA"),
        0x85 => official(Operation::Sta, AddressMode::ZeroPage, 3, false, "STA"),
        0x81 => official(
            Operation::Sta,
            AddressMode::IndexedIndirectX,
            6,
            false,
            "STA",
        ),
        0x91 => official(
            Operation::Sta,
            AddressMode::IndirectIndexedY,
            6,
            false,
            "STA",
        ),
        0x95 => official(Operation::Sta, AddressMode::ZeroPageX, 4, false, "STA"),
        0x99 => official(Operation::Sta, AddressMode::AbsoluteY, 5, false, "STA"),
        0x9D => official(Operation::Sta, AddressMode::AbsoluteX, 5, false, "STA"),
        _ => unofficial(Operation::Nop, AddressMode::Implied, 2, false, "NOP"),
    }
}

fn shift_mnemonic(operation: Operation) -> &'static str {
    match operation {
        Operation::Asl => "ASL",
        Operation::Rol => "ROL",
        Operation::Lsr => "LSR",
        Operation::Ror => "ROR",
        _ => "???",
    }
}

/// Memory/timing interface used by the CPU instruction engine.
pub trait CpuBus {
    /// Read one byte from the CPU address space.
    fn read(&mut self, address: u16) -> u8;
    /// Write one byte to the CPU address space.
    fn write(&mut self, address: u16, value: u8);
    /// Advance the machine by a completed number of CPU cycles.
    fn tick(&mut self, cycles: u16);

    /// Read one byte and advance one bus cycle when the attached machine
    /// models bus-visible timing. The default keeps small CPU-only test buses
    /// source-compatible and lets [`Cpu::step`] account for the full opcode
    /// cycle count at the end of the instruction.
    fn read_cycle(&mut self, address: u16) -> u8 {
        self.read(address)
    }

    /// Write one byte and advance one bus cycle when the attached machine
    /// models bus-visible timing.
    fn write_cycle(&mut self, address: u16, value: u8) {
        self.write(address, value);
    }

    /// Number of bus cycles accounted for by this instruction so far.
    #[must_use]
    fn bus_cycle_count(&self) -> u16 {
        0
    }

    /// Begin observing the cycle-level interrupt signals for one instruction.
    ///
    /// The default is intentionally empty so small CPU-only test buses can
    /// continue to account cycles in aggregate.
    fn begin_instruction(&mut self) {}

    /// Return whether an NMI edge is waiting to hijack an interrupt vector.
    #[must_use]
    fn nmi_pending(&self) -> bool {
        false
    }

    /// Consume an NMI edge that hijacked an in-flight BRK/IRQ vector.
    #[must_use]
    fn consume_nmi(&mut self) -> bool {
        false
    }
}

/// Result of one CPU instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuStep {
    /// Program counter before the opcode fetch.
    pub pc_before: u16,
    /// Opcode byte fetched.
    pub opcode: u8,
    /// Decoded opcode metadata.
    pub info: OpcodeInfo,
    /// Actual cycles consumed, including a taken-branch/page-cross penalty.
    pub cycles: u8,
    /// Whether a conditional branch was taken.
    pub branch_taken: bool,
    /// Whether a taken conditional branch crossed a page boundary.
    pub branch_page_crossed: bool,
    /// Program counter after the instruction.
    pub pc_after: u16,
}

/// Stateless 6502 execution helper.
pub struct Cpu;

/// Processor variant used by the instruction engine.
///
/// The NES contains a Ricoh 2A03, whose decimal flag is latched and visible
/// but whose ADC/SBC decimal correction circuitry is disconnected.  The
/// retained SingleStepTests `6502/v1` corpus describes an NMOS 6502 instead,
/// so the test runner must be able to select that behavior without changing
/// the production NES machine contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuVariant {
    /// Ricoh 2A03 behavior used by the NES and Famicom Disk System CPU.
    Ricoh2a03,
    /// NMOS MOS 6502 behavior, including decimal ADC/SBC and the deterministic
    /// unstable-opcode contract represented by the retained vector corpus.
    Nmos6502,
}

impl CpuVariant {
    const fn decimal_arithmetic(self) -> bool {
        matches!(self, Self::Nmos6502)
    }
}

impl Cpu {
    /// Reset the CPU from the reset vector at FFFC/FFFD.
    pub fn reset<B: CpuBus>(state: &mut CpuState, bus: &mut B) {
        state.sp = 0xFD;
        state.status = FLAG_INTERRUPT_DISABLE | FLAG_UNUSED;
        state.halted = false;
        state.current_opcode = 0;
        state.cycles = 7;
        state.instructions = 0;
        let bus_cycles = bus.bus_cycle_count();
        let low = bus.read_cycle(0xFFFC);
        let high = bus.read_cycle(0xFFFD);
        state.pc = u16::from_le_bytes([low, high]);
        bus.tick(7_u16.saturating_sub(bus.bus_cycle_count().saturating_sub(bus_cycles)));
    }

    /// Apply the NES reset-button transition while preserving CPU registers
    /// and RAM. The 2A03 does not push a return address or status byte during
    /// reset; it only decrements the stack pointer by three, sets I, and
    /// fetches the reset vector.
    pub fn soft_reset<B: CpuBus>(state: &mut CpuState, bus: &mut B) {
        state.sp = state.sp.wrapping_sub(3);
        state.status = (state.status | FLAG_INTERRUPT_DISABLE | FLAG_UNUSED) & !FLAG_BREAK;
        state.halted = false;
        state.current_opcode = 0;
        state.cycles = 7;
        state.instructions = 0;
        let bus_cycles = bus.bus_cycle_count();
        let low = bus.read_cycle(0xFFFC);
        let high = bus.read_cycle(0xFFFD);
        state.pc = u16::from_le_bytes([low, high]);
        bus.tick(7_u16.saturating_sub(bus.bus_cycle_count().saturating_sub(bus_cycles)));
    }

    /// Service an edge-triggered NMI using the vector at FFFA/FFFB.
    pub fn nmi<B: CpuBus>(state: &mut CpuState, bus: &mut B) {
        let bus_cycles = bus.bus_cycle_count();
        Self::dummy_read(state, bus);
        Self::dummy_read(state, bus);
        Self::push_word(state, bus, state.pc);
        Self::push_status(state, bus, false);
        state.status |= FLAG_INTERRUPT_DISABLE;
        let low = bus.read_cycle(0xFFFA);
        let high = bus.read_cycle(0xFFFB);
        state.pc = u16::from_le_bytes([low, high]);
        bus.tick(7_u16.saturating_sub(bus.bus_cycle_count().saturating_sub(bus_cycles)));
        state.cycles = state.cycles.saturating_add(7);
    }

    /// Service a maskable IRQ when the interrupt-disable flag is clear.
    pub fn irq<B: CpuBus>(state: &mut CpuState, bus: &mut B) -> bool {
        if state.status & FLAG_INTERRUPT_DISABLE != 0 {
            return false;
        }
        Self::service_irq(state, bus);
        true
    }

    /// Service an IRQ using the interrupt-disable value sampled at the
    /// instruction boundary. CLI/SEI/PLP update the visible flag immediately,
    /// but the sampled value remains effective for one instruction.
    pub fn irq_sampled<B: CpuBus>(state: &mut CpuState, bus: &mut B, interruptible: bool) -> bool {
        if !interruptible {
            return false;
        }
        Self::service_irq(state, bus);
        true
    }

    fn service_irq<B: CpuBus>(state: &mut CpuState, bus: &mut B) {
        let bus_cycles = bus.bus_cycle_count();
        Self::dummy_read(state, bus);
        Self::dummy_read(state, bus);
        Self::push_word(state, bus, state.pc);
        Self::push_status(state, bus, false);
        state.status |= FLAG_INTERRUPT_DISABLE;
        let vector = if bus.nmi_pending() {
            let _ = bus.consume_nmi();
            0xFFFA
        } else {
            0xFFFE
        };
        let low = bus.read_cycle(vector);
        let high = bus.read_cycle(vector + 1);
        state.pc = u16::from_le_bytes([low, high]);
        bus.tick(7_u16.saturating_sub(bus.bus_cycle_count().saturating_sub(bus_cycles)));
        state.cycles = state.cycles.saturating_add(7);
    }

    /// Execute one instruction and advance the attached machine clock.
    pub fn step<B: CpuBus>(state: &mut CpuState, bus: &mut B) -> CpuStep {
        Self::step_with_variant_and_engine(
            state,
            bus,
            CpuVariant::Ricoh2a03,
            ExecutionEngine::Interpreter,
        )
    }

    /// Execute one Ricoh 2A03 instruction through a selected engine.
    pub(crate) fn step_with_engine<B: CpuBus>(
        state: &mut CpuState,
        bus: &mut B,
        engine: ExecutionEngine,
    ) -> CpuStep {
        Self::step_with_variant_and_engine(state, bus, CpuVariant::Ricoh2a03, engine)
    }

    /// Execute one instruction using an explicitly selected 6502 variant.
    ///
    /// Normal NES and FDS callers should use [`Self::step`].  This escape hatch
    /// exists for the generic NMOS 6502 conformance corpus and for CPU-focused
    /// diagnostics; it does not add a model switch to the copyable NES state.
    pub fn step_with_variant<B: CpuBus>(
        state: &mut CpuState,
        bus: &mut B,
        variant: CpuVariant,
    ) -> CpuStep {
        Self::step_with_variant_and_engine(state, bus, variant, ExecutionEngine::Interpreter)
    }

    fn step_with_variant_and_engine<B: CpuBus>(
        state: &mut CpuState,
        bus: &mut B,
        variant: CpuVariant,
        engine: ExecutionEngine,
    ) -> CpuStep {
        if state.halted {
            return CpuStep {
                pc_before: state.pc,
                opcode: state.current_opcode,
                info: decode_opcode(state.current_opcode),
                cycles: 0,
                branch_taken: false,
                branch_page_crossed: false,
                pc_after: state.pc,
            };
        }

        let pc_before = state.pc;
        let bus_cycles = bus.bus_cycle_count();
        let opcode = Self::fetch_byte(state, bus);
        let info = decode_opcode(opcode);
        state.current_opcode = opcode;
        let mut cycles = info.cycles;
        let branch_taken = Self::branch_taken(state, info.operation);
        let page_crossed = match engine {
            ExecutionEngine::Interpreter => Self::execute(state, bus, info, variant),
            ExecutionEngine::Jit => {
                #[cfg(feature = "jit")]
                {
                    Self::execute_jit(state, bus, opcode, info)
                }
                #[cfg(not(feature = "jit"))]
                {
                    Self::execute(state, bus, info, variant)
                }
            }
        };
        if info.operation == Operation::Kil {
            // NMOS KIL/JAM enters the interrupt-vector fetch portion of the
            // microcode and then remains there.  The instruction-level
            // conformance contract observes the first eleven bus operations:
            // opcode fetch, the discarded operand read, FFFF, FFFE, FFFE,
            // followed by repeated FFFF reads.  Keep the CPU halted after
            // this boundary while still exposing the real lock-up bus trace.
            for address in [
                0xFFFF, 0xFFFE, 0xFFFE, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
            ] {
                Self::dummy_read_at(bus, address);
            }
            cycles = 11;
        }
        let branch_page_crossed = branch_taken && page_crossed;
        if branch_taken {
            cycles = cycles.saturating_add(1);
        }
        if (info.page_penalty || branch_taken) && page_crossed {
            cycles = cycles.saturating_add(1);
        }
        let accounted_bus_cycles = bus.bus_cycle_count().saturating_sub(bus_cycles);
        bus.tick(u16::from(cycles).saturating_sub(accounted_bus_cycles));
        state.cycles = state.cycles.saturating_add(u64::from(cycles));
        state.instructions = state.instructions.saturating_add(1);
        state.status |= FLAG_UNUSED;

        CpuStep {
            pc_before,
            opcode,
            info,
            cycles,
            branch_taken,
            branch_page_crossed,
            pc_after: state.pc,
        }
    }

    #[cfg(feature = "jit")]
    fn execute_jit<B: CpuBus>(
        state: &mut CpuState,
        bus: &mut B,
        opcode: u8,
        info: OpcodeInfo,
    ) -> bool {
        let Some(operation) = crate::jit::prepare(opcode, info) else {
            return Self::execute(state, bus, info, CpuVariant::Ricoh2a03);
        };

        if matches!(info.mode, AddressMode::Implied | AddressMode::Accumulator) {
            Self::dummy_read(state, bus);
        }

        match info.operation {
            Operation::Adc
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
            | Operation::Sbc => {
                let (operand, crossed) = Self::read_operand(state, bus, info.mode);
                crate::jit::apply(operation, state, operand);
                crossed
            }
            Operation::Nop => {
                let crossed = Self::consume_operand(state, bus, info.mode);
                crate::jit::apply(operation, state, 0);
                crossed
            }
            Operation::Asl
            | Operation::Clc
            | Operation::Cld
            | Operation::Cli
            | Operation::Clv
            | Operation::Dex
            | Operation::Dey
            | Operation::Inx
            | Operation::Iny
            | Operation::Lsr
            | Operation::Rol
            | Operation::Ror
            | Operation::Sec
            | Operation::Sed
            | Operation::Sei
            | Operation::Tax
            | Operation::Tay
            | Operation::Tsx
            | Operation::Txa
            | Operation::Txs
            | Operation::Tya => {
                crate::jit::apply(operation, state, 0);
                false
            }
            _ => unreachable!("unsupported operation reached prepared JIT execution"),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn execute<B: CpuBus>(
        state: &mut CpuState,
        bus: &mut B,
        info: OpcodeInfo,
        variant: CpuVariant,
    ) -> bool {
        if matches!(info.mode, AddressMode::Implied | AddressMode::Accumulator)
            && !matches!(
                info.operation,
                Operation::Brk
                    | Operation::Pha
                    | Operation::Php
                    | Operation::Pla
                    | Operation::Plp
                    | Operation::Rti
                    | Operation::Rts
            )
        {
            Self::dummy_read(state, bus);
        }
        match info.operation {
            Operation::Adc => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                Self::adc(state, value, variant);
                crossed
            }
            Operation::And => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                state.a &= value;
                Self::set_zn(state, state.a);
                crossed
            }
            Operation::Asl => {
                if info.mode == AddressMode::Accumulator {
                    state.a = Self::asl(state, state.a);
                } else {
                    Self::modify_memory(state, bus, info.mode, Self::asl);
                }
                false
            }
            Operation::Bcc => Self::branch(state, bus, state.status & FLAG_CARRY == 0),
            Operation::Bcs => Self::branch(state, bus, state.status & FLAG_CARRY != 0),
            Operation::Beq => Self::branch(state, bus, state.status & FLAG_ZERO != 0),
            Operation::Bit => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                state.status = (state.status & !(FLAG_ZERO | FLAG_OVERFLOW | FLAG_NEGATIVE))
                    | if state.a & value == 0 { FLAG_ZERO } else { 0 }
                    | (value & (FLAG_OVERFLOW | FLAG_NEGATIVE));
                crossed
            }
            Operation::Bmi => Self::branch(state, bus, state.status & FLAG_NEGATIVE != 0),
            Operation::Bne => Self::branch(state, bus, state.status & FLAG_ZERO == 0),
            Operation::Bpl => Self::branch(state, bus, state.status & FLAG_NEGATIVE == 0),
            Operation::Brk => Self::brk(state, bus),
            Operation::Bvc => Self::branch(state, bus, state.status & FLAG_OVERFLOW == 0),
            Operation::Bvs => Self::branch(state, bus, state.status & FLAG_OVERFLOW != 0),
            Operation::Clc => {
                state.status &= !FLAG_CARRY;
                false
            }
            Operation::Cld => {
                state.status &= !FLAG_DECIMAL;
                false
            }
            Operation::Cli => {
                state.status &= !FLAG_INTERRUPT_DISABLE;
                false
            }
            Operation::Clv => {
                state.status &= !FLAG_OVERFLOW;
                false
            }
            Operation::Cmp => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                Self::compare(state, state.a, value);
                crossed
            }
            Operation::Cpx => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                Self::compare(state, state.x, value);
                crossed
            }
            Operation::Cpy => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                Self::compare(state, state.y, value);
                crossed
            }
            Operation::Dec => {
                Self::modify_memory(state, bus, info.mode, |cpu, value| {
                    let result = value.wrapping_sub(1);
                    Self::set_zn(cpu, result);
                    result
                });
                false
            }
            Operation::Dex => {
                state.x = state.x.wrapping_sub(1);
                Self::set_zn(state, state.x);
                false
            }
            Operation::Dey => {
                state.y = state.y.wrapping_sub(1);
                Self::set_zn(state, state.y);
                false
            }
            Operation::Eor => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                state.a ^= value;
                Self::set_zn(state, state.a);
                crossed
            }
            Operation::Inc => {
                Self::modify_memory(state, bus, info.mode, |cpu, value| {
                    let result = value.wrapping_add(1);
                    Self::set_zn(cpu, result);
                    result
                });
                false
            }
            Operation::Inx => {
                state.x = state.x.wrapping_add(1);
                Self::set_zn(state, state.x);
                false
            }
            Operation::Iny => {
                state.y = state.y.wrapping_add(1);
                Self::set_zn(state, state.y);
                false
            }
            Operation::Jmp => {
                state.pc = match info.mode {
                    AddressMode::Absolute => Self::fetch_word(state, bus),
                    AddressMode::Indirect => Self::read_indirect_jump(state, bus),
                    _ => state.pc,
                };
                false
            }
            Operation::Jsr => {
                let low = Self::fetch_byte(state, bus);
                Self::dummy_stack_read(state, bus);
                Self::push_word(state, bus, state.pc);
                let high = Self::fetch_byte(state, bus);
                state.pc = u16::from_le_bytes([low, high]);
                false
            }
            Operation::Lda => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                state.a = value;
                Self::set_zn(state, state.a);
                crossed
            }
            Operation::Ldx => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                state.x = value;
                Self::set_zn(state, state.x);
                crossed
            }
            Operation::Ldy => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                state.y = value;
                Self::set_zn(state, state.y);
                crossed
            }
            Operation::Lsr => {
                if info.mode == AddressMode::Accumulator {
                    state.a = Self::lsr(state, state.a);
                } else {
                    Self::modify_memory(state, bus, info.mode, Self::lsr);
                }
                false
            }
            Operation::Nop => Self::consume_operand(state, bus, info.mode),
            Operation::Ora => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                state.a |= value;
                Self::set_zn(state, state.a);
                crossed
            }
            Operation::Pha => {
                Self::dummy_read(state, bus);
                Self::push(state, bus, state.a);
                false
            }
            Operation::Php => {
                Self::dummy_read(state, bus);
                Self::push_status(state, bus, true);
                false
            }
            Operation::Pla => {
                Self::dummy_read(state, bus);
                Self::dummy_stack_read(state, bus);
                state.a = Self::pop(state, bus);
                Self::set_zn(state, state.a);
                false
            }
            Operation::Plp => {
                Self::dummy_read(state, bus);
                Self::dummy_stack_read(state, bus);
                state.status = (Self::pop(state, bus) & !FLAG_BREAK) | FLAG_UNUSED;
                false
            }
            Operation::Rol => {
                if info.mode == AddressMode::Accumulator {
                    state.a = Self::rol(state, state.a);
                } else {
                    Self::modify_memory(state, bus, info.mode, Self::rol);
                }
                false
            }
            Operation::Ror => {
                if info.mode == AddressMode::Accumulator {
                    state.a = Self::ror(state, state.a);
                } else {
                    Self::modify_memory(state, bus, info.mode, Self::ror);
                }
                false
            }
            Operation::Rti => {
                Self::dummy_read(state, bus);
                Self::dummy_stack_read(state, bus);
                state.status = (Self::pop(state, bus) & !FLAG_BREAK) | FLAG_UNUSED;
                state.pc = Self::pop_word(state, bus);
                false
            }
            Operation::Rts => {
                Self::dummy_read(state, bus);
                Self::dummy_stack_read(state, bus);
                let return_address = Self::pop_word(state, bus);
                Self::dummy_read_at(bus, return_address);
                state.pc = return_address.wrapping_add(1);
                false
            }
            Operation::Sbc => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                Self::sbc(state, value, variant);
                crossed
            }
            Operation::Sec => {
                state.status |= FLAG_CARRY;
                false
            }
            Operation::Sed => {
                state.status |= FLAG_DECIMAL;
                false
            }
            Operation::Sei => {
                state.status |= FLAG_INTERRUPT_DISABLE;
                false
            }
            Operation::Sta => {
                Self::write_operand(state, bus, info.mode, state.a);
                false
            }
            Operation::Stx => {
                Self::write_operand(state, bus, info.mode, state.x);
                false
            }
            Operation::Sty => {
                Self::write_operand(state, bus, info.mode, state.y);
                false
            }
            Operation::Tax => {
                state.x = state.a;
                Self::set_zn(state, state.x);
                false
            }
            Operation::Tay => {
                state.y = state.a;
                Self::set_zn(state, state.y);
                false
            }
            Operation::Tsx => {
                state.x = state.sp;
                Self::set_zn(state, state.x);
                false
            }
            Operation::Txa => {
                state.a = state.x;
                Self::set_zn(state, state.a);
                false
            }
            Operation::Txs => {
                state.sp = state.x;
                false
            }
            Operation::Tya => {
                state.a = state.y;
                Self::set_zn(state, state.a);
                false
            }
            Operation::Slo
            | Operation::Rla
            | Operation::Sre
            | Operation::Rra
            | Operation::Dcp
            | Operation::Isc
            | Operation::Sax
            | Operation::Lax
            | Operation::Atx
            | Operation::Anc
            | Operation::Alr
            | Operation::Arr
            | Operation::Axs
            | Operation::Las
            | Operation::Ahx
            | Operation::Tas
            | Operation::Shy
            | Operation::Shx
            | Operation::Xaa
            | Operation::Kil => Self::execute_unofficial(state, bus, info, variant),
        }
    }

    fn branch_taken(state: &CpuState, operation: Operation) -> bool {
        match operation {
            Operation::Bcc => state.status & FLAG_CARRY == 0,
            Operation::Bcs => state.status & FLAG_CARRY != 0,
            Operation::Beq => state.status & FLAG_ZERO != 0,
            Operation::Bmi => state.status & FLAG_NEGATIVE != 0,
            Operation::Bne => state.status & FLAG_ZERO == 0,
            Operation::Bpl => state.status & FLAG_NEGATIVE == 0,
            Operation::Bvc => state.status & FLAG_OVERFLOW == 0,
            Operation::Bvs => state.status & FLAG_OVERFLOW != 0,
            _ => false,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn execute_unofficial<B: CpuBus>(
        state: &mut CpuState,
        bus: &mut B,
        info: OpcodeInfo,
        variant: CpuVariant,
    ) -> bool {
        let mut page_crossed = false;
        match info.operation {
            Operation::Slo => {
                let value = Self::modify_memory_value(state, bus, info.mode, Self::asl);
                state.a |= value;
                Self::set_zn(state, state.a);
            }
            Operation::Rla => {
                let value = Self::modify_memory_value(state, bus, info.mode, Self::rol);
                state.a &= value;
                Self::set_zn(state, state.a);
            }
            Operation::Sre => {
                let value = Self::modify_memory_value(state, bus, info.mode, Self::lsr);
                state.a ^= value;
                Self::set_zn(state, state.a);
            }
            Operation::Rra => {
                let value = Self::modify_memory_value(state, bus, info.mode, Self::ror);
                Self::adc(state, value, variant);
            }
            Operation::Dcp => {
                let value = Self::modify_memory_value(state, bus, info.mode, |cpu, value| {
                    let result = value.wrapping_sub(1);
                    Self::set_zn(cpu, result);
                    result
                });
                Self::compare(state, state.a, value);
            }
            Operation::Isc => {
                let value = Self::modify_memory_value(state, bus, info.mode, |cpu, value| {
                    let result = value.wrapping_add(1);
                    Self::set_zn(cpu, result);
                    result
                });
                Self::sbc(state, value, variant);
            }
            Operation::Sax => {
                Self::write_operand(state, bus, info.mode, state.a & state.x);
            }
            Operation::Lax => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                page_crossed = crossed;
                let result = if info.mode == AddressMode::Immediate {
                    // The immediate LAX/XAA family is electrically unstable;
                    // the retained NMOS corpus uses the documented test
                    // harness' fixed magic mask.  Keep the contract explicit
                    // instead of silently treating it as ordinary LDA.
                    (state.a | 0xEE) & value
                } else {
                    value
                };
                state.a = result;
                state.x = result;
                Self::set_zn(state, result);
            }
            Operation::Atx => {
                let (value, _) = Self::read_operand(state, bus, info.mode);
                state.a = value;
                state.x = value;
                Self::set_zn(state, value);
            }
            Operation::Anc => {
                let (value, _) = Self::read_operand(state, bus, info.mode);
                state.a &= value;
                Self::set_zn(state, state.a);
                if state.a & FLAG_NEGATIVE != 0 {
                    state.status |= FLAG_CARRY;
                } else {
                    state.status &= !FLAG_CARRY;
                }
            }
            Operation::Alr => {
                let (value, _) = Self::read_operand(state, bus, info.mode);
                state.a &= value;
                state.a = Self::lsr(state, state.a);
            }
            Operation::Arr => {
                let (value, _) = Self::read_operand(state, bus, info.mode);
                Self::arr(state, value, variant);
            }
            Operation::Axs => {
                let (value, _) = Self::read_operand(state, bus, info.mode);
                let result = (state.a & state.x).wrapping_sub(value);
                if (state.a & state.x) >= value {
                    state.status |= FLAG_CARRY;
                } else {
                    state.status &= !FLAG_CARRY;
                }
                state.x = result;
                Self::set_zn(state, state.x);
            }
            Operation::Las => {
                let (value, crossed) = Self::read_operand(state, bus, info.mode);
                page_crossed = crossed;
                let result = value & state.sp;
                state.a = result;
                state.x = result;
                state.sp = result;
                Self::set_zn(state, result);
            }
            Operation::Ahx => {
                let (address, high_mask) =
                    Self::unstable_store_address(state, bus, info.mode, state.a & state.x);
                let value = state.a & state.x & high_mask;
                bus.write_cycle(address, value);
            }
            Operation::Tas => {
                state.sp = state.a & state.x;
                let (address, high_mask) =
                    Self::unstable_store_address(state, bus, info.mode, state.sp);
                let value = state.sp & high_mask;
                bus.write_cycle(address, value);
            }
            Operation::Shy => {
                let (address, high_mask) =
                    Self::unstable_store_address(state, bus, info.mode, state.y);
                let value = state.y & high_mask;
                bus.write_cycle(address, value);
            }
            Operation::Shx => {
                let (address, high_mask) =
                    Self::unstable_store_address(state, bus, info.mode, state.x);
                let value = state.x & high_mask;
                bus.write_cycle(address, value);
            }
            Operation::Xaa => {
                let (value, _) = Self::read_operand(state, bus, info.mode);
                state.a = (state.a | 0xEE) & state.x & value;
                Self::set_zn(state, state.a);
            }
            Operation::Kil => {
                state.halted = true;
            }
            _ => {}
        }
        page_crossed
    }

    fn fetch_byte<B: CpuBus>(state: &mut CpuState, bus: &mut B) -> u8 {
        let value = bus.read_cycle(state.pc);
        state.pc = state.pc.wrapping_add(1);
        value
    }

    fn fetch_word<B: CpuBus>(state: &mut CpuState, bus: &mut B) -> u16 {
        let low = Self::fetch_byte(state, bus);
        let high = Self::fetch_byte(state, bus);
        u16::from_le_bytes([low, high])
    }

    fn operand_address<B: CpuBus>(
        state: &mut CpuState,
        bus: &mut B,
        mode: AddressMode,
        access: AccessKind,
    ) -> (u16, bool) {
        match mode {
            AddressMode::ZeroPage => (u16::from(Self::fetch_byte(state, bus)), false),
            AddressMode::ZeroPageX => {
                let base = Self::fetch_byte(state, bus);
                Self::dummy_read_at(bus, u16::from(base));
                (u16::from(base.wrapping_add(state.x)), false)
            }
            AddressMode::ZeroPageY => {
                let base = Self::fetch_byte(state, bus);
                Self::dummy_read_at(bus, u16::from(base));
                (u16::from(base.wrapping_add(state.y)), false)
            }
            AddressMode::Absolute => (Self::fetch_word(state, bus), false),
            AddressMode::AbsoluteX => {
                let base = Self::fetch_word(state, bus);
                let address = base.wrapping_add(u16::from(state.x));
                if matches!(access, AccessKind::Write | AccessKind::Modify)
                    || (access == AccessKind::Read && Self::page_crossed(base, address))
                {
                    Self::dummy_read_at(bus, Self::indexed_dummy_address(base, address));
                }
                (address, (base ^ address) & 0xFF00 != 0)
            }
            AddressMode::AbsoluteY => {
                let base = Self::fetch_word(state, bus);
                let address = base.wrapping_add(u16::from(state.y));
                if matches!(access, AccessKind::Write | AccessKind::Modify)
                    || (access == AccessKind::Read && Self::page_crossed(base, address))
                {
                    Self::dummy_read_at(bus, Self::indexed_dummy_address(base, address));
                }
                (address, (base ^ address) & 0xFF00 != 0)
            }
            AddressMode::IndexedIndirectX => {
                let base = Self::fetch_byte(state, bus);
                Self::dummy_read_at(bus, u16::from(base));
                let pointer = base.wrapping_add(state.x);
                let low = bus.read_cycle(u16::from(pointer));
                let high = bus.read_cycle(u16::from(pointer.wrapping_add(1)));
                (u16::from_le_bytes([low, high]), false)
            }
            AddressMode::IndirectIndexedY => {
                let pointer = Self::fetch_byte(state, bus);
                let low = bus.read_cycle(u16::from(pointer));
                let high = bus.read_cycle(u16::from(pointer.wrapping_add(1)));
                let base = u16::from_le_bytes([low, high]);
                let address = base.wrapping_add(u16::from(state.y));
                if matches!(access, AccessKind::Write | AccessKind::Modify)
                    || (access == AccessKind::Read && Self::page_crossed(base, address))
                {
                    Self::dummy_read_at(bus, Self::indexed_dummy_address(base, address));
                }
                (address, (base ^ address) & 0xFF00 != 0)
            }
            AddressMode::Immediate
            | AddressMode::Accumulator
            | AddressMode::Implied
            | AddressMode::Relative
            | AddressMode::Indirect => (state.pc, false),
        }
    }

    fn read_operand<B: CpuBus>(state: &mut CpuState, bus: &mut B, mode: AddressMode) -> (u8, bool) {
        if mode == AddressMode::Immediate {
            return (Self::fetch_byte(state, bus), false);
        }
        let (address, crossed) = Self::operand_address(state, bus, mode, AccessKind::Read);
        (bus.read_cycle(address), crossed)
    }

    fn write_operand<B: CpuBus>(state: &mut CpuState, bus: &mut B, mode: AddressMode, value: u8) {
        let (address, _) = Self::operand_address(state, bus, mode, AccessKind::Write);
        bus.write_cycle(address, value);
    }

    fn unstable_store_address<B: CpuBus>(
        state: &mut CpuState,
        bus: &mut B,
        mode: AddressMode,
        register: u8,
    ) -> (u16, u8) {
        let (base, address) = match mode {
            AddressMode::AbsoluteX => {
                let base = Self::fetch_word(state, bus);
                (base, base.wrapping_add(u16::from(state.x)))
            }
            AddressMode::AbsoluteY => {
                let base = Self::fetch_word(state, bus);
                (base, base.wrapping_add(u16::from(state.y)))
            }
            AddressMode::IndirectIndexedY => {
                let pointer = Self::fetch_byte(state, bus);
                let low = bus.read_cycle(u16::from(pointer));
                let high = bus.read_cycle(u16::from(pointer.wrapping_add(1)));
                let base = u16::from_le_bytes([low, high]);
                (base, base.wrapping_add(u16::from(state.y)))
            }
            _ => {
                let (address, _) = Self::operand_address(state, bus, mode, AccessKind::Write);
                (address, address)
            }
        };
        Self::dummy_read_at(bus, Self::indexed_dummy_address(base, address));
        let high_mask = base.to_be_bytes()[0].wrapping_add(1);
        if (base ^ address) & 0xFF00 != 0 {
            let corrupted_high = u16::from(register & high_mask) << 8;
            let corrupted_low = address & 0x00FF;
            (corrupted_low | corrupted_high, high_mask)
        } else {
            (address, high_mask)
        }
    }

    fn consume_operand<B: CpuBus>(state: &mut CpuState, bus: &mut B, mode: AddressMode) -> bool {
        match mode {
            AddressMode::Implied | AddressMode::Accumulator => false,
            AddressMode::Immediate | AddressMode::Relative => {
                let _ = Self::fetch_byte(state, bus);
                false
            }
            _ => {
                let (address, crossed) = Self::operand_address(state, bus, mode, AccessKind::Read);
                let _ = bus.read_cycle(address);
                crossed
            }
        }
    }

    fn modify_memory<B: CpuBus, F: Fn(&mut CpuState, u8) -> u8>(
        state: &mut CpuState,
        bus: &mut B,
        mode: AddressMode,
        modify: F,
    ) {
        let (address, _) = Self::operand_address(state, bus, mode, AccessKind::Modify);
        let old = bus.read_cycle(address);
        bus.write_cycle(address, old);
        let new = modify(state, old);
        bus.write_cycle(address, new);
    }

    fn modify_memory_value<B: CpuBus, F: Fn(&mut CpuState, u8) -> u8>(
        state: &mut CpuState,
        bus: &mut B,
        mode: AddressMode,
        modify: F,
    ) -> u8 {
        let (address, _) = Self::operand_address(state, bus, mode, AccessKind::Modify);
        let old = bus.read_cycle(address);
        bus.write_cycle(address, old);
        let new = modify(state, old);
        bus.write_cycle(address, new);
        new
    }

    fn branch<B: CpuBus>(state: &mut CpuState, bus: &mut B, taken: bool) -> bool {
        let offset = i8::from_ne_bytes([Self::fetch_byte(state, bus)]);
        if !taken {
            return false;
        }
        let old_pc = state.pc;
        let new_pc = state.pc.wrapping_add_signed(i16::from(offset));
        Self::dummy_read_at(bus, old_pc);
        let crossed = Self::page_crossed(old_pc, new_pc);
        if crossed {
            Self::dummy_read_at(bus, Self::indexed_dummy_address(old_pc, new_pc));
        }
        state.pc = new_pc;
        crossed
    }

    fn brk<B: CpuBus>(state: &mut CpuState, bus: &mut B) -> bool {
        let _padding = Self::fetch_byte(state, bus);
        Self::push_word(state, bus, state.pc);
        Self::push_status(state, bus, true);
        state.status |= FLAG_INTERRUPT_DISABLE;
        let vector = if bus.nmi_pending() {
            let _ = bus.consume_nmi();
            0xFFFA
        } else {
            0xFFFE
        };
        state.pc = Self::read_vector(bus, vector);
        false
    }

    fn read_indirect_jump<B: CpuBus>(state: &mut CpuState, bus: &mut B) -> u16 {
        let pointer = Self::fetch_word(state, bus);
        let low = bus.read_cycle(pointer);
        let high_address = (pointer & 0xFF00) | pointer.wrapping_add(1) & 0x00FF;
        let high = bus.read_cycle(high_address);
        u16::from_le_bytes([low, high])
    }

    fn read_vector<B: CpuBus>(bus: &mut B, address: u16) -> u16 {
        let low = bus.read_cycle(address);
        let high = bus.read_cycle(address.wrapping_add(1));
        u16::from_le_bytes([low, high])
    }

    fn push<B: CpuBus>(state: &mut CpuState, bus: &mut B, value: u8) {
        bus.write_cycle(0x0100 | u16::from(state.sp), value);
        state.sp = state.sp.wrapping_sub(1);
    }

    fn push_word<B: CpuBus>(state: &mut CpuState, bus: &mut B, value: u16) {
        let [low, high] = value.to_le_bytes();
        Self::push(state, bus, high);
        Self::push(state, bus, low);
    }

    fn push_status<B: CpuBus>(state: &mut CpuState, bus: &mut B, break_flag: bool) {
        let mut status = state.status | FLAG_UNUSED;
        if break_flag {
            status |= FLAG_BREAK;
        } else {
            status &= !FLAG_BREAK;
        }
        Self::push(state, bus, status);
    }

    fn pop<B: CpuBus>(state: &mut CpuState, bus: &mut B) -> u8 {
        state.sp = state.sp.wrapping_add(1);
        bus.read_cycle(0x0100 | u16::from(state.sp))
    }

    fn pop_word<B: CpuBus>(state: &mut CpuState, bus: &mut B) -> u16 {
        let low = Self::pop(state, bus);
        let high = Self::pop(state, bus);
        u16::from_le_bytes([low, high])
    }

    fn dummy_read<B: CpuBus>(state: &CpuState, bus: &mut B) {
        Self::dummy_read_at(bus, state.pc);
    }

    fn dummy_stack_read<B: CpuBus>(state: &CpuState, bus: &mut B) {
        Self::dummy_read_at(bus, 0x0100 | u16::from(state.sp));
    }

    fn dummy_read_at<B: CpuBus>(bus: &mut B, address: u16) {
        let _ = bus.read_cycle(address);
    }

    fn page_crossed(base: u16, address: u16) -> bool {
        (base ^ address) & 0xFF00 != 0
    }

    fn indexed_dummy_address(base: u16, address: u16) -> u16 {
        (base & 0xFF00) | (address & 0x00FF)
    }

    fn set_zn(state: &mut CpuState, value: u8) {
        if value == 0 {
            state.status |= FLAG_ZERO;
        } else {
            state.status &= !FLAG_ZERO;
        }
        if value & 0x80 != 0 {
            state.status |= FLAG_NEGATIVE;
        } else {
            state.status &= !FLAG_NEGATIVE;
        }
    }

    fn compare(state: &mut CpuState, left: u8, right: u8) {
        let result = left.wrapping_sub(right);
        if left >= right {
            state.status |= FLAG_CARRY;
        } else {
            state.status &= !FLAG_CARRY;
        }
        Self::set_zn(state, result);
    }

    fn adc(state: &mut CpuState, value: u8, variant: CpuVariant) {
        let accumulator = state.a;
        let carry_in = u8::from(state.status & FLAG_CARRY != 0);
        let binary_sum = u16::from(accumulator) + u16::from(value) + u16::from(carry_in);
        // ADC's accumulator receives the low byte of the 9-bit sum.
        let binary_result = binary_sum.to_le_bytes()[0];
        let overflow = (!(accumulator ^ value) & (accumulator ^ binary_result) & 0x80) != 0;

        if variant.decimal_arithmetic() && state.status & FLAG_DECIMAL != 0 {
            // NMOS 6502 decimal ADC.  N/Z/V are sampled from the uncorrected
            // binary path while A/C come from the two BCD correction stages.
            // The nibble operations intentionally retain the original
            // device's behavior for invalid BCD digits.
            state.status &= !(FLAG_NEGATIVE | FLAG_OVERFLOW | FLAG_ZERO | FLAG_CARRY);
            let mut low = (accumulator & 0x0F) + (value & 0x0F) + carry_in;
            if low > 9 {
                low += 6;
            }
            let mut high = (accumulator >> 4) + (value >> 4) + u8::from(low > 0x0F);
            if accumulator.wrapping_add(value).wrapping_add(carry_in) == 0 {
                state.status |= FLAG_ZERO;
            } else if high & 0x08 != 0 {
                state.status |= FLAG_NEGATIVE;
            }
            if (!(accumulator ^ value) & (accumulator ^ high.wrapping_shl(4)) & 0x80) != 0 {
                state.status |= FLAG_OVERFLOW;
            }
            if high > 9 {
                high += 6;
            }
            if high > 15 {
                state.status |= FLAG_CARRY;
            }
            state.a = (high << 4) | (low & 0x0F);
        } else {
            if binary_sum > 0xFF {
                state.status |= FLAG_CARRY;
            } else {
                state.status &= !FLAG_CARRY;
            }
            state.a = binary_result;
            Self::set_zn(state, binary_result);
            if overflow {
                state.status |= FLAG_OVERFLOW;
            } else {
                state.status &= !FLAG_OVERFLOW;
            }
        }
    }

    fn sbc(state: &mut CpuState, value: u8, variant: CpuVariant) {
        let accumulator = state.a;
        let borrow_in = u8::from(state.status & FLAG_CARRY == 0);
        let binary_difference = i16::from(accumulator) - i16::from(value) - i16::from(borrow_in);
        // SBC's accumulator receives the low byte of the signed difference;
        // extracting the byte makes the intended 6502 wrap explicit.
        let binary_result = binary_difference.to_le_bytes()[0];
        let overflow = ((accumulator ^ binary_result) & (accumulator ^ value) & 0x80) != 0;

        if variant.decimal_arithmetic() && state.status & FLAG_DECIMAL != 0 {
            // NMOS 6502 decimal SBC.  As with ADC, N/Z/V are derived from the
            // binary pre-correction result; C reports the binary no-borrow
            // result and A receives the corrected BCD value.
            state.status &= !(FLAG_NEGATIVE | FLAG_OVERFLOW | FLAG_ZERO | FLAG_CARRY);
            let difference = u16::from(accumulator)
                .wrapping_sub(u16::from(value))
                .wrapping_sub(u16::from(borrow_in));
            let low_raw = (accumulator & 0x0F)
                .wrapping_sub(value & 0x0F)
                .wrapping_sub(borrow_in);
            let low_negative = low_raw & 0x80 != 0;
            let low = if low_negative {
                low_raw.wrapping_sub(6)
            } else {
                low_raw
            };
            let mut high = (accumulator >> 4)
                .wrapping_sub(value >> 4)
                .wrapping_sub(u8::from(low & 0x80 != 0));
            let difference_byte = difference.to_le_bytes()[0];
            if difference_byte == 0 {
                state.status |= FLAG_ZERO;
            } else if difference & 0x80 != 0 {
                state.status |= FLAG_NEGATIVE;
            }
            if ((accumulator ^ value) & (accumulator ^ difference_byte) & 0x80) != 0 {
                state.status |= FLAG_OVERFLOW;
            }
            if difference & 0xFF00 == 0 {
                state.status |= FLAG_CARRY;
            }
            if high & 0x80 != 0 {
                high = high.wrapping_sub(6);
            }
            state.a = (high << 4) | (low & 0x0F);
        } else {
            if binary_difference >= 0 {
                state.status |= FLAG_CARRY;
            } else {
                state.status &= !FLAG_CARRY;
            }
            state.a = binary_result;
            Self::set_zn(state, binary_result);
        }

        if overflow {
            state.status |= FLAG_OVERFLOW;
        } else {
            state.status &= !FLAG_OVERFLOW;
        }
    }

    fn arr(state: &mut CpuState, value: u8, variant: CpuVariant) {
        let and_result = state.a & value;

        if variant.decimal_arithmetic() && state.status & FLAG_DECIMAL != 0 {
            let old_carry = state.status & FLAG_CARRY != 0;
            state.status &= !(FLAG_NEGATIVE | FLAG_OVERFLOW | FLAG_ZERO | FLAG_CARRY);
            let mut result = (and_result >> 1) | if old_carry { 0x80 } else { 0 };
            Self::set_zn(state, result);
            if (result ^ and_result) & 0x40 != 0 {
                state.status |= FLAG_OVERFLOW;
            }
            if and_result & 0x0F >= 5 {
                result = ((result.wrapping_add(6)) & 0x0F) | (result & 0xF0);
            }
            if and_result & 0xF0 >= 0x50 {
                result = result.wrapping_add(0x60);
                state.status |= FLAG_CARRY;
            }
            state.a = result;
        } else {
            let old_carry = state.status & FLAG_CARRY != 0;
            state.status &= !(FLAG_NEGATIVE | FLAG_OVERFLOW | FLAG_ZERO | FLAG_CARRY);
            let result = (and_result >> 1) | if old_carry { 0x80 } else { 0 };
            state.a = result;
            Self::set_zn(state, result);
            if result & 0x40 != 0 {
                state.status |= FLAG_OVERFLOW | FLAG_CARRY;
            }
            if result & 0x20 != 0 {
                state.status ^= FLAG_OVERFLOW;
            }
        }
    }

    fn asl(state: &mut CpuState, value: u8) -> u8 {
        if value & 0x80 != 0 {
            state.status |= FLAG_CARRY;
        } else {
            state.status &= !FLAG_CARRY;
        }
        let result = value << 1;
        Self::set_zn(state, result);
        result
    }

    fn lsr(state: &mut CpuState, value: u8) -> u8 {
        if value & 0x01 != 0 {
            state.status |= FLAG_CARRY;
        } else {
            state.status &= !FLAG_CARRY;
        }
        let result = value >> 1;
        Self::set_zn(state, result);
        result
    }

    fn rol(state: &mut CpuState, value: u8) -> u8 {
        let old_carry = state.status & FLAG_CARRY != 0;
        if value & 0x80 != 0 {
            state.status |= FLAG_CARRY;
        } else {
            state.status &= !FLAG_CARRY;
        }
        let result = (value << 1) | u8::from(old_carry);
        Self::set_zn(state, result);
        result
    }

    fn ror(state: &mut CpuState, value: u8) -> u8 {
        let old_carry = state.status & FLAG_CARRY != 0;
        if value & 0x01 != 0 {
            state.status |= FLAG_CARRY;
        } else {
            state.status &= !FLAG_CARRY;
        }
        let result = (value >> 1) | if old_carry { 0x80 } else { 0 };
        Self::set_zn(state, result);
        result
    }
}

#[cfg(all(test, feature = "jit"))]
mod jit_tests {
    use super::{decode_opcode, Cpu, CpuBus, CpuState, CpuVariant, FLAG_CARRY};
    use crate::execution::{jit_stats, reset_jit_stats, ExecutionEngine};

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct DifferentialBus {
        memory: Box<[u8]>,
        bus_cycles: u16,
        idle_cycles: u16,
        accesses: Vec<(bool, u16, u8)>,
    }

    impl DifferentialBus {
        fn new(seed: u8, opcode: u8) -> Self {
            let mut memory = vec![0; 0x1_0000].into_boxed_slice();
            for (index, value) in memory.iter_mut().enumerate() {
                let low = index.to_le_bytes()[0];
                *value = low.wrapping_mul(37).wrapping_add(seed);
            }
            memory[0x8000] = opcode;
            memory[0x8001] = seed.wrapping_mul(17);
            memory[0x8002] = seed.wrapping_mul(29).wrapping_add(0x40);
            Self {
                memory,
                bus_cycles: 0,
                idle_cycles: 0,
                accesses: Vec::new(),
            }
        }
    }

    impl CpuBus for DifferentialBus {
        fn read(&mut self, address: u16) -> u8 {
            self.memory[usize::from(address)]
        }

        fn write(&mut self, address: u16, value: u8) {
            self.memory[usize::from(address)] = value;
        }

        fn tick(&mut self, cycles: u16) {
            self.idle_cycles = self.idle_cycles.saturating_add(cycles);
        }

        fn read_cycle(&mut self, address: u16) -> u8 {
            self.bus_cycles = self.bus_cycles.saturating_add(1);
            let value = self.read(address);
            self.accesses.push((false, address, value));
            value
        }

        fn write_cycle(&mut self, address: u16, value: u8) {
            self.bus_cycles = self.bus_cycles.saturating_add(1);
            self.write(address, value);
            self.accesses.push((true, address, value));
        }

        fn bus_cycle_count(&self) -> u16 {
            self.bus_cycles
        }
    }

    #[test]
    fn jit_matches_interpreter_for_every_opcode_and_varied_state() {
        reset_jit_stats();
        for opcode in u8::MIN..=u8::MAX {
            for seed in [0_u8, 1, 0x3F, 0x80, 0xFF] {
                let mut expected_state = CpuState {
                    pc: 0x8000,
                    sp: seed.wrapping_mul(3),
                    a: seed.wrapping_mul(5).wrapping_add(opcode),
                    x: seed.wrapping_mul(7).wrapping_sub(opcode),
                    y: seed.wrapping_mul(11) ^ opcode,
                    status: seed | 0x20,
                    cycles: u64::from(seed),
                    instructions: u64::from(opcode),
                    current_opcode: 0,
                    halted: false,
                };
                let mut actual_state = expected_state;
                let mut expected_bus = DifferentialBus::new(seed, opcode);
                let mut actual_bus = expected_bus.clone();

                let expected_step = Cpu::step(&mut expected_state, &mut expected_bus);
                let actual_step =
                    Cpu::step_with_engine(&mut actual_state, &mut actual_bus, ExecutionEngine::Jit);

                assert_eq!(
                    actual_step, expected_step,
                    "opcode={opcode:02X} seed={seed:02X}"
                );
                assert_eq!(
                    actual_state, expected_state,
                    "opcode={opcode:02X} seed={seed:02X}"
                );
                assert_eq!(
                    actual_bus, expected_bus,
                    "opcode={opcode:02X} seed={seed:02X}"
                );
            }
        }

        let stats = jit_stats();
        assert!(stats.compiled_functions > 0);
        assert!(stats.executions > 0);
        assert!(stats.fallbacks > 0);
        assert_eq!(stats.backend_failures, 0);
    }

    #[test]
    fn jit_adc_and_sbc_match_every_binary_byte_pair() {
        let adc = crate::jit::prepare(0x69, decode_opcode(0x69)).expect("ADC compiles");
        let sbc = crate::jit::prepare(0xE9, decode_opcode(0xE9)).expect("SBC compiles");

        for accumulator in u8::MIN..=u8::MAX {
            for operand in u8::MIN..=u8::MAX {
                for carry in [false, true] {
                    for status_seed in [0x20_u8, 0xFC] {
                        let status = if carry {
                            status_seed | FLAG_CARRY
                        } else {
                            status_seed & !FLAG_CARRY
                        };
                        let initial = CpuState {
                            a: accumulator,
                            status,
                            ..CpuState::power_on()
                        };

                        let mut expected_adc = initial;
                        Cpu::adc(&mut expected_adc, operand, CpuVariant::Ricoh2a03);
                        let mut actual_adc = initial;
                        crate::jit::apply(adc, &mut actual_adc, operand);
                        assert_eq!(
                            actual_adc, expected_adc,
                            "ADC A={accumulator:02X} operand={operand:02X} status={status:02X}"
                        );

                        let mut expected_sbc = initial;
                        Cpu::sbc(&mut expected_sbc, operand, CpuVariant::Ricoh2a03);
                        let mut actual_sbc = initial;
                        crate::jit::apply(sbc, &mut actual_sbc, operand);
                        assert_eq!(
                            actual_sbc, expected_sbc,
                            "SBC A={accumulator:02X} operand={operand:02X} status={status:02X}"
                        );
                    }
                }
            }
        }
    }
}
