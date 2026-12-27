//! Shared 6502 recursive-descent decoder for PRG images.
//!
//! This is the single source of truth for the decode that every static analysis
//! in this crate runs on: the opcode table, the `PrgImage` mapping (NROM,
//! mapper 40, MMC1, MMC3), the recursive-descent descent itself, the
//! intraprocedural CFG and call graph, inline-vector-table dispatcher discovery,
//! and the RAM-mirror alias.
//!
//! It was extracted from `write_surface.rs` verbatim. `write_surface.rs` is the
//! production write-surface analysis and still owns every judgement it makes;
//! what moved here is only the machinery that decides *which instructions are
//! reachable*, because three analyses had grown independent copies of it
//! (`write_surface`, the `valuerange` pass, and the `dispatch_bound` pass) and a
//! decoder that drifts between copies silently changes what each analysis can
//! see. Non-obvious properties of this decode - the IRQ vector being a per-ROM
//! root, decoder roots not being predecessor edges, and under-decoding being
//! silent - are documented at their sites and must not be re-litigated per copy.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

/// 6502 addressing modes, limited to what the decoder needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Implied: no operand.
    Imp,
    /// Accumulator.
    Acc,
    /// Immediate, `#$nn`.
    Imm,
    /// Zero page, `$nn`.
    Zp,
    /// Zero page indexed by X, `$nn,x`.
    ZpX,
    /// Zero page indexed by Y, `$nn,y`.
    ZpY,
    /// Absolute, `$nnnn`.
    Abs,
    /// Absolute indexed by X, `$nnnn,x`.
    AbX,
    /// Absolute indexed by Y, `$nnnn,y`.
    AbY,
    /// Indirect, `($nnnn)`.
    Ind,
    /// Indexed indirect, `($nn,x)`.
    IzX,
    /// Indirect indexed, `($nn),y`.
    IzY,
    /// Relative branch displacement.
    Rel,
}

impl Mode {
    /// Total instruction length in bytes, opcode included.
    pub const fn length(self) -> u16 {
        match self {
            Mode::Imp | Mode::Acc => 1,
            Mode::Abs | Mode::AbX | Mode::AbY | Mode::Ind => 3,
            _ => 2,
        }
    }
}

/// One decoded instruction.
#[derive(Debug, Clone, Copy)]
pub struct Insn {
    /// Raw opcode byte.
    pub opcode: u8,
    /// Uppercase mnemonic, e.g. `"LDA"`.
    pub mnemonic: &'static str,
    /// Addressing mode.
    pub mode: Mode,
    /// Operand value, zero-extended for one-byte operands.
    pub operand: u16,
}

/// Where a decoded region of PRG begins.
#[derive(Debug, Clone, Copy)]
pub struct EntryPoint {
    /// CPU address of the entry.
    pub address: u16,
    /// Why it is an entry, recorded in the report.
    pub reason: &'static str,
}

/// Resolve a relative branch target without a wrapping cast.
pub fn branch_target(pc: u16, operand: u16) -> u16 {
    // The operand is a signed 8-bit displacement; sign-extend it into u16 and
    // let wrapping addition do the rest, which avoids a lossy cast entirely.
    let displacement = operand & 0x00FF;
    let extended = if displacement & 0x80 == 0 {
        displacement
    } else {
        displacement | 0xFF00
    };
    pc.wrapping_add(2).wrapping_add(extended)
}

#[allow(
    clippy::too_many_lines,
    reason = "a 6502 opcode table is data, not branching logic"
)]
/// The 6502 opcode table this decoder models, opcode to mnemonic and mode.
pub fn decode_table() -> BTreeMap<u8, (&'static str, Mode)> {
    use Mode::{AbX, AbY, Abs, Acc, Imm, Imp, Ind, IzX, IzY, Rel, Zp, ZpX, ZpY};
    let rows: &[(u8, &'static str, Mode)] = &[
        (0x00, "BRK", Imp),
        (0x01, "ORA", IzX),
        (0x05, "ORA", Zp),
        (0x06, "ASL", Zp),
        (0x08, "PHP", Imp),
        (0x09, "ORA", Imm),
        (0x0A, "ASL", Acc),
        (0x0D, "ORA", Abs),
        (0x0E, "ASL", Abs),
        (0x10, "BPL", Rel),
        (0x11, "ORA", IzY),
        (0x15, "ORA", ZpX),
        (0x16, "ASL", ZpX),
        (0x18, "CLC", Imp),
        (0x19, "ORA", AbY),
        (0x1D, "ORA", AbX),
        (0x1E, "ASL", AbX),
        (0x20, "JSR", Abs),
        (0x21, "AND", IzX),
        (0x24, "BIT", Zp),
        (0x25, "AND", Zp),
        (0x26, "ROL", Zp),
        (0x28, "PLP", Imp),
        (0x29, "AND", Imm),
        (0x2A, "ROL", Acc),
        (0x2C, "BIT", Abs),
        (0x2D, "AND", Abs),
        (0x2E, "ROL", Abs),
        (0x30, "BMI", Rel),
        (0x31, "AND", IzY),
        (0x35, "AND", ZpX),
        (0x36, "ROL", ZpX),
        (0x38, "SEC", Imp),
        (0x39, "AND", AbY),
        (0x3D, "AND", AbX),
        (0x3E, "ROL", AbX),
        (0x40, "RTI", Imp),
        (0x41, "EOR", IzX),
        (0x45, "EOR", Zp),
        (0x46, "LSR", Zp),
        (0x48, "PHA", Imp),
        (0x49, "EOR", Imm),
        (0x4A, "LSR", Acc),
        (0x4C, "JMP", Abs),
        (0x4D, "EOR", Abs),
        (0x4E, "LSR", Abs),
        (0x50, "BVC", Rel),
        (0x51, "EOR", IzY),
        (0x55, "EOR", ZpX),
        (0x56, "LSR", ZpX),
        (0x58, "CLI", Imp),
        (0x59, "EOR", AbY),
        (0x5D, "EOR", AbX),
        (0x5E, "LSR", AbX),
        (0x60, "RTS", Imp),
        (0x61, "ADC", IzX),
        (0x65, "ADC", Zp),
        (0x66, "ROR", Zp),
        (0x68, "PLA", Imp),
        (0x69, "ADC", Imm),
        (0x6A, "ROR", Acc),
        (0x6C, "JMP", Ind),
        (0x6D, "ADC", Abs),
        (0x6E, "ROR", Abs),
        (0x70, "BVS", Rel),
        (0x71, "ADC", IzY),
        (0x75, "ADC", ZpX),
        (0x76, "ROR", ZpX),
        (0x78, "SEI", Imp),
        (0x79, "ADC", AbY),
        (0x7D, "ADC", AbX),
        (0x7E, "ROR", AbX),
        (0x81, "STA", IzX),
        (0x84, "STY", Zp),
        (0x85, "STA", Zp),
        (0x86, "STX", Zp),
        (0x88, "DEY", Imp),
        (0x8A, "TXA", Imp),
        (0x8C, "STY", Abs),
        (0x8D, "STA", Abs),
        (0x8E, "STX", Abs),
        (0x90, "BCC", Rel),
        (0x91, "STA", IzY),
        (0x94, "STY", ZpX),
        (0x95, "STA", ZpX),
        (0x96, "STX", ZpY),
        (0x98, "TYA", Imp),
        (0x99, "STA", AbY),
        (0x9A, "TXS", Imp),
        (0x9D, "STA", AbX),
        (0xA0, "LDY", Imm),
        (0xA1, "LDA", IzX),
        (0xA2, "LDX", Imm),
        (0xA4, "LDY", Zp),
        (0xA5, "LDA", Zp),
        (0xA6, "LDX", Zp),
        (0xA8, "TAY", Imp),
        (0xA9, "LDA", Imm),
        (0xAA, "TAX", Imp),
        (0xAC, "LDY", Abs),
        (0xAD, "LDA", Abs),
        (0xAE, "LDX", Abs),
        (0xB0, "BCS", Rel),
        (0xB1, "LDA", IzY),
        (0xB4, "LDY", ZpX),
        (0xB5, "LDA", ZpX),
        (0xB6, "LDX", ZpY),
        (0xB8, "CLV", Imp),
        (0xB9, "LDA", AbY),
        (0xBA, "TSX", Imp),
        (0xBC, "LDY", AbX),
        (0xBD, "LDA", AbX),
        (0xBE, "LDX", AbY),
        (0xC0, "CPY", Imm),
        (0xC1, "CMP", IzX),
        (0xC4, "CPY", Zp),
        (0xC5, "CMP", Zp),
        (0xC6, "DEC", Zp),
        (0xC8, "INY", Imp),
        (0xC9, "CMP", Imm),
        (0xCA, "DEX", Imp),
        (0xCC, "CPY", Abs),
        (0xCD, "CMP", Abs),
        (0xCE, "DEC", Abs),
        (0xD0, "BNE", Rel),
        (0xD1, "CMP", IzY),
        (0xD5, "CMP", ZpX),
        (0xD6, "DEC", ZpX),
        (0xD8, "CLD", Imp),
        (0xD9, "CMP", AbY),
        (0xDD, "CMP", AbX),
        (0xDE, "DEC", AbX),
        (0xE0, "CPX", Imm),
        (0xE1, "SBC", IzX),
        (0xE4, "CPX", Zp),
        (0xE5, "SBC", Zp),
        (0xE6, "INC", Zp),
        (0xE8, "INX", Imp),
        (0xE9, "SBC", Imm),
        (0xEA, "NOP", Imp),
        (0xEC, "CPX", Abs),
        (0xED, "SBC", Abs),
        (0xEE, "INC", Abs),
        (0xF0, "BEQ", Rel),
        (0xF1, "SBC", IzY),
        (0xF5, "SBC", ZpX),
        (0xF6, "INC", ZpX),
        (0xF8, "SED", Imp),
        (0xF9, "SBC", AbY),
        (0xFD, "SBC", AbX),
        (0xFE, "INC", AbX),
    ];
    rows.iter()
        .map(|(opcode, mnemonic, mode)| (*opcode, (*mnemonic, *mode)))
        .collect()
}

/// A 32 KiB NROM PRG image mapped at `$8000`.
pub struct PrgImage<'a> {
    bytes: &'a [u8],
    layout: PrgLayout,
}

/// How a cartridge maps its PRG into the CPU address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum PrgLayout {
    /// NROM: 16 or 32 KiB at `$8000`, the 16 KiB case mirrored.
    Nrom,
    /// FDS including the BIOS: a flat 40 KiB covering `$6000-$FFFF`.
    ///
    /// [`PrgLayout::Fds`] deliberately stops at `$DFFF`, so every FDS analysis
    /// built on it is blind to the BIOS - including its stores, its dispatches
    /// and the real CPU vectors at `$FFFA`. That is fine when the question is
    /// about the disk's own program and wrong when it is about what the machine
    /// can do, so this layout exists for the latter.
    FdsWithBios,
    /// Mapper 40, the SMB2j cartridge conversion: 8 KiB banks, with `$6000`,
    /// `$8000`, `$A000` and `$E000` fixed to banks 6, 4, 5 and 7, and
    /// `$C000-$DFFF` switched by writes to `$E000-$FFFF`.
    ///
    /// Note `$6000-$7FFF` is cartridge ROM here, not RAM, so code below
    /// `$8000` is real and must be decoded.
    Mapper40 {
        /// Which 8 KiB bank is currently visible at `$C000-$DFFF`.
        bank: u8,
    },
    /// Mapper 4 (MMC3): four 8 KiB slots. The last bank is always at
    /// `$E000`; `$A000` always shows register 7; register 6 and the
    /// second-to-last bank fill `$8000` and `$C000`, swapped by the PRG mode
    /// bit. Which registers are live depends on execution history, so a scan
    /// analyses one configuration at a time.
    ///
    /// `$6000-$7FFF` is work RAM on MMC3 boards, never ROM, so the code floor
    /// stays at `$8000`.
    Mmc3 {
        /// PRG mode bit (`$8000` bit 6): when set, `$8000` holds the
        /// second-to-last bank and `$C000` holds register 6.
        prg_mode: bool,
        /// Bank register 6.
        r6: u8,
        /// Bank register 7.
        r7: u8,
    },
    /// Mapper 1 (MMC1): the PRG mode bits select either a 32 KiB pair or one
    /// 16 KiB switchable window. The low two control bits (mirroring) do not
    /// affect CPU PRG mapping and are intentionally omitted here.
    Mmc1 {
        /// MMC1 control register, including the PRG mode bits.
        control: u8,
        /// MMC1 PRG bank register value.
        bank: u8,
    },
    /// Famicom Disk System program RAM: a flat 32 KiB image mapped at
    /// `$6000-$DFFF`. Unlike every cartridge layout the program here lives in
    /// writable RAM (the BIOS loads it from disk), so the whole `$6000-$DFFF`
    /// window is code/data and the code floor is `$6000`. `$E000-$FFFF` is the
    /// BIOS ROM and is not part of this image; the game's own NMI/reset/IRQ
    /// entry points are RAM pointers at `$DFF6-$DFFF` and are supplied to the
    /// decoder as entry points rather than read from `$FFFA`.
    Fds,
}

impl<'a> PrgImage<'a> {
    /// Wrap an NROM PRG image.
    ///
    /// NROM-256 supplies 32 KiB at `$8000`; NROM-128 supplies 16 KiB mirrored
    /// into both halves, so the vectors at `$FFFA` are read through the mirror.
    ///
    /// # Errors
    /// Returns an error when the slice is neither 16 KiB nor 32 KiB.
    pub fn new(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() != 0x8000 && bytes.len() != 0x4000 {
            return Err(format!(
                "expected a 16 KiB or 32 KiB NROM PRG image, got {} bytes",
                bytes.len()
            ));
        }
        Ok(Self {
            bytes,
            layout: PrgLayout::Nrom,
        })
    }

    /// Wrap a mapper 40 PRG image with one bank selected at `$C000-$DFFF`.
    ///
    /// The bank register is written at `$E000-$FFFF`, so which bank is live
    /// depends on execution history. The scan therefore analyses each bank in
    /// turn rather than guessing one.
    ///
    /// # Errors
    /// Returns an error unless the image contains exactly the eight 8 KiB banks
    /// required by the supported mapper 40 board.
    pub fn new_mapper40(bytes: &'a [u8], bank: u8) -> Result<Self, String> {
        if bytes.len() != 8 * 0x2000 {
            return Err(format!(
                "expected exactly eight 8 KiB PRG banks for mapper 40, got {} bytes",
                bytes.len()
            ));
        }
        Ok(Self {
            bytes,
            layout: PrgLayout::Mapper40 { bank: bank & 0x07 },
        })
    }

    /// Wrap an MMC3 PRG image with one bank configuration selected.
    ///
    /// # Errors
    /// Returns an error unless the image is a whole number of 8 KiB banks
    /// with at least the two fixed ones, and no more than the 64 the
    /// six-bit bank registers can address.
    pub fn new_mmc3(bytes: &'a [u8], prg_mode: bool, r6: u8, r7: u8) -> Result<Self, String> {
        if bytes.len() % 0x2000 != 0 || bytes.len() < 0x4000 || bytes.len() > 64 * 0x2000 {
            return Err(format!(
                "expected 2 to 64 whole 8 KiB PRG banks for MMC3, got {} bytes",
                bytes.len()
            ));
        }
        Ok(Self {
            bytes,
            layout: PrgLayout::Mmc3 {
                prg_mode,
                r6: r6 & 0x3F,
                r7: r7 & 0x3F,
            },
        })
    }

    /// Wrap one explicit MMC1 PRG configuration.
    ///
    /// The MMC1 serial register can select either 32 KiB pairs (control PRG
    /// mode 0/1) or a 16 KiB fixed/switchable arrangement (mode 2/3). The
    /// caller scans the configurations that are relevant to its mapper-aware
    /// question; keeping the configuration in the image prevents a flat PRG
    /// decode from merging routines that share a CPU address across banks.
    ///
    /// # Errors
    /// Returns an error unless the image contains at least two whole 16 KiB
    /// PRG banks, as required by MMC1.
    pub fn new_mmc1(bytes: &'a [u8], control: u8, bank: u8) -> Result<Self, String> {
        if bytes.len() % 0x4000 != 0 || bytes.len() < 0x8000 {
            return Err(format!(
                "expected at least two whole 16 KiB PRG banks for MMC1, got {} bytes",
                bytes.len()
            ));
        }
        Ok(Self {
            bytes,
            layout: PrgLayout::Mmc1 { control, bank },
        })
    }

    /// Build an FDS program image: a flat 32 KiB dump of `$6000-$DFFF`.
    ///
    /// # Errors
    /// Returns an error when `bytes` is not exactly 32 KiB.
    pub fn new_fds(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() != 0x8000 {
            return Err(format!(
                "FDS program image must be 32 KiB ($6000-$DFFF), got {} bytes",
                bytes.len()
            ));
        }
        Ok(Self {
            bytes,
            layout: PrgLayout::Fds,
        })
    }

    /// An FDS image including the BIOS: `$6000-$FFFF`, 40 KiB.
    ///
    /// The caller supplies the mapped window as the CPU sees it once the disk
    /// has loaded, so the BIOS occupies `$E000-$FFFF` and the real vectors at
    /// `$FFFA-$FFFF` are in range.
    ///
    /// # Errors
    /// Returns an error unless exactly 40 KiB is supplied.
    pub fn new_fds_with_bios(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() != 0xA000 {
            return Err(format!(
                "FDS+BIOS image must be 40 KiB ($6000-$FFFF), got {} bytes",
                bytes.len()
            ));
        }
        Ok(Self {
            bytes,
            layout: PrgLayout::FdsWithBios,
        })
    }

    /// The layout this image was built with.
    #[must_use]
    pub const fn layout(&self) -> PrgLayout {
        self.layout
    }

    /// Read one PRG byte, or `None` when the address is not in the cartridge
    /// window. Wrapping a CPU address below `$8000` back into PRG would
    /// fabricate operands and decoder roots out of RAM addresses.
    pub fn read(&self, address: u16) -> Option<u8> {
        let index = self.physical_offset(address)?;
        self.bytes.get(index).copied()
    }

    /// Where a CPU address lands in the PRG image, or `None` when the address is
    /// not in the cartridge window.
    ///
    /// Banked layouts map several CPU addresses onto one physical byte and one
    /// CPU address onto several physical bytes depending on the selected bank,
    /// so a finding is only identified by this offset. Reporting a bank scan
    /// keyed on the CPU address alone silently merges distinct routines that
    /// happen to share an address across banks.
    pub fn physical_offset(&self, address: u16) -> Option<usize> {
        match self.layout {
            PrgLayout::Nrom => {
                if address < 0x8000 {
                    return None;
                }
                let offset = usize::from(address - 0x8000);
                (!self.bytes.is_empty()).then(|| offset % self.bytes.len())
            }
            // FDS: flat 32 KiB at $6000-$DFFF; $E000-$FFFF is BIOS, not here.
            PrgLayout::Fds => (0x6000..=0xDFFF)
                .contains(&address)
                .then(|| usize::from(address - 0x6000)),
            // FDS including the BIOS: flat 40 KiB, $6000-$FFFF.
            PrgLayout::FdsWithBios => (0x6000..=0xFFFF)
                .contains(&address)
                .then(|| usize::from(address - 0x6000)),
            // Mirrors `mapper40_prg_index` in `nes-cartridge`, which is the
            // authority for this layout.
            PrgLayout::Mapper40 { bank } => {
                let (bank, offset) = match address {
                    0x6000..=0x7FFF => (6, address - 0x6000),
                    0x8000..=0x9FFF => (4, address - 0x8000),
                    0xA000..=0xBFFF => (5, address - 0xA000),
                    0xC000..=0xDFFF => (bank & 0x07, address - 0xC000),
                    0xE000..=0xFFFF => (7, address - 0xE000),
                    _ => return None,
                };
                Some(usize::from(bank) * 0x2000 + usize::from(offset))
            }
            // Mirrors `mmc3_prg_index` in `nes-cartridge`, the authority for
            // this layout.
            PrgLayout::Mmc3 { prg_mode, r6, r7 } => {
                if address < 0x8000 {
                    return None;
                }
                let bank_count = self.bytes.len() / 0x2000;
                let second_last = bank_count.saturating_sub(2);
                let last = bank_count.saturating_sub(1);
                let slot = usize::from((address - 0x8000) / 0x2000);
                let bank = match (prg_mode, slot) {
                    (false, 0) | (true, 2) => usize::from(r6) % bank_count,
                    (_, 1) => usize::from(r7) % bank_count,
                    (true, 0) | (false, 2) => second_last,
                    _ => last,
                };
                Some(bank * 0x2000 + usize::from(address & 0x1FFF))
            }
            // Mirrors `mmc1_prg_index` in `nes-cartridge`, the authority for
            // the runtime mapper. Keeping the same mode arithmetic here is
            // what makes physical-offset findings bank-aware.
            PrgLayout::Mmc1 {
                control,
                bank: prg_bank,
            } => {
                if address < 0x8000 {
                    return None;
                }
                let bank_count = self.bytes.len() / 0x4000;
                let mode = (control >> 2) & 0x03;
                let physical = if mode <= 1 {
                    let bank_count_32k = (bank_count / 2).max(1);
                    let bank = (usize::from(prg_bank & 0x0E) / 2) % bank_count_32k;
                    bank * 0x8000 + usize::from(address & 0x7FFF)
                } else {
                    let bank = if mode == 2 {
                        if address < 0xC000 {
                            0
                        } else {
                            usize::from(prg_bank) % bank_count
                        }
                    } else if address < 0xC000 {
                        usize::from(prg_bank) % bank_count
                    } else {
                        bank_count - 1
                    };
                    bank * 0x4000 + usize::from(address & 0x3FFF)
                };
                Some(physical)
            }
        }
    }

    /// The lowest CPU address this layout maps to cartridge ROM.
    pub const fn code_floor(&self) -> u16 {
        match self.layout {
            PrgLayout::Nrom | PrgLayout::Mmc3 { .. } | PrgLayout::Mmc1 { .. } => 0x8000,
            PrgLayout::Mapper40 { .. } | PrgLayout::Fds | PrgLayout::FdsWithBios => 0x6000,
        }
    }

    /// Read a little-endian word, refusing a read that would cross `$FFFF`.
    pub fn read_u16(&self, address: u16) -> Option<u16> {
        if address == 0xFFFF {
            return None;
        }
        let low = self.read(address)?;
        let high = self.read(address.wrapping_add(1))?;
        Some(u16::from(low) | (u16::from(high) << 8))
    }

    /// Read the pointer for `jmp (abs)` the way NMOS 6502 hardware does.
    ///
    /// The high byte comes from the *same page* as the low byte, so
    /// `jmp ($10FF)` fetches from `$10FF` and `$1000`, not `$1100`. Using a
    /// plain little-endian read here would root the decoder at an address the
    /// hardware never jumps to, decoding data as code.
    pub fn read_u16_jmp_indirect(&self, address: u16) -> Option<u16> {
        let high_address = (address & 0xFF00) | (address.wrapping_add(1) & 0x00FF);
        let low = self.read(address)?;
        let high = self.read(high_address)?;
        Some(u16::from(low) | (u16::from(high) << 8))
    }

    /// The NMI, RESET and IRQ vectors.
    #[must_use]
    pub fn vectors(&self) -> [u16; 3] {
        [
            self.read_u16(0xFFFA).unwrap_or(0),
            self.read_u16(0xFFFC).unwrap_or(0),
            self.read_u16(0xFFFE).unwrap_or(0),
        ]
    }
}

/// One decode of a PRG image: the instructions reached, the byte-level indexes
/// over them, and the control-flow and call graphs built from them.
pub struct Decoded {
    /// Every decoded instruction, keyed by its CPU address.
    pub insns: BTreeMap<u16, Insn>,
    /// Every byte covered by a decoded instruction.
    pub code_bytes: BTreeSet<u16>,
    /// Every PRG address the program itself names as an operand base. A table
    /// cannot extend past the next one of these, because that address is a
    /// different object the ROM refers to by name.
    pub referenced_bases: BTreeSet<u16>,
    /// Bytes inside a decoded instruction but not its first byte. A vector
    /// pointing at one of these is not a routine entry.
    pub mid_instruction_bytes: BTreeSet<u16>,
    /// Descents ended by an opcode the table does not model.
    pub undecodable_stops: usize,
    /// Where each such descent ended, and on what byte.
    pub undecodable_sites: Vec<(u16, u8)>,
    /// Addresses the decoder was rooted at: vectors, dispatch-table targets and
    /// any caller-supplied entry. These are ways into the program that are *not*
    /// predecessor edges, so an analysis that reasons about "the only way to
    /// reach this instruction" must consult them as well.
    pub roots: BTreeSet<u16>,
    /// Intraprocedural successors of each instruction.
    pub successors: BTreeMap<u16, Vec<u16>>,
    /// Intraprocedural predecessors of each instruction.
    pub predecessors: BTreeMap<u16, BTreeSet<u16>>,
    /// Call sites per routine entry: entry address to the `JSR` addresses.
    pub callers: BTreeMap<u16, BTreeSet<u16>>,
    /// Call target per call site: `JSR` address to the routine entry.
    pub calls: BTreeMap<u16, u16>,
}

/// Render one decoded instruction as `$PPPP  mnemonic operand`.
pub fn render(pc: u16, insn: Insn) -> String {
    let mnemonic = insn.mnemonic.to_lowercase();
    let operand = match insn.mode {
        Mode::Imp => String::new(),
        Mode::Acc => "a".to_string(),
        Mode::Imm => format!("#${:02X}", insn.operand),
        Mode::Zp => format!("${:02X}", insn.operand),
        Mode::ZpX => format!("${:02X},x", insn.operand),
        Mode::ZpY => format!("${:02X},y", insn.operand),
        Mode::Abs => format!("${:04X}", insn.operand),
        Mode::AbX => format!("${:04X},x", insn.operand),
        Mode::AbY => format!("${:04X},y", insn.operand),
        Mode::Ind => format!("(${:04X})", insn.operand),
        Mode::IzX => format!("(${:02X},x)", insn.operand),
        Mode::IzY => format!("(${:02X}),y", insn.operand),
        Mode::Rel => format!("${:04X}", branch_target(pc, insn.operand)),
    };
    if operand.is_empty() {
        format!("${pc:04X}  {mnemonic}")
    } else {
        format!("${pc:04X}  {mnemonic} {operand}")
    }
}

/// The Z flag an instruction leaves behind, when it is knowable from the
/// instruction alone.
///
/// An immediate load sets Z from the value it loads, so `lda #$0b` followed by
/// `bne` is an unconditional branch and the bytes after it are data. Decoding
/// that fallthrough is the same error as walking a `jsr` into its inline table,
/// and on SMB1 it accounts for every remaining undecodable-opcode stop.
pub fn known_zero_flag(insn: Insn) -> Option<bool> {
    matches!(
        (insn.mnemonic, insn.mode),
        ("LDA" | "LDX" | "LDY", Mode::Imm)
    )
    .then(|| u8::try_from(insn.operand & 0xFF).unwrap_or(0) == 0)
}

/// Which edges of a conditional branch are actually reachable, given the Z flag
/// the preceding instruction is known to leave.
///
/// Returns `(fallthrough_reachable, target_reachable)`.
///
/// `is_join` says another control transfer can land on this branch. The Z flag
/// is then whatever *that* path left, not what the lexically preceding
/// instruction left, so no edge may be pruned. Without this guard the decoder
/// deletes code that is genuinely reachable.
pub fn branch_edges(previous: Option<Insn>, mnemonic: &str, is_join: bool) -> (bool, bool) {
    if is_join {
        return (true, true);
    }
    let Some(zero) = previous.and_then(known_zero_flag) else {
        return (true, true);
    };
    match mnemonic {
        "BNE" => (zero, !zero),
        "BEQ" => (!zero, zero),
        _ => (true, true),
    }
}

/// Successors, predecessors, call sites per routine, and call targets per site.
pub type ControlFlow = (
    BTreeMap<u16, Vec<u16>>,
    BTreeMap<u16, BTreeSet<u16>>,
    BTreeMap<u16, BTreeSet<u16>>,
    BTreeMap<u16, u16>,
);

/// The decoded instruction that ends exactly at `pc`, if there is one.
pub fn previous_instruction(insns: &BTreeMap<u16, Insn>, pc: u16) -> Option<Insn> {
    for back in 1..=3u16 {
        let candidate = pc.wrapping_sub(back);
        if let Some(insn) = insns.get(&candidate) {
            if candidate.wrapping_add(insn.mode.length()) == pc {
                return Some(*insn);
            }
        }
    }
    None
}

/// Build the intraprocedural CFG plus the call graph from a decoded stream.
pub fn build_control_flow(
    insns: &BTreeMap<u16, Insn>,
    dispatchers: &BTreeSet<u16>,
    joins: Option<&BTreeSet<u16>>,
) -> ControlFlow {
    let mut successors: BTreeMap<u16, Vec<u16>> = BTreeMap::new();
    let mut predecessors: BTreeMap<u16, BTreeSet<u16>> = BTreeMap::new();
    let mut callers: BTreeMap<u16, BTreeSet<u16>> = BTreeMap::new();
    let mut calls: BTreeMap<u16, u16> = BTreeMap::new();
    for (pc, insn) in insns {
        let next: Vec<u16> = match (insn.mnemonic, insn.mode) {
            ("JSR", _) => {
                callers.entry(insn.operand).or_default().insert(*pc);
                calls.insert(*pc, insn.operand);
                if dispatchers.contains(&insn.operand) {
                    Vec::new()
                } else {
                    vec![pc.wrapping_add(3)]
                }
            }
            ("JMP", Mode::Abs) => vec![insn.operand],
            ("JMP", Mode::Ind) | ("RTS" | "RTI" | "BRK", _) => Vec::new(),
            _ if insn.mode == Mode::Rel => {
                // Agree with the decoder about which edges exist, or the CFG
                // would claim a predecessor the walk never took.
                let previous = previous_instruction(insns, *pc);
                let (fallthrough, target) = branch_edges(
                    previous,
                    insn.mnemonic,
                    joins.is_none_or(|set| set.contains(pc)),
                );
                let mut edges = Vec::new();
                if fallthrough {
                    edges.push(pc.wrapping_add(2));
                }
                if target {
                    edges.push(branch_target(*pc, insn.operand));
                }
                edges
            }
            _ => vec![pc.wrapping_add(insn.mode.length())],
        };
        let next: Vec<u16> = next
            .into_iter()
            .filter(|address| insns.contains_key(address))
            .collect();
        for target in &next {
            predecessors.entry(*target).or_default().insert(*pc);
        }
        successors.insert(*pc, next);
    }

    (successors, predecessors, callers, calls)
}

/// Every address the decoded program can transfer control to other than by
/// falling through: branch targets, `JMP`/`JSR` destinations, and dispatch
/// entries. Over-approximating this set is safe - it only costs pruning
/// opportunities - while under-approximating it deletes reachable code.
pub fn join_targets(insns: &BTreeMap<u16, Insn>, entries: &[EntryPoint]) -> BTreeSet<u16> {
    let mut targets: BTreeSet<u16> = entries.iter().map(|entry| entry.address).collect();
    for (pc, insn) in insns {
        match (insn.mnemonic, insn.mode) {
            (_, Mode::Rel) => {
                targets.insert(branch_target(*pc, insn.operand));
            }
            ("JMP" | "JSR", Mode::Abs) => {
                targets.insert(insn.operand);
            }
            _ => {}
        }
    }
    targets
}

/// Byte-level indexes over a decoded stream: every byte covered by an
/// instruction, the operand bases the program names, and the bytes that sit
/// inside an instruction rather than starting one.
pub fn index_decoded_bytes(
    insns: &BTreeMap<u16, Insn>,
    code_floor: u16,
) -> (BTreeSet<u16>, BTreeSet<u16>, BTreeSet<u16>) {
    let mut code_bytes: BTreeSet<u16> = BTreeSet::new();
    let mut referenced_bases: BTreeSet<u16> = BTreeSet::new();
    let mut mid_instruction_bytes: BTreeSet<u16> = BTreeSet::new();
    for (pc, insn) in insns {
        for offset in 0..insn.mode.length() {
            code_bytes.insert(pc.wrapping_add(offset));
            if offset > 0 {
                mid_instruction_bytes.insert(pc.wrapping_add(offset));
            }
        }
        if matches!(insn.mode, Mode::Abs | Mode::AbX | Mode::AbY) && insn.operand >= code_floor {
            referenced_bases.insert(insn.operand);
        }
    }
    (code_bytes, referenced_bases, mid_instruction_bytes)
}

/// Recursive-descent decode from every entry point, pruning branches whose
/// dominating comparison settles them when `joins` says the site has a single
/// lexical predecessor.
pub fn decode(
    prg: &PrgImage<'_>,
    entries: &[EntryPoint],
    dispatchers: &BTreeSet<u16>,
    joins: Option<&BTreeSet<u16>>,
) -> Decoded {
    let table = decode_table();
    let mut insns: BTreeMap<u16, Insn> = BTreeMap::new();
    let mut undecodable_stops = 0usize;
    let mut undecodable_sites: Vec<(u16, u8)> = Vec::new();
    let mut visited: BTreeSet<u16> = BTreeSet::new();
    let mut work: Vec<u16> = entries
        .iter()
        .map(|entry| entry.address)
        .filter(|address| *address >= prg.code_floor())
        .collect();

    while let Some(mut pc) = work.pop() {
        // The instruction decoded immediately before `pc` on this straight-line
        // walk, used to resolve branches whose condition is already determined.
        let mut previous: Option<Insn> = None;
        loop {
            if pc < prg.code_floor() || !visited.insert(pc) {
                break;
            }
            let Some(opcode) = prg.read(pc) else {
                break;
            };
            let Some((mnemonic, mode)) = table.get(&opcode).copied() else {
                undecodable_stops += 1;
                undecodable_sites.push((pc, opcode));
                break;
            };
            // An instruction whose operand would run past $FFFF is not a real
            // instruction; stop rather than fabricate one.
            let operand = match mode.length() {
                2 => match prg.read(pc.wrapping_add(1)) {
                    Some(byte) => u16::from(byte),
                    None => break,
                },
                3 => match prg.read_u16(pc.wrapping_add(1)) {
                    Some(value) => value,
                    None => break,
                },
                _ => 0,
            };
            let decoded_insn = Insn {
                opcode,
                mnemonic,
                mode,
                operand,
            };
            insns.insert(pc, decoded_insn);
            let previous_here = previous;
            previous = Some(decoded_insn);
            match (mnemonic, mode) {
                ("JSR", _) => {
                    work.push(operand);
                    if dispatchers.contains(&operand) {
                        // The bytes after this call are a vector table, not
                        // instructions. Falling through would decode data.
                        break;
                    }
                    pc = pc.wrapping_add(3);
                }
                ("JMP", Mode::Abs) => pc = operand,
                ("JMP", Mode::Ind) | ("RTS" | "RTI" | "BRK", _) => break,
                _ if mode == Mode::Rel => {
                    let (fallthrough, target) = branch_edges(
                        previous_here,
                        mnemonic,
                        joins.is_none_or(|set| set.contains(&pc)),
                    );
                    if target {
                        work.push(branch_target(pc, operand));
                    }
                    if !fallthrough {
                        break;
                    }
                    pc = pc.wrapping_add(2);
                }
                _ => pc = pc.wrapping_add(mode.length()),
            }
        }
    }

    let (successors, predecessors, callers, calls) = build_control_flow(&insns, dispatchers, joins);

    let (code_bytes, referenced_bases, mid_instruction_bytes) =
        index_decoded_bytes(&insns, prg.code_floor());

    Decoded {
        insns,
        roots: entries.iter().map(|entry| entry.address).collect(),
        code_bytes,
        referenced_bases,
        mid_instruction_bytes,
        undecodable_stops,
        undecodable_sites,
        successors,
        predecessors,
        callers,
        calls,
    }
}

/// Instructions reachable from a routine entry without returning.
pub fn routine_body(
    decoded: &Decoded,
    entry: u16,
    cache: &mut BTreeMap<u16, BTreeSet<u16>>,
) -> BTreeSet<u16> {
    if let Some(body) = cache.get(&entry) {
        return body.clone();
    }
    let mut seen: BTreeSet<u16> = BTreeSet::new();
    let mut work = vec![entry];
    while let Some(pc) = work.pop() {
        if !decoded.insns.contains_key(&pc) || !seen.insert(pc) {
            continue;
        }
        if let Some(next) = decoded.successors.get(&pc) {
            work.extend(next.iter().copied());
        }
    }
    cache.insert(entry, seen.clone());
    seen
}

/// Routines that consume an inline vector table placed after the `jsr` that
/// calls them.
///
/// The idiom is classic 6502 and is what SMB1 calls `JumpEngine`: pull the
/// return address off the stack, use it as a pointer, read a vector out of the
/// bytes following the call, and jump through it. Such a routine never returns
/// to `jsr + 3`, and the bytes there are data, so a decoder that falls through
/// into them decodes a table as instructions.
///
/// Detecting them is what lets the scan run on a ROM with no hand-supplied
/// dispatch map: every entry of every table becomes a decoder root.
pub fn find_inline_table_dispatchers(decoded: &Decoded) -> BTreeSet<u16> {
    let mut dispatchers = BTreeSet::new();
    let mut bodies: BTreeMap<u16, BTreeSet<u16>> = BTreeMap::new();
    for entry in decoded.callers.keys() {
        let body = routine_body(decoded, *entry, &mut bodies);
        // Zero-page bytes this routine fills from the stack.
        let mut return_address_slots: BTreeSet<u8> = BTreeSet::new();
        let mut dereferenced_slots: BTreeSet<u8> = BTreeSet::new();
        let mut jumps_indirect = false;
        for pc in &body {
            let Some(insn) = decoded.insns.get(pc) else {
                continue;
            };
            if insn.mnemonic == "PLA" {
                if let Some(next) = decoded.successors.get(pc).and_then(|s| s.first()) {
                    if let Some(store) = decoded.insns.get(next) {
                        if store.mnemonic == "STA" && store.mode == Mode::Zp {
                            return_address_slots
                                .insert(u8::try_from(store.operand & 0x00FF).unwrap_or(0));
                        }
                    }
                }
            }
            if matches!(insn.mode, Mode::IzY | Mode::IzX) {
                dereferenced_slots.insert(u8::try_from(insn.operand & 0x00FF).unwrap_or(0));
            }
            if insn.mnemonic == "JMP" && insn.mode == Mode::Ind {
                jumps_indirect = true;
            }
        }
        // The pulled return address must itself be dereferenced as a pointer.
        // Without that link, any routine that happens to contain a `pla`/`sta`
        // pair and an indirect jump anywhere in its body would be mistaken for
        // a dispatcher, and its callers' fallthrough would be suppressed.
        let reads_through_return_address = return_address_slots
            .iter()
            .any(|slot| dereferenced_slots.contains(slot));
        if reads_through_return_address && jumps_indirect {
            dispatchers.insert(*entry);
        }
    }
    dispatchers
}

/// Read the inline vector table that follows a call to a dispatcher.
///
/// The table ends at the first word that is not a plausible PRG vector, at the
/// first byte already known to be code, or at the cap.
pub fn read_inline_table(prg: &PrgImage<'_>, decoded: &Decoded, jsr_pc: u16) -> (Vec<u16>, bool) {
    // SMB1's largest dispatch table has 34 entries, so a cap of 32 silently
    // truncates real tables. Quality is enforced by the checks in the loop, not
    // by a small cap.
    const MAX_ENTRIES: usize = 64;
    let mut vectors = Vec::new();
    let mut cursor = jsr_pc.wrapping_add(3);
    for _ in 0..MAX_ENTRIES {
        if cursor < prg.code_floor() || decoded.code_bytes.contains(&cursor) {
            break;
        }
        let Some(vector) = prg.read_u16(cursor) else {
            break;
        };
        // A vector must look like a routine entry. Requiring the target to be
        // in PRG and not already known to be the middle of an instruction
        // stops the walk from turning adjacent data into decoder roots.
        if vector < prg.code_floor() || decoded.mid_instruction_bytes.contains(&vector) {
            break;
        }
        vectors.push(vector);
        cursor = cursor.wrapping_add(2);
    }
    // Hitting the cap means later vectors may exist and were not added as roots.
    let truncated = vectors.len() == MAX_ENTRIES;
    (vectors, truncated)
}

/// Decode, discover inline vector tables, and re-decode until stable.
///
/// Each pass finds the routines that consume an inline table after their call
/// site, adds every vector in every such table as a decoder root, and decodes
/// again. This is what replaces a hand-supplied dispatch map: on SMB1 it
/// reaches the same instructions from the vectors alone.
pub fn decode_with_discovery(prg: &PrgImage<'_>, entries: &mut Vec<EntryPoint>) -> (Decoded, bool) {
    let mut dispatchers: BTreeSet<u16> = BTreeSet::new();
    // Pruning a branch on a known Z flag is only valid when the lexically
    // preceding instruction is the *only* way to reach it, so the join set is
    // collected from an unpruned decode: pruning can only remove instructions,
    // and a set collected from an already-pruned decode could miss the very
    // transfer that makes a branch a join.
    let decode_pruned = |entries: &[EntryPoint], dispatchers: &BTreeSet<u16>| {
        let unpruned = decode(prg, entries, dispatchers, None);
        let joins = join_targets(&unpruned.insns, entries);
        decode(prg, entries, dispatchers, Some(&joins))
    };
    let mut decoded = decode_pruned(entries, &dispatchers);
    let mut discovered: BTreeSet<u16> = BTreeSet::new();
    // An indirect jump whose pointer lives in ROM has a target fixed by the
    // cartridge, so it is a decoder root. SMB1 dispatches through `jmp ($0006)`
    // with a RAM pointer, which this correctly ignores; SMB2j's NMI is
    // `jmp ($DFFA)` through ROM, and without this rule almost nothing decodes.
    for _ in 0..8 {
        let mut fresh: BTreeSet<u16> = BTreeSet::new();
        for insn in decoded.insns.values() {
            if insn.mnemonic != "JMP" || insn.mode != Mode::Ind {
                continue;
            }
            if insn.operand < prg.code_floor() {
                continue;
            }
            let Some(target) = prg.read_u16_jmp_indirect(insn.operand) else {
                continue;
            };
            if target >= prg.code_floor() && discovered.insert(target) {
                fresh.insert(target);
            }
        }
        if fresh.is_empty() {
            break;
        }
        for target in fresh {
            entries.push(EntryPoint {
                address: target,
                reason: "rom-indirect-jump-target",
            });
        }
        decoded = decode_pruned(entries, &dispatchers);
    }
    let mut hit_limit = true;
    let mut table_truncated = false;
    for _ in 0..8 {
        let found = find_inline_table_dispatchers(&decoded);
        let mut fresh: BTreeSet<u16> = BTreeSet::new();
        for dispatcher in &found {
            let Some(sites) = decoded.callers.get(dispatcher) else {
                continue;
            };
            for site in sites {
                let (vectors, truncated) = read_inline_table(prg, &decoded, *site);
                if truncated {
                    table_truncated = true;
                }
                for vector in vectors {
                    if discovered.insert(vector) {
                        fresh.insert(vector);
                    }
                }
            }
        }
        if fresh.is_empty() && found == dispatchers {
            hit_limit = false;
            break;
        }
        dispatchers = found;
        for vector in fresh {
            entries.push(EntryPoint {
                address: vector,
                reason: "discovered-inline-table-entry",
            });
        }
        decoded = decode_pruned(entries, &dispatchers);
    }
    (decoded, hit_limit || table_truncated)
}

/// Every internal-RAM address a CPU address aliases to.
///
/// `$0000-$1FFF` is 2 KiB of RAM mirrored four times, so a write to `$0900`
/// lands on `$0100`. Ignoring that would miss stores that reach a range only
/// through a mirror.
pub fn ram_alias(address: u16) -> Option<u16> {
    (address < 0x2000).then_some(address & 0x07FF)
}
