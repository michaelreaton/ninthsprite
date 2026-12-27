//! Mapper abstractions and contracts.

use crate::error::CartridgeError;
use crate::header::Mirroring;
use crate::Cartridge;

/// Falling edges of M2 with A12 low before the MMC3 counts a rising edge.
const MMC3_A12_FILTER_EDGES: u8 = 3;
/// Supported cartridge mapper architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapperType {
    /// Mapper 0: NROM (No mapper / direct memory mapping, 16K/32K PRG, 8K CHR).
    Nrom,
    /// Mapper 1: Nintendo MMC1.
    Mmc1,
    /// Mapper 2: UNROM/UxROM.
    Uxrom,
    /// Mapper 3: CNROM.
    Cnrom,
    /// Mapper 4: Nintendo MMC3.
    Mmc3,
    /// Mapper 7: AxROM.
    Axrom,
    /// Mapper 5: Nintendo MMC5.
    Mmc5,
    /// Mapper 11: Color Dreams.
    ColorDreams,
    /// Mapper 22: Konami VRC2a.
    Vrc2a,
    /// Mapper 28: Action 53 multicart.
    Action53,
    /// Mapper 34: BNROM or NINA-001, selected from the cartridge layout.
    Mapper34,
    /// Mapper 40: the SMB2J/Lost Levels cartridge-conversion board.
    Mapper40,
}

/// Board-level mapper profile used when a legacy iNES header does not carry
/// enough information to distinguish otherwise identical chips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapperProfile {
    /// Select the profile encoded by the NES 2.0 submapper, if present.
    Auto,
    /// MMC3 revision-A IRQ terminal-count behavior.
    Mmc3RevisionA,
    /// Standard MMC3 revision-B IRQ behavior.
    Mmc3RevisionB,
    /// MMC6-compatible RAM mapping and revision-A IRQ behavior.
    Mmc6,
}

impl MapperType {
    /// Resolve mapper type from iNES mapper ID.
    pub fn from_id(id: u16) -> Result<Self, CartridgeError> {
        match id {
            0 => Ok(Self::Nrom),
            1 => Ok(Self::Mmc1),
            2 => Ok(Self::Uxrom),
            3 => Ok(Self::Cnrom),
            4 => Ok(Self::Mmc3),
            7 => Ok(Self::Axrom),
            5 => Ok(Self::Mmc5),
            11 => Ok(Self::ColorDreams),
            22 => Ok(Self::Vrc2a),
            28 => Ok(Self::Action53),
            34 => Ok(Self::Mapper34),
            40 => Ok(Self::Mapper40),
            other => Err(CartridgeError::UnsupportedMapper(other)),
        }
    }

    /// Return the numerical mapper ID.
    #[must_use]
    pub const fn id(self) -> u16 {
        match self {
            Self::Nrom => 0,
            Self::Mmc1 => 1,
            Self::Uxrom => 2,
            Self::Cnrom => 3,
            Self::Mmc3 => 4,
            Self::Axrom => 7,
            Self::Mmc5 => 5,
            Self::ColorDreams => 11,
            Self::Vrc2a => 22,
            Self::Action53 => 28,
            Self::Mapper34 => 34,
            Self::Mapper40 => 40,
        }
    }
}

/// Copyable mutable state for the mapper families supported by the core.
///
/// The immutable ROM bytes remain in [`Cartridge`]. Keeping only registers and
/// latches here makes a complete emulator checkpoint cheap to clone and safe to
/// use as a search deduplication key.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
// Mapper checkpoints intentionally remain copyable and inline. Boxing MMC5's
// 1 KiB ExRAM would add allocation and pointer indirection to every search
// checkpoint, contrary to the emulator hot path.
#[allow(clippy::large_enum_variant)]
pub enum MapperState {
    /// Mapper 0 / NROM has no mutable bank registers.
    Nrom,
    /// Mapper 2 / UxROM selects one 16 KiB bank at `$8000`.
    Uxrom {
        /// Currently selected 16 KiB PRG bank at `$8000`.
        prg_bank: u8,
    },
    /// Mapper 3 / CNROM selects one 8 KiB CHR bank.
    Cnrom {
        /// Currently selected 8 KiB CHR bank.
        chr_bank: u8,
    },
    /// Mapper 1 / MMC1 serial configuration registers.
    Mmc1 {
        /// Five-write serial shift register.
        shift: u8,
        /// MMC1 control register.
        control: u8,
        /// Lower 4 KiB CHR bank register.
        chr_bank0: u8,
        /// Upper 4 KiB CHR bank register.
        chr_bank1: u8,
        /// PRG bank and PRG-RAM disable register.
        prg_bank: u8,
    },
    /// Mapper 4 / MMC3 bank, mirroring, and scanline IRQ state.
    Mmc3 {
        /// Active bank-register index and mode bits.
        bank_select: u8,
        /// Eight MMC3 bank registers.
        bank_registers: [u8; 8],
        /// Selects the alternate PRG slot arrangement.
        prg_mode: bool,
        /// Selects the alternate CHR slot arrangement.
        chr_inversion: bool,
        /// Current dynamic nametable mirroring.
        mirroring: Mirroring,
        /// Scanline IRQ latch value.
        irq_latch: u8,
        /// Current scanline IRQ counter.
        irq_counter: u8,
        /// Requests a counter reload at the next qualified A12 edge.
        irq_reload: bool,
        /// Enables the MMC3 IRQ line.
        irq_enabled: bool,
        /// Latched MMC3 IRQ line state.
        irq_pending: bool,
        /// Current level of PPU A12.
        a12_high: bool,
        /// Falling edges of M2 since PPU A12 went low, saturating at the
        /// three that the chip's filter waits for.
        a12_low_m2_edges: u8,
        /// Uses the MMC3 revision-A terminal-count IRQ rule. NES 2.0
        /// submapper 1 identifies the MMC6-compatible board; legacy iNES
        /// images need an explicit board profile because their headers do not
        /// encode the silicon revision.
        rev_a: bool,
        /// Maps the MMC6's two 512-byte work-RAM banks at `$7000-$73FF`.
        mmc6: bool,
        /// MMC6 `$A001` per-bank read/write permissions.
        ram_control: u8,
    },
    /// Mapper 7 / AxROM selects one 32 KiB PRG bank and one nametable page.
    Axrom {
        /// Selected 32 KiB PRG bank plus the single-screen mirroring bit.
        prg_bank: u8,
    },
    /// Mapper 5 / MMC5 PRG, CHR, ExRAM, mirroring, and scanline state.
    Mmc5 {
        /// PRG banking mode selected by `$5100`.
        prg_mode: u8,
        /// `$5113-$5117` PRG bank registers.
        prg_banks: [u8; 5],
        /// `$5102` PRG-RAM write-protection key.
        prg_ram_write_a: u8,
        /// `$5103` PRG-RAM write-protection key.
        prg_ram_write_b: u8,
        /// CHR banking mode selected by `$5101`.
        chr_mode: u8,
        /// `$5120-$512B` CHR bank registers.
        chr_banks: [u16; 12],
        /// Upper CHR bank bits from `$5130`.
        chr_upper_bits: u8,
        /// MMC5-controlled nametable mapping projected onto the compact PPU model.
        mirroring: Mirroring,
        /// Raw `$5105` source selection for `$2000`, `$2400`, `$2800`, and
        /// `$2C00`. Values 0/1 select CIRAM; 2 selects ExRAM and 3 selects
        /// the fill generator when ExRAM is in a PPU-visible mode.
        nametable_sources: [u8; 4],
        /// ExRAM access mode from `$5104`.
        exram_mode: u8,
        /// 1 KiB MMC5 expansion RAM.
        exram: [u8; 0x400],
        /// `$5106` tile value used by fill-mode nametable reads.
        fill_tile: u8,
        /// `$5107` attribute value used by fill-mode nametable reads.
        fill_attribute: u8,
        /// Scanline IRQ target and current state.
        irq_counter_target: u8,
        /// Whether MMC5 will drive the CPU IRQ line.
        irq_enabled: bool,
        /// Latched scanline IRQ status.
        irq_pending: bool,
        /// Number of qualified MMC5 scanline starts observed.
        scanline_counter: u8,
        /// Last PPU address observed by the mapper.
        last_ppu_address: u16,
        /// Consecutive nametable reads used by the compact IRQ detector.
        nametable_read_count: u8,
        /// Whether the mapper has observed an in-frame nametable fetch.
        ppu_in_frame: bool,
        /// MMC5 multiplier operands.
        multiplier_a: u8,
        /// Second MMC5 multiplier operand.
        multiplier_b: u8,
    },
    /// Mapper 11 / Color Dreams selects one 32 KiB PRG and one 8 KiB CHR bank.
    ColorDreams {
        /// Selected 32 KiB PRG bank.
        prg_bank: u8,
        /// Selected 8 KiB CHR bank.
        chr_bank: u8,
    },
    /// Mapper 22 / VRC2a bank and CHR nibble registers.
    Vrc2a {
        /// Selectable 8 KiB PRG banks at `$8000` and `$A000`.
        prg_bank0: u8,
        /// Selectable 8 KiB PRG bank at `$A000`.
        prg_bank1: u8,
        /// Low and high nibbles of the eight 1 KiB CHR banks.
        chr_low: [u8; 8],
        /// High nibbles of the eight 1 KiB CHR banks.
        chr_high: [u8; 8],
        /// VRC2 nametable mirroring.
        mirroring: Mirroring,
        /// `$6000` microwire latch.
        latch: u8,
    },
    /// Mapper 28 / Action 53 register and derived bank state.
    Action53 {
        /// Register selected by a write in `$5000-$5FFF`.
        selected_register: u8,
        /// Four Action 53 configuration registers.
        registers: [u8; 4],
        /// Mirroring bit supplied by the selected register writes.
        mirroring_bit: u8,
        /// Derived 16 KiB PRG banks at `$8000` and `$C000`.
        prg_bank0: u16,
        /// Derived 16 KiB PRG bank at `$C000`.
        prg_bank1: u16,
        /// Selected 8 KiB CHR bank.
        chr_bank: u8,
        /// Action 53 nametable mirroring.
        mirroring: Mirroring,
    },
    /// Mapper 34 / BNROM or NINA-001 state.
    Mapper34 {
        /// True for NINA-001 (CHR-ROM), false for BNROM (CHR-RAM).
        nina: bool,
        /// Selected 32 KiB PRG bank.
        prg_bank: u8,
        /// NINA-001 4 KiB CHR bank registers.
        chr_bank0: u8,
        /// NINA-001 upper 4 KiB CHR bank register.
        chr_bank1: u8,
    },
    /// Mapper 40 fixes four 8 KiB PRG banks and selects the `$C000` bank.
    ///
    /// The board also exposes a 12-bit CPU-cycle IRQ counter. It is kept in
    /// the copyable mapper state so checkpoints remain allocation-free.
    Mapper40 {
        /// Selected 8 KiB PRG bank at `$C000-$DFFF`.
        prg_bank: u8,
        /// Whether the 4096-cycle IRQ counter is running.
        irq_enabled: bool,
        /// Latched mapper IRQ output awaiting acknowledgement.
        irq_pending: bool,
        /// Number of CPU M2 cycles elapsed since enable, saturating at 4096.
        irq_counter: u16,
    },
}

/// Split a nametable address into its table and the offset within it.
fn mmc5_nametable_position(address: u16) -> Option<(usize, usize)> {
    if !(0x2000..=0x3EFF).contains(&address) {
        return None;
    }
    let relative = usize::from(address & 0x0FFF);
    Some((relative / 0x0400, relative % 0x0400))
}

fn clock_mmc3_irq(
    irq_latch: &mut u8,
    irq_counter: &mut u8,
    irq_reload: &mut bool,
    irq_enabled: &mut bool,
    irq_pending: &mut bool,
    rev_a: bool,
) {
    let previous_counter = *irq_counter;
    let was_reload = *irq_reload;
    if *irq_counter == 0 || *irq_reload {
        *irq_counter = *irq_latch;
    } else {
        *irq_counter = irq_counter.saturating_sub(1);
    }
    *irq_reload = false;
    let terminal_count = if rev_a {
        (previous_counter > 0 || was_reload) && *irq_counter == 0
    } else {
        *irq_counter == 0
    };
    if terminal_count && *irq_enabled {
        *irq_pending = true;
    }
}

impl MapperState {
    /// Validate a cartridge and create its initial mapper register state.
    pub fn from_cartridge(cartridge: &Cartridge) -> Result<Self, CartridgeError> {
        Self::from_cartridge_with_profile(cartridge, MapperProfile::Auto)
    }

    /// Validate a cartridge and create its initial mapper register state with
    /// an explicit board profile.
    // Mapper construction is kept as one exhaustive validation/initialization
    // table so each supported board's invariants remain adjacent.
    #[allow(clippy::too_many_lines)]
    pub fn from_cartridge_with_profile(
        cartridge: &Cartridge,
        profile: MapperProfile,
    ) -> Result<Self, CartridgeError> {
        if cartridge.prg_rom.is_empty() {
            return Err(CartridgeError::CorruptedData(
                "cartridge has no PRG ROM".to_string(),
            ));
        }

        let mapper = MapperType::from_id(cartridge.header.mapper)?;
        let (mmc3_rev_a, mmc6) = match profile {
            MapperProfile::Auto => (
                cartridge.header.submapper == 1,
                cartridge.header.submapper == 1,
            ),
            MapperProfile::Mmc3RevisionA => (true, false),
            MapperProfile::Mmc3RevisionB => (false, false),
            MapperProfile::Mmc6 => (true, true),
        };
        match mapper {
            MapperType::Nrom => {
                require_multiple(cartridge.prg_rom.len(), 0x4000, 0x4000, "NROM PRG")?;
                require_chr_size(cartridge, 0x2000, "NROM CHR")?;
                Ok(Self::Nrom)
            }
            MapperType::Mmc1 => {
                require_multiple(cartridge.prg_rom.len(), 0x4000, 0x4000, "MMC1 PRG")?;
                require_chr_size(cartridge, 0x1000, "MMC1 CHR")?;
                Ok(Self::Mmc1 {
                    shift: 0x10,
                    control: 0x0C,
                    chr_bank0: 0,
                    chr_bank1: 0,
                    prg_bank: 0,
                })
            }
            MapperType::Uxrom => {
                require_multiple(cartridge.prg_rom.len(), 0x4000, 0x4000, "UxROM PRG")?;
                require_chr_size(cartridge, 0x2000, "UxROM CHR")?;
                Ok(Self::Uxrom { prg_bank: 0 })
            }
            MapperType::Cnrom => {
                require_multiple(cartridge.prg_rom.len(), 0x4000, 0x4000, "CNROM PRG")?;
                require_chr_size(cartridge, 0x2000, "CNROM CHR")?;
                Ok(Self::Cnrom { chr_bank: 0 })
            }
            MapperType::Mmc3 => {
                require_multiple(cartridge.prg_rom.len(), 0x2000, 0x4000, "MMC3 PRG")?;
                require_chr_size(cartridge, 0x0400, "MMC3 CHR")?;
                Ok(Self::Mmc3 {
                    bank_select: 0,
                    bank_registers: [0; 8],
                    prg_mode: false,
                    chr_inversion: false,
                    mirroring: cartridge.header.mirroring,
                    irq_latch: 0,
                    irq_counter: 0,
                    irq_reload: false,
                    irq_enabled: false,
                    irq_pending: false,
                    a12_high: false,
                    a12_low_m2_edges: 0,
                    rev_a: mmc3_rev_a,
                    mmc6,
                    ram_control: 0,
                })
            }
            MapperType::Axrom => {
                require_multiple(cartridge.prg_rom.len(), 0x4000, 0x4000, "AxROM PRG")?;
                require_chr_size(cartridge, 0x2000, "AxROM CHR")?;
                Ok(Self::Axrom { prg_bank: 0 })
            }
            MapperType::Mmc5 => {
                require_multiple(cartridge.prg_rom.len(), 0x2000, 0x4000, "MMC5 PRG")?;
                require_chr_size(cartridge, 0x0400, "MMC5 CHR")?;
                let nametable_sources = mmc5_nametable_mapping(cartridge.header.mirroring);
                Ok(Self::Mmc5 {
                    prg_mode: 3,
                    prg_banks: [0, 0x80, 0x80, 0x80, 0xFF],
                    prg_ram_write_a: 0,
                    prg_ram_write_b: 0,
                    chr_mode: 0,
                    chr_banks: [0; 12],
                    chr_upper_bits: 0,
                    mirroring: cartridge.header.mirroring,
                    nametable_sources,
                    exram_mode: 0,
                    exram: [0; 0x400],
                    fill_tile: 0,
                    fill_attribute: 0,
                    irq_counter_target: 0,
                    irq_enabled: false,
                    irq_pending: false,
                    scanline_counter: 0,
                    last_ppu_address: 0,
                    nametable_read_count: 0,
                    ppu_in_frame: false,
                    multiplier_a: 0,
                    multiplier_b: 0,
                })
            }
            MapperType::ColorDreams => {
                require_multiple(cartridge.prg_rom.len(), 0x8000, 0x8000, "Color Dreams PRG")?;
                require_chr_size(cartridge, 0x2000, "Color Dreams CHR")?;
                Ok(Self::ColorDreams {
                    prg_bank: 0,
                    chr_bank: 0,
                })
            }
            MapperType::Vrc2a => {
                require_multiple(cartridge.prg_rom.len(), 0x2000, 0x4000, "VRC2 PRG")?;
                require_chr_size(cartridge, 0x0400, "VRC2 CHR")?;
                Ok(Self::Vrc2a {
                    prg_bank0: 0,
                    prg_bank1: 1,
                    chr_low: [0; 8],
                    chr_high: [0; 8],
                    mirroring: cartridge.header.mirroring,
                    latch: 0,
                })
            }
            MapperType::Action53 => {
                require_multiple(cartridge.prg_rom.len(), 0x4000, 0x4000, "Action 53 PRG")?;
                require_chr_size(cartridge, 0x2000, "Action 53 CHR")?;
                Ok(Self::Action53 {
                    selected_register: 0,
                    registers: [0; 4],
                    mirroring_bit: 0,
                    prg_bank0: 0,
                    prg_bank1: u16::try_from(cartridge.prg_rom.len() / 0x4000)
                        .unwrap_or(u16::MAX)
                        .saturating_sub(1),
                    chr_bank: 0,
                    mirroring: cartridge.header.mirroring,
                })
            }
            MapperType::Mapper34 => {
                require_multiple(cartridge.prg_rom.len(), 0x8000, 0x8000, "Mapper 34 PRG")?;
                require_chr_size(cartridge, 0x1000, "Mapper 34 CHR")?;
                Ok(Self::Mapper34 {
                    nina: !cartridge.chr_rom.is_empty(),
                    prg_bank: 0,
                    chr_bank0: 0,
                    chr_bank1: 0,
                })
            }
            MapperType::Mapper40 => {
                require_exact_or_empty(cartridge.prg_rom.len(), &[0x10000], "Mapper 40 PRG")?;
                require_chr_size(cartridge, 0x2000, "Mapper 40 CHR")?;
                if cartridge.header.submapper != 0 {
                    return Err(CartridgeError::CorruptedData(format!(
                        "Mapper 40 submapper {} is not supported; only the base board is implemented",
                        cartridge.header.submapper
                    )));
                }
                Ok(Self::Mapper40 {
                    prg_bank: 0,
                    irq_enabled: false,
                    irq_pending: false,
                    irq_counter: 0,
                })
            }
        }
    }

    /// Return the mapper family represented by this register state.
    #[must_use]
    pub const fn mapper_type(self) -> MapperType {
        match self {
            Self::Nrom => MapperType::Nrom,
            Self::Mmc1 { .. } => MapperType::Mmc1,
            Self::Uxrom { .. } => MapperType::Uxrom,
            Self::Cnrom { .. } => MapperType::Cnrom,
            Self::Mmc3 { .. } => MapperType::Mmc3,
            Self::Axrom { .. } => MapperType::Axrom,
            Self::Mmc5 { .. } => MapperType::Mmc5,
            Self::ColorDreams { .. } => MapperType::ColorDreams,
            Self::Vrc2a { .. } => MapperType::Vrc2a,
            Self::Action53 { .. } => MapperType::Action53,
            Self::Mapper34 { .. } => MapperType::Mapper34,
            Self::Mapper40 { .. } => MapperType::Mapper40,
        }
    }

    /// Reset mapper registers while retaining the mapper family.
    pub fn reset(&mut self, cartridge: &Cartridge) {
        let (mmc3_rev_a, mmc6) = match *self {
            Self::Mmc3 { rev_a, mmc6, .. } => (rev_a, mmc6),
            _ => (
                cartridge.header.submapper == 1,
                cartridge.header.submapper == 1,
            ),
        };
        *self = match self.mapper_type() {
            MapperType::Nrom => Self::Nrom,
            MapperType::Mmc1 => Self::Mmc1 {
                shift: 0x10,
                control: 0x0C,
                chr_bank0: 0,
                chr_bank1: 0,
                prg_bank: 0,
            },
            MapperType::Uxrom => Self::Uxrom { prg_bank: 0 },
            MapperType::Cnrom => Self::Cnrom { chr_bank: 0 },
            MapperType::Mmc3 => Self::Mmc3 {
                bank_select: 0,
                bank_registers: [0; 8],
                prg_mode: false,
                chr_inversion: false,
                mirroring: cartridge.header.mirroring,
                irq_latch: 0,
                irq_counter: 0,
                irq_reload: false,
                irq_enabled: false,
                irq_pending: false,
                a12_high: false,
                a12_low_m2_edges: 0,
                rev_a: mmc3_rev_a,
                mmc6,
                ram_control: 0,
            },
            MapperType::Axrom => Self::Axrom { prg_bank: 0 },
            MapperType::Mmc5 => Self::Mmc5 {
                prg_mode: 3,
                prg_banks: [0, 0x80, 0x80, 0x80, 0xFF],
                prg_ram_write_a: 0,
                prg_ram_write_b: 0,
                chr_mode: 0,
                chr_banks: [0; 12],
                chr_upper_bits: 0,
                mirroring: cartridge.header.mirroring,
                nametable_sources: mmc5_nametable_mapping(cartridge.header.mirroring),
                exram_mode: 0,
                exram: [0; 0x400],
                fill_tile: 0,
                fill_attribute: 0,
                irq_counter_target: 0,
                irq_enabled: false,
                irq_pending: false,
                scanline_counter: 0,
                last_ppu_address: 0,
                nametable_read_count: 0,
                ppu_in_frame: false,
                multiplier_a: 0,
                multiplier_b: 0,
            },
            MapperType::ColorDreams => Self::ColorDreams {
                prg_bank: 0,
                chr_bank: 0,
            },
            MapperType::Vrc2a => Self::Vrc2a {
                prg_bank0: 0,
                prg_bank1: 1,
                chr_low: [0; 8],
                chr_high: [0; 8],
                mirroring: cartridge.header.mirroring,
                latch: 0,
            },
            MapperType::Action53 => Self::Action53 {
                selected_register: 0,
                registers: [0; 4],
                mirroring_bit: 0,
                prg_bank0: 0,
                prg_bank1: u16::try_from(cartridge.prg_rom.len() / 0x4000)
                    .unwrap_or(u16::MAX)
                    .saturating_sub(1),
                chr_bank: 0,
                mirroring: cartridge.header.mirroring,
            },
            MapperType::Mapper34 => Self::Mapper34 {
                nina: !cartridge.chr_rom.is_empty(),
                prg_bank: 0,
                chr_bank0: 0,
                chr_bank1: 0,
            },
            MapperType::Mapper40 => Self::Mapper40 {
                prg_bank: 0,
                irq_enabled: false,
                irq_pending: false,
                irq_counter: 0,
            },
        };
    }

    /// Read a byte in the cartridge portion of the CPU address space.
    #[must_use]
    // Address-space ownership and register side effects are intentionally
    // visible in this single dispatch for auditability.
    #[allow(clippy::too_many_lines)]
    pub fn read_prg(&self, cartridge: &Cartridge, prg_ram: &[u8; 0x2000], address: u16) -> u8 {
        if matches!(self, Self::Mapper40 { .. }) {
            return mapper40_prg_index(address, self.mapper40_bank(), cartridge)
                .map_or(0, |index| cartridge.prg_rom[index]);
        }
        if let Self::Mmc5 {
            prg_mode,
            prg_banks,
            exram,
            multiplier_a,
            multiplier_b,
            ..
        } = self
        {
            match address {
                0x5000..=0x5206 => {
                    return mmc5_register_read(address, *multiplier_a, *multiplier_b, self);
                }
                0x5C00..=0x5FFF => {
                    return exram[usize::from(address - 0x5C00)];
                }
                _ => {}
            }
            if mmc5_prg_ram_mapped(address, *prg_mode, *prg_banks) {
                let offset = if address < 0x8000 {
                    usize::from(address - 0x6000)
                } else {
                    usize::from(address & 0x1FFF)
                };
                return prg_ram[offset % prg_ram.len()];
            }
        }
        if let Self::Vrc2a { latch, .. } = self {
            if (0x6000..=0x6FFF).contains(&address) {
                return *latch;
            }
        }
        if let Self::Mmc3 {
            mmc6,
            bank_select,
            ram_control,
            ..
        } = self
        {
            if *mmc6 && (0x7000..=0x7FFF).contains(&address) {
                if *bank_select & 0x20 == 0 {
                    return 0;
                }
                let offset = usize::from(address - 0x7000);
                let bank = (offset >> 9) & 1;
                let read_enabled = if bank == 0 {
                    *ram_control & 0x20 != 0
                } else {
                    *ram_control & 0x80 != 0
                };
                if !read_enabled {
                    return 0;
                }
                return prg_ram[bank * 0x0200 + (offset & 0x01FF)];
            }
        }
        if (0x6000..=0x7FFF).contains(&address) {
            if self.prg_ram_disabled() {
                return 0;
            }
            return prg_ram[usize::from(address - 0x6000)];
        }
        if !(0x8000..=0xFFFF).contains(&address) {
            return 0;
        }

        let index = match *self {
            Self::Nrom | Self::Cnrom { .. } => nrom_prg_index(cartridge, address),
            Self::Uxrom { prg_bank } => {
                let bank_count = cartridge.prg_rom.len() / 0x4000;
                let switchable_bank_count = bank_count.saturating_sub(1).max(1);
                let bank = if address < 0xC000 {
                    usize::from(prg_bank) % switchable_bank_count
                } else {
                    bank_count - 1
                };
                bank * 0x4000 + usize::from(address & 0x3FFF)
            }
            Self::Mmc1 {
                control, prg_bank, ..
            } => mmc1_prg_index(cartridge, address, control, prg_bank),
            Self::Mmc3 {
                bank_registers,
                prg_mode,
                ..
            } => mmc3_prg_index(cartridge, address, bank_registers, prg_mode),
            Self::Axrom { prg_bank } => {
                if cartridge.prg_rom.len() < 0x8000 {
                    usize::from(address - 0x8000) % cartridge.prg_rom.len()
                } else {
                    let bank_count = cartridge.prg_rom.len() / 0x8000;
                    (usize::from(prg_bank) % bank_count) * 0x8000 + usize::from(address & 0x7FFF)
                }
            }
            Self::Mmc5 { .. } => mmc5_prg_index(cartridge, address, self),
            Self::ColorDreams { prg_bank, .. } | Self::Mapper34 { prg_bank, .. } => {
                (usize::from(prg_bank) % (cartridge.prg_rom.len() / 0x8000)) * 0x8000
                    + usize::from(address & 0x7FFF)
            }
            Self::Vrc2a {
                prg_bank0,
                prg_bank1,
                ..
            } => vrc2_prg_index(cartridge, address, prg_bank0, prg_bank1),
            Self::Action53 {
                prg_bank0,
                prg_bank1,
                ..
            } => action53_prg_index(cartridge, address, prg_bank0, prg_bank1),
            Self::Mapper40 { .. } => unreachable!("Mapper 40 is handled before NROM PRG-RAM"),
        };
        cartridge.prg_rom[index % cartridge.prg_rom.len()]
    }

    /// Read a CPU-visible cartridge register with read side effects applied.
    ///
    /// `read_prg` remains side-effect free for debugger peeks and state
    /// fingerprints. The machine bus uses this method for actual CPU reads so
    /// MMC5 `$5204` acknowledges its pending IRQ as hardware does.
    pub fn read_prg_bus(
        &mut self,
        cartridge: &Cartridge,
        prg_ram: &[u8; 0x2000],
        address: u16,
    ) -> u8 {
        let value = self.read_prg(cartridge, prg_ram, address);
        if let Self::Mmc5 {
            irq_pending,
            ppu_in_frame,
            ..
        } = self
        {
            if address == 0x5204 {
                let pending = std::mem::take(irq_pending);
                return u8::from(*ppu_in_frame) << 6 | u8::from(pending) << 7;
            }
        }
        value
    }

    /// Handle a byte written in the cartridge portion of the CPU address space.
    // Address-space mutation paths remain exhaustive and adjacent so mapper
    // register ordering and bus behavior can be audited in one place.
    #[allow(clippy::too_many_lines)]
    pub fn write_prg(
        &mut self,
        cartridge: &Cartridge,
        prg_ram: &mut [u8; 0x2000],
        address: u16,
        value: u8,
    ) {
        if matches!(self, Self::Mapper40 { .. }) {
            self.write_mapper40(address, value);
            return;
        }
        if matches!(self, Self::Mmc5 { .. }) {
            if (0x5000..=0x5206).contains(&address) {
                self.write_mmc5_register(address, value);
                return;
            }
            if (0x5C00..=0x5FFF).contains(&address) {
                if let Self::Mmc5 { exram, .. } = self {
                    exram[usize::from(address - 0x5C00)] = value;
                }
                return;
            }
            if let Self::Mmc5 {
                prg_mode,
                prg_banks,
                prg_ram_write_a,
                prg_ram_write_b,
                ..
            } = self
            {
                if mmc5_prg_ram_mapped(address, *prg_mode, *prg_banks) {
                    if *prg_ram_write_a & 0x03 == 0x02 && *prg_ram_write_b & 0x03 == 0x01 {
                        let offset = if address < 0x8000 {
                            usize::from(address - 0x6000)
                        } else {
                            usize::from(address & 0x1FFF)
                        };
                        prg_ram[offset % prg_ram.len()] = value;
                    }
                    return;
                }
            }
        }
        if let Self::Action53 {
            selected_register,
            registers,
            mirroring_bit,
            prg_bank0,
            prg_bank1,
            chr_bank,
            mirroring,
        } = self
        {
            if (0x5000..=0x5FFF).contains(&address) {
                *selected_register = ((value & 0x80) >> 6) | (value & 0x01);
                return;
            }
            if address >= 0x8000 {
                let register = usize::from((*selected_register).min(3));
                registers[register] = value;
                if register <= 1 {
                    *mirroring_bit = (value >> 4) & 1;
                } else if register == 2 {
                    *mirroring_bit = value & 1;
                }
                update_action53_banks(
                    cartridge,
                    *registers,
                    *mirroring_bit,
                    prg_bank0,
                    prg_bank1,
                    chr_bank,
                    mirroring,
                );
                return;
            }
        }
        if let Self::Vrc2a {
            prg_bank0,
            prg_bank1,
            chr_low,
            chr_high,
            mirroring,
            latch,
        } = self
        {
            if (0x6000..=0x6FFF).contains(&address) {
                *latch = value & 1;
                return;
            }
            if address >= 0x8000 {
                write_vrc2_register(
                    address, value, prg_bank0, prg_bank1, chr_low, chr_high, mirroring,
                );
                return;
            }
        }
        if let Self::Mmc3 {
            mmc6,
            bank_select,
            ram_control,
            ..
        } = self
        {
            if *mmc6 && (0x7000..=0x7FFF).contains(&address) {
                if *bank_select & 0x20 == 0 {
                    return;
                }
                let offset = usize::from(address - 0x7000);
                let bank = (offset >> 9) & 1;
                let write_enabled = if bank == 0 {
                    *ram_control & 0x10 != 0
                } else {
                    *ram_control & 0x40 != 0
                };
                if write_enabled {
                    prg_ram[bank * 0x0200 + (offset & 0x01FF)] = value;
                }
                return;
            }
        }
        if matches!(self, Self::Mapper34 { nina: true, .. }) {
            if let Self::Mapper34 {
                prg_bank,
                chr_bank0,
                chr_bank1,
                ..
            } = self
            {
                match address {
                    0x7FFD => *prg_bank = value,
                    0x7FFE => *chr_bank0 = value,
                    0x7FFF => *chr_bank1 = value,
                    _ => {}
                }
                if (0x7FFD..=0x7FFF).contains(&address) {
                    return;
                }
            }
        } else if matches!(self, Self::Mapper34 { nina: false, .. }) && address >= 0x8000 {
            let bus_value = value & self.read_prg(cartridge, prg_ram, address);
            if let Self::Mapper34 { prg_bank, .. } = self {
                *prg_bank = bus_value;
                return;
            }
        }
        if (0x6000..=0x7FFF).contains(&address) {
            if !self.prg_ram_disabled() {
                prg_ram[usize::from(address - 0x6000)] = value;
            }
            return;
        }
        if address < 0x8000 {
            return;
        }

        let color_dreams_bus_value = if matches!(self, Self::ColorDreams { .. }) {
            Some(value & self.read_prg(cartridge, prg_ram, address))
        } else {
            None
        };
        match self {
            Self::Uxrom { prg_bank } => *prg_bank = value,
            Self::Cnrom { chr_bank } => *chr_bank = value & 0x03,
            Self::ColorDreams { prg_bank, chr_bank } => {
                let bus_value = color_dreams_bus_value.unwrap_or(value);
                *prg_bank = bus_value & 0x0F;
                *chr_bank = (bus_value >> 4) & 0x0F;
            }
            Self::Nrom
            | Self::Mapper34 { .. }
            | Self::Mmc5 { .. }
            | Self::Vrc2a { .. }
            | Self::Action53 { .. } => {}
            Self::Mmc1 {
                shift,
                control,
                chr_bank0,
                chr_bank1,
                prg_bank,
            } => {
                if value & 0x80 != 0 {
                    *shift = 0x10;
                    *control |= 0x0C;
                    return;
                }
                let complete = *shift & 1 != 0;
                *shift >>= 1;
                *shift |= (value & 1) << 4;
                if complete {
                    let data = *shift;
                    match address {
                        0x8000..=0x9FFF => *control = data & 0x1F,
                        0xA000..=0xBFFF => *chr_bank0 = data & 0x1F,
                        0xC000..=0xDFFF => *chr_bank1 = data & 0x1F,
                        0xE000..=0xFFFF => *prg_bank = data & 0x1F,
                        _ => {}
                    }
                    *shift = 0x10;
                }
            }
            Self::Mmc3 {
                bank_select,
                bank_registers,
                prg_mode,
                chr_inversion,
                mirroring,
                irq_latch,
                irq_counter: _,
                irq_reload,
                irq_enabled,
                irq_pending,
                mmc6,
                ram_control,
                ..
            } => match address {
                0x8000..=0x9FFF if address & 1 == 0 => {
                    *bank_select = value & (0x07 | if *mmc6 { 0x20 } else { 0 });
                    *prg_mode = value & 0x40 != 0;
                    *chr_inversion = value & 0x80 != 0;
                }
                0x8000..=0x9FFF => {
                    bank_registers[usize::from(*bank_select & 0x07)] = value;
                }
                0xA000..=0xBFFF if address & 1 == 0 => {
                    if cartridge.header.mirroring != Mirroring::FourScreen {
                        *mirroring = if value & 1 == 0 {
                            Mirroring::Vertical
                        } else {
                            Mirroring::Horizontal
                        };
                    }
                }
                0xA000..=0xBFFF if address & 1 != 0 && *mmc6 => {
                    *ram_control = value;
                }
                0xC000..=0xDFFF if address & 1 == 0 => *irq_latch = value,
                0xC000..=0xDFFF => *irq_reload = true,
                0xE000..=0xFFFF if address & 1 == 0 => {
                    *irq_enabled = false;
                    *irq_pending = false;
                }
                0xE000..=0xFFFF => *irq_enabled = true,
                _ => {}
            },
            Self::Axrom { prg_bank } => *prg_bank = value & 0x17,
            Self::Mapper40 { .. } => unreachable!("Mapper 40 is handled before mapper writes"),
        }
    }

    fn write_mmc5_register(&mut self, address: u16, value: u8) {
        let Self::Mmc5 {
            prg_mode,
            prg_banks,
            prg_ram_write_a,
            prg_ram_write_b,
            chr_mode,
            chr_banks,
            chr_upper_bits,
            mirroring,
            nametable_sources,
            exram_mode,
            fill_tile,
            fill_attribute,
            irq_counter_target,
            irq_enabled,
            irq_pending,
            multiplier_a,
            multiplier_b,
            ..
        } = self
        else {
            return;
        };
        match address {
            0x5100 => *prg_mode = value & 0x03,
            0x5101 => *chr_mode = value & 0x03,
            0x5102 => *prg_ram_write_a = value & 0x03,
            0x5103 => *prg_ram_write_b = value & 0x03,
            0x5104 => *exram_mode = value & 0x03,
            0x5105 => {
                *nametable_sources = [
                    value & 0x03,
                    (value >> 2) & 0x03,
                    (value >> 4) & 0x03,
                    (value >> 6) & 0x03,
                ];
                *mirroring = mmc5_mirroring_from_sources(*nametable_sources, *mirroring);
            }
            0x5106 => *fill_tile = value,
            0x5107 => *fill_attribute = value & 0x03,
            0x5113..=0x5116 => prg_banks[usize::from(address - 0x5113)] = value,
            0x5117 => prg_banks[4] = value | 0x80,
            0x5120..=0x512B => {
                chr_banks[usize::from(address - 0x5120)] =
                    u16::from(value) | (u16::from(*chr_upper_bits) << 8);
            }
            0x5130 => *chr_upper_bits = value & 0x03,
            0x5203 => *irq_counter_target = value,
            0x5204 => {
                *irq_enabled = value & 0x80 != 0;
                if !*irq_enabled {
                    *irq_pending = false;
                }
            }
            0x5205 => *multiplier_a = value,
            0x5206 => *multiplier_b = value,
            _ => {}
        }
    }

    fn write_mapper40(&mut self, address: u16, value: u8) {
        let Self::Mapper40 {
            prg_bank,
            irq_enabled,
            irq_pending,
            irq_counter,
        } = self
        else {
            return;
        };
        match address {
            0x8000..=0x9FFF => {
                *irq_enabled = false;
                *irq_pending = false;
                *irq_counter = 0;
            }
            0xA000..=0xBFFF => {
                *irq_enabled = true;
                *irq_counter = 0;
            }
            0xE000..=0xFFFF => *prg_bank = value & 0x07,
            _ => {}
        }
    }

    /// Read a byte in the cartridge pattern-table address space.
    #[must_use]
    pub fn read_chr(&self, cartridge: &Cartridge, chr_ram: &[u8; 0x2000], address: u16) -> u8 {
        let address = usize::from(address & 0x1FFF);
        if cartridge.chr_rom.is_empty() {
            return chr_ram[address % chr_ram.len()];
        }
        let index = match *self {
            Self::Nrom
            | Self::Uxrom { .. }
            | Self::Axrom { .. }
            | Self::Mapper40 { .. }
            | Self::Mapper34 { nina: false, .. } => address,
            Self::Cnrom { chr_bank }
            | Self::ColorDreams { chr_bank, .. }
            | Self::Action53 { chr_bank, .. } => {
                let banks = cartridge.chr_rom.len() / 0x2000;
                usize::from(chr_bank) % banks * 0x2000 + address
            }
            Self::Mmc5 {
                chr_mode,
                chr_banks,
                chr_upper_bits,
                ..
            } => mmc5_chr_index(cartridge, address, chr_mode, chr_banks, chr_upper_bits),
            Self::Vrc2a {
                chr_low, chr_high, ..
            } => vrc2_chr_index(cartridge, address, chr_low, chr_high),
            Self::Mmc1 {
                control,
                chr_bank0,
                chr_bank1,
                ..
            } => mmc1_chr_index(cartridge, address, control, chr_bank0, chr_bank1),
            Self::Mmc3 {
                bank_registers,
                chr_inversion,
                ..
            } => mmc3_chr_index(cartridge, address, bank_registers, chr_inversion),
            Self::Mapper34 {
                nina: true,
                chr_bank0,
                chr_bank1,
                ..
            } => {
                if address < 0x1000 {
                    usize::from(chr_bank0) % (cartridge.chr_rom.len() / 0x1000) * 0x1000 + address
                } else {
                    usize::from(chr_bank1) % (cartridge.chr_rom.len() / 0x1000) * 0x1000
                        + (address - 0x1000)
                }
            }
        };
        cartridge.chr_rom[index % cartridge.chr_rom.len()]
    }

    /// Write a byte in CHR-RAM, if this cartridge has writable pattern memory.
    pub fn write_chr(
        &mut self,
        cartridge: &Cartridge,
        chr_ram: &mut [u8; 0x2000],
        address: u16,
        value: u8,
    ) {
        if !cartridge.chr_rom.is_empty() {
            return;
        }
        chr_ram[usize::from(address & 0x1FFF) % chr_ram.len()] = value;
    }

    /// Report whether CHR reads always resolve to the same fixed window.
    ///
    /// These boards have no CHR banking at all, so a pattern fetch is the
    /// cartridge's own byte at the raw PPU address. A renderer can use that
    /// directly instead of re-deciding the bank layout on every fetch.
    #[must_use]
    pub const fn chr_mapping_is_static(&self) -> bool {
        matches!(
            self,
            Self::Nrom | Self::Uxrom { .. } | Self::Axrom { .. } | Self::Mapper40 { .. }
        )
    }

    /// Report whether the board observes PPU bus addresses.
    ///
    /// Only the MMC3 A12 edge counter and the MMC5 in-frame nametable counter
    /// change state from a PPU fetch, so every other board can skip the
    /// notification on the renderer's hot path.
    #[must_use]
    pub const fn watches_ppu_address(&self) -> bool {
        matches!(self, Self::Mmc3 { .. } | Self::Mmc5 { .. })
    }

    /// Report whether the PRG window at `$8000` is fixed for the board's life.
    ///
    /// A board with no PRG bank register maps the whole window straight into
    /// the cartridge image, so a caller may read it directly instead of
    /// walking the bank decode on every instruction fetch.
    #[must_use]
    pub const fn prg_mapping_is_static(&self) -> bool {
        matches!(self, Self::Nrom)
    }

    /// Report whether nametable mirroring is fixed by the cartridge header.
    ///
    /// Boards with a mirroring register, board-selected mirroring, or an
    /// MMC5-style nametable source are excluded, so a caller may only cache
    /// the header value when this is true.
    #[must_use]
    pub const fn mirroring_is_static(&self) -> bool {
        !matches!(
            self,
            Self::Mmc1 { .. }
                | Self::Mmc3 { .. }
                | Self::Mmc5 { .. }
                | Self::Vrc2a { .. }
                | Self::Action53 { .. }
                | Self::Axrom { .. }
        )
    }

    /// Return the currently selected nametable mirroring mode.
    #[must_use]
    pub fn mirroring(&self, cartridge: &Cartridge) -> Mirroring {
        match self {
            Self::Mmc1 { control, .. } => {
                if cartridge.header.mirroring == Mirroring::FourScreen {
                    Mirroring::FourScreen
                } else {
                    match control & 0x03 {
                        0 => Mirroring::SingleScreenLower,
                        1 => Mirroring::SingleScreenUpper,
                        2 => Mirroring::Vertical,
                        _ => Mirroring::Horizontal,
                    }
                }
            }
            Self::Mmc3 { mirroring, .. }
            | Self::Mmc5 { mirroring, .. }
            | Self::Vrc2a { mirroring, .. }
            | Self::Action53 { mirroring, .. } => *mirroring,
            Self::Axrom { prg_bank } => {
                if prg_bank & 0x10 == 0 {
                    Mirroring::SingleScreenLower
                } else {
                    Mirroring::SingleScreenUpper
                }
            }
            _ => cartridge.header.mirroring,
        }
    }

    /// Read a nametable byte on an MMC5 board, or `None` on other boards.
    ///
    /// `$5105` gives each of the four tables its own source. Extended
    /// attribute mode and split-screen mode are not modeled.
    #[must_use]
    pub fn read_mmc5_nametable(&self, address: u16, ppu_ram: &[u8; 0x1000]) -> Option<u8> {
        let Self::Mmc5 {
            nametable_sources,
            exram_mode,
            exram,
            fill_tile,
            fill_attribute,
            ..
        } = self
        else {
            return None;
        };
        let (table, offset) = mmc5_nametable_position(address)?;
        Some(match nametable_sources[table] {
            page @ (0 | 1) => ppu_ram[usize::from(page) * 0x0400 + offset],
            2 if *exram_mode < 2 => exram[offset],
            2 => 0,
            _ if offset < 0x03C0 => *fill_tile,
            // The two color bits are copied to all four quadrants.
            _ => *fill_attribute * 0b0101_0101,
        })
    }

    /// Write a nametable byte on an MMC5 board. Returns whether the board
    /// handled the address.
    pub fn write_mmc5_nametable(
        &mut self,
        address: u16,
        ppu_ram: &mut [u8; 0x1000],
        value: u8,
    ) -> bool {
        let Self::Mmc5 {
            nametable_sources,
            exram_mode,
            exram,
            ..
        } = self
        else {
            return false;
        };
        let Some((table, offset)) = mmc5_nametable_position(address) else {
            return false;
        };
        match nametable_sources[table] {
            page @ (0 | 1) => ppu_ram[usize::from(page) * 0x0400 + offset] = value,
            2 if *exram_mode < 2 => exram[offset] = value,
            // Fill mode has no memory behind it.
            _ => {}
        }
        true
    }

    /// Observe a PPU address transition for mapper IRQ generation.
    pub fn on_ppu_address(&mut self, address: u16) {
        if let Self::Mmc5 {
            last_ppu_address,
            nametable_read_count,
            ppu_in_frame,
            scanline_counter,
            irq_counter_target,
            irq_pending,
            ..
        } = self
        {
            if (0x2000..=0x2FFF).contains(&address) && address == *last_ppu_address {
                *nametable_read_count = nametable_read_count.saturating_add(1);
            } else {
                *nametable_read_count = 0;
            }
            if (0x2000..=0x2FFF).contains(&address) && *nametable_read_count >= 2 {
                if !*ppu_in_frame {
                    *ppu_in_frame = true;
                    *scanline_counter = 0;
                } else if address & 0x03FF >= 0x03C0 {
                    *scanline_counter = scanline_counter.saturating_add(1);
                    if *scanline_counter == *irq_counter_target {
                        *irq_pending = true;
                    }
                }
            }
            *last_ppu_address = address;
            return;
        }
        let Self::Mmc3 {
            a12_high,
            a12_low_m2_edges,
            irq_latch,
            irq_counter,
            irq_reload,
            irq_enabled,
            irq_pending,
            rev_a,
            ..
        } = self
        else {
            return;
        };

        // The scanline counter is clocked by a rising edge of A12 that follows
        // at least three falling edges of M2 with A12 low. The filter keeps
        // the pattern fetches within one scanline from counting separately.
        let rising = address & 0x1000 != 0 && !*a12_high;
        *a12_high = address & 0x1000 != 0;
        if rising && std::mem::take(a12_low_m2_edges) >= MMC3_A12_FILTER_EDGES {
            clock_mmc3_irq(
                irq_latch,
                irq_counter,
                irq_reload,
                irq_enabled,
                irq_pending,
                *rev_a,
            );
        }
    }

    /// Advance mapper-local counters by one CPU cycle (one falling edge of M2).
    pub fn on_cpu_cycle(&mut self) {
        match self {
            Self::Mmc3 {
                a12_high: false,
                a12_low_m2_edges,
                ..
            } => *a12_low_m2_edges = (*a12_low_m2_edges + 1).min(MMC3_A12_FILTER_EDGES),
            Self::Mapper40 {
                irq_enabled: true,
                irq_pending,
                irq_counter,
                ..
            } if !*irq_pending => {
                *irq_counter = irq_counter.saturating_add(1).min(4096);
                *irq_pending = *irq_counter == 4096;
            }
            _ => {}
        }
    }

    /// Report whether the mapper is currently asserting its IRQ line.
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        matches!(
            self,
            Self::Mmc3 {
                irq_pending: true,
                ..
            } | Self::Mmc5 {
                irq_pending: true,
                irq_enabled: true,
                ..
            } | Self::Mapper40 {
                irq_pending: true,
                ..
            }
        )
    }

    fn prg_ram_disabled(&self) -> bool {
        matches!(self, Self::Mmc1 { prg_bank, .. } if prg_bank & 0x10 != 0)
    }

    fn mapper40_bank(&self) -> u8 {
        match self {
            Self::Mapper40 { prg_bank, .. } => *prg_bank,
            _ => unreachable!("Mapper 40 bank requested for another mapper"),
        }
    }
}

fn mmc5_register_read(
    address: u16,
    multiplier_a: u8,
    multiplier_b: u8,
    mapper: &MapperState,
) -> u8 {
    match address {
        0x5204 => match mapper {
            MapperState::Mmc5 {
                ppu_in_frame,
                irq_pending,
                ..
            } => (if *ppu_in_frame { 0x40 } else { 0 }) | (if *irq_pending { 0x80 } else { 0 }),
            _ => 0,
        },
        0x5205 => u16::from(multiplier_a)
            .wrapping_mul(u16::from(multiplier_b))
            .to_le_bytes()[0],
        0x5206 => u16::from(multiplier_a)
            .wrapping_mul(u16::from(multiplier_b))
            .to_le_bytes()[1],
        0x5C00..=0x5FFF => match mapper {
            MapperState::Mmc5 { exram, .. } => exram[usize::from(address - 0x5C00)],
            _ => 0,
        },
        _ => 0,
    }
}

fn mmc5_prg_ram_mapped(address: u16, prg_mode: u8, prg_banks: [u8; 5]) -> bool {
    if (0x6000..=0x7FFF).contains(&address) {
        return true;
    }
    if !(0x8000..=0xDFFF).contains(&address) {
        return false;
    }
    let slot = usize::from((address - 0x8000) / 0x2000);
    match prg_mode {
        0 => false,
        1 => slot < 2 && prg_banks[1] & 0x80 == 0,
        2 => (slot < 2 && prg_banks[1] & 0x80 == 0) || (slot == 2 && prg_banks[2] & 0x80 == 0),
        _ => match slot {
            0 => prg_banks[1] & 0x80 == 0,
            1 => prg_banks[2] & 0x80 == 0,
            2 => prg_banks[3] & 0x80 == 0,
            _ => false,
        },
    }
}

fn mmc5_prg_index(cartridge: &Cartridge, address: u16, mapper: &MapperState) -> usize {
    let MapperState::Mmc5 {
        prg_mode,
        prg_banks,
        ..
    } = mapper
    else {
        return usize::from(address - 0x8000);
    };
    let slot = usize::from((address - 0x8000) / 0x2000);
    let bank = match *prg_mode {
        0 => usize::from(prg_banks[4] & 0x7C) + slot,
        1 => {
            if slot < 2 {
                usize::from(prg_banks[1] & 0x7E) + slot
            } else {
                usize::from(prg_banks[4] & 0x7E) + slot - 2
            }
        }
        2 => match slot {
            0 | 1 => usize::from(prg_banks[1] & 0x7E) + slot,
            2 => usize::from(prg_banks[2] & 0x7F),
            _ => usize::from(prg_banks[4] & 0x7F),
        },
        _ => match slot {
            0 => usize::from(prg_banks[1] & 0x7F),
            1 => usize::from(prg_banks[2] & 0x7F),
            2 => usize::from(prg_banks[3] & 0x7F),
            _ => usize::from(prg_banks[4] & 0x7F),
        },
    };
    (bank % (cartridge.prg_rom.len() / 0x2000)) * 0x2000 + usize::from(address & 0x1FFF)
}

fn mmc5_chr_index(
    cartridge: &Cartridge,
    address: usize,
    chr_mode: u8,
    chr_banks: [u16; 12],
    chr_upper_bits: u8,
) -> usize {
    let bank_count = cartridge.chr_rom.len() / 0x0400;
    let slot = address / 0x0400;
    let bank = match chr_mode {
        0 => usize::from(chr_banks[7]) * 8 + slot,
        1 => {
            if slot < 4 {
                usize::from(chr_banks[3]) * 4 + slot
            } else {
                usize::from(chr_banks[7]) * 4 + slot - 4
            }
        }
        2 => {
            let register = [1, 3, 5, 7][slot / 2];
            usize::from(chr_banks[register]) * 2 + slot % 2
        }
        _ => usize::from(chr_banks[slot]),
    } | (usize::from(chr_upper_bits) << 8);
    (bank % bank_count) * 0x0400 + address % 0x0400
}

/// `$5105` sources equivalent to the header's mirroring.
fn mmc5_nametable_mapping(mirroring: Mirroring) -> [u8; 4] {
    match mirroring {
        Mirroring::Vertical | Mirroring::FourScreen => [0, 1, 0, 1],
        Mirroring::Horizontal => [0, 0, 1, 1],
        Mirroring::SingleScreenLower => [0; 4],
        Mirroring::SingleScreenUpper => [1; 4],
    }
}

fn mmc5_mirroring_from_sources(nametables: [u8; 4], fallback: Mirroring) -> Mirroring {
    if nametables == [0, 1, 0, 1] {
        Mirroring::Vertical
    } else if nametables == [0, 0, 1, 1] {
        Mirroring::Horizontal
    } else if nametables.iter().all(|entry| *entry == 0) {
        Mirroring::SingleScreenLower
    } else if nametables.iter().all(|entry| *entry == 1) {
        Mirroring::SingleScreenUpper
    } else {
        fallback
    }
}

fn vrc2_prg_index(cartridge: &Cartridge, address: u16, bank0: u8, bank1: u8) -> usize {
    let bank_count = cartridge.prg_rom.len() / 0x2000;
    let slot = usize::from((address - 0x8000) / 0x2000);
    let bank = match slot {
        0 => usize::from(bank0),
        1 => usize::from(bank1),
        2 => bank_count.saturating_sub(2),
        _ => bank_count.saturating_sub(1),
    } % bank_count;
    bank * 0x2000 + usize::from(address & 0x1FFF)
}

fn vrc2_chr_index(cartridge: &Cartridge, address: usize, low: [u8; 8], high: [u8; 8]) -> usize {
    let slot = address / 0x0400;
    let bank = (usize::from(low[slot]) | (usize::from(high[slot]) << 4)) >> 1;
    let bank_count = cartridge.chr_rom.len() / 0x0400;
    (bank % bank_count) * 0x0400 + address % 0x0400
}

fn write_vrc2_register(
    address: u16,
    value: u8,
    bank0: &mut u8,
    bank1: &mut u8,
    low: &mut [u8; 8],
    high: &mut [u8; 8],
    mirroring: &mut Mirroring,
) {
    let translated = (address & 0xFF00) | (((address & 1) << 1) | ((address >> 1) & 1));
    match translated {
        0x8000..=0x8006 => *bank0 = value & 0x1F,
        0x9000..=0x9003 => {
            *mirroring = match value & 1 {
                0 => Mirroring::Vertical,
                _ => Mirroring::Horizontal,
            };
        }
        0xA000..=0xA006 => *bank1 = value & 0x1F,
        0xB000..=0xE006 => {
            let register =
                ((((translated >> 12) & 0x07) - 3) * 2 + ((translated >> 1) & 1)) as usize;
            if translated & 1 == 0 {
                low[register] = value & 0x0F;
            } else {
                high[register] = value & 0x1F;
            }
        }
        _ => {}
    }
}

fn action53_prg_index(cartridge: &Cartridge, address: u16, bank0: u16, bank1: u16) -> usize {
    let bank_count = cartridge.prg_rom.len() / 0x4000;
    let bank = if address < 0xC000 {
        usize::from(bank0)
    } else {
        usize::from(bank1)
    } % bank_count;
    bank * 0x4000 + usize::from(address & 0x3FFF)
}

fn update_action53_banks(
    cartridge: &Cartridge,
    registers: [u8; 4],
    mirroring_bit: u8,
    bank0: &mut u16,
    bank1: &mut u16,
    chr_bank: &mut u8,
    mirroring: &mut Mirroring,
) {
    let mut mirroring_value = registers[2] & 0x03;
    if mirroring_value & 0x02 == 0 {
        mirroring_value = mirroring_bit;
    }
    *mirroring = match mirroring_value {
        0 => Mirroring::SingleScreenLower,
        1 => Mirroring::SingleScreenUpper,
        2 => Mirroring::Vertical,
        _ => Mirroring::Horizontal,
    };

    *chr_bank = registers[0] & 0x03;
    let game_size = usize::from((registers[2] & 0x30) >> 4);
    let prg_size = (registers[2] >> 3) & 1;
    let slot_select = (registers[2] >> 2) & 1;
    let prg_select = u16::from(registers[1] & 0x0F);
    let outer = u16::from(registers[3]) << 1;
    let outer_masks = [0x1FE, 0x1FC, 0x1F8, 0x1F0];
    let inner_masks = [0x01, 0x03, 0x07, 0x0F];
    if prg_size != 0 {
        let selected = (outer & outer_masks[game_size]) | (prg_select & inner_masks[game_size]);
        let fixed = (outer & 0x1FE) | u16::from(slot_select);
        if slot_select == 0 {
            *bank0 = selected;
            *bank1 = fixed;
        } else {
            *bank0 = fixed;
            *bank1 = selected;
        }
    } else {
        let selected = prg_select << 1;
        *bank0 = (outer & outer_masks[game_size]) | (selected & inner_masks[game_size]);
        *bank1 = (outer & outer_masks[game_size]) | ((selected | 1) & inner_masks[game_size]);
    }

    let bank_count = u16::try_from(cartridge.prg_rom.len() / 0x4000).unwrap_or(u16::MAX);
    if bank_count != 0 {
        *bank0 %= bank_count;
        *bank1 %= bank_count;
    }
}

fn require_exact_or_empty(
    size: usize,
    allowed: &[usize],
    label: &str,
) -> Result<(), CartridgeError> {
    if allowed.contains(&size) {
        Ok(())
    } else {
        Err(CartridgeError::CorruptedData(format!(
            "{label} must be one of {allowed:?} bytes, got {size}"
        )))
    }
}

fn require_multiple(
    size: usize,
    unit: usize,
    minimum: usize,
    label: &str,
) -> Result<(), CartridgeError> {
    if size >= minimum && size % unit == 0 {
        Ok(())
    } else {
        Err(CartridgeError::CorruptedData(format!(
            "{label} must be at least {minimum} bytes and a multiple of {unit}, got {size}"
        )))
    }
}

fn require_chr_size(cartridge: &Cartridge, unit: usize, label: &str) -> Result<(), CartridgeError> {
    if cartridge.chr_rom.is_empty() || cartridge.chr_rom.len() % unit == 0 {
        Ok(())
    } else {
        Err(CartridgeError::CorruptedData(format!(
            "{label} must be empty or a multiple of {unit} bytes, got {}",
            cartridge.chr_rom.len()
        )))
    }
}

fn nrom_prg_index(cartridge: &Cartridge, address: u16) -> usize {
    let offset = usize::from(address - 0x8000);
    if cartridge.prg_rom.len() == 0x4000 {
        offset % 0x4000
    } else {
        offset % cartridge.prg_rom.len()
    }
}

/// Map a Mapper 40 CPU address to a physical PRG-ROM index.
///
/// The helper is shared by runtime mapping and static analysis so the
/// debugger cannot silently decode a different bank layout from the CPU.
#[must_use]
pub fn mapper40_prg_index(address: u16, selected_bank: u8, cartridge: &Cartridge) -> Option<usize> {
    let (bank, offset) = match address {
        0x6000..=0x7FFF => (6, address - 0x6000),
        0x8000..=0x9FFF => (4, address - 0x8000),
        0xA000..=0xBFFF => (5, address - 0xA000),
        0xC000..=0xDFFF => (selected_bank & 0x07, address - 0xC000),
        0xE000..=0xFFFF => (7, address - 0xE000),
        _ => return None,
    };
    let index = usize::from(bank) * 0x2000 + usize::from(offset);
    (index < cartridge.prg_rom.len()).then_some(index)
}

/// Map an MMC1 CPU address to its physical 16 KiB PRG-ROM bank/index.
///
/// The helper is shared with static disassembly and ACE analysis. Keeping the
/// bank decode beside the runtime mapper prevents a diagnostic from silently
/// treating an MMC1 image as a flat NROM image.
#[must_use]
pub fn mmc1_prg_index(cartridge: &Cartridge, address: u16, control: u8, prg_bank: u8) -> usize {
    let bank_count = cartridge.prg_rom.len() / 0x4000;
    let mode = (control >> 2) & 0x03;
    if mode <= 1 {
        let bank_count_32k = (bank_count / 2).max(1);
        let bank = (usize::from(prg_bank & 0x0E) / 2) % bank_count_32k;
        return bank * 0x8000 + usize::from(address & 0x7FFF);
    }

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
}

fn mmc1_chr_index(
    cartridge: &Cartridge,
    address: usize,
    control: u8,
    chr_bank0: u8,
    chr_bank1: u8,
) -> usize {
    let bank_count_4k = cartridge.chr_rom.len() / 0x1000;
    if control & 0x10 == 0 {
        let bank = (usize::from(chr_bank0 & 0x1E) / 2) % (bank_count_4k / 2);
        bank * 0x2000 + address
    } else if address < 0x1000 {
        usize::from(chr_bank0) % bank_count_4k * 0x1000 + address
    } else {
        usize::from(chr_bank1) % bank_count_4k * 0x1000 + (address - 0x1000)
    }
}

fn mmc3_prg_index(
    cartridge: &Cartridge,
    address: u16,
    bank_registers: [u8; 8],
    prg_mode: bool,
) -> usize {
    let bank_count = cartridge.prg_rom.len() / 0x2000;
    let second_last = bank_count.saturating_sub(2);
    let last = bank_count.saturating_sub(1);
    let slot = usize::from((address - 0x8000) / 0x2000);
    let bank = if prg_mode {
        match slot {
            0 => second_last,
            1 => usize::from(bank_registers[7]) % bank_count,
            2 => usize::from(bank_registers[6]) % bank_count,
            _ => last,
        }
    } else {
        match slot {
            0 => usize::from(bank_registers[6]) % bank_count,
            1 => usize::from(bank_registers[7]) % bank_count,
            2 => second_last,
            _ => last,
        }
    };
    bank * 0x2000 + usize::from(address & 0x1FFF)
}

fn mmc3_chr_index(
    cartridge: &Cartridge,
    address: usize,
    bank_registers: [u8; 8],
    chr_inversion: bool,
) -> usize {
    let bank_count = cartridge.chr_rom.len() / 0x0400;
    let slot = address / 0x0400;
    let bank = if chr_inversion {
        match slot {
            0 => usize::from(bank_registers[2]),
            1 => usize::from(bank_registers[3]),
            2 => usize::from(bank_registers[4]),
            3 => usize::from(bank_registers[5]),
            4 => usize::from(bank_registers[0] & 0xFE),
            5 => usize::from(bank_registers[0] | 1),
            6 => usize::from(bank_registers[1] & 0xFE),
            _ => usize::from(bank_registers[1] | 1),
        }
    } else {
        match slot {
            0 => usize::from(bank_registers[0] & 0xFE),
            1 => usize::from(bank_registers[0] | 1),
            2 => usize::from(bank_registers[1] & 0xFE),
            3 => usize::from(bank_registers[1] | 1),
            4 => usize::from(bank_registers[2]),
            5 => usize::from(bank_registers[3]),
            6 => usize::from(bank_registers[4]),
            _ => usize::from(bank_registers[5]),
        }
    };
    (bank % bank_count) * 0x0400 + address % 0x0400
}

/// Mapper 0 / NROM cartridge implementation.
///
/// NROM has no bank registers: a 16 KiB PRG image is mirrored into both CPU
/// ROM windows, while a 32 KiB image is mapped linearly. CHR-RAM is allocated
/// when the header declares no CHR-ROM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapper0 {
    prg_rom: Vec<u8>,
    prg_ram: Vec<u8>,
    chr: Vec<u8>,
    chr_is_ram: bool,
    mirroring: Mirroring,
}

impl Mapper0 {
    /// Construct an NROM mapper from a parsed cartridge.
    pub fn from_cartridge(cartridge: &Cartridge) -> Result<Self, CartridgeError> {
        if cartridge.header.mapper != Self::mapper_type().id() {
            return Err(CartridgeError::UnsupportedMapper(cartridge.header.mapper));
        }
        if cartridge.prg_rom.len() < 16 * 1024 || cartridge.prg_rom.len() % (16 * 1024) != 0 {
            return Err(CartridgeError::CorruptedData(format!(
                "NROM PRG ROM must be at least 16 KiB and a multiple of 16 KiB, got {} bytes",
                cartridge.prg_rom.len()
            )));
        }
        if cartridge.chr_rom.len() > 8 * 1024 {
            return Err(CartridgeError::CorruptedData(format!(
                "NROM CHR ROM must be at most 8 KiB, got {} bytes",
                cartridge.chr_rom.len()
            )));
        }

        let chr_is_ram = cartridge.chr_rom.is_empty();
        let chr = if chr_is_ram {
            vec![0; cartridge.header.chr_ram_size.max(8 * 1024)]
        } else {
            cartridge.chr_rom.clone()
        };

        Ok(Self {
            prg_rom: cartridge.prg_rom.clone(),
            prg_ram: vec![0; cartridge.header.prg_ram_size.max(8 * 1024)],
            chr,
            chr_is_ram,
            mirroring: cartridge.header.mirroring,
        })
    }

    /// Return the mapper type implemented by this structure.
    #[must_use]
    pub const fn mapper_type() -> MapperType {
        MapperType::Nrom
    }

    /// Read-only access to the mapper's PRG RAM for snapshotting or tests.
    #[must_use]
    pub fn prg_ram(&self) -> &[u8] {
        &self.prg_ram
    }

    /// Mutable access to the mapper's PRG RAM for snapshot restoration.
    pub fn prg_ram_mut(&mut self) -> &mut [u8] {
        &mut self.prg_ram
    }

    /// Read-only access to CHR memory.
    #[must_use]
    pub fn chr(&self) -> &[u8] {
        &self.chr
    }

    /// Mutable access to CHR memory when the cartridge uses CHR-RAM.
    pub fn chr_mut(&mut self) -> Option<&mut [u8]> {
        self.chr_is_ram.then_some(&mut self.chr)
    }

    fn prg_index(&self, address: u16) -> Option<usize> {
        if !(0x8000..=0xFFFF).contains(&address) {
            return None;
        }
        let offset = usize::from(address - 0x8000);
        Some(if self.prg_rom.len() == 16 * 1024 {
            offset % (16 * 1024)
        } else {
            offset
        })
    }
}

/// Interface contract for memory mapping between the NES bus and cartridge memory.
pub trait Mapper: Send + Sync {
    /// Map CPU read at `$6000-$FFFF` to PRG-RAM or PRG-ROM data.
    fn read_prg(&self, address: u16) -> u8;

    /// Handle CPU write at `$6000-$FFFF` (e.g. PRG-RAM write or mapper registers).
    fn write_prg(&mut self, address: u16, value: u8);

    /// Map PPU read at `$0000-$1FFF` to pattern table memory (CHR-ROM or CHR-RAM).
    fn read_chr(&self, address: u16) -> u8;

    /// Map PPU write at `$0000-$1FFF` to pattern table memory (when CHR-RAM is present).
    fn write_chr(&mut self, address: u16, value: u8);

    /// Query the active nametable mirroring mode.
    fn mirroring(&self) -> Mirroring;
}

impl Mapper for Mapper0 {
    fn read_prg(&self, address: u16) -> u8 {
        if (0x6000..=0x7FFF).contains(&address) {
            return self.prg_ram[usize::from(address - 0x6000) % self.prg_ram.len()];
        }
        self.prg_index(address)
            .map_or(0, |index| self.prg_rom[index])
    }

    fn write_prg(&mut self, address: u16, value: u8) {
        if (0x6000..=0x7FFF).contains(&address) {
            let index = usize::from(address - 0x6000) % self.prg_ram.len();
            self.prg_ram[index] = value;
        }
    }

    fn read_chr(&self, address: u16) -> u8 {
        self.chr[usize::from(address & 0x1FFF) % self.chr.len()]
    }

    fn write_chr(&mut self, address: u16, value: u8) {
        if self.chr_is_ram {
            let index = usize::from(address & 0x1FFF) % self.chr.len();
            self.chr[index] = value;
        }
    }

    fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}
