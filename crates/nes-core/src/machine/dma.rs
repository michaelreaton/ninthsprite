//! The 2A03's two DMA units.
//!
//! Behavior follows <https://www.nesdev.org/wiki/DMA>. CPU cycles alternate
//! between *get* cycles, on which DMA may read, and *put* cycles, on which it
//! may write. A unit takes the bus by halting the CPU on one of its read
//! cycles, and the halted CPU repeats that read on every cycle no unit uses.
//!
//! Each cycle, every active unit either works off its fixed overhead or asks
//! for the bus, and sample fetches win over sprite transfers. The documented
//! costs (513 or 514 cycles for sprites, 3 or 4 for a sample byte, 1 to 3 for
//! a sample byte that overlaps sprites) all follow from that rule.

use super::{
    ApuRegion, BusAccess, BusAccessKind, CpuBus, DmcTraceKind, MachineBus, PPU_DOTS_PER_SCANLINE,
};
use crate::apu::DmcRequest;

/// Cycles a sample fetch spends before it can read: halt, then dummy.
const SAMPLE_OVERHEAD: u8 = 2;
/// Cycles a sprite transfer spends before it can read: halt.
const SPRITE_OVERHEAD: u8 = 1;
const SPRITE_BYTES: u16 = 256;

/// A sample-byte fetch that has halted the CPU.
#[derive(Clone, Copy)]
struct SampleFetch {
    overhead: u8,
    /// Playback stopped too late to prevent the halt, so the unit lets go of
    /// the bus after its overhead without reading.
    aborted: bool,
}

/// A sprite transfer that has halted the CPU.
#[derive(Clone, Copy)]
struct SpriteTransfer {
    overhead: u8,
    page: u8,
    stored: u16,
    /// Byte read on a get cycle and not yet written.
    held: Option<u8>,
}

/// Use of the bus on one halted cycle.
#[derive(Clone, Copy)]
enum BusUse {
    FetchSample,
    ReadSprite,
    WriteSprite(u8),
    RepeatCpuRead,
}

impl MachineBus<'_> {
    /// Return whether a DMA unit wants to halt the CPU's next read.
    #[inline]
    pub(super) fn dma_requested(&self) -> bool {
        *self.oam_dma_pending || self.apu.dmc_request().is_some()
    }

    /// Hold the CPU's read of `cpu_address` until no DMA unit needs the bus.
    pub(super) fn run_dma(&mut self, cpu_address: u16) {
        let mut sample: Option<SampleFetch> = None;
        let mut sprites: Option<SpriteTransfer> = None;
        let deferral_allowed = self.defer_ppu_dots;
        let started = self.timing.cpu_cycles;
        self.cpu_halted_by_dma = true;

        loop {
            if sample.is_none() {
                sample = self.apu.take_dmc_request().map(|request| match request {
                    DmcRequest::Fetch => SampleFetch {
                        overhead: SAMPLE_OVERHEAD,
                        aborted: false,
                    },
                    DmcRequest::Aborted => SampleFetch {
                        overhead: 1,
                        aborted: true,
                    },
                });
            }
            if std::mem::take(self.oam_dma_pending) {
                // The sprite evaluator shares OAM with the transfer, so dots
                // may only run late while the beam stays off the picture.
                self.sync_ppu();
                self.defer_ppu_dots = deferral_allowed && self.sprite_dma_ends_before_rendering();
                sprites = Some(SpriteTransfer {
                    overhead: SPRITE_OVERHEAD,
                    page: *self.oam_dma_page,
                    stored: 0,
                    held: None,
                });
            }
            if sample.is_none() && sprites.is_none() {
                break;
            }

            let bus_use = self.arbitrate_dma(sample, sprites);
            self.begin_timed_cpu_cycle();
            match bus_use {
                BusUse::FetchSample => {
                    self.fetch_sample_byte(cpu_address);
                    sample = None;
                }
                BusUse::ReadSprite => {
                    if let Some(unit) = &mut sprites {
                        let address = u16::from(unit.page) << 8 | unit.stored;
                        unit.held = Some(self.dma_read(address, cpu_address));
                    }
                }
                BusUse::WriteSprite(value) => {
                    self.write_oam_data(value);
                    self.accesses.push(BusAccess {
                        address: 0x2004,
                        value,
                        kind: BusAccessKind::Write,
                    });
                    if let Some(unit) = &mut sprites {
                        unit.held = None;
                        unit.stored += 1;
                    }
                }
                BusUse::RepeatCpuRead => {
                    let _ = self.read(cpu_address);
                }
            }
            self.finish_timed_cpu_cycle();

            if let Some(unit) = &mut sample {
                unit.overhead = unit.overhead.saturating_sub(1);
            }
            if let Some(unit) = &mut sprites {
                unit.overhead = unit.overhead.saturating_sub(1);
            }
            sample = sample.filter(|unit| !unit.aborted || unit.overhead > 0);
            if sprites.is_some_and(|unit| unit.stored == SPRITE_BYTES) {
                sprites = None;
                *self.oam_dma_index = SPRITE_BYTES;
                if self.defer_ppu_dots != deferral_allowed {
                    self.sync_ppu();
                    self.defer_ppu_dots = deferral_allowed;
                }
            }
        }

        self.cpu_halted_by_dma = false;
        let elapsed = self.timing.cpu_cycles.saturating_sub(started);
        self.dma_cycles = self
            .dma_cycles
            .saturating_add(u16::try_from(elapsed).unwrap_or(u16::MAX));
    }

    /// Decide who drives the bus on the next cycle.
    fn arbitrate_dma(
        &self,
        sample: Option<SampleFetch>,
        sprites: Option<SpriteTransfer>,
    ) -> BusUse {
        // The cycle about to run has the next number, and odd cycles are gets.
        let get = self.timing.cpu_cycles & 1 == 0;
        if get && sample.is_some_and(|unit| unit.overhead == 0) {
            return BusUse::FetchSample;
        }
        match sprites.filter(|unit| unit.overhead == 0) {
            Some(SpriteTransfer {
                held: Some(value), ..
            }) if !get => BusUse::WriteSprite(value),
            Some(SpriteTransfer { held: None, .. }) if get => BusUse::ReadSprite,
            _ => BusUse::RepeatCpuRead,
        }
    }

    fn fetch_sample_byte(&mut self, cpu_address: u16) {
        let address = self.apu.dmc.current_address;
        let value = self.dma_read(address, cpu_address);
        let irq_before = self.apu.dmc_irq;
        self.apu.supply_dmc_byte(value);
        self.record_dmc_event(DmcTraceKind::DmaRead, address, value);
        if !irq_before && self.apu.dmc_irq {
            self.record_dmc_event(DmcTraceKind::Irq, 0, 1);
        }
    }

    /// Read a byte for a DMA unit while the CPU is halted at `cpu_address`.
    ///
    /// The 2A03 selects its internal registers from the low five bits of the
    /// address on its bus but the upper eleven bits of the CPU's own address.
    /// While the CPU is halted reading `$4000-$401F`, a DMA read can therefore
    /// also hit an internal register; at any other time it cannot reach them.
    fn dma_read(&mut self, address: u16, cpu_address: u16) -> u8 {
        let outside = if (0x4000..=0x401F).contains(&address) {
            *self.cpu_open_bus
        } else {
            self.read(address)
        };
        if cpu_address & 0xFFE0 != 0x4000 {
            return outside;
        }
        match 0x4000 | (address & 0x001F) {
            // The status register is read inside the chip, which ignores the
            // external data bus.
            0x4015 => self.read(0x4015),
            // The pad drives the low five bits at the same time as the DMA
            // source, and a low level wins. The 2A07 does not do this.
            select @ (0x4016 | 0x4017) if self.apu_region == ApuRegion::Ntsc => {
                outside & (self.read(select) | 0xE0)
            }
            _ => outside,
        }
    }

    /// Return whether a sprite transfer starting now must finish before the
    /// PPU next renders.
    fn sprite_dma_ends_before_rendering(&self) -> bool {
        // 514 cycles plus a few for overlapping sample fetches, at up to 16
        // dots per 5 cycles.
        const MAX_TRANSFER_DOTS: u32 = 530 * 16 / 5;

        let pre_render = self.pre_render_scanline();
        if !(240..pre_render).contains(&self.ppu.scanline) {
            return false;
        }
        let lines = u32::from(pre_render - self.ppu.scanline);
        let remaining = lines * u32::from(PPU_DOTS_PER_SCANLINE) - u32::from(self.ppu.dot);
        remaining >= MAX_TRANSFER_DOTS
    }
}
