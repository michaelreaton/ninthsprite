//! Complete, fixed-layout, copyable NES system state contract.

use crate::apu::ApuState;
use crate::controller::ControllerState;
use crate::sprite_eval::SpriteEvaluator;
use crate::timing::TimingState;
use nes_cartridge::MapperState;

/// Internal 2A03 6502 CPU register and execution state.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuState {
    /// Program counter.
    pub pc: u16,
    /// Stack pointer (offset in page $0100-$01FF).
    pub sp: u8,
    /// Accumulator register.
    pub a: u8,
    /// X index register.
    pub x: u8,
    /// Y index register.
    pub y: u8,
    /// Processor status flags register (NV_BDIZC).
    pub status: u8,
    /// Total CPU cycles elapsed.
    pub cycles: u64,
    /// Number of completed instructions.
    pub instructions: u64,
    /// Opcode currently being executed or most recently completed.
    pub current_opcode: u8,
    /// Set when a halting undocumented opcode such as KIL is executed.
    pub halted: bool,
}

impl CpuState {
    /// Initial power-on state for 2A03 CPU.
    #[must_use]
    pub const fn power_on() -> Self {
        Self {
            pc: 0x0000,
            sp: 0xFD,
            a: 0x00,
            x: 0x00,
            y: 0x00,
            status: 0x24, // IRQ disabled, reserved bit set
            cycles: 0,
            instructions: 0,
            current_opcode: 0,
            halted: false,
        }
    }
}

impl Default for CpuState {
    fn default() -> Self {
        Self::power_on()
    }
}

/// Internal 2C02 PPU register and rendering state.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PpuState {
    /// PPUCTRL register (`$2000`).
    pub ctrl: u8,
    /// PPUMASK register (`$2001`).
    pub mask: u8,
    /// PPUSTATUS register (`$2002`).
    pub status: u8,
    /// Internal rendering enable latch. The PPUMASK bits take effect on the
    /// following PPU dot, rather than immediately at the CPU write.
    pub rendering_enabled: bool,
    /// OAMADDR register (`$2003`).
    pub oam_addr: u8,
    /// Current VRAM address / scrolling register (15 bits).
    pub v: u16,
    /// Temporary VRAM address / top-left starting address (15 bits).
    pub t: u16,
    /// VRAM address captured by the second `$2006` write while the PPU's
    /// internal address update is still propagating.
    pub pending_vram_address: u16,
    /// Remaining PPU-dot delay before `pending_vram_address` becomes `v`.
    pub vram_address_delay: u8,
    /// Fine X scroll (3 bits).
    pub fine_x: u8,
    /// Horizontal/vertical VRAM address captured at the start of the current
    /// visible scanline. The renderer uses this stable value while the live
    /// `v` register advances through tile fetch time.
    pub render_line_v: u16,
    /// First / second write latch toggle.
    pub write_latch: bool,
    /// Buffered read byte for `$2007` PPUDATA reads.
    pub data_read_buffer: u8,
    /// Remaining PPU-dot window in which a second `$2007` read is ignored.
    /// The 2C02 exposes the previous open-bus value and does not advance the
    /// VRAM address during this short back-to-back-read interval.
    pub data_port_recovery_dots: u8,
    /// Object Attribute Memory (256 bytes for 64 sprites).
    pub oam: [u8; 256],
    /// Internal OAM copy buffer used by rendering-time `$2004` reads.
    ///
    /// During visible scanlines the PPU does not expose the primary OAM array
    /// while sprite evaluation/tile loading is active. It returns the byte
    /// currently held by this internal bus instead.
    pub oam_copy_buffer: u8,
    /// Secondary OAM used by the per-scanline sprite evaluation unit.
    pub secondary_oam: [u8; 32],
    /// Sprite evaluation unit; `oam_addr` is its address counter.
    pub sprite_eval: SpriteEvaluator,
    /// Internal palette memory indices (32 bytes).
    pub palette_ram: [u8; 32],
    /// Current scanline, including the pre-render line at 261.
    pub scanline: u16,
    /// Current dot within the scanline.
    pub dot: u16,
    /// Completed frame count.
    pub frame: u64,
    /// PPU data-bus value used for open-bus reads.
    pub open_bus: u8,
    /// Per-bit PPU open-bus decay counters in PPU dots.
    pub open_bus_decay: [u32; 8],
    /// Latched NMI request for the CPU.
    pub nmi_pending: bool,
    /// CPU-side NMI request latched by the edge detector. It is distinct from
    /// the PPU output level and from the visible VBlank status bit.
    pub nmi_cpu_pending: bool,
    /// One-CPU-cycle delayed copy of `nmi_cpu_pending`. The 2A03 consumes an
    /// edge only after the signal has survived the next φ2 sample.
    pub nmi_cpu_pending_previous: bool,
    /// NMI output level observed at the preceding CPU-cycle sample.
    pub nmi_line_previous: bool,
    /// NMI edge already sampled by the CPU before the current instruction.
    /// A PPUSTATUS read can clear the still-visible PPU line, but it cannot
    /// retract an interrupt that the CPU has already accepted.
    pub nmi_accepted: bool,
    /// Number of completed CPU instructions to wait before sampling a newly
    /// asserted NMI line. The real CPU samples interrupt edges at an
    /// instruction boundary rather than in the middle of a bus access.
    pub nmi_delay: u8,
    /// Current PPU NMI output level (`VBlank && PPUCTRL.NMI`).
    pub nmi_line: bool,
    /// Whether the pending NMI came from enabling NMI while VBlank was already
    /// asserted. That edge is only valid while the PPU output remains high;
    /// a pre-render clear before the CPU samples it suppresses the request.
    pub nmi_pending_from_enable: bool,
    /// Whether a `$2002` read landed on the VBlank-set race boundary and must
    /// suppress the upcoming VBlank flag/NMI edge for this frame.
    pub vblank_set_suppressed: bool,
    /// PPU-dot propagation delay between a natural VBlank NMI edge and the
    /// edge latch visible to the CPU.
    pub nmi_edge_delay_dots: u8,
    /// Background pattern low-byte shift register used by the visible pixel
    /// pipeline.
    pub background_pattern_shift_low: u16,
    /// Background pattern high-byte shift register used by the visible pixel
    /// pipeline.
    pub background_pattern_shift_high: u16,
    /// Nametable tile fetched for the next background tile.
    pub background_next_tile: u8,
    /// Attribute-table palette offset fetched for the next background tile.
    pub background_next_palette: u8,
    /// Pattern low byte fetched for the next background tile.
    pub background_next_pattern_low: u8,
    /// Pattern high byte fetched for the next background tile.
    pub background_next_pattern_high: u8,
    /// Palette offset for the tile currently entering the shifters.
    pub background_current_palette: u8,
    /// Palette offset for the tile preceding the current tile.
    pub background_previous_palette: u8,
    /// Previous-dot rendering enable state. Hardware scroll increments use
    /// this one-dot-delayed value when `$2001` changes during rendering.
    pub previous_rendering_enabled: bool,
    /// Number of sprites copied to secondary OAM for the active scanline.
    pub sprite_count: u8,
    /// Whether sprite zero was copied into the active secondary-OAM set.
    pub sprite_zero_visible: bool,
    /// Primary OAM bytes latched for the sprite renderers of the current
    /// scanline. Sprite evaluation selects the following scanline while the
    /// current scanline is being drawn, so rendering cannot read
    /// `secondary_oam` directly after dot 0 clears it.
    pub sprite_render_oam: [u8; 32],
    /// Number of sprites latched for the current scanline's renderer.
    pub sprite_render_count: u8,
    /// Whether the first latched sprite is the sprite-zero candidate for the
    /// current scanline.
    pub sprite_render_zero_visible: bool,
}

impl PpuState {
    const POWER_ON: Self = Self {
        ctrl: 0x00,
        mask: 0x00,
        status: 0x00,
        rendering_enabled: false,
        oam_addr: 0x00,
        v: 0x0000,
        t: 0x0000,
        pending_vram_address: 0x0000,
        vram_address_delay: 0,
        fine_x: 0,
        render_line_v: 0,
        write_latch: false,
        data_read_buffer: 0x00,
        data_port_recovery_dots: 0,
        oam: [0u8; 256],
        oam_copy_buffer: 0xFF,
        secondary_oam: [0xFFu8; 32],
        sprite_eval: SpriteEvaluator::new(),
        palette_ram: [0u8; 32],
        scanline: 0,
        dot: 0,
        frame: 0,
        open_bus: 0,
        open_bus_decay: [0; 8],
        nmi_pending: false,
        nmi_cpu_pending: false,
        nmi_cpu_pending_previous: false,
        nmi_line_previous: false,
        nmi_accepted: false,
        nmi_delay: 0,
        nmi_line: false,
        nmi_pending_from_enable: false,
        vblank_set_suppressed: false,
        nmi_edge_delay_dots: 0,
        background_pattern_shift_low: 0,
        background_pattern_shift_high: 0,
        background_next_tile: 0,
        background_next_palette: 0,
        background_next_pattern_low: 0,
        background_next_pattern_high: 0,
        background_current_palette: 0,
        background_previous_palette: 0,
        previous_rendering_enabled: false,
        sprite_count: 0,
        sprite_zero_visible: false,
        sprite_render_oam: [0xFFu8; 32],
        sprite_render_count: 0,
        sprite_render_zero_visible: false,
    };

    /// Initial power-on state for 2C02 PPU.
    #[must_use]
    pub const fn power_on() -> Self {
        Self::POWER_ON
    }
}

impl Default for PpuState {
    fn default() -> Self {
        Self::power_on()
    }
}

/// Deterministic, clonable, fixed-layout system state.
///
/// Contains all mutable RAM, registers, controller latches, and timing counters.
/// Immutable cartridge bytes and rendering sinks live outside this structure.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NesState {
    /// CPU register state.
    pub cpu: CpuState,
    /// PPU register and local memory state.
    pub ppu: PpuState,
    /// 2 KiB internal console work RAM (`$0000-$07FF`, mirrored to `$1FFF`).
    pub ram: [u8; 0x0800],
    /// 4 KiB internal/four-screen CIRAM backing storage for nametables.
    pub ppu_ram: [u8; 0x1000],
    /// 8 KiB cartridge PRG RAM (`$6000-$7FFF`).
    pub prg_ram: [u8; 0x2000],
    /// 8 KiB cartridge CHR-RAM backing storage when the cartridge has no CHR-ROM.
    pub chr_ram: [u8; 0x2000],
    /// CPU-visible APU registers, frame-counter timing, and IRQ latches.
    pub apu: ApuState,
    /// Mutable cartridge mapper registers and IRQ latches.
    pub mapper: MapperState,
    /// CPU data-bus open-bus value.
    pub cpu_open_bus: u8,
    /// OAM DMA source page requested through the DMA register.
    pub oam_dma_page: u8,
    /// Current OAM DMA byte index.
    pub oam_dma_index: u16,
    /// True while OAM DMA service is pending.
    pub oam_dma_pending: bool,
    /// Standard controller register state.
    pub controller: ControllerState,
    /// Sub-cycle and frame timing state.
    pub timing: TimingState,
}

impl NesState {
    /// Initialize a fresh power-on NES machine state.
    #[must_use]
    pub const fn power_on() -> Self {
        Self {
            cpu: CpuState::power_on(),
            ppu: PpuState::power_on(),
            ram: [0u8; 0x0800],
            ppu_ram: [0u8; 0x1000],
            prg_ram: [0u8; 0x2000],
            chr_ram: [0u8; 0x2000],
            apu: ApuState::power_on(),
            mapper: MapperState::Nrom,
            cpu_open_bus: 0,
            oam_dma_page: 0,
            oam_dma_index: 0,
            oam_dma_pending: false,
            controller: ControllerState::power_on(),
            timing: TimingState::power_on(),
        }
    }

    /// Reset internal RAM buffers to zero.
    pub fn clear_ram(&mut self) {
        self.ram = [0u8; 0x0800];
        self.ppu_ram = [0u8; 0x1000];
        self.prg_ram = [0u8; 0x2000];
        self.chr_ram = [0u8; 0x2000];
        self.apu = ApuState::power_on();
        self.cpu_open_bus = 0;
        self.oam_dma_page = 0;
        self.oam_dma_index = 0;
        self.oam_dma_pending = false;
    }
}

impl Default for NesState {
    fn default() -> Self {
        Self::power_on()
    }
}
