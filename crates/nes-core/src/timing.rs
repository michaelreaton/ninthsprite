//! Timing definitions, master clock ratios, and NTSC scanline constants.

/// NTSC Master Clock frequency in Hz (~21.477272 MHz).
pub const NTSC_MASTER_CLOCK_HZ: u64 = 21_477_272;

/// Master clock cycles per CPU cycle (divider 12 for NTSC).
pub const MASTER_CYCLES_PER_CPU: u64 = 12;

/// Master clock cycles per PPU dot/cycle (divider 4 for NTSC).
pub const MASTER_CYCLES_PER_PPU: u64 = 4;

/// PPU dots per CPU cycle on NTSC (3:1 ratio).
pub const PPU_DOTS_PER_CPU_CYCLE: u64 = 3;

/// Total scanlines per NTSC frame (0 to 261).
pub const SCANLINES_PER_NTSC_FRAME: u16 = 262;

/// Total PPU dots (clock cycles) per scanline (0 to 340).
pub const PPU_DOTS_PER_SCANLINE: u16 = 341;

/// Total visible screen width in pixels.
pub const SCREEN_WIDTH: usize = 256;

/// Total visible screen height in pixels.
pub const SCREEN_HEIGHT: usize = 240;

/// Post-render dummy scanline index.
pub const POST_RENDER_SCANLINE: u16 = 240;

/// Scanline where VBlank flag is set and NMI may trigger.
pub const VBLANK_START_SCANLINE: u16 = 241;

/// Pre-render scanline index.
pub const PRE_RENDER_SCANLINE: u16 = 261;

/// High-precision mutable timing counters for deterministic simulation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TimingState {
    /// Cumulative CPU cycles executed.
    pub cpu_cycles: u64,
    /// Cumulative PPU dots/cycles executed.
    pub ppu_dots: u64,
    /// Completed frame count.
    pub frame_count: u64,
    /// Current scanline (0..=261).
    pub scanline: u16,
    /// Current dot within scanline (0..=340).
    pub dot: u16,
    /// Flag indicating whether the current frame is an odd frame.
    pub is_odd_frame: bool,
    /// PAL CPU/PPU ratio remainder. NTSC leaves this at zero; PAL advances
    /// one extra PPU dot on the fifth CPU cycle.
    pub ppu_region_phase: u8,
}

impl TimingState {
    /// Initial power-on timing state.
    #[must_use]
    pub const fn power_on() -> Self {
        Self {
            cpu_cycles: 0,
            ppu_dots: 0,
            frame_count: 0,
            scanline: 0,
            dot: 0,
            is_odd_frame: false,
            ppu_region_phase: 0,
        }
    }
}

impl Default for TimingState {
    fn default() -> Self {
        Self::power_on()
    }
}
