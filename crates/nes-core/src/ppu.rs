//! Headless PPU output primitives and the NTSC master palette.

use crate::timing::{SCREEN_HEIGHT, SCREEN_WIDTH};

/// Initial PPU palette profile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PpuPowerOnProfile {
    /// Generic deterministic power-on state with cleared palette RAM.
    #[default]
    Generic,
    /// The hardware-specific palette table used by Blargg's 2005 fixture.
    ///
    /// The fixture documents that this table is probably unique to the
    /// author's NES, so it is opt-in and never inferred for ordinary ROMs.
    BlarggPalette,
}

impl PpuPowerOnProfile {
    /// Return the initial 32-byte palette contents for this profile.
    #[must_use]
    pub const fn palette(self) -> [u8; 32] {
        match self {
            Self::Generic => [0; 32],
            Self::BlarggPalette => [
                0x09, 0x01, 0x00, 0x01, 0x00, 0x02, 0x02, 0x0D, 0x08, 0x10, 0x08, 0x24, 0x00, 0x00,
                0x04, 0x2C, 0x09, 0x01, 0x34, 0x03, 0x00, 0x04, 0x00, 0x14, 0x08, 0x3A, 0x00, 0x02,
                0x00, 0x20, 0x2C, 0x08,
            ],
        }
    }
}

/// One indexed-color 256×240 NES frame.
///
/// Pixels contain the PPU palette entry after emphasis bits have been
/// removed. Keeping the framebuffer indexed makes it cheap to hash for tests
/// and leaves RGB conversion to a presentation adapter.
#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameBuffer {
    /// Palette-indexed visible pixels in row-major order.
    pub pixels: Box<[u8]>,
    /// Optional raw PPU palette indices, including emphasis bits, for an
    /// exact video-oracle capture. Normal emulation leaves this unallocated.
    tv_pixels: Option<Box<[u16]>>,
    /// Completed-frame snapshot retained only when exact video capture is
    /// enabled. CPU instructions can continue past the PPU frame boundary
    /// before a caller regains control; without this snapshot the first
    /// pixels of the next frame would overwrite the just-completed oracle.
    completed_tv_pixels: Option<Box<[u16]>>,
    /// Color emphasis at the start of each scanline: bit 0 red, bit 1 green,
    /// bit 2 blue.
    pub line_emphasis: Box<[u8]>,
    /// Frame number associated with the last completed visible frame.
    pub frame: u64,
}

impl FrameBuffer {
    /// Construct a cleared framebuffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pixels: vec![0; SCREEN_WIDTH * SCREEN_HEIGHT].into_boxed_slice(),
            tv_pixels: None,
            completed_tv_pixels: None,
            line_emphasis: vec![0; SCREEN_HEIGHT].into_boxed_slice(),
            frame: 0,
        }
    }

    /// Clear every pixel to one palette entry.
    pub fn clear(&mut self, color: u8) {
        self.pixels.fill(color & 0x3F);
        if let Some(tv_pixels) = self.tv_pixels.as_mut() {
            tv_pixels.fill(u16::from(color & 0x3F));
        }
        if let Some(tv_pixels) = self.completed_tv_pixels.as_mut() {
            tv_pixels.fill(u16::from(color & 0x3F));
        }
    }

    /// Enable exact raw-palette video capture for a conformance or debugger
    /// consumer. The ordinary indexed framebuffer remains available and the
    /// extra 16-bit buffer is allocated only for callers that request it.
    pub fn enable_tv_capture(&mut self) {
        if self.tv_pixels.is_none() {
            self.tv_pixels = Some(vec![0; SCREEN_WIDTH * SCREEN_HEIGHT].into_boxed_slice());
        }
    }

    /// Return whether raw-palette video capture is enabled.
    #[must_use]
    pub const fn tv_capture_enabled(&self) -> bool {
        self.tv_pixels.is_some()
    }

    /// Borrow the raw PPU palette indices when exact video capture is enabled.
    #[must_use]
    pub fn tv_pixels(&self) -> Option<&[u16]> {
        self.tv_pixels.as_deref()
    }

    /// Borrow the most recently completed raw video frame, if one has been
    /// captured. This is distinct from `tv_pixels()`, which is the live
    /// framebuffer currently being drawn.
    #[must_use]
    pub fn completed_tv_pixels(&self) -> Option<&[u16]> {
        self.completed_tv_pixels.as_deref()
    }

    /// Snapshot the live exact frame at the PPU frame boundary. The ordinary
    /// indexed path intentionally avoids this allocation; conformance and
    /// debugger callers opt into it with `enable_tv_capture()`.
    pub fn complete_frame(&mut self) {
        let Some(tv_pixels) = self.tv_pixels.as_deref() else {
            return;
        };
        if let Some(completed) = self.completed_tv_pixels.as_mut() {
            completed.copy_from_slice(tv_pixels);
        } else {
            self.completed_tv_pixels = Some(tv_pixels.to_vec().into_boxed_slice());
        }
    }

    /// Report whether the exact video-oracle capture is allocated.
    ///
    /// Normal emulation leaves it unallocated, so the renderer can skip
    /// deriving the emphasis-carrying TV value that [`Self::set_pixel`] would
    /// discard.
    #[must_use]
    pub const fn captures_tv_pixels(&self) -> bool {
        self.tv_pixels.is_some()
    }

    /// Store a visible pixel in both the compact indexed and optional exact
    /// video surfaces. The TV value is only retained by the exact capture.
    pub fn set_pixel(&mut self, index: usize, color: u8, tv_color: u16) {
        self.pixels[index] = color & 0x3F;
        if let Some(tv_pixels) = self.tv_pixels.as_mut() {
            tv_pixels[index] = tv_color;
        }
    }

    /// Return one visible pixel, or `None` when the coordinate is outside the
    /// visible 256×240 region.
    #[must_use]
    pub fn pixel(&self, x: usize, y: usize) -> Option<u8> {
        if x < SCREEN_WIDTH && y < SCREEN_HEIGHT {
            Some(self.pixels[y * SCREEN_WIDTH + x])
        } else {
            None
        }
    }

    /// Borrow the packed indexed pixels without allocating.
    #[must_use]
    pub fn as_pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Convert one NES palette index to the canonical NTSC RGB triplet.
    #[must_use]
    pub const fn rgb(color: u8) -> [u8; 3] {
        NTSC_PALETTE[(color & 0x3F) as usize]
    }

    /// Convert a palette index to RGB on a line with color emphasis.
    ///
    /// Emphasizing a color darkens the other two. The factor is the measured
    /// attenuation given at <https://www.nesdev.org/wiki/NTSC_video>.
    #[must_use]
    pub fn rgb_with_emphasis(color: u8, emphasis: u8) -> [u8; 3] {
        let mut rgb = Self::rgb(color);
        for (channel, value) in rgb.iter_mut().enumerate() {
            for bit in 0..3 {
                if bit != channel && emphasis & (1 << bit) != 0 {
                    *value = u8::try_from(u32::from(*value) * 746 / 1000).unwrap_or(u8::MAX);
                }
            }
        }
        rgb
    }

    /// Copy the indexed framebuffer into an RGB byte slice.
    ///
    /// The destination must be exactly three bytes per visible pixel. The
    /// method returns `false` for any other length and leaves the slice alone.
    pub fn write_rgb(&self, destination: &mut [u8]) -> bool {
        if destination.len() != self.pixels.len() * 3 {
            return false;
        }
        for (index, color) in self.pixels.iter().copied().enumerate() {
            let rgb = Self::rgb(color);
            let base = index * 3;
            destination[base..base + 3].copy_from_slice(&rgb);
        }
        true
    }
}

impl Default for FrameBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// Canonical NTSC palette used by the indexed framebuffer.
pub const NTSC_PALETTE: [[u8; 3]; 64] = [
    [84, 84, 84],
    [0, 30, 116],
    [8, 16, 144],
    [48, 0, 136],
    [68, 0, 100],
    [92, 0, 48],
    [84, 4, 0],
    [60, 24, 0],
    [32, 42, 0],
    [8, 58, 0],
    [0, 64, 0],
    [0, 60, 0],
    [0, 50, 60],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [152, 150, 152],
    [8, 76, 196],
    [48, 50, 236],
    [92, 30, 228],
    [136, 20, 176],
    [160, 20, 100],
    [152, 34, 32],
    [120, 60, 0],
    [84, 90, 0],
    [40, 114, 0],
    [8, 124, 0],
    [0, 118, 40],
    [0, 102, 120],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [236, 238, 236],
    [76, 154, 236],
    [120, 124, 236],
    [176, 98, 236],
    [228, 84, 236],
    [236, 88, 180],
    [236, 106, 100],
    [212, 136, 32],
    [160, 170, 0],
    [116, 196, 0],
    [76, 208, 32],
    [56, 204, 108],
    [56, 180, 204],
    [60, 60, 60],
    [0, 0, 0],
    [0, 0, 0],
    [236, 238, 236],
    [168, 204, 236],
    [188, 188, 236],
    [212, 178, 236],
    [236, 174, 236],
    [236, 174, 212],
    [236, 180, 176],
    [228, 196, 144],
    [204, 210, 120],
    [180, 222, 120],
    [168, 226, 144],
    [152, 226, 180],
    [160, 214, 228],
    [160, 162, 160],
    [0, 0, 0],
    [0, 0, 0],
];
