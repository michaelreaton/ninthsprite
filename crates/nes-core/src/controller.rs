//! Standard NES controller definitions, bitflags, and input legality policies.

/// Bit masks for standard NES controller buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControllerButton;

impl ControllerButton {
    /// Button A (bit 0).
    pub const A: u8 = 1 << 0;
    /// Button B (bit 1).
    pub const B: u8 = 1 << 1;
    /// Select button (bit 2).
    pub const SELECT: u8 = 1 << 2;
    /// Start button (bit 3).
    pub const START: u8 = 1 << 3;
    /// D-Pad Up (bit 4).
    pub const UP: u8 = 1 << 4;
    /// D-Pad Down (bit 5).
    pub const DOWN: u8 = 1 << 5;
    /// D-Pad Left (bit 6).
    pub const LEFT: u8 = 1 << 6;
    /// D-Pad Right (bit 7).
    pub const RIGHT: u8 = 1 << 7;
}

/// Legality verification policy for speedrun / search replay streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegalityMode {
    /// Enforce the physical standard NES controller constraint: opposing
    /// D-pad directions (Left+Right or Up+Down) may not be pressed together.
    ///
    /// The A, B, Select, and Start buttons are independent physical switches,
    /// so their combinations remain legal. This is also the mode used by
    /// default replay and search construction.
    StrictNoContradictoryDirections,
    /// Allow all raw hardware button mask combinations.
    Permissive,
}

impl Default for LegalityMode {
    /// Physical-controller validation is the safe default for newly-created
    /// search and recording configurations.  Raw contradictory masks remain
    /// available only when a caller explicitly selects `Permissive`.
    fn default() -> Self {
        Self::StrictNoContradictoryDirections
    }
}

impl LegalityMode {
    /// Alias that makes the physical-controller intent explicit at call sites.
    pub const PHYSICAL_CONTROLLER: Self = Self::StrictNoContradictoryDirections;

    /// Validate button state against this policy. Returns `true` if valid.
    #[must_use]
    pub const fn is_valid(self, buttons: u8) -> bool {
        match self {
            Self::StrictNoContradictoryDirections => {
                let has_lr = (buttons & ControllerButton::LEFT != 0)
                    && (buttons & ControllerButton::RIGHT != 0);
                let has_ud = (buttons & ControllerButton::UP != 0)
                    && (buttons & ControllerButton::DOWN != 0);
                !has_lr && !has_ud
            }
            Self::Permissive => true,
        }
    }
}

/// Mutable controller hardware register shift state.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ControllerState {
    /// Latched button states for port 1.
    pub port1_buttons: u8,
    /// Shift register contents for serial reading port 1.
    pub port1_shift: u8,
    /// Latched button states for port 2.
    pub port2_buttons: u8,
    /// Shift register contents for serial reading port 2.
    pub port2_shift: u8,
    /// Strobe bit latch status written to `$4016`.
    pub strobe: bool,
    /// Pending `$4016` value waiting for the controller bus write edge.
    pub pending_strobe_value: u8,
    /// Remaining CPU clocks before the pending strobe becomes visible.
    pub pending_strobe_delay: u8,
}

impl ControllerState {
    /// Power-on controller state.
    #[must_use]
    pub const fn power_on() -> Self {
        Self {
            port1_buttons: 0,
            port1_shift: 0,
            port2_buttons: 0,
            port2_shift: 0,
            strobe: false,
            pending_strobe_value: 0,
            pending_strobe_delay: 0,
        }
    }

    /// Set current button input for controller port 1.
    pub fn set_port1_buttons(&mut self, buttons: u8) {
        self.port1_buttons = buttons;
        if self.strobe {
            self.port1_shift = buttons;
        }
    }

    /// Set current button input for controller port 2.
    pub fn set_port2_buttons(&mut self, buttons: u8) {
        self.port2_buttons = buttons;
        if self.strobe {
            self.port2_shift = buttons;
        }
    }

    /// Write to controller strobe register `$4016`.
    pub fn write_strobe(&mut self, val: u8) {
        self.apply_strobe(val);
    }

    /// Queue a CPU write to `$4016`.
    ///
    /// The 2A03 updates its OUT pins once per APU cycle, at the start of a put
    /// cycle, so the controllers see the write one CPU cycle after a write on
    /// a get cycle and two after a write on a put cycle.
    pub fn queue_strobe(&mut self, val: u8, cpu_cycle: u64) {
        self.pending_strobe_value = val;
        self.pending_strobe_delay = if cpu_cycle & 1 == 0 { 2 } else { 1 };
    }

    /// Advance the controller's delayed write pipeline by one CPU clock.
    pub fn clock_cpu_cycle(&mut self) {
        if self.pending_strobe_delay == 0 {
            return;
        }
        self.pending_strobe_delay -= 1;
        if self.pending_strobe_delay == 0 {
            let value = self.pending_strobe_value;
            self.apply_strobe(value);
        }
    }

    fn apply_strobe(&mut self, val: u8) {
        let prev_strobe = self.strobe;
        self.strobe = (val & 0x01) != 0;
        if self.strobe || prev_strobe {
            self.port1_shift = self.port1_buttons;
            self.port2_shift = self.port2_buttons;
        }
    }

    /// Read serial bit from controller port 1 (`$4016`).
    pub fn read_port1(&mut self) -> u8 {
        if self.strobe {
            return self.port1_buttons & 0x01;
        }
        let bit = self.port1_shift & 0x01;
        self.port1_shift = (self.port1_shift >> 1) | 0x80;
        bit
    }

    /// Read serial bit from controller port 2 (`$4017`).
    pub fn read_port2(&mut self) -> u8 {
        if self.strobe {
            return self.port2_buttons & 0x01;
        }
        let bit = self.port2_shift & 0x01;
        self.port2_shift = (self.port2_shift >> 1) | 0x80;
        bit
    }
}

impl Default for ControllerState {
    fn default() -> Self {
        Self::power_on()
    }
}
