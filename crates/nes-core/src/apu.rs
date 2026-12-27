//! Deterministic 2A03 APU channel, frame-counter, and DMC state.
//!
//! The state here deliberately contains no platform audio handles. It models
//! CPU-visible registers, channel timers, envelopes, length counters, and the
//! DMC's memory-request boundary. A host audio adapter can consume
//! [`ApuState::sample`] values without changing emulator determinism.

const LENGTH_TABLE: [u8; 32] = [
    10, 254, 20, 2, 40, 4, 80, 6, 160, 8, 60, 10, 14, 12, 26, 14, 12, 16, 24, 18, 48, 20, 96, 22,
    192, 24, 72, 26, 16, 28, 32, 30,
];

const NOISE_PERIODS: [u16; 16] = [
    4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1_016, 2_034, 4_068,
];

const DMC_PERIODS: [u16; 16] = [
    428, 380, 340, 320, 286, 254, 226, 214, 190, 160, 142, 128, 106, 84, 72, 54,
];

const DMC_PERIODS_PAL: [u16; 16] = [
    398, 354, 316, 298, 276, 236, 210, 198, 176, 148, 132, 118, 98, 78, 66, 50,
];

/// CPU-region timing profile used by the APU frame counter.
///
/// The channel divider tables are different on PAL hardware. Keeping this
/// profile explicit lets test ROMs and replay metadata select the intended
/// silicon without changing the default NTSC behavior of existing callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApuRegion {
    /// NTSC 2A03 timing.
    Ntsc,
    /// PAL 2A07 timing.
    Pal,
}

const TRIANGLE_SEQUENCE: [u8; 32] = [
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    13, 14, 15,
];

/// Mutable state for one pulse channel.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PulseState {
    /// Duty sequence selection.
    pub duty: u8,
    /// Current duty sequence position.
    pub duty_step: u8,
    /// Envelope loop / length-counter halt flag.
    pub halt: bool,
    /// Halt value waiting to be committed after the current APU clock.
    pub pending_halt: bool,
    /// Constant-volume mode flag.
    pub constant_volume: bool,
    /// Envelope period or constant volume.
    pub volume: u8,
    /// Envelope divider.
    pub envelope_divider: u8,
    /// Envelope decay level.
    pub envelope_decay: u8,
    /// Envelope restart latch.
    pub envelope_start: bool,
    /// Sweep enabled flag.
    pub sweep_enabled: bool,
    /// Sweep period.
    pub sweep_period: u8,
    /// Sweep negate flag.
    pub sweep_negate: bool,
    /// Sweep shift count.
    pub sweep_shift: u8,
    /// Sweep divider.
    pub sweep_divider: u8,
    /// Sweep reload latch.
    pub sweep_reload: bool,
    /// Eleven-bit timer period.
    pub timer_period: u16,
    /// Current pulse timer.
    pub timer: u16,
    /// Remaining length-counter ticks.
    pub length_counter: u8,
    /// Length value waiting to be committed after the current APU run.
    pub length_reload_value: u8,
    /// Previous counter value used to preserve a simultaneous decrement.
    pub length_reload_previous: u8,
    /// Whether a length reload is pending.
    pub length_reload_pending: bool,
}

impl PulseState {
    const fn power_on() -> Self {
        Self {
            duty: 0,
            duty_step: 0,
            halt: false,
            pending_halt: false,
            constant_volume: false,
            volume: 0,
            envelope_divider: 0,
            envelope_decay: 0,
            envelope_start: false,
            sweep_enabled: false,
            sweep_period: 0,
            sweep_negate: false,
            sweep_shift: 0,
            sweep_divider: 0,
            sweep_reload: false,
            timer_period: 0,
            timer: 0,
            length_counter: 0,
            length_reload_value: 0,
            length_reload_previous: 0,
            length_reload_pending: false,
        }
    }

    fn envelope_volume(&self) -> u8 {
        if self.constant_volume {
            self.volume
        } else {
            self.envelope_decay
        }
    }

    /// Timer reload value in CPU cycles. The pulse timers count APU cycles,
    /// which are two CPU cycles long.
    const fn cpu_period(&self) -> u16 {
        self.timer_period * 2 + 1
    }

    /// Period the sweep unit is aiming for. Pulse 1 negates with one's
    /// complement, so it lands one lower than pulse 2.
    const fn sweep_target(&self, is_first: bool) -> u16 {
        let change = self.timer_period >> self.sweep_shift;
        if self.sweep_negate {
            self.timer_period
                .saturating_sub(change + if is_first { 1 } else { 0 })
        } else {
            self.timer_period + change
        }
    }

    /// Return whether the sweep unit is silencing the channel, which it does
    /// even while disabled.
    const fn sweep_mutes(&self) -> bool {
        self.timer_period < 8
            || !self.sweep_negate
                && self.timer_period + (self.timer_period >> self.sweep_shift) > 0x7FF
    }

    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.cpu_period();
            self.duty_step = (self.duty_step + 1) & 7;
        } else {
            self.timer -= 1;
        }
    }

    fn clock_timer_batch(&mut self, cycles: u16) {
        let period = self.cpu_period();
        let advances = advance_timer(&mut self.timer, period, cycles);
        self.duty_step = self
            .duty_step
            .wrapping_add(u8::try_from(advances & 7).unwrap_or_default())
            & 7;
    }

    fn clock_envelope(&mut self) {
        if self.envelope_start {
            self.envelope_start = false;
            self.envelope_decay = 15;
            self.envelope_divider = self.volume;
        } else if self.envelope_divider == 0 {
            self.envelope_divider = self.volume;
            if self.envelope_decay == 0 {
                if self.halt {
                    self.envelope_decay = 15;
                }
            } else {
                self.envelope_decay -= 1;
            }
        } else {
            self.envelope_divider -= 1;
        }
    }

    fn clock_length(&mut self) {
        if !self.halt && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    fn clock_sweep(&mut self, is_first: bool) {
        if self.sweep_divider == 0
            && self.sweep_enabled
            && self.sweep_shift > 0
            && !self.sweep_mutes()
        {
            self.timer_period = self.sweep_target(is_first);
        }
        if self.sweep_divider == 0 || self.sweep_reload {
            self.sweep_divider = self.sweep_period;
            self.sweep_reload = false;
        } else {
            self.sweep_divider -= 1;
        }
    }

    fn output(&self) -> u8 {
        const DUTY: [[bool; 8]; 4] = [
            [false, true, false, false, false, false, false, false],
            [false, true, true, false, false, false, false, false],
            [false, true, true, true, true, false, false, false],
            [true, false, false, true, true, true, true, true],
        ];
        if self.length_counter == 0
            || self.sweep_mutes()
            || !DUTY[usize::from(self.duty)][usize::from(self.duty_step)]
        {
            0
        } else {
            self.envelope_volume()
        }
    }
}

impl Default for PulseState {
    fn default() -> Self {
        Self::power_on()
    }
}

/// Mutable state for the triangle channel.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TriangleState {
    /// Control flag that also halts the length counter.
    pub control: bool,
    /// Triangle control value waiting to be committed after the current APU
    /// clock. The length/linear units sample the old value on a coincident
    /// frame-counter edge.
    pub pending_control: bool,
    /// Seven-bit linear-counter reload value.
    pub linear_reload_value: u8,
    /// Current linear-counter value.
    pub linear_counter: u8,
    /// Linear-counter reload latch.
    pub linear_reload: bool,
    /// Eleven-bit timer period.
    pub timer_period: u16,
    /// Current triangle timer.
    pub timer: u16,
    /// Current waveform phase.
    pub sequence_step: u8,
    /// Remaining length-counter ticks.
    pub length_counter: u8,
    /// Length value waiting to be committed after the current APU run.
    pub length_reload_value: u8,
    /// Previous counter value used to preserve a simultaneous decrement.
    pub length_reload_previous: u8,
    /// Whether a length reload is pending.
    pub length_reload_pending: bool,
}

impl TriangleState {
    const fn power_on() -> Self {
        Self {
            control: false,
            pending_control: false,
            linear_reload_value: 0,
            linear_counter: 0,
            linear_reload: false,
            timer_period: 0,
            timer: 0,
            sequence_step: 0,
            length_counter: 0,
            length_reload_value: 0,
            length_reload_previous: 0,
            length_reload_pending: false,
        }
    }

    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.timer_period;
            if self.length_counter > 0 && self.linear_counter > 0 {
                self.sequence_step = (self.sequence_step + 1) & 31;
            }
        } else {
            self.timer -= 1;
        }
    }

    fn clock_timer_batch(&mut self, cycles: u16) {
        let advances = advance_timer(&mut self.timer, self.timer_period, cycles);
        if self.length_counter > 0 && self.linear_counter > 0 {
            self.sequence_step = self
                .sequence_step
                .wrapping_add(u8::try_from(advances & 31).unwrap_or_default())
                & 31;
        }
    }

    fn clock_linear(&mut self) {
        if self.linear_reload {
            self.linear_counter = self.linear_reload_value;
        } else if self.linear_counter > 0 {
            self.linear_counter -= 1;
        }
        if !self.control {
            self.linear_reload = false;
        }
    }

    fn clock_length(&mut self) {
        if !self.control && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    /// Current level. A halted triangle holds its level instead of dropping to
    /// zero.
    fn output(&self) -> u8 {
        TRIANGLE_SEQUENCE[usize::from(self.sequence_step)]
    }
}

impl Default for TriangleState {
    fn default() -> Self {
        Self::power_on()
    }
}

/// Mutable state for the noise channel.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NoiseState {
    /// Envelope loop / length-counter halt flag.
    pub halt: bool,
    /// Halt value waiting to be committed after the current APU clock.
    pub pending_halt: bool,
    /// Constant-volume mode flag.
    pub constant_volume: bool,
    /// Envelope period or constant volume.
    pub volume: u8,
    /// Envelope divider.
    pub envelope_divider: u8,
    /// Envelope decay level.
    pub envelope_decay: u8,
    /// Envelope restart latch.
    pub envelope_start: bool,
    /// Selects the short or long feedback tap.
    pub mode: bool,
    /// Noise timer reload value: the period in CPU cycles, less one.
    pub timer_period: u16,
    /// Current noise timer.
    pub timer: u16,
    /// Fifteen-bit linear-feedback shift register.
    pub shift_register: u16,
    /// Remaining length-counter ticks.
    pub length_counter: u8,
    /// Length value waiting to be committed after the current APU run.
    pub length_reload_value: u8,
    /// Previous counter value used to preserve a simultaneous decrement.
    pub length_reload_previous: u8,
    /// Whether a length reload is pending.
    pub length_reload_pending: bool,
}

impl NoiseState {
    const fn power_on() -> Self {
        Self {
            halt: false,
            pending_halt: false,
            constant_volume: false,
            volume: 0,
            envelope_divider: 0,
            envelope_decay: 0,
            envelope_start: false,
            mode: false,
            timer_period: NOISE_PERIODS[0] - 1,
            timer: NOISE_PERIODS[0] - 1,
            shift_register: 1,
            length_counter: 0,
            length_reload_value: 0,
            length_reload_previous: 0,
            length_reload_pending: false,
        }
    }

    fn envelope_volume(&self) -> u8 {
        if self.constant_volume {
            self.volume
        } else {
            self.envelope_decay
        }
    }

    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.timer_period;
            let tap = if self.mode { 6 } else { 1 };
            let feedback = (self.shift_register ^ (self.shift_register >> tap)) & 1;
            self.shift_register >>= 1;
            self.shift_register |= feedback << 14;
        } else {
            self.timer -= 1;
        }
    }

    fn clock_timer_batch(&mut self, cycles: u16) {
        let advances = advance_timer(&mut self.timer, self.timer_period, cycles);
        let tap = if self.mode { 6 } else { 1 };
        if self.shift_register < 0x8000 {
            self.shift_register = advance_noise_shift(self.shift_register, tap, advances);
            return;
        }
        for _ in 0..advances {
            let feedback = (self.shift_register ^ (self.shift_register >> tap)) & 1;
            self.shift_register >>= 1;
            self.shift_register |= feedback << 14;
        }
    }

    fn clock_envelope(&mut self) {
        if self.envelope_start {
            self.envelope_start = false;
            self.envelope_decay = 15;
            self.envelope_divider = self.volume;
        } else if self.envelope_divider == 0 {
            self.envelope_divider = self.volume;
            if self.envelope_decay == 0 {
                if self.halt {
                    self.envelope_decay = 15;
                }
            } else {
                self.envelope_decay -= 1;
            }
        } else {
            self.envelope_divider -= 1;
        }
    }

    fn clock_length(&mut self) {
        if !self.halt && self.length_counter > 0 {
            self.length_counter -= 1;
        }
    }

    fn output(&self) -> u8 {
        if self.length_counter == 0 || self.shift_register & 1 != 0 {
            0
        } else {
            self.envelope_volume()
        }
    }
}

impl Default for NoiseState {
    fn default() -> Self {
        Self::power_on()
    }
}

/// Progress of a DMC sample fetch. See <https://www.nesdev.org/wiki/DMA>.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DmcFetch {
    /// No fetch is wanted.
    Idle,
    /// The channel was just enabled and will ask for the bus shortly.
    Scheduled {
        /// CPU cycles until the request.
        cycles: u8,
    },
    /// The channel wants the bus on the next CPU read.
    Ready,
    /// The channel stopped too late to avoid halting the CPU, but will not
    /// read. The request lapses if the CPU is writing.
    Aborted,
}

/// A DMC request for the CPU bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmcRequest {
    /// Halt the CPU and fetch a sample byte.
    Fetch,
    /// Halt the CPU for one cycle without fetching.
    Aborted,
}

/// Mutable state for the delta-modulation channel.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmcState {
    /// IRQ-enable flag from `$4010`.
    pub irq_enabled: bool,
    /// Loop-at-end flag from `$4010`.
    pub loop_flag: bool,
    /// DMC rate-table index.
    pub rate_index: u8,
    /// Seven-bit output level from `$4011`.
    pub output_level: u8,
    /// Current DMC timer.
    pub timer: u16,
    /// Current sample address.
    pub sample_address: u16,
    /// Current sample length.
    pub sample_length: u16,
    /// Address of the next DMC byte to fetch.
    pub current_address: u16,
    /// Bytes remaining in the current sample.
    pub bytes_remaining: u16,
    /// One-byte sample buffer.
    pub sample_buffer: u8,
    /// Whether the sample buffer is empty.
    pub sample_buffer_empty: bool,
    /// Eight-bit output shift register.
    pub shift_register: u8,
    /// Bits remaining in the output shift register.
    pub bits_remaining: u8,
    /// Whether the output unit is currently emitting silence because it has
    /// not yet loaded a byte into the shift register.
    pub silence: bool,
    /// State of the sample fetch the channel is asking for.
    pub fetch: DmcFetch,
    /// CPU cycles since playback last stopped, saturating at
    /// [`DmcState::STOP_SETTLED`].
    pub cycles_since_stop: u8,
}

impl DmcState {
    /// Age after which a stop can no longer interfere with a fetch.
    const STOP_SETTLED: u8 = 3;

    const fn power_on() -> Self {
        Self {
            irq_enabled: false,
            loop_flag: false,
            rate_index: 0,
            output_level: 0,
            // The output unit runs on get cycles, so its first clock falls on
            // an odd CPU cycle.
            timer: DMC_PERIODS[0] - 2,
            sample_address: 0xC000,
            sample_length: 1,
            current_address: 0xC000,
            bytes_remaining: 0,
            sample_buffer: 0,
            sample_buffer_empty: true,
            shift_register: 0,
            bits_remaining: 8,
            silence: true,
            fetch: DmcFetch::Idle,
            cycles_since_stop: Self::STOP_SETTLED,
        }
    }

    fn reload_sample(&mut self) {
        self.current_address = self.sample_address;
        self.bytes_remaining = self.sample_length;
    }

    /// Return whether the channel cannot ask for the CPU bus until software
    /// restarts it.
    pub(crate) fn is_quiet(&self) -> bool {
        self.bytes_remaining == 0
            && self.fetch == DmcFetch::Idle
            && self.cycles_since_stop == Self::STOP_SETTLED
    }

    /// Handle a `$4015` write that enables the channel.
    ///
    /// If the sample buffer is empty the first fetch halts the CPU three or
    /// four cycles after the write, always on a get cycle.
    fn start(&mut self, cpu_cycle: u64) {
        if self.bytes_remaining > 0 {
            return;
        }
        self.reload_sample();
        if self.sample_buffer_empty {
            let write_on_get = cpu_cycle & 1 != 0;
            self.fetch = DmcFetch::Scheduled {
                cycles: if write_on_get { 3 } else { 2 },
            };
        }
    }

    /// Handle a `$4015` write that disables the channel.
    fn stop(&mut self) {
        if self.bytes_remaining > 0 {
            self.bytes_remaining = 0;
            self.cycles_since_stop = 0;
        }
        if matches!(self.fetch, DmcFetch::Scheduled { .. }) {
            self.fetch = DmcFetch::Idle;
        }
    }

    /// Advance the fetch request by one CPU cycle.
    fn clock_fetch(&mut self) {
        self.cycles_since_stop = (self.cycles_since_stop + 1).min(Self::STOP_SETTLED);
        self.fetch = match self.fetch {
            DmcFetch::Scheduled { cycles: 1 } => DmcFetch::Ready,
            DmcFetch::Scheduled { cycles } => DmcFetch::Scheduled { cycles: cycles - 1 },
            // An aborted fetch only halts the CPU if it can do so at once.
            DmcFetch::Aborted => DmcFetch::Idle,
            other => other,
        };
    }

    /// Store a fetched byte. Returns whether it ended the sample.
    fn supply(&mut self, value: u8) -> bool {
        self.sample_buffer = value;
        self.sample_buffer_empty = false;
        if self.bytes_remaining == 0 {
            // Playback was stopped after the fetch was committed.
            return false;
        }
        self.current_address = match self.current_address {
            0xFFFF => 0x8000,
            address => address + 1,
        };
        self.bytes_remaining -= 1;
        if self.bytes_remaining > 0 {
            return false;
        }
        if self.loop_flag {
            self.reload_sample();
            return false;
        }
        self.cycles_since_stop = 0;
        true
    }

    /// Move the buffered byte to the shift register at the end of an output
    /// cycle, and ask for the next one.
    fn begin_output_cycle(&mut self) {
        self.bits_remaining = 8;
        self.silence = self.sample_buffer_empty;
        if self.sample_buffer_empty {
            return;
        }
        self.shift_register = self.sample_buffer;
        self.sample_buffer_empty = true;
        if self.bytes_remaining > 0 {
            self.fetch = DmcFetch::Ready;
        } else if self.cycles_since_stop < Self::STOP_SETTLED {
            // Playback stopped within the last APU cycle, which is too late
            // to keep the fetch unit from halting the CPU.
            self.fetch = DmcFetch::Aborted;
        }
    }

    fn clock_timer(&mut self, region: ApuRegion) {
        if self.timer == 0 {
            let periods = match region {
                ApuRegion::Ntsc => &DMC_PERIODS,
                ApuRegion::Pal => &DMC_PERIODS_PAL,
            };
            self.timer = periods[usize::from(self.rate_index & 0x0F)] - 1;
            self.clock_output_unit();
        } else {
            self.timer -= 1;
        }
    }

    fn clock_timer_batch(&mut self, cycles: u16, region: ApuRegion) {
        let periods = match region {
            ApuRegion::Ntsc => &DMC_PERIODS,
            ApuRegion::Pal => &DMC_PERIODS_PAL,
        };
        let period = periods[usize::from(self.rate_index & 0x0F)] - 1;
        let advances = advance_timer(&mut self.timer, period, cycles);
        for _ in 0..advances {
            self.clock_output_unit();
        }
    }

    fn clock_output_unit(&mut self) {
        if self.bits_remaining > 0 {
            if !self.silence {
                // A step that would leave the seven-bit range is skipped.
                if self.shift_register & 1 != 0 {
                    if self.output_level <= 125 {
                        self.output_level += 2;
                    }
                } else if self.output_level >= 2 {
                    self.output_level -= 2;
                }
                self.shift_register >>= 1;
            }
            self.bits_remaining -= 1;
        }
        if self.bits_remaining == 0 {
            self.begin_output_cycle();
        }
    }
}

impl Default for DmcState {
    fn default() -> Self {
        Self::power_on()
    }
}

/// Mutable CPU-visible APU state.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ApuState {
    /// Channel and timer registers at `$4000-$4013`.
    pub registers: [u8; 0x14],
    /// Channel enable bits written through `$4015`.
    pub status: u8,
    /// Frame-counter mode and interrupt-inhibit bits from `$4017`.
    pub frame_counter: u8,
    /// CPU cycles elapsed in the current frame-counter sequence.
    pub frame_cycle: u32,
    /// Current frame-counter step in the NTSC sequencer.
    pub frame_step: u8,
    /// Value waiting to become effective after the `$4017` write delay.
    pub frame_counter_pending_value: u8,
    /// Remaining CPU cycles before a pending `$4017` write takes effect.
    pub frame_counter_write_delay: u8,
    /// Four-step frame-counter IRQ latch.
    pub frame_irq: bool,
    /// CPU IRQ-source state for the frame counter. `$4015` clears this line
    /// immediately, while the status latch remains visible until the next
    /// APU cycle.
    pub frame_irq_line: bool,
    /// Deferred `$4015` frame-latch clear, applied on the next APU cycle.
    pub frame_irq_clear_pending: bool,
    /// DMC IRQ latch.
    pub dmc_irq: bool,
    /// First pulse channel state.
    pub pulse1: PulseState,
    /// Second pulse channel state.
    pub pulse2: PulseState,
    /// Triangle channel state.
    pub triangle: TriangleState,
    /// Noise channel state.
    pub noise: NoiseState,
    /// Delta-modulation channel state.
    pub dmc: DmcState,
}

impl ApuState {
    /// Initial power-on state for the 2A03 APU registers and channels.
    #[must_use]
    pub const fn power_on() -> Self {
        Self {
            registers: [0; 0x14],
            status: 0,
            frame_counter: 0,
            frame_cycle: 0,
            frame_step: 0,
            frame_counter_pending_value: 0,
            frame_counter_write_delay: 3,
            frame_irq: false,
            frame_irq_line: false,
            frame_irq_clear_pending: false,
            dmc_irq: false,
            pulse1: PulseState::power_on(),
            pulse2: PulseState::power_on(),
            triangle: TriangleState::power_on(),
            noise: NoiseState::power_on(),
            dmc: DmcState::power_on(),
        }
    }

    /// Reset the APU after a reset-button transition while retaining the
    /// frame-counter mode and DMC sample-address/length registers. The NES
    /// rewrites `$4017` with the previous mode (but clears IRQ inhibit) and
    /// reinitializes the channel units; it does not behave like a fresh power
    /// cycle for those retained latches.
    pub fn soft_reset(&mut self) {
        let frame_mode = self.frame_counter & 0x80;
        let sample_address = self.dmc.sample_address;
        let sample_length = self.dmc.sample_length;
        let triangle_control = self.triangle.control;
        let triangle_reload_value = self.triangle.linear_reload_value;
        *self = Self::power_on();
        self.frame_counter = frame_mode;
        self.frame_counter_pending_value = frame_mode;
        self.frame_counter_write_delay = 3;
        self.dmc.sample_address = sample_address;
        self.dmc.sample_length = sample_length;
        // The triangle's linear-counter control latch is not cleared by the
        // reset-button transition. This is observable when software writes
        // `$4008` before requesting reset and then reloads `$400B` afterward.
        self.triangle.control = triangle_control;
        self.triangle.pending_control = triangle_control;
        self.triangle.linear_reload_value = triangle_reload_value;
    }

    /// Write a CPU-visible APU register.
    pub fn write_register(&mut self, address: u16, value: u8) {
        self.write_register_at(address, value, 0);
    }

    /// Write a CPU-visible APU register with the current CPU-cycle parity.
    ///
    /// `$4017` is not an ordinary latch: the sequencer reset takes effect
    /// three or four CPU cycles after the write depending on whether the
    /// write occurred during an APU cycle.  The machine bus supplies the
    /// cycle timestamp; standalone APU users use the deterministic even-cycle
    /// default exposed by [`Self::write_register`].
    // Keep all register side effects adjacent so the CPU-visible address map
    // can be audited against the hardware specification in one dispatch.
    #[allow(clippy::too_many_lines)]
    pub fn write_register_at(&mut self, address: u16, value: u8, cpu_cycle: u64) {
        match address {
            0x4000..=0x4013 => {
                self.registers[usize::from(address - 0x4000)] = value;
                match address {
                    0x4000 => write_pulse_control(&mut self.pulse1, value),
                    0x4001 => write_pulse_sweep(&mut self.pulse1, value),
                    0x4002 => {
                        self.pulse1.timer_period =
                            (self.pulse1.timer_period & 0x0700) | u16::from(value);
                    }
                    0x4003 => write_pulse_high(&mut self.pulse1, value, self.status & 0x01 != 0),
                    0x4004 => write_pulse_control(&mut self.pulse2, value),
                    0x4005 => write_pulse_sweep(&mut self.pulse2, value),
                    0x4006 => {
                        self.pulse2.timer_period =
                            (self.pulse2.timer_period & 0x0700) | u16::from(value);
                    }
                    0x4007 => write_pulse_high(&mut self.pulse2, value, self.status & 0x02 != 0),
                    0x4008 => {
                        self.triangle.pending_control = value & 0x80 != 0;
                        self.triangle.linear_reload_value = value & 0x7F;
                    }
                    0x400A => {
                        self.triangle.timer_period =
                            (self.triangle.timer_period & 0x0700) | u16::from(value);
                    }
                    0x400B => {
                        self.triangle.timer_period =
                            (self.triangle.timer_period & 0x00FF) | (u16::from(value & 0x07) << 8);
                        if self.status & 0x04 != 0 {
                            self.triangle.length_reload_value =
                                LENGTH_TABLE[usize::from(value >> 3)];
                            self.triangle.length_reload_previous = self.triangle.length_counter;
                            self.triangle.length_reload_pending = true;
                        }
                        self.triangle.linear_reload = true;
                    }
                    0x400C => {
                        self.noise.pending_halt = value & 0x20 != 0;
                        self.noise.constant_volume = value & 0x10 != 0;
                        self.noise.volume = value & 0x0F;
                    }
                    0x400E => {
                        self.noise.mode = value & 0x80 != 0;
                        self.noise.timer_period = NOISE_PERIODS[usize::from(value & 0x0F)] - 1;
                    }
                    0x400F => {
                        if self.status & 0x08 != 0 {
                            self.noise.length_reload_value = LENGTH_TABLE[usize::from(value >> 3)];
                            self.noise.length_reload_previous = self.noise.length_counter;
                            self.noise.length_reload_pending = true;
                        }
                        self.noise.envelope_start = true;
                    }
                    0x4010 => {
                        self.dmc.irq_enabled = value & 0x80 != 0;
                        self.dmc.loop_flag = value & 0x40 != 0;
                        self.dmc.rate_index = value & 0x0F;
                        if !self.dmc.irq_enabled {
                            self.dmc_irq = false;
                        }
                    }
                    0x4011 => self.dmc.output_level = value & 0x7F,
                    0x4012 => self.dmc.sample_address = 0xC000 | (u16::from(value) << 6),
                    0x4013 => self.dmc.sample_length = (u16::from(value) << 4) | 1,
                    _ => {}
                }
            }
            0x4015 => {
                self.status = value & 0x1F;
                if value & 0x01 == 0 {
                    self.pulse1.length_counter = 0;
                    self.pulse1.length_reload_pending = false;
                }
                if value & 0x02 == 0 {
                    self.pulse2.length_counter = 0;
                    self.pulse2.length_reload_pending = false;
                }
                if value & 0x04 == 0 {
                    self.triangle.length_counter = 0;
                    self.triangle.length_reload_pending = false;
                }
                if value & 0x08 == 0 {
                    self.noise.length_counter = 0;
                    self.noise.length_reload_pending = false;
                }
                if value & 0x10 == 0 {
                    self.dmc.stop();
                } else {
                    self.dmc.start(cpu_cycle);
                }
                self.dmc_irq = false;
            }
            0x4017 => {
                self.frame_counter_pending_value = value;
                self.frame_counter_write_delay = if cpu_cycle & 1 == 0 { 3 } else { 4 };
                if value & 0x40 != 0 {
                    self.frame_irq = false;
                    self.frame_irq_line = false;
                    self.frame_irq_clear_pending = false;
                }
            }
            _ => {}
        }
    }

    /// Read `$4015`, including and clearing the frame IRQ latch.
    pub fn read_status(&mut self) -> u8 {
        self.reload_length_counters();
        let value = u8::from(self.pulse1.length_counter > 0)
            | (u8::from(self.pulse2.length_counter > 0) << 1)
            | (u8::from(self.triangle.length_counter > 0) << 2)
            | (u8::from(self.noise.length_counter > 0) << 3)
            | (u8::from(self.dmc.bytes_remaining > 0) << 4)
            | (u8::from(self.frame_irq) << 6)
            | (u8::from(self.dmc_irq) << 7);
        if self.frame_irq {
            self.frame_irq_line = false;
            self.frame_irq_clear_pending = true;
        }
        value
    }

    /// Advance all APU timers and NTSC frame-counter events by CPU cycles.
    pub fn clock(&mut self, cycles: u16) {
        self.clock_region(cycles, ApuRegion::Ntsc);
    }

    /// Advance all APU timers and frame-counter events for one console region.
    pub fn clock_region(&mut self, cycles: u16, region: ApuRegion) {
        for _ in 0..cycles {
            if self.frame_irq_clear_pending {
                self.frame_irq = false;
                self.frame_irq_clear_pending = false;
            }
            self.pulse1.clock_timer();
            self.pulse2.clock_timer();
            self.triangle.clock_timer();
            self.noise.clock_timer();
            self.dmc.clock_fetch();
            self.dmc.clock_timer(region);
            self.frame_cycle = self.frame_cycle.saturating_add(1);
            self.clock_frame_events(region);
            self.clock_frame_counter_write_delay();
            self.reload_length_counters();
        }
    }

    /// Advance a whole cycle batch arithmetically when no frame-counter or
    /// delayed-register event falls inside it.
    pub(crate) fn clock_region_batched(&mut self, cycles: u16, region: ApuRegion) {
        if cycles == 0 || !self.can_batch_cycles(cycles, region) {
            self.clock_region(cycles, region);
            return;
        }
        self.pulse1.clock_timer_batch(cycles);
        self.pulse2.clock_timer_batch(cycles);
        self.triangle.clock_timer_batch(cycles);
        self.noise.clock_timer_batch(cycles);
        self.dmc.clock_timer_batch(cycles, region);
        self.frame_cycle = self.frame_cycle.saturating_add(u32::from(cycles));
    }

    /// Return the largest CPU-cycle batch that reaches no frame-counter or
    /// delayed-register event, and can therefore be applied arithmetically.
    ///
    /// A caller may accumulate up to this many cycles before the APU has to
    /// be brought current, which turns the per-cycle walk into one comparison
    /// against a budget that only changes when the APU is synchronized.
    pub(crate) fn batchable_cycles(&self, region: ApuRegion) -> u16 {
        if !self.can_batch_cycles(0, region) {
            return 0;
        }
        let Some(target) = self.frame_step_target(region) else {
            return u16::MAX;
        };
        u16::try_from(target.saturating_sub(self.frame_cycle).saturating_sub(1)).unwrap_or(u16::MAX)
    }

    fn frame_step_target(&self, region: ApuRegion) -> Option<u32> {
        let targets: &[u32; 6] = match (region, self.frame_counter & 0x80 != 0) {
            (ApuRegion::Ntsc, false) => &[7_457, 14_913, 22_371, 29_828, 29_829, 29_830],
            (ApuRegion::Ntsc, true) => &[7_457, 14_913, 22_371, 29_829, 37_281, 37_282],
            (ApuRegion::Pal, false) => &[8_313, 16_627, 24_939, 33_252, 33_253, 33_254],
            (ApuRegion::Pal, true) => &[8_313, 16_627, 24_939, 33_253, 41_565, 41_566],
        };
        targets.get(usize::from(self.frame_step)).copied()
    }

    fn can_batch_cycles(&self, cycles: u16, region: ApuRegion) -> bool {
        if self.frame_irq_clear_pending
            || self.frame_counter_write_delay != 0
            || !self.dmc.is_quiet()
            || self.pulse1.length_reload_pending
            || self.pulse2.length_reload_pending
            || self.triangle.length_reload_pending
            || self.noise.length_reload_pending
            || self.pulse1.halt != self.pulse1.pending_halt
            || self.pulse2.halt != self.pulse2.pending_halt
            || self.triangle.control != self.triangle.pending_control
            || self.noise.halt != self.noise.pending_halt
        {
            return false;
        }
        match self.frame_step_target(region) {
            Some(target) => {
                self.frame_cycle < target
                    && self.frame_cycle.saturating_add(u32::from(cycles)) < target
            }
            None => true,
        }
    }

    fn clock_frame_counter_write_delay(&mut self) {
        if self.frame_counter_write_delay == 0 {
            return;
        }
        self.frame_counter_write_delay -= 1;
        if self.frame_counter_write_delay != 0 {
            return;
        }

        let value = self.frame_counter_pending_value;
        self.frame_counter = value;
        self.frame_cycle = 0;
        self.frame_step = 0;
        if value & 0x80 != 0 {
            self.clock_quarter_frame();
            self.clock_half_frame();
        }
    }

    fn clock_frame_events(&mut self, region: ApuRegion) {
        // Frame-counter work happens on six exact cycles of a sequence that is
        // tens of thousands of cycles long, so resolve the next target from a
        // fixed table and leave immediately on every other cycle.
        const NTSC_FOUR_STEP: [u32; 6] = [7_457, 14_913, 22_371, 29_828, 29_829, 29_830];
        const NTSC_FIVE_STEP: [u32; 6] = [7_457, 14_913, 22_371, 29_829, 37_281, 37_282];
        const PAL_FOUR_STEP: [u32; 6] = [8_313, 16_627, 24_939, 33_252, 33_253, 33_254];
        const PAL_FIVE_STEP: [u32; 6] = [8_313, 16_627, 24_939, 33_253, 41_565, 41_566];
        let five_step = self.frame_counter & 0x80 != 0;
        let step_cycles = match (region, five_step) {
            (ApuRegion::Ntsc, false) => &NTSC_FOUR_STEP,
            (ApuRegion::Ntsc, true) => &NTSC_FIVE_STEP,
            (ApuRegion::Pal, false) => &PAL_FOUR_STEP,
            (ApuRegion::Pal, true) => &PAL_FIVE_STEP,
        };
        let step = usize::from(self.frame_step);
        let Some(target) = step_cycles.get(step).copied() else {
            return;
        };
        if self.frame_cycle != target {
            return;
        }
        let half = step == 1 || step == 4;
        let terminal = step == 5;

        // The frame IRQ output is asserted on each of the three final
        // four-step clocks. A $4015 read clears the currently visible latch,
        // but a later clock in this window may assert it again.
        if !five_step && self.frame_step >= 3 && self.frame_counter & 0x40 == 0 {
            self.frame_irq = true;
            self.frame_irq_line = true;
        }
        if half {
            self.clock_quarter_frame();
            self.clock_half_frame();
        } else if self.frame_step < 3 {
            self.clock_quarter_frame();
        }

        if terminal {
            self.frame_cycle = 0;
            self.frame_step = 0;
        } else {
            self.frame_step = self.frame_step.saturating_add(1);
        }
    }

    fn clock_quarter_frame(&mut self) {
        self.pulse1.clock_envelope();
        self.pulse2.clock_envelope();
        self.noise.clock_envelope();
        self.triangle.clock_linear();
    }

    fn reload_length_counters(&mut self) {
        if self.pulse1.length_reload_pending {
            if self.pulse1.length_counter == self.pulse1.length_reload_previous {
                self.pulse1.length_counter = self.pulse1.length_reload_value;
            }
            self.pulse1.length_reload_pending = false;
        }
        if self.pulse2.length_reload_pending {
            if self.pulse2.length_counter == self.pulse2.length_reload_previous {
                self.pulse2.length_counter = self.pulse2.length_reload_value;
            }
            self.pulse2.length_reload_pending = false;
        }
        if self.triangle.length_reload_pending {
            if self.triangle.length_counter == self.triangle.length_reload_previous {
                self.triangle.length_counter = self.triangle.length_reload_value;
            }
            self.triangle.length_reload_pending = false;
        }
        if self.noise.length_reload_pending {
            if self.noise.length_counter == self.noise.length_reload_previous {
                self.noise.length_counter = self.noise.length_reload_value;
            }
            self.noise.length_reload_pending = false;
        }

        // The halt/control latch is sampled by the frame-counter unit before
        // a coincident quarter/half-frame event. Commit the value only after
        // the current APU run has clocked that event, matching the discrete
        // reload point used by the hardware channel units.
        self.pulse1.halt = self.pulse1.pending_halt;
        self.pulse2.halt = self.pulse2.pending_halt;
        self.triangle.control = self.triangle.pending_control;
        self.noise.halt = self.noise.pending_halt;
    }

    fn clock_half_frame(&mut self) {
        self.pulse1.clock_length();
        self.pulse2.clock_length();
        self.pulse1.clock_sweep(true);
        self.pulse2.clock_sweep(false);
        self.triangle.clock_length();
        self.noise.clock_length();
    }

    /// Return the DMC's request for the CPU bus, if it has one.
    #[must_use]
    pub const fn dmc_request(&self) -> Option<DmcRequest> {
        match self.dmc.fetch {
            DmcFetch::Ready => Some(DmcRequest::Fetch),
            DmcFetch::Aborted => Some(DmcRequest::Aborted),
            DmcFetch::Idle | DmcFetch::Scheduled { .. } => None,
        }
    }

    /// Accept the DMC's request for the CPU bus.
    pub fn take_dmc_request(&mut self) -> Option<DmcRequest> {
        let request = self.dmc_request();
        if request.is_some() {
            self.dmc.fetch = DmcFetch::Idle;
        }
        request
    }

    /// Give the DMC the byte read from its current sample address.
    pub fn supply_dmc_byte(&mut self, value: u8) {
        if self.dmc.supply(value) && self.dmc.irq_enabled {
            self.dmc_irq = true;
        }
    }

    /// Return the mixed output level, from 0 to 65,535.
    ///
    /// This is the nonlinear mixer from
    /// <https://www.nesdev.org/wiki/APU_Mixer>, in integer arithmetic so that
    /// the result is identical on every host.
    #[must_use]
    pub fn sample(&self) -> u16 {
        const FULL_SCALE: u64 = 65_535;
        const TRIANGLE: u64 = 12_241 * 22_638;
        const NOISE: u64 = 8_227 * 22_638;
        const DMC: u64 = 8_227 * 12_241;
        const DENOMINATOR: u64 = 8_227 * 12_241 * 22_638;

        let pulse = u64::from(self.pulse1.output() + self.pulse2.output());
        // 95.88 / (8128 / pulse + 100)
        let pulse_level = FULL_SCALE * 9_588 * pulse / (100 * (8_128 + 100 * pulse));

        // 159.79 / (1 / (triangle / 8227 + noise / 12241 + dmc / 22638) + 100)
        let sum = u64::from(self.triangle.output()) * TRIANGLE
            + u64::from(self.noise.output()) * NOISE
            + u64::from(self.dmc.output_level) * DMC;
        let rest = u128::from(FULL_SCALE) * 15_979 * u128::from(sum)
            / (100 * (u128::from(DENOMINATOR) + 100 * u128::from(sum)));

        u16::try_from(u128::from(pulse_level) + rest).unwrap_or(u16::MAX)
    }

    /// Return whether an APU interrupt source is currently asserted.
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        self.frame_irq_line || self.dmc_irq
    }
}

fn write_pulse_control(pulse: &mut PulseState, value: u8) {
    pulse.duty = value >> 6;
    pulse.pending_halt = value & 0x20 != 0;
    pulse.constant_volume = value & 0x10 != 0;
    pulse.volume = value & 0x0F;
}

fn write_pulse_sweep(pulse: &mut PulseState, value: u8) {
    pulse.sweep_enabled = value & 0x80 != 0;
    pulse.sweep_period = (value >> 4) & 0x07;
    pulse.sweep_negate = value & 0x08 != 0;
    pulse.sweep_shift = value & 0x07;
    pulse.sweep_reload = true;
}

fn write_pulse_high(pulse: &mut PulseState, value: u8, load_length: bool) {
    pulse.timer_period = (pulse.timer_period & 0x00FF) | (u16::from(value & 0x07) << 8);
    if load_length {
        pulse.length_reload_value = LENGTH_TABLE[usize::from(value >> 3)];
        pulse.length_reload_previous = pulse.length_counter;
        pulse.length_reload_pending = true;
    }
    pulse.duty_step = 0;
    pulse.envelope_start = true;
}

impl Default for ApuState {
    fn default() -> Self {
        Self::power_on()
    }
}

/// Advance the noise channel's fifteen-bit shift register by `steps`.
///
/// Each fed-back bit is the exclusive-or of two bits that are already in the
/// register, and the newer of the two is `tap` positions above the oldest. The
/// next `15 - tap` fed-back bits therefore depend only on bits the register
/// already holds, so they can be produced together instead of one per step.
/// The register value at every step boundary is the one the per-step feedback
/// leaves behind.
///
/// The caller keeps a register with its unused sixteenth bit set on the
/// per-step path, because that bit reaches the feedback position through an
/// or rather than the shift this relies on.
fn advance_noise_shift(shift: u16, tap: u32, steps: u16) -> u16 {
    debug_assert!(shift < 0x8000);
    debug_assert!(tap == 1 || tap == 6);
    let stride = 15 - tap;
    let generated_mask = (1_u16 << stride) - 1;
    let mut register = shift;
    let mut remaining = u32::from(steps);
    while remaining != 0 {
        let generated = (register ^ (register >> tap)) & generated_mask;
        let advance = remaining.min(stride);
        register = ((register >> advance) | (generated << (15 - advance))) & 0x7fff;
        remaining -= advance;
    }
    register
}

fn advance_timer(timer: &mut u16, period: u16, cycles: u16) -> u16 {
    if cycles <= *timer {
        *timer -= cycles;
        return 0;
    }
    let remaining = cycles - timer.saturating_add(1);
    let interval = period.saturating_add(1);
    let advances = 1_u16.saturating_add(remaining / interval);
    *timer = period.saturating_sub(remaining % interval);
    advances
}

#[cfg(test)]
mod tests {
    use super::{advance_noise_shift, ApuRegion, ApuState, DmcRequest, TRIANGLE_SEQUENCE};

    #[test]
    fn batched_noise_shift_matches_every_single_step_run() {
        for tap in [1_u32, 6] {
            for start in [1_u16, 0x2b8f, 0x7fff, 0x1234, 0x0002] {
                let mut expected = start;
                for steps in 0..=200_u16 {
                    assert_eq!(
                        advance_noise_shift(start, tap, steps),
                        expected,
                        "tap={tap} start={start:#06x} steps={steps}"
                    );
                    let feedback = (expected ^ (expected >> tap)) & 1;
                    expected >>= 1;
                    expected |= feedback << 14;
                }
            }
        }
    }

    #[test]
    fn batched_clock_matches_cycle_clock_between_events() {
        let mut seed = ApuState::power_on();
        seed.frame_counter_write_delay = 0;
        seed.frame_cycle = 1_000;
        seed.pulse1.timer_period = 31;
        seed.pulse1.timer = 7;
        seed.pulse1.length_counter = 20;
        seed.pulse2.timer_period = 47;
        seed.pulse2.timer = 0;
        seed.pulse2.length_counter = 18;
        seed.triangle.timer_period = 13;
        seed.triangle.timer = 4;
        seed.triangle.length_counter = 16;
        seed.triangle.linear_counter = 12;
        seed.noise.timer_period = 16;
        seed.noise.timer = 3;
        seed.noise.shift_register = 0x4321;
        seed.dmc.timer = 5;

        for cycles in 1..=128 {
            let mut expected = seed;
            let mut actual = seed;
            expected.clock_region(cycles, ApuRegion::Ntsc);
            actual.clock_region_batched(cycles, ApuRegion::Ntsc);
            assert_eq!(actual, expected, "APU mismatch after {cycles} cycles");
        }
    }

    /// Enable one channel and let its length counter load.
    fn playing(writes: &[(u16, u8)]) -> ApuState {
        let mut apu = ApuState::power_on();
        for &(address, value) in writes {
            apu.write_register(address, value);
        }
        apu.clock(1);
        apu
    }

    /// Count CPU cycles between changes of `level` once it starts changing.
    fn cycles_per_change(apu: &mut ApuState, level: impl Fn(&ApuState) -> u16) -> u32 {
        let mut last = level(apu);
        let mut changes = 0;
        let mut cycles = 0;
        for _ in 0..200_000 {
            apu.clock(1);
            cycles += 1;
            if level(apu) != last {
                last = level(apu);
                changes += 1;
                if changes == 2 {
                    return cycles;
                }
                cycles = 0;
            }
        }
        panic!("the level never changed twice");
    }

    #[test]
    fn pulse_timer_counts_two_cpu_cycles_per_step() {
        // f = CPU / (16 * (t + 1)), so each of the 8 duty steps is 2 (t + 1).
        let mut apu = playing(&[
            (0x4015, 1),
            (0x4000, 0xBF),
            (0x4001, 8),
            (0x4002, 0xFD),
            (0x4003, 0),
        ]);
        let steps = cycles_per_change(&mut apu, |apu| u16::from(apu.pulse1.duty_step));
        assert_eq!(steps, 2 * (0xFD + 1));
    }

    #[test]
    fn triangle_timer_counts_single_cpu_cycles() {
        let mut apu = playing(&[(0x4015, 4), (0x4008, 0xFF), (0x400A, 0x7F), (0x400B, 0)]);
        apu.triangle.linear_counter = 127;
        let steps = cycles_per_change(&mut apu, |apu| u16::from(apu.triangle.sequence_step));
        assert_eq!(steps, 0x7F + 1);
    }

    #[test]
    fn noise_shifts_once_per_table_period() {
        let mut apu = playing(&[(0x4015, 8), (0x400C, 0x3F), (0x400E, 4), (0x400F, 0)]);
        let steps = cycles_per_change(&mut apu, |apu| apu.noise.shift_register);
        assert_eq!(steps, 64);
    }

    #[test]
    fn a_halted_triangle_holds_its_level() {
        let mut apu = playing(&[(0x4015, 4), (0x4008, 0xFF), (0x400A, 0x7F), (0x400B, 0)]);
        apu.triangle.sequence_step = 5;
        let level = apu.sample();
        assert_ne!(level, 0);
        apu.write_register(0x4015, 0);
        apu.clock(5_000);
        assert_eq!(apu.triangle.output(), TRIANGLE_SEQUENCE[5]);
        assert_eq!(apu.sample(), level);
    }

    #[test]
    fn sweep_silences_the_channel_even_when_disabled() {
        let mut apu = playing(&[(0x4015, 1), (0x4000, 0xBF), (0x4003, 0)]);
        apu.pulse1.duty_step = 3;
        apu.pulse1.sweep_enabled = false;
        apu.pulse1.timer_period = 0x500;
        apu.pulse1.sweep_shift = 1;
        assert_ne!(apu.pulse1.output(), 0, "a target of 0x780 is in range");
        apu.pulse1.timer_period = 0x600;
        assert_eq!(apu.pulse1.output(), 0, "a target of 0x900 is not");
    }

    #[test]
    fn sweep_negate_differs_between_the_pulses() {
        let mut pulse = ApuState::power_on().pulse1;
        pulse.timer_period = 0x100;
        pulse.sweep_shift = 2;
        pulse.sweep_negate = true;
        assert_eq!(pulse.sweep_target(true), 0x100 - 0x40 - 1);
        assert_eq!(pulse.sweep_target(false), 0x100 - 0x40);
        pulse.sweep_negate = false;
        assert_eq!(pulse.sweep_target(true), 0x140);
    }

    #[test]
    fn mixer_follows_the_documented_curve() {
        let mut apu = ApuState::power_on();
        apu.triangle.sequence_step = 15;
        assert_eq!(apu.sample(), 0, "silence is zero");

        // Compare with the published formula across the whole range.
        for level in 0..=127_u8 {
            apu.dmc.output_level = level;
            for step in 0..16 {
                apu.triangle.sequence_step = step;
                let triangle = f64::from(TRIANGLE_SEQUENCE[usize::from(step)]);
                let sum = triangle / 8_227.0 + f64::from(level) / 22_638.0;
                let expected = if sum == 0.0 {
                    0.0
                } else {
                    159.79 / (1.0 / sum + 100.0)
                };
                let actual = f64::from(apu.sample()) / 65_535.0;
                assert!(
                    (actual - expected).abs() < 2.0 / 65_535.0,
                    "dmc {level}, triangle step {step}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn dmc_steps_that_would_leave_the_range_are_skipped() {
        let mut dmc = ApuState::power_on().dmc;
        dmc.silence = false;
        dmc.shift_register = 0xFF;
        dmc.output_level = 126;
        dmc.clock_output_unit();
        assert_eq!(dmc.output_level, 126);
        dmc.output_level = 125;
        dmc.clock_output_unit();
        assert_eq!(dmc.output_level, 127);
        dmc.shift_register = 0;
        dmc.output_level = 1;
        dmc.clock_output_unit();
        assert_eq!(dmc.output_level, 1);
    }

    #[test]
    fn starting_the_dmc_schedules_one_fetch() {
        for (written_at, delay) in [(101, 3), (100, 2)] {
            let mut apu = ApuState::power_on();
            apu.write_register_at(0x4015, 0x10, written_at);
            for _ in 0..delay {
                assert_eq!(apu.dmc_request(), None);
                apu.clock(1);
            }
            assert_eq!(apu.dmc_request(), Some(DmcRequest::Fetch));
            assert_eq!(apu.take_dmc_request(), Some(DmcRequest::Fetch));
            apu.supply_dmc_byte(0x55);
            assert_eq!(apu.dmc.sample_buffer, 0x55);
            assert_eq!(apu.dmc.bytes_remaining, 0);
            assert_eq!(apu.dmc_request(), None);
        }
    }
}
