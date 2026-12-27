//! NES machine wrapper and CPU/PPU bus mapping.

use std::path::Path;

use nes_cartridge::{Cartridge, CartridgeError, MapperProfile, MapperState, Mirroring};

use crate::ace::{apply_nrom_seed, NromAceSeed, NromAceSeedError};
use crate::apu::{ApuRegion, ApuState};
use crate::controller::ControllerState;
use crate::cpu::{Cpu, CpuBus, CpuStep};
use crate::execution::{ExecutionEngine, ExecutionEngineError};
use crate::ppu::{FrameBuffer, PpuPowerOnProfile};
use crate::replay::{FrameInput, RamInitMode};
use crate::sprite_eval::{Buses as SpriteBuses, LineTest, Outcome, SpriteEvaluator};
use crate::state::{CpuState, NesState, PpuState};
use crate::timing::{
    PPU_DOTS_PER_CPU_CYCLE, PPU_DOTS_PER_SCANLINE, PRE_RENDER_SCANLINE, SCANLINES_PER_NTSC_FRAME,
    SCREEN_WIDTH,
};

mod dma;

const PPU_OPEN_BUS_DECAY_DOTS: u32 = 3_221_590;
/// PPU dots that elapse in a CPU cycle before its memory access.
const DOTS_BEFORE_CPU_ACCESS: u16 = 2;
const STATIC_CHR_WINDOW_BYTES: usize = 0x2000;
static EMPTY_STATIC_CHR_WINDOW: [u8; STATIC_CHR_WINDOW_BYTES] = [0; STATIC_CHR_WINDOW_BYTES];

/// Board facts the bus re-reads on every access, derived once per mapper.
///
/// Each one is decided by the cartridge's mapper variant and header alone, so
/// they can only change when the machine is given a different board. Caching
/// them keeps the renderer's direct-fetch, mirroring, and PPU-address-watch
/// decisions off the per-access path without introducing state that could
/// disagree with the mapper it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BusProfile {
    chr_mapping_is_static: bool,
    static_mirroring: Option<Mirroring>,
    static_nametable_bases: [usize; 4],
    mapper_watches_ppu_address: bool,
    prg_mapping_is_static: bool,
}

impl BusProfile {
    fn derive(mapper: &MapperState, cartridge: &Cartridge) -> Self {
        let static_mirroring = mapper
            .mirroring_is_static()
            .then_some(cartridge.header.mirroring);
        Self {
            chr_mapping_is_static: mapper.chr_mapping_is_static(),
            static_mirroring,
            static_nametable_bases: static_mirroring.map_or([0; 4], nametable_bases_for_mirroring),
            mapper_watches_ppu_address: mapper.watches_ppu_address(),
            prg_mapping_is_static: mapper.prg_mapping_is_static(),
        }
    }
}

/// The sprite-zero collision terms that are fixed for one dot run.
#[derive(Clone, Copy)]
struct CollisionWindow {
    possible: bool,
    column: u16,
}

/// A deterministic NES machine with an immutable cartridge image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NesMachine {
    /// Mutable machine state suitable for cloning and replay checkpoints.
    pub state: NesState,
    /// Parsed immutable cartridge image.
    pub cartridge: Cartridge,
    /// Indexed visible output from the most recently rendered frame.
    pub frame_buffer: FrameBuffer,
    /// Whether visible pixels are committed to `frame_buffer`.
    ///
    /// Search and debugger consumers that only need CPU/PPU state can disable
    /// this write-only surface while retaining the complete PPU pipeline,
    /// sprite-zero status, mapper timing, and NMI behavior.
    pub video_output_enabled: bool,
    /// Reused bus-access buffer from the most recent operation.
    pub last_accesses: Vec<BusAccess>,
    /// APU/CPU timing region used for frame-counter behavior.
    pub apu_region: ApuRegion,
    /// Explicit power-on palette profile for hardware-specific fixtures.
    pub ppu_power_on_profile: PpuPowerOnProfile,
    /// Optional bounded DMC trace for audio/conformance diagnostics.
    pub dmc_trace: Option<Vec<DmcTraceEvent>>,
    /// Maximum number of events retained by the optional DMC trace.
    pub dmc_trace_limit: usize,
    /// Selected CPU engine. This is runtime configuration, not emulated state.
    execution_engine: ExecutionEngine,
    /// Stable identity for the immutable PRG image used by the native-block
    /// cache. Computing it once avoids hashing the cartridge on every frame.
    #[cfg(feature = "jit")]
    jit_rom_fingerprint: [u8; 32],
    /// PPU dots owed by the CPU but not yet executed.
    ///
    /// The PPU is only observable through CPU register accesses, the NMI line,
    /// and the machine's own public surface, so its dots may run late as long
    /// as they are all executed before any of those. Deferring them lets a run
    /// of dots execute as one uninterrupted batch instead of in the three-dot
    /// slices the CPU cycle would otherwise impose. Every public method leaves
    /// this at zero.
    ppu_pending_dots: u32,
    /// Dots that may still be deferred before the PPU must be brought current.
    ///
    /// Resolved whenever the PPU is synchronized, so the per-cycle test is one
    /// comparison instead of re-deriving the next observable beam event.
    ppu_deferral_budget: u32,
    /// Whether the caller has promised not to observe the machine between
    /// instructions, which is what allows dots to be deferred at all.
    ppu_deferral_enabled: bool,
    /// CPU cycles owed to the APU but not yet applied.
    ///
    /// The APU is only observable through its registers, its interrupt lines,
    /// and the DMC's memory requests. None of those can change inside a run
    /// bounded by [`Self::apu_deferral_budget`], so the run's channel timers,
    /// dividers, and frame counter can advance arithmetically once instead of
    /// stepping every CPU cycle. Every public method leaves this at zero.
    apu_pending_cycles: u16,
    /// Cycles that may still be deferred before the APU must be brought
    /// current, resolved whenever the APU is synchronized.
    apu_deferral_budget: u16,
    /// This frame's PPU batching counts, handed to the shared diagnostics
    /// when the machine is next brought current. Every public method leaves
    /// this at zero.
    #[cfg(feature = "jit")]
    jit_batch_counts: crate::jit::PpuBatchCounts,
    /// Board facts derived from [`Self::state`]'s mapper and the cartridge.
    bus_profile: BusProfile,
    /// The mapper variant [`Self::bus_profile`] was derived from.
    bus_profile_mapper: std::mem::Discriminant<MapperState>,
}

/// Kind of CPU bus access recorded for debugger and trace consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BusAccessKind {
    /// CPU or DMA read.
    Read,
    /// CPU or DMA write.
    Write,
}

/// Error returned when a bounded frame execution cannot reach its target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameRunError {
    /// The CPU halted before the next frame boundary.
    Halted,
    /// The instruction safety limit was reached.
    InstructionLimit,
}

impl std::fmt::Display for FrameRunError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Halted => formatter.write_str("CPU halted before frame boundary"),
            Self::InstructionLimit => formatter.write_str("frame instruction limit exceeded"),
        }
    }
}

impl std::error::Error for FrameRunError {}

/// One observed CPU-bus access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BusAccess {
    /// Address observed on the CPU bus.
    pub address: u16,
    /// Value transferred on the bus.
    pub value: u8,
    /// Read or write direction.
    pub kind: BusAccessKind,
}

/// Kind of event captured by the opt-in DMC conformance trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DmcTraceKind {
    /// A CPU write to a DMC register or `$4015`.
    RegisterWrite,
    /// A CPU read of `$4015`.
    StatusRead,
    /// A byte returned by the DMC memory-reader DMA.
    DmaRead,
    /// An output-unit boundary or DAC level transition.
    Output,
    /// A change to the DMC IRQ latch.
    Irq,
}

/// One bounded, deterministic DMC conformance-trace event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmcTraceEvent {
    /// CPU cycle at which the event became observable.
    pub cpu_cycle: u64,
    /// Event category.
    pub kind: DmcTraceKind,
    /// CPU register or DMA address associated with the event.
    pub address: u16,
    /// Register/status/DMA value, or the output level for an output event.
    pub value: u8,
    /// DMC output-unit state after the event.
    pub output_level: u8,
    /// Bytes remaining in the current sample after the event.
    pub bytes_remaining: u16,
    /// Bits remaining in the current output byte after the event.
    pub bits_remaining: u8,
    /// Whether the output unit is silent after the event.
    pub silence: bool,
    /// Whether the DMC IRQ latch is asserted after the event.
    pub irq: bool,
}

impl NesMachine {
    /// Construct a machine from a parsed cartridge and a supported mapper.
    pub fn new(cartridge: Cartridge) -> Result<Self, CartridgeError> {
        Self::new_with_mapper_profile(cartridge, MapperProfile::Auto)
    }

    /// Construct a machine with an explicit board profile for legacy ROMs
    /// whose iNES header cannot distinguish MMC3 revisions or MMC6.
    pub fn new_with_mapper_profile(
        cartridge: Cartridge,
        mapper_profile: MapperProfile,
    ) -> Result<Self, CartridgeError> {
        Self::new_with_mapper_profile_and_region(cartridge, mapper_profile, ApuRegion::Ntsc)
    }

    /// Construct a machine with explicit mapper and APU region profiles.
    pub fn new_with_mapper_profile_and_region(
        cartridge: Cartridge,
        mapper_profile: MapperProfile,
        apu_region: ApuRegion,
    ) -> Result<Self, CartridgeError> {
        Self::new_with_profiles(
            cartridge,
            mapper_profile,
            apu_region,
            PpuPowerOnProfile::Generic,
        )
    }

    /// Construct a machine with explicit mapper, APU, and PPU power-on
    /// profiles.
    pub fn new_with_profiles(
        cartridge: Cartridge,
        mapper_profile: MapperProfile,
        apu_region: ApuRegion,
        ppu_power_on_profile: PpuPowerOnProfile,
    ) -> Result<Self, CartridgeError> {
        let mapper = MapperState::from_cartridge_with_profile(&cartridge, mapper_profile)?;
        #[cfg(feature = "jit")]
        let jit_rom_fingerprint = nes_cartridge::sha256::sha256(&cartridge.prg_rom);
        let mut state = NesState::power_on();
        state.mapper = mapper;
        let bus_profile = BusProfile::derive(&state.mapper, &cartridge);
        let bus_profile_mapper = std::mem::discriminant(&state.mapper);
        Ok(Self {
            state,
            cartridge,
            frame_buffer: FrameBuffer::new(),
            video_output_enabled: true,
            last_accesses: Vec::with_capacity(300),
            apu_region,
            ppu_power_on_profile,
            dmc_trace: None,
            dmc_trace_limit: 0,
            execution_engine: ExecutionEngine::Interpreter,
            #[cfg(feature = "jit")]
            jit_rom_fingerprint,
            ppu_pending_dots: 0,
            ppu_deferral_budget: 0,
            ppu_deferral_enabled: false,
            apu_pending_cycles: 0,
            apu_deferral_budget: 0,
            #[cfg(feature = "jit")]
            jit_batch_counts: crate::jit::PpuBatchCounts::default(),
            bus_profile,
            bus_profile_mapper,
        })
    }

    /// Select the CPU execution engine without changing emulated state.
    ///
    /// The selection is preserved by [`Clone`]. An unavailable engine is
    /// rejected before the machine is changed.
    pub fn set_execution_engine(
        &mut self,
        engine: ExecutionEngine,
    ) -> Result<(), ExecutionEngineError> {
        engine.ensure_available()?;
        self.execution_engine = engine;
        Ok(())
    }

    /// Return the selected CPU execution engine.
    #[must_use]
    pub const fn execution_engine(&self) -> ExecutionEngine {
        self.execution_engine
    }

    /// Load an iNES/NES 2.0 cartridge from disk and construct a supported machine.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, CartridgeError> {
        Self::new(Cartridge::from_file(path)?)
    }

    /// Load a cartridge and use an explicit board profile for legacy iNES
    /// images with ambiguous mapper silicon.
    pub fn from_file_with_mapper_profile<P: AsRef<Path>>(
        path: P,
        mapper_profile: MapperProfile,
    ) -> Result<Self, CartridgeError> {
        Self::new_with_mapper_profile(Cartridge::from_file(path)?, mapper_profile)
    }

    /// Load an iNES/NES 2.0 cartridge with explicit mapper and APU region
    /// profiles.
    pub fn from_file_with_mapper_profile_and_region<P: AsRef<Path>>(
        path: P,
        mapper_profile: MapperProfile,
        apu_region: ApuRegion,
    ) -> Result<Self, CartridgeError> {
        Self::new_with_mapper_profile_and_region(
            Cartridge::from_file(path)?,
            mapper_profile,
            apu_region,
        )
    }

    /// Load a cartridge with explicit mapper, APU, and PPU power-on profiles.
    pub fn from_file_with_profiles<P: AsRef<Path>>(
        path: P,
        mapper_profile: MapperProfile,
        apu_region: ApuRegion,
        ppu_power_on_profile: PpuPowerOnProfile,
    ) -> Result<Self, CartridgeError> {
        Self::new_with_profiles(
            Cartridge::from_file(path)?,
            mapper_profile,
            apu_region,
            ppu_power_on_profile,
        )
    }

    /// Reset CPU and PPU timing from the cartridge reset vector.
    pub fn reset(&mut self) {
        // Owed dots are CPU time that has already elapsed, so they run before
        // the reset rather than being discarded with it.
        self.drain_ppu();
        self.ppu_deferral_enabled = false;
        self.ppu_deferral_budget = 0;
        self.apu_pending_cycles = 0;
        self.apu_deferral_budget = 0;
        self.last_accesses.clear();
        if let Some(trace) = self.dmc_trace.as_mut() {
            trace.clear();
        }
        self.state.cpu = CpuState::power_on();
        self.state.ppu = PpuState::power_on();
        self.state.ppu.palette_ram = self.ppu_power_on_profile.palette();
        self.state.timing = crate::timing::TimingState::power_on();
        self.state.mapper.reset(&self.cartridge);
        self.state.oam_dma_page = 0;
        self.state.oam_dma_index = 0;
        self.state.oam_dma_pending = false;
        self.state.apu = ApuState::power_on();
        let tv_capture_enabled = self.frame_buffer.tv_capture_enabled();
        self.frame_buffer = FrameBuffer::new();
        if tv_capture_enabled {
            self.frame_buffer.enable_tv_capture();
        }
        // The beam starts a few dots into the frame, which leaves it at dot 26
        // when the reset sequence's seven CPU cycles are over. The VBL and NMI
        // timing test ROMs pass at this alignment.
        let reset_dot = 5;
        self.state.ppu.dot = reset_dot;
        self.state.timing.dot = reset_dot;

        self.with_cpu(|cpu, bus| Cpu::reset(cpu, bus));
        self.drain_ppu();
        // The reset-vector fetch accounts for the CPU's seven reset cycles,
        // while the APU frame divider starts one cycle earlier on hardware.
        // Preserve that boundary phase so the first post-reset frame IRQ
        // window lands at the documented 9--12-clock reset offset.
        self.state.apu.frame_cycle = self.state.apu.frame_cycle.saturating_add(1);
    }

    /// Apply the NES reset-button transition while retaining RAM and CPU
    /// registers. This is used by hardware-reset conformance fixtures and by
    /// test-ROM protocols that explicitly request a delayed reset.
    pub fn soft_reset(&mut self) {
        self.drain_ppu();
        self.ppu_deferral_enabled = false;
        self.ppu_deferral_budget = 0;
        self.apu_pending_cycles = 0;
        self.apu_deferral_budget = 0;
        self.last_accesses.clear();
        if let Some(trace) = self.dmc_trace.as_mut() {
            trace.clear();
        }
        self.state.ppu = PpuState::power_on();
        self.state.timing = crate::timing::TimingState::power_on();
        self.state.mapper.reset(&self.cartridge);
        self.state.oam_dma_page = 0;
        self.state.oam_dma_index = 0;
        self.state.oam_dma_pending = false;
        self.state.apu.soft_reset();
        let tv_capture_enabled = self.frame_buffer.tv_capture_enabled();
        self.frame_buffer = FrameBuffer::new();
        if tv_capture_enabled {
            self.frame_buffer.enable_tv_capture();
        }
        self.with_cpu(|cpu, bus| Cpu::soft_reset(cpu, bus));
    }

    /// Reset all mutable machine state, including RAM and controller latches.
    ///
    /// This is the deterministic starting point for replay execution and
    /// search. [`Self::soft_reset`] models a later physical reset-button
    /// transition without clearing RAM or CPU registers.
    pub fn reset_pristine(&mut self) {
        self.reset_pristine_with_ram_init(RamInitMode::Zero);
    }

    /// Reset all mutable machine state with an explicit internal-RAM policy.
    pub fn reset_pristine_with_ram_init(&mut self, ram_init_mode: RamInitMode) {
        self.state.clear_ram();
        if matches!(ram_init_mode, RamInitMode::FceuxDefaultPattern) {
            for (index, byte) in self.state.ram.iter_mut().enumerate() {
                *byte = if index & 4 == 0 { 0 } else { u8::MAX };
            }
        }
        self.state.controller = ControllerState::power_on();
        self.reset();
    }

    /// Set the current raw button masks before the next controller latch.
    pub fn set_controller_buttons(&mut self, port1: u8, port2: u8) {
        self.state.controller.set_port1_buttons(port1);
        self.state.controller.set_port2_buttons(port2);
    }

    /// Enable a bounded DMC trace and clear any prior events.
    ///
    /// The default machine has no trace allocation or per-cycle trace work.
    /// This opt-in path is intended for audio test ROMs and debugger evidence;
    /// the limit makes accidental long-running diagnostics memory-bounded.
    pub fn enable_dmc_trace(&mut self, max_events: usize) {
        let limit = max_events.max(1);
        self.dmc_trace = Some(Vec::with_capacity(limit.min(4096)));
        self.dmc_trace_limit = limit;
    }

    /// Disable DMC tracing and release its optional event buffer.
    pub fn disable_dmc_trace(&mut self) {
        self.dmc_trace = None;
        self.dmc_trace_limit = 0;
    }

    /// Borrow the currently retained DMC trace events.
    #[must_use]
    pub fn dmc_trace(&self) -> Option<&[DmcTraceEvent]> {
        self.dmc_trace.as_deref()
    }

    /// Install an explicit, pre-seeded NROM ACE research state.
    ///
    /// This is intentionally separate from reset/replay setup. It copies only
    /// the supplied internal-RAM payload, CPU state, and CPU open-bus byte; it
    /// does not modify immutable cartridge PRG bytes or make the ordinary
    /// debugger execute outside cartridge PRG. The seed's provenance is kept
    /// by the caller/report because the core state only contains emulation
    /// state.
    pub fn apply_nrom_ace_seed(&mut self, seed: &NromAceSeed) -> Result<(), NromAceSeedError> {
        apply_nrom_seed(&mut self.state, self.cartridge.header.mapper, seed)
    }

    /// Read ordinary CPU memory without causing register side effects or
    /// adding a debugger bus event. This is intended for search objectives and
    /// profile watches, not for emulated CPU instructions.
    #[must_use]
    pub fn peek_cpu(&self, address: u16) -> u8 {
        match address {
            0x0000..=0x1FFF => self.state.ram[usize::from(address & 0x07FF)],
            0x5000..=0xFFFF => {
                self.state
                    .mapper
                    .read_prg(&self.cartridge, &self.state.prg_ram, address)
            }
            _ => self.state.cpu_open_bus,
        }
    }

    /// Read PPU memory without changing mapper latches, PPU registers, or IRQ state.
    /// This is the side-effect-free path used by debugger conditions and inspectors.
    #[must_use]
    pub fn peek_ppu(&self, address: u16) -> u8 {
        let address = address & 0x3FFF;
        match address {
            0x0000..=0x1FFF => {
                self.state
                    .mapper
                    .read_chr(&self.cartridge, &self.state.chr_ram, address)
            }
            0x2000..=0x3EFF => self
                .state
                .mapper
                .read_mmc5_nametable(address, &self.state.ppu_ram)
                .unwrap_or_else(|| {
                    let mirroring = self.state.mapper.mirroring(&self.cartridge);
                    self.state.ppu_ram[nametable_index(mirroring, address)]
                }),
            0x3F00..=0x3FFF => self.state.ppu.palette_ram[palette_index(address)],
            _ => 0,
        }
    }

    /// Apply one frame of controller input and run to the next PPU frame.
    pub fn run_frame(
        &mut self,
        input: FrameInput,
        instruction_limit: u64,
    ) -> Result<u64, FrameRunError> {
        self.run_frame_inner::<_, false>(input, instruction_limit, |_, _| {})
    }

    /// Apply one frame of controller input while exposing each completed CPU
    /// instruction to a non-mutating observer. This keeps debugger/timer
    /// consumers on the exact instruction boundary without adding an
    /// allocation or observer state to the emulation hot loop.
    pub fn run_frame_with_observer<F>(
        &mut self,
        input: FrameInput,
        instruction_limit: u64,
        observer: F,
    ) -> Result<u64, FrameRunError>
    where
        F: FnMut(&Self, CpuStep),
    {
        self.run_frame_inner::<_, true>(input, instruction_limit, observer)
    }

    /// Apply one frame while exposing each completed CPU instruction to a
    /// mutable observer.
    ///
    /// The observer runs after the instruction's PPU dots have been drained,
    /// at the same boundary as [`Self::run_frame_with_observer`].  It may
    /// mutate mapper, RAM, controller, or other emulation state before the
    /// next instruction executes.  This is intentionally an opt-in diagnostic
    /// surface for timing and fault-injection harnesses; ordinary replay and
    /// debugger consumers should continue to use the non-mutating observer.
    pub fn run_frame_with_mutable_observer<F>(
        &mut self,
        input: FrameInput,
        instruction_limit: u64,
        observer: F,
    ) -> Result<u64, FrameRunError>
    where
        F: FnMut(&mut Self, CpuStep),
    {
        self.run_frame_inner_mutable(input, instruction_limit, observer)
    }

    /// Run one frame, exposing completed instructions only when observed.
    ///
    /// An observer sees the machine between instructions, so the PPU is
    /// brought current before every call. Without one, nothing can observe the
    /// machine until the frame returns, and the PPU's dots run in long
    /// uninterrupted batches instead of three-dot slices.
    fn run_frame_inner<F, const OBSERVED: bool>(
        &mut self,
        input: FrameInput,
        instruction_limit: u64,
        mut observer: F,
    ) -> Result<u64, FrameRunError>
    where
        F: FnMut(&Self, CpuStep),
    {
        self.drain_ppu();
        self.set_controller_buttons(input.port1, input.port2);
        // Deferral is only sound while nothing can observe the machine
        // between instructions. A zero budget makes the first deferred dots
        // resolve the real one.
        self.ppu_deferral_enabled = !OBSERVED;
        self.ppu_deferral_budget = 0;
        self.apu_deferral_budget = 0;
        let target_frame = self.state.ppu.frame.saturating_add(1);
        let start_instructions = self.state.cpu.instructions;
        while self.state.ppu.frame < target_frame {
            if self.state.cpu.halted {
                self.finish_deferred_frame();
                return Err(FrameRunError::Halted);
            }
            if self
                .state
                .cpu
                .instructions
                .saturating_sub(start_instructions)
                >= instruction_limit
            {
                self.finish_deferred_frame();
                return Err(FrameRunError::InstructionLimit);
            }
            #[cfg(feature = "jit")]
            if !OBSERVED
                && self.execution_engine == ExecutionEngine::Jit
                && self.try_run_jit_block(
                    self.jit_rom_fingerprint,
                    instruction_limit.saturating_sub(
                        self.state
                            .cpu
                            .instructions
                            .saturating_sub(start_instructions),
                    ),
                    false,
                )
            {
                continue;
            }
            #[cfg(feature = "jit")]
            if !OBSERVED
                && self.execution_engine == ExecutionEngine::Jit
                && self.batch_status_poll_loop(
                    instruction_limit.saturating_sub(
                        self.state
                            .cpu
                            .instructions
                            .saturating_sub(start_instructions),
                    ),
                )
            {
                continue;
            }
            let step = self.step_instruction_deferred();
            if OBSERVED {
                self.drain_ppu();
                observer(self, step);
            }
        }
        self.finish_deferred_frame();
        Ok(self
            .state
            .cpu
            .instructions
            .saturating_sub(start_instructions))
    }

    /// Mutable-observer counterpart to [`Self::run_frame_inner`].  Keeping
    /// this loop separate preserves the existing immutable callback contract
    /// while making the mutation boundary explicit and auditable.
    fn run_frame_inner_mutable<F>(
        &mut self,
        input: FrameInput,
        instruction_limit: u64,
        mut observer: F,
    ) -> Result<u64, FrameRunError>
    where
        F: FnMut(&mut Self, CpuStep),
    {
        self.drain_ppu();
        self.set_controller_buttons(input.port1, input.port2);
        self.ppu_deferral_enabled = false;
        self.ppu_deferral_budget = 0;
        self.apu_deferral_budget = 0;
        let target_frame = self.state.ppu.frame.saturating_add(1);
        let start_instructions = self.state.cpu.instructions;
        while self.state.ppu.frame < target_frame {
            if self.state.cpu.halted {
                self.finish_deferred_frame();
                return Err(FrameRunError::Halted);
            }
            if self
                .state
                .cpu
                .instructions
                .saturating_sub(start_instructions)
                >= instruction_limit
            {
                self.finish_deferred_frame();
                return Err(FrameRunError::InstructionLimit);
            }
            let step = self.step_instruction_deferred();
            self.drain_ppu();
            observer(self, step);
        }
        self.finish_deferred_frame();
        Ok(self
            .state
            .cpu
            .instructions
            .saturating_sub(start_instructions))
    }

    /// End a frame's deferral window and bring the PPU current.
    fn finish_deferred_frame(&mut self) {
        self.ppu_deferral_enabled = false;
        self.drain_ppu();
        self.apu_deferral_budget = 0;
        #[cfg(feature = "jit")]
        crate::jit::flush_thread_stats();
    }

    /// Return whether the machine is in the deferring headless state that the
    /// JIT's batched paths are built for.
    ///
    /// Every condition here names something that would have to be resolved at
    /// an exact cycle: a pending interrupt or transfer, a board that is not
    /// the fixed NROM window, a timing profile with its own rules, or a debug
    /// surface that observes each step.
    #[cfg(feature = "jit")]
    fn headless_jit_state_is_batchable(&self) -> bool {
        let interrupts_masked = self.state.cpu.status & crate::cpu::FLAG_INTERRUPT_DISABLE != 0;
        let frame_irq_disabled = self.state.apu.frame_counter & 0xc0 != 0;
        let irq_safely_quiet = !self.state.apu.irq_pending()
            && self.state.apu.frame_counter_write_delay == 0
            && frame_irq_disabled;
        self.ppu_deferral_enabled
            && self.ppu_deferral_budget != 0
            && self.apu_region == ApuRegion::Ntsc
            && matches!(self.state.mapper, MapperState::Nrom)
            && (interrupts_masked || irq_safely_quiet)
            && !self.state.oam_dma_pending
            && self.state.controller.pending_strobe_delay == 0
            && !self.state.ppu.nmi_cpu_pending
            && !self.state.ppu.nmi_cpu_pending_previous
            && self.state.apu.dmc.is_quiet()
    }

    /// Execute a bounded native block when no per-cycle device event can be
    /// observed before its final instruction boundary.
    #[cfg(feature = "jit")]
    fn try_run_jit_block(
        &mut self,
        rom_fingerprint: [u8; 32],
        remaining_instructions: u64,
        read_only: bool,
    ) -> bool {
        // Whether a block exists at this address is one array lookup, and it
        // is the test most often answered no: every instruction that reaches
        // the CPU's device registers has none. Asking it first keeps the
        // machine-state chain below off that path entirely.
        let prepared = if read_only {
            crate::jit_block::prepare_read_only(
                self.state.cpu.pc,
                rom_fingerprint,
                &self.cartridge.prg_rom,
            )
        } else {
            crate::jit_block::prepare(self.state.cpu.pc, rom_fingerprint, &self.cartridge.prg_rom)
        };
        let Some(prepared) = prepared else {
            return false;
        };

        if !self.headless_jit_state_is_batchable() {
            return false;
        }

        if u64::from(prepared.instruction_count) > remaining_instructions {
            return false;
        }
        if !crate::jit_block::can_apply(prepared, &self.state.cpu, &self.state.ram) {
            return false;
        }
        let pending_dots = self
            .ppu_pending_dots
            .saturating_add(u32::from(prepared.max_cycles).saturating_mul(3));
        if pending_dots >= self.ppu_deferral_budget {
            return false;
        }

        self.last_accesses.clear();
        let result = crate::jit_block::apply(
            prepared,
            &mut self.state.cpu,
            &mut self.state.ram,
            &self.cartridge.prg_rom,
        );
        debug_assert!(result.cycles <= prepared.max_cycles);
        debug_assert!(result.instruction_count <= prepared.instruction_count);
        if result.instruction_count == 0 {
            // A guarded address left the block before its first instruction
            // could change anything, so nothing ran and the interpreter takes
            // this instruction instead.
            return false;
        }
        self.state.cpu.pc = result.pc;
        self.state.cpu.current_opcode = result.last_opcode;
        self.state.cpu.cycles = self
            .state
            .cpu
            .cycles
            .saturating_add(u64::from(result.cycles));
        self.state.cpu.instructions = self
            .state
            .cpu
            .instructions
            .saturating_add(u64::from(result.instruction_count));
        self.state.cpu.status |= crate::cpu::FLAG_UNUSED;
        self.state.cpu_open_bus = result.open_bus;
        // Deferred cycles are already owed, so this block's cycles join them
        // rather than jumping ahead of them, and only while the whole run
        // stays inside one exactly batchable window.
        self.jit_batch_counts
            .add_block(u64::from(result.instruction_count));
        if self.apu_pending_cycles.saturating_add(result.cycles) <= self.apu_deferral_budget {
            self.apu_pending_cycles += result.cycles;
        } else {
            let owed = std::mem::take(&mut self.apu_pending_cycles);
            if owed != 0 {
                self.state.apu.clock_region_batched(owed, self.apu_region);
            }
            self.state
                .apu
                .clock_region_batched(result.cycles, self.apu_region);
            self.apu_deferral_budget = self.state.apu.batchable_cycles(self.apu_region);
        }
        self.state.timing.cpu_cycles = self
            .state
            .timing
            .cpu_cycles
            .saturating_add(u64::from(result.cycles));
        self.ppu_pending_dots = self
            .ppu_pending_dots
            .saturating_add(u32::from(result.cycles).saturating_mul(3));
        true
    }

    /// Advance a status-flag poll loop past the dots whose flag it cannot see.
    ///
    /// A game that waits on a PPU status flag spins on `LDA $2002`, and every
    /// one of those reads is an observation: the deferred beam has to be made
    /// exact underneath it, which splits the scanline the read lands on into
    /// two partial runs. SMB1's sprite-zero wait does this about 190 times a
    /// frame, and it is why the visible region batches as roughly 1.8 runs per
    /// line instead of one.
    ///
    /// The flag the loop waits on can only be set over a bounded stretch of
    /// beam, so every iteration before that stretch reads the same byte and
    /// leaves the CPU in the same state it started in. Those iterations are
    /// accounted in one step instead of executed, and the dots they produce
    /// join the deferred run, which then covers whole scanlines.
    ///
    /// Returns whether it consumed the loop. The first iteration always runs
    /// for real, so the CPU state this rests on is observed rather than
    /// predicted, and a loop that exits on that iteration needs no reasoning.
    #[cfg(feature = "jit")]
    fn batch_status_poll_loop(&mut self, remaining_instructions: u64) -> bool {
        const ITERATION_CYCLES: u32 = 9;
        const ITERATION_DOTS: u32 = ITERATION_CYCLES * 3;
        // One call covers at most this many iterations so the batched cycle
        // count stays inside the APU's `u16` span. The frame loop comes
        // straight back for the rest.
        const MAX_ITERATIONS: u32 = 1_024;

        let loop_pc = self.state.cpu.pc;
        let Some(mask) = self.status_poll_loop_mask(loop_pc) else {
            return false;
        };
        // Only the sprite-zero-hit wait is bounded by anything cheaper than
        // running the beam: vblank and overflow are already the deferral
        // budget's business.
        if mask != 0x40 || self.state.ppu.status & 0xC0 != 0 {
            return false;
        }
        if !self.headless_jit_state_is_batchable() || remaining_instructions < 3 {
            return false;
        }

        // Run one iteration for real. It resolves the deferred beam, so the
        // horizon below is measured from an exact position, and it leaves the
        // registers, flags and open bus that the skipped iterations repeat.
        for _ in 0..3 {
            self.step_instruction_deferred();
        }
        if self.state.cpu.pc != loop_pc || self.state.ppu.status & 0xC0 != 0 {
            return true;
        }

        // Both limits are measured from the exact beam, so the dots the loop
        // already owes come off them before the iterations are counted.
        let horizon = self
            .dots_until_sprite_zero_hit_possible()
            .saturating_sub(self.ppu_pending_dots);
        let budget = self
            .ppu_deferral_budget
            .saturating_sub(self.ppu_pending_dots)
            .saturating_sub(1);
        let iterations = horizon
            .min(budget)
            .div_euclid(ITERATION_DOTS)
            .min(
                u32::try_from(remaining_instructions.saturating_sub(3).div_euclid(3))
                    .unwrap_or(u32::MAX),
            )
            .min(MAX_ITERATIONS);
        if iterations == 0 {
            return true;
        }

        let cycles = iterations * ITERATION_CYCLES;
        let batched = u16::try_from(cycles).unwrap_or(u16::MAX);
        debug_assert_eq!(u32::from(batched), cycles);
        self.state.cpu.cycles = self.state.cpu.cycles.saturating_add(u64::from(cycles));
        self.state.cpu.instructions = self
            .state
            .cpu
            .instructions
            .saturating_add(u64::from(iterations) * 3);
        self.state.timing.cpu_cycles = self
            .state
            .timing
            .cpu_cycles
            .saturating_add(u64::from(cycles));
        if self.apu_pending_cycles.saturating_add(batched) <= self.apu_deferral_budget {
            self.apu_pending_cycles += batched;
        } else {
            let owed = std::mem::take(&mut self.apu_pending_cycles);
            if owed != 0 {
                self.state.apu.clock_region_batched(owed, self.apu_region);
            }
            self.state
                .apu
                .clock_region_batched(batched, self.apu_region);
            self.apu_deferral_budget = self.state.apu.batchable_cycles(self.apu_region);
        }
        self.ppu_pending_dots += iterations * ITERATION_DOTS;
        debug_assert!(self.ppu_pending_dots < self.ppu_deferral_budget);
        true
    }

    /// Return the flag mask a `LDA $2002 / AND #mask / BEQ` loop waits on.
    ///
    /// Only a self-branch counts: the loop has to return to the read it came
    /// from for its iterations to be interchangeable. Reading through the
    /// fixed `$8000` window is what restricts this to a static board.
    #[cfg(feature = "jit")]
    fn status_poll_loop_mask(&self, pc: u16) -> Option<u8> {
        if pc < 0x8000 || !matches!(self.state.mapper, MapperState::Nrom) {
            return None;
        }
        let window = &self.cartridge.prg_rom;
        if !window.len().is_power_of_two() {
            return None;
        }
        let byte = |offset: u16| {
            let address = pc.checked_add(offset)?;
            (address >= 0x8000).then(|| window[usize::from(address - 0x8000) & (window.len() - 1)])
        };
        // LDA $2002 / AND #mask / BEQ back to the LDA. The displacement is
        // measured from the byte after the branch, so -7 returns to `pc`.
        //
        // The mask is what makes the iterations interchangeable: it leaves the
        // accumulator zero and the flags fixed whatever the read returned. A
        // bare `LDA $2002 / BPL` loop keeps the whole byte, whose low bits are
        // the decaying open bus, so its iterations are not a fixed point and
        // this cannot stand in for them.
        if byte(0)? != 0xAD || byte(1)? != 0x02 || byte(2)? != 0x20 {
            return None;
        }
        if byte(3)? != 0x29 || byte(5)? != 0xF0 || byte(6)? != 0xF9 {
            return None;
        }
        let mask = byte(4)?;
        mask.is_power_of_two().then_some(mask)
    }

    /// Return how many dots may pass before a sprite-zero hit could be set.
    ///
    /// The hit needs both background and sprites enabled and sprite zero in
    /// range on the line being drawn, so the beam has to reach the first line
    /// the sprite covers before the flag can move. A poll loop changes neither
    /// the mask nor OAM, so this holds for as long as the loop runs.
    #[cfg(feature = "jit")]
    fn dots_until_sprite_zero_hit_possible(&self) -> u32 {
        let dots_per_line = u32::from(PPU_DOTS_PER_SCANLINE);
        let position =
            u32::from(self.state.ppu.scanline) * dots_per_line + u32::from(self.state.ppu.dot);
        // Without both halves of rendering enabled the comparator never runs,
        // so only the deferral budget's vblank edge bounds the wait.
        let first_line = if self.state.ppu.mask & 0x18 == 0x18 {
            // The sprite occupies the lines just below its OAM `y`, and the
            // evaluator only selects it on a visible line.
            u32::from(self.state.ppu.oam[0]).saturating_add(1).min(240)
        } else {
            240
        };
        let first_dot = first_line * dots_per_line;
        first_dot.saturating_sub(position)
    }

    /// Borrow the indexed 256×240 visible output.
    #[must_use]
    pub const fn frame_buffer(&self) -> &FrameBuffer {
        &self.frame_buffer
    }

    /// Enable or disable visible-pixel commits while preserving PPU timing
    /// and internal rendering state. Disabled output is appropriate for
    /// headless search; video/conformance callers should leave it enabled.
    pub fn set_video_output_enabled(&mut self, enabled: bool) {
        self.video_output_enabled = enabled;
    }

    /// Return the beam position, including dots the CPU has produced but the
    /// PPU has not yet executed.
    ///
    /// A caller that steps with [`Self::step_instruction_deferring`] must read
    /// the beam through this instead of the raw PPU registers. Deferred runs
    /// never cross a frame boundary, so no odd-frame skip applies here.
    #[must_use]
    pub fn beam_position(&self) -> (u16, u16) {
        if self.ppu_pending_dots == 0 {
            return (self.state.ppu.scanline, self.state.ppu.dot);
        }
        let dots_per_line = u32::from(PPU_DOTS_PER_SCANLINE);
        let position = u32::from(self.state.ppu.scanline) * dots_per_line
            + u32::from(self.state.ppu.dot)
            + self.ppu_pending_dots;
        (
            u16::try_from(position / dots_per_line).unwrap_or(u16::MAX),
            u16::try_from(position % dots_per_line).unwrap_or_default(),
        )
    }

    /// Execute one instruction, leaving its PPU dots deferred.
    ///
    /// This lets a run of dots execute as one uninterrupted batch instead of
    /// the three-dot slices a CPU cycle imposes. The completed frame count
    /// stays current, but the rest of the PPU does not: read the beam through
    /// [`Self::beam_position`], and call [`Self::sync_ppu_dots`] before
    /// reading any other PPU state or handing the machine to an observer.
    pub fn step_instruction_deferring(&mut self) -> CpuStep {
        self.step_instruction_deferred()
    }

    /// Execute the largest safe unobserved unit while leaving PPU dots
    /// deferred, returning the number of completed CPU instructions.
    ///
    /// The optional JIT may execute a guarded native block. All other builds,
    /// engines, and machine states execute exactly one interpreter/JIT
    /// instruction. Callers must use this only before a machine-owned event
    /// boundary; arbitrary external handoff phases still require
    /// [`Self::step_instruction_deferring`].
    pub fn step_unobserved_deferring(&mut self, remaining_instructions: u64) -> u64 {
        #[cfg(feature = "jit")]
        {
            let instructions_before = self.state.cpu.instructions;
            if self.execution_engine == ExecutionEngine::Jit
                && self.try_run_jit_block(self.jit_rom_fingerprint, remaining_instructions, false)
            {
                return self
                    .state
                    .cpu
                    .instructions
                    .saturating_sub(instructions_before);
            }
        }
        #[cfg(not(feature = "jit"))]
        let _ = remaining_instructions;
        self.step_instruction_deferred();
        1
    }

    /// Execute a native unit only when it cannot mutate internal CPU RAM.
    ///
    /// This supports sparse observers whose complete event surface is RAM
    /// mutation. A return of zero means the caller must execute and observe
    /// one ordinary instruction. Any I/O, unsupported operation, or possible
    /// RAM write is therefore handled at the exact interpreter/JIT boundary.
    pub fn run_read_only_jit_block_deferring(&mut self, remaining_instructions: u64) -> u64 {
        #[cfg(feature = "jit")]
        {
            let instructions_before = self.state.cpu.instructions;
            if self.execution_engine == ExecutionEngine::Jit
                && self.try_run_jit_block(self.jit_rom_fingerprint, remaining_instructions, true)
            {
                return self
                    .state
                    .cpu
                    .instructions
                    .saturating_sub(instructions_before);
            }
        }
        #[cfg(not(feature = "jit"))]
        let _ = remaining_instructions;
        0
    }

    /// Allow PPU dots to be deferred until the caller synchronizes.
    ///
    /// A caller may only enable this while nothing can observe the machine
    /// between instructions. It must read the beam through
    /// [`Self::beam_position`] while enabled, and must disable it through
    /// [`Self::sync_ppu_dots`] before returning control.
    pub fn set_ppu_deferral_enabled(&mut self, enabled: bool) {
        self.ppu_deferral_enabled = enabled;
        // A zero budget makes the first deferred dots resolve the real one.
        self.ppu_deferral_budget = 0;
        self.apu_deferral_budget = 0;
    }

    /// End any deferral window and execute every deferred PPU dot.
    pub fn sync_ppu_dots(&mut self) {
        self.ppu_deferral_enabled = false;
        self.drain_ppu();
    }

    /// Execute one instruction and service any pending DMA or NMI.
    pub fn step_instruction(&mut self) -> CpuStep {
        self.drain_ppu();
        let step = self.step_instruction_deferred();
        self.drain_ppu();
        step
    }

    /// Execute one instruction and any interrupt sequence it polled, leaving
    /// PPU dots deferred.
    ///
    /// Only the frame loop uses this, and only between points where nothing
    /// can observe the machine.
    fn step_instruction_deferred(&mut self) -> CpuStep {
        self.last_accesses.clear();
        let execution_engine = self.execution_engine;
        let interrupts_enabled_before =
            self.state.cpu.status & crate::cpu::FLAG_INTERRUPT_DISABLE == 0;
        let (step, irq_polled, nmi_polled) = self.run_cpu(|cpu, bus| {
            bus.cpu_instruction_active = true;
            bus.begin_instruction();
            let step = Cpu::step_with_engine(cpu, bus, execution_engine);
            let (irq, nmi) = bus.polled_interrupts(&step);
            bus.cpu_instruction_active = false;
            (step, irq, nmi)
        });
        if step.info.operation == crate::cpu::Operation::Brk {
            // Interrupt sequences do not poll, so the handler's first
            // instruction always runs.
            return step;
        }
        if nmi_polled {
            self.state.ppu.nmi_cpu_pending = false;
            self.state.ppu.nmi_cpu_pending_previous = false;
            self.run_cpu(|cpu, bus| Cpu::nmi(cpu, bus));
            return step;
        }
        // RTI restores the I flag before it polls. CLI, SEI, and PLP change it
        // after they poll, so the value from before the instruction applies.
        let interrupts_enabled = if step.info.operation == crate::cpu::Operation::Rti {
            self.state.cpu.status & crate::cpu::FLAG_INTERRUPT_DISABLE == 0
        } else {
            interrupts_enabled_before
        };
        if irq_polled && interrupts_enabled {
            self.run_cpu(|cpu, bus| {
                let _ = Cpu::irq_sampled(cpu, bus, true);
            });
        }
        step
    }

    /// Run a CPU operation and charge the CPU for cycles it spent halted.
    fn run_cpu<R>(&mut self, operation: impl FnOnce(&mut CpuState, &mut MachineBus<'_>) -> R) -> R {
        self.with_cpu(|cpu, bus| {
            let result = operation(cpu, bus);
            cpu.cycles = cpu.cycles.saturating_add(u64::from(bus.dma_cycles));
            result
        })
    }

    /// Complete DMA requested outside instruction execution.
    fn finish_requested_dma(&mut self) {
        self.run_cpu(|cpu, bus| {
            if bus.dma_requested() {
                bus.run_dma(cpu.pc);
            }
        });
    }

    /// Execute at most a bounded number of instructions.
    pub fn run_instructions(&mut self, count: u64) -> u64 {
        let mut completed = 0;
        while completed < count && !self.state.cpu.halted {
            self.step_instruction();
            completed += 1;
        }
        completed
    }

    /// Read a byte through the CPU bus without advancing time.
    pub fn read_cpu(&mut self, address: u16) -> u8 {
        self.drain_ppu();
        let value = self.with_cpu(|_, bus| bus.read(address));
        self.drain_ppu();
        value
    }

    /// Write a byte through the CPU bus without advancing time.
    pub fn write_cpu(&mut self, address: u16, value: u8) {
        self.drain_ppu();
        self.with_cpu(|_, bus| bus.write(address, value));
        self.finish_requested_dma();
        self.drain_ppu();
    }

    /// Read a byte from PPU address space without changing the CPU state.
    pub fn read_ppu(&mut self, address: u16) -> u8 {
        self.drain_ppu();
        self.with_cpu(|_, bus| bus.read_ppu_memory(address))
    }

    /// Write a byte to PPU address space without changing the CPU state.
    pub fn write_ppu(&mut self, address: u16, value: u8) {
        // Dots owed from earlier cycles fetch through the memory this write is
        // about to change, so they run first.
        self.drain_ppu();
        self.with_cpu(|_, bus| bus.write_ppu_memory(address, value));
    }

    /// Advance the PPU by exact dots without executing CPU instructions.
    pub fn clock_ppu_dots(&mut self, dots: u16) {
        self.drain_ppu();
        // This API is also used by small deterministic fixtures that seed
        // PPU registers directly instead of issuing CPU writes. Synchronize
        // the internal rendering latches at that explicit boundary; normal
        // emulation reaches `tick_ppu_dot` through timed CPU cycles and keeps
        // the hardware one-dot write propagation delay.
        let rendering_enabled = self.state.ppu.mask & 0x18 != 0;
        self.state.ppu.rendering_enabled = rendering_enabled;
        self.state.ppu.previous_rendering_enabled = rendering_enabled;
        self.with_cpu(|_, bus| bus.clock_ppu_dots(dots));
    }

    /// Advance exactly one NTSC PPU frame without executing CPU instructions.
    ///
    /// This models a reset-held startup frame: the PPU continues to run while
    /// the CPU remains at its reset vector and no controller frame is applied.
    pub fn clock_ppu_frame(&mut self) {
        let scanlines = if self.apu_region == ApuRegion::Pal {
            312
        } else {
            SCANLINES_PER_NTSC_FRAME
        };
        for _ in 0..scanlines {
            self.clock_ppu_dots(PPU_DOTS_PER_SCANLINE);
        }
    }

    /// Advance a bounded number of reset-held NTSC PPU frames.
    pub fn clock_ppu_frames(&mut self, frames: u16) {
        for _ in 0..frames {
            self.clock_ppu_frame();
        }
    }

    /// Advance the machine by CPU cycles without executing an instruction.
    pub fn clock_cpu_cycles(&mut self, cycles: u16) {
        self.drain_ppu();
        self.with_cpu(|cpu, bus| {
            bus.tick(cycles);
            cpu.cycles = cpu.cycles.saturating_add(u64::from(cycles));
        });
        self.finish_requested_dma();
        self.drain_ppu();
    }

    #[allow(clippy::too_many_lines)]
    fn with_cpu<R>(
        &mut self,
        operation: impl FnOnce(&mut CpuState, &mut MachineBus<'_>) -> R,
    ) -> R {
        let apu_region = self.apu_region;
        let video_output_enabled = self.video_output_enabled;
        // A DMC trace observes the APU on every CPU cycle, so it is the one
        // consumer whose cycles cannot run late.
        let apu_deferral_available = self.dmc_trace.is_none();
        let jit_headless_ppu_batching = self.execution_engine == ExecutionEngine::Jit
            && self.ppu_deferral_enabled
            && !video_output_enabled;
        // The mapper variant is the only input to these board facts, so a
        // machine given a different board re-derives them here rather than on
        // every access.
        let mapper_variant = std::mem::discriminant(&self.state.mapper);
        if self.bus_profile_mapper != mapper_variant {
            self.bus_profile = BusProfile::derive(&self.state.mapper, &self.cartridge);
            self.bus_profile_mapper = mapper_variant;
        }
        let bus_profile = self.bus_profile;
        let NesMachine {
            state,
            cartridge,
            frame_buffer,
            last_accesses,
            dmc_trace,
            dmc_trace_limit,
            ppu_pending_dots,
            ppu_deferral_budget,
            apu_pending_cycles,
            apu_deferral_budget,
            #[cfg(feature = "jit")]
            jit_batch_counts,
            ..
        } = self;
        let NesState {
            cpu,
            ppu,
            ram,
            ppu_ram,
            prg_ram,
            chr_ram,
            apu,
            mapper,
            cpu_open_bus,
            oam_dma_page,
            oam_dma_index,
            oam_dma_pending,
            controller,
            timing,
        } = state;
        let ppu_deferral_enabled = self.ppu_deferral_enabled;
        let chr_fetch_is_direct =
            bus_profile.chr_mapping_is_static && cartridge.chr_rom.len() >= 0x2000;
        // A board whose `$8000` window never moves maps straight into the
        // cartridge image, so an instruction fetch can read it without the
        // bank decode. Both NROM sizes are powers of two, which is what lets
        // the mirror be a mask.
        let static_prg_window: &[u8] =
            if bus_profile.prg_mapping_is_static && cartridge.prg_rom.len().is_power_of_two() {
                &cartridge.prg_rom
            } else {
                &[]
            };
        let static_chr_window: &[u8; STATIC_CHR_WINDOW_BYTES] = cartridge
            .chr_rom
            .get(..STATIC_CHR_WINDOW_BYTES)
            .and_then(|window| window.try_into().ok())
            .unwrap_or(&EMPTY_STATIC_CHR_WINDOW);
        let static_mirroring = bus_profile.static_mirroring;
        let static_nametable_bases = bus_profile.static_nametable_bases;
        let mapper_watches_ppu_address = bus_profile.mapper_watches_ppu_address;
        let mut bus = MachineBus {
            cartridge,
            mapper,
            ram,
            ppu_ram,
            prg_ram,
            chr_ram,
            apu,
            cpu_open_bus,
            oam_dma_page,
            oam_dma_index,
            oam_dma_pending,
            ppu,
            controller,
            timing,
            apu_region,
            frame_buffer,
            video_output_enabled,
            accesses: last_accesses,
            dmc_trace,
            dmc_trace_limit: *dmc_trace_limit,
            bus_cycles: 0,
            dma_cycles: 0,
            cpu_halted_by_dma: false,
            pad_read: None,
            previous_pad_read: None,
            cpu_instruction_active: false,
            instruction_cycles: 0,
            irq_sampled_cycles: 0,
            nmi_sampled_cycles: 0,
            suppress_mapper_ppu_hooks: false,
            chr_fetch_is_direct,
            static_prg_window,
            static_chr_window,
            static_mirroring,
            static_nametable_bases,
            mapper_watches_ppu_address,
            jit_headless_ppu_batching,
            pending_ppu_dots: ppu_pending_dots,
            deferral_budget: ppu_deferral_budget,
            pending_apu_cycles: apu_pending_cycles,
            apu_deferral_budget,
            #[cfg(feature = "jit")]
            jit_batch_counts,
            defer_apu: apu_deferral_available,
            // A board that counts PPU bus addresses turns each fetch into a
            // CPU-visible IRQ edge, so its dots have to reach the mapper in
            // cycle order and cannot be deferred.
            defer_ppu_dots: ppu_deferral_enabled && !mapper_watches_ppu_address,
        };
        operation(cpu, &mut bus)
    }

    /// Execute every deferred PPU dot.
    ///
    /// Deferred dots may outlive one bus operation, but never a public method:
    /// anything that can observe the machine from outside runs after this, so
    /// the PPU it sees is exactly the PPU an eager run would have left.
    fn drain_ppu(&mut self) {
        #[cfg(feature = "jit")]
        if self.jit_batch_counts != crate::jit::PpuBatchCounts::default() {
            crate::jit::record_frame_counts(std::mem::take(&mut self.jit_batch_counts));
        }
        if self.apu_pending_cycles != 0 {
            let cycles = std::mem::take(&mut self.apu_pending_cycles);
            self.state.apu.clock_region_batched(cycles, self.apu_region);
            // The budget counted from before the cycles that just ran.
            self.apu_deferral_budget = 0;
        }
        if self.ppu_pending_dots != 0 {
            self.with_cpu(|_, bus| bus.sync_ppu());
        }
    }

    #[cfg(test)]
    fn run_ppu_dots_for_differential(&mut self, dots: u32, batching: bool) {
        self.with_cpu(|_, bus| {
            bus.jit_headless_ppu_batching = batching;
            bus.run_ppu_dots(dots);
        });
        // The batching counts are diagnostics, not emulated state, and a
        // comparison is an observation like any other.
        #[cfg(feature = "jit")]
        crate::jit::record_frame_counts(std::mem::take(&mut self.jit_batch_counts));
    }
}

// The bus carries the CPU-visible machine parts plus the fixed board
// capabilities resolved for this instruction; the flags are independent
// facts about the cartridge rather than a state enum.
#[allow(clippy::struct_excessive_bools)]
struct MachineBus<'a> {
    cartridge: &'a Cartridge,
    mapper: &'a mut MapperState,
    ram: &'a mut [u8; 0x0800],
    ppu_ram: &'a mut [u8; 0x1000],
    prg_ram: &'a mut [u8; 0x2000],
    chr_ram: &'a mut [u8; 0x2000],
    apu: &'a mut ApuState,
    cpu_open_bus: &'a mut u8,
    oam_dma_page: &'a mut u8,
    oam_dma_index: &'a mut u16,
    oam_dma_pending: &'a mut bool,
    ppu: &'a mut PpuState,
    frame_buffer: &'a mut FrameBuffer,
    controller: &'a mut ControllerState,
    timing: &'a mut crate::timing::TimingState,
    apu_region: ApuRegion,
    video_output_enabled: bool,
    accesses: &'a mut Vec<BusAccess>,
    dmc_trace: &'a mut Option<Vec<DmcTraceEvent>>,
    dmc_trace_limit: usize,
    bus_cycles: u16,
    /// Cycles this operation spent halted by DMA.
    dma_cycles: u16,
    cpu_halted_by_dma: bool,
    /// Controller port read on the current cycle and the bit it returned.
    pad_read: Option<(u16, u8)>,
    /// Controller port read on the cycle before this one.
    previous_pad_read: Option<(u16, u8)>,
    cpu_instruction_active: bool,
    instruction_cycles: u16,
    /// Instruction cycles that ended with the IRQ line asserted.
    irq_sampled_cycles: u16,
    /// Instruction cycles that ended with an unserviced NMI edge latched.
    nmi_sampled_cycles: u16,
    suppress_mapper_ppu_hooks: bool,
    /// Pattern fetches resolve directly to the cartridge's CHR-ROM window.
    ///
    /// Set only for boards without CHR banking whose CHR-ROM covers the whole
    /// pattern range, so a renderer fetch is the raw indexed byte.
    chr_fetch_is_direct: bool,
    /// Fixed-size CHR-ROM window for bounds-free masked pattern fetches.
    /// Ineligible boards receive an unused zero window and remain on the
    /// generic mapper path.
    /// Immutable `$8000` window on a board whose PRG mapping never moves,
    /// empty when the bank decode is required.
    static_prg_window: &'a [u8],
    static_chr_window: &'a [u8; STATIC_CHR_WINDOW_BYTES],
    /// Nametable mirroring fixed by the cartridge header, when the board has
    /// no mirroring register and no alternate nametable source.
    static_mirroring: Option<Mirroring>,
    /// Physical nametable starts for the fixed mirroring mode, or zeroes for
    /// boards that cannot use the static headless renderer.
    static_nametable_bases: [usize; 4],
    /// The board changes state from PPU bus addresses, so every fetch must be
    /// reported to it.
    mapper_watches_ppu_address: bool,
    /// The selected JIT owns this unobserved, video-disabled dot span.
    ///
    /// This is a runtime scheduling capability, not emulated state. The
    /// scalar scheduler remains authoritative for every other caller.
    jit_headless_ppu_batching: bool,
    /// PPU dots owed by the CPU but not yet executed.
    pending_ppu_dots: &'a mut u32,
    /// Dots that may still be deferred before the PPU must be brought current.
    deferral_budget: &'a mut u32,
    /// CPU cycles owed to the APU but not yet applied.
    pending_apu_cycles: &'a mut u16,
    /// Cycles that may still be deferred before the APU must be current.
    apu_deferral_budget: &'a mut u16,
    /// This frame's PPU batching counts.
    #[cfg(feature = "jit")]
    jit_batch_counts: &'a mut crate::jit::PpuBatchCounts,
    /// Whether new APU cycles may be deferred, or must run as produced.
    defer_apu: bool,
    /// Whether new dots may be deferred, or must run as they are produced.
    ///
    /// Deferral is only available to boards that do not observe PPU bus
    /// addresses; an A12 edge counter needs its fetches in cycle order.
    defer_ppu_dots: bool,
}

impl CpuBus for MachineBus<'_> {
    fn read(&mut self, address: u16) -> u8 {
        if matches!(address, 0x4000..=0x401F) {
            // The APU status register and the controller/DMA registers that
            // share its block are about to be observed.
            self.sync_apu();
            // The access can start the DMC or restart the frame sequencer, so the
            // budget is worked out again after the next cycle.
            *self.apu_deferral_budget = 0;
        }
        if matches!(address, 0x2000..=0x3FFF) {
            // The PPU is about to be observed, so it must be current.
            self.sync_ppu();
        }
        let value = match address {
            0x0000..=0x1FFF => self.ram[usize::from(address & 0x07FF)],
            0x2000..=0x3FFF => self.read_ppu_register(address & 0x0007),
            0x4015 => {
                let value = self.apu.read_status();
                self.record_dmc_event(DmcTraceKind::StatusRead, address, value);
                value
            }
            0x4016 | 0x4017 => (*self.cpu_open_bus & !0x01) | self.read_pad(address),
            0x5000..=0x5FFF
                if matches!(
                    self.mapper,
                    MapperState::Mmc5 { .. } | MapperState::Action53 { .. }
                ) =>
            {
                self.mapper
                    .read_prg_bus(self.cartridge, self.prg_ram, address)
            }
            0x8000..=0xFFFF if !self.static_prg_window.is_empty() => {
                let window = self.static_prg_window;
                window[usize::from(address - 0x8000) & (window.len() - 1)]
            }
            0x6000..=0xFFFF => self
                .mapper
                .read_prg_bus(self.cartridge, self.prg_ram, address),
            _ => *self.cpu_open_bus,
        };
        *self.cpu_open_bus = value;
        self.accesses.push(BusAccess {
            address,
            value,
            kind: BusAccessKind::Read,
        });
        self.sample_irq_line();
        value
    }

    fn write(&mut self, address: u16, value: u8) {
        if matches!(address, 0x4000..=0x401F) {
            // Every APU register write changes the state the deferred run
            // would have advanced, so that run has to land first.
            self.sync_apu();
            // The access can start the DMC or restart the frame sequencer, so the
            // budget is worked out again after the next cycle.
            *self.apu_deferral_budget = 0;
        }
        if matches!(address, 0x2000..=0x3FFF | 0x4014 | 0x4020..=0xFFFF) {
            // A PPU register write, the OAM DMA a `$4014` write starts, and a
            // cartridge write that can re-bank CHR or change mirroring all
            // change what a fetch would see. Dots owed from earlier CPU cycles
            // must therefore run against the mapping they were produced under,
            // before this write lands.
            self.sync_ppu();
        }
        *self.cpu_open_bus = value;
        self.accesses.push(BusAccess {
            address,
            value,
            kind: BusAccessKind::Write,
        });
        if matches!(address, 0x4010..=0x4013 | 0x4015) {
            self.record_dmc_event(DmcTraceKind::RegisterWrite, address, value);
        }
        match address {
            0x0000..=0x1FFF => self.ram[usize::from(address & 0x07FF)] = value,
            0x2000..=0x3FFF => self.write_ppu_register(address & 0x0007, value),
            0x4000..=0x4013 | 0x4015 | 0x4017 => {
                self.apu
                    .write_register_at(address, value, self.timing.cpu_cycles);
            }
            0x4014 => {
                *self.oam_dma_page = value;
                *self.oam_dma_index = 0;
                *self.oam_dma_pending = true;
            }
            0x4016 => self.controller.queue_strobe(value, self.timing.cpu_cycles),
            0x5000..=0x5FFF
                if matches!(
                    self.mapper,
                    MapperState::Mmc5 { .. } | MapperState::Action53 { .. }
                ) =>
            {
                self.mapper
                    .write_prg(self.cartridge, self.prg_ram, address, value);
            }
            0x6000..=0xFFFF => {
                self.mapper
                    .write_prg(self.cartridge, self.prg_ram, address, value);
            }
            _ => {}
        }
        self.sample_irq_line();
    }

    /// Advance one CPU cycle without an intervening CPU memory operation.
    fn tick(&mut self, cycles: u16) {
        for _ in 0..cycles {
            self.begin_timed_cpu_cycle();
            self.finish_timed_cpu_cycle();
        }
    }

    fn read_cycle(&mut self, address: u16) -> u8 {
        if self.dma_requested() {
            self.run_dma(address);
        }
        self.bus_cycles = self.bus_cycles.saturating_add(1);
        self.begin_timed_cpu_cycle();
        let value = self.read(address);
        self.finish_timed_cpu_cycle();
        value
    }

    fn write_cycle(&mut self, address: u16, value: u8) {
        self.bus_cycles = self.bus_cycles.saturating_add(1);
        self.begin_timed_cpu_cycle();
        self.write(address, value);
        self.finish_timed_cpu_cycle();
    }

    fn bus_cycle_count(&self) -> u16 {
        self.bus_cycles
    }

    fn begin_instruction(&mut self) {
        self.instruction_cycles = 0;
        self.irq_sampled_cycles = 0;
        self.nmi_sampled_cycles = 0;
    }

    fn nmi_pending(&self) -> bool {
        self.ppu.nmi_cpu_pending && self.ppu.nmi_cpu_pending_previous
    }

    fn consume_nmi(&mut self) -> bool {
        if !self.ppu.nmi_cpu_pending {
            return false;
        }
        self.ppu.nmi_cpu_pending = false;
        self.ppu.nmi_cpu_pending_previous = false;
        true
    }
}

impl MachineBus<'_> {
    /// Read one bit from a controller port.
    ///
    /// A port's output-enable line stays asserted across back-to-back reads,
    /// so the controller only sees the first of them.
    fn read_pad(&mut self, address: u16) -> u8 {
        let bit = match self.previous_pad_read {
            Some((previous, bit)) if previous == address => bit,
            _ if address == 0x4016 => self.controller.read_port1(),
            _ => self.controller.read_port2(),
        };
        self.pad_read = Some((address, bit));
        bit
    }

    /// Return whether the instruction's interrupt polls saw an IRQ and an NMI.
    fn polled_interrupts(&self, step: &CpuStep) -> (bool, bool) {
        let polls = interrupt_poll_cycles(step.cycles, step.branch_taken, step.branch_page_crossed);
        (
            self.irq_sampled_cycles & polls != 0,
            self.nmi_sampled_cycles & polls != 0,
        )
    }

    fn pre_render_scanline(&self) -> u16 {
        if self.apu_region == ApuRegion::Pal {
            311
        } else {
            PRE_RENDER_SCANLINE
        }
    }

    fn scanlines_per_frame(&self) -> u16 {
        if self.apu_region == ApuRegion::Pal {
            312
        } else {
            262
        }
    }

    fn tv_color(&self, color: u8) -> u16 {
        self.tv_color_for_mask(color, self.ppu.mask)
    }

    fn record_line_emphasis(&mut self, line: usize, mask: u8) {
        let emphasis = mask >> 5;
        // PAL swaps the red and green emphasis bits.
        self.frame_buffer.line_emphasis[line] = if self.apu_region == ApuRegion::Pal {
            (emphasis & 4) | ((emphasis & 1) << 1) | ((emphasis >> 1) & 1)
        } else {
            emphasis
        };
    }

    /// Combine a palette color with the emphasis bits, as a nine-bit value.
    fn tv_color_for_mask(&self, color: u8, mask: u8) -> u16 {
        let color = if mask & 0x01 != 0 {
            color & 0x30
        } else {
            color & 0x3F
        };
        // PAL swaps the red and green emphasis bits.
        let (red_bit, green_bit) = if self.apu_region == ApuRegion::Pal {
            (0x40, 0x20)
        } else {
            (0x20, 0x40)
        };
        u16::from(color)
            | u16::from(mask & red_bit != 0) << 6
            | u16::from(mask & green_bit != 0) << 7
            | u16::from(mask & 0x80 != 0) << 8
    }

    /// Start a CPU bus cycle: clock everything driven by M2, then the PPU dots
    /// that elapse before the memory access.
    ///
    /// Two of a cycle's three dots run before the access and one after it.
    /// The split matters to mappers that watch the PPU bus, because an A12
    /// edge can fall on either side of a CPU register write.
    fn begin_timed_cpu_cycle(&mut self) {
        self.timing.cpu_cycles = self.timing.cpu_cycles.saturating_add(1);
        self.previous_pad_read = std::mem::take(&mut self.pad_read);
        if self.defer_apu {
            if *self.pending_apu_cycles < *self.apu_deferral_budget {
                *self.pending_apu_cycles += 1;
            } else {
                // The budget is the largest exactly batchable run, so this
                // cycle would cross an event the batch cannot express.
                self.sync_apu();
                self.apu.clock_region(1, self.apu_region);
                *self.apu_deferral_budget = self.apu.batchable_cycles(self.apu_region);
            }
        } else {
            self.clock_apu_with_trace();
        }
        self.mapper.on_cpu_cycle();
        self.controller.clock_cpu_cycle();
        if self.cpu_instruction_active && !self.cpu_halted_by_dma {
            self.instruction_cycles = self.instruction_cycles.saturating_add(1);
        }
        self.tick_ppu_dot_group(DOTS_BEFORE_CPU_ACCESS);
        if self.apu_region == ApuRegion::Pal {
            self.timing.ppu_region_phase = (self.timing.ppu_region_phase + 1) % 5;
        }
    }

    /// Clock the APU by one cycle and record what the DMC did.
    fn clock_apu_with_trace(&mut self) {
        let before = self.apu.dmc;
        let irq_before = self.apu.dmc_irq;
        self.apu.clock_region(1, self.apu_region);
        let after = self.apu.dmc;
        if before.output_level != after.output_level
            || before.bits_remaining != after.bits_remaining
            || before.silence != after.silence
            || before.sample_buffer_empty != after.sample_buffer_empty
        {
            self.record_dmc_event(DmcTraceKind::Output, 0, after.output_level);
        }
        if irq_before != self.apu.dmc_irq {
            self.record_dmc_event(DmcTraceKind::Irq, 0, u8::from(self.apu.dmc_irq));
        }
    }

    /// Run the PPU dots after the memory access, then sample the interrupt
    /// lines. PAL inserts a fourth dot on every fifth cycle.
    fn finish_timed_cpu_cycle(&mut self) {
        let extra_pal_dot = self.apu_region == ApuRegion::Pal && self.timing.ppu_region_phase == 0;
        let dots = u16::try_from(PPU_DOTS_PER_CPU_CYCLE).unwrap_or_default()
            - DOTS_BEFORE_CPU_ACCESS
            + u16::from(extra_pal_dot);
        self.tick_ppu_dot_group(dots);
        self.sample_nmi_line();
        self.sample_irq_line();
    }

    /// Latch a rising NMI edge, and record whether one is waiting at the end
    /// of this instruction cycle.
    fn sample_nmi_line(&mut self) {
        self.ppu.nmi_cpu_pending_previous = self.ppu.nmi_cpu_pending;
        if !self.ppu.nmi_line_previous && self.ppu.nmi_line {
            self.ppu.nmi_cpu_pending = true;
        }
        self.ppu.nmi_line_previous = self.ppu.nmi_line;
        if self.cpu_instruction_active && !self.cpu_halted_by_dma && self.ppu.nmi_cpu_pending {
            self.nmi_sampled_cycles |= 1_u16 << self.instruction_cycles.min(15);
        }
    }

    fn record_dmc_event(&mut self, kind: DmcTraceKind, address: u16, value: u8) {
        let Some(trace) = self.dmc_trace.as_mut() else {
            return;
        };
        if trace.len() >= self.dmc_trace_limit {
            return;
        }
        let dmc = self.apu.dmc;
        trace.push(DmcTraceEvent {
            cpu_cycle: self.timing.cpu_cycles,
            kind,
            address,
            value,
            output_level: dmc.output_level,
            bytes_remaining: dmc.bytes_remaining,
            bits_remaining: dmc.bits_remaining,
            silence: dmc.silence,
            irq: self.apu.dmc_irq,
        });
    }

    fn irq_pending(&self) -> bool {
        self.apu.irq_pending() || self.mapper.irq_pending()
    }

    fn sample_irq_line(&mut self) {
        if self.cpu_instruction_active && !self.cpu_halted_by_dma && self.irq_pending() {
            self.irq_sampled_cycles |= 1_u16 << self.instruction_cycles.min(15);
        }
    }

    fn raise_nmi_line(&mut self, from_enable: bool) {
        if !self.ppu.nmi_line {
            self.ppu.nmi_line = true;
            // Keep the PPU-side latch visible to direct state/PPU fixtures;
            // the CPU-side request is created only by `sample_nmi_line`.
            self.ppu.nmi_pending = true;
            self.ppu.nmi_delay = 0;
            self.ppu.nmi_pending_from_enable = from_enable;
            self.ppu.nmi_edge_delay_dots = 0;
        }
    }

    fn clock_ppu_dots(&mut self, dots: u16) {
        self.tick_ppu_dot_group(dots);
        self.sync_ppu();
    }

    /// Run one uninterrupted group of PPU dots.
    ///
    /// The PPU data-bus decay counters are only read or refreshed by CPU
    /// register accesses, and a dot group never spans one, so the whole group
    /// decays in a single pass instead of once per dot. The pass clears the
    /// same bus bits and leaves the same counter values as the per-dot walk.
    fn tick_ppu_dot_group(&mut self, dots: u16) {
        if dots == 0 {
            return;
        }
        if self.defer_ppu_dots {
            *self.pending_ppu_dots += u32::from(dots);
            if *self.pending_ppu_dots < *self.deferral_budget {
                return;
            }
            // The run has reached the next beam event the CPU can observe, so
            // resolve it exactly rather than reasoning about it.
            self.sync_ppu();
            return;
        }
        self.run_ppu_dots(u32::from(dots));
    }

    /// Apply every deferred CPU cycle, leaving the APU current with the CPU.
    ///
    /// This must run before anything can observe the APU: an access to its
    /// registers or to the OAM DMA trigger that shares its address block, and
    /// any return through the machine's public surface. Interrupt lines and
    /// DMC requests need no synchronization because the budget bounds the run
    /// short of every event that could change them.
    fn sync_apu(&mut self) {
        let pending = std::mem::take(self.pending_apu_cycles);
        if pending != 0 {
            self.apu.clock_region_batched(pending, self.apu_region);
        }
        *self.apu_deferral_budget = self.apu.batchable_cycles(self.apu_region);
    }

    /// Execute every deferred PPU dot, leaving the PPU current with the CPU.
    ///
    /// This must run before anything can observe the PPU: a CPU access to its
    /// registers, an NMI-line sample that could span an edge, OAM DMA, or a
    /// return through the machine's public surface.
    fn sync_ppu(&mut self) {
        let pending = std::mem::take(self.pending_ppu_dots);
        if pending != 0 {
            self.run_ppu_dots(pending);
        } else {
            *self.deferral_budget = self.dots_until_observable_beam_event();
        }
    }

    /// Return how many dots may run before the CPU could observe the beam.
    ///
    /// The PPU raises its NMI line only at the first dot of the vblank
    /// scanline and clears it only at the first dot of the pre-render line, so
    /// those are the only beam positions a deferred run must not pass without
    /// the CPU seeing them. The frame boundary is included because the
    /// odd-frame skip changes the line length there and because a caller's own
    /// frame test reads the completed frame count.
    fn dots_until_observable_beam_event(&self) -> u32 {
        let dots_per_line = u32::from(PPU_DOTS_PER_SCANLINE);
        let dots_per_frame = u32::from(self.scanlines_per_frame()) * dots_per_line;
        let position = u32::from(self.ppu.scanline) * dots_per_line + u32::from(self.ppu.dot);
        let vblank = 241 * dots_per_line + 1;
        let pre_render = u32::from(self.pre_render_scanline()) * dots_per_line + 1;
        // Two dots before the nominal frame end covers the odd-frame skip.
        let frame_end = dots_per_frame.saturating_sub(2);
        // An event exactly at the current position has not been executed yet,
        // so it still bounds the run.
        [vblank, pre_render, frame_end]
            .into_iter()
            .filter(|event| *event >= position)
            .map(|event| event - position)
            .min()
            .unwrap_or(0)
    }

    /// Run one uninterrupted batch of PPU dots.
    fn run_ppu_dots(&mut self, dots: u32) {
        if dots == 0 {
            return;
        }

        self.clock_ppu_open_bus_decay_dots(dots);
        // The beam region only changes when the group crosses a scanline, so
        // the region is selected once per run of dots on the same line instead
        // of once per dot. The pre-render line's odd-frame skip can end that
        // line one dot early, so its runs stop short of the two dots where
        // that can happen and the rest of the line still runs as one group.
        let mut remaining = dots;
        while remaining > 0 {
            let scanline = self.ppu.scanline;
            let pre_render = scanline == self.pre_render_scanline();
            let run = if pre_render {
                let headroom = (PPU_DOTS_PER_SCANLINE - 2).saturating_sub(self.ppu.dot);
                remaining.min(u32::from(headroom).max(1))
            } else {
                remaining.min(u32::from(PPU_DOTS_PER_SCANLINE - self.ppu.dot))
            };
            let run = u16::try_from(run).unwrap_or(u16::MAX);
            if self.can_fast_forward_blank_ppu(scanline) {
                self.fast_forward_blank_ppu(run);
            } else if self.can_batch_headless_hardware_visible_ppu(scanline) {
                if self.ppu.dot == 0
                    && run == PPU_DOTS_PER_SCANLINE
                    && self.visible_scanline_renders_no_state_changing_pixel()
                {
                    self.batch_headless_hardware_visible_scanline(scanline);
                } else {
                    self.batch_headless_hardware_visible_ppu(run);
                }
            } else if self.can_fast_forward_headless_non_render_ppu(scanline, run) {
                self.fast_forward_headless_non_render_ppu(run);
            } else {
                #[cfg(feature = "jit")]
                if self.jit_headless_ppu_batching {
                    self.jit_batch_counts.add_scalar_run(run);
                }
                if scanline < 240 {
                    self.tick_ppu_dot_run::<true, false>(run);
                } else if pre_render {
                    self.tick_ppu_dot_run::<false, true>(run);
                } else {
                    self.tick_ppu_dot_run::<false, false>(run);
                }
            }
            remaining -= u32::from(run);
        }
        if self.defer_ppu_dots {
            // The beam moved, so the next event the CPU could observe moved
            // with it. Only a deferring context consults this.
            *self.deferral_budget = self.dots_until_observable_beam_event();
        }
    }

    /// Return whether a dot run has no per-dot work beyond advancing the beam.
    fn can_fast_forward_blank_ppu(&self, scanline: u16) -> bool {
        !self.video_output_enabled
            && scanline <= 240
            && self.ppu.mask & 0x18 == 0
            && !self.ppu.rendering_enabled
            && !self.ppu.previous_rendering_enabled
            && !self.mapper_watches_ppu_address
            && self.ppu.vram_address_delay == 0
    }

    /// Advance a blank, unobserved hardware dot run arithmetically.
    fn fast_forward_blank_ppu(&mut self, dots: u16) {
        self.ppu.data_port_recovery_dots = self
            .ppu
            .data_port_recovery_dots
            .saturating_sub(u8::try_from(dots).unwrap_or(u8::MAX));
        self.timing.ppu_dots = self.timing.ppu_dots.saturating_add(u64::from(dots));
        self.ppu.dot = self.ppu.dot.saturating_add(dots);
        if self.ppu.dot == PPU_DOTS_PER_SCANLINE {
            self.ppu.dot = 0;
            self.ppu.scanline = self.ppu.scanline.saturating_add(1);
        }
        self.timing.scanline = self.ppu.scanline;
        self.timing.dot = self.ppu.dot;
    }

    /// Return whether a post-render or vblank span contains no state event.
    fn can_fast_forward_headless_non_render_ppu(&self, scanline: u16, dots: u16) -> bool {
        let pre_render = self.pre_render_scanline();
        let mask_rendering_enabled = self.ppu.mask & 0x18 != 0;
        let end_dot = self.ppu.dot.saturating_add(dots);
        let contains_vblank_set = scanline == 241 && self.ppu.dot <= 1 && end_dot > 1;
        self.jit_headless_ppu_batching
            && !self.video_output_enabled
            && self.apu_region == ApuRegion::Ntsc
            && (240..pre_render).contains(&scanline)
            && !contains_vblank_set
            && self.ppu.rendering_enabled == mask_rendering_enabled
            && self.ppu.previous_rendering_enabled == mask_rendering_enabled
            && !self.mapper_watches_ppu_address
            && self.ppu.vram_address_delay == 0
    }

    /// Advance a non-rendering beam span that does not contain the vblank
    /// status/NMI edge. The caller splits runs at scanlines and rejects the
    /// pre-render line, so no other PPU state transition is crossed.
    fn fast_forward_headless_non_render_ppu(&mut self, dots: u16) {
        debug_assert!(dots != 0);
        debug_assert!(self.ppu.scanline >= 240);
        debug_assert!(self.ppu.scanline < self.pre_render_scanline());
        debug_assert!(self.ppu.dot.saturating_add(dots) <= PPU_DOTS_PER_SCANLINE);
        self.ppu.data_port_recovery_dots = self
            .ppu
            .data_port_recovery_dots
            .saturating_sub(u8::try_from(dots).unwrap_or(u8::MAX));
        self.timing.ppu_dots = self.timing.ppu_dots.saturating_add(u64::from(dots));
        self.ppu.dot = self.ppu.dot.saturating_add(dots);
        if self.ppu.dot == PPU_DOTS_PER_SCANLINE {
            self.ppu.dot = 0;
            self.ppu.scanline = self.ppu.scanline.saturating_add(1);
        }
        self.timing.scanline = self.ppu.scanline;
        self.timing.dot = self.ppu.dot;
    }

    /// Return whether a visible dot run has stable hardware state that can be
    /// advanced without the generic per-dot scheduler.
    ///
    /// CPU PPU-register accesses synchronize pending dots before changing any
    /// of these fields. Matching both rendering latches to PPUMASK therefore
    /// proves that no delayed enable transition exists inside this run.
    fn can_batch_headless_hardware_visible_ppu(&self, scanline: u16) -> bool {
        let mask_rendering_enabled = self.ppu.mask & 0x18 != 0;
        self.jit_headless_ppu_batching
            && !self.video_output_enabled
            && self.apu_region == ApuRegion::Ntsc
            && scanline < 240
            && mask_rendering_enabled
            && self.ppu.rendering_enabled == mask_rendering_enabled
            && self.ppu.previous_rendering_enabled == mask_rendering_enabled
            && !self.mapper_watches_ppu_address
            && self.chr_fetch_is_direct
            && self.static_mirroring.is_some()
            && self.ppu.vram_address_delay == 0
    }

    /// Advance one stable headless visible-line span.
    ///
    /// Only scheduler work whose final value follows from the run length is
    /// hoisted out of the loop: beam and timing counters, VRAM-read
    /// suppression, rendering-latch comparisons, and mapper dispatch. A run
    /// never crosses a scanline, a CPU-visible event, or a delayed register
    /// transition.
    fn batch_headless_hardware_visible_ppu(&mut self, dots: u16) {
        debug_assert!(dots != 0);
        debug_assert!(self.ppu.scanline < 240);
        debug_assert!(self.ppu.dot.saturating_add(dots) <= PPU_DOTS_PER_SCANLINE);
        debug_assert!(self.ppu.rendering_enabled);
        debug_assert!(self.ppu.previous_rendering_enabled);
        debug_assert_eq!(self.ppu.vram_address_delay, 0);
        debug_assert!(!self.mapper_watches_ppu_address);

        let scanline = self.ppu.scanline;
        let start_dot = self.ppu.dot;
        let end_dot = start_dot.saturating_add(dots);
        let window = self.collision_window();
        let mut batched_tiles = 0_u16;

        self.run_sprite_evaluation_span(scanline, start_dot, end_dot);

        let mut dot = start_dot;
        while dot < end_dot {
            let visible_end = end_dot.min(257);
            if (1..visible_end).contains(&dot) {
                if visible_dots_render_no_collision(window, dot, visible_end - 1) {
                    self.run_collision_free_background_span(dot, visible_end);
                    batched_tiles += (visible_end - dot) / 8;
                    dot = visible_end;
                    continue;
                }
                // A whole background tile has four fixed fetches, one scroll
                // increment, and eight shifts. Commit them together when none
                // of its pixels can set the sprite-zero flag.
                if dot % 8 == 1
                    && dot < 249
                    && dot + 8 <= visible_end
                    && visible_dots_render_no_collision(window, dot, dot + 7)
                {
                    self.clock_headless_hardware_visible_tile_without_pixels();
                    batched_tiles += 1;
                    dot += 8;
                    continue;
                }
            }

            // Nothing in this renderer happens between the scroll copy at dot
            // 257 and the sprite-list hand-over at dot 321.
            if (258..=320).contains(&dot) {
                dot = end_dot.min(321);
                continue;
            }

            if dot == 329 && dot + 8 <= end_dot {
                self.clock_headless_hardware_prefetch_tile(dot);
                batched_tiles += 1;
                dot += 8;
                continue;
            }

            self.clock_headless_hardware_visible_dot(scanline, dot);
            dot += 1;
        }
        #[cfg(feature = "jit")]
        self.jit_batch_counts.add_visible_run(dots, batched_tiles);
        #[cfg(not(feature = "jit"))]
        let _ = batched_tiles;
        self.ppu.data_port_recovery_dots = self
            .ppu
            .data_port_recovery_dots
            .saturating_sub(u8::try_from(dots).unwrap_or(u8::MAX));
        self.timing.ppu_dots = self.timing.ppu_dots.saturating_add(u64::from(dots));
        self.ppu.dot = end_dot;
        if self.ppu.dot == PPU_DOTS_PER_SCANLINE {
            self.ppu.dot = 0;
            self.ppu.scanline = self.ppu.scanline.saturating_add(1);
        }
        self.timing.scanline = self.ppu.scanline;
        self.timing.dot = self.ppu.dot;
    }

    /// Run the non-evaluator stages for one visible headless hardware dot.
    ///
    /// Keeping this forced-inline lets both the scalar endpoint loop and the
    /// paired evaluator loop share the exact background, collision, and scroll
    /// ordering without reintroducing an out-of-line call per PPU dot.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clock_headless_hardware_visible_dot(&mut self, scanline: u16, dot: u16) {
        if dot == 257 {
            self.ppu.oam_addr = 0;
        }

        if dot == 321 {
            self.ppu.oam_copy_buffer = self.ppu.secondary_oam[0];
            self.ppu.sprite_render_oam = self.ppu.secondary_oam;
            self.ppu.sprite_render_count = self.ppu.sprite_count.min(8);
            self.ppu.sprite_render_zero_visible = self.ppu.sprite_zero_visible;
        }

        // The hardware background pipeline mutates state only on the four
        // even fetch phases, the two prefetch shift boundaries, and the three
        // unused nametable fetches.
        let background_phase = background_fetch_phase(dot);
        if background_phase.is_some_and(|phase| phase & 1 == 0)
            || matches!(dot, 328 | 336 | 337..=339)
        {
            self.clock_static_headless_background_pipeline(dot);
        }
        if self.ppu.previous_rendering_enabled && (1..=256).contains(&dot) && dot % 8 == 0 {
            self.increment_horizontal_scroll();
            if dot == 256 {
                self.increment_vertical_scroll();
            }
        }

        if (1..=256).contains(&dot) {
            let x = usize::from(dot - 1);
            let output_mask = self.ppu.mask;
            if self.sprite_zero_may_hit(x, output_mask) {
                self.suppress_mapper_ppu_hooks = true;
                self.render_visible_pixel(x, usize::from(scanline), output_mask);
                self.suppress_mapper_ppu_hooks = false;
            }
            self.ppu.background_pattern_shift_low <<= 1;
            self.ppu.background_pattern_shift_high <<= 1;
        }

        if dot == 257 {
            self.copy_horizontal_scroll();
            self.ppu.render_line_v = self.ppu.v;
        }
    }

    /// Return whether no pixel on this visible scanline can change PPU state.
    ///
    /// Only a sprite-zero collision does, and it needs the hit flag clear,
    /// both rendering layers enabled, and sprite zero in this line's list.
    fn visible_scanline_renders_no_state_changing_pixel(&self) -> bool {
        !self.collision_window().possible
    }

    /// Advance one complete visible scanline that renders no state-changing
    /// pixel, in one pass instead of 341 scheduled dots.
    ///
    /// Without a possible sprite-zero collision the background pipeline and
    /// the sprite evaluator share no state, and neither is observable between
    /// the line's first and last dot: every CPU access to the PPU first
    /// materializes the pending span. The line therefore reduces to the
    /// evaluator's own pass over primary OAM, the background pipeline's
    /// surviving fetches, and the fixed dot-257/321 publications, in the same
    /// order and with the same values the per-dot walk leaves behind.
    fn batch_headless_hardware_visible_scanline(&mut self, scanline: u16) {
        debug_assert!(scanline < 240);
        debug_assert_eq!(self.ppu.dot, 0);
        debug_assert!(self.ppu.previous_rendering_enabled);

        // Dots 0 through 256 evaluate the next line's sprite list.
        self.run_sprite_evaluation_span(scanline, 0, 257);

        // Dots 1 through 256. The two background prefetch tiles later on this
        // line reload every pipeline latch and shift the pattern registers
        // sixteen times, so the only fetch here that survives the line is the
        // last visible tile's attribute, which the first prefetch tile carries
        // into the previous-palette latch. Everything else the visible tiles
        // produce is the scroll they leave behind.
        self.skip_horizontal_scroll(31);
        let attribute_address = 0x23c0
            | (self.ppu.v & 0x0c00)
            | ((self.ppu.v >> 4) & 0x0038)
            | ((self.ppu.v >> 2) & 0x0007);
        let attribute = self.read_static_render_nametable(attribute_address);
        let attribute_shift = ((self.ppu.v >> 4) & 0x04) | (self.ppu.v & 0x02);
        self.ppu.background_next_palette = ((attribute >> attribute_shift) & 0x03) << 2;
        // Dot 256 closes the last tile and steps the vertical scroll.
        self.increment_horizontal_scroll();
        self.increment_vertical_scroll();

        // Dot 257 publishes the horizontal scroll and clears the OAM address.
        self.ppu.oam_addr = 0;
        self.copy_horizontal_scroll();
        self.ppu.render_line_v = self.ppu.v;

        // Dot 321 publishes the evaluated list and starts background prefetch.
        self.ppu.oam_copy_buffer = self.ppu.secondary_oam[0];
        self.ppu.sprite_render_oam = self.ppu.secondary_oam;
        self.ppu.sprite_render_count = self.ppu.sprite_count.min(8);
        self.ppu.sprite_render_zero_visible = self.ppu.sprite_zero_visible;
        for _ in 0..2 {
            self.clock_static_headless_background_tile_fetches();
            self.ppu.background_pattern_shift_low <<= 8;
            self.ppu.background_pattern_shift_high <<= 8;
            self.increment_horizontal_scroll();
        }
        // Dots 337 through 339 repeat one unused nametable fetch.
        self.ppu.background_next_tile =
            self.read_static_render_nametable(0x2000 | (self.ppu.v & 0x0fff));

        // The line's thirty-two visible and two prefetch background tiles all
        // advance as whole tiles here: three of each kind through their real
        // fetches and the rest through the closed-form scroll they leave.
        #[cfg(feature = "jit")]
        self.jit_batch_counts
            .add_visible_run(PPU_DOTS_PER_SCANLINE, 34);
        self.ppu.data_port_recovery_dots = self
            .ppu
            .data_port_recovery_dots
            .saturating_sub(u8::try_from(PPU_DOTS_PER_SCANLINE).unwrap_or(u8::MAX));
        self.timing.ppu_dots = self
            .timing
            .ppu_dots
            .saturating_add(u64::from(PPU_DOTS_PER_SCANLINE));
        self.ppu.dot = 0;
        self.ppu.scanline = self.ppu.scanline.saturating_add(1);
        self.timing.scanline = self.ppu.scanline;
        self.timing.dot = 0;
    }

    /// Advance the visible background pipeline across a span whose pixels
    /// cannot mutate any CPU-visible state.
    ///
    /// Only the background pipeline's last three complete tiles are visible at
    /// the span's endpoint: the pattern shifters are sixteen bits wide and
    /// take one load and eight shifts per tile, and the palette latches carry
    /// exactly three tiles. Earlier tiles inside the span contribute nothing
    /// but their scroll increments, which are the same closed form the per-dot
    /// scheduler reaches one tile at a time. Their nametable, attribute, and
    /// pattern fetches are therefore skipped rather than performed and
    /// discarded. Fetch order, scroll order, and shift counts at the endpoint
    /// are identical to the scalar walk.
    fn run_collision_free_background_span(&mut self, first_dot: u16, span_end: u16) {
        const RETAINED_TILES: u16 = 3;

        debug_assert!((1..=256).contains(&first_dot));
        debug_assert!(span_end <= 257);
        debug_assert!(self.ppu.previous_rendering_enabled);

        let mut dot = first_dot;
        while dot < span_end {
            if dot % 8 == 1 {
                let complete_tiles = (span_end - dot) / 8;
                if complete_tiles > RETAINED_TILES {
                    let skipped = complete_tiles - RETAINED_TILES;
                    self.skip_horizontal_scroll(skipped);
                    dot += skipped * 8;
                    continue;
                }
                if complete_tiles != 0 {
                    self.clock_headless_hardware_visible_tile_without_pixels();
                    if dot + 7 == 256 {
                        self.increment_vertical_scroll();
                    }
                    dot += 8;
                    continue;
                }
            }

            if background_fetch_phase(dot).is_some_and(|phase| phase & 1 == 0) {
                self.clock_static_headless_background_pipeline(dot);
            }
            if dot % 8 == 0 {
                self.increment_horizontal_scroll();
                if dot == 256 {
                    self.increment_vertical_scroll();
                }
            }
            self.ppu.background_pattern_shift_low <<= 1;
            self.ppu.background_pattern_shift_high <<= 1;
            dot += 1;
        }
    }

    /// Apply a run of consecutive horizontal scroll increments at once.
    ///
    /// Coarse X is five bits and the nametable-select bit toggles on each
    /// wrap, so a run of increments is the same value the per-tile increment
    /// reaches, without the intermediate steps.
    #[inline]
    fn skip_horizontal_scroll(&mut self, count: u16) {
        let total = (self.ppu.v & 0x001f) + count;
        self.ppu.v = (self.ppu.v & !0x001f) | (total & 0x001f);
        if (total >> 5) & 1 != 0 {
            self.ppu.v ^= 0x0400;
        }
    }

    /// Read the terms of the sprite-zero collision test that are fixed for a
    /// whole dot run, so the run's loop does not reload them per dot.
    ///
    /// PPUMASK cannot change inside a run because a CPU write to it first
    /// executes the pending dots. The hit flag can only turn on, which only
    /// widens what may be fused, so reading it once is conservative. The
    /// line's sprite list was published at dot 321 of the line before.
    #[inline]
    fn collision_window(&self) -> CollisionWindow {
        CollisionWindow {
            possible: self.ppu.status & 0x40 == 0
                && self.ppu.mask & 0x18 == 0x18
                && self.ppu.sprite_render_zero_visible,
            column: u16::from(self.ppu.sprite_render_oam[3]),
        }
    }

    /// Advance one complete collision-free visible background tile.
    ///
    /// The fetches at phases 2, 4, and 6 do not consume either shifter, and
    /// horizontal scroll changes only after the final fetch. Eight individual
    /// one-bit shifts are therefore exactly one wrapping eight-bit shift after
    /// the four ordered fetches. Every caller excludes the tile ending at dot
    /// 256, whose sprite-count and vertical-scroll publications remain scalar.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clock_headless_hardware_visible_tile_without_pixels(&mut self) {
        self.clock_static_headless_background_tile_fetches();
        self.increment_horizontal_scroll();
        self.ppu.background_pattern_shift_low <<= 8;
        self.ppu.background_pattern_shift_high <<= 8;
    }

    /// Advance the second background-prefetch tile through its dot-336 scroll
    /// publication. Dot 321 and the first prefetch tile remain scalar because
    /// dot 321 also publishes the evaluated sprite list.
    #[inline]
    fn clock_headless_hardware_prefetch_tile(&mut self, first_dot: u16) {
        debug_assert_eq!(first_dot, 329);
        self.clock_static_headless_background_tile_fetches();
        self.clock_static_headless_background_pipeline(first_dot + 7);
    }

    /// Run the four fixed background fetch phases for one complete tile.
    ///
    /// The tile caller proves an aligned eight-dot interval, so the generic
    /// per-dot range/modulo/phase dispatch is redundant. Scroll changes only
    /// after these reads, leaving the address and fetch order identical to
    /// phases 0, 2, 4, and 6 of the scalar pipeline.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clock_static_headless_background_tile_fetches(&mut self) {
        self.ppu.background_pattern_shift_low |= u16::from(self.ppu.background_next_pattern_low);
        self.ppu.background_pattern_shift_high |= u16::from(self.ppu.background_next_pattern_high);
        self.ppu.background_previous_palette = self.ppu.background_current_palette;
        self.ppu.background_current_palette = self.ppu.background_next_palette;

        self.ppu.background_next_tile =
            self.read_static_render_nametable(0x2000 | (self.ppu.v & 0x0fff));
        let pattern_address = (if self.ppu.ctrl & 0x10 != 0 {
            0x1000
        } else {
            0x0000
        }) | (u16::from(self.ppu.background_next_tile) << 4)
            | (self.ppu.v >> 12);

        let attribute_address = 0x23c0
            | (self.ppu.v & 0x0c00)
            | ((self.ppu.v >> 4) & 0x0038)
            | ((self.ppu.v >> 2) & 0x0007);
        let attribute = self.read_static_render_nametable(attribute_address);
        let shift = ((self.ppu.v >> 4) & 0x04) | (self.ppu.v & 0x02);
        self.ppu.background_next_palette = ((attribute >> shift) & 0x03) << 2;
        self.ppu.background_next_pattern_low = self.read_static_render_chr(pattern_address);
        self.ppu.background_next_pattern_high =
            self.read_static_render_chr(pattern_address.wrapping_add(8));
    }

    /// Advance one background fetch phase using the immutable NROM mapping
    /// proven by [`Self::can_batch_headless_hardware_visible_ppu`].
    ///
    /// This is the hardware subset of `clock_background_pipeline` without
    /// mapper-hook, CHR-bank, address-class, or dynamic-mirroring dispatch on
    /// every fetch. The phase order and scroll mutations remain identical.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn clock_static_headless_background_pipeline(&mut self, dot: u16) {
        let Some(phase) = background_fetch_phase(dot) else {
            if (337..=339).contains(&dot) {
                self.ppu.background_next_tile =
                    self.read_static_render_nametable(0x2000 | (self.ppu.v & 0x0fff));
            }
            return;
        };

        match phase {
            0 => {
                self.ppu.background_pattern_shift_low |=
                    u16::from(self.ppu.background_next_pattern_low);
                self.ppu.background_pattern_shift_high |=
                    u16::from(self.ppu.background_next_pattern_high);
                self.ppu.background_previous_palette = self.ppu.background_current_palette;
                self.ppu.background_current_palette = self.ppu.background_next_palette;

                self.ppu.background_next_tile =
                    self.read_static_render_nametable(0x2000 | (self.ppu.v & 0x0fff));
            }
            2 => {
                let attribute_address = 0x23c0
                    | (self.ppu.v & 0x0c00)
                    | ((self.ppu.v >> 4) & 0x0038)
                    | ((self.ppu.v >> 2) & 0x0007);
                let attribute = self.read_static_render_nametable(attribute_address);
                let shift = ((self.ppu.v >> 4) & 0x04) | (self.ppu.v & 0x02);
                self.ppu.background_next_palette = ((attribute >> shift) & 0x03) << 2;
            }
            4 | 6 => {
                let pattern_address = (if self.ppu.ctrl & 0x10 != 0 {
                    0x1000
                } else {
                    0x0000
                }) | (u16::from(self.ppu.background_next_tile) << 4)
                    | (self.ppu.v >> 12);
                if phase == 4 {
                    self.ppu.background_next_pattern_low =
                        self.read_static_render_chr(pattern_address);
                } else {
                    self.ppu.background_next_pattern_high =
                        self.read_static_render_chr(pattern_address.wrapping_add(8));
                }
            }
            _ => {}
        }

        if self.ppu.previous_rendering_enabled && (dot == 328 || dot == 336) {
            self.ppu.background_pattern_shift_low <<= 8;
            self.ppu.background_pattern_shift_high <<= 8;
            self.increment_horizontal_scroll();
        }
    }

    /// Read a fixed nametable fetch through the already-proven direct map.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn read_static_render_nametable(&self, address: u16) -> u8 {
        debug_assert!(self.static_mirroring.is_some());
        debug_assert!((0x2000..=0x2fff).contains(&address));
        let relative = usize::from(address & 0x0fff);
        let physical_base = self.static_nametable_bases[relative >> 10] & 0x0c00;
        self.ppu_ram[physical_base | (relative & 0x03ff)]
    }

    /// Read an immutable CHR-ROM fetch through the direct pattern window.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn read_static_render_chr(&self, address: u16) -> u8 {
        debug_assert!(self.chr_fetch_is_direct);
        debug_assert!(address < 0x2000);
        self.static_chr_window[usize::from(address & 0x1fff)]
    }

    /// Run consecutive dots that share one beam region.
    fn tick_ppu_dot_run<const VISIBLE: bool, const PRE_RENDER: bool>(&mut self, dots: u16) {
        for _ in 0..dots {
            self.tick_ppu_dot_in_region::<VISIBLE, PRE_RENDER>();
        }
    }

    // This is the central beam scheduler: keeping fetch, renderer,
    // mapper-clock, and edge-transition ordering together is deliberate.
    #[allow(clippy::too_many_lines)]
    // Measured: forcing the dot pipeline to inline into its group loop is
    // worth about two percent of headless throughput, because the loop can
    // then keep the beam position and shift registers in registers across
    // stages instead of reloading them after every call.
    fn tick_ppu_dot_in_region<const VISIBLE: bool, const PRE_RENDER: bool>(&mut self) {
        self.ppu.data_port_recovery_dots = self.ppu.data_port_recovery_dots.saturating_sub(1);
        let scanline = self.ppu.scanline;
        let dot = self.ppu.dot;

        let rendering_enabled = self.ppu.rendering_enabled;

        self.clock_mapper_ppu_fetch(scanline, dot, rendering_enabled);

        if rendering_enabled && (VISIBLE || PRE_RENDER) && dot == 257 {
            // During the sprite tile-loading interval the real PPU forces
            // OAMADDR back to zero. This is observable immediately through
            // $2004 and is also the boundary after which the pre-render OAM
            // row-copy quirk can no longer use the caller's address.
            self.ppu.oam_addr = 0;
        }

        if rendering_enabled && PRE_RENDER && (1..=8).contains(&dot) && self.ppu.oam_addr >= 8 {
            // If OAMADDR is eight or more when rendering starts, the eight
            // bytes of its row are copied over the first eight bytes of OAM.
            let source =
                (self.ppu.oam_addr & 0xF8).wrapping_add(u8::try_from(dot - 1).unwrap_or_default());
            self.ppu.oam[usize::from(dot - 1)] = self.ppu.oam[usize::from(source)];
        }

        // At cycle 0 of each visible scanline the 2C02 leaves the address of
        // the tile prepared by the two unused fetches at the end of the
        // preceding scanline on the cartridge bus.  This is not a pixel
        // fetch, but it is observable by A12-clocked mappers: when the
        // background pattern table is $1000 it can be the rising edge for
        // the scanline, before the cycle-1 nametable fetch pulls A12 low.
        if dot == 0
            && VISIBLE
            && self.mapper_watches_ppu_address
            && self.ppu.previous_rendering_enabled
            && rendering_enabled
        {
            let pattern_address = (if self.ppu.ctrl & 0x10 != 0 {
                0x1000
            } else {
                0x0000
            }) | (u16::from(self.ppu.background_next_tile) << 4)
                | (self.ppu.v >> 12);
            self.mapper.on_ppu_address(pattern_address);
        }

        if VISIBLE {
            self.clock_sprite_evaluation(scanline, dot, rendering_enabled);
        }

        // Once sprite tile loading begins, the first secondary-OAM byte is
        // held on the PPU's internal OAM bus. A rendering-time `$2004` read
        // observes this copy buffer outside the per-byte tile-fetch cases
        // handled by `oam_data_read_value`.
        if VISIBLE && rendering_enabled && dot == 321 {
            self.ppu.oam_copy_buffer = self.ppu.secondary_oam[0];
            self.ppu.sprite_render_oam = self.ppu.secondary_oam;
            self.ppu.sprite_render_count = self.ppu.sprite_count.min(8);
            self.ppu.sprite_render_zero_visible = self.ppu.sprite_zero_visible;
        }

        if rendering_enabled {
            self.clock_background_pipeline::<VISIBLE, PRE_RENDER>(dot);
            if (VISIBLE || PRE_RENDER)
                && self.ppu.previous_rendering_enabled
                && (1..=256).contains(&dot)
                && dot % 8 == 0
            {
                self.increment_horizontal_scroll();
                if dot == 256 {
                    self.increment_vertical_scroll();
                }
            }
        }

        if VISIBLE && (1..=256).contains(&dot) {
            let x = usize::from(dot - 1);
            let output_mask = self.ppu.mask;
            let output_rendering_enabled = output_mask & 0x18 != 0;
            if output_rendering_enabled {
                // Without video output, a pixel only matters while sprite zero
                // can still set the hit flag.
                let pixel_can_mutate_state =
                    self.video_output_enabled || self.sprite_zero_may_hit(x, output_mask);
                if pixel_can_mutate_state {
                    self.suppress_mapper_ppu_hooks = true;
                    self.render_visible_pixel(x, usize::from(scanline), output_mask);
                    self.suppress_mapper_ppu_hooks = false;
                }
                self.ppu.background_pattern_shift_low <<= 1;
                self.ppu.background_pattern_shift_high <<= 1;
            } else {
                // With rendering disabled the beam still displays the color
                // selected by the current PPU VRAM address when that address
                // is in palette RAM. This is the mechanism used by the
                // full-palette and raster-bar fixtures; falling back to
                // palette entry $00 matches the hardware's normal blanking
                // behavior for nametable/CHR addresses.
                if self.video_output_enabled {
                    if x == 0 {
                        self.record_line_emphasis(usize::from(scanline), output_mask);
                    }
                    let address = self.ppu.v & 0x3FFF;
                    let color = if address & 0x3F00 == 0x3F00 {
                        self.read_palette_ram(0x3F00 | (address & 0x001F))
                    } else {
                        self.read_palette_ram(0x3F00)
                    } & 0x3F;
                    let tv_color = if self.frame_buffer.captures_tv_pixels() {
                        self.tv_color(color)
                    } else {
                        0
                    };
                    self.frame_buffer.set_pixel(
                        usize::from(scanline) * SCREEN_WIDTH + x,
                        color,
                        tv_color,
                    );
                }
            }
        }

        self.timing.ppu_dots = self.timing.ppu_dots.saturating_add(1);
        self.advance_pending_ppu_address();

        if !VISIBLE && !PRE_RENDER && scanline == 241 && dot == 1 {
            let vblank_suppressed = self.ppu.vblank_set_suppressed;
            if !vblank_suppressed {
                self.ppu.status |= 0x80;
            }
            self.ppu.vblank_set_suppressed = false;
            if !vblank_suppressed && self.ppu.ctrl & 0x80 != 0 {
                self.raise_nmi_line(false);
            }
        }
        if PRE_RENDER && dot == 1 {
            self.ppu.status &= 0x1F;
            self.ppu.nmi_pending = false;
            self.ppu.nmi_pending_from_enable = false;
            self.ppu.nmi_delay = 0;
            self.ppu.nmi_line = false;
        }

        if rendering_enabled {
            if (VISIBLE || PRE_RENDER) && dot == 257 {
                self.copy_horizontal_scroll();
                self.ppu.render_line_v = self.ppu.v;
            }
            if PRE_RENDER && (280..=304).contains(&dot) {
                self.copy_vertical_scroll();
            }
        }

        // A PPUMASK write reaches the rendering logic a few dots late. One
        // latch follows PPUMASK after this dot and a second follows the first
        // a dot later; the scroll counters use the second.
        self.ppu.previous_rendering_enabled = self.ppu.rendering_enabled;
        self.ppu.rendering_enabled = self.ppu.mask & 0x18 != 0;

        self.finish_ppu_dot::<PRE_RENDER>(dot, rendering_enabled);
    }

    fn finish_ppu_dot<const PRE_RENDER: bool>(&mut self, dot: u16, rendering_enabled: bool) {
        if PRE_RENDER
            && dot == 339
            && self.apu_region == ApuRegion::Ntsc
            && self.timing.is_odd_frame
            && rendering_enabled
        {
            self.frame_buffer.complete_frame();
            self.ppu.dot = 0;
            self.ppu.scanline = 0;
            self.ppu.frame = self.ppu.frame.saturating_add(1);
            self.frame_buffer.frame = self.ppu.frame;
            self.timing.frame_count = self.timing.frame_count.saturating_add(1);
            self.timing.is_odd_frame = !self.timing.is_odd_frame;
            self.timing.scanline = 0;
            self.timing.dot = 0;
            return;
        }

        self.ppu.dot += 1;
        if self.ppu.dot >= PPU_DOTS_PER_SCANLINE {
            self.ppu.dot = 0;
            self.ppu.scanline += 1;
            if self.ppu.scanline >= self.scanlines_per_frame() {
                self.frame_buffer.complete_frame();
                self.ppu.scanline = 0;
                self.ppu.frame = self.ppu.frame.saturating_add(1);
                self.frame_buffer.frame = self.ppu.frame;
                self.timing.frame_count = self.timing.frame_count.saturating_add(1);
                self.timing.is_odd_frame = !self.timing.is_odd_frame;
            }
        }
        self.timing.scanline = self.ppu.scanline;
        self.timing.dot = self.ppu.dot;
    }

    fn advance_pending_ppu_address(&mut self) {
        if self.ppu.vram_address_delay == 0 {
            return;
        }
        self.ppu.vram_address_delay -= 1;
        if self.ppu.vram_address_delay != 0 {
            return;
        }

        self.ppu.v = self.ppu.pending_vram_address;
        self.ppu.t = self.ppu.v;
        if self.mapper_watches_ppu_address
            && (self.ppu.scanline >= 240 || !self.ppu.rendering_enabled)
        {
            self.mapper.on_ppu_address(self.ppu.v & 0x3FFF);
        }
    }

    fn clock_mapper_ppu_fetch(&mut self, scanline: u16, dot: u16, rendering_enabled: bool) {
        if !self.mapper_watches_ppu_address
            || !rendering_enabled
            || !(scanline < 240 || scanline == self.pre_render_scanline())
        {
            return;
        }

        if self.ppu.mask & 0x10 != 0 {
            if let Some(phase) = sprite_fetch_phase(dot) {
                let address = match phase {
                    0 | 2 => Some(0x2000),
                    // With the normal 8x8 sprite mode, all sprite pattern
                    // fetches use the table selected by PPUCTRL.  In 8x16
                    // mode the tile number selects the table; the compact
                    // renderer currently uses the same conservative table
                    // choice for every sprite fetch.
                    4 => Some(if self.ppu.ctrl & 0x08 != 0 {
                        0x1000
                    } else {
                        0x0000
                    }),
                    _ => None,
                };
                if let Some(address) = address {
                    self.mapper.on_ppu_address(address);
                }
            }
        }
    }

    /// Advance the background fetch and shift-register pipeline for one PPU
    /// dot. The PPU fetches one nametable byte, attribute byte, and pattern
    /// pair every eight dots; the shifters are loaded at the nametable phase
    /// and shifted once per visible dot. Keeping this stateful is essential:
    /// CPU writes to the scroll/data registers can change the live fetch
    /// address in the middle of a scanline, and MMC3-style mappers observe
    /// the same fetches on the cartridge bus.
    fn clock_background_pipeline<const VISIBLE: bool, const PRE_RENDER: bool>(&mut self, dot: u16) {
        if !(VISIBLE || PRE_RENDER) {
            return;
        }

        let Some(phase) = background_fetch_phase(dot) else {
            if (337..=339).contains(&dot) {
                // The unused nametable fetches still put a nametable address
                // on the PPU bus and are observable by mapper IRQ hardware.
                self.ppu.background_next_tile =
                    self.read_ppu_memory(0x2000 | (self.ppu.v & 0x0FFF));
            }
            return;
        };

        match phase {
            0 => {
                self.ppu.background_pattern_shift_low |=
                    u16::from(self.ppu.background_next_pattern_low);
                self.ppu.background_pattern_shift_high |=
                    u16::from(self.ppu.background_next_pattern_high);
                self.ppu.background_previous_palette = self.ppu.background_current_palette;
                self.ppu.background_current_palette = self.ppu.background_next_palette;

                self.ppu.background_next_tile =
                    self.read_ppu_memory(0x2000 | (self.ppu.v & 0x0FFF));
            }
            2 => {
                let attribute_address = 0x23C0
                    | (self.ppu.v & 0x0C00)
                    | ((self.ppu.v >> 4) & 0x0038)
                    | ((self.ppu.v >> 2) & 0x0007);
                let attribute = self.read_ppu_memory(attribute_address);
                let shift = ((self.ppu.v >> 4) & 0x04) | (self.ppu.v & 0x02);
                self.ppu.background_next_palette = ((attribute >> shift) & 0x03) << 2;
            }
            4 | 6 => {
                let pattern_address = (if self.ppu.ctrl & 0x10 != 0 {
                    0x1000
                } else {
                    0x0000
                }) | (u16::from(self.ppu.background_next_tile) << 4)
                    | (self.ppu.v >> 12);
                if phase == 4 {
                    self.ppu.background_next_pattern_low = self.read_ppu_memory(pattern_address);
                } else {
                    self.ppu.background_next_pattern_high =
                        self.read_ppu_memory(pattern_address.wrapping_add(8));
                }
            }
            _ => {}
        }

        if self.ppu.previous_rendering_enabled && (dot == 328 || dot == 336) {
            self.ppu.background_pattern_shift_low <<= 8;
            self.ppu.background_pattern_shift_high <<= 8;
            self.increment_horizontal_scroll();
        }
    }

    /// Advance sprite evaluation by one dot of a visible scanline.
    fn clock_sprite_evaluation(&mut self, scanline: u16, dot: u16, rendering_enabled: bool) {
        match dot {
            0 => {
                self.begin_sprite_evaluation();
                return;
            }
            1..=64 if rendering_enabled => {
                self.ppu.secondary_oam[usize::from((dot - 1) / 2)] = 0xFF;
                self.ppu.oam_copy_buffer = 0xFF;
            }
            65..=256 if rendering_enabled => {
                let line = self.sprite_line_test(scanline);
                let (unit, mut buses) = split_sprite_evaluator(self.ppu);
                if dot & 1 != 0 {
                    unit.read(&mut buses);
                } else {
                    let outcome = unit.act(&mut buses, line);
                    self.publish_sprite_outcome(outcome, dot == 66);
                }
            }
            _ => {}
        }
        if dot == 256 {
            self.ppu.sprite_count = self.ppu.sprite_eval.sprites_found();
        }
    }

    fn begin_sprite_evaluation(&mut self) {
        self.ppu.sprite_eval = SpriteEvaluator::new();
        self.ppu.secondary_oam.fill(0xFF);
        self.ppu.oam_copy_buffer = 0xFF;
        self.ppu.sprite_count = 0;
        self.ppu.sprite_zero_visible = false;
    }

    fn sprite_line_test(&self, scanline: u16) -> LineTest {
        LineTest {
            scanline,
            height: if self.ppu.ctrl & 0x20 != 0 { 16 } else { 8 },
        }
    }

    /// Apply the visible results of evaluation steps. The sprite tested by
    /// the very first step of a line acts as sprite zero.
    fn publish_sprite_outcome(&mut self, outcome: Outcome, includes_first_step: bool) {
        if includes_first_step && outcome.first_step_selected {
            self.ppu.sprite_zero_visible = true;
        }
        if outcome.overflow {
            self.ppu.status |= 0x20;
        }
    }

    /// Advance sprite evaluation over `first_dot..end_dot` of one visible
    /// scanline with rendering enabled throughout.
    ///
    /// Evaluation shares no state with background fetching or pixel output on
    /// the same line, so a span nothing observes can run it on its own.
    fn run_sprite_evaluation_span(&mut self, scanline: u16, first_dot: u16, end_dot: u16) {
        if first_dot == 0 {
            self.begin_sprite_evaluation();
        }
        if first_dot <= 64 && end_dot > 1 {
            self.ppu.oam_copy_buffer = 0xFF;
        }
        let mut dot = first_dot.max(65);
        let end = end_dot.min(257);
        if dot >= end {
            return;
        }
        if dot & 1 == 0 {
            self.clock_sprite_evaluation(scanline, dot, true);
            dot += 1;
        }
        let steps = end.saturating_sub(dot) / 2;
        if steps != 0 {
            #[cfg(feature = "jit")]
            self.jit_batch_counts.add_evaluation_pairs(steps);
            let line = self.sprite_line_test(scanline);
            let (unit, mut buses) = split_sprite_evaluator(self.ppu);
            let outcome = unit.run(&mut buses, line, steps);
            self.publish_sprite_outcome(outcome, dot == 65);
            dot += steps * 2;
        }
        if dot < end {
            self.clock_sprite_evaluation(scanline, dot, true);
        }
        if end == 257 {
            self.ppu.sprite_count = self.ppu.sprite_eval.sprites_found();
        }
    }

    /// Return whether the pixel at `x` could set the sprite-zero hit flag.
    fn sprite_zero_may_hit(&self, x: usize, mask: u8) -> bool {
        self.ppu.status & 0x40 == 0
            && self.ppu.sprite_render_zero_visible
            && mask & 0x18 == 0x18
            && x != 255
            && (x >= 8 || mask & 0x06 == 0x06)
    }

    fn render_visible_pixel(&mut self, x: usize, y: usize, mask: u8) {
        if !self.video_output_enabled {
            if self.sprite_zero_may_hit(x, mask)
                && self.background_opaque_pixel(x)
                && self.sprite_zero_opaque_pixel(x, y)
            {
                self.ppu.status |= 0x40;
            }
            return;
        }

        if x == 0 {
            self.record_line_emphasis(y, mask);
        }
        let background = (mask & 0x08 != 0).then(|| self.background_pixel(x));
        let sprite = if mask & 0x10 != 0 {
            self.sprite_pixel(x, y)
        } else {
            None
        };
        if let (Some((_, true)), Some((_, true, _))) = (background, sprite) {
            if self.sprite_zero_may_hit(x, mask) {
                self.ppu.status |= 0x40;
            }
        }

        let color = match (background, sprite) {
            (Some((_, background_opaque)), Some((sprite_color, _, sprite_in_front)))
                if sprite_in_front || !background_opaque =>
            {
                sprite_color
            }
            (Some((background_color, true)), _) => background_color,
            (None, Some((sprite_color, _, _))) => sprite_color,
            _ => self.render_palette(0x3F00),
        };
        let color = if mask & 0x01 != 0 {
            color & 0x30
        } else {
            color & 0x3F
        };
        // Only a video-hash capture stores the emphasis bits.
        let tv_color = if self.frame_buffer.captures_tv_pixels() {
            self.tv_color_for_mask(color, mask)
        } else {
            0
        };
        self.frame_buffer
            .set_pixel(y * SCREEN_WIDTH + x, color, tv_color);
    }

    fn background_pixel(&mut self, x: usize) -> (u8, bool) {
        if x < 8 && self.ppu.mask & 0x02 == 0 {
            return (self.render_palette(0x3F00), false);
        }

        let fine_x = usize::from(self.ppu.fine_x & 0x07);
        let pixel = (((self.ppu.background_pattern_shift_low << fine_x) & 0x8000) >> 15)
            | (((self.ppu.background_pattern_shift_high << fine_x) & 0x8000) >> 14);
        let palette = if fine_x + (x & 0x07) < 8 {
            self.ppu.background_previous_palette
        } else {
            self.ppu.background_current_palette
        };
        let color = self.render_palette(0x3F00 + u16::from(palette) + pixel);
        (color, pixel != 0)
    }

    fn background_opaque_pixel(&mut self, x: usize) -> bool {
        if x < 8 && self.ppu.mask & 0x02 == 0 {
            return false;
        }

        let fine_x = usize::from(self.ppu.fine_x & 0x07);
        let pixel = (((self.ppu.background_pattern_shift_low << fine_x) & 0x8000) >> 15)
            | (((self.ppu.background_pattern_shift_high << fine_x) & 0x8000) >> 14);
        pixel != 0
    }

    fn sprite_pixel(&mut self, x: usize, y: usize) -> Option<(u8, bool, bool)> {
        let sprite_height = if self.ppu.ctrl & 0x20 != 0 { 16 } else { 8 };
        let sprite_limit = usize::from(self.ppu.sprite_render_count.min(8));
        for slot in 0..sprite_limit {
            let sprite = slot;
            let base = sprite * 4;
            let oam: &[u8] = &self.ppu.sprite_render_oam;
            let sprite_y = usize::from(oam[base]) + 1;
            if y < sprite_y || y >= sprite_y + sprite_height {
                continue;
            }
            let sprite_x = usize::from(oam[base + 3]);
            if x < sprite_x || x >= sprite_x + 8 {
                continue;
            }
            let attributes = oam[base + 2];
            let mut row = y - sprite_y;
            if attributes & 0x80 != 0 {
                row = sprite_height - 1 - row;
            }
            let mut column = x - sprite_x;
            if attributes & 0x40 != 0 {
                column = 7 - column;
            }
            let tile = oam[base + 1];
            let (pattern_base, tile_number, pattern_row) = if sprite_height == 16 {
                let base = usize::from(tile & 1) * 0x1000;
                let tile_number = usize::from(tile & 0xFE) + row / 8;
                (base, tile_number, row & 7)
            } else {
                let base = if self.ppu.ctrl & 0x08 != 0 { 0x1000 } else { 0 };
                (base, usize::from(tile), row)
            };
            let address = pattern_base + tile_number * 16 + pattern_row;
            let low = self.read_ppu_memory(u16::try_from(address).unwrap_or_default());
            let high = self.read_ppu_memory(u16::try_from(address + 8).unwrap_or_default());
            let bit = 7 - column;
            let pixel = ((low >> bit) & 1) | (((high >> bit) & 1) << 1);
            if pixel == 0 {
                continue;
            }
            let palette = usize::from(attributes & 0x03);
            let color = if self.video_output_enabled {
                self.render_palette(
                    0x3F10 + u16::try_from(palette * 4 + usize::from(pixel)).unwrap_or_default(),
                )
            } else {
                0
            };
            return Some((
                color,
                sprite == 0 && self.ppu.sprite_render_zero_visible,
                attributes & 0x20 == 0,
            ));
        }
        None
    }

    fn increment_horizontal_scroll(&mut self) {
        if self.ppu.v & 0x001F == 31 {
            self.ppu.v &= !0x001F;
            self.ppu.v ^= 0x0400;
        } else {
            self.ppu.v = self.ppu.v.wrapping_add(1);
        }
    }

    fn increment_vertical_scroll(&mut self) {
        if self.ppu.v & 0x7000 != 0x7000 {
            self.ppu.v = self.ppu.v.wrapping_add(0x1000);
            return;
        }
        self.ppu.v &= !0x7000;
        let coarse_y = (self.ppu.v >> 5) & 0x1F;
        if coarse_y == 29 {
            self.ppu.v &= !0x03E0;
            self.ppu.v ^= 0x0800;
        } else if coarse_y == 31 {
            self.ppu.v &= !0x03E0;
        } else {
            self.ppu.v = self.ppu.v.wrapping_add(0x0020);
        }
    }

    fn sprite_zero_opaque_pixel(&mut self, x: usize, y: usize) -> bool {
        let [sprite_y, tile, attributes, sprite_x, ..] = self.ppu.sprite_render_oam;
        let sprite_y = usize::from(sprite_y) + 1;
        if x < usize::from(sprite_x) || x >= usize::from(sprite_x) + 8 {
            return false;
        }
        let sprite_height = if self.ppu.ctrl & 0x20 != 0 { 16 } else { 8 };
        if y < sprite_y || y >= sprite_y + sprite_height {
            return false;
        }
        let mut row = y - sprite_y;
        if attributes & 0x80 != 0 {
            row = sprite_height - 1 - row;
        }
        let mut column = x - usize::from(sprite_x);
        if attributes & 0x40 != 0 {
            column = 7 - column;
        }
        let (pattern_base, tile_number, pattern_row) = if sprite_height == 16 {
            let base = usize::from(tile & 1) * 0x1000;
            let tile_number = usize::from(tile & 0xFE) + row / 8;
            (base, tile_number, row & 7)
        } else {
            let base = if self.ppu.ctrl & 0x08 != 0 { 0x1000 } else { 0 };
            (base, usize::from(tile), row)
        };
        let address = pattern_base + tile_number * 16 + pattern_row;
        let low = self.read_ppu_memory(u16::try_from(address).unwrap_or_default());
        let high = self.read_ppu_memory(u16::try_from(address + 8).unwrap_or_default());
        let bit = 7 - column;
        ((low >> bit) & 1) | (((high >> bit) & 1) << 1) != 0
    }

    fn copy_horizontal_scroll(&mut self) {
        self.ppu.v = (self.ppu.v & !0x041F) | (self.ppu.t & 0x041F);
    }

    fn copy_vertical_scroll(&mut self) {
        self.ppu.v = (self.ppu.v & !0x7BE0) | (self.ppu.t & 0x7BE0);
    }

    fn read_ppu_register(&mut self, register: u16) -> u8 {
        match register {
            2 => self.read_ppu_status_register(),
            4 => self.read_oam_data_register(),
            7 => self.read_ppu_data_register(),
            _ => self.ppu.open_bus,
        }
    }

    fn read_ppu_status_register(&mut self) -> u8 {
        let value = (self.ppu.status & 0xE0) | (self.ppu.open_bus & 0x1F);
        self.ppu.status &= !0x80;
        self.ppu.write_latch = false;
        // A read one dot before the flag would be set returns it clear and
        // keeps it clear for the whole vertical blank.
        if self.ppu.scanline == 241 && self.ppu.dot == 1 && value & 0x80 == 0 {
            self.ppu.vblank_set_suppressed = true;
        }
        // The read also lowers the NMI output. An edge the CPU has already
        // latched stays latched.
        self.ppu.nmi_line = false;
        self.ppu.nmi_pending = false;
        self.ppu.nmi_pending_from_enable = false;
        self.ppu.nmi_delay = 0;
        self.ppu.nmi_edge_delay_dots = 0;
        self.refresh_ppu_open_bus(value, 0xE0);
        value
    }

    fn read_oam_data_register(&mut self) -> u8 {
        let evaluating = self.ppu.scanline < 240 && self.ppu.rendering_enabled;
        let mut value = self.oam_data_read_value();
        if self.ppu.oam_addr & 0x03 == 2 && !evaluating {
            // Bits 2-4 of attribute bytes do not exist in OAM.
            value &= 0xE3;
        }
        self.refresh_ppu_open_bus(value, 0xFF);
        value
    }

    fn read_ppu_data_register(&mut self) -> u8 {
        if self.ppu.data_port_recovery_dots > 0 {
            return self.ppu.open_bus;
        }
        let address = self.ppu.v & 0x3FFF;
        let undriven = self.ppu.open_bus & 0xC0;
        let mut value = self.read_ppu_data();
        let mut driven = 0xFF;
        if address >= 0x3F00 {
            // Palette entries have six bits; the bus keeps the other two.
            value = undriven | (value & 0x3F);
            driven = 0x3F;
        }
        self.refresh_ppu_open_bus(value, driven);
        self.ppu.data_port_recovery_dots = 6;
        value
    }

    /// Read the value exposed by PPU OAMDATA (`$2004`) at the current beam
    /// position.
    ///
    /// Outside visible rendering the register addresses primary OAM. During
    /// visible sprite rendering the PPU instead exposes its internal copy
    /// buffer; while sprite tile bytes are loading, the selected secondary
    /// OAM byte is placed on that bus for the read. This distinction is used
    /// by the conformance ROM `other/read2004.nes` and by software that probes
    /// sprite evaluation timing.
    fn oam_data_read_value(&mut self) -> u8 {
        if self.ppu.scanline < 240 && self.ppu.rendering_enabled {
            // The beam counter already points past the dot the CPU reads on.
            let access_dot = self.ppu.dot.saturating_sub(1);
            if (257..=320).contains(&access_dot) {
                let step = ((access_dot - 257) % 8).min(3);
                let address = usize::from((access_dot - 257) / 8 * 4 + step);
                self.ppu.oam_copy_buffer = self.ppu.secondary_oam[address];
            }
            self.ppu.oam_copy_buffer
        } else {
            self.ppu.oam[usize::from(self.ppu.oam_addr)]
        }
    }

    fn write_ppu_register(&mut self, register: u16, value: u8) {
        match register {
            0 => self.write_ppu_ctrl_register(value),
            1 => self.ppu.mask = value,
            3 => self.ppu.oam_addr = value,
            4 => self.write_oam_data(value),
            5 => {
                if self.ppu.write_latch {
                    self.ppu.t = (self.ppu.t & 0x0C1F)
                        | (u16::from(value & 0x07) << 12)
                        | (u16::from(value & 0xF8) << 2);
                    self.ppu.write_latch = false;
                } else {
                    self.ppu.t = (self.ppu.t & 0x7FE0) | u16::from(value >> 3);
                    self.ppu.fine_x = value & 0x07;
                    self.ppu.write_latch = true;
                }
            }
            6 => {
                if self.ppu.write_latch {
                    self.ppu.t = (self.ppu.t & 0x7F00) | u16::from(value);
                    self.ppu.pending_vram_address = self.ppu.t;
                    // The new address reaches the VRAM address counter three
                    // dots after the write.
                    self.ppu.vram_address_delay = 3;
                    self.ppu.write_latch = false;
                } else {
                    self.ppu.t = (self.ppu.t & 0x00FF) | (u16::from(value & 0x3F) << 8);
                    self.ppu.write_latch = true;
                }
            }
            7 => self.write_ppu_data(value),
            _ => {}
        }
        self.refresh_ppu_open_bus(value, 0xFF);
    }

    /// Store a byte through OAMDATA (`$2004`), as the CPU and sprite DMA do.
    fn write_oam_data(&mut self, value: u8) {
        let address = self.ppu.oam_addr;
        if self.is_rendering() {
            // The byte is lost and only the sprite part of the address moves.
            self.ppu.oam_addr = address.wrapping_add(4);
            return;
        }
        // Bits 2-4 of attribute bytes do not exist in OAM.
        let mask = if address & 0x03 == 2 { 0xE3 } else { 0xFF };
        self.ppu.oam[usize::from(address)] = value & mask;
        self.ppu.oam_addr = address.wrapping_add(1);
    }

    /// Return whether the PPU is fetching for a visible or pre-render line.
    fn is_rendering(&self) -> bool {
        self.ppu.rendering_enabled
            && (self.ppu.scanline < 240 || self.ppu.scanline == self.pre_render_scanline())
    }

    fn write_ppu_ctrl_register(&mut self, value: u8) {
        let was_enabled = self.ppu.ctrl & 0x80 != 0;
        self.ppu.ctrl = value;
        self.ppu.t = (self.ppu.t & 0xF3FF) | (u16::from(value & 0x03) << 10);
        let enabled = value & 0x80 != 0;
        if !was_enabled
            && enabled
            && self.ppu.status & 0x80 != 0
            && !(self.ppu.scanline == self.pre_render_scanline() && self.ppu.dot == 1)
        {
            self.raise_nmi_line(true);
        } else if !enabled {
            self.ppu.nmi_line = false;
            self.ppu.nmi_pending = false;
            self.ppu.nmi_pending_from_enable = false;
            self.ppu.nmi_delay = 0;
            self.ppu.nmi_edge_delay_dots = 0;
        }
    }

    fn refresh_ppu_open_bus(&mut self, value: u8, mask: u8) {
        self.ppu.open_bus = (self.ppu.open_bus & !mask) | (value & mask);
        for (bit, decay) in self.ppu.open_bus_decay.iter_mut().enumerate() {
            if mask & (1 << bit) != 0 {
                *decay = PPU_OPEN_BUS_DECAY_DOTS;
            }
        }
    }

    /// Decay the PPU data-bus latch across a whole group of dots.
    ///
    /// A counter that would reach zero anywhere inside the group clears its
    /// bus bit exactly as the per-dot walk does, and every counter ends on the
    /// same saturated value.
    fn clock_ppu_open_bus_decay_dots(&mut self, dots: u32) {
        let mut expired = 0_u8;
        for (bit, decay) in self.ppu.open_bus_decay.iter_mut().enumerate() {
            let remaining = *decay;
            expired |= u8::from(remaining != 0 && remaining <= dots) << bit;
            *decay = remaining.saturating_sub(dots);
        }
        self.ppu.open_bus &= !expired;
    }
    fn read_ppu_data(&mut self) -> u8 {
        let address = self.ppu.v & 0x3FFF;
        let value = if address >= 0x3F00 {
            let palette = self.read_ppu_memory(address);
            self.ppu.data_read_buffer = self.read_ppu_memory(address.wrapping_sub(0x1000));
            palette
        } else {
            let value = self.ppu.data_read_buffer;
            self.ppu.data_read_buffer = self.read_ppu_memory(address);
            value
        };
        self.increment_vram_address();
        value
    }

    fn write_ppu_data(&mut self, value: u8) {
        self.write_ppu_memory(self.ppu.v & 0x3FFF, value);
        self.increment_vram_address();
    }

    /// Advance the VRAM address after a PPUDATA access.
    ///
    /// During rendering the access clocks both scroll counters instead of
    /// adding the increment selected by PPUCTRL.
    fn increment_vram_address(&mut self) {
        if self.is_rendering() {
            self.increment_horizontal_scroll();
            self.increment_vertical_scroll();
        } else {
            let step = if self.ppu.ctrl & 0x04 != 0 { 32 } else { 1 };
            self.ppu.v = self.ppu.v.wrapping_add(step) & 0x7FFF;
        }
        self.mapper.on_ppu_address(self.ppu.v & 0x3FFF);
    }

    fn read_ppu_memory(&mut self, address: u16) -> u8 {
        let address = address & 0x3FFF;
        if self.mapper_watches_ppu_address && !self.suppress_mapper_ppu_hooks {
            self.mapper.on_ppu_address(address);
        }
        match address {
            0x0000..=0x1FFF => {
                if self.chr_fetch_is_direct {
                    self.cartridge.chr_rom[usize::from(address & 0x1FFF)]
                } else {
                    self.mapper.read_chr(self.cartridge, self.chr_ram, address)
                }
            }
            0x2000..=0x3EFF => {
                if let Some(mirroring) = self.static_mirroring {
                    self.ppu_ram[nametable_index(mirroring, address)]
                } else {
                    self.mapper
                        .read_mmc5_nametable(address, self.ppu_ram)
                        .unwrap_or_else(|| {
                            let mirroring = self.mapper.mirroring(self.cartridge);
                            self.ppu_ram[nametable_index(mirroring, address)]
                        })
                }
            }
            0x3F00..=0x3FFF => self.ppu.palette_ram[palette_index(address)],
            _ => 0,
        }
    }

    /// Read palette RAM for a renderer pixel lookup.
    ///
    /// The renderer runs with the mapper's PPU-address hook suppressed, so a
    /// palette fetch through the general VRAM path would only re-derive the
    /// same palette byte after a suppressed hook test and an address decode.
    /// The debug assertion keeps that precondition enforced by test builds.
    fn render_palette(&self, address: u16) -> u8 {
        debug_assert!(
            self.suppress_mapper_ppu_hooks,
            "renderer palette reads run with the mapper PPU hook suppressed"
        );
        self.ppu.palette_ram[palette_index(address & 0x3FFF)]
    }

    /// Read palette RAM for the beam's internal color selection.
    ///
    /// This is deliberately separate from [`Self::read_ppu_memory`]. A
    /// palette lookup used to produce a cartridge bus notification, which
    /// made MMC3 see the renderer's `$3F00` presentation address as an A12
    /// high transition. Palette RAM is inside the PPU, so only `$2007`
    /// accesses reach the cartridge.
    fn read_palette_ram(&self, address: u16) -> u8 {
        self.ppu.palette_ram[palette_index(address & 0x3FFF)]
    }

    fn write_ppu_memory(&mut self, address: u16, value: u8) {
        let address = address & 0x3FFF;
        if self.mapper_watches_ppu_address && !self.suppress_mapper_ppu_hooks {
            self.mapper.on_ppu_address(address);
        }
        match address {
            0x0000..=0x1FFF => self
                .mapper
                .write_chr(self.cartridge, self.chr_ram, address, value),
            0x2000..=0x3EFF => {
                if !self
                    .mapper
                    .write_mmc5_nametable(address, self.ppu_ram, value)
                {
                    let mirroring = self.mapper.mirroring(self.cartridge);
                    let index = nametable_index(mirroring, address);
                    self.ppu_ram[index] = value;
                }
            }
            0x3F00..=0x3FFF => {
                let index = palette_index(address);
                self.ppu.palette_ram[index] = value;
            }
            _ => {}
        }
    }
}

/// Return the instruction cycles whose end-of-cycle interrupt levels decide
/// whether an interrupt follows, as a bit per one-based cycle number.
///
/// Most instructions poll at the end of their second-to-last cycle. Branches
/// poll before fetching their operand and, if they cross a page, again before
/// fixing up the program counter.
fn interrupt_poll_cycles(cycles: u8, branch_taken: bool, branch_page_crossed: bool) -> u16 {
    match (branch_taken, branch_page_crossed) {
        (true, true) => 1 << 1 | 1 << 3,
        (true, false) => 1 << 1,
        _ => 1 << cycles.saturating_sub(1).min(15),
    }
}

fn background_fetch_phase(dot: u16) -> Option<u8> {
    if (1..=256).contains(&dot) {
        Some(u8::try_from((dot - 1) % 8).unwrap_or_default())
    } else if (321..=336).contains(&dot) {
        Some(u8::try_from((dot - 321) % 8).unwrap_or_default())
    } else {
        None
    }
}

fn sprite_fetch_phase(dot: u16) -> Option<u8> {
    if (257..=320).contains(&dot) {
        Some(u8::try_from((dot - 257) % 8).unwrap_or_default())
    } else {
        None
    }
}

/// Return whether no visible dot in `first_dot..=last_dot` can set the
/// sprite-zero hit flag.
///
/// A visible dot renders the pixel one column behind itself, so sprite zero's
/// eight columns are drawn on dots `column + 1` through `column + 8`.
#[inline]
fn visible_dots_render_no_collision(
    window: CollisionWindow,
    first_dot: u16,
    last_dot: u16,
) -> bool {
    !window.possible || last_dot < window.column + 1 || first_dot > window.column + 8
}

/// Borrow the sprite evaluator separately from the memories it works on.
fn split_sprite_evaluator(ppu: &mut PpuState) -> (&mut SpriteEvaluator, SpriteBuses<'_>) {
    (
        &mut ppu.sprite_eval,
        SpriteBuses {
            primary: &ppu.oam,
            secondary: &mut ppu.secondary_oam,
            address: &mut ppu.oam_addr,
            data: &mut ppu.oam_copy_buffer,
        },
    )
}

fn nametable_index(mirroring: Mirroring, address: u16) -> usize {
    let relative = usize::from(address - 0x2000) % 0x1000;
    let table = relative / 0x0400;
    let offset = relative % 0x0400;
    let physical_table = match mirroring {
        Mirroring::Vertical => table & 1,
        Mirroring::FourScreen => table,
        Mirroring::Horizontal => table / 2,
        Mirroring::SingleScreenLower => 0,
        Mirroring::SingleScreenUpper => 1,
    };
    physical_table * 0x0400 + offset
}

fn nametable_bases_for_mirroring(mirroring: Mirroring) -> [usize; 4] {
    [
        nametable_index(mirroring, 0x2000),
        nametable_index(mirroring, 0x2400),
        nametable_index(mirroring, 0x2800),
        nametable_index(mirroring, 0x2c00),
    ]
}

fn palette_index(address: u16) -> usize {
    let mut index = usize::from(address - 0x3F00) % 32;
    if index == 0x10 {
        index = 0;
    } else if index == 0x14 {
        index = 4;
    } else if index == 0x18 {
        index = 8;
    } else if index == 0x1C {
        index = 0x0C;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sprite_eval::SpriteStage;

    #[test]
    fn headless_evaluator_spans_match_scalar_at_arbitrary_endpoints() {
        for seed in 0_u8..5 {
            let template = evaluator_differential_machine(seed);
            for start_dot in 60_u16..=260 {
                let remaining = 261_u16.saturating_sub(start_dot);
                let mut lengths = [1_u16, 2, 3, 7, remaining];
                lengths.sort_unstable();
                for (index, dots) in lengths.into_iter().enumerate() {
                    if dots == 0 || dots > remaining || index != 0 && dots == lengths[index - 1] {
                        continue;
                    }
                    let mut scalar = template.clone();
                    scalar.state.ppu.dot = start_dot;
                    scalar.state.timing.dot = start_dot;
                    let mut batched = scalar.clone();

                    scalar.run_ppu_dots_for_differential(u32::from(dots), false);
                    batched.run_ppu_dots_for_differential(u32::from(dots), true);

                    assert_eq!(
                        batched, scalar,
                        "evaluator span mismatch for seed={seed} start={start_dot} dots={dots}"
                    );
                }
            }
        }
    }

    #[test]
    fn headless_evaluator_spans_match_randomized_scalar_states() {
        let mut random = 0x9e37_79b9_7f4a_7c15_u64;
        for case in 0_u16..128 {
            let seed = next_random(&mut random).to_le_bytes()[0];
            let mut scalar = evaluator_differential_machine(seed);
            let start_dot = 65 + u16::from(next_random(&mut random).to_le_bytes()[0]) % 192;
            let remaining = 257 - start_dot;
            let dots = 1 + u16::from(next_random(&mut random).to_le_bytes()[0]) % remaining;
            scalar.state.ppu.dot = start_dot;
            scalar.state.timing.dot = start_dot;
            scalar.state.ppu.scanline = u16::from(next_random(&mut random).to_le_bytes()[0]) % 240;
            scalar.state.timing.scanline = scalar.state.ppu.scanline;
            scalar.state.ppu.ctrl = next_random(&mut random).to_le_bytes()[0] & 0x38;
            scalar.state.ppu.status = next_random(&mut random).to_le_bytes()[0] & 0x60;
            scalar.state.ppu.oam_addr = next_random(&mut random).to_le_bytes()[0];
            scalar.state.ppu.sprite_eval = random_evaluator(next_random(&mut random).to_le_bytes());
            scalar.state.ppu.oam_copy_buffer = next_random(&mut random).to_le_bytes()[0];
            scalar.state.ppu.sprite_render_zero_visible = next_random(&mut random) & 1 != 0;
            scalar.state.ppu.sprite_zero_visible = next_random(&mut random) & 1 != 0;
            let low_shift = next_random(&mut random).to_le_bytes();
            scalar.state.ppu.background_pattern_shift_low =
                u16::from_le_bytes([low_shift[0], low_shift[1]]);
            let high_shift = next_random(&mut random).to_le_bytes();
            scalar.state.ppu.background_pattern_shift_high =
                u16::from_le_bytes([high_shift[0], high_shift[1]]);
            for value in &mut scalar.state.ppu.oam {
                *value = next_random(&mut random).to_le_bytes()[0];
            }
            for value in &mut scalar.state.ppu.secondary_oam {
                *value = next_random(&mut random).to_le_bytes()[0];
            }
            let mut batched = scalar.clone();

            scalar.run_ppu_dots_for_differential(u32::from(dots), false);
            batched.run_ppu_dots_for_differential(u32::from(dots), true);

            assert_eq!(
                batched, scalar,
                "random evaluator mismatch for case={case} start={start_dot} dots={dots}"
            );
        }
    }

    #[test]
    fn headless_visible_spans_match_scalar_across_full_scanline_boundaries() {
        const START_DOTS: [u16; 32] = [
            0, 1, 8, 9, 56, 57, 63, 64, 65, 66, 72, 73, 80, 241, 248, 249, 255, 256, 257, 258, 259,
            300, 319, 320, 321, 322, 327, 328, 335, 336, 337, 340,
        ];

        for mirroring in [
            Mirroring::Horizontal,
            Mirroring::Vertical,
            Mirroring::FourScreen,
        ] {
            for seed in 0_u8..5 {
                let template = evaluator_differential_machine_with_mirroring(seed, mirroring);
                for start_dot in START_DOTS {
                    let remaining = PPU_DOTS_PER_SCANLINE - start_dot;
                    let mut lengths = [1_u16, 2, 3, 8, remaining];
                    lengths.sort_unstable();
                    for (index, dots) in lengths.into_iter().enumerate() {
                        if dots == 0 || dots > remaining || index != 0 && dots == lengths[index - 1]
                        {
                            continue;
                        }
                        let mut scalar = template.clone();
                        scalar.state.ppu.dot = start_dot;
                        scalar.state.timing.dot = start_dot;
                        let mut batched = scalar.clone();

                        scalar.run_ppu_dots_for_differential(u32::from(dots), false);
                        batched.run_ppu_dots_for_differential(u32::from(dots), true);

                        assert_eq!(
                            batched, scalar,
                            "visible span mismatch for mirroring={mirroring:?} seed={seed} start={start_dot} dots={dots}"
                        );
                    }
                }
            }
        }
    }

    fn evaluator_differential_machine(seed: u8) -> NesMachine {
        evaluator_differential_machine_with_mirroring(seed, Mirroring::Horizontal)
    }

    fn evaluator_differential_machine_with_mirroring(seed: u8, mirroring: Mirroring) -> NesMachine {
        const PRG_BYTES: usize = 32 * 1024;
        const CHR_BYTES: usize = 8 * 1024;
        let mut bytes = vec![0_u8; 16 + PRG_BYTES + CHR_BYTES];
        bytes[0..4].copy_from_slice(b"NES\x1a");
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[6] = match mirroring {
            Mirroring::Horizontal => 0,
            Mirroring::Vertical => 1,
            Mirroring::FourScreen => 8,
            Mirroring::SingleScreenLower | Mirroring::SingleScreenUpper => {
                panic!("single-screen mirroring is not encoded by an NROM header")
            }
        };
        let reset_offset = 16 + 0x7ffc;
        bytes[reset_offset] = 0;
        bytes[reset_offset + 1] = 0x80;
        for (index, byte) in bytes[16 + PRG_BYTES..].iter_mut().enumerate() {
            *byte = varied_byte(seed, index);
        }
        let cartridge = Cartridge::from_bytes(&bytes).expect("differential NROM cartridge");
        let mut machine = NesMachine::new(cartridge).expect("differential NROM machine");
        machine.video_output_enabled = false;
        machine.state.ppu.scanline = 96 + u16::from(seed) * 11;
        machine.state.timing.scanline = machine.state.ppu.scanline;
        machine.state.ppu.mask = 0x1e;
        machine.state.ppu.ctrl = (seed & 1) << 5 | (seed & 2) << 2;
        machine.state.ppu.rendering_enabled = true;
        machine.state.ppu.previous_rendering_enabled = true;
        machine.state.ppu.secondary_oam.fill(0xff);
        machine.state.ppu.oam_addr = seed.wrapping_mul(13) & 0xfc;
        machine.state.ppu.sprite_eval = random_evaluator([seed; 8]);
        machine.state.ppu.oam_copy_buffer = seed.wrapping_mul(67);
        machine.state.ppu.sprite_render_zero_visible = seed & 1 != 0;
        machine.state.ppu.sprite_render_oam = std::array::from_fn(|index| varied_byte(seed, index));
        machine.state.ppu.sprite_render_oam[0] =
            u8::try_from(machine.state.ppu.scanline - 3).unwrap_or(0);
        machine.state.ppu.v = u16::from(seed).wrapping_mul(0x421) & 0x7fff;
        machine.state.ppu.t = u16::from(seed).wrapping_mul(0x913) & 0x7fff;
        machine.state.ppu.fine_x = seed & 7;
        machine.state.ppu.render_line_v = machine.state.ppu.v;
        for sprite in 0..64_usize {
            let base = sprite * 4;
            machine.state.ppu.oam[base] = match seed {
                0 => 0xff,
                1 if sprite == 0 => u8::try_from(machine.state.ppu.scanline).unwrap_or(0),
                2 => u8::try_from(machine.state.ppu.scanline).unwrap_or(0),
                _ => varied_byte(seed, base),
            };
            machine.state.ppu.oam[base + 1] = varied_byte(seed ^ 0x55, base + 1);
            machine.state.ppu.oam[base + 2] = varied_byte(seed ^ 0xaa, base + 2);
            machine.state.ppu.oam[base + 3] = varied_byte(seed ^ 0xff, base + 3);
        }
        machine
    }

    /// Build a reachable evaluator state from arbitrary bytes.
    fn random_evaluator(bytes: [u8; 8]) -> SpriteEvaluator {
        let left = 1 + bytes[1] % 3;
        let (stage, filled) = match bytes[0] % 5 {
            0 => (SpriteStage::Search, bytes[2] % 8 * 4),
            1 => (SpriteStage::Copy { left }, bytes[2] % 8 * 4 + 4 - left),
            2 => (SpriteStage::Overflow, 32),
            3 => (SpriteStage::OverflowTail { left }, 32),
            _ => (SpriteStage::Idle, bytes[2] % 33),
        };
        SpriteEvaluator {
            stage,
            filled,
            latch: bytes[3],
        }
    }

    fn varied_byte(seed: u8, index: usize) -> u8 {
        let index = u8::try_from(index & 0xff).expect("bounded index");
        seed.wrapping_mul(73)
            .wrapping_add(index.wrapping_mul(37))
            .rotate_left(u32::from(seed & 7))
    }

    fn next_random(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }
}
