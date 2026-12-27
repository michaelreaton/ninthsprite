//! Configurable frame handoff timing for replay and search consumers.
//!
//! The NES core's frame primitive intentionally returns at the exact PPU frame
//! rollover. Some external tools observe or apply the next input after a small
//! amount of post-rollover game-engine work. This module keeps that distinction
//! in the harness instead of changing the hardware timing contract.

use nes_core::{
    CpuStep, FrameInput, FrameRunError, NesMachine, PPU_DOTS_PER_SCANLINE, SCANLINES_PER_NTSC_FRAME,
};
use serde::Serialize;

/// A frame observation/application phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum FramePhase {
    /// Return at the exact PPU frame rollover.
    PpuBoundary,
    /// Continue the current input through the requested post-boundary PPU
    /// position before returning the frame.
    AfterBoundary {
        /// Post-boundary scanline.
        scanline: u16,
        /// Dot within the post-boundary scanline.
        dot: u16,
    },
}

impl FramePhase {
    /// Construct a validated post-boundary phase.
    pub fn after_boundary(scanline: u16, dot: u16) -> Result<Self, FramePhaseConfigError> {
        validate_position(scanline, dot)?;
        Ok(Self::AfterBoundary { scanline, dot })
    }

    /// Return a compact, stable description suitable for AI evidence.
    #[must_use]
    pub const fn summary(self) -> FramePhaseSummary {
        match self {
            Self::PpuBoundary => FramePhaseSummary {
                mode: "ppu_boundary",
                scanline: None,
                dot: None,
            },
            Self::AfterBoundary { scanline, dot } => FramePhaseSummary {
                mode: "after_boundary",
                scanline: Some(scanline),
                dot: Some(dot),
            },
        }
    }

    fn validate(self) -> Result<(), FramePhaseConfigError> {
        match self {
            Self::PpuBoundary => Ok(()),
            Self::AfterBoundary { scanline, dot } => validate_position(scanline, dot),
        }
    }
}

/// Stable JSON representation of a frame phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FramePhaseSummary {
    /// Machine-readable phase kind.
    pub mode: &'static str,
    /// Post-boundary scanline, when applicable.
    pub scanline: Option<u16>,
    /// Post-boundary dot, when applicable.
    pub dot: Option<u16>,
}

/// Valid configuration for one frame driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameDriverConfig {
    phase: FramePhase,
}

impl Default for FrameDriverConfig {
    fn default() -> Self {
        Self::exact_boundary()
    }
}

impl FrameDriverConfig {
    /// Construct the exact PPU-boundary driver used by generic callers.
    #[must_use]
    pub const fn exact_boundary() -> Self {
        Self {
            phase: FramePhase::PpuBoundary,
        }
    }

    /// Construct a driver that returns after the requested post-boundary PPU
    /// position.
    pub fn after_boundary(scanline: u16, dot: u16) -> Result<Self, FramePhaseConfigError> {
        Ok(Self {
            phase: FramePhase::after_boundary(scanline, dot)?,
        })
    }

    /// Return the configured phase.
    #[must_use]
    pub const fn phase(self) -> FramePhase {
        self.phase
    }

    /// Return the stable phase summary used by AI and diagnostic output.
    #[must_use]
    pub const fn phase_summary(self) -> FramePhaseSummary {
        self.phase.summary()
    }

    fn validate(self) -> Result<(), FrameDriverError> {
        self.phase
            .validate()
            .map_err(FrameDriverError::InvalidPhase)
    }
}

/// Invalid scanline/dot configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePhaseConfigError {
    /// The scanline is outside the NTSC frame.
    InvalidScanline {
        /// Requested scanline.
        scanline: u16,
        /// Largest valid scanline.
        maximum: u16,
    },
    /// The dot is outside the scanline.
    InvalidDot {
        /// Requested dot.
        dot: u16,
        /// Largest valid dot.
        maximum: u16,
    },
}

impl std::fmt::Display for FramePhaseConfigError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidScanline { scanline, maximum } => write!(
                formatter,
                "frame phase scanline {scanline} is outside 0..={maximum}"
            ),
            Self::InvalidDot { dot, maximum } => {
                write!(formatter, "frame phase dot {dot} is outside 0..={maximum}")
            }
        }
    }
}

impl std::error::Error for FramePhaseConfigError {}

/// Error returned by a configured frame driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameDriverError {
    /// The underlying CPU could not reach the requested frame position.
    Frame(FrameRunError),
    /// The phase was not valid for an NTSC PPU frame.
    InvalidPhase(FramePhaseConfigError),
    /// A post-boundary instruction advanced into the following frame before
    /// the requested phase was reached.
    PhaseOverrun {
        /// Frame at which the driver intended to stop.
        target_frame: u64,
        /// Frame observed after the instruction that overshot the phase.
        observed_frame: u64,
    },
}

impl std::fmt::Display for FrameDriverError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Frame(error) => write!(formatter, "frame error: {error}"),
            Self::InvalidPhase(error) => write!(formatter, "invalid frame phase: {error}"),
            Self::PhaseOverrun {
                target_frame,
                observed_frame,
            } => write!(
                formatter,
                "frame phase overrun: target frame {target_frame}, observed {observed_frame}"
            ),
        }
    }
}

impl std::error::Error for FrameDriverError {}

impl From<FrameRunError> for FrameDriverError {
    fn from(error: FrameRunError) -> Self {
        Self::Frame(error)
    }
}

fn validate_position(scanline: u16, dot: u16) -> Result<(), FramePhaseConfigError> {
    if scanline >= SCANLINES_PER_NTSC_FRAME {
        return Err(FramePhaseConfigError::InvalidScanline {
            scanline,
            maximum: SCANLINES_PER_NTSC_FRAME - 1,
        });
    }
    if dot >= PPU_DOTS_PER_SCANLINE {
        return Err(FramePhaseConfigError::InvalidDot {
            dot,
            maximum: PPU_DOTS_PER_SCANLINE - 1,
        });
    }
    Ok(())
}

/// Run one input frame with an explicit frame handoff phase.
///
/// The observer sees all instructions used to reach the exact frame boundary
/// and, for [`FramePhase::AfterBoundary`], the bounded post-boundary hold. The
/// loop performs no allocation and the same input remains latched throughout
/// both portions.
pub fn run_frame_with_phase<F>(
    machine: &mut NesMachine,
    input: FrameInput,
    instruction_limit: u64,
    config: FrameDriverConfig,
    observer: F,
) -> Result<u64, FrameDriverError>
where
    F: FnMut(&NesMachine, CpuStep),
{
    run_frame_with_phase_inner::<_, true, false>(
        machine,
        input,
        instruction_limit,
        config,
        observer,
    )
}

/// Run one frame and its handoff phase without exposing instruction steps.
///
/// A caller with nothing to observe should use this: the PPU's dots then run
/// in long uninterrupted batches instead of the three-dot slices a CPU cycle
/// imposes, and the machine is brought fully current before it returns.
pub fn run_frame_with_phase_unobserved(
    machine: &mut NesMachine,
    input: FrameInput,
    instruction_limit: u64,
    config: FrameDriverConfig,
) -> Result<u64, FrameDriverError> {
    run_frame_with_phase_inner::<_, false, false>(
        machine,
        input,
        instruction_limit,
        config,
        |_, _| {},
    )
}

/// Run one frame while observing every instruction that may mutate CPU RAM.
///
/// Native traces are admitted only when their complete instruction sequence
/// is proven RAM-read-only. This is sufficient for observers whose event
/// surface consists exclusively of RAM transitions; all other instructions
/// retain the ordinary exact callback boundary.
pub fn run_frame_with_phase_ram_write_observer<F>(
    machine: &mut NesMachine,
    input: FrameInput,
    instruction_limit: u64,
    config: FrameDriverConfig,
    observer: F,
) -> Result<u64, FrameDriverError>
where
    F: FnMut(&NesMachine, CpuStep),
{
    run_frame_with_phase_inner::<_, true, true>(machine, input, instruction_limit, config, observer)
}

fn run_frame_with_phase_inner<F, const OBSERVED: bool, const RAM_WRITE_ONLY: bool>(
    machine: &mut NesMachine,
    input: FrameInput,
    instruction_limit: u64,
    config: FrameDriverConfig,
    mut observer: F,
) -> Result<u64, FrameDriverError>
where
    F: FnMut(&NesMachine, CpuStep),
{
    config.validate()?;
    if !OBSERVED || RAM_WRITE_ONLY {
        // Nothing observes the machine until this function returns, so the
        // PPU's dots may run in long uninterrupted batches.
        machine.set_ppu_deferral_enabled(true);
    }
    machine.set_controller_buttons(input.port1, input.port2);
    let target_frame = machine.state.ppu.frame.saturating_add(1);
    let start_instructions = machine.state.cpu.instructions;

    while machine.state.ppu.frame < target_frame {
        step_within_limit::<_, OBSERVED, RAM_WRITE_ONLY>(
            machine,
            start_instructions,
            instruction_limit,
            true,
            &mut observer,
        )?;
    }
    if machine.state.ppu.frame > target_frame {
        machine.sync_ppu_dots();
        return Err(FrameDriverError::PhaseOverrun {
            target_frame,
            observed_frame: machine.state.ppu.frame,
        });
    }

    if let FramePhase::AfterBoundary { scanline, dot } = config.phase {
        while machine.state.ppu.frame == target_frame && machine.beam_position() < (scanline, dot) {
            step_within_limit::<_, OBSERVED, RAM_WRITE_ONLY>(
                machine,
                start_instructions,
                instruction_limit,
                false,
                &mut observer,
            )?;
        }
        if machine.state.ppu.frame > target_frame {
            machine.sync_ppu_dots();
            return Err(FrameDriverError::PhaseOverrun {
                target_frame,
                observed_frame: machine.state.ppu.frame,
            });
        }
    }

    machine.sync_ppu_dots();
    Ok(machine
        .state
        .cpu
        .instructions
        .saturating_sub(start_instructions))
}

fn step_within_limit<F, const OBSERVED: bool, const RAM_WRITE_ONLY: bool>(
    machine: &mut NesMachine,
    start_instructions: u64,
    instruction_limit: u64,
    allow_native_block: bool,
    observer: &mut F,
) -> Result<(), FrameDriverError>
where
    F: FnMut(&NesMachine, CpuStep),
{
    if machine.state.cpu.halted {
        machine.sync_ppu_dots();
        return Err(FrameDriverError::Frame(FrameRunError::Halted));
    }
    if machine
        .state
        .cpu
        .instructions
        .saturating_sub(start_instructions)
        >= instruction_limit
    {
        machine.sync_ppu_dots();
        return Err(FrameDriverError::Frame(FrameRunError::InstructionLimit));
    }
    if RAM_WRITE_ONLY && allow_native_block {
        let completed = machine
            .state
            .cpu
            .instructions
            .saturating_sub(start_instructions);
        if machine.run_read_only_jit_block_deferring(instruction_limit.saturating_sub(completed))
            != 0
        {
            return Ok(());
        }
    }
    if OBSERVED {
        let step = machine.step_instruction();
        observer(machine, step);
    } else if allow_native_block {
        let completed = machine
            .state
            .cpu
            .instructions
            .saturating_sub(start_instructions);
        machine.step_unobserved_deferring(instruction_limit.saturating_sub(completed));
    } else {
        machine.step_instruction_deferring();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{run_frame_with_phase, FrameDriverConfig, FramePhase, FramePhaseConfigError};
    use nes_core::{FrameInput, NesMachine};

    fn test_machine() -> NesMachine {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;
        rom[6] = 1;
        NesMachine::new(nes_cartridge::Cartridge::from_bytes(&rom).expect("test ROM parses"))
            .expect("test machine constructs")
    }

    #[test]
    fn invalid_phase_is_rejected_before_execution() {
        assert!(matches!(
            FrameDriverConfig::after_boundary(262, 0),
            Err(FramePhaseConfigError::InvalidScanline {
                scanline: 262,
                maximum: 261
            })
        ));
        assert!(matches!(
            FrameDriverConfig::after_boundary(20, 341),
            Err(FramePhaseConfigError::InvalidDot {
                dot: 341,
                maximum: 340
            })
        ));
    }

    #[test]
    fn exact_boundary_remains_the_default_and_observes_each_instruction() {
        let mut machine = test_machine();
        let mut observed = 0;
        let executed = run_frame_with_phase(
            &mut machine,
            FrameInput::new(0, 0),
            20_000,
            FrameDriverConfig::default(),
            |_, _| observed += 1,
        )
        .expect("exact frame");

        assert_eq!(machine.state.ppu.frame, 1);
        assert_eq!(machine.state.ppu.scanline, 0);
        assert_eq!(executed, observed);
        assert_eq!(
            FrameDriverConfig::default().phase(),
            FramePhase::PpuBoundary
        );
    }

    #[test]
    fn post_boundary_phase_holds_input_without_advancing_the_frame() {
        let mut machine = test_machine();
        let config = FrameDriverConfig::after_boundary(20, 0).expect("valid phase");
        let exact = {
            let mut exact_machine = test_machine();
            run_frame_with_phase(
                &mut exact_machine,
                FrameInput::new(0, 0),
                20_000,
                FrameDriverConfig::default(),
                |_, _| {},
            )
            .expect("exact frame")
        };
        let phase = run_frame_with_phase(
            &mut machine,
            FrameInput::new(0, 0),
            20_000,
            config,
            |_, _| {},
        )
        .expect("post-boundary frame");

        assert_eq!(machine.state.ppu.frame, 1);
        assert!(machine.state.ppu.scanline >= 20);
        assert!(phase > exact);
        assert_eq!(config.phase_summary().mode, "after_boundary");
        assert_eq!(config.phase_summary().scanline, Some(20));
    }
}
