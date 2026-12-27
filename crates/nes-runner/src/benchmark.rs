//! Reproducible release-mode emulator benchmark helpers.

use std::path::Path;
use std::time::{Duration, Instant};

use nes_core::{jit_stats, reset_jit_stats, ExecutionEngine, FrameInput, JitStats, NesMachine};

/// Fixed workload configuration for a benchmark run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchmarkConfig {
    /// CPU execution engine under measurement.
    pub execution_engine: ExecutionEngine,
    /// Frames executed in each measured repetition.
    pub frames: u64,
    /// Unmeasured warm-up repetitions.
    pub warmup_repetitions: u32,
    /// Measured repetitions.
    pub repetitions: u32,
    /// Instruction safety limit for each frame.
    pub instruction_limit_per_frame: u64,
    /// Whether to skip commits to the write-only visible framebuffer.
    pub headless_video: bool,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            execution_engine: ExecutionEngine::Interpreter,
            frames: 300,
            warmup_repetitions: 1,
            repetitions: 5,
            instruction_limit_per_frame: 2_000_000,
            headless_video: false,
        }
    }
}

/// Measured benchmark result with enough context to compare runs.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkReport {
    /// ROM path used for the benchmark.
    pub rom_path: String,
    /// Effective benchmark configuration.
    pub config: BenchmarkConfig,
    /// Individual measured durations in repetition order.
    pub samples: Vec<Duration>,
    /// Median measured duration.
    pub median: Duration,
    /// Frames per second derived from the median.
    pub frames_per_second: f64,
    /// Final CPU instruction count from the last measured repetition.
    pub instructions: u64,
    /// Final CPU cycle count from the last measured repetition.
    pub cpu_cycles: u64,
    /// JIT diagnostics accumulated during unmeasured warm-up.
    pub warmup_jit: JitStats,
    /// JIT diagnostics accumulated during measured repetitions.
    pub measured_jit: JitStats,
}

/// Run a reset-and-input benchmark against a local ROM.
pub fn benchmark_rom<P: AsRef<Path>>(
    path: P,
    config: BenchmarkConfig,
) -> Result<BenchmarkReport, Box<dyn std::error::Error>> {
    if config.frames == 0 || config.repetitions == 0 {
        return Err("benchmark frames and repetitions must be non-zero".into());
    }
    let path_string = path.as_ref().display().to_string();
    let mut machine = NesMachine::from_file(path)?;
    machine.set_execution_engine(config.execution_engine)?;
    machine.set_video_output_enabled(!config.headless_video);
    let input = FrameInput::new(0, 0);

    reset_jit_stats();
    for _ in 0..config.warmup_repetitions {
        machine.reset();
        run_frames(&mut machine, input, &config)?;
    }
    let warmup_jit = jit_stats();

    reset_jit_stats();
    let mut samples = Vec::with_capacity(config.repetitions as usize);
    let mut instructions = 0;
    let mut cpu_cycles = 0;
    for _ in 0..config.repetitions {
        machine.reset();
        let start = Instant::now();
        run_frames(&mut machine, input, &config)?;
        samples.push(start.elapsed());
        instructions = machine.state.cpu.instructions;
        cpu_cycles = machine.state.cpu.cycles;
    }
    let mut sorted = samples.clone();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    let benchmark_frames = u32::try_from(config.frames).unwrap_or(u32::MAX);
    let frames_per_second = f64::from(benchmark_frames) / median.as_secs_f64();
    let measured_jit = jit_stats();
    Ok(BenchmarkReport {
        rom_path: path_string,
        config,
        samples,
        median,
        frames_per_second,
        instructions,
        cpu_cycles,
        warmup_jit,
        measured_jit,
    })
}

fn run_frames(
    machine: &mut NesMachine,
    input: FrameInput,
    config: &BenchmarkConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    for _ in 0..config.frames {
        machine.run_frame(input, config.instruction_limit_per_frame)?;
    }
    Ok(())
}
