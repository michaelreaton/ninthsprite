//! CPU execution-engine selection and JIT diagnostics.

use std::fmt;

/// CPU execution engine used by [`crate::NesMachine`].
///
/// The interpreter is always available and remains the default. The JIT is an
/// explicitly selected, feature-gated accelerator that falls back to the
/// interpreter for operations it cannot safely lower.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ExecutionEngine {
    /// Execute every instruction through the reference interpreter.
    #[default]
    Interpreter,
    /// Execute supported 2A03 register transforms as generated native code.
    Jit,
}

impl ExecutionEngine {
    /// Return the stable command-line name for this engine.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interpreter => "interpreter",
            Self::Jit => "jit",
        }
    }

    /// Return whether this engine can be selected by the current binary.
    #[must_use]
    pub const fn is_available(self) -> bool {
        match self {
            Self::Interpreter => true,
            Self::Jit => jit_is_available(),
        }
    }

    /// Validate that this engine can be selected by the current binary.
    pub fn ensure_available(self) -> Result<(), ExecutionEngineError> {
        match self {
            Self::Jit if !cfg!(feature = "jit") => Err(ExecutionEngineError::FeatureDisabled),
            Self::Jit if !jit_host_is_supported() => {
                Err(ExecutionEngineError::UnsupportedHostArchitecture)
            }
            Self::Interpreter | Self::Jit => Ok(()),
        }
    }
}

impl fmt::Display for ExecutionEngine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Error returned when an unavailable CPU execution engine is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionEngineError {
    /// The binary was built without the `jit` Cargo feature.
    FeatureDisabled,
    /// The JIT backend does not support the current host architecture.
    UnsupportedHostArchitecture,
}

impl fmt::Display for ExecutionEngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FeatureDisabled => formatter.write_str(
                "JIT execution is unavailable because this binary was built without the `jit` feature",
            ),
            Self::UnsupportedHostArchitecture => write!(
                formatter,
                "JIT execution is unavailable on host architecture {}",
                std::env::consts::ARCH
            ),
        }
    }
}

impl std::error::Error for ExecutionEngineError {}

/// Snapshot of process-wide JIT diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Native opcode functions compiled since the last counter reset.
    pub compiled_functions: u64,
    /// Multi-instruction native blocks compiled since the last counter reset.
    pub compiled_blocks: u64,
    /// Multi-instruction native block calls since the last counter reset.
    pub executed_blocks: u64,
    /// Instructions completed inside multi-instruction native blocks.
    pub block_instructions: u64,
    /// Visible headless PPU spans handled by the JIT-only batched scheduler.
    pub batched_visible_ppu_runs: u64,
    /// Visible PPU dots completed inside JIT-only batched scheduler spans.
    pub batched_visible_ppu_dots: u64,
    /// Complete odd/even sprite-evaluation pairs advanced with local state.
    pub batched_sprite_evaluation_pairs: u64,
    /// Complete eight-dot visible/background-prefetch tiles advanced at once.
    pub batched_visible_ppu_tiles: u64,
    /// JIT headless PPU spans rejected by all arithmetic/batched paths.
    pub scalar_ppu_fallback_runs: u64,
    /// PPU dots completed by the scalar scheduler after a JIT batching rejection.
    pub scalar_ppu_fallback_dots: u64,
    /// Instructions whose register transform ran as generated native code.
    pub executions: u64,
    /// Instructions deliberately routed to the interpreter.
    pub fallbacks: u64,
    /// Backend initialization or compilation failures.
    pub backend_failures: u64,
    /// Wall-clock nanoseconds spent compiling native opcode functions.
    pub compilation_nanos: u64,
}

impl JitStats {
    /// Return the number of instructions presented to the JIT tier.
    #[must_use]
    pub const fn attempts(self) -> u64 {
        self.executions.saturating_add(self.fallbacks)
    }

    /// Return the native hit ratio in hundredths of one percent.
    #[must_use]
    pub fn hit_ratio_basis_points(self) -> u16 {
        let attempts = self.attempts();
        if attempts == 0 {
            return 0;
        }
        let scaled = u128::from(self.executions)
            .saturating_mul(10_000)
            .checked_div(u128::from(attempts))
            .unwrap_or_default();
        u16::try_from(scaled).unwrap_or(10_000)
    }
}

/// Return the current process-wide JIT diagnostics.
#[must_use]
pub fn jit_stats() -> JitStats {
    #[cfg(feature = "jit")]
    {
        crate::jit::stats()
    }
    #[cfg(not(feature = "jit"))]
    {
        JitStats::default()
    }
}

/// Reset JIT diagnostics without discarding already compiled native code.
pub fn reset_jit_stats() {
    #[cfg(feature = "jit")]
    crate::jit::reset_stats();
}

const fn jit_is_available() -> bool {
    cfg!(feature = "jit") && jit_host_is_supported()
}

const fn jit_host_is_supported() -> bool {
    cfg!(any(target_arch = "aarch64", target_arch = "x86_64"))
}
