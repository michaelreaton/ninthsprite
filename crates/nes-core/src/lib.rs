//! `nes-core`
//!
//! Fixed-layout deterministic NES state contracts, timing definitions, controller latching,
//! and replay metadata structures.

pub mod ace;
pub mod apu;
pub mod controller;
pub mod cpu;
pub mod execution;
pub mod fds;
#[cfg(feature = "jit")]
mod jit;
#[cfg(feature = "jit")]
mod jit_block;
pub mod machine;
pub mod ppu;
pub mod replay;
pub mod sprite_eval;
pub mod state;
pub mod timing;

pub use ace::{NromAceRamSegment, NromAceSeed, NromAceSeedError, NromAceSeedProvenance};
pub use apu::{ApuRegion, ApuState, DmcFetch, DmcRequest};
pub use controller::{ControllerButton, ControllerState, LegalityMode};
pub use cpu::{
    decode_opcode, AddressMode, Cpu, CpuBus, CpuStep, CpuVariant, OpcodeInfo, OpcodeKind, Operation,
};
pub use execution::{jit_stats, reset_jit_stats, ExecutionEngine, ExecutionEngineError, JitStats};
pub use fds::{
    FdsAddressRegion, FdsBusAccess, FdsEntryState, FdsInstructionResult, FdsMachine,
    FdsMachineError, FdsPpuReadEvidence, FDS_BIOS_END, FDS_BIOS_START, FDS_PRG_RAM_END,
    FDS_PRG_RAM_START, FDS_REGISTER_END, FDS_REGISTER_START,
};
pub use machine::{
    BusAccess, BusAccessKind, DmcTraceEvent, DmcTraceKind, FrameRunError, NesMachine,
};
pub use nes_cartridge::{MapperProfile, MapperState};
pub use ppu::{FrameBuffer, PpuPowerOnProfile, NTSC_PALETTE};
pub use replay::{
    FrameInput, InputAudit, InputViolation, RamInitMode, Replay, ReplayError, ReplayHeader,
    FCEUX_RESET_STARTUP_FRAMES, REPLAY_CONFIG_MAGIC, REPLAY_MAGIC, REPLAY_VERSION,
};
pub use state::{CpuState, NesState, PpuState};
pub use timing::{
    TimingState, MASTER_CYCLES_PER_CPU, MASTER_CYCLES_PER_PPU, NTSC_MASTER_CLOCK_HZ,
    POST_RENDER_SCANLINE, PPU_DOTS_PER_CPU_CYCLE, PPU_DOTS_PER_SCANLINE, PRE_RENDER_SCANLINE,
    SCANLINES_PER_NTSC_FRAME, SCREEN_HEIGHT, SCREEN_WIDTH, VBLANK_START_SCANLINE,
};
