//! Explicit, opt-in ACE research fixtures for immutable NROM cartridges.
//!
//! A clean-reset NROM cartridge cannot execute bytes written into its
//! cartridge address space. Published cartridge-swap/stale-RAM experiments
//! begin from a different machine state, so this module makes that boundary
//! explicit instead of weakening the normal reset or debugger contracts.

use crate::state::{CpuState, NesState};

/// Provenance attached to an explicitly seeded NROM ACE state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NromAceSeedProvenance {
    /// Diagnostic state reconstructed from a pre-seeded/stale-RAM experiment.
    PreseededCartridgeSwap,
}

impl NromAceSeedProvenance {
    /// Stable machine-readable provenance label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PreseededCartridgeSwap => "preseeded_cartridge_swap_diagnostic",
        }
    }
}

/// One additional internal-RAM segment supplied by a stale-RAM fixture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NromAceRamSegment {
    /// First internal-RAM address receiving the segment.
    pub address: u16,
    /// Bytes copied into internal RAM before execution.
    pub bytes: Vec<u8>,
}

/// CPU and memory bytes supplied by an ACE research fixture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NromAceSeed {
    /// Exact CPU register/counter state at the first seeded instruction.
    pub cpu: CpuState,
    /// First internal-RAM address receiving the supplied instruction bytes.
    pub payload_address: u16,
    /// Instruction/data bytes to copy into internal RAM before execution.
    pub payload: Vec<u8>,
    /// Additional discontiguous internal-RAM bytes such as a seeded RTI stack.
    pub additional_ram: Vec<NromAceRamSegment>,
    /// CPU data-bus value used when the seeded path enters unmapped/open-bus
    /// space.
    pub cpu_open_bus: u8,
    /// Why this state is being supplied instead of reached from clean reset.
    pub provenance: NromAceSeedProvenance,
}

impl NromAceSeed {
    /// Construct a deterministic pre-seeded cartridge-swap fixture.
    #[must_use]
    pub fn preseeded(entry_pc: u16, payload_address: u16, payload: Vec<u8>) -> Self {
        let mut cpu = CpuState::power_on();
        cpu.pc = entry_pc;
        Self {
            cpu,
            payload_address,
            payload,
            additional_ram: Vec::new(),
            cpu_open_bus: 0,
            provenance: NromAceSeedProvenance::PreseededCartridgeSwap,
        }
    }

    /// Add a discontiguous internal-RAM segment to the diagnostic seed.
    pub fn add_ram_segment(&mut self, address: u16, bytes: Vec<u8>) {
        self.additional_ram
            .push(NromAceRamSegment { address, bytes });
    }
}

/// Setup errors for an explicit NROM ACE seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NromAceSeedError {
    /// The supplied cartridge is not mapper 0/NROM.
    UnsupportedMapper(u16),
    /// A zero-byte seed cannot establish an executable surface.
    EmptyPayload,
    /// The payload would leave the mirrored internal-RAM CPU window.
    PayloadOutsideInternalRam {
        /// First address that would receive the payload.
        address: u16,
        /// Number of bytes in the payload.
        size: usize,
    },
}

impl std::fmt::Display for NromAceSeedError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedMapper(mapper) => {
                write!(
                    formatter,
                    "NROM ACE seed requires mapper 0, got mapper {mapper}"
                )
            }
            Self::EmptyPayload => formatter.write_str("NROM ACE seed payload is empty"),
            Self::PayloadOutsideInternalRam { address, size } => write!(
                formatter,
                "NROM ACE seed at ${address:04X} with {size} bytes leaves internal RAM"
            ),
        }
    }
}

impl std::error::Error for NromAceSeedError {}

/// Validate and install a seed into the mutable portion of a NES state.
pub(crate) fn apply_nrom_seed(
    state: &mut NesState,
    mapper: u16,
    seed: &NromAceSeed,
) -> Result<(), NromAceSeedError> {
    if mapper != 0 {
        return Err(NromAceSeedError::UnsupportedMapper(mapper));
    }
    if seed.payload.is_empty() {
        return Err(NromAceSeedError::EmptyPayload);
    }
    if !mirrored_internal_ram_range_is_valid(seed.payload_address, seed.payload.len()) {
        return Err(NromAceSeedError::PayloadOutsideInternalRam {
            address: seed.payload_address,
            size: seed.payload.len(),
        });
    }
    for segment in &seed.additional_ram {
        if segment.bytes.is_empty() {
            continue;
        }
        if !mirrored_internal_ram_range_is_valid(segment.address, segment.bytes.len()) {
            return Err(NromAceSeedError::PayloadOutsideInternalRam {
                address: segment.address,
                size: segment.bytes.len(),
            });
        }
    }
    copy_mirrored_internal_ram(&mut state.ram, seed.payload_address, &seed.payload);
    for segment in &seed.additional_ram {
        if segment.bytes.is_empty() {
            continue;
        }
        copy_mirrored_internal_ram(&mut state.ram, segment.address, &segment.bytes);
    }
    state.cpu = seed.cpu;
    state.cpu_open_bus = seed.cpu_open_bus;
    Ok(())
}

fn mirrored_internal_ram_range_is_valid(address: u16, size: usize) -> bool {
    let start = usize::from(address);
    start < 0x2000 && size <= 0x2000 - start
}

fn copy_mirrored_internal_ram(ram: &mut [u8; 0x0800], address: u16, bytes: &[u8]) {
    for (offset, byte) in bytes.iter().copied().enumerate() {
        let cpu_address = usize::from(address) + offset;
        ram[cpu_address & 0x07FF] = byte;
    }
}
