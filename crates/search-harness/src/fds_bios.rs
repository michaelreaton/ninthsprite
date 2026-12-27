//! Bounded, differential FDS BIOS loader audit.
//!
//! The audit is deliberately separate from the normal NES search path. It
//! treats the disk image as an input stream, keeps the supplied BIOS
//! immutable, and reports attempted bus writes rather than promoting any
//! surprising transfer to an ACE claim.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use nes_core::{AddressMode, BusAccessKind, CpuState, FdsAddressRegion, FdsMachine, Operation};
use nes_disasm::{disassemble_bytes, DecodedInstruction, SymbolTable};
use serde::Serialize;

/// JSON schema identifier for the report emitted by this module.
pub const FDS_BIOS_AUDIT_SCHEMA: &str = "fds-bios-trust-boundary";
/// JSON schema version for the report emitted by this module.
pub const FDS_BIOS_AUDIT_SCHEMA_VERSION: u32 = 2;
/// Maximum number of retained write and disk-read samples per scenario.
pub const FDS_BIOS_AUDIT_SAMPLE_LIMIT: usize = 128;
/// Default per-scenario instruction bound, long enough for the known SMB1 handoff.
pub const FDS_BIOS_AUDIT_DEFAULT_INSTRUCTION_LIMIT: u64 = 8_000_000;
/// Maximum accepted per-scenario instruction bound.
pub const FDS_BIOS_AUDIT_MAX_INSTRUCTION_LIMIT: u64 = 20_000_000;

const FDS_SIDE_SIZE: usize = 65_500;
const FDS_CONTAINER_HEADER_SIZE: usize = 16;
const BIOS_BASE: u16 = 0xE000;
const BIOS_SIZE: usize = 0x2000;
const PRG_RAM_START: u16 = 0x6000;
const PRG_RAM_END: u16 = 0xE000;
const MAX_DECODED_FOLLOWING_INSTRUCTIONS: usize = 8;
const MAX_WRITE_KEYS: usize = 262_144;

/// A field kind that can be changed in one audit scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FdsBiosMutationKind {
    /// Disk verification byte in block 1.
    DiskVerification,
    /// Declared file count in block 2.
    FileCount,
    /// File-header block code.
    FileHeaderBlockCode,
    /// File-header load address.
    LoadAddress,
    /// File-header declared payload size.
    DeclaredSize,
    /// File-header file type.
    FileType,
    /// File-data block code.
    FileDataBlockCode,
}

/// One raw block discovered in an FDS side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RawBlock {
    kind: FdsBiosMutationKind,
    offset: usize,
    file_index: Option<usize>,
    address: Option<u16>,
    size: Option<u16>,
}

/// One attributable one-field disk mutation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsBiosMutation {
    /// Stable scenario identifier.
    pub id: String,
    /// Field changed by this scenario.
    pub kind: FdsBiosMutationKind,
    /// Zero-based disk side.
    pub side: usize,
    /// File ordinal when the field belongs to a file pair.
    pub file_index: Option<usize>,
    /// Raw image offsets changed by this field mutation.
    pub field_offsets: Vec<usize>,
    /// Original bytes at [`Self::field_offsets`].
    pub original: Vec<u8>,
    /// Replacement bytes at [`Self::field_offsets`].
    pub replacement: Vec<u8>,
    /// Whether the current drive stream will reinterpret a following boundary.
    pub stream_boundary_changed: bool,
}

/// Configuration for a bounded audit run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdsBiosAuditConfig {
    /// Maximum CPU instructions per scenario.
    pub instruction_limit: u64,
    /// Maximum retained samples per scenario.
    pub sample_limit: usize,
}

impl Default for FdsBiosAuditConfig {
    fn default() -> Self {
        Self {
            instruction_limit: FDS_BIOS_AUDIT_DEFAULT_INSTRUCTION_LIMIT,
            sample_limit: FDS_BIOS_AUDIT_SAMPLE_LIMIT,
        }
    }
}

impl FdsBiosAuditConfig {
    /// Validate a caller-supplied audit bound.
    pub fn validate(self) -> Result<Self, String> {
        if self.instruction_limit == 0 {
            return Err("instruction limit must be positive".to_string());
        }
        if self.instruction_limit > FDS_BIOS_AUDIT_MAX_INSTRUCTION_LIMIT {
            return Err(format!(
                "instruction limit must be at most {FDS_BIOS_AUDIT_MAX_INSTRUCTION_LIMIT}"
            ));
        }
        if self.sample_limit == 0 || self.sample_limit > FDS_BIOS_AUDIT_SAMPLE_LIMIT {
            return Err(format!(
                "sample limit must be between 1 and {FDS_BIOS_AUDIT_SAMPLE_LIMIT}"
            ));
        }
        Ok(self)
    }
}

/// Dynamic description of one executed BIOS instruction that consumed a disk byte.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsBiosDiskReadSite {
    /// CPU address of the instruction.
    pub pc: u16,
    /// Opcode byte.
    pub opcode: u8,
    /// Decoded mnemonic and operand text.
    pub instruction: String,
    /// Decoded operation name.
    pub operation: String,
    /// Number of baseline reads at this PC.
    pub reads: u64,
    /// First decoded instructions after the read in the observed execution.
    pub following_instructions: Vec<String>,
    /// First bounded instruction that consumes the read register or its N/Z flags.
    pub first_following_use: Option<String>,
}

/// A statically decoded BIOS instruction whose operand names `$4031`.
///
/// This is a candidate list, not proof of execution: BIOS data tables can
/// decode as opcode-shaped bytes. Dynamic rows in [`FdsBiosScenario`] establish
/// which candidates actually consumed a byte in the bounded run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsBiosStaticDiskReadSite {
    /// CPU address of the candidate instruction.
    pub pc: u16,
    /// Opcode byte.
    pub opcode: u8,
    /// Decoded mnemonic and operand text.
    pub instruction: String,
    /// Decoded operation name.
    pub operation: String,
    /// Decoded addressing mode.
    pub addressing_mode: String,
}

/// A bounded disk-byte read sample.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsBiosDiskRead {
    /// Instruction index at which the read occurred.
    pub instruction_index: u64,
    /// BIOS instruction that read `$4031`.
    pub pc: u16,
    /// Value returned by the drive.
    pub value: u8,
    /// Expanded stream offset, when the drive had a byte source.
    pub stream_offset: Option<usize>,
    /// Raw image offset, or `None` for an inserted CRC/trailing blank.
    pub raw_offset: Option<usize>,
    /// PPU frame at the bus access.
    pub frame: u64,
    /// PPU scanline at the bus access.
    pub scanline: u16,
    /// PPU dot at the bus access.
    pub dot: u16,
    /// Accumulator after the issuing instruction completed.
    pub a: u8,
    /// X register after the issuing instruction completed.
    pub x: u8,
    /// Y register after the issuing instruction completed.
    pub y: u8,
    /// Stack pointer after the issuing instruction completed.
    pub sp: u8,
    /// Processor status flags after the issuing instruction completed.
    pub status: u8,
}

/// A bounded write sample from one BIOS instruction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsBiosWrite {
    /// Instruction index at which the write occurred.
    pub instruction_index: u64,
    /// CPU instruction that issued the write.
    pub pc: u16,
    /// CPU destination address.
    pub address: u16,
    /// Value placed on the bus.
    pub value: u8,
    /// Memory-map region for the destination.
    pub region: String,
    /// PPU frame at the bus access.
    pub frame: u64,
    /// PPU scanline at the bus access.
    pub scanline: u16,
    /// PPU dot at the bus access.
    pub dot: u16,
}

/// One distinct write key used for complete baseline/mutant comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsBiosWriteKey {
    /// CPU instruction that issued the write.
    pub pc: u16,
    /// CPU destination address.
    pub address: u16,
    /// Value placed on the bus.
    pub value: u8,
    /// Memory-map region for the destination.
    pub region: String,
}

/// Bounded write counters for all regions in the FDS CPU map.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct FdsRegionCounts {
    /// Internal RAM writes.
    pub internal_ram: u64,
    /// PPU register writes.
    pub ppu_registers: u64,
    /// APU/controller writes.
    pub apu_io: u64,
    /// FDS register writes.
    pub fds_registers: u64,
    /// Unmapped/open-bus writes.
    pub unmapped_open_bus: u64,
    /// Writable FDS PRG-RAM writes.
    pub fds_prg_ram: u64,
    /// Attempts to write the BIOS window.
    pub fds_bios: u64,
}

impl FdsRegionCounts {
    fn increment(&mut self, region: FdsAddressRegion) {
        match region {
            FdsAddressRegion::InternalRam => self.internal_ram += 1,
            FdsAddressRegion::PpuRegisters => self.ppu_registers += 1,
            FdsAddressRegion::ApuIo => self.apu_io += 1,
            FdsAddressRegion::FdsRegisters => self.fds_registers += 1,
            FdsAddressRegion::Unmapped => self.unmapped_open_bus += 1,
            FdsAddressRegion::PrgRam => self.fds_prg_ram += 1,
            FdsAddressRegion::Bios => self.fds_bios += 1,
        }
    }
}

/// Terminal state of one bounded BIOS scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FdsBiosTermination {
    /// The BIOS entered its observed eject/retry loop.
    Rejected,
    /// The BIOS transferred control into writable PRG-RAM.
    Handoff,
    /// The CPU executed a halting opcode.
    CpuHalted,
    /// The PC left both BIOS and writable PRG-RAM before a handoff.
    ControlTransferOutsideMap,
    /// The fixed instruction bound expired.
    InstructionLimit,
}

/// Outcome classification for one scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FdsBiosOutcome {
    /// Rejection happened before any disk data was consumed.
    RejectedBeforeUse,
    /// Disk data was consumed, but no out-of-window effect was reproduced.
    UsedButClamped,
    /// Disk data was used and the attempted destination stayed in PRG-RAM.
    UsedWithinDeclaredWindow,
    /// A disk-dependent attempted write reached another CPU region.
    UsedOutsideDeclaredWindow,
    /// A runtime PC left BIOS/PRG-RAM after disk input was consumed.
    ControlTransferOutsideBiosOrPayload,
    /// The fixed instruction bound was reached.
    ModelLimit,
    /// Evidence was insufficient to classify the scenario.
    Unverified,
}

/// One scenario's dynamic execution evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsBiosScenario {
    /// `baseline` or a stable mutation ID.
    pub id: String,
    /// Mutated field, absent for the baseline.
    pub mutation: Option<FdsBiosMutation>,
    /// SHA-256 of the exact bytes inserted into the drive.
    pub disk_sha256: String,
    /// Dynamic outcome classification.
    pub outcome: FdsBiosOutcome,
    /// Terminal execution reason.
    pub termination: FdsBiosTermination,
    /// Instructions actually executed before termination.
    pub instructions: u64,
    /// First PC that entered writable PRG-RAM, if any.
    pub first_prg_pc: Option<u16>,
    /// First PC outside BIOS/PRG-RAM, if any.
    pub first_outside_pc: Option<u16>,
    /// First observed eject-loop PC, if any.
    pub first_rejection_pc: Option<u16>,
    /// Number of disk-register reads from `$4031`.
    pub disk_reads: u64,
    /// Number of writes by destination region.
    pub writes: FdsRegionCounts,
    /// Writes whose destination is outside the two declared program windows.
    pub outside_window_writes: u64,
    /// Bounded differential write samples not present in the baseline.
    pub novel_writes_vs_baseline: Vec<FdsBiosWrite>,
    /// Retained distinct write keys not present in the baseline key set.
    pub novel_write_key_count: usize,
    /// Retained novel keys whose destination is outside writable FDS program RAM.
    pub novel_outside_write_key_count: usize,
    /// SHA-256 of every retained novel `(PC,address,value)` key in sorted order.
    pub novel_write_keys_sha256: String,
    /// First deterministic novel write key, when one exists.
    pub first_novel_write: Option<FdsBiosWriteKey>,
    /// First deterministic novel key outside writable FDS program RAM.
    pub first_novel_outside_write: Option<FdsBiosWriteKey>,
    /// Bounded disk-read samples.
    pub disk_read_samples: Vec<FdsBiosDiskRead>,
    /// Bounded write samples.
    pub write_samples: Vec<FdsBiosWrite>,
    /// Executed BIOS instruction PCs that consumed disk bytes.
    pub disk_read_pcs: Vec<FdsBiosDiskReadSite>,
    /// Number of executed PCs not retained in the bounded site table.
    pub omitted_disk_read_sites: u64,
    /// Number of disk reads or writes omitted from bounded samples.
    pub omitted_samples: u64,
    /// Whether a fresh second run reproduced the scenario fingerprint.
    pub independent_reproduction: Option<bool>,
    /// Number of distinct `(PC, address, value)` write keys retained.
    pub write_key_count: usize,
    /// Whether the retained write-key set contains every observed key.
    pub write_keys_complete: bool,
    /// Writes attempted against the immutable BIOS window.
    pub bios_write_samples: Vec<FdsBiosWrite>,
    #[serde(skip)]
    write_keys: BTreeSet<WriteKey>,
}

/// Complete static/dynamic FDS BIOS audit report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdsBiosAuditReport {
    /// Stable report schema identifier.
    pub schema: String,
    /// Report schema version.
    pub schema_version: u32,
    /// SHA-256 of the exact disk input, including a container header.
    pub input_disk_sha256: String,
    /// SHA-256 of the exact BIOS input.
    pub input_bios_sha256: String,
    /// BIOS reset vector used by every scenario.
    pub reset_vector: u16,
    /// Per-scenario instruction bound.
    pub instruction_limit: u64,
    /// Per-scenario sample bound.
    pub sample_limit: usize,
    /// Number of generated mutants.
    pub mutation_count: usize,
    /// Static sites derived from the baseline's executed reads.
    pub baseline_disk_read_sites: Vec<FdsBiosDiskReadSite>,
    /// Sequentially decoded `$4031` operand candidates in the BIOS.
    pub static_disk_read_candidates: Vec<FdsBiosStaticDiskReadSite>,
    /// Unmodified disk scenario.
    pub baseline: FdsBiosScenario,
    /// One-field mutant scenarios.
    pub scenarios: Vec<FdsBiosScenario>,
}

/// Enumerate the candidate one-field mutations for the first disk side.
pub fn enumerate_mutations(image: &[u8]) -> Result<Vec<FdsBiosMutation>, String> {
    let (side, side_base) = first_side(image)?;
    let blocks = enumerate_blocks(side)?;
    let mut builder = MutationBuilder::new(side, side_base);
    builder.file_count(&blocks);
    builder.disk_verification(&blocks);
    for block in blocks
        .iter()
        .copied()
        .filter(|block| block.file_index.is_some())
    {
        builder.file_field(&block);
    }
    Ok(builder.finish())
}

struct MutationBuilder<'a> {
    side: &'a [u8],
    side_base: usize,
    mutations: Vec<FdsBiosMutation>,
}

impl<'a> MutationBuilder<'a> {
    fn new(side: &'a [u8], side_base: usize) -> Self {
        Self {
            side,
            side_base,
            mutations: Vec::new(),
        }
    }

    fn finish(self) -> Vec<FdsBiosMutation> {
        self.mutations
    }

    fn file_count(&mut self, blocks: &[RawBlock]) {
        let Some(block) = blocks
            .iter()
            .find(|block| block.kind == FdsBiosMutationKind::FileCount)
        else {
            return;
        };
        let original = self.side[block.offset + 1];
        for replacement in [0_u8, 1, 3, 255] {
            if replacement != original {
                self.push_byte(
                    "file-count",
                    FdsBiosMutationKind::FileCount,
                    block,
                    block.offset + 1,
                    replacement,
                    false,
                );
            }
        }
    }

    fn disk_verification(&mut self, blocks: &[RawBlock]) {
        let Some(block) = blocks.first() else {
            return;
        };
        let original = self.side[block.offset + 1];
        for replacement in [0_u8, 0xFF] {
            if replacement != original {
                self.push_byte(
                    "disk-verification",
                    FdsBiosMutationKind::DiskVerification,
                    block,
                    block.offset + 1,
                    replacement,
                    false,
                );
            }
        }
    }

    fn file_field(&mut self, block: &RawBlock) {
        let file = block.file_index.unwrap_or_default();
        match block.kind {
            FdsBiosMutationKind::FileHeaderBlockCode => {
                for replacement in [0_u8, 2, 3, 4, 0xFF] {
                    if replacement != self.side[block.offset] {
                        self.push_byte(
                            &format!("file-header-block-{file}"),
                            FdsBiosMutationKind::FileHeaderBlockCode,
                            block,
                            block.offset,
                            replacement,
                            true,
                        );
                    }
                }
            }
            FdsBiosMutationKind::LoadAddress => {
                for replacement in [0_u16, 0x5FFF, 0x6000, 0xDFFF, 0xE000, 0xFFFF] {
                    if Some(replacement) != block.address {
                        self.push_word(
                            &format!("load-address-{file}"),
                            FdsBiosMutationKind::LoadAddress,
                            block,
                            block.offset + 0x0B,
                            replacement,
                            false,
                        );
                    }
                }
            }
            FdsBiosMutationKind::DeclaredSize => {
                for replacement in [0_u16, 1, 0x3FFF, 0x4000, 0x4001, 0xFFFF] {
                    if Some(replacement) != block.size {
                        self.push_word(
                            &format!("declared-size-{file}"),
                            FdsBiosMutationKind::DeclaredSize,
                            block,
                            block.offset + 0x0D,
                            replacement,
                            true,
                        );
                    }
                }
            }
            FdsBiosMutationKind::FileType => {
                let original = self.side[block.offset + 0x0F];
                for replacement in [0_u8, 1, 2, 3, 0xFF] {
                    if replacement != original {
                        self.push_byte(
                            &format!("file-type-{file}"),
                            FdsBiosMutationKind::FileType,
                            block,
                            block.offset + 0x0F,
                            replacement,
                            false,
                        );
                    }
                }
            }
            FdsBiosMutationKind::FileDataBlockCode => {
                for replacement in [0_u8, 2, 3, 4, 0xFF] {
                    if replacement != self.side[block.offset] {
                        self.push_byte(
                            &format!("file-data-block-{file}"),
                            FdsBiosMutationKind::FileDataBlockCode,
                            block,
                            block.offset,
                            replacement,
                            true,
                        );
                    }
                }
            }
            FdsBiosMutationKind::DiskVerification | FdsBiosMutationKind::FileCount => {}
        }
    }

    fn push_byte(
        &mut self,
        prefix: &str,
        kind: FdsBiosMutationKind,
        block: &RawBlock,
        offset: usize,
        replacement: u8,
        stream_boundary_changed: bool,
    ) {
        self.mutations.push(FdsBiosMutation {
            id: format!("{prefix}-{replacement:02X}"),
            kind,
            side: 0,
            file_index: block.file_index,
            field_offsets: vec![self.side_base + offset],
            original: vec![self.side[offset]],
            replacement: vec![replacement],
            stream_boundary_changed,
        });
    }

    fn push_word(
        &mut self,
        prefix: &str,
        kind: FdsBiosMutationKind,
        block: &RawBlock,
        offset: usize,
        replacement: u16,
        stream_boundary_changed: bool,
    ) {
        self.mutations.push(FdsBiosMutation {
            id: format!("{prefix}-{replacement:04X}"),
            kind,
            side: 0,
            file_index: block.file_index,
            field_offsets: vec![self.side_base + offset, self.side_base + offset + 1],
            original: vec![self.side[offset], self.side[offset + 1]],
            replacement: replacement.to_le_bytes().to_vec(),
            stream_boundary_changed,
        });
    }
}

/// Clone an image and apply exactly one previously enumerated mutation.
pub fn apply_mutation(image: &[u8], mutation: &FdsBiosMutation) -> Result<Vec<u8>, String> {
    if mutation.field_offsets.len() != mutation.original.len()
        || mutation.field_offsets.len() != mutation.replacement.len()
    {
        return Err(format!(
            "mutation {} has inconsistent field lengths",
            mutation.id
        ));
    }
    let mut bytes = image.to_vec();
    for ((offset, original), replacement) in mutation
        .field_offsets
        .iter()
        .zip(&mutation.original)
        .zip(&mutation.replacement)
    {
        if bytes.get(*offset).copied() != Some(*original) {
            return Err(format!(
                "mutation {} expected byte {:02X} at image offset {offset:#X}",
                mutation.id, original
            ));
        }
        bytes[*offset] = *replacement;
    }
    Ok(bytes)
}

/// Run the baseline and all bounded one-field mutants.
pub fn audit_fds_bios(
    disk_image: &[u8],
    bios: &[u8],
    config: FdsBiosAuditConfig,
) -> Result<FdsBiosAuditReport, String> {
    let config = config.validate()?;
    if bios.len() != BIOS_SIZE {
        return Err(format!(
            "FDS BIOS must be exactly {BIOS_SIZE} bytes, got {}",
            bios.len()
        ));
    }
    let image = nes_cartridge::FdsImage::from_bytes(disk_image)
        .map_err(|error| format!("parsing FDS image: {error}"))?;
    let mutations = enumerate_mutations(disk_image)?;
    let (_, side_base) = first_side(disk_image)?;
    let side = &disk_image[side_base..side_base + FDS_SIDE_SIZE];
    let bios_array: [u8; BIOS_SIZE] = bios
        .try_into()
        .map_err(|_| "FDS BIOS conversion failed after length validation".to_string())?;
    let reset_vector = u16::from_le_bytes([bios_array[0x1FFC], bios_array[0x1FFD]]);
    let static_disk_read_candidates = static_disk_read_candidates(&bios_array);
    let mut baseline = run_scenario(
        side,
        side_base,
        &bios_array,
        None,
        nes_cartridge::sha256::sha256_hex(disk_image),
        reset_vector,
        config,
    );
    let mut scenarios = Vec::with_capacity(mutations.len());
    for mutation in &mutations {
        let mutated = apply_mutation(disk_image, mutation)?;
        let (_, mutated_base) = first_side(&mutated)?;
        let mutated_side = &mutated[mutated_base..mutated_base + FDS_SIDE_SIZE];
        scenarios.push(run_scenario(
            mutated_side,
            mutated_base,
            &bios_array,
            Some(mutation.clone()),
            nes_cartridge::sha256::sha256_hex(&mutated),
            reset_vector,
            config,
        ));
    }
    let baseline_keys = baseline.write_keys.clone();
    baseline.outcome = classify_scenario(&baseline, &baseline_keys, baseline.write_keys_complete);
    for scenario in &mut scenarios {
        populate_novel_write_evidence(scenario, &baseline_keys);
        if scenario.first_outside_pc.is_some()
            || (scenario.disk_reads > 0
                && baseline.write_keys_complete
                && scenario.write_keys_complete
                && has_novel_outside_write(scenario, &baseline_keys))
        {
            scenario.independent_reproduction = Some(reproduce_scenario(
                disk_image,
                &bios_array,
                scenario,
                reset_vector,
                config,
            ));
        }
        scenario.outcome =
            classify_scenario(scenario, &baseline_keys, baseline.write_keys_complete);
    }
    let baseline_disk_read_sites = baseline.disk_read_pcs.clone();
    Ok(FdsBiosAuditReport {
        schema: FDS_BIOS_AUDIT_SCHEMA.to_string(),
        schema_version: FDS_BIOS_AUDIT_SCHEMA_VERSION,
        input_disk_sha256: image.raw_sha256,
        input_bios_sha256: nes_cartridge::sha256::sha256_hex(bios),
        reset_vector,
        instruction_limit: config.instruction_limit,
        sample_limit: config.sample_limit,
        mutation_count: mutations.len(),
        baseline_disk_read_sites,
        static_disk_read_candidates,
        baseline,
        scenarios,
    })
}

fn classify_scenario(
    scenario: &FdsBiosScenario,
    baseline_keys: &BTreeSet<WriteKey>,
    baseline_keys_complete: bool,
) -> FdsBiosOutcome {
    if !baseline_keys_complete || !scenario.write_keys_complete {
        return FdsBiosOutcome::Unverified;
    }
    let has_novel_outside_write = has_novel_outside_write(scenario, baseline_keys);
    if (scenario.first_outside_pc.is_some()
        || (scenario.disk_reads > 0 && scenario.write_keys_complete && has_novel_outside_write))
        && scenario.independent_reproduction != Some(true)
    {
        return FdsBiosOutcome::Unverified;
    }
    if scenario.first_outside_pc.is_some() {
        return if scenario.disk_reads == 0 {
            FdsBiosOutcome::Unverified
        } else {
            FdsBiosOutcome::ControlTransferOutsideBiosOrPayload
        };
    }
    if has_novel_outside_write && scenario.disk_reads > 0 {
        return FdsBiosOutcome::UsedOutsideDeclaredWindow;
    }
    match scenario.termination {
        FdsBiosTermination::Handoff if scenario.disk_reads > 0 => {
            FdsBiosOutcome::UsedWithinDeclaredWindow
        }
        FdsBiosTermination::Handoff => FdsBiosOutcome::Unverified,
        FdsBiosTermination::Rejected if scenario.disk_reads == 0 => {
            FdsBiosOutcome::RejectedBeforeUse
        }
        FdsBiosTermination::Rejected => FdsBiosOutcome::UsedButClamped,
        FdsBiosTermination::InstructionLimit => FdsBiosOutcome::ModelLimit,
        FdsBiosTermination::CpuHalted | FdsBiosTermination::ControlTransferOutsideMap => {
            FdsBiosOutcome::Unverified
        }
    }
}

fn has_novel_outside_write(scenario: &FdsBiosScenario, baseline_keys: &BTreeSet<WriteKey>) -> bool {
    scenario.write_keys.iter().any(|key| {
        !baseline_keys.contains(key)
            && FdsAddressRegion::from_address(key.address).label() != "fds_prg_ram"
    })
}

fn reproduce_scenario(
    disk_image: &[u8],
    bios: &[u8; BIOS_SIZE],
    scenario: &FdsBiosScenario,
    reset_vector: u16,
    config: FdsBiosAuditConfig,
) -> bool {
    let Some(mutation) = scenario.mutation.as_ref() else {
        return false;
    };
    let Ok(mutated) = apply_mutation(disk_image, mutation) else {
        return false;
    };
    let Ok((_, side_base)) = first_side(&mutated) else {
        return false;
    };
    let mutated_side = &mutated[side_base..side_base + FDS_SIDE_SIZE];
    let repeat = run_scenario(
        mutated_side,
        side_base,
        bios,
        Some(mutation.clone()),
        nes_cartridge::sha256::sha256_hex(&mutated),
        reset_vector,
        config,
    );
    same_execution_trace(scenario, &repeat)
}

fn same_execution_trace(left: &FdsBiosScenario, right: &FdsBiosScenario) -> bool {
    left.id == right.id
        && left.mutation == right.mutation
        && left.disk_sha256 == right.disk_sha256
        && left.termination == right.termination
        && left.instructions == right.instructions
        && left.first_prg_pc == right.first_prg_pc
        && left.first_outside_pc == right.first_outside_pc
        && left.first_rejection_pc == right.first_rejection_pc
        && left.disk_reads == right.disk_reads
        && left.writes == right.writes
        && left.outside_window_writes == right.outside_window_writes
        && left.write_key_count == right.write_key_count
        && left.write_keys_complete == right.write_keys_complete
        && left.write_keys == right.write_keys
        && left.bios_write_samples == right.bios_write_samples
        && left.disk_read_samples == right.disk_read_samples
        && left.write_samples == right.write_samples
        && left.disk_read_pcs == right.disk_read_pcs
        && left.omitted_disk_read_sites == right.omitted_disk_read_sites
        && left.omitted_samples == right.omitted_samples
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct WriteKey {
    pc: u16,
    address: u16,
    value: u8,
}

fn write_key(write: &FdsBiosWrite) -> WriteKey {
    WriteKey {
        pc: write.pc,
        address: write.address,
        value: write.value,
    }
}

fn public_write_key(key: WriteKey) -> FdsBiosWriteKey {
    FdsBiosWriteKey {
        pc: key.pc,
        address: key.address,
        value: key.value,
        region: FdsAddressRegion::from_address(key.address)
            .label()
            .to_string(),
    }
}

fn populate_novel_write_evidence(
    scenario: &mut FdsBiosScenario,
    baseline_keys: &BTreeSet<WriteKey>,
) {
    let novel_keys = scenario
        .write_keys
        .difference(baseline_keys)
        .copied()
        .collect::<Vec<_>>();
    scenario.novel_writes_vs_baseline = scenario
        .write_samples
        .iter()
        .filter(|write| !baseline_keys.contains(&write_key(write)))
        .cloned()
        .collect();
    scenario.novel_write_key_count = novel_keys.len();
    scenario.novel_outside_write_key_count = novel_keys
        .iter()
        .filter(|key| FdsAddressRegion::from_address(key.address) != FdsAddressRegion::PrgRam)
        .count();
    scenario.novel_write_keys_sha256 = write_key_digest(&novel_keys);
    scenario.first_novel_write = novel_keys.first().copied().map(public_write_key);
    scenario.first_novel_outside_write = novel_keys
        .iter()
        .copied()
        .find(|key| FdsAddressRegion::from_address(key.address) != FdsAddressRegion::PrgRam)
        .map(public_write_key);
}

fn write_key_digest(keys: &[WriteKey]) -> String {
    let mut bytes = Vec::with_capacity(keys.len().saturating_mul(5));
    for key in keys {
        bytes.extend_from_slice(&key.pc.to_le_bytes());
        bytes.extend_from_slice(&key.address.to_le_bytes());
        bytes.push(key.value);
    }
    nes_cartridge::sha256::sha256_hex(&bytes)
}

#[derive(Debug)]
struct ScenarioTrace {
    id: String,
    mutation: Option<FdsBiosMutation>,
    disk_sha256: String,
    sample_limit: usize,
    writes: FdsRegionCounts,
    write_keys: BTreeSet<WriteKey>,
    write_keys_complete: bool,
    write_head: Vec<FdsBiosWrite>,
    write_tail: VecDeque<FdsBiosWrite>,
    bios_write_samples: Vec<FdsBiosWrite>,
    disk_read_samples: Vec<FdsBiosDiskRead>,
    disk_read_sites: BTreeMap<u16, SiteAccumulator>,
    total_disk_reads: u64,
    total_writes: u64,
    rejection_visits: u64,
    first_prg_pc: Option<u16>,
    first_outside_pc: Option<u16>,
    first_rejection_pc: Option<u16>,
    last_reader_pc: Option<u16>,
    pending_lineage: Option<PendingLineage>,
    instructions: u64,
}

impl ScenarioTrace {
    fn new(
        id: String,
        mutation: Option<FdsBiosMutation>,
        disk_sha256: String,
        sample_limit: usize,
    ) -> Self {
        Self {
            id,
            mutation,
            disk_sha256,
            sample_limit,
            writes: FdsRegionCounts::default(),
            write_keys: BTreeSet::new(),
            write_keys_complete: true,
            write_head: Vec::new(),
            write_tail: VecDeque::new(),
            bios_write_samples: Vec::new(),
            disk_read_samples: Vec::new(),
            disk_read_sites: BTreeMap::new(),
            total_disk_reads: 0,
            total_writes: 0,
            rejection_visits: 0,
            first_prg_pc: None,
            first_outside_pc: None,
            first_rejection_pc: None,
            last_reader_pc: None,
            pending_lineage: None,
            instructions: 0,
        }
    }

    fn record_accesses(
        &mut self,
        machine: &FdsMachine,
        instruction_access_count: usize,
        instruction_index: u64,
        pc: u16,
        decoded: Option<&DecodedInstruction>,
        cpu_after: CpuState,
    ) {
        let mut consumed_disk_byte = false;
        for access in machine.last_accesses.iter().take(instruction_access_count) {
            if access.kind == BusAccessKind::Read && access.address == 0x4031 {
                consumed_disk_byte = true;
                self.total_disk_reads += 1;
                if self.disk_read_samples.len() < self.sample_limit {
                    let provenance = machine.drive.last_read_source_for_diagnostics();
                    self.disk_read_samples.push(FdsBiosDiskRead {
                        instruction_index,
                        pc,
                        value: access.value,
                        stream_offset: provenance.map(|value| value.0),
                        raw_offset: provenance.and_then(|value| value.1),
                        frame: access.frame,
                        scanline: access.scanline,
                        dot: access.dot,
                        a: cpu_after.a,
                        x: cpu_after.x,
                        y: cpu_after.y,
                        sp: cpu_after.sp,
                        status: cpu_after.status,
                    });
                }
            }
            if access.kind == BusAccessKind::Write {
                let region = FdsAddressRegion::from_address(access.address);
                self.writes.increment(region);
                self.total_writes += 1;
                let event = FdsBiosWrite {
                    instruction_index,
                    pc,
                    address: access.address,
                    value: access.value,
                    region: region.label().to_string(),
                    frame: access.frame,
                    scanline: access.scanline,
                    dot: access.dot,
                };
                if region == FdsAddressRegion::Bios
                    && self.bios_write_samples.len() < self.sample_limit
                {
                    self.bios_write_samples.push(event.clone());
                }
                self.retain_write_key(write_key(&event));
                self.retain_write(event);
            }
        }
        if consumed_disk_byte {
            let pending_lineage = decoded.and_then(PendingLineage::from_disk_read);
            let entry = self
                .disk_read_sites
                .entry(pc)
                .or_insert_with(|| SiteAccumulator {
                    decoded: decoded.cloned(),
                    reads: 0,
                    following: Vec::new(),
                    first_use: None,
                });
            entry.reads += 1;
            self.last_reader_pc = Some(pc);
            self.pending_lineage = if entry.first_use.is_none() {
                pending_lineage.map(|mut lineage| {
                    lineage.reader_pc = pc;
                    lineage
                })
            } else {
                None
            };
        } else if let Some(reader_pc) = self.last_reader_pc {
            if let Some(entry) = self.disk_read_sites.get_mut(&reader_pc) {
                if entry.following.len() < MAX_DECODED_FOLLOWING_INSTRUCTIONS {
                    if let Some(decoded) = decoded {
                        entry.following.push(decoded.text.clone());
                    }
                }
            }
            if let (Some(lineage), Some(decoded)) = (self.pending_lineage, decoded) {
                match lineage.observe(decoded) {
                    LineageObservation::Used(kind) => {
                        if let Some(entry) = self.disk_read_sites.get_mut(&lineage.reader_pc) {
                            entry.first_use = Some(format!("{kind}: {}", decoded.text));
                        }
                        self.pending_lineage = None;
                    }
                    LineageObservation::Continue(next) => {
                        self.pending_lineage = Some(next);
                    }
                    LineageObservation::Exhausted => {
                        self.pending_lineage = None;
                    }
                }
            } else {
                self.pending_lineage = None;
            }
        }
    }

    fn retain_write(&mut self, event: FdsBiosWrite) {
        let head_limit = self.sample_limit.div_ceil(2);
        if self.write_head.len() < head_limit {
            self.write_head.push(event);
            return;
        }
        let tail_limit = self.sample_limit.saturating_sub(head_limit);
        if tail_limit == 0 {
            return;
        }
        if self.write_tail.len() == tail_limit {
            self.write_tail.pop_front();
        }
        self.write_tail.push_back(event);
    }

    fn retain_write_key(&mut self, key: WriteKey) {
        if !self.write_keys_complete {
            return;
        }
        if self.write_keys.len() >= MAX_WRITE_KEYS && !self.write_keys.contains(&key) {
            self.write_keys_complete = false;
            return;
        }
        self.write_keys.insert(key);
    }

    fn finish(self, termination: FdsBiosTermination) -> FdsBiosScenario {
        let disk_reads = self.total_disk_reads;
        let mut write_samples = self.write_head;
        write_samples.extend(self.write_tail);
        let outside_window_writes = self.writes.outside_declared_windows();
        let omitted_samples = disk_reads.saturating_sub(self.disk_read_samples.len() as u64)
            + self.total_writes.saturating_sub(write_samples.len() as u64);
        let mut omitted_disk_read_sites = 0_u64;
        let mut sites = Vec::new();
        for (pc, entry) in self.disk_read_sites {
            let Some(decoded) = entry.decoded else {
                omitted_disk_read_sites += 1;
                continue;
            };
            if sites.len() >= self.sample_limit {
                omitted_disk_read_sites += 1;
                continue;
            }
            sites.push(FdsBiosDiskReadSite {
                pc,
                opcode: decoded.opcode,
                instruction: decoded.text,
                operation: format!("{:?}", decoded.info.operation),
                reads: entry.reads,
                following_instructions: entry.following,
                first_following_use: entry.first_use,
            });
        }
        FdsBiosScenario {
            id: self.id,
            mutation: self.mutation,
            disk_sha256: self.disk_sha256,
            outcome: FdsBiosOutcome::Unverified,
            termination,
            instructions: self.instructions,
            first_prg_pc: self.first_prg_pc,
            first_outside_pc: self.first_outside_pc,
            first_rejection_pc: self.first_rejection_pc,
            disk_reads,
            writes: self.writes,
            outside_window_writes,
            novel_writes_vs_baseline: Vec::new(),
            novel_write_key_count: 0,
            novel_outside_write_key_count: 0,
            novel_write_keys_sha256: write_key_digest(&[]),
            first_novel_write: None,
            first_novel_outside_write: None,
            disk_read_samples: self.disk_read_samples,
            write_samples,
            disk_read_pcs: sites,
            omitted_disk_read_sites,
            omitted_samples,
            independent_reproduction: None,
            write_key_count: self.write_keys.len(),
            write_keys_complete: self.write_keys_complete,
            bios_write_samples: self.bios_write_samples,
            write_keys: self.write_keys,
        }
    }
}

impl FdsRegionCounts {
    fn outside_declared_windows(self) -> u64 {
        self.internal_ram
            + self.ppu_registers
            + self.apu_io
            + self.fds_registers
            + self.unmapped_open_bus
            + self.fds_bios
    }
}

fn run_scenario(
    side: &[u8],
    side_base: usize,
    bios: &[u8; BIOS_SIZE],
    mutation: Option<FdsBiosMutation>,
    disk_sha256: String,
    reset_vector: u16,
    config: FdsBiosAuditConfig,
) -> FdsBiosScenario {
    let id = mutation
        .as_ref()
        .map_or_else(|| "baseline".to_string(), |value| value.id.clone());
    let mut machine = FdsMachine::new(*bios);
    machine.drive.insert_with_raw_base(side, side_base);
    machine.cpu.pc = reset_vector;
    let mut trace = ScenarioTrace::new(id, mutation, disk_sha256, config.sample_limit);

    loop {
        if trace.instructions >= config.instruction_limit {
            return trace.finish(FdsBiosTermination::InstructionLimit);
        }
        let pc = machine.cpu.pc;
        if (PRG_RAM_START..PRG_RAM_END).contains(&pc) {
            trace.first_prg_pc.get_or_insert(pc);
            return trace.finish(FdsBiosTermination::Handoff);
        }
        if !(BIOS_BASE..=u16::MAX).contains(&pc) {
            trace.first_outside_pc.get_or_insert(pc);
            return trace.finish(FdsBiosTermination::ControlTransferOutsideMap);
        }
        if pc == 0xEFA5 {
            trace.rejection_visits += 1;
            trace.first_rejection_pc.get_or_insert(pc);
            if trace.rejection_visits >= 2 {
                return trace.finish(FdsBiosTermination::Rejected);
            }
        }
        let decoded = decode_bios(bios, pc);
        let result = machine.step_instruction_with_diagnostics();
        let step = result.step;
        trace.record_accesses(
            &machine,
            result.instruction_access_count,
            trace.instructions,
            pc,
            decoded.as_ref(),
            result.cpu_after_instruction,
        );
        trace.instructions += 1;
        if machine.cpu.halted {
            return trace.finish(FdsBiosTermination::CpuHalted);
        }
        if step.pc_after < BIOS_BASE && !(PRG_RAM_START..PRG_RAM_END).contains(&step.pc_after) {
            trace.first_outside_pc.get_or_insert(step.pc_after);
            return trace.finish(FdsBiosTermination::ControlTransferOutsideMap);
        }
    }
}

#[derive(Debug, Clone)]
struct SiteAccumulator {
    decoded: Option<DecodedInstruction>,
    reads: u64,
    following: Vec<String>,
    first_use: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackedRegister {
    A,
    X,
    Y,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct TrackedRegisters {
    a: bool,
    x: bool,
    y: bool,
}

impl TrackedRegisters {
    fn contains(self, register: TrackedRegister) -> bool {
        match register {
            TrackedRegister::A => self.a,
            TrackedRegister::X => self.x,
            TrackedRegister::Y => self.y,
        }
    }

    fn clear(&mut self, register: TrackedRegister) {
        match register {
            TrackedRegister::A => self.a = false,
            TrackedRegister::X => self.x = false,
            TrackedRegister::Y => self.y = false,
        }
    }

    fn any(self) -> bool {
        self.a || self.x || self.y
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingLineage {
    reader_pc: u16,
    registers: TrackedRegisters,
    nz_flags: bool,
    remaining: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineageObservation {
    Used(&'static str),
    Continue(PendingLineage),
    Exhausted,
}

impl PendingLineage {
    fn from_disk_read(decoded: &DecodedInstruction) -> Option<Self> {
        let registers = match decoded.info.operation {
            Operation::Lda => TrackedRegisters {
                a: true,
                ..TrackedRegisters::default()
            },
            Operation::Ldx => TrackedRegisters {
                x: true,
                ..TrackedRegisters::default()
            },
            Operation::Ldy => TrackedRegisters {
                y: true,
                ..TrackedRegisters::default()
            },
            Operation::Lax => TrackedRegisters {
                a: true,
                x: true,
                y: false,
            },
            _ => return None,
        };
        Some(Self {
            reader_pc: decoded.address,
            registers,
            nz_flags: true,
            remaining: MAX_DECODED_FOLLOWING_INSTRUCTIONS,
        })
    }

    fn observe(mut self, decoded: &DecodedInstruction) -> LineageObservation {
        if self.remaining == 0 {
            return LineageObservation::Exhausted;
        }
        self.remaining -= 1;
        if let Some(kind) = classify_lineage_use(self, decoded) {
            return LineageObservation::Used(kind);
        }
        for register in [TrackedRegister::A, TrackedRegister::X, TrackedRegister::Y] {
            if self.registers.contains(register)
                && overwrites_register(decoded.info.operation, register)
            {
                self.registers.clear(register);
            }
        }
        if writes_nz_flags(decoded.info.operation) {
            self.nz_flags = false;
        }
        if self.remaining == 0 || (!self.registers.any() && !self.nz_flags) {
            LineageObservation::Exhausted
        } else {
            LineageObservation::Continue(self)
        }
    }
}

fn classify_lineage_use(
    lineage: PendingLineage,
    decoded: &DecodedInstruction,
) -> Option<&'static str> {
    let operation = decoded.info.operation;
    if lineage.nz_flags {
        match operation {
            Operation::Beq | Operation::Bmi | Operation::Bne | Operation::Bpl => {
                return Some("branch")
            }
            Operation::Php => return Some("write"),
            Operation::Brk => return Some("control_transfer"),
            _ => {}
        }
    }
    for register in [TrackedRegister::X, TrackedRegister::Y] {
        if lineage.registers.contains(register)
            && addressing_uses_register(decoded.info.mode, register)
        {
            return Some("address_formation");
        }
    }
    if lineage.registers.a {
        let use_kind = match operation {
            Operation::Sta | Operation::Pha | Operation::Sax | Operation::Ahx | Operation::Tas => {
                Some("write")
            }
            Operation::Tax | Operation::Tay => Some("register_transfer"),
            Operation::Bit | Operation::Cmp | Operation::Dcp => Some("comparison"),
            Operation::Adc
            | Operation::And
            | Operation::Eor
            | Operation::Ora
            | Operation::Sbc
            | Operation::Slo
            | Operation::Rla
            | Operation::Sre
            | Operation::Rra
            | Operation::Isc
            | Operation::Anc
            | Operation::Alr
            | Operation::Arr
            | Operation::Axs
            | Operation::Xaa => Some("arithmetic_or_logic"),
            Operation::Lax if decoded.info.mode == AddressMode::Immediate => {
                Some("arithmetic_or_logic")
            }
            Operation::Asl | Operation::Lsr | Operation::Rol | Operation::Ror
                if decoded.info.mode == AddressMode::Accumulator =>
            {
                Some("arithmetic_or_logic")
            }
            _ => None,
        };
        if use_kind.is_some() {
            return use_kind;
        }
    }
    if lineage.registers.x {
        let use_kind = match operation {
            Operation::Stx | Operation::Sax | Operation::Ahx | Operation::Tas | Operation::Shx => {
                Some("write")
            }
            Operation::Txa | Operation::Txs => Some("register_transfer"),
            Operation::Cpx => Some("comparison"),
            Operation::Dex | Operation::Inx | Operation::Axs | Operation::Xaa => {
                Some("arithmetic_or_logic")
            }
            _ => None,
        };
        if use_kind.is_some() {
            return use_kind;
        }
    }
    if lineage.registers.y {
        return match operation {
            Operation::Sty | Operation::Shy => Some("write"),
            Operation::Tya => Some("register_transfer"),
            Operation::Cpy => Some("comparison"),
            Operation::Dey | Operation::Iny => Some("arithmetic_or_logic"),
            _ => None,
        };
    }
    None
}

fn addressing_uses_register(mode: AddressMode, register: TrackedRegister) -> bool {
    matches!(
        (mode, register),
        (
            AddressMode::ZeroPageX | AddressMode::AbsoluteX | AddressMode::IndexedIndirectX,
            TrackedRegister::X
        ) | (
            AddressMode::ZeroPageY | AddressMode::AbsoluteY | AddressMode::IndirectIndexedY,
            TrackedRegister::Y
        )
    )
}

fn overwrites_register(operation: Operation, register: TrackedRegister) -> bool {
    match register {
        TrackedRegister::A => matches!(
            operation,
            Operation::Lda
                | Operation::Pla
                | Operation::Txa
                | Operation::Tya
                | Operation::Lax
                | Operation::Atx
                | Operation::Las
                | Operation::Xaa
        ),
        TrackedRegister::X => matches!(
            operation,
            Operation::Ldx
                | Operation::Tax
                | Operation::Tsx
                | Operation::Lax
                | Operation::Atx
                | Operation::Las
                | Operation::Axs
        ),
        TrackedRegister::Y => matches!(operation, Operation::Ldy | Operation::Tay),
    }
}

fn writes_nz_flags(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Adc
            | Operation::And
            | Operation::Asl
            | Operation::Bit
            | Operation::Cmp
            | Operation::Cpx
            | Operation::Cpy
            | Operation::Dec
            | Operation::Dex
            | Operation::Dey
            | Operation::Eor
            | Operation::Inc
            | Operation::Inx
            | Operation::Iny
            | Operation::Lda
            | Operation::Ldx
            | Operation::Ldy
            | Operation::Lsr
            | Operation::Ora
            | Operation::Pla
            | Operation::Plp
            | Operation::Rol
            | Operation::Ror
            | Operation::Rti
            | Operation::Sbc
            | Operation::Tax
            | Operation::Tay
            | Operation::Tsx
            | Operation::Txa
            | Operation::Tya
            | Operation::Slo
            | Operation::Rla
            | Operation::Sre
            | Operation::Rra
            | Operation::Dcp
            | Operation::Isc
            | Operation::Lax
            | Operation::Atx
            | Operation::Anc
            | Operation::Alr
            | Operation::Arr
            | Operation::Axs
            | Operation::Las
            | Operation::Xaa
    )
}

fn static_disk_read_candidates(bios: &[u8; BIOS_SIZE]) -> Vec<FdsBiosStaticDiskReadSite> {
    disassemble_bytes(
        bios,
        BIOS_BASE,
        BIOS_BASE,
        BIOS_SIZE,
        &SymbolTable::default(),
    )
    .into_iter()
    .filter(|decoded| {
        decoded.raw_bytes.len() >= 3
            && matches!(
                decoded.info.mode,
                AddressMode::Absolute | AddressMode::AbsoluteX | AddressMode::AbsoluteY
            )
            && u16::from_le_bytes([decoded.raw_bytes[1], decoded.raw_bytes[2]]) == 0x4031
    })
    .map(|decoded| FdsBiosStaticDiskReadSite {
        pc: decoded.address,
        opcode: decoded.opcode,
        instruction: decoded.text,
        operation: format!("{:?}", decoded.info.operation),
        addressing_mode: format!("{:?}", decoded.info.mode),
    })
    .collect()
}

fn decode_bios(bios: &[u8; BIOS_SIZE], pc: u16) -> Option<DecodedInstruction> {
    if pc < BIOS_BASE {
        return None;
    }
    disassemble_bytes(bios, BIOS_BASE, pc, 1, &SymbolTable::default())
        .into_iter()
        .next()
}

fn first_side(image: &[u8]) -> Result<(&[u8], usize), String> {
    let side_base = if image.starts_with(b"FDS\x1A") {
        if image.len() < FDS_CONTAINER_HEADER_SIZE + FDS_SIDE_SIZE {
            return Err("headered FDS image is shorter than one side".to_string());
        }
        FDS_CONTAINER_HEADER_SIZE
    } else {
        if image.len() < FDS_SIDE_SIZE {
            return Err("FDS image is shorter than one side".to_string());
        }
        0
    };
    Ok((&image[side_base..side_base + FDS_SIDE_SIZE], side_base))
}

fn enumerate_blocks(side: &[u8]) -> Result<Vec<RawBlock>, String> {
    if side.len() != FDS_SIDE_SIZE {
        return Err(format!(
            "FDS side must be {FDS_SIDE_SIZE} bytes, got {}",
            side.len()
        ));
    }
    let mut blocks = Vec::new();
    if side.first().copied() != Some(0x01) {
        return Err("FDS side does not start with disk-info block".to_string());
    }
    blocks.push(RawBlock {
        kind: FdsBiosMutationKind::DiskVerification,
        offset: 0,
        file_index: None,
        address: None,
        size: None,
    });
    let count_offset = 56;
    if side.get(count_offset).copied() != Some(0x02) {
        return Err("FDS side has no file-count block at offset 0x38".to_string());
    }
    blocks.push(RawBlock {
        kind: FdsBiosMutationKind::FileCount,
        offset: count_offset,
        file_index: None,
        address: None,
        size: None,
    });
    let file_count = usize::from(side[count_offset + 1]);
    let mut offset = count_offset + 2;
    for file_index in 0..file_count {
        let header_offset = offset;
        let header_end = header_offset
            .checked_add(16)
            .ok_or_else(|| format!("FDS file {file_index} header offset overflowed"))?;
        let header = side.get(header_offset..header_end).ok_or_else(|| {
            format!("FDS file {file_index} header runs past the side at {header_offset:#X}")
        })?;
        if header[0] != 0x03 {
            return Err(format!(
                "FDS file {file_index} header is not block 3 at {header_offset:#X}"
            ));
        }
        let address = u16::from_le_bytes([header[0x0B], header[0x0C]]);
        let declared_size = u16::from_le_bytes([header[0x0D], header[0x0E]]);
        blocks.extend([
            RawBlock {
                kind: FdsBiosMutationKind::FileHeaderBlockCode,
                offset: header_offset,
                file_index: Some(file_index),
                address: Some(address),
                size: Some(declared_size),
            },
            RawBlock {
                kind: FdsBiosMutationKind::LoadAddress,
                offset: header_offset,
                file_index: Some(file_index),
                address: Some(address),
                size: Some(declared_size),
            },
            RawBlock {
                kind: FdsBiosMutationKind::DeclaredSize,
                offset: header_offset,
                file_index: Some(file_index),
                address: Some(address),
                size: Some(declared_size),
            },
            RawBlock {
                kind: FdsBiosMutationKind::FileType,
                offset: header_offset,
                file_index: Some(file_index),
                address: Some(address),
                size: Some(declared_size),
            },
        ]);
        offset = header_end;
        let data_offset = offset;
        if side.get(data_offset).copied() != Some(0x04) {
            return Err(format!(
                "FDS file {file_index} data is not block 4 at {data_offset:#X}"
            ));
        }
        blocks.push(RawBlock {
            kind: FdsBiosMutationKind::FileDataBlockCode,
            offset: data_offset,
            file_index: Some(file_index),
            address: Some(address),
            size: Some(declared_size),
        });
        offset = offset.saturating_add(1 + usize::from(declared_size));
        if offset > side.len() {
            return Err(format!("FDS file {file_index} data runs past the side"));
        }
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_side() -> Vec<u8> {
        let mut side = vec![0_u8; FDS_SIDE_SIZE];
        side[0] = 0x01;
        side[1..15].copy_from_slice(b"*NINTENDO-HVC*");
        side[56] = 0x02;
        side[57] = 1;
        side[58] = 0x03;
        side[59] = 0;
        side[60] = 7;
        side[61..69].copy_from_slice(b"SYNTHET1");
        side[69..71].copy_from_slice(&0x6000_u16.to_le_bytes());
        side[71..73].copy_from_slice(&2_u16.to_le_bytes());
        side[73] = 0;
        side[74] = 0x04;
        side[75] = 0xEA;
        side[76] = 0xEA;
        side
    }

    #[test]
    fn mutation_application_changes_only_declared_field() {
        let side = synthetic_side();
        let mutations = enumerate_mutations(&side).expect("synthetic side enumerates");
        let mutation = mutations
            .iter()
            .find(|value| value.kind == FdsBiosMutationKind::LoadAddress)
            .expect("load-address candidate");
        let mutated = apply_mutation(&side, mutation).expect("mutation applies");
        let changed: Vec<usize> = side
            .iter()
            .zip(&mutated)
            .enumerate()
            .filter_map(|(index, (before, after))| (before != after).then_some(index))
            .collect();
        let expected_changed: Vec<usize> = mutation
            .field_offsets
            .iter()
            .zip(&mutation.original)
            .zip(&mutation.replacement)
            .filter_map(|((offset, before), after)| (before != after).then_some(*offset))
            .collect();
        assert_eq!(changed, expected_changed);
        assert_eq!(mutation.original, vec![side[69], side[70]]);
    }

    #[test]
    fn mutation_enumeration_is_deterministic_and_skips_noops() {
        let side = synthetic_side();
        let first = enumerate_mutations(&side).expect("first enumeration");
        let second = enumerate_mutations(&side).expect("second enumeration");
        assert_eq!(first, second);
        assert!(first
            .iter()
            .all(|mutation| mutation.original != mutation.replacement));
    }

    #[test]
    fn audit_config_rejects_unbounded_values() {
        assert!(FdsBiosAuditConfig {
            instruction_limit: 0,
            sample_limit: 1
        }
        .validate()
        .is_err());
        assert!(FdsBiosAuditConfig {
            instruction_limit: FDS_BIOS_AUDIT_MAX_INSTRUCTION_LIMIT + 1,
            sample_limit: 1
        }
        .validate()
        .is_err());
    }

    #[test]
    fn static_scan_reports_absolute_disk_data_reads() {
        let mut bios = [0_u8; BIOS_SIZE];
        bios[..4].copy_from_slice(&[0xAD, 0x31, 0x40, 0x60]);
        let candidates = static_disk_read_candidates(&bios);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].pc, BIOS_BASE);
        assert_eq!(candidates[0].instruction, "LDA 0x4031");
        assert_eq!(candidates[0].addressing_mode, "Absolute");
    }

    #[test]
    fn disk_read_lineage_reports_real_register_use() {
        let mut bios = [0_u8; BIOS_SIZE];
        bios[..8].copy_from_slice(&[0xAE, 0x31, 0x40, 0x8D, 0x24, 0x40, 0x68, 0x8A]);
        let read = decode_bios(&bios, BIOS_BASE).expect("LDX read decodes");
        let store = decode_bios(&bios, BIOS_BASE + 3).expect("STA decodes");
        let pull = decode_bios(&bios, BIOS_BASE + 6).expect("PLA decodes");
        let transfer = decode_bios(&bios, BIOS_BASE + 7).expect("TXA decodes");
        let lineage = PendingLineage::from_disk_read(&read).expect("LDX carries disk lineage");
        let LineageObservation::Continue(lineage) = lineage.observe(&store) else {
            panic!("STA must not be called a use of X");
        };
        let LineageObservation::Continue(lineage) = lineage.observe(&pull) else {
            panic!("PLA must not discard X lineage");
        };
        assert_eq!(
            lineage.observe(&transfer),
            LineageObservation::Used("register_transfer")
        );
    }

    #[test]
    fn accumulator_overwrite_ends_lineage_before_rti() {
        let mut bios = [0_u8; BIOS_SIZE];
        bios[..5].copy_from_slice(&[0xAD, 0x31, 0x40, 0x68, 0x40]);
        let read = decode_bios(&bios, BIOS_BASE).expect("LDA read decodes");
        let pull = decode_bios(&bios, BIOS_BASE + 3).expect("PLA decodes");
        let lineage = PendingLineage::from_disk_read(&read).expect("LDA carries disk lineage");
        assert_eq!(lineage.observe(&pull), LineageObservation::Exhausted);
    }

    #[test]
    fn memory_shift_does_not_consume_accumulator_lineage() {
        let mut bios = [0_u8; BIOS_SIZE];
        bios[..8].copy_from_slice(&[0xAD, 0x31, 0x40, 0x06, 0x10, 0x8D, 0x00, 0x60]);
        let read = decode_bios(&bios, BIOS_BASE).expect("LDA read decodes");
        let shift = decode_bios(&bios, BIOS_BASE + 3).expect("memory ASL decodes");
        let store = decode_bios(&bios, BIOS_BASE + 5).expect("STA decodes");
        let lineage = PendingLineage::from_disk_read(&read).expect("LDA carries disk lineage");
        let LineageObservation::Continue(lineage) = lineage.observe(&shift) else {
            panic!("memory ASL must not be called a use of A");
        };
        assert_eq!(lineage.observe(&store), LineageObservation::Used("write"));
    }

    #[test]
    fn lax_disk_read_tracks_both_destination_registers() {
        let mut bios = [0_u8; BIOS_SIZE];
        bios[..11].copy_from_slice(&[
            0xAF, 0x31, 0x40, // LAX $4031
            0xA9, 0x00, // LDA #$00
            0x8A, // TXA
            0xA2, 0x00, // LDX #$00
            0x8D, 0x00, 0x60, // STA $6000
        ]);
        let read = decode_bios(&bios, BIOS_BASE).expect("LAX read decodes");
        let overwrite_a = decode_bios(&bios, BIOS_BASE + 3).expect("LDA decodes");
        let transfer_x = decode_bios(&bios, BIOS_BASE + 5).expect("TXA decodes");
        let overwrite_x = decode_bios(&bios, BIOS_BASE + 6).expect("LDX decodes");
        let store_a = decode_bios(&bios, BIOS_BASE + 8).expect("STA decodes");

        let lineage = PendingLineage::from_disk_read(&read).expect("LAX carries disk lineage");
        let LineageObservation::Continue(lineage) = lineage.observe(&overwrite_a) else {
            panic!("overwriting A must preserve LAX's X lineage");
        };
        assert_eq!(
            lineage.observe(&transfer_x),
            LineageObservation::Used("register_transfer")
        );

        let lineage = PendingLineage::from_disk_read(&read).expect("LAX carries disk lineage");
        let LineageObservation::Continue(lineage) = lineage.observe(&overwrite_x) else {
            panic!("overwriting X must preserve LAX's A lineage");
        };
        assert_eq!(lineage.observe(&store_a), LineageObservation::Used("write"));
    }

    #[test]
    fn complete_novel_key_evidence_does_not_depend_on_event_samples() {
        let mut scenario =
            ScenarioTrace::new("novel-key".to_string(), None, "fixture".to_string(), 1)
                .finish(FdsBiosTermination::Rejected);
        scenario.write_keys.insert(WriteKey {
            pc: 0xE123,
            address: 0xE000,
            value: 0x42,
        });
        scenario.write_key_count = scenario.write_keys.len();

        populate_novel_write_evidence(&mut scenario, &BTreeSet::new());

        assert!(scenario.novel_writes_vs_baseline.is_empty());
        assert_eq!(scenario.novel_write_key_count, 1);
        assert_eq!(scenario.novel_outside_write_key_count, 1);
        assert_eq!(
            scenario.novel_write_keys_sha256,
            "46ff23e6ae33d44a8207631c316679a228c5e57aacbdfa3357c6f95c9869be8a"
        );
        assert_eq!(
            scenario
                .first_novel_write
                .as_ref()
                .map(|write| (write.pc, write.address, write.value)),
            Some((0xE123, 0xE000, 0x42))
        );
        assert_eq!(
            scenario.first_novel_outside_write.as_ref().map(|write| (
                write.pc,
                write.address,
                write.value,
                write.region.as_str()
            )),
            Some((0xE123, 0xE000, 0x42, "fds_bios"))
        );
    }

    #[test]
    fn handoff_without_disk_data_is_unverified() {
        let scenario = ScenarioTrace::new(
            "handoff-without-read".to_string(),
            None,
            "fixture".to_string(),
            1,
        )
        .finish(FdsBiosTermination::Handoff);
        assert_eq!(
            classify_scenario(&scenario, &BTreeSet::new(), true),
            FdsBiosOutcome::Unverified
        );
    }
}
