//! Static 6502 disassembly and conservative ROM control-flow analysis.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use nes_cartridge::{mapper40_prg_index, mmc1_prg_index, Cartridge, MapperState};
use nes_core::{decode_opcode, AddressMode, NesMachine, OpcodeInfo, Operation};

/// Confidence assigned to a code/data or decompiler inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Confidence {
    /// Derived from a vector or an explicitly supplied entry point.
    High,
    /// Derived by following a reachable direct control-flow edge.
    Medium,
    /// Derived from a heuristic sequential scan.
    Low,
}

/// A decoded instruction with source bytes and resolved control-flow target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedInstruction {
    /// CPU address of the opcode.
    pub address: u16,
    /// Raw opcode byte.
    pub opcode: u8,
    /// Raw opcode and operand bytes, zero-filled past the instruction length.
    pub raw_bytes: [u8; 3],
    /// Static opcode metadata.
    pub info: OpcodeInfo,
    /// Number of bytes occupied by the instruction.
    pub length: u8,
    /// Resolved relative or absolute control-flow target.
    pub target: Option<u16>,
    /// Human-readable assembly text.
    pub text: String,
}

/// A symbol and optional comment attached to a CPU address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    /// Symbol label.
    pub label: String,
    /// Optional user-provided comment.
    pub comment: Option<String>,
}

/// Parsed symbol table compatible with common FCEUX/Mesen text formats.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SymbolTable {
    labels: BTreeMap<u16, Symbol>,
}

impl SymbolTable {
    /// Insert or replace a symbol.
    pub fn insert(&mut self, address: u16, label: impl Into<String>) {
        self.labels.insert(
            address,
            Symbol {
                label: label.into(),
                comment: None,
            },
        );
    }

    /// Attach a comment to an existing or newly created symbol.
    pub fn set_comment(&mut self, address: u16, comment: impl Into<String>) {
        self.labels
            .entry(address)
            .or_insert_with(|| Symbol {
                label: format!("L{address:04X}"),
                comment: None,
            })
            .comment = Some(comment.into());
    }

    /// Look up a symbol by address.
    #[must_use]
    pub fn get(&self, address: u16) -> Option<&Symbol> {
        self.labels.get(&address)
    }

    /// Iterate symbols in ascending address order.
    pub fn iter(&self) -> impl Iterator<Item = (&u16, &Symbol)> {
        self.labels.iter()
    }

    fn label_or_address(&self, address: u16) -> String {
        self.get(address)
            .map_or_else(|| format!("0x{address:04X}"), |symbol| symbol.label.clone())
    }

    /// Parse a permissive FCEUX .nl-style symbol list.
    #[must_use]
    pub fn parse_fceux_nl(input: &str) -> Self {
        parse_symbol_lines(input)
    }

    /// Parse a permissive Mesen .dbg-style symbol list.
    #[must_use]
    pub fn parse_mesen_dbg(input: &str) -> Self {
        parse_symbol_lines(input)
    }
}

/// A basic block in a reachable control-flow graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    /// Start address.
    pub start: u16,
    /// Instructions in execution order.
    pub instructions: Vec<DecodedInstruction>,
    /// Confidence in the reachability inference.
    pub confidence: Confidence,
}

/// Edge type in a control-flow graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    /// Sequential fall-through.
    Fallthrough,
    /// Conditional branch.
    Branch,
    /// Direct jump.
    Jump,
    /// Subroutine call.
    Call,
    /// Indirect jump whose destination requires runtime state.
    Indirect,
    /// SMB1/SMB2J-style stack-table dispatch whose targets were read from the
    /// pointer table immediately following a `JSR` to the helper.
    StackTable,
}

/// Reachable control-flow graph for one NROM address space.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ControlFlowGraph {
    /// Blocks keyed by start address.
    pub blocks: BTreeMap<u16, BasicBlock>,
    /// Directed edges between block starts.
    pub edges: Vec<(u16, u16, EdgeKind)>,
}

/// Classification for a PRG byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteClassification {
    /// Executed as an opcode in the analyzed graph.
    Code,
    /// Reached as an operand of a decoded instruction.
    Operand,
    /// Not proven to be code by this analysis.
    Data,
}

/// A statically scanned absolute-indirect `JMP ($xxxx)` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectJumpSite {
    /// CPU address at which the opcode byte appears in the first PRG mapping.
    pub address: u16,
    /// Zero-page or RAM pointer address read by the 6502 at runtime.
    pub pointer: u16,
    /// Physical PRG-ROM byte offset containing the opcode when a banked mapper
    /// requires more context than the CPU address alone can provide.
    pub physical_prg_offset: Option<usize>,
}

/// A heuristic SMB1/SMB2J-style stack-table dispatch site.
///
/// The SMB1/SMB2J-compatible `JumpEngine` removes the return address of the
/// `JSR` that called it,
/// uses that address as the base of a following little-endian pointer table,
/// and finishes with `JMP ($0006)`. The table is data, not fall-through code.
/// This report is deliberately a low-level lead: a matching byte pattern and
/// PRG-looking targets do not prove that a particular runtime state selects a
/// target or that the dispatch is an ACE primitive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackTableDispatchSite {
    /// Address of the matched stack-table helper.
    pub helper_address: u16,
    /// Number of bytes in the matched helper sequence.
    pub helper_length: u8,
    /// Offset from the helper start to its terminal indirect `JMP`.
    pub helper_exit_offset: u8,
    /// Zero-page address holding the popped return/table pointer.
    pub table_pointer_address: u16,
    /// Zero-page address holding the selected target pointer.
    pub target_pointer_address: u16,
    /// Address of the direct `JSR` that calls the helper.
    pub call_address: u16,
    /// CPU address immediately after the `JSR`, where the pointer table starts.
    pub table_address: u16,
    /// Bounded PRG-looking little-endian pointer entries after the call.
    pub targets: Vec<u16>,
    /// Bounded raw little-endian pointer entries, including the first entry
    /// that is not statically mapped to cartridge PRG when one follows the
    /// PRG-looking prefix. This preserves an important diagnostic boundary:
    /// a table can intentionally dispatch outside cartridge PRG even though
    /// the following bytes are not valid static code targets.
    pub raw_targets: Vec<u16>,
    /// Physical PRG-ROM byte offset containing the caller. This is populated
    /// for banked mappers such as MMC1; flat NROM sites retain `None`.
    pub physical_prg_offset: Option<usize>,
}

/// Static analysis result with a graph, byte classification, and pseudo-source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisReport {
    /// Reachable control-flow graph.
    pub graph: ControlFlowGraph,
    /// Classification by CPU address.
    pub bytes: BTreeMap<u16, ByteClassification>,
    /// Confidence-labeled pseudo-source text.
    pub pseudo_source: String,
}

/// Decode one CPU address in the initial static PRG mapping.
pub fn decode_at(
    cartridge: &Cartridge,
    address: u16,
    symbols: &SymbolTable,
) -> Option<DecodedInstruction> {
    if !is_static_prg_address(cartridge, address) {
        return None;
    }
    decode_with_reader(address, symbols, |cpu_address| {
        prg_byte(cartridge, cpu_address)
    })
}

/// Decode one instruction using the loaded machine's current mapper state.
///
/// The ordinary [`decode_at`] function intentionally uses the initial static
/// mapping for ROM analysis. A live debugger must instead follow the selected
/// bank for MMC1 and Mapper 40; otherwise its source view can disagree with
/// the bytes the CPU is actually fetching.
#[must_use]
pub fn decode_at_machine(
    machine: &NesMachine,
    address: u16,
    symbols: &SymbolTable,
) -> Option<DecodedInstruction> {
    if !is_static_prg_address(&machine.cartridge, address) {
        return None;
    }
    decode_with_reader(address, symbols, |cpu_address| {
        mapped_prg_byte_with_mapper(&machine.cartridge, &machine.state.mapper, cpu_address)
    })
}

/// Decode one instruction from a contiguous CPU-addressed byte slice.
///
/// This is used for FDS file blocks after they have been loaded at the
/// address declared by their file header. It does not infer a BIOS, mapper,
/// interrupt vector, or runtime bank state.
#[must_use]
pub fn decode_bytes_at(
    bytes: &[u8],
    base_address: u16,
    address: u16,
    symbols: &SymbolTable,
) -> Option<DecodedInstruction> {
    if address < base_address {
        return None;
    }
    decode_with_reader(address, symbols, |cpu_address| {
        bytes
            .get(usize::from(cpu_address.checked_sub(base_address)?))
            .copied()
    })
}

fn decode_with_reader<F>(
    address: u16,
    symbols: &SymbolTable,
    mut read: F,
) -> Option<DecodedInstruction>
where
    F: FnMut(u16) -> Option<u8>,
{
    let opcode = read(address)?;
    let info = decode_opcode(opcode);
    let length = instruction_length(info.mode);
    let mut raw_bytes = [0u8; 3];
    for (index, byte) in raw_bytes.iter_mut().enumerate().take(usize::from(length)) {
        *byte = read(address.wrapping_add(u16::try_from(index).unwrap_or_default()))?;
    }
    let target = resolve_target(address, length, info.mode, raw_bytes);
    let text = format_instruction(address, raw_bytes, length, info, target, symbols);
    Some(DecodedInstruction {
        address,
        opcode,
        raw_bytes,
        info,
        length,
        target,
        text,
    })
}

/// Read a byte from the initial CPU PRG mapping used by the bounded static
/// analyzer. MMC1 starts in 16 KiB mode with bank zero at `$8000-$BFFF` and
/// the final PRG bank fixed at `$C000-$FFFF`; Mapper 40's `$C000-$DFFF` bank
/// is reported in its reset state (bank zero). Runtime bank changes remain a
/// separate dynamic trace concern.
#[must_use]
pub fn mapped_prg_byte(cartridge: &Cartridge, address: u16) -> Option<u8> {
    prg_byte(cartridge, address)
}

/// Read a byte from the currently selected mapper state.
#[must_use]
pub fn mapped_prg_byte_with_mapper(
    cartridge: &Cartridge,
    mapper: &MapperState,
    address: u16,
) -> Option<u8> {
    match mapper {
        MapperState::Mapper40 { prg_bank, .. } => mapper40_prg_index(address, *prg_bank, cartridge)
            .and_then(|index| cartridge.prg_rom.get(index).copied()),
        MapperState::Mmc1 {
            control, prg_bank, ..
        } => {
            if address < 0x8000 {
                return None;
            }
            cartridge
                .prg_rom
                .get(mmc1_prg_index(cartridge, address, *control, *prg_bank))
                .copied()
        }
        _ => mapped_prg_byte(cartridge, address),
    }
}

/// Sequentially disassemble a bounded initial CPU PRG range.
#[must_use]
pub fn disassemble(
    cartridge: &Cartridge,
    start: u16,
    instruction_limit: usize,
    symbols: &SymbolTable,
) -> Vec<DecodedInstruction> {
    let mut result = Vec::with_capacity(instruction_limit);
    let mut address = start;
    for _ in 0..instruction_limit {
        let Some(instruction) = decode_at(cartridge, address, symbols) else {
            break;
        };
        address = address.wrapping_add(u16::from(instruction.length));
        result.push(instruction);
    }
    result
}

/// Sequentially disassemble a bounded range using the machine's current
/// mapper state at every instruction boundary.
#[must_use]
pub fn disassemble_machine(
    machine: &NesMachine,
    start: u16,
    instruction_limit: usize,
    symbols: &SymbolTable,
) -> Vec<DecodedInstruction> {
    let mut result = Vec::with_capacity(instruction_limit);
    let mut address = start;
    for _ in 0..instruction_limit {
        let Some(instruction) = decode_at_machine(machine, address, symbols) else {
            break;
        };
        address = address.wrapping_add(u16::from(instruction.length));
        result.push(instruction);
    }
    result
}

/// Sequentially disassemble a bounded contiguous CPU-addressed byte slice.
#[must_use]
pub fn disassemble_bytes(
    bytes: &[u8],
    base_address: u16,
    start: u16,
    instruction_limit: usize,
    symbols: &SymbolTable,
) -> Vec<DecodedInstruction> {
    let mut result = Vec::with_capacity(instruction_limit);
    let mut address = start;
    for _ in 0..instruction_limit {
        let Some(instruction) = decode_bytes_at(bytes, base_address, address, symbols) else {
            break;
        };
        address = address.wrapping_add(u16::from(instruction.length));
        result.push(instruction);
    }
    result
}

/// Scan the physical PRG image for possible absolute-indirect jumps.
///
/// This is deliberately a heuristic surface report: SMB1 interleaves code,
/// tables, and compressed data, so an opcode-shaped byte is not proof that
/// the CPU executes it. Use [`build_cfg`] or runtime tracing to establish
/// reachability and dynamic destination state.
#[must_use]
pub fn scan_indirect_jumps(cartridge: &Cartridge) -> Vec<IndirectJumpSite> {
    if cartridge.header.mapper == 40 {
        return scan_mapper40_indirect_jumps(cartridge);
    }
    if cartridge.header.mapper == 1 {
        return scan_mmc1_indirect_jumps(cartridge);
    }
    if !matches!(cartridge.header.mapper, 0 | 3) {
        return Vec::new();
    }
    let scan_len = cartridge.prg_rom.len().min(0x8000);
    let mut sites = Vec::new();
    for offset in 0..scan_len.saturating_sub(2) {
        if cartridge.prg_rom[offset] != 0x6C {
            continue;
        }
        let Some(address_offset) = u16::try_from(offset).ok() else {
            continue;
        };
        let address = 0x8000_u16.wrapping_add(address_offset);
        let pointer =
            u16::from_le_bytes([cartridge.prg_rom[offset + 1], cartridge.prg_rom[offset + 2]]);
        sites.push(IndirectJumpSite {
            address,
            pointer,
            physical_prg_offset: None,
        });
    }
    sites
}

/// One byte of a [`StackDispatcher`] routine.
#[derive(Clone, Copy)]
enum DispatcherByte {
    /// A fixed opcode or operand.
    Fixed(u8),
    /// Zero-page address of the popped table pointer, plus an offset.
    Table(u8),
    /// Zero-page address of the selected target, plus an offset.
    Target(u8),
}

/// A subroutine that pops its own return address and uses it as the base of a
/// jump table stored right after the `JSR`.
///
/// Games place the two zero-page pointers wherever they like, so a shape
/// fixes the instructions and leaves those operands open.
#[derive(Clone, Copy)]
pub struct StackDispatcher {
    bytes: &'static [DispatcherByte],
}

/// Zero-page pointers used by one [`StackDispatcher`] routine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackDispatcherPointers {
    /// Address of the popped table pointer.
    pub table: u8,
    /// Address of the selected target.
    pub target: u8,
}

impl StackDispatcherPointers {
    /// Name the pointers of a routine. A one-pointer routine uses `table` for
    /// both.
    #[must_use]
    pub const fn new(table: u8, target: u8) -> Self {
        Self { table, target }
    }
}

impl StackDispatcher {
    /// Pops the pointer, then copies the selected entry to a second pointer.
    pub const TWO_POINTERS: Self = {
        use DispatcherByte::{Fixed, Table, Target};
        Self {
            bytes: &[
                Fixed(0x0A), // ASL A
                Fixed(0xA8), // TAY
                Fixed(0x68), // PLA
                Fixed(0x85), // STA table
                Table(0),
                Fixed(0x68), // PLA
                Fixed(0x85), // STA table+1
                Table(1),
                Fixed(0xC8), // INY
                Fixed(0xB1), // LDA (table),Y
                Table(0),
                Fixed(0x85), // STA target
                Target(0),
                Fixed(0xC8), // INY
                Fixed(0xB1), // LDA (table),Y
                Table(0),
                Fixed(0x85), // STA target+1
                Target(1),
                Fixed(0x6C), // JMP (target)
                Target(0),
                Fixed(0x00),
            ],
        }
    };

    /// Overwrites the popped pointer with the selected entry.
    pub const ONE_POINTER: Self = {
        use DispatcherByte::{Fixed, Table};
        Self {
            bytes: &[
                Fixed(0x0A), // ASL A
                Fixed(0xA8), // TAY
                Fixed(0xC8), // INY
                Fixed(0x68), // PLA
                Fixed(0x85), // STA table
                Table(0),
                Fixed(0x68), // PLA
                Fixed(0x85), // STA table+1
                Table(1),
                Fixed(0xB1), // LDA (table),Y
                Table(0),
                Fixed(0x48), // PHA
                Fixed(0xC8), // INY
                Fixed(0xB1), // LDA (table),Y
                Table(0),
                Fixed(0x85), // STA table+1
                Table(1),
                Fixed(0x68), // PLA
                Fixed(0x85), // STA table
                Table(0),
                Fixed(0x6C), // JMP (table)
                Table(0),
                Fixed(0x00),
            ],
        }
    };

    /// Length of the routine in bytes.
    #[must_use]
    pub const fn length(self) -> usize {
        self.bytes.len()
    }

    /// Offset of the final indirect jump.
    #[must_use]
    pub const fn exit_offset(self) -> usize {
        self.bytes.len() - 3
    }

    /// Assemble the routine for a pair of zero-page pointers.
    #[must_use]
    pub fn assemble(self, pointers: StackDispatcherPointers) -> Vec<u8> {
        self.bytes
            .iter()
            .map(|byte| match *byte {
                DispatcherByte::Fixed(value) => value,
                DispatcherByte::Table(offset) => pointers.table.wrapping_add(offset),
                DispatcherByte::Target(offset) => pointers.target.wrapping_add(offset),
            })
            .collect()
    }

    /// Match the routine at the start of `code` and return its pointers.
    #[must_use]
    pub fn matches(self, code: &[u8]) -> Option<StackDispatcherPointers> {
        let code = code.get(..self.bytes.len())?;
        let mut table = None;
        let mut target = None;
        for (&byte, &actual) in self.bytes.iter().zip(code) {
            let (found, base) = match byte {
                DispatcherByte::Fixed(expected) if expected == actual => continue,
                DispatcherByte::Fixed(_) => return None,
                DispatcherByte::Table(offset) => (&mut table, actual.wrapping_sub(offset)),
                DispatcherByte::Target(offset) => (&mut target, actual.wrapping_sub(offset)),
            };
            if *found.get_or_insert(base) != base {
                return None;
            }
        }
        let table = table?;
        Some(StackDispatcherPointers {
            table,
            target: target.unwrap_or(table),
        })
    }

    /// Find every copy of the routine in `code`, by offset.
    fn find_all(self, code: &[u8]) -> impl Iterator<Item = (usize, StackDispatcherPointers)> + '_ {
        code.windows(self.bytes.len())
            .enumerate()
            .filter_map(move |(offset, window)| Some((offset, self.matches(window)?)))
    }
}

/// Scan for stack-popping jump-table dispatchers and their direct callers.
///
/// The scan is intentionally narrow and heuristic. It recognizes the two
/// [`StackDispatcher`] shapes rather than trying to infer every possible 6502
/// dispatch idiom, then reads at most 32 adjacent PRG-looking pointer entries after a
/// `JSR` to that helper. Data bytes can still resemble code or pointers, so
/// callers must preserve the result's diagnostic status.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn scan_stack_table_dispatches(cartridge: &Cartridge) -> Vec<StackTableDispatchSite> {
    const MAX_TARGETS: usize = 32;
    if cartridge.header.mapper == 40 {
        return scan_mapper40_stack_table_dispatches(
            cartridge,
            StackDispatcher::TWO_POINTERS,
            MAX_TARGETS,
        );
    }
    if cartridge.header.mapper == 1 {
        let mut sites =
            scan_mmc1_stack_table_dispatches(cartridge, StackDispatcher::TWO_POINTERS, MAX_TARGETS);
        sites.extend(scan_mmc1_stack_table_dispatches(
            cartridge,
            StackDispatcher::ONE_POINTER,
            MAX_TARGETS,
        ));
        sites.sort_by_key(|site| {
            (
                site.physical_prg_offset.unwrap_or_default(),
                site.call_address,
                site.helper_length,
            )
        });
        return sites;
    }
    if cartridge.header.mapper != 0 {
        return Vec::new();
    }
    let prg = cartridge.prg_rom.as_slice();
    let shape = StackDispatcher::TWO_POINTERS;
    let helpers = shape
        .find_all(prg)
        .filter_map(|(offset, pointers)| {
            let offset = u16::try_from(offset).ok()?;
            Some((0x8000_u16.wrapping_add(offset), pointers))
        })
        .collect::<DispatcherMap>();
    if helpers.is_empty() {
        return Vec::new();
    }

    let mut sites = Vec::new();
    for (offset, window) in prg.windows(3).enumerate() {
        if window[0] != 0x20 {
            continue;
        }
        let helper_address = u16::from_le_bytes([window[1], window[2]]);
        let Some(&pointers) = helpers.get(&helper_address) else {
            continue;
        };
        let Some(call_address) = u16::try_from(offset)
            .ok()
            .map(|offset| 0x8000_u16.wrapping_add(offset))
        else {
            continue;
        };
        let table_offset = offset.saturating_add(3);
        let mut targets = Vec::new();
        let mut raw_targets = Vec::new();
        for entry_offset in (table_offset..prg.len().saturating_sub(1)).step_by(2) {
            if raw_targets.len() == MAX_TARGETS {
                break;
            }
            let target = u16::from_le_bytes([prg[entry_offset], prg[entry_offset + 1]]);
            raw_targets.push(target);
            if target < 0x8000 || prg_byte(cartridge, target).is_none() {
                break;
            }
            targets.push(target);
        }
        if raw_targets.is_empty() || targets.is_empty() {
            continue;
        }
        sites.push(StackTableDispatchSite {
            helper_address,
            helper_length: u8::try_from(shape.length()).unwrap_or_default(),
            helper_exit_offset: u8::try_from(shape.exit_offset()).unwrap_or_default(),
            table_pointer_address: u16::from(pointers.table),
            target_pointer_address: u16::from(pointers.target),
            call_address,
            table_address: call_address.wrapping_add(3),
            targets,
            raw_targets,
            physical_prg_offset: None,
        });
    }
    sites
}

fn scan_mapper40_stack_table_dispatches(
    cartridge: &Cartridge,
    shape: StackDispatcher,
    max_targets: usize,
) -> Vec<StackTableDispatchSite> {
    // Fixed banks plus the reset-state bank at $C000 are stable enough for a
    // bounded lead scan. Other runtime bank selections remain a separate
    // dynamic-trace concern and are deliberately not guessed here.
    const WINDOWS: [(u16, usize); 5] = [
        (0x6000, 6),
        (0x8000, 4),
        (0xA000, 5),
        (0xC000, 0),
        (0xE000, 7),
    ];
    let helpers = WINDOWS
        .iter()
        .flat_map(|(base, bank)| {
            let bank_start = bank * 0x2000;
            cartridge
                .prg_rom
                .get(bank_start..bank_start + 0x2000)
                .into_iter()
                .flat_map(move |bytes| {
                    shape.find_all(bytes).map(move |(offset, pointers)| {
                        let offset = u16::try_from(offset).unwrap_or_default();
                        (base.wrapping_add(offset), pointers)
                    })
                })
        })
        .collect::<DispatcherMap>();
    if helpers.is_empty() {
        return Vec::new();
    }

    let mut sites = Vec::new();
    for (base, bank) in WINDOWS {
        let bank_start = bank * 0x2000;
        let Some(bytes) = cartridge.prg_rom.get(bank_start..bank_start + 0x2000) else {
            continue;
        };
        for (offset, window) in bytes.windows(3).enumerate() {
            if window[0] != 0x20 {
                continue;
            }
            let helper_address = u16::from_le_bytes([window[1], window[2]]);
            let Some(&pointers) = helpers.get(&helper_address) else {
                continue;
            };
            let call_address = base.wrapping_add(u16::try_from(offset).unwrap_or_default());
            let table_address = call_address.wrapping_add(3);
            let mut targets = Vec::new();
            let mut raw_targets = Vec::new();
            for entry in 0..max_targets {
                let entry_address = table_address
                    .wrapping_add(u16::try_from(entry.saturating_mul(2)).unwrap_or_default());
                let Some(low) = mapped_prg_byte(cartridge, entry_address) else {
                    break;
                };
                let Some(high) = mapped_prg_byte(cartridge, entry_address.wrapping_add(1)) else {
                    break;
                };
                let target = u16::from_le_bytes([low, high]);
                raw_targets.push(target);
                if !is_static_prg_address(cartridge, target) {
                    break;
                }
                targets.push(target);
            }
            if !targets.is_empty() {
                sites.push(StackTableDispatchSite {
                    helper_address,
                    helper_length: u8::try_from(shape.length()).unwrap_or_default(),
                    helper_exit_offset: u8::try_from(shape.exit_offset()).unwrap_or_default(),
                    table_pointer_address: u16::from(pointers.table),
                    target_pointer_address: u16::from(pointers.target),
                    call_address,
                    table_address,
                    targets,
                    raw_targets,
                    physical_prg_offset: None,
                });
            }
        }
    }
    sites
}

/// Dispatcher routines by CPU address.
type DispatcherMap = BTreeMap<u16, StackDispatcherPointers>;

fn scan_mmc1_stack_table_dispatches(
    cartridge: &Cartridge,
    shape: StackDispatcher,
    max_targets: usize,
) -> Vec<StackTableDispatchSite> {
    let bank_count = cartridge.prg_rom.len() / 0x4000;
    if bank_count == 0 {
        return Vec::new();
    }
    let helpers = mmc1_dispatchers(cartridge, shape);
    if helpers.is_empty() {
        return Vec::new();
    }
    let mut sites = Vec::new();
    for bank in 0..bank_count {
        scan_mmc1_stack_table_window(
            cartridge,
            bank,
            0x8000,
            &helpers,
            max_targets,
            shape,
            &mut sites,
        );
    }
    // The last bank is permanently visible at `$C000-$FFFF` in the reset
    // configuration and remains a valid fixed-bank view after MMC1 writes.
    scan_mmc1_stack_table_window(
        cartridge,
        bank_count - 1,
        0xC000,
        &helpers,
        max_targets,
        shape,
        &mut sites,
    );
    sites
}

fn scan_mmc1_stack_table_window(
    cartridge: &Cartridge,
    bank: usize,
    cpu_base: u16,
    helpers: &DispatcherMap,
    max_targets: usize,
    shape: StackDispatcher,
    sites: &mut Vec<StackTableDispatchSite>,
) {
    let bank_start = bank.saturating_mul(0x4000);
    let Some(bytes) = cartridge.prg_rom.get(bank_start..bank_start + 0x4000) else {
        return;
    };
    for (offset, window) in bytes.windows(3).enumerate() {
        if window[0] != 0x20 {
            continue;
        }
        let helper_address = u16::from_le_bytes([window[1], window[2]]);
        let Some(&pointers) = helpers.get(&helper_address) else {
            continue;
        };
        let Ok(offset_u16) = u16::try_from(offset) else {
            continue;
        };
        let call_address = cpu_base.wrapping_add(offset_u16);
        let table_offset = offset.saturating_add(3);
        let mut targets = Vec::new();
        let mut raw_targets = Vec::new();
        for entry in 0..max_targets {
            let entry_offset = table_offset.saturating_add(entry.saturating_mul(2));
            if entry_offset.saturating_add(1) >= bytes.len() {
                break;
            }
            let target = u16::from_le_bytes([bytes[entry_offset], bytes[entry_offset + 1]]);
            raw_targets.push(target);
            if !is_static_prg_address(cartridge, target) {
                break;
            }
            targets.push(target);
        }
        if targets.is_empty() {
            continue;
        }
        sites.push(StackTableDispatchSite {
            helper_address,
            helper_length: u8::try_from(shape.length()).unwrap_or_default(),
            helper_exit_offset: u8::try_from(shape.exit_offset()).unwrap_or_default(),
            table_pointer_address: u16::from(pointers.table),
            target_pointer_address: u16::from(pointers.target),
            call_address,
            table_address: call_address.wrapping_add(3),
            targets,
            raw_targets,
            physical_prg_offset: Some(bank_start + offset),
        });
    }
}

fn mmc1_dispatchers(cartridge: &Cartridge, shape: StackDispatcher) -> DispatcherMap {
    let banks = cartridge.prg_rom.chunks_exact(0x4000);
    // Any bank can be switched in at $8000; the last one is fixed at $C000.
    let fixed = banks.clone().last().map(|bank| (0xC000_u16, bank));
    banks
        .map(|bank| (0x8000_u16, bank))
        .chain(fixed)
        .flat_map(|(base, bank)| {
            shape.find_all(bank).map(move |(offset, pointers)| {
                let offset = u16::try_from(offset).unwrap_or_default();
                (base.wrapping_add(offset), pointers)
            })
        })
        .collect()
}

/// Build a conservative reachable CFG from one or more CPU entry points.
#[must_use]
pub fn build_cfg(
    cartridge: &Cartridge,
    entry_points: &[u16],
    symbols: &SymbolTable,
) -> ControlFlowGraph {
    let mut graph = ControlFlowGraph::default();
    let stack_table_targets = scan_stack_table_dispatches(cartridge)
        .into_iter()
        .filter(|site| stack_site_is_in_initial_mapping(cartridge, site))
        .map(|site| (site.call_address, site.targets))
        .collect::<BTreeMap<_, _>>();
    let mut queue: VecDeque<(u16, Confidence)> = entry_points
        .iter()
        .copied()
        .map(|address| (address, Confidence::High))
        .collect();
    let mut queued = BTreeSet::new();

    while let Some((start, confidence)) = queue.pop_front() {
        if !queued.insert(start) || graph.blocks.contains_key(&start) {
            continue;
        }
        let mut block = BasicBlock {
            start,
            instructions: Vec::new(),
            confidence,
        };
        let mut address = start;
        for _ in 0..1024 {
            let Some(instruction) = decode_at(cartridge, address, symbols) else {
                break;
            };
            let next = address.wrapping_add(u16::from(instruction.length));
            let operation = instruction.info.operation;
            let target = instruction.target;
            let instruction_address = instruction.address;
            block.instructions.push(instruction);

            if matches!(
                operation,
                Operation::Rts | Operation::Rti | Operation::Brk | Operation::Kil
            ) {
                break;
            }

            if matches!(
                operation,
                Operation::Bcc
                    | Operation::Bcs
                    | Operation::Beq
                    | Operation::Bmi
                    | Operation::Bne
                    | Operation::Bpl
                    | Operation::Bvc
                    | Operation::Bvs
            ) {
                if let Some(target) = target {
                    graph.edges.push((start, target, EdgeKind::Branch));
                    queue.push_back((target, Confidence::Medium));
                }
                graph.edges.push((start, next, EdgeKind::Fallthrough));
                queue.push_back((next, Confidence::Medium));
                break;
            }

            if operation == Operation::Jmp {
                if let Some(target) = target {
                    graph.edges.push((start, target, EdgeKind::Jump));
                    queue.push_back((target, Confidence::Medium));
                } else {
                    graph.edges.push((start, next, EdgeKind::Indirect));
                }
                break;
            }

            if operation == Operation::Jsr {
                if let Some(target) = target {
                    graph.edges.push((start, target, EdgeKind::Call));
                    queue.push_back((target, Confidence::Medium));
                }
                if let Some(table_targets) = stack_table_targets.get(&instruction_address) {
                    for target in table_targets {
                        graph.edges.push((start, *target, EdgeKind::StackTable));
                        queue.push_back((*target, Confidence::Low));
                    }
                    // The helper consumes this JSR's return address. The
                    // bytes after the call are the selected pointer table,
                    // not instructions reached by ordinary fall-through.
                    break;
                }
            }

            address = next;
            if graph.blocks.contains_key(&address) {
                graph.edges.push((start, address, EdgeKind::Fallthrough));
                break;
            }
        }
        graph.blocks.insert(start, block);
    }
    graph
}

fn stack_site_is_in_initial_mapping(cartridge: &Cartridge, site: &StackTableDispatchSite) -> bool {
    if cartridge.header.mapper != 1 {
        return true;
    }
    let Some(physical_offset) = site.physical_prg_offset else {
        return true;
    };
    let bank_count = cartridge.prg_rom.len() / 0x4000;
    if bank_count == 0 {
        return false;
    }
    let initial_bank = if site.call_address < 0xC000 {
        0
    } else {
        bank_count - 1
    };
    physical_offset / 0x4000 == initial_bank
}

/// Analyze reachable code and render conservative pseudo-source.
#[must_use]
pub fn analyze(
    cartridge: &Cartridge,
    entry_points: &[u16],
    symbols: &SymbolTable,
) -> AnalysisReport {
    let graph = build_cfg(cartridge, entry_points, symbols);
    let mut bytes = BTreeMap::new();
    for block in graph.blocks.values() {
        for instruction in &block.instructions {
            bytes.insert(instruction.address, ByteClassification::Code);
            for offset in 1..instruction.length {
                bytes.insert(
                    instruction.address.wrapping_add(u16::from(offset)),
                    ByteClassification::Operand,
                );
            }
        }
    }
    let mut pseudo_source = String::new();
    for block in graph.blocks.values() {
        let label = symbols.get(block.start).map_or_else(
            || format!("L{:04X}", block.start),
            |symbol| symbol.label.clone(),
        );
        let _ = writeln!(
            pseudo_source,
            "{}:  ; confidence={:?}",
            label, block.confidence
        );
        for instruction in &block.instructions {
            let _ = writeln!(pseudo_source, "    {}", pseudo_line(instruction, symbols));
        }
        pseudo_source.push('\n');
    }
    AnalysisReport {
        graph,
        bytes,
        pseudo_source,
    }
}

fn instruction_length(mode: AddressMode) -> u8 {
    match mode {
        AddressMode::Implied | AddressMode::Accumulator => 1,
        AddressMode::Immediate
        | AddressMode::ZeroPage
        | AddressMode::ZeroPageX
        | AddressMode::ZeroPageY
        | AddressMode::Relative
        | AddressMode::IndexedIndirectX
        | AddressMode::IndirectIndexedY => 2,
        AddressMode::Absolute
        | AddressMode::AbsoluteX
        | AddressMode::AbsoluteY
        | AddressMode::Indirect => 3,
    }
}

/// Return whether an address belongs to the initial static PRG mapping.
///
/// Banked images retain a CPU-address PRG window even when the physical bank
/// is selected at runtime. The mapper state is carried separately wherever a
/// report needs to distinguish two physical bytes sharing one CPU address.
#[must_use]
pub fn is_static_prg_address(cartridge: &Cartridge, address: u16) -> bool {
    if cartridge.header.mapper == 40 {
        (0x6000..=0xFFFF).contains(&address)
    } else {
        address >= 0x8000
    }
}

fn prg_byte(cartridge: &Cartridge, address: u16) -> Option<u8> {
    if cartridge.prg_rom.is_empty() {
        return None;
    }
    if cartridge.header.mapper == 1 {
        let mapper = MapperState::from_cartridge(cartridge).ok()?;
        return mapped_prg_byte_with_mapper(cartridge, &mapper, address);
    }
    let index = if cartridge.header.mapper == 40 {
        mapper40_prg_index(address, 0, cartridge)?
    } else {
        if address < 0x8000 {
            return None;
        }
        let offset = usize::from(address - 0x8000);
        if cartridge.prg_rom.len() == 16 * 1024 {
            offset % (16 * 1024)
        } else {
            offset % cartridge.prg_rom.len()
        }
    };
    cartridge.prg_rom.get(index).copied()
}

fn scan_mapper40_indirect_jumps(cartridge: &Cartridge) -> Vec<IndirectJumpSite> {
    let mut sites = Vec::new();
    for address in 0x6000_u16..=0xFFFD {
        if prg_byte(cartridge, address) != Some(0x6C) {
            continue;
        }
        let Some(low) = prg_byte(cartridge, address.wrapping_add(1)) else {
            continue;
        };
        let Some(high) = prg_byte(cartridge, address.wrapping_add(2)) else {
            continue;
        };
        sites.push(IndirectJumpSite {
            address,
            pointer: u16::from_le_bytes([low, high]),
            physical_prg_offset: mapper40_prg_index(address, 0, cartridge),
        });
    }
    sites
}

fn scan_mmc1_indirect_jumps(cartridge: &Cartridge) -> Vec<IndirectJumpSite> {
    let bank_count = cartridge.prg_rom.len() / 0x4000;
    if bank_count == 0 {
        return Vec::new();
    }
    let mut sites = Vec::new();
    for bank in 0..bank_count {
        scan_mmc1_indirect_window(cartridge, bank, 0x8000, &mut sites);
    }
    // MMC1 mode 3, the reset mode used by this ROM, fixes the last bank at
    // `$C000-$FFFF`. It can also be selected into the switchable window, so
    // both CPU views are useful static evidence.
    scan_mmc1_indirect_window(cartridge, bank_count - 1, 0xC000, &mut sites);
    sites
}

fn scan_mmc1_indirect_window(
    cartridge: &Cartridge,
    bank: usize,
    cpu_base: u16,
    sites: &mut Vec<IndirectJumpSite>,
) {
    let bank_start = bank.saturating_mul(0x4000);
    let Some(bytes) = cartridge.prg_rom.get(bank_start..bank_start + 0x4000) else {
        return;
    };
    for offset in 0..bytes.len().saturating_sub(2) {
        if bytes[offset] != 0x6C {
            continue;
        }
        let Ok(offset_u16) = u16::try_from(offset) else {
            continue;
        };
        sites.push(IndirectJumpSite {
            address: cpu_base.wrapping_add(offset_u16),
            pointer: u16::from_le_bytes([bytes[offset + 1], bytes[offset + 2]]),
            physical_prg_offset: Some(bank_start + offset),
        });
    }
}

fn resolve_target(address: u16, length: u8, mode: AddressMode, raw_bytes: [u8; 3]) -> Option<u16> {
    match mode {
        AddressMode::Relative => {
            let next = address.wrapping_add(u16::from(length));
            Some(next.wrapping_add_signed(i16::from(i8::from_ne_bytes([raw_bytes[1]]))))
        }
        AddressMode::Absolute
            if matches!(
                decode_opcode(raw_bytes[0]).operation,
                Operation::Jmp | Operation::Jsr
            ) =>
        {
            Some(u16::from_le_bytes([raw_bytes[1], raw_bytes[2]]))
        }
        _ => None,
    }
}

fn format_instruction(
    address: u16,
    raw: [u8; 3],
    length: u8,
    info: OpcodeInfo,
    target: Option<u16>,
    symbols: &SymbolTable,
) -> String {
    let operand = match info.mode {
        AddressMode::Implied => String::new(),
        AddressMode::Accumulator => "A".to_string(),
        AddressMode::Immediate => format!("#0x{:02X}", raw[1]),
        AddressMode::ZeroPage => format!("0x{:02X}", raw[1]),
        AddressMode::ZeroPageX => format!("0x{:02X},X", raw[1]),
        AddressMode::ZeroPageY => format!("0x{:02X},Y", raw[1]),
        AddressMode::Relative => target.map_or_else(
            || format!("0x{:04X}", address.wrapping_add(u16::from(length))),
            |target| symbols.label_or_address(target),
        ),
        AddressMode::Absolute => format_absolute(raw, target, symbols),
        AddressMode::AbsoluteX => format!("0x{:04X},X", u16::from_le_bytes([raw[1], raw[2]])),
        AddressMode::AbsoluteY => format!("0x{:04X},Y", u16::from_le_bytes([raw[1], raw[2]])),
        AddressMode::Indirect => format!("(0x{:04X})", u16::from_le_bytes([raw[1], raw[2]])),
        AddressMode::IndexedIndirectX => format!("(0x{:02X},X)", raw[1]),
        AddressMode::IndirectIndexedY => format!("(0x{:02X}),Y", raw[1]),
    };
    if operand.is_empty() {
        info.mnemonic.to_string()
    } else {
        format!("{:<3} {}", info.mnemonic, operand)
    }
}

fn format_absolute(raw: [u8; 3], target: Option<u16>, symbols: &SymbolTable) -> String {
    let address = u16::from_le_bytes([raw[1], raw[2]]);
    if target.is_some() {
        symbols.label_or_address(address)
    } else {
        format!("0x{address:04X}")
    }
}

fn pseudo_line(instruction: &DecodedInstruction, symbols: &SymbolTable) -> String {
    let operand = instruction
        .text
        .split_once(' ')
        .map_or("", |(_, operand)| operand);
    match instruction.info.operation {
        Operation::Rts | Operation::Rti => "return;".to_string(),
        Operation::Jsr => format!(
            "call {};",
            instruction.target.map_or_else(
                || operand.to_string(),
                |target| symbols.label_or_address(target)
            )
        ),
        Operation::Jmp => format!(
            "goto {};",
            instruction.target.map_or_else(
                || operand.to_string(),
                |target| symbols.label_or_address(target)
            )
        ),
        Operation::Bcc
        | Operation::Bcs
        | Operation::Beq
        | Operation::Bmi
        | Operation::Bne
        | Operation::Bpl
        | Operation::Bvc
        | Operation::Bvs => format!("if ({}) goto {};", instruction.info.mnemonic, operand),
        _ => format!("{};", instruction.text),
    }
}

fn parse_symbol_lines(input: &str) -> SymbolTable {
    let mut symbols = SymbolTable::default();
    for line in input.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        let mut address = None;
        for token in line.split(|character: char| {
            character.is_whitespace() || matches!(character, ':' | '=' | ',')
        }) {
            let token = token.trim_start_matches(['$', '%']);
            let token = token.strip_prefix('P').unwrap_or(token);
            let token = token.strip_prefix('R').unwrap_or(token);
            if token.len() == 4 && token.chars().all(|character| character.is_ascii_hexdigit()) {
                address = u16::from_str_radix(token, 16).ok();
                if address.is_some() {
                    break;
                }
            }
        }
        let Some(address) = address else {
            continue;
        };
        let label = line
            .split(|character: char| {
                character.is_whitespace() || matches!(character, ':' | '=' | ',')
            })
            .rfind(|token| !token.is_empty())
            .unwrap_or("unnamed");
        if label != format!("{address:04X}") {
            symbols.insert(address, label);
        }
    }
    symbols
}
