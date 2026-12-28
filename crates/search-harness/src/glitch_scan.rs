//! General static scanner for RAM-buffer overflows, unguarded dispatch tables,
//! and multi-hop memory-corruption chains on 6502 NES ROMs.
//!
//! Unlike [`crate::write_surface`]'s ROM-table check (which intentionally skips
//! addresses below cartridge ROM), this module analyzes indexed writes into
//! internal RAM (`$0000-$07FF`), recovers full inline dispatch tables without
//! stopping at the first non-PRG entry, traces dispatch selectors past
//! non-accumulator-clobbering instructions, and links unbounded RAM writes to
//! downstream index variables and dispatch selectors.
//!
//! No game-specific addresses, symbols, or tables appear anywhere in this
//! module. Every buffer boundary, index variable, and dispatch site is derived
//! from the decoded instruction stream of the supplied ROM.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::Serialize;

use crate::prg_decode::{
    decode_with_discovery, find_inline_table_dispatchers, ram_alias, read_inline_table, render,
    Decoded, EntryPoint, Insn, Mode, PrgImage,
};
use crate::value_range::{
    analyse_registers_interprocedural, is_memory_store, AbVal, Regs, A, X, Y,
};

/// Stable JSON schema identifier for the static RAM-glitch scan.
pub const GLITCH_SCAN_SCHEMA: &str = "nes-glitch-scan";

/// Current schema version for [`GlitchScanReport`].
pub const GLITCH_SCAN_SCHEMA_VERSION: u32 = 1;

/// Maximum chain depth for multi-hop write -> index/selector paths.
const MAX_CORRUPTION_CHAIN_HOPS: usize = 4;

/// How an indexed RAM store obtains its index register.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IndexOrigin {
    /// Loaded from a specific internal-RAM cell (`ldx $addr`, `ldy $addr`, or
    /// `lda $addr; tax/tay`).
    RamCell {
        /// Canonical internal-RAM address (`$0000-$07FF`).
        address: u16,
        /// Whether any writer of this cell is an unguarded increment/addition
        /// accumulator (e.g., `inc cell`, `adc #k; sta cell`).
        has_accumulator_writer: bool,
        /// Whether another unbounded RAM store can overlap this cell.
        reachable_by_unbounded_store: bool,
        /// Largest direct value proved across all writers, if finite.
        proven_direct_max: Option<u16>,
    },
    /// Driven by an `inx`/`iny`/`dex`/`dey` counter loop with no proven upper
    /// bound below the buffer extent.
    UnboundedLoop {
        /// Address of the increment/decrement instruction.
        step_pc: u16,
    },
    /// Comes from an arithmetic expression, caller, or decoder root with no
    /// proven upper bound below the buffer extent.
    UnprovenRegister,
}

/// Addressing wrap model for an indexed RAM store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RamAddressingKind {
    /// Absolute indexed (`base,x` or `base,y`): spans `base..base+255` linearly
    /// (mirrored mod `$0800`).
    AbsoluteLinear,
    /// Zero-page indexed (`$zp,x` or `$zp,y`): wraps mod 256 inside page zero.
    ZeroPageWrap,
}

/// One indexed RAM store whose index is not proved to stay inside its inferred
/// buffer extent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UnsafeRamStore {
    /// Instruction address in the mapped CPU view.
    pub pc: u16,
    /// Physical PRG-ROM byte offset, when available.
    pub physical_prg_offset: Option<usize>,
    /// Disassembled instruction text.
    pub instruction: String,
    /// Canonical internal-RAM base address (`$0000-$07FF`).
    pub base: u16,
    /// Index register (`"X"` or `"Y"`).
    pub index_register: &'static str,
    /// Linear vs zero-page-wrapping addressing.
    pub addressing: RamAddressingKind,
    /// Distance in bytes from `base` to the nearest distinct RAM variable or
    /// buffer boundary inferred from the ROM.
    pub inferred_extent: u16,
    /// Next distinct RAM boundary address after `base`, if any.
    pub boundary_address: Option<u16>,
    /// Upper bound proved by the register value-set fixpoint, if `< 255`.
    pub proven_register_max: Option<u16>,
    /// How the index register is produced.
    pub index_origin: IndexOrigin,
    /// Adjacent RAM cells beyond `inferred_extent` that are themselves used as
    /// index variables for other unsafe stores or as dispatch selectors.
    pub high_value_spill_targets: Vec<u16>,
    /// True when the index comes from an unguarded accumulator RAM cell, a
    /// corruptible RAM cell, or an unbounded scan loop (highest confidence).
    pub confirmed_unbounded_index: bool,
    /// True when the index origin is an unbounded loop or a dedicated RAM index
    /// variable (not a heavily shared zero-page scratch temporary).
    pub uses_dedicated_index: bool,
    /// Smallest effective index offset required to spill onto any high-value
    /// target (watched index cell, dispatch selector, or indirect jump pointer).
    pub min_high_value_spill_offset: Option<u16>,
    /// Risk tier: `1` reaches a dispatch selector or indirect pointer (directly
    /// or via chained index cells), `2` corrupts another store's index cell,
    /// `3` overflows into other referenced RAM variables.
    pub risk_tier: u8,
}

/// Static summary of a standalone `JMP ($ram_ptr)` indirect jump through
/// internal RAM (excluding internal `JMP ($zp)` inside `JumpEngine` helpers).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct IndirectJumpSite {
    /// Address of the `JMP ($ptr)` instruction.
    pub jmp_address: u16,
    /// Canonical internal-RAM address of the low pointer byte (`$0000-$07FF`).
    pub pointer_lo: u16,
    /// Canonical internal-RAM address of the high pointer byte (6502 page-wrap).
    pub pointer_hi: u16,
}

/// How an inline-table dispatcher receives its accumulator selector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DispatchSelectorOrigin {
    /// Direct load from an internal-RAM byte (`lda $zp` or `lda $abs`), even
    /// when non-accumulator-clobbering instructions sit between the load and
    /// the `jsr`.
    DirectRam {
        /// Canonical internal-RAM address (`$0000-$07FF`).
        address: u16,
        /// Address of the loading instruction.
        load_pc: u16,
    },
    /// Indexed load from an internal-RAM array (`lda $base,x` or `lda $base,y`).
    IndexedRam {
        /// Canonical base address of the array.
        base: u16,
        /// Address of the loading instruction.
        load_pc: u16,
    },
    /// Computed or inherited accumulator value.
    ComputedOrInherited {
        /// Last accumulator-modifying instruction found before the `jsr`, if any.
        last_a_pc: Option<u16>,
    },
}

/// One out-of-table entry reachable through an inline dispatch table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OutOfTableDispatchTarget {
    /// Table index (`0..128`, matching the helper's `asl a` byte offset `2 * idx`).
    pub table_index: u8,
    /// Raw 16-bit target address read from the ROM bytes after the table.
    pub target_pc: u16,
    /// Coarse region label (`"internal_ram"`, `"ppu_registers"`, `"apu_io"`,
    /// `"unmapped_or_prg_ram"`, `"cartridge_prg"`).
    pub target_region: &'static str,
}

/// Static summary of one inline-table (`JumpEngine`-style) dispatch site.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DispatchSiteScan {
    /// Address of the `jsr` to the dispatch helper.
    pub call_address: u16,
    /// Address of the dispatch helper routine.
    pub helper_address: u16,
    /// Address of the inline vector table (`call_address + 3`).
    pub table_address: u16,
    /// Number of valid static PRG entries in the table prefix.
    pub static_table_len: usize,
    /// Selector origin recovered by walking backward past non-A instructions.
    pub selector_origin: DispatchSelectorOrigin,
    /// Upper bound on `A` proved by the interprocedural register fixpoint.
    pub proven_selector_max: Option<u16>,
    /// True when the register fixpoint cannot prove `A < static_table_len`.
    pub unguarded: bool,
    /// Every out-of-table index `0..128` whose target lands in internal RAM
    /// (`$0000-$1FFF`). Unlike [`nes_disasm::scan_stack_table_dispatches`],
    /// scanning does not stop at the first non-PRG entry.
    pub internal_ram_targets: Vec<OutOfTableDispatchTarget>,
    /// First non-PRG target immediately after the static prefix, if any.
    pub first_non_prg_target: Option<OutOfTableDispatchTarget>,
}

/// One hop in a static memory-corruption chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CorruptionChainHop {
    /// Instruction PC performing the unsafe write.
    pub store_pc: u16,
    /// Rendered store instruction.
    pub instruction: String,
    /// Store base address.
    pub base: u16,
    /// Inferred buffer extent of the store.
    pub inferred_extent: u16,
    /// RAM cell corrupted past `inferred_extent`.
    pub corrupted_cell: u16,
    /// Minimum index offset required to reach `corrupted_cell`.
    pub required_offset: u8,
}

/// A static multi-hop chain from an unsafe RAM write to an unguarded dispatch
/// selector or indirect-jump pointer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CorruptionChain {
    /// Ordered write hops culminating in `final_cell`.
    pub hops: Vec<CorruptionChainHop>,
    /// Final control-flow cell reached (`$0000-$07FF`).
    pub final_cell: u16,
    /// Control-flow site that consumes `final_cell`.
    pub dispatch_call_pc: u16,
    /// Number of internal-RAM targets reachable from `dispatch_call_pc`.
    pub ram_target_count: usize,
    /// Example internal-RAM target from `dispatch_call_pc` (lowest index).
    pub sample_ram_target: Option<OutOfTableDispatchTarget>,
}

/// Coverage and explicit non-coverage accounting for a static scan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GlitchScanCoverage {
    /// Total decoded instructions reached from hardware vectors and inline tables.
    pub decoded_instructions: usize,
    /// Number of undecodable opcode stops encountered during recursive descent.
    pub undecodable_opcode_stops: usize,
    /// Whether inline-table discovery hit its iteration or entry cap.
    pub discovery_hit_limit: bool,
    /// Total indexed internal-RAM stores analyzed (`AbX`, `AbY`, `ZpX`, `ZpY`).
    pub total_ram_indexed_stores: usize,
    /// Indexed internal-RAM stores proved to stay within their inferred extent.
    pub proven_safe_stores: usize,
    /// Indexed internal-RAM stores flagged as unsafe or unbounded.
    pub flagged_unsafe_stores: usize,
    /// High-confidence confirmed leads using a dedicated non-scratch index cell
    /// or an unbounded loop.
    pub confirmed_dedicated_leads: usize,
    /// Confirmed stores whose index comes from a heavily shared zero-page
    /// scratch temporary (`< $0010` with `> 12` direct writers).
    pub confirmed_scratch_index_stores: usize,
    /// Stores whose index register could neither be proved safe nor traced to
    /// an accumulator/loop/corruptible cell; NOT proved safe, omitted from
    /// chain enumeration and ranked below confirmed leads.
    pub unproven_register_stores: usize,
    /// Inline-table dispatch sites analyzed.
    pub dispatch_sites_analyzed: usize,
    /// Unguarded dispatch sites with at least one internal-RAM target.
    pub unguarded_ram_dispatch_sites: usize,
    /// Standalone `JMP ($ram_ptr)` indirect-jump sites analyzed.
    pub indirect_jump_sites_analyzed: usize,
    /// Explicit scope limitations not covered by static analysis alone.
    pub not_covered: Vec<&'static str>,
}

/// Complete static RAM-glitch scan report for one PRG view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GlitchScanReport {
    /// Stable report schema identifier.
    pub schema: &'static str,
    /// Schema version.
    pub schema_version: u32,
    /// SHA-256 of the scanned ROM file.
    pub rom_sha256: String,
    /// Flagged unsafe indexed RAM stores, sorted by confidence, tier, and spill distance.
    pub unsafe_ram_stores: Vec<UnsafeRamStore>,
    /// All inline-table dispatch sites with recovered selectors and full RAM targets.
    pub dispatch_sites: Vec<DispatchSiteScan>,
    /// Standalone `JMP ($ram_ptr)` indirect-jump sites through internal RAM.
    pub indirect_jump_sites: Vec<IndirectJumpSite>,
    /// Multi-hop chains linking confirmed unsafe RAM stores to unguarded
    /// RAM-capable dispatches or indirect-jump pointers.
    pub corruption_chains: Vec<CorruptionChain>,
    /// RAM cells statically identified as index variables of unsafe stores.
    pub watched_index_cells: Vec<u16>,
    /// RAM cells statically identified as selectors of unguarded RAM dispatches.
    pub watched_selector_cells: Vec<u16>,
    /// Coverage accounting, including explicit `not_covered` boundaries.
    pub coverage: GlitchScanCoverage,
}

/// Scan a flat NROM PRG-ROM image for unsafe RAM-indexed writes and corruption chains.
pub fn scan_ram_glitches_nrom(
    prg_rom: &[u8],
    rom_sha256: String,
) -> Result<GlitchScanReport, String> {
    let image = PrgImage::new(prg_rom)?;
    scan_ram_glitches_for_image(&image, rom_sha256)
}

/// Scan any mapped [`PrgImage`] (NROM, MMC1, MMC3, Mapper 40) for unsafe
/// RAM-indexed writes, full dispatch-table escapes, and corruption chains.
#[allow(clippy::too_many_lines)]
pub fn scan_ram_glitches_for_image(
    prg: &PrgImage<'_>,
    rom_sha256: String,
) -> Result<GlitchScanReport, String> {
    let mut entries = hardware_vector_entries(prg)?;
    let (decoded, discovery_hit_limit) = decode_with_discovery(prg, &mut entries);
    let dispatchers = find_inline_table_dispatchers(&decoded);
    let (inter_regs, _summaries) =
        analyse_registers_interprocedural(prg, &decoded, &dispatchers, None);

    let dispatch_sites = scan_dispatch_sites(prg, &decoded, &dispatchers, &inter_regs);
    let indirect_jump_sites = scan_indirect_jump_sites(&decoded, &dispatchers);
    let (ram_layout_direct, ram_layout_indexed) = collect_ram_boundaries(&decoded);
    let direct_writers = collect_direct_ram_writers(&decoded, &inter_regs);
    let oam_dma_pages = detect_oam_dma_pages(&decoded, &inter_regs);

    // Pre-pass: collect indexed store origins so intra-buffer sibling sub-fields
    // sharing the same index variable (e.g., struct/record bytes base+1..base+7)
    // are not mistaken for the end of the buffer.
    let mut indexed_bases_by_origin_cell: BTreeMap<u16, BTreeSet<u16>> = BTreeMap::new();
    let mut store_origins: BTreeMap<u16, IndexOrigin> = BTreeMap::new();
    for (&pc, &insn) in &decoded.insns {
        if !is_ram_indexed_store(insn) {
            continue;
        }
        let Some(base) = ram_alias(insn.operand) else {
            continue;
        };
        let index_reg_idx = match insn.mode {
            Mode::ZpX | Mode::AbX => X,
            Mode::ZpY | Mode::AbY => Y,
            _ => continue,
        };
        let origin = trace_index_origin(&decoded, pc, index_reg_idx, &direct_writers);
        if let IndexOrigin::RamCell { address, .. } = origin {
            indexed_bases_by_origin_cell
                .entry(address)
                .or_default()
                .insert(base);
        }
        store_origins.insert(pc, origin);
    }

    // First pass: analyze every indexed internal-RAM store with direct writer bounds.
    let mut total_ram_indexed_stores = 0_usize;
    let mut proven_safe_stores = 0_usize;
    let mut raw_stores: Vec<RawIndexedStore> = Vec::new();

    for (&pc, &insn) in &decoded.insns {
        if !is_ram_indexed_store(insn) {
            continue;
        }
        let Some(base) = ram_alias(insn.operand) else {
            continue;
        };
        total_ram_indexed_stores += 1;

        let addressing = match insn.mode {
            Mode::ZpX | Mode::ZpY => RamAddressingKind::ZeroPageWrap,
            Mode::AbX | Mode::AbY => RamAddressingKind::AbsoluteLinear,
            _ => continue,
        };
        let (index_reg_idx, index_register) = match insn.mode {
            Mode::ZpX | Mode::AbX => (X, "X"),
            Mode::ZpY | Mode::AbY => (Y, "Y"),
            _ => continue,
        };

        let origin = store_origins
            .get(&pc)
            .cloned()
            .unwrap_or(IndexOrigin::UnprovenRegister);
        let sibling_bases = match origin {
            IndexOrigin::RamCell { address, .. } => indexed_bases_by_origin_cell.get(&address),
            _ => None,
        };

        let (inferred_extent, boundary_address) = infer_ram_extent(
            base,
            addressing,
            &ram_layout_direct,
            &ram_layout_indexed,
            &oam_dma_pages,
            sibling_bases,
        );

        let reg_val = inter_regs
            .get(&pc)
            .map_or(AbVal::Top, |regs| regs[index_reg_idx].clone());
        let proven_register_max = (!reg_val.is_unbounded()).then(|| reg_val.max_offset());

        if let Some(max_idx) = proven_register_max {
            if max_idx < inferred_extent {
                proven_safe_stores += 1;
                continue;
            }
        }

        raw_stores.push(RawIndexedStore {
            pc,
            physical_prg_offset: prg.physical_offset(pc),
            instruction: render(pc, insn),
            base,
            index_register,
            addressing,
            inferred_extent,
            boundary_address,
            proven_register_max,
            origin,
        });
    }

    // Second pass (fixpoint): an index RAM cell whose direct writers look bounded
    // is NOT safe if another unbounded RAM store can spill onto that cell!
    let mut unsafe_indices: BTreeSet<usize> = BTreeSet::new();
    for (idx, store) in raw_stores.iter().enumerate() {
        let locally_unsafe = match &store.origin {
            IndexOrigin::RamCell {
                has_accumulator_writer,
                proven_direct_max,
                ..
            } => {
                *has_accumulator_writer
                    || proven_direct_max.is_none_or(|max_v| max_v >= store.inferred_extent)
            }
            IndexOrigin::UnboundedLoop { .. } | IndexOrigin::UnprovenRegister => true,
        };
        if locally_unsafe {
            unsafe_indices.insert(idx);
        }
    }

    let mut corrupted_by_unsafe: BTreeSet<u16> = BTreeSet::new();
    loop {
        let mut added = false;
        corrupted_by_unsafe.clear();
        for &idx in &unsafe_indices {
            let store = &raw_stores[idx];
            for cell in spill_cells(store) {
                corrupted_by_unsafe.insert(cell);
            }
        }
        for (idx, store) in raw_stores.iter().enumerate() {
            if unsafe_indices.contains(&idx) {
                continue;
            }
            if let IndexOrigin::RamCell { address, .. } = store.origin {
                if corrupted_by_unsafe.contains(&address) {
                    unsafe_indices.insert(idx);
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }

    // Stores that were NOT marked unsafe even after fixpoint are proven safe via
    // RAM-variable range analysis!
    proven_safe_stores += raw_stores.len().saturating_sub(unsafe_indices.len());

    // Finalize unsafe store list with updated `reachable_by_unbounded_store` flags.
    let mut unsafe_ram_stores: Vec<UnsafeRamStore> = unsafe_indices
        .iter()
        .map(|&idx| {
            let store = &raw_stores[idx];
            let origin = match &store.origin {
                IndexOrigin::RamCell {
                    address,
                    has_accumulator_writer,
                    proven_direct_max,
                    ..
                } => IndexOrigin::RamCell {
                    address: *address,
                    has_accumulator_writer: *has_accumulator_writer,
                    reachable_by_unbounded_store: corrupted_by_unsafe.contains(address),
                    proven_direct_max: *proven_direct_max,
                },
                other => other.clone(),
            };
            let confirmed_unbounded_index = match &origin {
                IndexOrigin::RamCell {
                    has_accumulator_writer,
                    reachable_by_unbounded_store,
                    ..
                } => *has_accumulator_writer || *reachable_by_unbounded_store,
                IndexOrigin::UnboundedLoop { .. } => true,
                IndexOrigin::UnprovenRegister => false,
            };
            let uses_dedicated_index = match &origin {
                IndexOrigin::RamCell { address, .. } => {
                    let writer_count = direct_writers
                        .get(address)
                        .map_or(0, |info| info.direct_writer_count);
                    !(*address < 0x0010 && writer_count > 12)
                }
                IndexOrigin::UnboundedLoop { .. } => true,
                IndexOrigin::UnprovenRegister => false,
            };
            UnsafeRamStore {
                pc: store.pc,
                physical_prg_offset: store.physical_prg_offset,
                instruction: store.instruction.clone(),
                base: store.base,
                index_register: store.index_register,
                addressing: store.addressing,
                inferred_extent: store.inferred_extent,
                boundary_address: store.boundary_address,
                proven_register_max: store.proven_register_max,
                index_origin: origin,
                high_value_spill_targets: Vec::new(),
                confirmed_unbounded_index,
                uses_dedicated_index,
                min_high_value_spill_offset: None,
                risk_tier: 3,
            }
        })
        .collect();

    // Collect watched index cells (from unsafe stores, excluding heavily shared
    // zero-page scratch temporaries) and selector cells (from unguarded
    // RAM-capable dispatches and standalone indirect jumps through RAM).
    let mut index_cell_to_stores: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    let mut watched_index_set: BTreeSet<u16> = BTreeSet::new();
    for (idx, store) in unsafe_ram_stores.iter().enumerate() {
        if let IndexOrigin::RamCell { address, .. } = store.index_origin {
            if store.uses_dedicated_index {
                watched_index_set.insert(address);
                index_cell_to_stores.entry(address).or_default().push(idx);
            }
        }
    }

    let mut selector_cell_to_dispatches: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    let mut selector_cell_to_indirect_jmps: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    let mut watched_selector_set: BTreeSet<u16> = BTreeSet::new();
    for (d_idx, site) in dispatch_sites.iter().enumerate() {
        if !site.unguarded || site.internal_ram_targets.is_empty() {
            continue;
        }
        match site.selector_origin {
            DispatchSelectorOrigin::DirectRam { address, .. } => {
                watched_selector_set.insert(address);
                selector_cell_to_dispatches
                    .entry(address)
                    .or_default()
                    .push(d_idx);
            }
            DispatchSelectorOrigin::IndexedRam { base, .. } => {
                for off in 0..6_u16 {
                    let cell = (base + off) & 0x07FF;
                    watched_selector_set.insert(cell);
                    selector_cell_to_dispatches
                        .entry(cell)
                        .or_default()
                        .push(d_idx);
                }
            }
            DispatchSelectorOrigin::ComputedOrInherited { .. } => {}
        }
    }
    for (j_idx, site) in indirect_jump_sites.iter().enumerate() {
        watched_selector_set.insert(site.pointer_lo);
        watched_selector_set.insert(site.pointer_hi);
        selector_cell_to_indirect_jmps
            .entry(site.pointer_lo)
            .or_default()
            .push(j_idx);
        selector_cell_to_indirect_jmps
            .entry(site.pointer_hi)
            .or_default()
            .push(j_idx);
    }

    let interesting_cells: BTreeSet<u16> = watched_index_set
        .union(&watched_selector_set)
        .copied()
        .collect();

    for store in &mut unsafe_ram_stores {
        let mut targets = Vec::new();
        let mut min_off: Option<u16> = None;
        for &cell in &interesting_cells {
            if let Some(off) = spill_offset_for_store(store, cell) {
                targets.push(cell);
                let off16 = u16::from(off);
                min_off = Some(min_off.map_or(off16, |cur| cur.min(off16)));
            }
        }
        store.high_value_spill_targets = targets;
        store.min_high_value_spill_offset = min_off;
    }

    // Discover multi-hop corruption chains from confirmed unbounded/corruptible
    // stores to unguarded RAM-capable dispatches and indirect jumps.
    let corruption_chains = build_corruption_chains(
        &unsafe_ram_stores,
        &dispatch_sites,
        &indirect_jump_sites,
        &index_cell_to_stores,
        &selector_cell_to_dispatches,
        &selector_cell_to_indirect_jmps,
    );

    let mut chain_member_groups: BTreeSet<(u16, Option<u16>)> = BTreeSet::new();
    let store_by_pc_map: BTreeMap<u16, &UnsafeRamStore> =
        unsafe_ram_stores.iter().map(|s| (s.pc, s)).collect();
    for chain in &corruption_chains {
        for hop in &chain.hops {
            let origin_cell = store_by_pc_map.get(&hop.store_pc).and_then(|s| {
                if let IndexOrigin::RamCell { address, .. } = s.index_origin {
                    Some(address)
                } else {
                    None
                }
            });
            chain_member_groups.insert((hop.base, origin_cell));
        }
    }

    for store in &mut unsafe_ram_stores {
        let origin_cell = match store.index_origin {
            IndexOrigin::RamCell { address, .. } => Some(address),
            _ => None,
        };
        if chain_member_groups.contains(&(store.base, origin_cell))
            || store
                .high_value_spill_targets
                .iter()
                .any(|cell| watched_selector_set.contains(cell))
        {
            store.risk_tier = 1;
        } else if !store.high_value_spill_targets.is_empty() {
            store.risk_tier = 2;
        } else {
            store.risk_tier = 3;
        }
    }

    unsafe_ram_stores.sort_by(|left, right| {
        right
            .confirmed_unbounded_index
            .cmp(&left.confirmed_unbounded_index)
            .then_with(|| right.uses_dedicated_index.cmp(&left.uses_dedicated_index))
            .then_with(|| left.risk_tier.cmp(&right.risk_tier))
            .then_with(|| {
                left.min_high_value_spill_offset
                    .unwrap_or(u16::MAX)
                    .cmp(&right.min_high_value_spill_offset.unwrap_or(u16::MAX))
            })
            .then_with(|| left.base.cmp(&right.base))
            .then_with(|| left.pc.cmp(&right.pc))
    });

    let confirmed_dedicated_leads = unsafe_ram_stores
        .iter()
        .filter(|s| s.confirmed_unbounded_index && s.uses_dedicated_index)
        .count();
    let confirmed_scratch_index_stores = unsafe_ram_stores
        .iter()
        .filter(|s| s.confirmed_unbounded_index && !s.uses_dedicated_index)
        .count();
    let unproven_register_stores = unsafe_ram_stores
        .iter()
        .filter(|s| !s.confirmed_unbounded_index)
        .count();

    let unguarded_ram_dispatch_sites = dispatch_sites
        .iter()
        .filter(|site| site.unguarded && !site.internal_ram_targets.is_empty())
        .count();

    let coverage = GlitchScanCoverage {
        decoded_instructions: decoded.insns.len(),
        undecodable_opcode_stops: decoded.undecodable_stops,
        discovery_hit_limit,
        total_ram_indexed_stores,
        proven_safe_stores,
        flagged_unsafe_stores: unsafe_ram_stores.len(),
        confirmed_dedicated_leads,
        confirmed_scratch_index_stores,
        unproven_register_stores,
        dispatch_sites_analyzed: dispatch_sites.len(),
        unguarded_ram_dispatch_sites,
        indirect_jump_sites_analyzed: indirect_jump_sites.len(),
        not_covered: vec![
            "static scan does not prove runtime input reachability; run glitch-search to witness concrete inputs",
            "unproven_register_stores are NOT proved safe; they are ranked below confirmed leads and omitted from chain enumeration because their index origin could not be traced",
            "indirect pointer stores sta ($zp),y are covered separately by scan-write-surface",
            "self-modifying RAM code and non-standard indirect jump helpers are not decoded statically",
            "inferred buffer extents rely on statically decoded RAM references and may be conservative when a buffer has multiple internal sub-fields",
        ],
    };

    Ok(GlitchScanReport {
        schema: GLITCH_SCAN_SCHEMA,
        schema_version: GLITCH_SCAN_SCHEMA_VERSION,
        rom_sha256,
        unsafe_ram_stores,
        dispatch_sites,
        indirect_jump_sites,
        corruption_chains,
        watched_index_cells: watched_index_set.into_iter().collect(),
        watched_selector_cells: watched_selector_set.into_iter().collect(),
        coverage,
    })
}

fn hardware_vector_entries(prg: &PrgImage<'_>) -> Result<Vec<EntryPoint>, String> {
    let mut entries = Vec::new();
    for (vector, reason) in [
        (0xFFFA_u16, "nmi-vector"),
        (0xFFFC_u16, "reset-vector"),
        (0xFFFE_u16, "irq-vector"),
    ] {
        let Some(target) = prg.read_u16(vector) else {
            return Err(format!("could not read hardware vector ${vector:04X}"));
        };
        if target >= prg.code_floor() {
            entries.push(EntryPoint {
                address: target,
                reason,
            });
        }
    }
    Ok(entries)
}

fn is_ram_indexed_store(insn: Insn) -> bool {
    is_memory_store(insn)
        && matches!(insn.mode, Mode::AbX | Mode::AbY | Mode::ZpX | Mode::ZpY)
        && insn.operand < 0x2000
}

fn collect_ram_boundaries(decoded: &Decoded) -> (BTreeSet<u16>, BTreeSet<u16>) {
    let mut direct = BTreeSet::new();
    let mut indexed = BTreeSet::new();
    for insn in decoded.insns.values() {
        match insn.mode {
            Mode::Zp | Mode::Abs => {
                if insn.operand < 0x2000 && !matches!(insn.mnemonic, "JMP" | "JSR") {
                    if let Some(alias) = ram_alias(insn.operand) {
                        direct.insert(alias);
                    }
                }
            }
            Mode::ZpX | Mode::ZpY | Mode::AbX | Mode::AbY => {
                if insn.operand < 0x2000 {
                    if let Some(alias) = ram_alias(insn.operand) {
                        indexed.insert(alias);
                    }
                }
            }
            Mode::IzX | Mode::IzY => {
                let zp = insn.operand & 0x00FF;
                direct.insert(zp);
                direct.insert(zp.wrapping_add(1) & 0x00FF);
            }
            _ => {}
        }
    }
    (direct, indexed)
}

/// Detect 256-byte hardware OAM DMA pages by finding constant writes to `$4014`.
fn detect_oam_dma_pages(decoded: &Decoded, inter_regs: &BTreeMap<u16, Regs>) -> BTreeSet<u16> {
    let mut pages = BTreeSet::new();
    for (&pc, &insn) in &decoded.insns {
        if insn.mode != Mode::Abs || insn.operand != 0x4014 {
            continue;
        }
        let reg_idx = match insn.mnemonic {
            "STA" => A,
            "STX" => X,
            "STY" => Y,
            _ => continue,
        };
        if let Some(regs) = inter_regs.get(&pc) {
            if let AbVal::Set(ref vals) = regs[reg_idx] {
                for &page in vals {
                    if page < 0x20 {
                        pages.insert(u16::from(page & 0x07) << 8);
                    }
                }
                continue;
            }
        }
        // Fallback: single-predecessor immediate load right before STA $4014.
        if let Some(preds) = decoded.predecessors.get(&pc) {
            for &prev in preds {
                if let Some(&prev_insn) = decoded.insns.get(&prev) {
                    let matches_load = matches!(
                        (prev_insn.mnemonic, reg_idx),
                        ("LDA", A) | ("LDX", X) | ("LDY", Y)
                    );
                    if matches_load && prev_insn.mode == Mode::Imm && prev_insn.operand < 0x20 {
                        pages.insert((prev_insn.operand & 0x07) << 8);
                    }
                }
            }
        }
    }
    pages
}

fn infer_ram_extent(
    base: u16,
    addressing: RamAddressingKind,
    direct: &BTreeSet<u16>,
    indexed: &BTreeSet<u16>,
    oam_dma_pages: &BTreeSet<u16>,
    sibling_bases: Option<&BTreeSet<u16>>,
) -> (u16, Option<u16>) {
    match addressing {
        RamAddressingKind::AbsoluteLinear => {
            // Hardware OAM DMA pages are flat 256-byte sprite tables; writes
            // inside the page cannot escape OAM until the page boundary.
            let page_base = base & 0xFF00;
            if oam_dma_pages.contains(&page_base) {
                let page_end = page_base.saturating_add(0x0100);
                let bound = (page_end < 0x0800).then_some(page_end);
                return (page_end.saturating_sub(base), bound);
            }

            let max_end = base.saturating_add(256).min(0x0800);
            for &next_direct in direct.range(base.saturating_add(1)..max_end) {
                // Skip intra-buffer record fields that share the same index
                // variable (e.g., multi-byte entries at base+1..base+7) or sit
                // immediately adjacent to another indexed base in the same
                // small struct cluster.
                let is_same_origin_sibling = sibling_bases.is_some_and(|sibs| {
                    sibs.contains(&next_direct)
                        || (next_direct > base
                            && next_direct - base <= 8
                            && sibs.range(base..=next_direct + 1).count() >= 2)
                });
                let is_tiny_indexed_cluster = next_direct - base <= 3
                    && indexed.contains(&next_direct)
                    && indexed.contains(&base);
                if is_same_origin_sibling || is_tiny_indexed_cluster {
                    continue;
                }
                return (next_direct - base, Some(next_direct));
            }
            // Fall back to another indexed base outside the immediate stride
            // cluster (stride <= 16 bytes for multi-field record writers).
            let stride_skip = base.saturating_add(16).min(max_end);
            if let Some(&next_idx) = indexed.range(stride_skip..max_end).next() {
                if !sibling_bases.is_some_and(|sibs| sibs.contains(&next_idx)) {
                    return (next_idx - base, Some(next_idx));
                }
            }
            (256, None)
        }
        RamAddressingKind::ZeroPageWrap => {
            let base_zp = base & 0x00FF;
            let mut best: Option<(u16, u16)> = None;
            for &addr in direct.range(0..=0x00FF) {
                let delta = (addr.wrapping_sub(base_zp)) & 0x00FF;
                if delta == 0 {
                    continue;
                }
                if best.is_none_or(|(best_delta, _)| delta < best_delta) {
                    best = Some((delta, addr));
                }
            }
            if let Some((delta, addr)) = best {
                return (delta, Some(addr));
            }
            (256, None)
        }
    }
}

#[derive(Debug, Default)]
struct DirectWriterInfo {
    direct_writer_count: usize,
    has_accumulator_writer: bool,
    unbounded_direct_writer: bool,
    max_direct_value: Option<u16>,
}

fn collect_direct_ram_writers(
    decoded: &Decoded,
    inter_regs: &BTreeMap<u16, Regs>,
) -> BTreeMap<u16, DirectWriterInfo> {
    let mut map: BTreeMap<u16, DirectWriterInfo> = BTreeMap::new();
    for (&pc, &insn) in &decoded.insns {
        if !matches!(insn.mode, Mode::Zp | Mode::Abs) || insn.operand >= 0x2000 {
            continue;
        }
        let Some(cell) = ram_alias(insn.operand) else {
            continue;
        };
        let entry = map.entry(cell).or_default();
        match insn.mnemonic {
            "INC" | "DEC" | "ASL" | "ROL" => {
                entry.direct_writer_count += 1;
                // Check if an immediate guard bounds this cell right here;
                // conservatively treat unguarded RMW increments as accumulators.
                entry.has_accumulator_writer = true;
                entry.unbounded_direct_writer = true;
            }
            "STA" | "STX" | "STY" => {
                entry.direct_writer_count += 1;
                let reg_idx = match insn.mnemonic {
                    "STA" => A,
                    "STX" => X,
                    _ => Y,
                };
                let val = inter_regs
                    .get(&pc)
                    .map_or(AbVal::Top, |regs| regs[reg_idx].clone());
                if val.is_unbounded() {
                    entry.unbounded_direct_writer = true;
                    if is_accumulator_store(decoded, pc, reg_idx, cell) {
                        entry.has_accumulator_writer = true;
                    }
                } else {
                    let hi = val.max_offset();
                    entry.max_direct_value =
                        Some(entry.max_direct_value.map_or(hi, |prev| prev.max(hi)));
                }
            }
            _ => {}
        }
    }
    map
}

fn is_accumulator_store(decoded: &Decoded, store_pc: u16, reg_idx: usize, cell: u16) -> bool {
    let mut cursor = store_pc;
    let mut saw_arith = false;
    for _ in 0..10 {
        let Some(preds) = decoded.predecessors.get(&cursor) else {
            break;
        };
        if preds.len() != 1 {
            break;
        }
        let prev = *preds.iter().next().unwrap();
        let Some(&insn) = decoded.insns.get(&prev) else {
            break;
        };
        match (insn.mnemonic, reg_idx) {
            ("ADC" | "SBC", A) | ("INX" | "DEX", X) | ("INY" | "DEY", Y) => {
                saw_arith = true;
            }
            ("LDA", A) | ("LDX", X) | ("LDY", Y)
                if matches!(insn.mode, Mode::Zp | Mode::Abs)
                    && ram_alias(insn.operand) == Some(cell) =>
            {
                return saw_arith;
            }
            ("TAX", X) | ("TAY", Y) | ("TXA" | "TYA", A) => {
                saw_arith |= matches!(insn.mnemonic, "TAX" | "TAY");
            }
            ("JSR", _) => break,
            _ => {}
        }
        cursor = prev;
    }
    saw_arith
}

#[derive(Debug)]
struct RawIndexedStore {
    pc: u16,
    physical_prg_offset: Option<usize>,
    instruction: String,
    base: u16,
    index_register: &'static str,
    addressing: RamAddressingKind,
    inferred_extent: u16,
    boundary_address: Option<u16>,
    proven_register_max: Option<u16>,
    origin: IndexOrigin,
}

fn spill_cells(store: &RawIndexedStore) -> Vec<u16> {
    let max_idx = store.proven_register_max.unwrap_or(255);
    let mut cells = Vec::new();
    for off in store.inferred_extent..=max_idx {
        let addr = match store.addressing {
            RamAddressingKind::AbsoluteLinear => (store.base.wrapping_add(off)) & 0x07FF,
            RamAddressingKind::ZeroPageWrap => (store.base.wrapping_add(off)) & 0x00FF,
        };
        cells.push(addr);
    }
    cells
}

fn spill_offset_for_store(store: &UnsafeRamStore, target_cell: u16) -> Option<u8> {
    let max_idx = store.proven_register_max.unwrap_or(255);
    let delta = match store.addressing {
        RamAddressingKind::AbsoluteLinear => {
            let diff = target_cell.wrapping_sub(store.base) & 0x07FF;
            if diff > 255 {
                return None;
            }
            diff
        }
        RamAddressingKind::ZeroPageWrap => {
            if target_cell > 0x00FF {
                return None;
            }
            target_cell.wrapping_sub(store.base) & 0x00FF
        }
    };
    if delta >= store.inferred_extent && delta <= max_idx {
        u8::try_from(delta).ok()
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TrackedLoc {
    Reg(usize),
    ScratchCell(u16),
}

#[allow(clippy::too_many_lines)]
fn trace_index_origin(
    decoded: &Decoded,
    store_pc: u16,
    reg_idx: usize,
    direct_writers: &BTreeMap<u16, DirectWriterInfo>,
) -> IndexOrigin {
    let mut seen: BTreeSet<(u16, TrackedLoc)> = BTreeSet::new();
    let mut work: VecDeque<(u16, TrackedLoc, u8)> = VecDeque::new();
    work.push_back((store_pc, TrackedLoc::Reg(reg_idx), 0));

    let mut found_dedicated_cell: Option<u16> = None;
    let mut found_scratch_cell: Option<u16> = None;
    let mut found_loop_step: Option<u16> = None;

    while let Some((cur, tracked, depth)) = work.pop_front() {
        if depth >= 24 || !seen.insert((cur, tracked)) {
            continue;
        }
        let Some(preds) = decoded.predecessors.get(&cur) else {
            continue;
        };
        for &prev in preds {
            let Some(&insn) = decoded.insns.get(&prev) else {
                continue;
            };
            match tracked {
                TrackedLoc::Reg(tracked_reg) => match (insn.mnemonic, tracked_reg) {
                    ("LDX", X) | ("LDY", Y) | ("LDA", A)
                        if matches!(insn.mode, Mode::Zp | Mode::Abs) && insn.operand < 0x2000 =>
                    {
                        if let Some(cell) = ram_alias(insn.operand) {
                            let writer_count = direct_writers
                                .get(&cell)
                                .map_or(0, |info| info.direct_writer_count);
                            let is_zp_scratch = cell < 0x0010 && writer_count > 12;
                            if is_zp_scratch {
                                if found_scratch_cell.is_none() {
                                    found_scratch_cell = Some(cell);
                                }
                                // Follow local scratch-temp copy propagation back to the
                                // dedicated RAM cell or loop that populated this scratch byte.
                                work.push_back((prev, TrackedLoc::ScratchCell(cell), depth + 1));
                            } else if found_dedicated_cell.is_none() {
                                found_dedicated_cell = Some(cell);
                            }
                        }
                    }
                    ("TAX", X) | ("TAY", Y) => {
                        work.push_back((prev, TrackedLoc::Reg(A), depth + 1));
                    }
                    ("TXA", A) => {
                        work.push_back((prev, TrackedLoc::Reg(X), depth + 1));
                    }
                    ("TYA", A) => {
                        work.push_back((prev, TrackedLoc::Reg(Y), depth + 1));
                    }
                    ("INX" | "DEX", X) | ("INY" | "DEY", Y) => {
                        if found_loop_step.is_none() {
                            found_loop_step = Some(prev);
                        }
                        work.push_back((prev, TrackedLoc::Reg(tracked_reg), depth + 1));
                    }
                    ("LDX", X) | ("LDY", Y) | ("LDA", A) | ("JSR", _) => {}
                    _ => {
                        if !writes_reg(insn, tracked_reg) {
                            work.push_back((prev, TrackedLoc::Reg(tracked_reg), depth + 1));
                        }
                    }
                },
                TrackedLoc::ScratchCell(cell) => {
                    if matches!(insn.mode, Mode::Zp | Mode::Abs)
                        && insn.operand < 0x2000
                        && ram_alias(insn.operand) == Some(cell)
                    {
                        match insn.mnemonic {
                            "STA" => {
                                work.push_back((prev, TrackedLoc::Reg(A), depth + 1));
                                continue;
                            }
                            "STX" => {
                                work.push_back((prev, TrackedLoc::Reg(X), depth + 1));
                                continue;
                            }
                            "STY" => {
                                work.push_back((prev, TrackedLoc::Reg(Y), depth + 1));
                                continue;
                            }
                            "INC" | "DEC" => {
                                if found_loop_step.is_none() {
                                    found_loop_step = Some(prev);
                                }
                                work.push_back((prev, TrackedLoc::ScratchCell(cell), depth + 1));
                                continue;
                            }
                            _ => {}
                        }
                    }
                    if insn.mnemonic != "JSR" {
                        work.push_back((prev, TrackedLoc::ScratchCell(cell), depth + 1));
                    }
                }
            }
        }
    }

    if let Some(address) = found_dedicated_cell.or(found_scratch_cell) {
        let info = direct_writers.get(&address);
        let has_accumulator_writer = info.is_some_and(|w| w.has_accumulator_writer);
        let proven_direct_max = info.and_then(|w| {
            if w.unbounded_direct_writer {
                None
            } else {
                w.max_direct_value
            }
        });
        return IndexOrigin::RamCell {
            address,
            has_accumulator_writer,
            reachable_by_unbounded_store: false,
            proven_direct_max,
        };
    }

    if let Some(step_pc) = found_loop_step {
        return IndexOrigin::UnboundedLoop { step_pc };
    }

    IndexOrigin::UnprovenRegister
}

fn writes_reg(insn: Insn, reg_idx: usize) -> bool {
    match reg_idx {
        A => {
            matches!(
                insn.mnemonic,
                "LDA" | "PLA" | "TXA" | "TYA" | "ADC" | "SBC" | "AND" | "ORA" | "EOR"
            ) || (insn.mode == Mode::Acc && matches!(insn.mnemonic, "ASL" | "LSR" | "ROL" | "ROR"))
        }
        X => matches!(insn.mnemonic, "LDX" | "TAX" | "TSX" | "INX" | "DEX"),
        Y => matches!(insn.mnemonic, "LDY" | "TAY" | "INY" | "DEY"),
        _ => false,
    }
}

fn scan_dispatch_sites(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    dispatchers: &BTreeSet<u16>,
    inter_regs: &BTreeMap<u16, Regs>,
) -> Vec<DispatchSiteScan> {
    let mut sites = Vec::new();
    for &helper in dispatchers {
        let Some(callers) = decoded.callers.get(&helper) else {
            continue;
        };
        for &call_address in callers {
            let table_address = call_address.wrapping_add(3);
            let (static_targets, _truncated) = read_inline_table(prg, decoded, call_address);
            let static_table_len = static_targets.len();

            let selector_origin = recover_dispatch_selector(decoded, call_address);
            let a_val = inter_regs
                .get(&call_address)
                .map_or(AbVal::Top, |regs| regs[A].clone());
            let proven_selector_max = (!a_val.is_unbounded()).then(|| a_val.max_offset());
            let unguarded =
                proven_selector_max.is_none_or(|max_a| usize::from(max_a) >= static_table_len);

            let mut internal_ram_targets = Vec::new();
            let mut first_non_prg_target = None;
            for idx in 0_u8..128 {
                if usize::from(idx) < static_table_len {
                    continue;
                }
                let entry_addr = table_address.wrapping_add(u16::from(idx) * 2);
                let Some(target_pc) = prg.read_u16(entry_addr) else {
                    break;
                };
                let region = classify_target_region(prg, target_pc);
                let target = OutOfTableDispatchTarget {
                    table_index: idx,
                    target_pc,
                    target_region: region,
                };
                if region != "cartridge_prg" && first_non_prg_target.is_none() {
                    first_non_prg_target = Some(target);
                }
                if region == "internal_ram" {
                    internal_ram_targets.push(target);
                }
            }

            sites.push(DispatchSiteScan {
                call_address,
                helper_address: helper,
                table_address,
                static_table_len,
                selector_origin,
                proven_selector_max,
                unguarded,
                internal_ram_targets,
                first_non_prg_target,
            });
        }
    }
    sites.sort_by_key(|site| site.call_address);
    sites
}

fn classify_target_region(prg: &PrgImage<'_>, address: u16) -> &'static str {
    if address < 0x2000 {
        "internal_ram"
    } else if address < 0x4000 {
        "ppu_registers"
    } else if address < 0x4020 {
        "apu_io"
    } else if address >= prg.code_floor() {
        "cartridge_prg"
    } else {
        "unmapped_or_prg_ram"
    }
}

/// Recover the instruction that loaded the dispatch selector into `A` before
/// `call_pc`, walking past instructions that do not touch `A` (such as `STY`,
/// `LDX`, `STA`, `NOP`) and across converging branch joins when every incoming
/// path agrees on the same RAM selector cell.
fn recover_dispatch_selector(decoded: &Decoded, call_pc: u16) -> DispatchSelectorOrigin {
    let mut seen: BTreeSet<u16> = BTreeSet::new();
    let mut work: VecDeque<(u16, u8)> = VecDeque::new();
    work.push_back((call_pc, 0));

    let mut direct_cells: BTreeSet<(u16, u16)> = BTreeSet::new();
    let mut indexed_bases: BTreeSet<(u16, u16)> = BTreeSet::new();
    let mut other_a_writers: Vec<u16> = Vec::new();
    let mut hit_unknown = false;

    while let Some((cursor, depth)) = work.pop_front() {
        if depth >= 16 || !seen.insert(cursor) {
            continue;
        }
        if decoded.roots.contains(&cursor) && cursor != call_pc {
            hit_unknown = true;
            continue;
        }
        let Some(preds) = decoded.predecessors.get(&cursor) else {
            hit_unknown = true;
            continue;
        };
        if preds.is_empty() {
            hit_unknown = true;
            continue;
        }
        for &prev in preds {
            let Some(&insn) = decoded.insns.get(&prev) else {
                hit_unknown = true;
                continue;
            };
            if insn.mnemonic == "JSR" {
                other_a_writers.push(prev);
                continue;
            }
            if insn.mnemonic == "LDA" {
                if matches!(insn.mode, Mode::Zp | Mode::Abs) && insn.operand < 0x2000 {
                    if let Some(address) = ram_alias(insn.operand) {
                        direct_cells.insert((address, prev));
                        continue;
                    }
                }
                if matches!(insn.mode, Mode::ZpX | Mode::ZpY | Mode::AbX | Mode::AbY)
                    && insn.operand < 0x2000
                {
                    if let Some(base) = ram_alias(insn.operand) {
                        indexed_bases.insert((base, prev));
                        continue;
                    }
                }
                other_a_writers.push(prev);
                continue;
            }
            if writes_reg(insn, A) {
                other_a_writers.push(prev);
                continue;
            }
            work.push_back((prev, depth + 1));
        }
    }

    if !hit_unknown && other_a_writers.is_empty() && indexed_bases.is_empty() {
        let unique_addrs: BTreeSet<u16> = direct_cells.iter().map(|(addr, _)| *addr).collect();
        if unique_addrs.len() == 1 {
            let &(address, load_pc) = direct_cells.iter().next().unwrap();
            return DispatchSelectorOrigin::DirectRam { address, load_pc };
        }
    }
    if !hit_unknown && other_a_writers.is_empty() && direct_cells.is_empty() {
        let unique_bases: BTreeSet<u16> = indexed_bases.iter().map(|(base, _)| *base).collect();
        if unique_bases.len() == 1 {
            let &(base, load_pc) = indexed_bases.iter().next().unwrap();
            return DispatchSelectorOrigin::IndexedRam { base, load_pc };
        }
    }
    DispatchSelectorOrigin::ComputedOrInherited {
        last_a_pc: other_a_writers.first().copied(),
    }
}

/// Scan for standalone `JMP ($ram_ptr)` instructions through internal RAM,
/// excluding the internal `JMP ($zp)` inside detected `JumpEngine` helpers.
fn scan_indirect_jump_sites(
    decoded: &Decoded,
    dispatchers: &BTreeSet<u16>,
) -> Vec<IndirectJumpSite> {
    let mut sites = Vec::new();
    for (&pc, &insn) in &decoded.insns {
        if insn.mnemonic != "JMP" || insn.mode != Mode::Ind || insn.operand >= 0x2000 {
            continue;
        }
        // Skip the internal `JMP ($zp)` inside a JumpEngine helper routine
        // (typically within 32 bytes after the helper entry point).
        let inside_jump_engine = dispatchers
            .iter()
            .any(|&helper| pc >= helper && pc.saturating_sub(helper) <= 32);
        if inside_jump_engine {
            continue;
        }
        let Some(pointer_lo) = ram_alias(insn.operand) else {
            continue;
        };
        // 6502 indirect JMP wraps the high byte within the same 256-byte page.
        let hi_raw = (insn.operand & 0xFF00) | ((insn.operand.wrapping_add(1)) & 0x00FF);
        let pointer_hi = ram_alias(hi_raw).unwrap_or((pointer_lo + 1) & 0x07FF);
        sites.push(IndirectJumpSite {
            jmp_address: pc,
            pointer_lo,
            pointer_hi,
        });
    }
    sites.sort_by_key(|s| s.jmp_address);
    sites
}

#[allow(clippy::too_many_lines)]
fn build_corruption_chains(
    stores: &[UnsafeRamStore],
    dispatches: &[DispatchSiteScan],
    indirect_jmps: &[IndirectJumpSite],
    index_cell_to_stores: &BTreeMap<u16, Vec<usize>>,
    selector_cell_to_dispatches: &BTreeMap<u16, Vec<usize>>,
    selector_cell_to_indirect_jmps: &BTreeMap<u16, Vec<usize>>,
) -> Vec<CorruptionChain> {
    // Only enumerate chains starting from confirmed unbounded/corruptible
    // stores; unproven-register stores are NOT proved safe, but are omitted
    // from chain enumeration to keep output actionable (documented in coverage).
    let mut ordered_starts: Vec<usize> = stores
        .iter()
        .enumerate()
        .filter(|(_, s)| s.confirmed_unbounded_index)
        .map(|(i, _)| i)
        .collect();
    ordered_starts.sort_by(|&a, &b| {
        stores[b]
            .uses_dedicated_index
            .cmp(&stores[a].uses_dedicated_index)
            .then_with(|| {
                stores[a]
                    .min_high_value_spill_offset
                    .unwrap_or(u16::MAX)
                    .cmp(&stores[b].min_high_value_spill_offset.unwrap_or(u16::MAX))
            })
            .then_with(|| stores[a].base.cmp(&stores[b].base))
            .then_with(|| stores[a].pc.cmp(&stores[b].pc))
    });

    // Deduplicate starting stores by (base, index_cell) so sibling field stores
    // into the same buffer don't multiply identical chain paths.
    let mut seen_start_group: BTreeSet<(u16, Option<u16>)> = BTreeSet::new();
    let mut chains: Vec<CorruptionChain> = Vec::new();
    let mut seen_chain_sig: BTreeSet<(u16, u16, u16, u16)> = BTreeSet::new();

    for start_idx in ordered_starts {
        let start_store = &stores[start_idx];
        let start_origin_cell = match start_store.index_origin {
            IndexOrigin::RamCell { address, .. } => Some(address),
            _ => None,
        };
        if !seen_start_group.insert((start_store.base, start_origin_cell)) {
            continue;
        }

        // BFS over (current_store_idx, hops_so_far, visited_cells)
        let mut queue: VecDeque<(usize, Vec<CorruptionChainHop>, BTreeSet<u16>)> = VecDeque::new();
        let mut init_visited = BTreeSet::new();
        if let Some(cell) = start_origin_cell {
            init_visited.insert(cell);
        }
        queue.push_back((start_idx, Vec::new(), init_visited));

        while let Some((store_idx, hops, visited_cells)) = queue.pop_front() {
            if hops.len() >= MAX_CORRUPTION_CHAIN_HOPS {
                continue;
            }
            let store = &stores[store_idx];
            for &target_cell in &store.high_value_spill_targets {
                let Some(required_offset) = spill_offset_for_store(store, target_cell) else {
                    continue;
                };
                if visited_cells.contains(&target_cell) {
                    continue;
                }
                let mut next_hops = hops.clone();
                next_hops.push(CorruptionChainHop {
                    store_pc: store.pc,
                    instruction: store.instruction.clone(),
                    base: store.base,
                    inferred_extent: store.inferred_extent,
                    corrupted_cell: target_cell,
                    required_offset,
                });

                if let Some(d_indices) = selector_cell_to_dispatches.get(&target_cell) {
                    for &d_idx in d_indices {
                        let site = &dispatches[d_idx];
                        let sig = (
                            next_hops[0].base,
                            next_hops[0].corrupted_cell,
                            target_cell,
                            site.call_address,
                        );
                        if seen_chain_sig.insert(sig) {
                            chains.push(CorruptionChain {
                                hops: next_hops.clone(),
                                final_cell: target_cell,
                                dispatch_call_pc: site.call_address,
                                ram_target_count: site.internal_ram_targets.len(),
                                sample_ram_target: site.internal_ram_targets.first().copied(),
                            });
                        }
                    }
                }

                if let Some(j_indices) = selector_cell_to_indirect_jmps.get(&target_cell) {
                    for &j_idx in j_indices {
                        let site = &indirect_jmps[j_idx];
                        let sig = (
                            next_hops[0].base,
                            next_hops[0].corrupted_cell,
                            target_cell,
                            site.jmp_address,
                        );
                        if seen_chain_sig.insert(sig) {
                            chains.push(CorruptionChain {
                                hops: next_hops.clone(),
                                final_cell: target_cell,
                                dispatch_call_pc: site.jmp_address,
                                ram_target_count: 1,
                                sample_ram_target: None,
                            });
                        }
                    }
                }

                if next_hops.len() < MAX_CORRUPTION_CHAIN_HOPS {
                    if let Some(next_store_indices) = index_cell_to_stores.get(&target_cell) {
                        let mut next_visited = visited_cells.clone();
                        next_visited.insert(target_cell);
                        // Pick one representative confirmed store per downstream base.
                        let mut seen_bases = BTreeSet::new();
                        for &next_idx in next_store_indices {
                            if stores[next_idx].confirmed_unbounded_index
                                && seen_bases.insert(stores[next_idx].base)
                            {
                                queue.push_back((
                                    next_idx,
                                    next_hops.clone(),
                                    next_visited.clone(),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    let dedicated_by_pc: BTreeMap<u16, bool> = stores
        .iter()
        .map(|s| (s.pc, s.uses_dedicated_index))
        .collect();
    chains.sort_by(|left, right| {
        let left_ded = left
            .hops
            .iter()
            .all(|h| dedicated_by_pc.get(&h.store_pc).copied().unwrap_or(false));
        let right_ded = right
            .hops
            .iter()
            .all(|h| dedicated_by_pc.get(&h.store_pc).copied().unwrap_or(false));
        let left_first_off = left.hops[0].required_offset;
        let right_first_off = right.hops[0].required_offset;
        let left_max_off = left
            .hops
            .iter()
            .map(|h| h.required_offset)
            .max()
            .unwrap_or(255);
        let right_max_off = right
            .hops
            .iter()
            .map(|h| h.required_offset)
            .max()
            .unwrap_or(255);
        let left_feasible = left_max_off <= 0xC0;
        let right_feasible = right_max_off <= 0xC0;
        right_ded
            .cmp(&left_ded)
            .then_with(|| right_feasible.cmp(&left_feasible))
            .then_with(|| left.hops.len().cmp(&right.hops.len()))
            .then_with(|| left_max_off.cmp(&right_max_off))
            .then_with(|| left_first_off.cmp(&right_first_off))
            .then_with(|| left.dispatch_call_pc.cmp(&right.dispatch_call_pc))
            .then_with(|| left.hops[0].store_pc.cmp(&right.hops[0].store_pc))
    });
    chains
}

/// Builders for original synthetic NROM test ROMs used to validate both static
/// scanning and dynamic glitch search without any commercial ROMs.
pub mod synthetic_roms {
    /// Build a small original NROM test ROM containing a planted RAM-buffer
    /// overflow that corrupts an adjacent JumpEngine selector and reaches
    /// controller-data execution, or its corrected twin when `guarded == true`.
    ///
    /// Layout (32 KiB PRG-ROM + 8 KiB CHR-ROM, iNES mapper 0):
    /// - `$0010`: controller 1 byte (polled from `$4016` each NMI).
    /// - `$0011`: previous controller 1 byte (edge detect).
    /// - `$0012`: scratch byte written by `STY $12` right before `JSR JumpEngine`.
    /// - `$0020`: write-buffer offset (`0..255`).
    /// - `$0300-$030F`: 16-byte RAM buffer.
    /// - `$0310`: adjacent mode/task selector (normally `0` or `1`).
    ///
    /// Behaviour on each NMI:
    /// 1. Polls controller 1 (`$4016`) into `$0010`.
    /// 2. If `B` (`$40`) is NOT held, resets `$0020 = 0` (buffer flush).
    /// 3. If `A` (`$80`) is newly pressed (rising edge), writes 4 bytes of `$03`
    ///    to `$0300,X` (with `X = $0020`) and increments `$0020` by 4.
    ///    - In the **buggy** ROM (`guarded == false`): no bounds check on `X`, so
    ///      holding `B` and pressing `A` 5 times writes `$03` at `X = 16` into
    ///      `$0310`!
    ///    - In the **corrected twin** (`guarded == true`): `CPX #$10; BCS skip`
    ///      guards every store and prevents `$0020` from exceeding 15.
    /// 4. Dispatches `LDA $0310; STY $12; JSR JumpEngine`:
    ///    - Entry 0: `$80A0` (normal handler, `RTS`)
    ///    - Entry 1: `$80A1` (normal handler, `RTS`)
    ///    - Entry 2: `$2000` (non-PRG decoy, tests not stopping at first non-PRG)
    ///    - Entry 3: `$0010` (controller-data RAM byte!)
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn build_buffer_overflow_test_rom(guarded: bool) -> Vec<u8> {
        let mut rom = vec![0_u8; 16 + 32 * 1024 + 8 * 1024];
        // iNES header: 2x 16 KiB PRG, 1x 8 KiB CHR, mapper 0.
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;

        let prg = &mut rom[16..16 + 32 * 1024];
        let write_at = |prg: &mut [u8], addr: u16, code: &[u8]| {
            let off = usize::from(addr - 0x8000);
            prg[off..off + code.len()].copy_from_slice(code);
        };

        // $8000: Reset routine — init SP, clear ZP/page3, enable NMI, idle loop.
        #[rustfmt::skip]
        let reset: &[u8] = &[
            0x78,             // SEI
            0xD8,             // CLD
            0xA2, 0xFF,       // LDX #$FF
            0x9A,             // TXS
            0xA9, 0x00,       // LDA #$00
            0x85, 0x10,       // STA $10 (pad1)
            0x85, 0x11,       // STA $11 (prev_pad1)
            0x85, 0x20,       // STA $20 (buf_offset)
            0x8D, 0x10, 0x03, // STA $0310 (mode selector = 0)
            0xA9, 0x80,       // LDA #$80 (enable NMI)
            0x8D, 0x00, 0x20, // STA $2000
            // $8015: forever: JMP $8015
            0x4C, 0x15, 0x80,
        ];
        write_at(prg, 0x8000, reset);

        // $8020: NMI handler
        // 1. Poll controller 1 into $10 (preserving previous in $11)
        // 2. Call $8060 (UpdateBuffer)
        // 3. Call $80B0 (DispatchMode)
        // 4. RTI
        #[rustfmt::skip]
        let nmi: &[u8] = &[
            0xA5, 0x10,       // LDA $10
            0x85, 0x11,       // STA $11 (prev_pad1)
            0xA9, 0x01,       // LDA #$01
            0x8D, 0x16, 0x40, // STA $4016 (strobe high)
            0xA9, 0x00,       // LDA #$00
            0x8D, 0x16, 0x40, // STA $4016 (strobe low)
            0xA2, 0x08,       // LDX #$08
            // $8030: poll_loop
            0xAD, 0x16, 0x40, // LDA $4016
            0x4A,             // LSR A
            0x26, 0x10,       // ROL $10
            0xCA,             // DEX
            0xD0, 0xF7,       // BNE $8030 (-9)
            0x20, 0x60, 0x80, // JSR $8060 (UpdateBuffer)
            0x20, 0xB0, 0x80, // JSR $80B0 (DispatchMode)
            0x40,             // RTI
        ];
        write_at(prg, 0x8020, nmi);

        // $8060: UpdateBuffer
        // If B ($40) not pressed: clear $20 = 0.
        // If A ($80) newly pressed (in $10 and not in $11):
        //   append 4 bytes of $03 to $0300,X (X = $20) and advance $20 += 4.
        // Note: NES standard serial order shifts A first -> bit 7 = A ($80), bit 6 = B ($40).
        if guarded {
            #[rustfmt::skip]
            let update_guarded: &[u8] = &[
                0xA5, 0x10,       // $8060: LDA $10
                0x29, 0x40,       // $8062: AND #$40 (B held?)
                0xD0, 0x04,       // $8064: BNE +4 -> $806A
                0xA9, 0x00,       // $8066: LDA #$00
                0x85, 0x20,       // $8068: STA $20
                // Check rising edge of A ($80)
                0xA5, 0x10,       // $806A: LDA $10
                0x29, 0x80,       // $806C: AND #$80
                0xF0, 0x28,       // $806E: BEQ $8098 (done)
                0xA5, 0x11,       // $8070: LDA $11
                0x29, 0x80,       // $8072: AND #$80
                0xD0, 0x22,       // $8074: BNE $8098 (done)
                // Append up to 4 bytes with explicit bounds check against #$10
                0xA0, 0x04,       // $8076: LDY #$04
                0xA6, 0x20,       // $8078: LDX $20
                // $807A: write_loop
                0xE0, 0x10,       // $807A: CPX #$10
                0xB0, 0x1A,       // $807C: BCS $8098 (done: X >= 16!)
                0xA9, 0x03,       // $807E: LDA #$03
                0x9D, 0x00, 0x03, // $8080: STA $0300,X
                0xE8,             // $8083: INX
                0x86, 0x20,       // $8084: STX $20
                0x88,             // $8086: DEY
                0xD0, 0xF1,       // $8087: BNE $807A (-15)
                0x60,             // $8089: RTS
            ];
            write_at(prg, 0x8060, update_guarded);
            write_at(prg, 0x8098, &[0x60]); // RTS at $8098
        } else {
            #[rustfmt::skip]
            let update_buggy: &[u8] = &[
                0xA5, 0x10,       // $8060: LDA $10
                0x29, 0x40,       // $8062: AND #$40 (B held?)
                0xD0, 0x04,       // $8064: BNE +4 -> $806A
                0xA9, 0x00,       // $8066: LDA #$00
                0x85, 0x20,       // $8068: STA $20
                // Check rising edge of A ($80)
                0xA5, 0x10,       // $806A: LDA $10
                0x29, 0x80,       // $806C: AND #$80
                0xF0, 0x28,       // $806E: BEQ $8098 (done)
                0xA5, 0x11,       // $8070: LDA $11
                0x29, 0x80,       // $8072: AND #$80
                0xD0, 0x22,       // $8074: BNE $8098 (done)
                // Append 4 bytes WITHOUT bounds check!
                0xA0, 0x04,       // $8076: LDY #$04
                0xA6, 0x20,       // $8078: LDX $20
                // $807A: write_loop
                0xA9, 0x03,       // $807A: LDA #$03
                0x9D, 0x00, 0x03, // $807C: STA $0300,X
                0xE8,             // $807F: INX
                0x86, 0x20,       // $8080: STX $20
                0x88,             // $8082: DEY
                0xD0, 0xF5,       // $8083: BNE $807A (-11)
                0x60,             // $8085: RTS
            ];
            write_at(prg, 0x8060, update_buggy);
            write_at(prg, 0x8098, &[0x60]); // RTS at $8098
        }

        // $80A0 / $80A1: valid dispatch handlers (just RTS; $80A0 also toggles $0310 between 0 and 1 if Select pressed)
        write_at(prg, 0x80A0, &[0x60, 0x60]);

        // $80B0: DispatchMode
        // Loads $0310, stores Y to $12 (non-A instruction before JSR!), calls JumpEngine ($80D0).
        // Inline table at $80B8:
        //   idx 0: $80A0 (PRG)
        //   idx 1: $80A1 (PRG)
        //   idx 2: $2000 (non-PRG decoy)
        //   idx 3: $0010 (controller-data RAM!)
        #[rustfmt::skip]
        let dispatch_mode: &[u8] = &[
            0xAD, 0x10, 0x03, // $80B0: LDA $0310
            0x84, 0x12,       // $80B3: STY $12
            0x20, 0xD0, 0x80, // $80B5: JSR $80D0 (JumpEngine)
            0xA0, 0x80,       // $80B8: .dw $80A0 (idx 0)
            0xA1, 0x80,       // $80BA: .dw $80A1 (idx 1)
            0x00, 0x20,       // $80BC: .dw $2000 (idx 2, decoy)
            0x10, 0x00,       // $80BE: .dw $0010 (idx 3, controller RAM!)
        ];
        write_at(prg, 0x80B0, dispatch_mode);

        // $80D0: Classic 6502 JumpEngine helper (pulls JSR return addr into $04/$05,
        // indexes by 2*A+1 into $06/$07, jumps indirect via JMP ($0006)).
        #[rustfmt::skip]
        let jump_engine: &[u8] = &[
            0x0A,             // ASL A
            0xA8,             // TAY
            0x68,             // PLA
            0x85, 0x04,       // STA $04
            0x68,             // PLA
            0x85, 0x05,       // STA $05
            0xC8,             // INY
            0xB1, 0x04,       // LDA ($04),Y
            0x85, 0x06,       // STA $06
            0xC8,             // INY
            0xB1, 0x04,       // LDA ($04),Y
            0x85, 0x07,       // STA $07
            0x6C, 0x06, 0x00, // JMP ($0006)
        ];
        write_at(prg, 0x80D0, jump_engine);

        // Hardware vectors: NMI=$8020, RESET=$8000, IRQ=$80A0
        write_at(prg, 0xFFFA, &[0x20, 0x80, 0x00, 0x80, 0xA0, 0x80]);

        rom
    }

    /// Build a second original NROM test ROM with a clearly different bug shape
    /// from [`build_buffer_overflow_test_rom`]:
    ///
    /// - **No append-offset RAM variable:** uses an `INX` scan loop over a
    ///   fixed zero-page entity table (`$0040-$0043`) with zero-page indexed
    ///   stores (`STA $40,X` and `STA $41,X`).
    /// - **No `JumpEngine` inline table:** dispatches via a standalone indirect
    ///   jump `JMP ($0044)` through a 2-byte RAM function pointer initialized to
    ///   safe ROM handler `$8100` (`$44 = $00`, `$45 = $81`).
    /// - Holding `Right` (`$01`) and tapping `B` (`$40`) spawns entries into the
    ///   first zero byte of `$40,X`, writing `$10` at `$40,X` and `$00` at
    ///   `$41,X`.
    ///   - In the **buggy** ROM (`guarded == false`): no `CPX #$02` guard, so
    ///     the 5th spawn (`X = 4`) overwrites `($0044)` with `$0010`
    ///     (controller-data RAM), and `JMP ($0044)` jumps straight into `$0010`.
    ///   - In the **corrected twin** (`guarded == true`): `CPX #$02; BCS done`
    ///     bounds `X <= 1`, proving both `$40,X` and `$41,X` safe against `$44`.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn build_indirect_jump_zp_wrap_test_rom(guarded: bool) -> Vec<u8> {
        let mut rom = vec![0_u8; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;

        let prg = &mut rom[16..16 + 32 * 1024];
        let write_at = |prg: &mut [u8], addr: u16, code: &[u8]| {
            let off = usize::from(addr - 0x8000);
            prg[off..off + code.len()].copy_from_slice(code);
        };

        // $8000: Reset — init SP, controller bytes, indirect pointer ($0044) = $8100, enable NMI.
        #[rustfmt::skip]
        let reset: &[u8] = &[
            0x78,             // $8000: SEI
            0xD8,             // $8001: CLD
            0xA2, 0xFF,       // $8002: LDX #$FF
            0x9A,             // $8004: TXS
            0xA9, 0x00,       // $8005: LDA #$00
            0x85, 0x10,       // $8007: STA $10 (pad1)
            0x85, 0x11,       // $8009: STA $11 (prev_pad1)
            0x85, 0x44,       // $800B: STA $44 (handler ptr lo = $00)
            0xA9, 0x81,       // $800D: LDA #$81
            0x85, 0x45,       // $800F: STA $45 (handler ptr hi = $81)
            0xA9, 0x80,       // $8011: LDA #$80 (enable NMI)
            0x8D, 0x00, 0x20, // $8013: STA $2000
            0x4C, 0x16, 0x80, // $8016: JMP $8016
        ];
        write_at(prg, 0x8000, reset);

        // $8020: NMI handler — poll $4016 -> $10, SpawnEntity ($8060), CallHandler ($80B0), RTI.
        #[rustfmt::skip]
        let nmi: &[u8] = &[
            0xA5, 0x10,       // LDA $10
            0x85, 0x11,       // STA $11
            0xA9, 0x01,       // LDA #$01
            0x8D, 0x16, 0x40, // STA $4016
            0xA9, 0x00,       // LDA #$00
            0x8D, 0x16, 0x40, // STA $4016
            0xA2, 0x08,       // LDX #$08
            0xAD, 0x16, 0x40, // $8030: LDA $4016
            0x4A,             // LSR A
            0x26, 0x10,       // ROL $10
            0xCA,             // DEX
            0xD0, 0xF7,       // BNE $8030
            0x20, 0x60, 0x80, // JSR $8060 (SpawnEntity)
            0x20, 0xB0, 0x80, // JSR $80B0 (CallHandler)
            0x40,             // RTI
        ];
        write_at(prg, 0x8020, nmi);

        // $8060: SpawnEntity — when Right ($01) held and B ($40) newly pressed,
        // scan $40,X for zero and write $10 to $40,X and $00 to $41,X.
        if guarded {
            #[rustfmt::skip]
            let spawn_guarded: &[u8] = &[
                0xA5, 0x10, // $8060: LDA $10
                0x29, 0x01, // $8062: AND #$01 (Right)
                0xF0, 0x32, // $8064: BEQ $8098
                0xA5, 0x10, // $8066: LDA $10
                0x29, 0x40, // $8068: AND #$40 (B)
                0xF0, 0x2C, // $806A: BEQ $8098
                0xA5, 0x11, // $806C: LDA $11
                0x29, 0x40, // $806E: AND #$40 (prev B)
                0xD0, 0x26, // $8070: BNE $8098
                0xA2, 0x00, // $8072: LDX #$00
                // $8074: scan_loop (guarded: X < 2, so $40,X <= $41 and $41,X <= $42 < $44)
                0xE0, 0x02, // $8074: CPX #$02
                0xB0, 0x20, // $8076: BCS $8098
                0xB5, 0x40, // $8078: LDA $40,X
                0xF0, 0x03, // $807A: BEQ $807F
                0xE8,       // $807C: INX
                0xD0, 0xF5, // $807D: BNE $8074
                0xA9, 0x10, // $807F: LDA #$10
                0x95, 0x40, // $8081: STA $40,X
                0xA9, 0x00, // $8083: LDA #$00
                0x95, 0x41, // $8085: STA $41,X
                0x60,       // $8087: RTS
            ];
            write_at(prg, 0x8060, spawn_guarded);
        } else {
            #[rustfmt::skip]
            let spawn_buggy: &[u8] = &[
                0xA5, 0x10, // $8060: LDA $10
                0x29, 0x01, // $8062: AND #$01 (Right)
                0xF0, 0x32, // $8064: BEQ $8098
                0xA5, 0x10, // $8066: LDA $10
                0x29, 0x40, // $8068: AND #$40 (B)
                0xF0, 0x2C, // $806A: BEQ $8098
                0xA5, 0x11, // $806C: LDA $11
                0x29, 0x40, // $806E: AND #$40 (prev B)
                0xD0, 0x26, // $8070: BNE $8098
                0xA2, 0x00, // $8072: LDX #$00
                // $8074: scan_loop (UNBOUNDED!)
                0xB5, 0x40, // $8074: LDA $40,X
                0xF0, 0x03, // $8076: BEQ $807B
                0xE8,       // $8078: INX
                0xD0, 0xF9, // $8079: BNE $8074
                0xA9, 0x10, // $807B: LDA #$10
                0x95, 0x40, // $807D: STA $40,X
                0xA9, 0x00, // $807F: LDA #$00
                0x95, 0x41, // $8081: STA $41,X
                0x60,       // $8083: RTS
            ];
            write_at(prg, 0x8060, spawn_buggy);
        }
        write_at(prg, 0x8098, &[0x60]); // RTS

        // $80B0: standalone indirect jump through RAM pointer ($0044/$0045).
        write_at(prg, 0x80B0, &[0x6C, 0x44, 0x00]); // JMP ($0044)
                                                    // $8100: safe ROM handler (RTS).
        write_at(prg, 0x8100, &[0x60]);
        // Hardware vectors: NMI=$8020, RESET=$8000, IRQ=$8100.
        write_at(prg, 0xFFFA, &[0x20, 0x80, 0x00, 0x80, 0x00, 0x81]);

        rom
    }
}

#[cfg(test)]
mod tests {
    use super::synthetic_roms::{
        build_buffer_overflow_test_rom, build_indirect_jump_zp_wrap_test_rom,
    };
    use super::{scan_ram_glitches_nrom, DispatchSelectorOrigin, IndexOrigin};
    use nes_cartridge::Cartridge;

    #[test]
    fn static_scan_flags_planted_ram_buffer_overflow_and_chain() {
        let rom_bytes = build_buffer_overflow_test_rom(false);
        let cart = Cartridge::from_bytes(&rom_bytes).expect("synthetic buggy ROM parses");
        let report = scan_ram_glitches_nrom(&cart.prg_rom, Cartridge::compute_sha256(&rom_bytes))
            .expect("scan succeeds");

        assert_eq!(report.coverage.flagged_unsafe_stores, 1);
        let store = &report.unsafe_ram_stores[0];
        assert_eq!(store.pc, 0x807C);
        assert_eq!(store.base, 0x0300);
        assert_eq!(store.inferred_extent, 16);
        assert_eq!(store.boundary_address, Some(0x0310));
        assert_eq!(store.risk_tier, 1);
        assert!(matches!(
            store.index_origin,
            IndexOrigin::RamCell {
                address: 0x0020,
                has_accumulator_writer: true,
                ..
            }
        ));

        // Dispatch site must recover $0310 past `STY $12` AND find $0010 past decoy $2000.
        assert_eq!(report.dispatch_sites.len(), 1);
        let site = &report.dispatch_sites[0];
        assert_eq!(site.call_address, 0x80B5);
        assert_eq!(site.static_table_len, 2);
        assert!(site.unguarded);
        assert_eq!(
            site.selector_origin,
            DispatchSelectorOrigin::DirectRam {
                address: 0x0310,
                load_pc: 0x80B0,
            }
        );
        assert!(site
            .internal_ram_targets
            .iter()
            .any(|t| t.table_index == 3 && t.target_pc == 0x0010));

        // Corruption chain must link $807C ($0300,X) -> $0310 -> $80B5 -> $0010.
        assert_eq!(report.corruption_chains.len(), 1);
        let chain = &report.corruption_chains[0];
        assert_eq!(chain.hops.len(), 1);
        assert_eq!(chain.hops[0].store_pc, 0x807C);
        assert_eq!(chain.hops[0].corrupted_cell, 0x0310);
        assert_eq!(chain.hops[0].required_offset, 16);
        assert_eq!(chain.dispatch_call_pc, 0x80B5);
    }

    #[test]
    fn static_scan_reports_nothing_on_corrected_twin_rom() {
        let rom_bytes = build_buffer_overflow_test_rom(true);
        let cart = Cartridge::from_bytes(&rom_bytes).expect("synthetic guarded ROM parses");
        let report = scan_ram_glitches_nrom(&cart.prg_rom, Cartridge::compute_sha256(&rom_bytes))
            .expect("scan succeeds");

        assert_eq!(
            report.coverage.flagged_unsafe_stores, 0,
            "corrected twin should flag zero unsafe stores: {:?}",
            report.unsafe_ram_stores
        );
        assert!(report.unsafe_ram_stores.is_empty());
        assert!(report.corruption_chains.is_empty());
        assert_eq!(report.coverage.total_ram_indexed_stores, 1);
        assert_eq!(report.coverage.proven_safe_stores, 1);
        assert!(!report.coverage.not_covered.is_empty());
    }

    #[test]
    fn static_scan_flags_planted_indirect_jmp_slot_loop_and_chain() {
        let rom_bytes = build_indirect_jump_zp_wrap_test_rom(false);
        let cart = Cartridge::from_bytes(&rom_bytes).expect("synthetic indirect-jmp ROM parses");
        let report = scan_ram_glitches_nrom(&cart.prg_rom, Cartridge::compute_sha256(&rom_bytes))
            .expect("scan succeeds");

        assert_eq!(report.coverage.flagged_unsafe_stores, 2);
        assert_eq!(report.coverage.confirmed_dedicated_leads, 2);
        assert_eq!(report.dispatch_sites.len(), 0);
        assert_eq!(report.indirect_jump_sites.len(), 1);
        assert_eq!(report.indirect_jump_sites[0].jmp_address, 0x80B0);
        assert_eq!(report.indirect_jump_sites[0].pointer_lo, 0x0044);
        assert_eq!(report.indirect_jump_sites[0].pointer_hi, 0x0045);
        assert!(
            report
                .unsafe_ram_stores
                .iter()
                .any(|s| s.pc == 0x807D
                    && matches!(s.index_origin, IndexOrigin::UnboundedLoop { .. }))
        );
        assert!(report
            .corruption_chains
            .iter()
            .any(|c| c.dispatch_call_pc == 0x80B0 && c.final_cell == 0x0044));
    }

    #[test]
    fn static_scan_reports_nothing_on_guarded_indirect_jmp_twin_rom() {
        let rom_bytes = build_indirect_jump_zp_wrap_test_rom(true);
        let cart =
            Cartridge::from_bytes(&rom_bytes).expect("synthetic guarded indirect-jmp ROM parses");
        let report = scan_ram_glitches_nrom(&cart.prg_rom, Cartridge::compute_sha256(&rom_bytes))
            .expect("scan succeeds");

        assert_eq!(
            report.coverage.flagged_unsafe_stores, 0,
            "guarded twin should flag zero unsafe stores: {:?}",
            report.unsafe_ram_stores
        );
        assert_eq!(report.coverage.total_ram_indexed_stores, 2);
        assert_eq!(report.coverage.proven_safe_stores, 2);
        assert!(report.corruption_chains.is_empty());
    }
}
