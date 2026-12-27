//! Static prover for the indirect-store (pointer-write) surface.
//!
//! Every prior closure in this research bounds a **control-transfer** surface,
//! or bounds a write whose base address is encoded in the opcode. A store
//! through a RAM-held 16-bit pointer - `sta ($zp),y` and `sta ($zp,x)` - is
//! neither: the opcode carries no base, so `base..base+255` reasoning does not
//! apply, and the `ObjectOffset` reachability prover bounds an *index* rather
//! than a *pointer*.
//!
//! This module enumerates that surface and bounds it. It decodes PRG by
//! recursive descent from the hardware vectors plus supplied dispatch-table
//! entries, finds every indirect store, and resolves the reaching definitions of
//! each pointer byte.
//!
//! **This is a lead-generator, not a soundness proof.** Known gaps, each found
//! by independent review rather than by testing: `sta ($zp,x)` provenance is not
//! implemented at all (it dereferences `($zp + X) & $FF`); a pointer byte may be
//! clobbered through paths the analysis only approximates; the index bound is
//! intraprocedural; decoding stops silently at any unmodelled opcode; and
//! discovery matches one dispatch idiom. Treat "producer-found" as "a producer
//! was located on the paths walked", never as "the pointer is bounded".
//!
//! The step that matters is the **callee summary**. A backward walk that treats
//! `JSR` as opaque reports that most sites inherit their pointer from an unknown
//! caller, which is a false "unbounded" verdict; SMB1 produces five such
//! artifacts out of nine sites. Computing, as a fixpoint over the call graph,
//! whether a routine may transitively write a given zero-page byte resolves
//! every site to a dominating producer instead.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use crate::prg_decode::{
    branch_target, decode_with_discovery, ram_alias, render, routine_body, Decoded, Insn, Mode,
};
/// Re-exported so callers keep using `write_surface::{EntryPoint, PrgImage, PrgLayout}`.
pub use crate::prg_decode::{EntryPoint, PrgImage, PrgLayout};

/// Report schema identifier.
pub const WRITE_SURFACE_SCHEMA: &str = "nes-indirect-write-surface";
/// Current report version for [`WRITE_SURFACE_SCHEMA`].
pub const WRITE_SURFACE_SCHEMA_VERSION: u32 = 3;

/// A resolved definition of one pointer byte.
#[derive(Debug, Clone, Serialize)]
pub struct PointerDefinition {
    /// Instruction that writes the byte, or the `JSR` that reaches a writer.
    pub pc: u16,
    /// Rendered instruction text.
    pub instruction: String,
    /// `direct` when the instruction itself stores, `call` when a callee does.
    pub kind: &'static str,
    /// Callee entry address when `kind` is `call`.
    pub callee: Option<u16>,
}

/// One indirect access - store or load - and the provenance of its pointer.
#[derive(Debug, Clone, Serialize)]
pub struct IndirectAccess {
    /// Address of the store instruction.
    pub pc: u16,
    /// Rendered instruction text.
    pub instruction: String,
    /// Zero-page address holding the pointer low byte.
    pub pointer: u8,
    /// Reaching definitions of the pointer low byte.
    pub low_definitions: Vec<PointerDefinition>,
    /// Reaching definitions of the pointer high byte.
    pub high_definitions: Vec<PointerDefinition>,
    /// Call sites reached without finding a definition, i.e. inherited state.
    pub unresolved_entries: Vec<u16>,
}

/// Whether an indexed table access reads or writes.
///
/// A table over-write corrupts the object after the table, not merely the value
/// loaded, so the two are worth telling apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TableAccess {
    /// The instruction loads from the table.
    Read,
    /// The instruction stores through the table base.
    Write,
}

/// Whether an indexed access can run past `$FFFF` and wrap into RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum WrapVerdict {
    /// The table is low enough that a full-byte index cannot reach `$FFFF`, or
    /// the proven index stops short of it.
    DoesNotWrap,
    /// The proven index reaches past `$FFFF`.
    Wraps,
    /// The table can reach `$FFFF` but the index is unproven, so this is
    /// unknown - deliberately not folded into `DoesNotWrap`.
    Unproven,
}

/// An indexed table read whose reachable span runs off the end of its table
/// into bytes the decoder proved are instructions.
///
/// A table read is only safe while its index stays inside the table. Because a
/// 6502 index is a full byte, `lda TABLE,y` can reach `TABLE+255`; when the
/// bytes shortly after `TABLE` are decoded instructions, the table is provably
/// shorter than the index can reach and every index past its extent loads an
/// opcode byte as data. `GetBlockBufferAddr` in SMB1 is the canonical instance:
/// a two-entry table read with a four-bit index.
#[derive(Debug, Clone, Serialize)]
pub struct TableEscape {
    /// Address of the indexed load.
    pub pc: u16,
    /// Rendered instruction text.
    pub instruction: String,
    /// Table base encoded in the instruction.
    pub table: u16,
    /// Bytes from the base until the first byte that is part of an instruction.
    ///
    /// This is the **conservative** extent and the one the flag uses: no table
    /// can be longer than this, whatever else sits inside the span.
    pub safe_extent: u16,
    /// Bytes from the base until the next address the ROM names as an operand
    /// base, when one falls inside the span.
    ///
    /// Usually the tighter and truer table length, but not sound on its own: a
    /// ROM that deliberately indexes one table at two offsets - `lda TABLE,y`
    /// and `lda TABLE+1,y` - names a base inside its own table and truncates
    /// this estimate. Reported for severity, never used for the flag.
    pub extent_to_next_named: Option<u16>,
    /// First address in the span that is an instruction byte.
    /// First decoded code byte at or after the table, which is what bounds its
    /// extent. `None` for a table bounded by the cartridge edge instead: there
    /// is no code byte there, and fabricating `$FFFF` understated the extent by
    /// one and claimed a boundary that does not exist.
    pub first_code_byte: Option<u16>,
    /// Whether the loaded value is stored into a zero-page pointer that an
    /// indirect access later dereferences.
    pub feeds_indirect_pointer: bool,
    /// Whether the instruction reads the table or writes through it. A table
    /// over-write corrupts the object after the table, not merely the value
    /// loaded, so the two are worth telling apart.
    pub access: TableAccess,
    /// Largest index the analysis can prove the register reaches, when the
    /// producing pattern is one it recognises.
    pub proven_index_max: Option<u16>,
    /// Set when the span reachable from this base crosses `$FFFF` and wraps
    /// into RAM.
    ///
    /// This is a different and more serious condition than running into code:
    /// the read leaves the cartridge entirely and returns whatever RAM holds.
    /// It is detected from the address arithmetic rather than from
    /// `code_bytes`, because no decoded code exists below `$8000` to bound the
    /// span against.
    /// Whether the access can wrap past `$FFFF` into RAM. Three states, not
    /// two: an unproven index over a high table is unknown, and collapsing that
    /// into "does not wrap" reports an unknown as safe.
    pub wrap: WrapVerdict,
    /// The first index at which the read wraps past `$FFFF`, when it can.
    pub first_wrapping_index: Option<u16>,
    /// Set when `proven_index_max` is at least `safe_extent`: the index bound
    /// provable from the local instruction stream reaches past the table.
    ///
    /// This is a **candidate**, not a proof of over-read. The bound is
    /// intraprocedural, so a caller may restrict the index further - SMB1's
    /// `GetBlockBufferAddr` has a local bound of 15 against a 2-entry table, yet
    /// both of its callers pass a value that keeps the index in `{0,1}`.
    /// Deciding reachability needs the same interprocedural argument the
    /// pointer analysis performs. What this flag buys is the shortlist: it turns
    /// "read the whole ROM looking for this shape" into a handful of ranked
    /// leads.
    pub index_bound_exceeds_table: bool,
}

/// How tightly the analysis can bound one store's destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ReachBound {
    /// The destination is a single address encoded in the instruction.
    Exact,
    /// Indexed, and the index is proved to stay within a known bound.
    BoundedIndex,
    /// Indexed, and no bound could be proved, so the full 256-byte span is
    /// assumed. This is the class that needs a reachability argument.
    UnprovenIndex,
    /// The destination comes from a RAM-held pointer.
    PointerDerived,
}

/// A store that can write somewhere inside a queried address range.
#[derive(Debug, Clone, Serialize)]
pub struct RangeWriter {
    /// Address of the store.
    pub pc: u16,
    /// Rendered instruction text.
    pub instruction: String,
    /// Base address encoded in the instruction, where there is one.
    pub base: u16,
    /// Lowest address the store can reach.
    pub reach_low: u16,
    /// Highest address the store can reach.
    pub reach_high: u16,
    /// Largest index the analysis could prove, when it could prove one.
    pub proven_index_max: Option<u16>,
    /// How the destination is bounded.
    pub bound: ReachBound,
    /// Set when the store reaches the range only through a RAM mirror.
    pub via_ram_mirror: bool,
}

/// The indirect-store surface of one PRG image.
#[derive(Debug, Clone, Serialize)]
pub struct WriteSurfaceReport {
    /// Schema identifier.
    pub schema: &'static str,
    /// Schema version.
    pub schema_version: u32,
    /// SHA-256 of the ROM file the surface was read from.
    pub rom_sha256: String,
    /// Entry points the recursive descent started from.
    pub entry_points: Vec<u16>,
    /// Number of distinct decoded instructions.
    pub decoded_instructions: usize,
    /// Every `sta ($zp),y` found.
    pub indirect_y_stores: Vec<IndirectAccess>,
    /// Every `sta ($zp,x)` found.
    pub indirect_x_stores: Vec<IndirectAccess>,
    /// Count of `lda ($zp),y` sites, recorded for contrast.
    pub indirect_loads: usize,
    /// `lda ($nn,x)` sites. Counted separately, and deliberately *not* folded
    /// into `indirect_loads`, which must keep matching `indirect_load_sites`.
    /// Its pointer pair depends on X, so provenance is not resolved for it - but
    /// it is counted, or a claim to have enumerated every RAM-held read pointer
    /// would rest on an opcode the scan never looked at.
    pub indirect_loads_x: usize,
    /// Every indirect *load*, with the provenance of its pointer.
    ///
    /// A read through a RAM-held pointer is the mirror of the write surface,
    /// and is what a level-data or table-pointer route turns on: the question
    /// is not "what can this write" but "where can this read from".
    pub indirect_load_sites: Vec<IndirectAccess>,
    /// Stores for which the backward walk located at least one producer on
    /// every path it explored without reaching a routine entry.
    ///
    /// This is **not** "the pointer is bounded". The walk records a routine
    /// entry as an escape without proving that every caller fails to define the
    /// byte, so a pointer that all callers do initialise still counts here as
    /// having escaped. The quantity reported is exactly what the walk computes.
    pub stores_with_producers: usize,
    /// Stores whose walk reached a routine entry, i.e. the pointer may be
    /// inherited from a caller the walk did not resolve.
    pub stores_with_escapes: usize,
    /// Opcodes the decoder does not model, each of which ended a descent.
    /// A non-zero count means the decode is incomplete.
    pub undecodable_opcode_stops: usize,
    /// The address and byte at which each such descent ended, so an incomplete
    /// decode can be diagnosed rather than merely counted.
    pub undecodable_opcode_sites: Vec<(u16, u8)>,
    /// Whether inline-table discovery reached its pass limit, meaning more
    /// vectors might exist than were added as roots.
    pub discovery_hit_pass_limit: bool,
    /// Indexed table reads whose span runs into decoded instruction bytes.
    pub table_escapes: Vec<TableEscape>,
    /// The address range the reach analysis was asked about, when it was.
    pub reach_range: Option<(u16, u16)>,
    /// Stores that can write inside `reach_range`.
    pub range_writers: Vec<RangeWriter>,
}

/// A write that definitely targets `zp`.
fn is_definition(insn: Insn, zp: u8) -> bool {
    insn.mode == Mode::Zp
        && insn.operand == u16::from(zp)
        && matches!(
            insn.mnemonic,
            "STA" | "STX" | "STY" | "INC" | "DEC" | "ASL" | "LSR" | "ROL" | "ROR"
        )
}

/// A write that *might* target `zp` without the analysis being able to tell.
///
/// An indexed zero-page write can land anywhere in the page, an absolute write
/// into `$0000-$1FFF` can hit the byte through a RAM mirror, and an indirect
/// write goes wherever its pointer says. None of these can be proved to miss,
/// so each defeats a must-define claim and counts as a possible producer.
fn may_clobber(insn: Insn, zp: u8) -> bool {
    if is_definition(insn, zp) {
        return true;
    }
    let writes = matches!(
        insn.mnemonic,
        "STA" | "STX" | "STY" | "INC" | "DEC" | "ASL" | "LSR" | "ROL" | "ROR"
    );
    if !writes {
        return false;
    }
    match insn.mode {
        Mode::ZpX | Mode::ZpY | Mode::IzX | Mode::IzY => true,
        Mode::Abs | Mode::AbX | Mode::AbY => {
            // Any absolute write below $2000 mirrors into the zero page.
            insn.operand < 0x2000
        }
        _ => false,
    }
}

/// Fixpoint over the call graph: may routine `entry` transitively write `zp`?
///
/// This is the step that distinguishes a real unbounded pointer from an
/// artifact of treating `JSR` as opaque.
fn may_define(decoded: &Decoded, zp: u8) -> BTreeMap<u16, bool> {
    let mut summary: BTreeMap<u16, bool> = BTreeMap::new();
    let mut bodies: BTreeMap<u16, BTreeSet<u16>> = BTreeMap::new();
    let entries: Vec<u16> = decoded.callers.keys().copied().collect();
    loop {
        let mut changed = false;
        for entry in &entries {
            if summary.get(entry).copied().unwrap_or(false) {
                continue;
            }
            let body = routine_body(decoded, *entry, &mut bodies);
            let defines = body.iter().any(|pc| {
                decoded
                    .insns
                    .get(pc)
                    .is_some_and(|insn| may_clobber(*insn, zp))
                    || decoded
                        .calls
                        .get(pc)
                        .is_some_and(|callee| summary.get(callee).copied().unwrap_or(false))
            });
            if defines {
                summary.insert(*entry, true);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    summary
}

/// Does **every** path from a routine's entry to a return pass through a write
/// to `zp`?
///
/// This is the killing summary. `may_define` is existential and cannot stop a
/// backward walk: a callee that writes the pointer on one branch leaves it
/// inherited on another, so treating "may" as "does" would report a store as
/// bounded by a producer that a different path bypasses. Only a must-define
/// callee genuinely kills the inherited value.
///
/// The per-routine analysis is a backward all-paths dataflow started optimistic
/// and iterated down, which is the correct direction for a must-property in the
/// presence of loops. An outer pass repeats it until the call-graph summaries
/// stop changing.
///
/// Decoder roots do **not** weaken this, unlike the other walks in this module.
/// The property is "every path *from this entry* defines `zp`", and it is used
/// only at a `JSR` to that entry. A root landing inside the body is a different
/// way into the routine, not an extra path from the entry, so it cannot falsify
/// the summary a call site relies on. Audited 2026-08-25 after the same
/// roots-are-not-edges defect was found in four other analyses.
fn must_define(decoded: &Decoded, zp: u8) -> BTreeMap<u16, bool> {
    let mut summary: BTreeMap<u16, bool> = BTreeMap::new();
    let mut bodies: BTreeMap<u16, BTreeSet<u16>> = BTreeMap::new();
    let entries: Vec<u16> = decoded.callers.keys().copied().collect();
    let mut outer_converged = false;
    for _ in 0..=entries.len() {
        let mut changed = false;
        for entry in &entries {
            let body = routine_body(decoded, *entry, &mut bodies);
            // Optimistic start; a must-property shrinks towards its fixpoint.
            let mut defined: BTreeMap<u16, bool> = body.iter().map(|pc| (*pc, true)).collect();
            let mut converged = false;
            for _ in 0..=body.len() + 1 {
                let mut inner_changed = false;
                for pc in &body {
                    let Some(insn) = decoded.insns.get(pc) else {
                        continue;
                    };
                    // Only a definite write establishes the value. A possible
                    // clobber neither establishes nor preserves it.
                    let defines_here = is_definition(*insn, zp)
                        || decoded
                            .calls
                            .get(pc)
                            .is_some_and(|callee| summary.get(callee).copied().unwrap_or(false));
                    let here = if defines_here {
                        true
                    } else {
                        let successors = decoded.successors.get(pc);
                        match successors {
                            // A return leaves the routine without defining it.
                            Some(next) if !next.is_empty() => next
                                .iter()
                                .all(|target| defined.get(target).copied().unwrap_or(false)),
                            _ => false,
                        }
                    };
                    if defined.get(pc).copied().unwrap_or(false) != here {
                        defined.insert(*pc, here);
                        inner_changed = true;
                    }
                }
                if !inner_changed {
                    converged = true;
                    break;
                }
            }
            // A dataflow that did not reach its fixpoint is still optimistic, so
            // reporting it would permit a false killing definition. Fail closed.
            let value = converged && defined.get(entry).copied().unwrap_or(false);
            if summary.get(entry).copied().unwrap_or(false) != value {
                summary.insert(*entry, value);
                changed = true;
            }
        }
        if !changed {
            outer_converged = true;
            break;
        }
    }
    // A call-graph fixpoint that did not settle cannot be trusted to have
    // stopped propagating optimistic values, so no routine is treated as
    // killing.
    if !outer_converged {
        return BTreeMap::new();
    }
    summary
}

fn reaching_definitions(
    decoded: &Decoded,
    site: u16,
    zp: u8,
    summary: &BTreeMap<u16, bool>,
    killing: &BTreeMap<u16, bool>,
) -> (Vec<PointerDefinition>, Vec<u16>) {
    let mut definitions: Vec<PointerDefinition> = Vec::new();
    let mut unresolved: BTreeSet<u16> = BTreeSet::new();
    let mut seen: BTreeSet<u16> = BTreeSet::new();
    let mut work: Vec<u16> = decoded
        .predecessors
        .get(&site)
        .map(|set| set.iter().copied().collect())
        .unwrap_or_default();
    // A store with no predecessor at all inherits its pointer from whatever ran
    // before. Reporting that as resolved would understate the surface, which is
    // the failure direction that matters here.
    if work.is_empty() {
        unresolved.insert(site);
    }
    // A decoder root is an entry that leaves no predecessor edge. Control can
    // arrive at the site through it carrying whatever pointer was already in
    // zero page, so a site that is itself a root is unresolved however many
    // ordinary predecessors it also has.
    if decoded.roots.contains(&site) {
        unresolved.insert(site);
    }

    while let Some(pc) = work.pop() {
        if !seen.insert(pc) {
            continue;
        }
        let Some(insn) = decoded.insns.get(&pc).copied() else {
            continue;
        };
        if is_definition(insn, zp) {
            definitions.push(PointerDefinition {
                pc,
                instruction: render(pc, insn),
                kind: "direct",
                callee: None,
            });
            continue;
        }
        // An indexed, mirrored or indirect write may land on the pointer byte
        // without the analysis being able to tell. Record it as a possible
        // producer and keep walking: skipping it would let an older definition
        // be reported while the pointer may since have changed.
        if may_clobber(insn, zp) {
            definitions.push(PointerDefinition {
                pc,
                instruction: render(pc, insn),
                kind: "possible-clobber",
                callee: None,
            });
        }
        if let Some(callee) = decoded.calls.get(&pc) {
            if summary.get(callee).copied().unwrap_or(false) {
                definitions.push(PointerDefinition {
                    pc,
                    instruction: render(pc, insn),
                    kind: "call",
                    callee: Some(*callee),
                });
                // Only a callee that writes the byte on *every* path kills the
                // inherited value. A may-define callee is recorded as a producer
                // but the walk continues, so a branch that bypasses the write is
                // still reported as inherited.
                if killing.get(callee).copied().unwrap_or(false) {
                    continue;
                }
            }
        }
        // About to look further back - but a decoder root has no "further
        // back". Control can enter here with the pointer already holding
        // anything, so that path is unresolved. This sits after the definition
        // and callee-summary branches on purpose: a root that itself defines the
        // pointer, or calls something that does, resolves it before this.
        if decoded.roots.contains(&pc) {
            unresolved.insert(pc);
        }
        match decoded.predecessors.get(&pc) {
            Some(preds) if !preds.is_empty() => work.extend(preds.iter().copied()),
            _ => {
                if let Some(call_sites) = decoded.callers.get(&pc) {
                    for site in call_sites {
                        unresolved.insert(*site);
                        if let Some(preds) = decoded.predecessors.get(site) {
                            work.extend(preds.iter().copied());
                        }
                    }
                } else {
                    unresolved.insert(pc);
                }
            }
        }
    }
    // A walk that ends without finding any definition - including one that
    // simply exhausted a cycle - has not resolved the pointer. Recording the
    // site keeps a loop from masquerading as a bounded producer.
    if definitions.is_empty() {
        unresolved.insert(site);
    }
    definitions.sort_by_key(|definition| definition.pc);
    (definitions, unresolved.into_iter().collect())
}

/// Bound a counter loop's index register from its initialiser and its guard.
///
/// The two shapes that dominate this ROM are a countdown, `ldx #N ... dex /
/// bpl`, and a count-up, `ldx #$00 ... inx / cpx #N / bne`. Both were bounded by
/// hand while closing the stack surface; this is that reading, automated.
///
/// The result is an **over**-approximation: every candidate initialiser and
/// guard found near the loop is taken and the largest kept. That is the correct
/// polarity for a candidate detector, which must not miss an escape - but it
/// means a bound from here is a lead, not a closure.
/// The largest index a zero-terminated scan can reach, read from the table.
///
/// Recognises `ld<r> #$FF / in<r> / lda table,<r> / … / bne back`, where the
/// branch tests the load because nothing between them touches the flags. Such a
/// loop starts at zero and stops at the first `$00` byte, so the table itself
/// gives an exact bound - better than the 255 the wrap admits and better than
/// discarding the evidence entirely.
fn zero_terminated_scan_bound(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    load_pc: u16,
    increment: &str,
) -> Option<u16> {
    let load = decoded.insns.get(&load_pc)?;
    if load.mnemonic != "LDA" || !matches!(load.mode, Mode::AbX | Mode::AbY) {
        return None;
    }
    // The increment must be the instruction before the load.
    let increment_pc = load_pc.wrapping_sub(1);
    let increment_insn = decoded.insns.get(&increment_pc)?;
    if increment_insn.mnemonic != increment {
        return None;
    }

    // The initialiser must load *this* index register with `$FF`. Checking only
    // for an immediate `$FF` accepts `lda #$FF / iny / lda tbl,y`, where Y is
    // whatever the caller left and the terminator bounds nothing.
    let expected_load = if increment == "INX" { "LDX" } else { "LDY" };
    let initialiser_pc = (1..=3u16)
        .map(|back| increment_pc.wrapping_sub(back))
        .find(|candidate| {
            decoded
                .insns
                .get(candidate)
                .is_some_and(|insn| candidate.wrapping_add(insn.mode.length()) == increment_pc)
        })?;
    let initialiser = decoded.insns.get(&initialiser_pc)?;
    if initialiser.mnemonic != expected_load
        || initialiser.mode != Mode::Imm
        || initialiser.operand & 0xFF != 0xFF
    {
        return None;
    }

    // The load must be reachable only through the increment, or some other path
    // enters with an index the terminator does not bound.
    if decoded.predecessors.get(&load_pc)?.len() != 1 {
        return None;
    }

    // Walk forward to the branch, allowing only instructions that leave the
    // load's Z flag intact. `sta` does not touch the flags; almost anything
    // else does, and then the branch is not testing the loaded byte.
    let mut cursor = load_pc.wrapping_add(load.mode.length());
    for _ in 0..4 {
        let insn = decoded.insns.get(&cursor)?;
        match insn.mnemonic {
            "STA" => cursor = cursor.wrapping_add(insn.mode.length()),
            "BNE" => {
                // The back edge has to land exactly on the increment. A merely
                // backward target can run `ldy #$80 / jmp increment`, skip the
                // initialiser, and start above the terminator.
                if branch_target(cursor, insn.operand) != increment_pc {
                    return None;
                }
                // And the increment must be entered only by the initialiser
                // falling through and by that back edge - nothing else.
                let entries = decoded.predecessors.get(&increment_pc)?;
                if entries.len() != 2
                    || !entries.contains(&initialiser_pc)
                    || !entries.contains(&cursor)
                {
                    return None;
                }
                // A decoder root is a way in that leaves no predecessor edge, so
                // the sets above can look exactly right while an NMI or a
                // dispatch target lands in the loop carrying an arbitrary index.
                // Anything rooted at or after the increment invalidates the
                // bound; the initialiser itself is the legitimate entry.
                if decoded.roots.range(increment_pc..=cursor).next().is_some() {
                    return None;
                }
                // An unreadable byte is not a proven non-terminator, so refuse
                // rather than skip past it and report a bound as exact.
                let table = load.operand;
                for offset in 0..=0xFFu16 {
                    match prg.read(table.wrapping_add(offset)) {
                        Some(0x00) => return Some(offset),
                        Some(_) => {}
                        None => return None,
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Prove an upper bound on the index register feeding an indexed load.
///
/// Only patterns whose bound is evident from the instruction stream are
/// recognised - an immediate load, a masked transfer, or a shifted transfer.
/// Anything else, notably a counter driven by `iny`/`dey` across a back edge,
/// returns `None`, so the caller treats the index as unproven rather than
/// assuming it is small.
fn proven_index_max(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    load_pc: u16,
    mode: Mode,
) -> Option<u16> {
    let register = match mode {
        Mode::AbX => "X",
        Mode::AbY => "Y",
        _ => return None,
    };
    // Walk back over the straight-line predecessors only; a join or a back edge
    // makes the value unprovable by this analysis.
    //
    // A decoder root leaves no predecessor edge, so an access the decoder roots
    // - or that is reached from one before the register is defined - can be
    // entered with the register holding anything. Reporting a bound from the
    // lexical predecessor would then settle a question the entry path reopens.
    if decoded.roots.contains(&load_pc) {
        return None;
    }
    let mut cursor = load_pc;
    for _ in 0..8 {
        let preds = decoded.predecessors.get(&cursor)?;
        if preds.len() != 1 {
            return None;
        }
        cursor = *preds.iter().next()?;
        let insn = decoded.insns.get(&cursor)?;
        // The 6502 gives no callee-save guarantee, so a call may leave X, Y or
        // A holding anything. Refuse to prove a bound across one.
        if insn.mnemonic == "JSR" {
            return None;
        }
        match (insn.mnemonic, insn.mode, register) {
            ("LDY", Mode::Imm, "Y") | ("LDX", Mode::Imm, "X") => return Some(insn.operand & 0xFF),
            ("TAY", _, "Y") | ("TAX", _, "X") => {
                // A root at the transfer itself arrives with an arbitrary A.
                if decoded.roots.contains(&cursor) {
                    return None;
                }
                // The register now mirrors A; keep walking to bound A itself.
                let mut shifts = 0u32;
                let mut a_cursor = cursor;
                for _ in 0..8 {
                    let preds = decoded.predecessors.get(&a_cursor)?;
                    if preds.len() != 1 {
                        return None;
                    }
                    a_cursor = *preds.iter().next()?;
                    // And a root reached while bounding A reopens A just the
                    // same as one reached while bounding X or Y.
                    if decoded.roots.contains(&a_cursor) {
                        return None;
                    }
                    let insn = decoded.insns.get(&a_cursor)?;
                    match (insn.mnemonic, insn.mode) {
                        ("LSR", Mode::Acc) => shifts += 1,
                        ("AND" | "LDA", Mode::Imm) => return Some(insn.operand & 0xFF),
                        _ if shifts > 0 => return Some(0xFFu16 >> shifts.min(8)),
                        _ => return None,
                    }
                }
                return if shifts > 0 {
                    Some(0xFFu16 >> shifts.min(8))
                } else {
                    None
                };
            }
            // A counter is the common case, and it is bounded by its own
            // initialiser and guard rather than being unprovable.
            ("INY" | "DEY", _, "Y") | ("INX" | "DEX", _, "X") => {
                // A zero-terminated scan bounds itself exactly from the table's
                // own bytes, which beats both the 255 the wrap admits and the
                // window heuristic below.
                // A zero-terminated scan bounds itself exactly from the
                // table's own bytes. Nothing else here is provable: the window
                // heuristic that used to answer the general case scanned an
                // address range with no control-flow proof, so `ldy #$00 / iny /
                // lda tbl,y / bne` was reported as bounded at 0 while Y ran the
                // whole byte range. It bought one percent of coverage and could
                // suppress real escapes, so it is gone; an unproven index is
                // reported as unproven.
                let _ = cursor;
                let increment = if register == "X" { "INX" } else { "INY" };
                return zero_terminated_scan_bound(prg, decoded, load_pc, increment);
            }
            // A root reached without having found the definition means the
            // register can arrive holding anything.
            _ if decoded.roots.contains(&cursor) => return None,
            // Any other write to the index register, including a transfer from
            // the stack pointer, leaves it unprovable here.
            ("LDY", _, "Y") | ("LDX" | "TSX", _, "X") => return None,
            _ => {}
        }
    }
    None
}

/// Find indexed table reads whose reachable span runs into decoded code.
///
/// `code_bytes` holds every byte the recursive descent proved is part of an
/// instruction. A table whose base is followed closely by such a byte cannot be
/// as long as a full-byte index can reach, so every index at or beyond
/// `safe_extent` loads an opcode as data. Reads whose result reaches a
/// zero-page pointer that an indirect access dereferences are marked, because
/// those turn a table over-read into a wild pointer.
/// A table with no decoded code after it, bounded instead by the cartridge edge.
///
/// The extent is the first index that leaves ROM, not a fabricated code byte at
/// `$FFFF`: for a table at `$FFF0`, indices 0..=15 are all still in ROM and
/// wrapping begins at 16.
fn wrap_bounded_escape(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    pointer_zp: &BTreeSet<u8>,
    pc: u16,
    insn: Insn,
    is_write: bool,
) -> Option<TableEscape> {
    let table = insn.operand;
    let wrap_at = (table > 0xFF00).then(|| 0xFFFFu16 - table + 1)?;
    // The table runs from `table` to `$FFFF` inclusive, so the search has to be
    // an inclusive range: `table + wrap_at` is exactly `$10000`, which wraps to
    // zero and makes an exclusive range empty.
    let tight = decoded
        .referenced_bases
        .range(table.wrapping_add(1)..=0xFFFFu16)
        .next()
        .map(|next| next.wrapping_sub(table));
    let index_max = proven_index_max(prg, decoded, pc, insn.mode);
    Some(TableEscape {
        pc,
        instruction: render(pc, insn),
        table,
        safe_extent: wrap_at,
        extent_to_next_named: tight,
        // No decoded code bounds this one; the cartridge edge does.
        first_code_byte: None,
        wrap: match index_max {
            Some(max) if max >= wrap_at => WrapVerdict::Wraps,
            Some(_) => WrapVerdict::DoesNotWrap,
            None => WrapVerdict::Unproven,
        },
        first_wrapping_index: Some(wrap_at),
        feeds_indirect_pointer: stores_into_pointer(decoded, pc, pointer_zp),
        access: if is_write {
            TableAccess::Write
        } else {
            TableAccess::Read
        },
        index_bound_exceeds_table: index_max.is_some_and(|max| max >= wrap_at),
        proven_index_max: index_max,
    })
}

fn find_table_escapes(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    code_bytes: &BTreeSet<u16>,
    pointer_zp: &BTreeSet<u8>,
    code_floor: u16,
) -> Vec<TableEscape> {
    let mut escapes = Vec::new();
    for (pc, insn) in &decoded.insns {
        // Only indexed absolute loads read a table through a full-byte index.
        // Stores are included as well as loads. An indexed write whose proven
        // index exceeds its table is strictly more serious than a read: it
        // corrupts whatever object sits after the table. The earlier
        // indexed-write sweep measured spans; this bounds them.
        let is_write = matches!(
            insn.mnemonic,
            "STA" | "STX" | "STY" | "INC" | "DEC" | "ASL" | "LSR" | "ROL" | "ROR"
        );
        if !(is_write || matches!(insn.mnemonic, "LDA" | "LDX" | "LDY"))
            || !matches!(insn.mode, Mode::AbX | Mode::AbY)
        {
            continue;
        }
        let table = insn.operand;
        // A table in RAM is not a ROM table; skip it.
        if table < code_floor {
            continue;
        }
        let code_byte = (0u16..=0xFF)
            .map(|offset| table.wrapping_add(offset))
            .find(|address| code_bytes.contains(address));
        // A span that wraps past $FFFF leaves the cartridge, and no decoded code
        // exists below $8000 to bound it, so it must be recorded on the wrap
        // alone. The bound is then the wrap index - the first index that leaves
        // ROM - and not a fabricated code byte: for a table at $FFF0, indices
        // 0..=15 are all still in ROM and wrapping starts at 16.
        let Some(first_code_byte) = code_byte else {
            if let Some(escape) =
                wrap_bounded_escape(prg, decoded, pointer_zp, *pc, *insn, is_write)
            {
                escapes.push(escape);
            }
            continue;
        };
        // A neighbouring table the ROM names by its own base ends this one, and
        // it usually ends it well before the next instruction does. Without this
        // the extent is only "distance to code", which over-states the table
        // whenever another table sits in between.
        let safe_extent = first_code_byte.wrapping_sub(table);
        // An empty or inverted range would panic, and a table of zero or one
        // byte has no room for a neighbour inside it.
        let search_start = table.wrapping_add(1);
        let extent_to_next_named = if search_start < first_code_byte {
            decoded
                .referenced_bases
                .range(search_start..first_code_byte)
                .next()
                .map(|next| next.wrapping_sub(table))
        } else {
            None
        };
        // A table that fills the whole index range cannot be over-read.
        if safe_extent > 0xFF {
            continue;
        }
        let index_max = proven_index_max(prg, decoded, *pc, insn.mode);
        let first_wrapping_index = (table > 0xFF00).then(|| 0xFFFFu16 - table + 1);
        // `false` here means *proven not to wrap*. An unproven index over a
        // table high enough to cross `$FFFF` is not that, and saying so would
        // report an unknown as safe, so it is carried as its own state.
        let wrap = match (first_wrapping_index, index_max) {
            (None, _) => WrapVerdict::DoesNotWrap,
            (Some(_), None) => WrapVerdict::Unproven,
            (Some(first), Some(max)) => {
                if max >= first {
                    WrapVerdict::Wraps
                } else {
                    WrapVerdict::DoesNotWrap
                }
            }
        };
        escapes.push(TableEscape {
            pc: *pc,
            instruction: render(*pc, *insn),
            table,
            safe_extent,
            extent_to_next_named,
            first_code_byte: Some(first_code_byte),
            wrap,
            first_wrapping_index,
            feeds_indirect_pointer: stores_into_pointer(decoded, *pc, pointer_zp),
            access: if is_write {
                TableAccess::Write
            } else {
                TableAccess::Read
            },
            proven_index_max: index_max,
            index_bound_exceeds_table: index_max.is_some_and(|max| max >= safe_extent),
        });
    }
    escapes.sort_by_key(|escape| (escape.safe_extent, escape.pc));
    escapes
}

/// Whether the value loaded at `pc` is stored into a pointer zero-page byte
/// within the next few instructions, which is the shape that turns a table
/// over-read into a wild pointer.
/// Whether `insn` overwrites `register`, so a value loaded earlier no longer
/// survives in it.
fn writes_register(insn: Insn, register: char) -> bool {
    match register {
        'A' => {
            matches!(
                insn.mnemonic,
                "LDA" | "PLA" | "TXA" | "TYA" | "ADC" | "SBC" | "AND" | "ORA" | "EOR"
            ) || (matches!(insn.mnemonic, "ASL" | "LSR" | "ROL" | "ROR") && insn.mode == Mode::Acc)
        }
        'X' => matches!(insn.mnemonic, "LDX" | "TAX" | "TSX" | "INX" | "DEX"),
        _ => matches!(insn.mnemonic, "LDY" | "TAY" | "INY" | "DEY"),
    }
}

/// Whether the value this indexed **load** produces is then stored into a
/// zero-page byte some indirect access dereferences.
///
/// This is an *existential* property - does some path carry the value to a
/// pointer store - so decoder roots do not weaken it: extra ways into the code
/// can only add paths, and an extra path can only make an existential claim
/// more true. Over-reporting is also the right direction here, since this only
/// ranks severity.
///
/// Three things this has to get right, each of which it previously did not:
/// the value must still be live - `lda table,y / lda #$00 / sta $06` stores a
/// different value; the store must move the *same register* the load wrote, so
/// `stx $06` after an `lda` is unrelated; and every successor must be walked,
/// not just the first, or a store behind a branch is missed.
fn stores_into_pointer(decoded: &Decoded, pc: u16, pointer_zp: &BTreeSet<u8>) -> bool {
    let Some(load) = decoded.insns.get(&pc) else {
        return false;
    };
    let register = match load.mnemonic {
        "LDA" => 'A',
        "LDX" => 'X',
        "LDY" => 'Y',
        // A write does not load a value that could go on to feed a pointer.
        _ => return false,
    };
    let store = match register {
        'A' => "STA",
        'X' => "STX",
        _ => "STY",
    };
    let mut work = vec![(pc, 0u32)];
    // Keyed on the shallowest depth each PC has been reached at, not merely on
    // whether it has been seen. With a depth budget, a longer path arriving at
    // a merge first would otherwise block a shorter one that still had budget
    // left, and a store reachable within four instructions would be missed.
    let mut best_depth: BTreeMap<u16, u32> = BTreeMap::new();
    while let Some((cursor, depth)) = work.pop() {
        if depth >= 4 {
            continue;
        }
        let Some(successors) = decoded.successors.get(&cursor) else {
            continue;
        };
        for next in successors {
            if best_depth
                .get(next)
                .is_some_and(|seen_at| *seen_at <= depth + 1)
            {
                continue;
            }
            best_depth.insert(*next, depth + 1);
            let Some(insn) = decoded.insns.get(next) else {
                continue;
            };
            if insn.mode == Mode::Zp
                && insn.mnemonic == store
                && pointer_zp.contains(&u8::try_from(insn.operand & 0x00FF).unwrap_or(0))
            {
                return true;
            }
            // The loaded value is gone from here on down this path.
            if writes_register(*insn, register) {
                continue;
            }
            work.push((*next, depth + 1));
        }
    }
    false
}

/// The segments a `base + 0..=span` reach covers, split at the `$FFFF` wrap.
///
/// 6502 effective-address addition wraps, so `sta $FFF0,x` with `X >= $10`
/// writes into page zero. Clamping instead of wrapping would miss those stores
/// and break the no-missed-store property this analysis depends on.
fn reach_segments(base: u16, span: u16) -> Vec<(u16, u16)> {
    if u32::from(base) + u32::from(span) <= 0xFFFF {
        vec![(base, base + span)]
    } else {
        let wrapped = u16::try_from((u32::from(base) + u32::from(span)) - 0x1_0000).unwrap_or(0);
        vec![(base, 0xFFFF), (0x0000, wrapped)]
    }
}

/// Whether any address in `segments` lies in `range`, directly or through a
/// RAM mirror.
///
/// Mirroring is applied only when both sides are inside `$0000-$1FFF`; a query
/// outside RAM has no mirror, and treating it as if it did produces false
/// positives.
fn segments_hit_range(segments: &[(u16, u16)], range: (u16, u16)) -> (bool, bool) {
    let (query_low, query_high) = range;
    for (low, high) in segments {
        if *low <= query_high && *high >= query_low {
            return (true, false);
        }
    }
    // The query must itself touch RAM for a mirror to be meaningful.
    if query_low >= 0x2000 {
        return (false, false);
    }
    let query_aliases: BTreeSet<u16> = (query_low..=query_high.min(0x1FFF))
        .filter_map(ram_alias)
        .collect();
    for (low, high) in segments {
        let mut cursor = *low;
        loop {
            if let Some(alias) = ram_alias(cursor) {
                if query_aliases.contains(&alias) {
                    return (true, true);
                }
            }
            if cursor == *high {
                break;
            }
            cursor = cursor.wrapping_add(1);
        }
    }
    (false, false)
}

/// Find every store that can write inside `range`.
///
/// The point of this analysis is polarity: it must not miss a store, so an
/// index it cannot bound is assumed to span the full 256 bytes. A result of
/// "no writers" is therefore meaningful, while a listed writer is a candidate
/// that needs its own reachability argument.
///
/// The 6502 addressing semantics matter more than the search does. A
/// zero-page indexed store wraps inside page zero and can never leave it,
/// while an absolute indexed store with a zero-page base crosses freely into
/// `$01xx`. Conflating the two is the easiest way to get this wrong.
fn find_range_writers(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    range: (u16, u16),
) -> Vec<RangeWriter> {
    let mut writers = Vec::new();
    for (pc, insn) in &decoded.insns {
        if !matches!(
            insn.mnemonic,
            "STA" | "STX" | "STY" | "INC" | "DEC" | "ASL" | "LSR" | "ROL" | "ROR"
        ) {
            continue;
        }
        let (base, span, bound, index_max) = match insn.mode {
            // A direct write, zero-page or absolute, names its target exactly.
            Mode::Zp | Mode::Abs => (insn.operand, 0, ReachBound::Exact, None),
            // Zero-page indexed wraps within page zero, by hardware.
            Mode::ZpX | Mode::ZpY => (0x0000, 0x00FF, ReachBound::BoundedIndex, Some(0xFF)),
            Mode::AbX | Mode::AbY => {
                let index_max = proven_index_max(prg, decoded, *pc, insn.mode);
                let span = index_max.unwrap_or(0xFF);
                let bound = if index_max.is_some() {
                    ReachBound::BoundedIndex
                } else {
                    ReachBound::UnprovenIndex
                };
                (insn.operand, span, bound, index_max)
            }
            Mode::IzY | Mode::IzX => {
                // This analysis does not bound the pointer, so an indirect
                // store must be assumed to reach any RAM address. Listing it
                // conservatively is the point: it tells the reader that closing
                // the range needs the separate pointer argument, rather than
                // silently omitting the one store class that has no encoded
                // base at all.
                // A RAM-held pointer can name any 16-bit address, including
                // PPU and APU registers, so it is reported for every query.
                (0x0000, 0xFFFF, ReachBound::PointerDerived, None)
            }
            _ => continue,
        };
        let segments = reach_segments(base, span);
        let (hits, via_ram_mirror) = segments_hit_range(&segments, range);
        if !hits {
            continue;
        }
        writers.push(RangeWriter {
            pc: *pc,
            instruction: render(*pc, *insn),
            base: insn.operand,
            reach_low: base,
            reach_high: base.wrapping_add(span),
            proven_index_max: index_max,
            bound,
            via_ram_mirror,
        });
    }
    writers.sort_by_key(|writer| (writer.bound as u8, writer.pc));
    writers
}

/// Resolve both pointer bytes of one indirect access.
fn resolve_pointer(
    decoded: &Decoded,
    pc: u16,
    insn: Insn,
    summaries: &mut BTreeMap<u8, BTreeMap<u16, bool>>,
    killing: &mut BTreeMap<u8, BTreeMap<u16, bool>>,
) -> IndirectAccess {
    let pointer = u8::try_from(insn.operand & 0x00FF).unwrap_or(0);
    let high = pointer.wrapping_add(1);
    for zp in [pointer, high] {
        summaries
            .entry(zp)
            .or_insert_with(|| may_define(decoded, zp));
        killing
            .entry(zp)
            .or_insert_with(|| must_define(decoded, zp));
    }
    let (low_definitions, mut unresolved) = reaching_definitions(
        decoded,
        pc,
        pointer,
        &summaries[&pointer],
        &killing[&pointer],
    );
    let (high_definitions, high_unresolved) =
        reaching_definitions(decoded, pc, high, &summaries[&high], &killing[&high]);
    unresolved.extend(high_unresolved);
    unresolved.sort_unstable();
    unresolved.dedup();
    IndirectAccess {
        pc,
        instruction: render(pc, insn),
        pointer,
        low_definitions,
        high_definitions,
        unresolved_entries: unresolved,
    }
}

/// Every indirect access in the decoded stream, with its pointer provenance.
fn collect_indirect_stores(
    decoded: &Decoded,
) -> (
    Vec<IndirectAccess>,
    Vec<IndirectAccess>,
    usize,
    usize,
    Vec<IndirectAccess>,
) {
    let mut summaries: BTreeMap<u8, BTreeMap<u16, bool>> = BTreeMap::new();
    let mut killing_summaries: BTreeMap<u8, BTreeMap<u16, bool>> = BTreeMap::new();
    let mut stores_indirect_y = Vec::new();
    let mut stores_indirect_x = Vec::new();
    let mut indirect_loads = 0usize;
    let mut indirect_loads_x = 0usize;
    let mut load_sites: Vec<IndirectAccess> = Vec::new();
    for (pc, insn) in &decoded.insns {
        match insn.opcode {
            // Every `($nn),y` **read**, not only `LDA`. The 6502 gives the
            // same addressing mode to `ORA`, `AND`, `EOR`, `ADC`, `CMP` and
            // `SBC`, and each dereferences the pointer at `$nn/$nn+1` exactly as
            // `LDA` does. Counting only `$B1` would let an inventory of the
            // RAM-held read pointers miss six opcodes' worth of dereferences.
            0x11 | 0x31 | 0x51 | 0x71 | 0xB1 | 0xD1 | 0xF1 => {
                indirect_loads += 1;
                load_sites.push(resolve_pointer(
                    decoded,
                    *pc,
                    *insn,
                    &mut summaries,
                    &mut killing_summaries,
                ));
            }
            // The `($nn,x)` reads. Their pointer pair is `($nn + X) & $FF` and
            // so depends on X; provenance is not resolved for them, but they
            // are counted, or the inventory rests on opcodes never looked at.
            0x01 | 0x21 | 0x41 | 0x61 | 0xA1 | 0xC1 | 0xE1 => {
                indirect_loads_x += 1;
            }
            0x81 => {
                // `sta ($nn,x)` dereferences ($nn + X) & $FF and the byte after
                // it, so the pointer pair is not $nn/$nn+1 and depends on X.
                // Provenance for it is not implemented; record the site and say
                // so rather than emit a confident wrong answer.
                stores_indirect_x.push(IndirectAccess {
                    pc: *pc,
                    instruction: render(*pc, *insn),
                    pointer: u8::try_from(insn.operand & 0x00FF).unwrap_or(0),
                    low_definitions: Vec::new(),
                    high_definitions: Vec::new(),
                    unresolved_entries: vec![*pc],
                });
            }
            0x91 => {
                stores_indirect_y.push(resolve_pointer(
                    decoded,
                    *pc,
                    *insn,
                    &mut summaries,
                    &mut killing_summaries,
                ));
            }
            _ => {}
        }
    }

    (
        stores_indirect_y,
        stores_indirect_x,
        indirect_loads,
        indirect_loads_x,
        load_sites,
    )
}

/// Enumerate and bound the indirect-store surface of a PRG image.
///
/// # Errors
/// Returns an error when the image is not a 32 KiB NROM PRG.
pub fn build_write_surface_report(
    prg_bytes: &[u8],
    rom_sha256: String,
    extra_entries: &[EntryPoint],
) -> Result<WriteSurfaceReport, String> {
    build_write_surface_report_with_reach(prg_bytes, rom_sha256, extra_entries, None)
}

/// As [`build_write_surface_report`], additionally answering which stores can
/// write inside `reach_range`.
///
/// # Errors
/// Returns an error when the image is not a 32 KiB NROM PRG.
pub fn build_write_surface_report_with_reach(
    prg_bytes: &[u8],
    rom_sha256: String,
    extra_entries: &[EntryPoint],
    reach_range: Option<(u16, u16)>,
) -> Result<WriteSurfaceReport, String> {
    let prg = PrgImage::new(prg_bytes)?;
    build_report_for_image(&prg, rom_sha256, extra_entries, reach_range)
}

/// Decode with the IRQ vector rooted exactly when the ROM can reach it.
///
/// Consumes the probe decode so a ROM that cannot reach the vector pays for one
/// decode rather than two.
fn decode_rooting_irq_if_reachable(
    prg: &PrgImage<'_>,
    entries: &mut Vec<EntryPoint>,
    probe: Decoded,
    probe_entries: Vec<EntryPoint>,
    probe_hit_pass_limit: bool,
    irq_vector: u16,
) -> (Decoded, bool) {
    let enables_interrupts = probe
        .insns
        .values()
        .any(|insn| matches!(insn.mnemonic, "CLI" | "BRK" | "PLP"));
    // `RTI` restores the status register too. It normally returns to a context
    // whose I flag was already whatever it was, so it is normally not an origin
    // - but a program that synthesises a stack frame can make it one, and this
    // analysis does not prove that no reachable `RTI` does. So `RTI` is treated
    // as a *reason to try* the root rather than a reason to take it.
    let returns_from_interrupt = probe.insns.values().any(|insn| insn.mnemonic == "RTI");

    let irq_root = EntryPoint {
        address: irq_vector,
        reason: "irq-vector",
    };
    if enables_interrupts {
        entries.push(irq_root);
        decode_with_discovery(prg, entries)
    } else if returns_from_interrupt {
        // Try the root and keep it only if the vector turns out to address
        // code. A handler decodes cleanly; a vector pointing into a data table
        // walks the descent into an opcode the table does not model, and taking
        // that root would decode data as instructions - which is exactly what
        // SMB1 does, ending its NMI with `RTI` while holding I set from reset.
        let mut trial_entries = entries.clone();
        trial_entries.push(irq_root);
        let (trial, trial_hit_pass_limit) = decode_with_discovery(prg, &mut trial_entries);
        // Compare the *sites*, not the count: a new root can reorder traversal
        // and swap one undecodable site for another while the total holds
        // steady, which would let a data vector through the gate.
        let probe_sites: BTreeSet<_> = probe.undecodable_sites.iter().copied().collect();
        let trial_sites: BTreeSet<_> = trial.undecodable_sites.iter().copied().collect();
        if trial_sites.is_subset(&probe_sites) {
            *entries = trial_entries;
            (trial, trial_hit_pass_limit)
        } else {
            *entries = probe_entries;
            (probe, probe_hit_pass_limit)
        }
    } else {
        *entries = probe_entries;
        (probe, probe_hit_pass_limit)
    }
}

/// As [`build_write_surface_report_with_reach`], for an image whose layout the
/// caller has already chosen - a banked mapper, for instance.
///
/// # Errors
/// Returns an error when the decode fails.
pub fn build_report_for_image(
    prg: &PrgImage<'_>,
    rom_sha256: String,
    extra_entries: &[EntryPoint],
    reach_range: Option<(u16, u16)>,
) -> Result<WriteSurfaceReport, String> {
    let vectors = prg.vectors();
    let mut entries: Vec<EntryPoint> = vec![
        EntryPoint {
            address: vectors[0],
            reason: "nmi-vector",
        },
        EntryPoint {
            address: vectors[1],
            reason: "reset-vector",
        },
    ];
    entries.extend_from_slice(extra_entries);
    // `CLI` is not the only way the I flag comes down. `PLP` loads the whole
    // status register from a byte the program controls, so a ROM can enable
    // interrupts without ever naming `CLI`, and gating on `CLI` alone leaves
    // such a handler unrooted and unscanned.
    //
    // `RTI` is deliberately *not* in this set even though it also restores the
    // status register. It returns to a context whose I flag was already whatever
    // it was, so it cannot be the *origin* of interrupts being enabled: if they
    // were enabled when the interrupt fired, `CLI` or `PLP` did it, and both are
    // gated here. Including it costs real precision - SMB1 ends its NMI with
    // `RTI` while keeping I set from reset, and rooting its IRQ vector decodes a
    // sound data table as instructions.
    //
    // Whether the IRQ/BRK vector is a decoder root is a *per-ROM* question, and
    // hardcoding either answer is wrong. SMB1 sets the I flag at reset, never
    // clears it, and contains no `BRK`, so its vector never executes - and it
    // points inside a sound data table, so rooting there decodes data as
    // instructions. A ROM that enables interrupts or traps needs the root, and
    // omitting it loses real code.
    //
    // So decode once to see whether the program can ever get there, and root the
    // vector only if it can. The probe decode is discarded.
    // Decode once to see whether the program can reach the IRQ vector. When it
    // cannot, this decode is already the answer, so it is kept rather than
    // thrown away and the same program decoded twice.
    let mut probe_entries = entries.clone();
    let (probe, probe_hit_pass_limit) = decode_with_discovery(prg, &mut probe_entries);
    // `CLI` and `PLP` load the I flag from a value the program controls, and
    // `BRK` vectors through IRQ whatever I holds, so any of them settles it.
    let (decoded, discovery_hit_pass_limit) = decode_rooting_irq_if_reachable(
        prg,
        &mut entries,
        probe,
        probe_entries,
        probe_hit_pass_limit,
        vectors[2],
    );
    let (
        stores_indirect_y,
        stores_indirect_x,
        indirect_loads,
        indirect_loads_x,
        indirect_load_sites,
    ) = collect_indirect_stores(&decoded);

    // Pointer zero-page bytes actually dereferenced by an indirect access, so a
    // table over-read that feeds one can be distinguished from a benign one.
    let mut pointer_zp: BTreeSet<u8> = BTreeSet::new();
    for insn in decoded.insns.values() {
        // The `($nn),y` forms - all seven reads plus `sta` - dereference the
        // pair at `$nn/$nn+1`. Listing only `LDA` would leave a table value
        // feeding, say, an `ORA ($nn),y` pointer unmarked, so the count would be
        // complete while the classification built on it was not.
        if matches!(
            insn.opcode,
            0x91 | 0x11 | 0x31 | 0x51 | 0x71 | 0xB1 | 0xD1 | 0xF1
        ) {
            let low = u8::try_from(insn.operand & 0x00FF).unwrap_or(0);
            pointer_zp.insert(low);
            pointer_zp.insert(low.wrapping_add(1));
        }
        // The `($nn,x)` forms dereference `($nn + X) & $FF` and its successor,
        // **not** `$nn`. X is explicitly unresolved here, so the pair could be
        // any of them; recording `$nn/$nn+1` would name the wrong bytes and let
        // `feeds_indirect_pointer` come out false for a table that really does
        // feed the pointer. Every zero-page byte is therefore a candidate.
        if matches!(
            insn.opcode,
            0x81 | 0x01 | 0x21 | 0x41 | 0x61 | 0xA1 | 0xC1 | 0xE1
        ) {
            pointer_zp.extend(0x00..=0xFFu8);
        }
    }
    let table_escapes = find_table_escapes(
        prg,
        &decoded,
        &decoded.code_bytes,
        &pointer_zp,
        prg.code_floor(),
    );

    let range_writers = reach_range
        .map(|range| find_range_writers(prg, &decoded, range))
        .unwrap_or_default();

    let all = stores_indirect_y.iter().chain(stores_indirect_x.iter());
    let stores_with_escapes = all
        .clone()
        .filter(|store| !store.unresolved_entries.is_empty())
        .count();
    let stores_with_producers = all.count() - stores_with_escapes;

    Ok(WriteSurfaceReport {
        schema: WRITE_SURFACE_SCHEMA,
        schema_version: WRITE_SURFACE_SCHEMA_VERSION,
        rom_sha256,
        entry_points: entries.iter().map(|entry| entry.address).collect(),
        decoded_instructions: decoded.insns.len(),
        indirect_y_stores: stores_indirect_y,
        indirect_x_stores: stores_indirect_x,
        indirect_loads,
        indirect_loads_x,
        indirect_load_sites,
        stores_with_producers,
        stores_with_escapes,
        undecodable_opcode_stops: decoded.undecodable_stops,
        undecodable_opcode_sites: decoded.undecodable_sites.clone(),
        discovery_hit_pass_limit,
        table_escapes,
        reach_range,
        range_writers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prg_decode::branch_edges;

    /// Build a PRG image from `(address, bytes)` fragments with set vectors.
    ///
    /// The NMI vector points at a lone `RTS` so decoding terminates there.
    fn image(fragments: &[(u16, &[u8])], reset: u16) -> Vec<u8> {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        for (address, bytes) in fragments {
            let base = usize::from(*address) - 0x8000;
            prg[base..base + bytes.len()].copy_from_slice(bytes);
        }
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = (NMI_STUB & 0xFF) as u8;
        prg[0x7FFB] = (NMI_STUB >> 8) as u8;
        prg[0x7FFC] = (reset & 0xFF) as u8;
        prg[0x7FFD] = (reset >> 8) as u8;
        prg
    }

    #[test]
    fn accepts_an_nrom_128_image_through_its_mirror() {
        // 16 KiB image: code at $C000 (the mirror of offset 0), vectors read
        // through the same mirror.
        let mut prg = vec![0u8; 0x4000];
        // lda #$05 / sta $07 / lda #$00 / sta $06 / sta ($06),y / rts
        let code = [
            0xA9, 0x05, 0x85, 0x07, 0xA9, 0x00, 0x85, 0x06, 0x91, 0x06, 0x60,
        ];
        prg[0..code.len()].copy_from_slice(&code);
        // NMI -> a lone RTS at $FF70, RESET -> $C000.
        prg[0x3F70] = 0x60;
        prg[0x3FFA] = 0x70;
        prg[0x3FFB] = 0xFF;
        prg[0x3FFC] = 0x00;
        prg[0x3FFD] = 0xC0;
        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(report.indirect_y_stores.len(), 1);
        assert_eq!(report.indirect_y_stores[0].pc, 0xC008);
        assert!(report.indirect_y_stores[0].unresolved_entries.is_empty());
    }

    /// The canonical bug shape, laid out exactly as SMB1's `GetBlockBufferAddr`
    /// lays it out: a two-entry table, then the routine that reads it, indexed
    /// by `A >> 4`. Every index above 1 loads one of the routine's own opcodes.
    #[test]
    fn flags_a_table_read_that_runs_into_code() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  jsr $8012 / sta ($06),y / rts
        prg[0x0000..0x0006].copy_from_slice(&[0x20, 0x12, 0x80, 0x91, 0x06, 0x60]);
        // $8010  the whole table: two entries.
        prg[0x0010] = 0x05;
        prg[0x0011] = 0x05;
        // $8012  pha / lsr / lsr / lsr / lsr / tay / lda $8010,y / sta $07 / rts
        prg[0x0012..0x001E].copy_from_slice(&[
            0x48, 0x4A, 0x4A, 0x4A, 0x4A, 0xA8, 0xB9, 0x10, 0x80, 0x85, 0x07, 0x60,
        ]);
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        let escape = report
            .table_escapes
            .iter()
            .find(|escape| escape.table == 0x8010)
            .expect("a two-entry table followed by code must be flagged");
        assert_eq!(
            escape.safe_extent, 2,
            "only two bytes separate the table base from the routine's own opcodes"
        );
        assert_eq!(escape.first_code_byte, Some(0x8012));
        assert_eq!(
            escape.proven_index_max,
            Some(15),
            "four right shifts bound the index to 15"
        );
        assert!(
            escape.index_bound_exceeds_table,
            "a four-bit index against a two-entry table must be flagged"
        );
        assert!(
            escape.feeds_indirect_pointer,
            "the loaded byte reaches $07, which sta ($06),y dereferences"
        );
    }

    /// A two-entry table read by a one-bit index is correctly *not* flagged;
    /// SMB1 has several, and confusing them with the four-bit case is the whole
    /// difference between a shortlist and noise.
    #[test]
    fn does_not_flag_a_table_whose_index_stays_inside_it() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  ldy #$01 / lda $8010,y / sta $07 / rts
        let main = [0xA0, 0x01, 0xB9, 0x10, 0x80, 0x85, 0x07, 0x60];
        prg[0x0000..main.len()].copy_from_slice(&main);
        prg[0x0010] = 0x05;
        prg[0x0011] = 0x05;
        // Code immediately after the two table bytes, as before.
        let tail = [0xEA, 0x60];
        prg[0x0012..0x0012 + tail.len()].copy_from_slice(&tail);
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        let flagged = report
            .table_escapes
            .iter()
            .filter(|escape| escape.index_bound_exceeds_table)
            .count();
        assert_eq!(
            flagged, 0,
            "an index proven to be 1 cannot run past a two-entry table"
        );
    }

    /// Auto-discovery: a routine that pulls its own return address and jumps
    /// through it consumes an inline vector table, so every vector must become
    /// a decoder root and the table must not be decoded as instructions.
    #[test]
    fn discovers_an_inline_vector_table_without_a_supplied_map() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  jsr $8020 / .dw $8030, $8040   <- table, never executed
        prg[0x0000..0x0003].copy_from_slice(&[0x20, 0x20, 0x80]);
        prg[0x0003] = 0x30;
        prg[0x0004] = 0x80;
        prg[0x0005] = 0x40;
        prg[0x0006] = 0x80;
        // $8020  the dispatcher idiom, as JumpEngine does it: pull the return
        //        address into $04/$05, read a vector *through* it, then jump.
        //        pla / sta $04 / pla / sta $05 / lda ($04),y / jmp ($04)
        prg[0x0020..0x0029]
            .copy_from_slice(&[0x68, 0x85, 0x04, 0x68, 0x85, 0x05, 0xB1, 0x04, 0x6C]);
        prg[0x0029] = 0x04;
        prg[0x002A] = 0x00;
        // $8030 and $8040: two routines only reachable through the table.
        // $8030  lda #$05 / sta $07 / lda #$00 / sta $06 / sta ($06),y / rts
        prg[0x0030..0x003B].copy_from_slice(&[
            0xA9, 0x05, 0x85, 0x07, 0xA9, 0x00, 0x85, 0x06, 0x91, 0x06, 0x60,
        ]);
        // $8040  rts
        prg[0x0040] = 0x60;
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(
            report.indirect_y_stores.len(),
            1,
            "the store at $8038 is only reachable through the discovered table"
        );
        assert_eq!(report.indirect_y_stores[0].pc, 0x8038);
        assert!(
            report.entry_points.contains(&0x8030) && report.entry_points.contains(&0x8040),
            "both vectors must be added as decoder roots"
        );
    }

    /// A table deliberately read at two offsets names a base inside itself.
    /// Flagging on that tighter estimate produced 64 false positives across the
    /// test-ROM corpus, so the flag uses the conservative distance-to-code.
    #[test]
    fn a_table_read_at_two_offsets_is_not_flagged() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  ldy #$07 / lda $8020,y / sta $10 / lda $8021,y / sta $11
        //        jsr $8040 / rts    <- the jsr makes $8040 decoded code
        // ldy #$07 / lda $8020,y / sta $10 / lda $8021,y / sta $11
        // jsr $8028 / jsr $8040 / rts   <- both calls make the trailing code reachable
        let main = [
            0xA0, 0x07, 0xB9, 0x20, 0x80, 0x85, 0x10, 0xB9, 0x21, 0x80, 0x85, 0x11, 0x20, 0x28,
            0x80, 0x20, 0x40, 0x80, 0x60,
        ];
        prg[0x0000..main.len()].copy_from_slice(&main);
        // $8020  an eight-byte table, then reachable code at $8028 so a
        //        TableEscape record actually exists to assert against.
        prg[0x0020..0x0028].copy_from_slice(&[0x00, 0x01, 0x02, 0x40, 0x7F, 0x80, 0x81, 0xFF]);
        prg[0x0028] = 0x60;
        prg[0x0040] = 0x60;
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        let escape = report
            .table_escapes
            .iter()
            .find(|escape| escape.table == 0x8020)
            .expect("a TableEscape record must exist for the load at $8002");
        assert_eq!(
            escape.safe_extent, 8,
            "eight table bytes separate the base from the code at $8028"
        );
        assert_eq!(
            escape.extent_to_next_named,
            Some(1),
            "the sibling read at $8021 names a base one byte into the table"
        );
        assert_eq!(escape.proven_index_max, Some(7));
        assert!(
            !escape.index_bound_exceeds_table,
            "an index proven to be 7 stays inside the eight-byte conservative extent"
        );
    }

    /// The soundness bug an independent reviewer caught: a callee that writes
    /// **both** pointer bytes on one branch and neither on the other is a
    /// may-define, not a killing definition. Stopping the backward walk there
    /// reports the store as bounded by a producer the other branch bypasses.
    #[test]
    fn a_conditionally_writing_callee_does_not_kill_the_inherited_pointer() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  jsr $8010 / sta ($06),y / rts
        prg[0x0000..0x0006].copy_from_slice(&[0x20, 0x10, 0x80, 0x91, 0x06, 0x60]);
        // $8010  lda $20        A5 20
        // $8012  beq $801C      F0 08      <- the branch that writes nothing
        // $8014  lda #$05       A9 05
        // $8016  sta $07        85 07
        // $8018  lda #$00       A9 00
        // $801A  sta $06        85 06      <- both bytes written on this path
        // $801C  rts            60
        prg[0x0010..0x001C].copy_from_slice(&[
            0xA5, 0x20, 0xF0, 0x08, 0xA9, 0x05, 0x85, 0x07, 0xA9, 0x00, 0x85, 0x06,
        ]);
        prg[0x001C] = 0x60;
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        let store = report
            .indirect_y_stores
            .first()
            .expect("the store must be found");
        // The callee is a producer for both bytes...
        assert!(
            store
                .low_definitions
                .iter()
                .any(|definition| definition.kind == "call"),
            "the callee must be recorded as a producer of $06"
        );
        // ...but it is not a killing one, so the inherited path survives.
        assert!(
            !store.unresolved_entries.is_empty(),
            "a branch through the callee writes neither byte, so the store is not \
             bounded by that producer"
        );
        assert_eq!(report.stores_with_escapes, 1);
    }

    /// `sta ($nn,x)` dereferences `($nn + X) & $FF`, not `$nn`. Provenance for
    /// it is deliberately not implemented, and the site must say so rather than
    /// report a confident wrong pointer pair.
    #[test]
    fn indexed_indirect_stores_are_recorded_but_not_resolved() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  lda #$05 / sta $07 / lda #$00 / sta $06 / sta ($06,x) / rts
        prg[0x0000..0x000B].copy_from_slice(&[
            0xA9, 0x05, 0x85, 0x07, 0xA9, 0x00, 0x85, 0x06, 0x81, 0x06, 0x60,
        ]);
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(report.indirect_x_stores.len(), 1);
        let store = &report.indirect_x_stores[0];
        assert!(
            store.low_definitions.is_empty() && store.high_definitions.is_empty(),
            "no provenance may be claimed for an indexed-indirect store"
        );
        assert!(!store.unresolved_entries.is_empty());
    }

    /// `TSX` replaces X with the stack pointer, which this analysis cannot
    /// bound. Treating it as transparent would let an earlier `ldx #imm` prove
    /// a small index and hide a real over-read.
    #[test]
    fn tsx_invalidates_a_proven_index_bound() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  jsr $8012 / rts
        prg[0x0000..0x0004].copy_from_slice(&[0x20, 0x12, 0x80, 0x60]);
        prg[0x0010] = 0x05;
        prg[0x0011] = 0x05;
        // $8012  ldx #$00 / tsx / lda $8010,x / sta $07 / rts
        prg[0x0012..0x001A].copy_from_slice(&[0xA2, 0x00, 0xBA, 0xBD, 0x10, 0x80, 0x85, 0x07]);
        prg[0x001A] = 0x60;
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        let escape = report
            .table_escapes
            .iter()
            .find(|escape| escape.table == 0x8010)
            .expect("the load must be recorded");
        assert_eq!(
            escape.proven_index_max, None,
            "an index that passed through TSX cannot be bounded"
        );
        assert!(!escape.index_bound_exceeds_table);
    }

    /// A table near the top of PRG whose index can carry it past `$FFFF` leaves
    /// the cartridge entirely. No decoded code exists below `$8000` to bound the
    /// span, so the condition must be detected from the arithmetic.
    #[test]
    fn detects_an_indexed_read_that_wraps_past_the_address_space() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  jsr $8010 / rts
        prg[0x0000..0x0004].copy_from_slice(&[0x20, 0x10, 0x80, 0x60]);
        // $8010  lda #$7F / tay / lda $FFF0,y / sta $07 / rts
        prg[0x0010..0x001A]
            .copy_from_slice(&[0xA9, 0x7F, 0xA8, 0xB9, 0xF0, 0xFF, 0x85, 0x07, 0x60, 0xEA]);
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        let escape = report
            .table_escapes
            .iter()
            .find(|escape| escape.table == 0xFFF0)
            .expect("a read that can wrap past $FFFF must be recorded");
        assert_eq!(
            escape.first_wrapping_index,
            Some(16),
            "$FFF0 + 16 is the first index that leaves the cartridge"
        );
        assert_eq!(
            escape.wrap,
            WrapVerdict::Wraps,
            "an index proven to reach 127 passes the wrap point"
        );
    }

    /// The single easiest way to get the reach analysis wrong: zero-page
    /// indexed addressing wraps inside page zero and can never reach `$01xx`,
    /// while absolute indexed addressing with a zero-page base crosses freely.
    #[test]
    fn zero_page_indexed_cannot_escape_page_zero_but_absolute_indexed_can() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  sta $0F,x     95 0F   <- zero page,x : wraps, stays in page 0
        //        sta $000F,y   99 0F 00 <- absolute,y : reaches $010E at Y=$FF
        //        rts
        prg[0x0000..0x0006].copy_from_slice(&[0x95, 0x0F, 0x99, 0x0F, 0x00, 0x60]);
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report =
            build_write_surface_report_with_reach(&prg, "test".into(), &[], Some((0x0100, 0x01FF)))
                .expect("report");
        let pcs: Vec<u16> = report.range_writers.iter().map(|w| w.pc).collect();
        assert!(
            !pcs.contains(&0x8000),
            "sta $0F,x wraps inside page zero and must not be reported"
        );
        assert!(
            pcs.contains(&0x8002),
            "sta $000F,y reaches $010E and must be reported"
        );
        let absolute = report
            .range_writers
            .iter()
            .find(|w| w.pc == 0x8002)
            .expect("the absolute indexed store");
        assert_eq!(absolute.reach_high, 0x010E);
    }

    /// A store reaching the range only through a RAM mirror must be reported
    /// and labelled, not missed.
    #[test]
    fn a_write_through_a_ram_mirror_is_reported() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  sta $0910 / rts   -- $0910 mirrors onto $0110
        prg[0x0000..0x0004].copy_from_slice(&[0x8D, 0x10, 0x09, 0x60]);
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report =
            build_write_surface_report_with_reach(&prg, "test".into(), &[], Some((0x0100, 0x01FF)))
                .expect("report");
        let writer = report
            .range_writers
            .iter()
            .find(|w| w.pc == 0x8000)
            .expect("the mirrored write must be reported");
        assert!(writer.via_ram_mirror);
    }

    /// 6502 effective-address addition wraps at `$FFFF`, so a store near the
    /// top of the map writes into page zero. Clamping instead would miss it and
    /// break the property the whole analysis rests on.
    #[test]
    fn an_indexed_store_that_wraps_past_ffff_is_not_missed() {
        assert_eq!(reach_segments(0x8000, 0x00FF), vec![(0x8000, 0x80FF)]);
        assert_eq!(
            reach_segments(0xFFF0, 0x00FF),
            vec![(0xFFF0, 0xFFFF), (0x0000, 0x00EF)],
            "$FFF0 + $FF wraps into page zero"
        );
        let (hits, _) = segments_hit_range(&reach_segments(0xFFF0, 0x00FF), (0x0000, 0x00FF));
        assert!(
            hits,
            "the wrapped segment must be reported against page zero"
        );
    }

    /// A query outside RAM has no mirror, so mirror logic must not manufacture
    /// a hit for it.
    #[test]
    fn a_non_ram_query_gets_no_mirror_false_positive() {
        let (hits, _) = segments_hit_range(&[(0x0000, 0x0000)], (0x8000, 0x8010));
        assert!(!hits, "a write to $0000 does not reach cartridge space");
    }

    /// A query spanning a mirror boundary must still match writes that alias
    /// into it.
    #[test]
    fn a_query_crossing_a_mirror_boundary_still_matches() {
        // $0010 aliases to $0010; the query $07F0-$0810 covers $0800-$0810,
        // which aliases onto $0000-$0010.
        let (hits, mirrored) = segments_hit_range(&[(0x0010, 0x0010)], (0x07F0, 0x0810));
        assert!(hits, "$0010 aliases into the mirrored tail of the query");
        assert!(mirrored);
    }

    /// A pointer-derived store is reported for a non-RAM query too, because a
    /// RAM-held pointer can name any address including the PPU registers.
    #[test]
    fn indirect_stores_are_reported_against_register_ranges() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        prg[0x0000..0x0003].copy_from_slice(&[0x91, 0x06, 0x60]);
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;
        let report =
            build_write_surface_report_with_reach(&prg, "t".into(), &[], Some((0x2000, 0x2007)))
                .expect("report");
        assert!(
            report.range_writers.iter().any(|w| w.pc == 0x8000),
            "an indirect store must be reported against a PPU register query"
        );
    }

    /// Read pointers get the same provenance treatment as write pointers. The
    /// inventory of RAM-held read pointers is what a level-data or table
    /// pointer route turns on.
    #[test]
    fn indirect_loads_get_pointer_provenance_too() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  lda #$05 / sta $01 / lda #$00 / sta $00 / lda ($00),y / rts
        prg[0x0000..0x000B].copy_from_slice(&[
            0xA9, 0x05, 0x85, 0x01, 0xA9, 0x00, 0x85, 0x00, 0xB1, 0x00, 0x60,
        ]);
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(report.indirect_loads, 1);
        assert_eq!(report.indirect_load_sites.len(), 1);
        let site = &report.indirect_load_sites[0];
        assert_eq!(site.pc, 0x8008);
        assert_eq!(site.pointer, 0x00);
        assert_eq!(site.low_definitions[0].pc, 0x8006);
        assert_eq!(site.high_definitions[0].pc, 0x8002);
        assert!(
            site.unresolved_entries.is_empty(),
            "both pointer bytes are written inline before the read"
        );
    }

    /// `lda #nonzero` sets Z clear, so a following `bne` is unconditional and
    /// the bytes after it are data. Decoding that fallthrough is how a data
    /// table gets decoded as instructions; on SMB1 it accounted for two of the
    /// four undecodable-opcode stops.
    #[test]
    fn a_branch_after_an_immediate_load_is_resolved() {
        assert_eq!(branch_edges(None, "BNE", false), (true, true));

        let load_nonzero = Insn {
            opcode: 0xA9,
            mnemonic: "LDA",
            mode: Mode::Imm,
            operand: 0x0B,
        };
        assert_eq!(
            branch_edges(Some(load_nonzero), "BNE", false),
            (false, true),
            "bne after lda #$0b always branches, so the fallthrough is data"
        );
        assert_eq!(
            branch_edges(Some(load_nonzero), "BEQ", false),
            (true, false),
            "beq after lda #$0b never branches"
        );

        let load_zero = Insn {
            opcode: 0xA9,
            mnemonic: "LDA",
            mode: Mode::Imm,
            operand: 0x00,
        };
        assert_eq!(branch_edges(Some(load_zero), "BNE", false), (true, false));
        assert_eq!(branch_edges(Some(load_zero), "BEQ", false), (false, true));

        // A branch on any other flag is untouched.
        assert_eq!(branch_edges(Some(load_nonzero), "BCS", false), (true, true));

        // A branch another transfer can land on carries no known Z flag, so
        // neither edge may be pruned however the lexical predecessor looks.
        assert_eq!(
            branch_edges(Some(load_zero), "BNE", true),
            (true, true),
            "a join must not be pruned"
        );
        assert_eq!(branch_edges(Some(load_zero), "BEQ", true), (true, true));
    }

    /// The decoder must not walk the unreachable fallthrough into data.
    #[test]
    fn an_always_taken_branch_does_not_decode_its_fallthrough_as_code() {
        const NMI_STUB: u16 = 0xFF70;
        let mut prg = vec![0u8; 0x8000];
        // $8000  lda #$0b / bne $8010 / .db $02 ...   <- $02 is KIL, i.e. data
        prg[0x0000..0x0004].copy_from_slice(&[0xA9, 0x0B, 0xD0, 0x0C]);
        prg[0x0004] = 0x02;
        // $8010  rts
        prg[0x0010] = 0x60;
        prg[usize::from(NMI_STUB - 0x8000)] = 0x60;
        prg[0x7FFA] = 0x70;
        prg[0x7FFB] = 0xFF;
        prg[0x7FFC] = 0x00;
        prg[0x7FFD] = 0x80;

        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(
            report.undecodable_opcode_stops, 0,
            "the data byte after an always-taken branch must never be decoded"
        );
    }

    /// Mapper 40 maps cartridge ROM at `$6000-$7FFF`, so a decoder that refuses
    /// everything below `$8000` misses whole banks. Lost Levels keeps its
    /// `GetBlockBufferAddr` equivalent there.
    /// A loop that starts at zero but has no zero-terminated exit really does
    /// reach 255. It is not a terminated scan, and nothing else here can bound
    /// it, so the answer is `unproven` - never a small number read off a nearby
    /// immediate.
    #[test]
    fn unterminated_ff_loop_is_unproven_not_bounded() {
        let mut prg = vec![0u8; 0x8000];
        // ldy #$FF / iny / lda $9000,y / sta $0300,y / cpy #$40 / bne -11 / rts
        //
        // The branch tests `cpy`, not the load, so this is a counter loop and
        // not a zero-terminated scan - even though a $00 sits in the table.
        let body: Vec<u8> = vec![
            0xA0, 0xFF, 0xC8, 0xB9, 0x00, 0x90, 0x99, 0x00, 0x03, 0xC0, 0x40, 0xD0, 0xF5, 0x60,
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        // Non-zero table bytes then a $00, so a wrongly-recognised scan would
        // return 6 rather than coinciding with the zero-filled default.
        for (offset, byte) in prg[0x1000..0x1006].iter_mut().enumerate() {
            *byte = u8::try_from(offset + 1).unwrap_or(1);
        }
        prg[0x1006] = 0x00; // must NOT be used: the branch tests cpy, not the load
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let image = PrgImage::new(&prg).expect("image");
        let mut entries = vec![EntryPoint {
            address: 0x8000,
            reason: "test",
        }];
        let (decoded, _) = decode_with_discovery(&image, &mut entries);
        let bound = proven_index_max(&image, &decoded, 0x8003, Mode::AbY);
        assert_eq!(
            bound, None,
            "the branch tests cpy, not the load, so this is not a terminated \
             scan and the index is unproven"
        );
    }

    /// The precise case: the branch tests the load, so the first `$00` in the
    /// table is an exact bound - better than 255 and better than discarding it.
    #[test]
    fn zero_terminated_scan_is_bounded_by_its_terminator() {
        let mut prg = vec![0u8; 0x8000];
        // ldy #$FF / iny / lda $9000,y / sta $0300,y / bne -8 / rts
        let body: Vec<u8> = vec![
            0xA0, 0xFF, 0xC8, 0xB9, 0x00, 0x90, 0x99, 0x00, 0x03, 0xD0, 0xF7, 0x60,
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        for (offset, byte) in prg[0x1000..0x1006].iter_mut().enumerate() {
            *byte = u8::try_from(offset + 1).unwrap_or(1);
        }
        prg[0x1006] = 0x00; // terminator at offset 6
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let image = PrgImage::new(&prg).expect("image");
        let mut entries = vec![EntryPoint {
            address: 0x8000,
            reason: "test",
        }];
        let (decoded, _) = decode_with_discovery(&image, &mut entries);
        assert_eq!(
            proven_index_max(&image, &decoded, 0x8003, Mode::AbY),
            Some(6),
            "the scan stops at the first $00"
        );
    }

    /// The window heuristic this replaced reported this loop as bounded at 0,
    /// because `ldy #$00` sat inside its address window and it never proved the
    /// initialiser and the access share a path. Y runs the whole byte range.
    #[test]
    fn a_counter_loop_is_never_bounded_by_a_nearby_immediate() {
        let mut prg = vec![0u8; 0x8000];
        // ldy #$00 / iny / lda $9000,y / sta $0300,y / bne -9 / rts
        let body: Vec<u8> = vec![
            0xA0, 0x00, 0xC8, 0xB9, 0x00, 0x90, 0x99, 0x00, 0x03, 0xD0, 0xF7, 0x60,
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        for byte in &mut prg[0x1000..0x1100] {
            *byte = 0x01; // no terminator anywhere in the table
        }
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let image = PrgImage::new(&prg).expect("image");
        let mut entries = vec![EntryPoint {
            address: 0x8000,
            reason: "test",
        }];
        let (decoded, _) = decode_with_discovery(&image, &mut entries);
        assert_eq!(
            proven_index_max(&image, &decoded, 0x8003, Mode::AbY),
            None,
            "reporting 0 here would suppress every escape this loop can reach"
        );
    }

    /// `lda #$FF` does not initialise Y. Accepting any immediate `$FF` lets a
    /// loop whose index arrives from the caller be "bounded" by a terminator
    /// that bounds nothing.
    #[test]
    fn a_scan_whose_ff_loads_the_wrong_register_is_not_recognised() {
        let mut prg = vec![0u8; 0x8000];
        // lda #$FF / iny / lda $9000,y / sta $0300,y / bne -9 / rts
        let body: Vec<u8> = vec![
            0xA9, 0xFF, 0xC8, 0xB9, 0x00, 0x90, 0x99, 0x00, 0x03, 0xD0, 0xF7, 0x60,
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        // The image is zero-filled, so the table must be given real bytes or the
        // "terminator" sits at offset 0 and the assertion below passes for free.
        for (offset, byte) in prg[0x1000..0x1006].iter_mut().enumerate() {
            *byte = u8::try_from(offset + 1).unwrap_or(1);
        }
        prg[0x1006] = 0x00; // a terminator at offset 6, which must NOT be used
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let image = PrgImage::new(&prg).expect("image");
        let mut entries = vec![EntryPoint {
            address: 0x8000,
            reason: "test",
        }];
        let (decoded, _) = decode_with_discovery(&image, &mut entries);
        assert_eq!(
            proven_index_max(&image, &decoded, 0x8003, Mode::AbY),
            None,
            "Y is whatever the caller left, so nothing here bounds it"
        );
    }

    /// A decoder root leaves no predecessor edge, so a loop entered by an
    /// interrupt vector can have exactly the right predecessor sets and still be
    /// reachable with an arbitrary index.
    #[test]
    fn a_scan_entered_by_a_decoder_root_is_not_recognised() {
        let mut prg = vec![0u8; 0x8000];
        let body: Vec<u8> = vec![
            0xA0, 0xFF, // $8000 ldy #$FF
            0xC8, // $8002 iny        <- the increment
            0xB9, 0x00, 0x90, // $8003 lda $9000,y
            0x99, 0x00, 0x03, // $8006 sta $0300,y
            0xD0, 0xF7, // $8009 bne $8002
            0x60, // $800B rts
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        for (offset, byte) in prg[0x1000..0x1006].iter_mut().enumerate() {
            *byte = u8::try_from(offset + 1).unwrap_or(1);
        }
        prg[0x1006] = 0x00; // terminator at offset 6
                            // NMI points straight at the indexed load, carrying whatever Y held when
                            // the interrupt fired. The predecessor sets are still exactly right.
        prg[0x7FFA..0x8000].copy_from_slice(&[0x03, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let image = PrgImage::new(&prg).expect("image");
        let mut entries = vec![
            EntryPoint {
                address: 0x8000,
                reason: "reset",
            },
            EntryPoint {
                address: 0x8003,
                reason: "nmi",
            },
        ];
        let (decoded, _) = decode_with_discovery(&image, &mut entries);
        assert_eq!(
            decoded.predecessors.get(&0x8002).map(BTreeSet::len),
            Some(2),
            "the predecessor sets look exactly as the recognizer wants"
        );
        assert_ne!(
            proven_index_max(&image, &decoded, 0x8003, Mode::AbY),
            Some(6),
            "an interrupt entry carries an arbitrary Y, so the terminator proves \
             nothing"
        );
    }

    /// A loop the program can jump into with an arbitrary index is not bounded
    /// by its terminator, however the initialiser looks.
    #[test]
    fn a_scan_with_an_alternate_entry_is_not_recognised() {
        let mut prg = vec![0u8; 0x8000];
        let body: Vec<u8> = vec![
            0xA0, 0xFF, // $8000 ldy #$FF
            0xC8, // $8002 iny        <- the increment
            0xB9, 0x00, 0x90, // $8003 lda $9000,y
            0x99, 0x00, 0x03, // $8006 sta $0300,y
            0xD0, 0xF7, // $8009 bne $8002
            0xA0, 0x80, // $800B ldy #$80
            0x4C, 0x02, 0x80, // $800D jmp $8002  <- enters with Y = $80
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        // The image is zero-filled, so the table must be given real bytes or the
        // "terminator" sits at offset 0 and the assertion below passes for free.
        for (offset, byte) in prg[0x1000..0x1006].iter_mut().enumerate() {
            *byte = u8::try_from(offset + 1).unwrap_or(1);
        }
        prg[0x1006] = 0x00; // terminator at offset 6
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let image = PrgImage::new(&prg).expect("image");
        let mut entries = vec![EntryPoint {
            address: 0x8000,
            reason: "test",
        }];
        let (decoded, _) = decode_with_discovery(&image, &mut entries);
        assert_eq!(
            proven_index_max(&image, &decoded, 0x8003, Mode::AbY),
            None,
            "an entry carrying Y = $80 walks past the terminator, so nothing \
             here bounds the index"
        );
    }

    /// A branch another transfer lands on must keep both edges even though its
    /// lexical predecessor loads a known-zero immediate.
    ///
    /// The first attempt at this fixture passed with the guard disabled, because
    /// its `lda #$00` was itself unreachable and so nothing was ever pruned.
    /// Here the branch is genuinely reached two ways: by falling through the
    /// `lda #$00` (Z set) and by the `jmp` at `$800E` (Z clear).
    #[test]
    fn a_jumped_to_branch_keeps_both_edges_through_a_real_decode() {
        let mut prg = vec![0u8; 0x8000];
        let body: Vec<u8> = vec![
            0xA2, 0x05, // $8000 ldx #$05
            0xA9, 0x00, // $8002 lda #$00      Z set on the fallthrough path
            0xD0, 0x03, // $8004 bne $8009     <- the join
            0x4C, 0x0C, 0x80, // $8006 jmp $800C
            0x91, 0x10, // $8009 sta ($10),y   only on the taken edge
            0x60, // $800B rts
            0xA9, 0x01, // $800C lda #$01      Z clear on the other path
            0x4C, 0x04, 0x80, // $800E jmp $8004  jumps INTO the branch
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let report = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        assert_eq!(
            report.indirect_y_stores.len(),
            1,
            "the store behind the taken edge of a joined branch must survive"
        );
    }

    /// `lda ($nn,x)` is counted, and deliberately not folded into the Y-form
    /// total, which has to keep matching `indirect_load_sites`.
    #[test]
    fn indirect_x_loads_are_counted_separately_from_y_loads() {
        let mut prg = vec![0u8; 0x8000];
        // lda ($10,x) / lda ($20),y / rts
        prg[0x0000..0x0005].copy_from_slice(&[0xA1, 0x10, 0xB1, 0x20, 0x60]);
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let report = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        assert_eq!(report.indirect_loads, 1, "the Y-form count");
        assert_eq!(report.indirect_loads_x, 1, "the X-form count");
        assert_eq!(
            report.indirect_load_sites.len(),
            report.indirect_loads,
            "the site list must keep matching the count it belongs to"
        );
    }

    /// The IRQ vector is a root exactly when the program can reach it. SMB1
    /// cannot (no `CLI`, no `BRK`) and rooting there decodes a data table; a ROM
    /// that does enable interrupts loses real code without the root.
    #[test]
    fn irq_vector_is_rooted_only_for_a_rom_that_can_trap() {
        // Reset body at $8000. The IRQ handler at $9000 contains the only
        // `sta ($10),y` in the image, so it is visible iff the vector is rooted.
        let mut prg = vec![0u8; 0x8000];
        let irq: Vec<u8> = vec![0x91, 0x10, 0x60]; // sta ($10),y / rts
        prg[0x1000..0x1000 + irq.len()].copy_from_slice(&irq);
        // Vectors: NMI $8000, RESET $8000, IRQ $9000.
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x90]);

        // Reset body without `CLI`: interrupts stay masked forever.
        prg[0x0000..0x0002].copy_from_slice(&[0x78, 0x60]); // sei / rts
        let masked = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        assert_eq!(
            masked.indirect_y_stores.len(),
            0,
            "a ROM that never enables interrupts must not root its IRQ vector"
        );

        // Same ROM, but it clears the mask.
        prg[0x0000..0x0002].copy_from_slice(&[0x58, 0x60]); // cli / rts
        let trapping = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        assert_eq!(
            trapping.indirect_y_stores.len(),
            1,
            "a ROM that enables interrupts must root its IRQ vector"
        );
    }

    /// A ROM whose only interrupt evidence is `RTI` gets the root when the
    /// vector addresses code, and does not when it addresses data.
    #[test]
    fn an_rti_only_rom_roots_the_irq_vector_only_when_it_addresses_code() {
        // Reset: rti (no CLI, no PLP, no BRK). IRQ handler at $9000 holds the
        // only `sta ($10),y` in the image.
        let mut prg = vec![0u8; 0x8000];
        prg[0x0000] = 0x40; // rti
        prg[0x1000..0x1003].copy_from_slice(&[0x91, 0x10, 0x60]); // sta ($10),y / rts
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x90]);
        let code = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        assert_eq!(
            code.indirect_y_stores.len(),
            1,
            "an RTI-only ROM whose vector addresses code must be scanned"
        );

        // Same ROM, but the vector points at a byte the opcode table does not
        // model, so the descent is data rather than a handler.
        let mut data = prg.clone();
        data[0x1000] = 0xFF; // not a modelled opcode
        let report = build_write_surface_report(&data, "sha".to_string(), &[]).expect("report");
        assert_eq!(
            report.indirect_y_stores.len(),
            0,
            "a vector into data must not be rooted, or the scan decodes a table"
        );
        assert_eq!(
            report.undecodable_opcode_stops, 0,
            "and the rejected root must leave no undecodable stop behind"
        );
    }

    /// `($nn),y` reads are not only `LDA`: six other opcodes share the mode and
    /// dereference the same pointer pair.
    #[test]
    fn every_indirect_read_opcode_is_counted() {
        let mut prg = vec![0u8; 0x8000];
        // ora/and/eor/adc/lda/cmp/sbc ($10),y then rts
        let body: Vec<u8> = vec![
            0x11, 0x10, 0x31, 0x10, 0x51, 0x10, 0x71, 0x10, 0xB1, 0x10, 0xD1, 0x10, 0xF1, 0x10,
            0x60,
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let report = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        assert_eq!(
            report.indirect_loads, 7,
            "counting only $B1 would report 1 and miss six dereferences"
        );
        assert_eq!(report.indirect_load_sites.len(), 7);
    }

    /// An unproven index over a table that can cross `$FFFF` is unknown, not
    /// safe. Reporting `wraps_into_ram = false` for it would assert the one
    /// thing the analysis did not establish.
    #[test]
    fn an_unproven_index_over_a_high_table_is_unknown_not_safe() {
        let mut prg = vec![0u8; 0x8000];
        // lda $0300,y (y from RAM, unprovable) / tay / lda $FFF0,y / rts
        let body: Vec<u8> = vec![0xB9, 0x00, 0x03, 0xA8, 0xB9, 0xF0, 0xFF, 0x60];
        prg[0x0000..body.len()].copy_from_slice(&body);
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let report = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        let escape = report
            .table_escapes
            .iter()
            .find(|escape| escape.table == 0xFFF0)
            .expect("the high table is considered");
        assert_eq!(
            escape.wrap,
            WrapVerdict::Unproven,
            "neither proven to wrap nor proven safe: it must be reported unknown"
        );
    }

    /// A table value feeding a non-`LDA` indirect read still feeds a pointer.
    #[test]
    fn a_table_feeding_a_non_lda_indirect_read_is_marked() {
        let mut prg = vec![0u8; 0x8000];
        // $8000 ldy #$04 / lda $8010,y / sta $10 / ora ($10),y / jmp $8020
        // $8010 sixteen table bytes
        // $8020 rts   <- the code byte that bounds the table's extent
        let body: Vec<u8> = vec![
            0xA0, 0x04, 0xB9, 0x10, 0x80, 0x85, 0x10, 0x11, 0x10, 0x4C, 0x20, 0x80,
        ];
        prg[0x0000..body.len()].copy_from_slice(&body);
        prg[0x0020] = 0x60; // rts at $8020
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let report = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        let escape = report
            .table_escapes
            .iter()
            .find(|escape| escape.table == 0x8010)
            .expect("the table read is considered");
        assert!(
            escape.feeds_indirect_pointer,
            "the pointer is dereferenced by ORA ($10),y, which is still a \
             dereference"
        );
    }

    /// A table bounded by the cartridge edge rather than by code: for `$FFF0`,
    /// indices 0..=15 are all still in ROM, so the extent is 16 and wrapping
    /// begins at 16. Fabricating `$FFFF` as a code byte made the extent 15 and
    /// claimed a decoded-code boundary that does not exist.
    #[test]
    fn a_wrap_only_table_is_bounded_by_the_wrap_not_by_a_fake_code_byte() {
        let mut prg = vec![0u8; 0x8000];
        // ldy #$05 / lda $FFF0,y / rts
        let body: Vec<u8> = vec![0xA0, 0x05, 0xB9, 0xF0, 0xFF, 0x60];
        prg[0x0000..body.len()].copy_from_slice(&body);
        prg[0x7FFA..0x8000].copy_from_slice(&[0x00, 0x80, 0x00, 0x80, 0x00, 0x80]);
        let report = build_write_surface_report(&prg, "sha".to_string(), &[]).expect("report");
        let escape = report
            .table_escapes
            .iter()
            .find(|escape| escape.table == 0xFFF0)
            .expect("the wrap-only table is recorded");
        assert_eq!(escape.safe_extent, 16, "$FFF0..=$FFFF is sixteen bytes");
        assert_eq!(escape.first_wrapping_index, Some(16));
        assert_eq!(
            escape.first_code_byte, None,
            "the cartridge edge bounds this, not a code byte"
        );
        assert!(
            !escape.index_bound_exceeds_table,
            "index 5 stays inside the sixteen bytes"
        );
        assert_eq!(escape.wrap, WrapVerdict::DoesNotWrap);
    }

    /// NMOS `JMP ($xxFF)` wraps its high-byte fetch within the page. Rooting the
    /// decoder at the non-wrapped address would point it at unrelated bytes.
    #[test]
    fn jmp_indirect_pointer_wraps_within_its_page() {
        let mut prg = vec![0u8; 0x8000];
        // $FEFF/$FE00 hold the real pointer; $FF00 holds a decoy.
        prg[0x7EFF] = 0x34; // $FEFF
        prg[0x7E00] = 0x12; // $FE00 -> high byte on hardware
        prg[0x7F00] = 0xAB; // $FF00 -> high byte if the read did not wrap
        let image = PrgImage::new(&prg).expect("image");
        assert_eq!(
            image.read_u16_jmp_indirect(0xFEFF),
            Some(0x1234),
            "the high byte comes from the start of the same page"
        );
        assert_eq!(
            image.read_u16(0xFEFF),
            Some(0xAB34),
            "a plain little-endian read does not wrap, which is why it is wrong here"
        );
    }

    #[test]
    fn mmc3_maps_registers_and_fixed_banks_in_both_modes() {
        // Four banks, each filled with its own number.
        let mut prg = Vec::new();
        for bank in 0..4u8 {
            prg.extend(std::iter::repeat_n(bank, 0x2000));
        }
        let mode0 = PrgImage::new_mmc3(&prg, false, 1, 0).expect("image");
        assert_eq!(mode0.read(0x8000), Some(1), "$8000 shows R6 in mode 0");
        assert_eq!(mode0.read(0xA000), Some(0), "$A000 shows R7");
        assert_eq!(
            mode0.read(0xC000),
            Some(2),
            "$C000 is second-to-last in mode 0"
        );
        assert_eq!(mode0.read(0xE000), Some(3), "$E000 is the last bank");
        let mode1 = PrgImage::new_mmc3(&prg, true, 1, 0).expect("image");
        assert_eq!(
            mode1.read(0x8000),
            Some(2),
            "$8000 is second-to-last in mode 1"
        );
        assert_eq!(mode1.read(0xC000), Some(1), "$C000 shows R6 in mode 1");
        assert_eq!(mode1.read(0xE000), Some(3));
        assert_eq!(mode1.read(0x7FFF), None, "work RAM is not ROM");
        assert_eq!(mode1.code_floor(), 0x8000);
        assert_eq!(mode1.physical_offset(0xC123), Some(0x2123));
        let wrapped = PrgImage::new_mmc3(&prg, false, 5, 0).expect("image");
        assert_eq!(
            wrapped.read(0x8000),
            Some(1),
            "registers wrap modulo the bank count"
        );
        assert!(PrgImage::new_mmc3(&prg[..0x2000], false, 0, 0).is_err());
        assert!(PrgImage::new_mmc3(&prg[..0x3000], false, 0, 0).is_err());
    }

    #[test]
    fn mmc1_maps_32k_and_16k_prg_modes_by_physical_bank() {
        let mut prg = Vec::new();
        for bank in 0..8u8 {
            prg.extend(std::iter::repeat_n(bank, 0x4000));
        }

        let pair = PrgImage::new_mmc1(&prg, 0x00, 0x02).expect("32 KiB image");
        assert_eq!(pair.read(0x8000), Some(2));
        assert_eq!(pair.read(0xC000), Some(3));
        assert_eq!(pair.physical_offset(0x8000), Some(2 * 0x4000));
        let pair_mode1 = PrgImage::new_mmc1(&prg, 0x04, 0x03).expect("mode 1 image");
        assert_eq!(pair_mode1.read(0x8000), Some(2));
        assert_eq!(pair_mode1.read(0xFFFF), Some(3));
        assert_eq!(pair_mode1.physical_offset(0x7FFF), None);

        let fixed_first = PrgImage::new_mmc1(&prg, 0x08, 0x05).expect("mode 2 image");
        assert_eq!(fixed_first.read(0x8000), Some(0));
        assert_eq!(fixed_first.read(0xC000), Some(5));

        let fixed_last = PrgImage::new_mmc1(&prg, 0x0C, 0x02).expect("mode 3 image");
        assert_eq!(fixed_last.read(0x8000), Some(2));
        assert_eq!(fixed_last.read(0xC000), Some(7));
        assert_eq!(fixed_last.read(0xFFFC), Some(7));
        assert_eq!(fixed_last.code_floor(), 0x8000);

        assert!(PrgImage::new_mmc1(&prg[..0x4000], 0x0C, 0).is_err());
        assert!(PrgImage::new_mmc1(&prg[..0x5000], 0x0C, 0).is_err());
    }

    #[test]
    fn mapper40_maps_rom_below_8000_and_switches_c000() {
        let mut prg = vec![0u8; 8 * 0x2000];
        // Distinctive bytes in each fixed bank, and in two switchable banks.
        prg[6 * 0x2000] = 0x66; // $6000 -> bank 6
        prg[4 * 0x2000] = 0x44; // $8000 -> bank 4
        prg[5 * 0x2000] = 0x55; // $A000 -> bank 5
        prg[7 * 0x2000] = 0x77; // $E000 -> bank 7
        prg[0x2000] = 0x11; // bank 1, seen at $C000 when selected
        prg[2 * 0x2000] = 0x22; // bank 2

        let bank1 = PrgImage::new_mapper40(&prg, 1).expect("image");
        assert_eq!(
            bank1.read(0x6000),
            Some(0x66),
            "$6000 is cartridge ROM here"
        );
        assert_eq!(bank1.read(0x8000), Some(0x44));
        assert_eq!(bank1.read(0xA000), Some(0x55));
        assert_eq!(bank1.read(0xE000), Some(0x77));
        assert_eq!(
            bank1.read(0xC000),
            Some(0x11),
            "switchable window shows bank 1"
        );
        assert_eq!(bank1.code_floor(), 0x6000);

        let bank2 = PrgImage::new_mapper40(&prg, 2).expect("image");
        assert_eq!(bank2.read(0xC000), Some(0x22), "and bank 2 when selected");
        // The masked register only has three bits.
        let wrapped = PrgImage::new_mapper40(&prg, 0x0A).expect("image");
        assert_eq!(
            wrapped.read(0xC000),
            Some(0x22),
            "bank is masked to three bits"
        );

        assert!(
            PrgImage::new_mapper40(&prg[..0x2000], 0).is_err(),
            "an image smaller than the eight banks the layout addresses is rejected"
        );
        let oversized = vec![0u8; 9 * 0x2000];
        assert!(
            PrgImage::new_mapper40(&oversized, 0).is_err(),
            "trailing banks must not be silently ignored"
        );

        // The aliasing that makes a CPU-address-keyed report wrong: bank 6 is
        // visible at $6000 always and at $C000 when selected, so two CPU
        // addresses name one byte; and $C000 names a different byte per bank.
        let bank6 = PrgImage::new_mapper40(&prg, 6).expect("image");
        assert_eq!(
            bank6.physical_offset(0x6000),
            bank6.physical_offset(0xC000),
            "one physical byte under two CPU addresses"
        );
        assert_ne!(
            bank1.physical_offset(0xC000),
            bank2.physical_offset(0xC000),
            "one CPU address over two physical bytes"
        );
        assert_eq!(bank1.physical_offset(0x5FFF), None, "below the cartridge");
    }

    #[test]
    fn rejects_a_wrong_sized_image() {
        assert!(PrgImage::new(&[0u8; 16]).is_err());
        assert!(PrgImage::new(&vec![0u8; 0x4000]).is_ok());
        assert!(PrgImage::new(&vec![0u8; 0x8000]).is_ok());
    }

    #[test]
    fn finds_a_store_whose_pointer_is_written_inline() {
        // $8000: lda #$05 / sta $07 / lda #$00 / sta $06 / sta ($06),y / rts
        let code = [
            0xA9, 0x05, 0x85, 0x07, 0xA9, 0x00, 0x85, 0x06, 0x91, 0x06, 0x60,
        ];
        let prg = image(&[(0x8000, &code)], 0x8000);
        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(report.indirect_y_stores.len(), 1);
        let store = &report.indirect_y_stores[0];
        assert_eq!(store.pc, 0x8008);
        assert_eq!(store.pointer, 0x06);
        assert_eq!(store.low_definitions.len(), 1);
        assert_eq!(store.low_definitions[0].pc, 0x8006);
        assert_eq!(store.high_definitions[0].pc, 0x8002);
        assert!(store.unresolved_entries.is_empty());
        assert_eq!(report.stores_with_escapes, 0);
    }

    /// The callee-summary step is what this module exists for: without it the
    /// store below reports an unresolved pointer inherited from a caller.
    #[test]
    fn resolves_a_pointer_written_inside_a_callee() {
        // $8000: jsr $8010 / sta ($06),y / rts
        // $8010: lda #$05 / sta $07 / lda #$00 / sta $06 / rts
        let main = [0x20, 0x10, 0x80, 0x91, 0x06, 0x60];
        let callee = [0xA9, 0x05, 0x85, 0x07, 0xA9, 0x00, 0x85, 0x06, 0x60];
        let prg = image(&[(0x8000, &main), (0x8010, &callee)], 0x8000);
        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(report.indirect_y_stores.len(), 1);
        let store = &report.indirect_y_stores[0];
        assert_eq!(store.low_definitions.len(), 1);
        assert_eq!(store.low_definitions[0].kind, "call");
        assert_eq!(store.low_definitions[0].callee, Some(0x8010));
        assert_eq!(store.high_definitions[0].kind, "call");
        assert!(
            store.unresolved_entries.is_empty(),
            "callee summary should resolve the pointer instead of escaping to callers"
        );
    }

    /// A store the decoder roots directly is reachable with whatever pointer
    /// zero page already held, so it must not be reported as producer-found
    /// however tidy its loop-carried predecessor looks.
    #[test]
    fn a_store_reachable_from_a_root_is_unresolved() {
        // $8000: sta ($06),y / lda #$05 / sta $07 / lda #$00 / sta $06 /
        //        jmp $8000
        //
        // Walking back from the store finds the definitions on the loop-carried
        // edge. But NMI enters at the store itself, on the first pass, before
        // any of them has run.
        let main = [
            0x91, 0x06, // $8000 sta ($06),y
            0xA9, 0x05, // $8002 lda #$05
            0x85, 0x07, // $8004 sta $07
            0xA9, 0x00, // $8006 lda #$00
            0x85, 0x06, // $8008 sta $06
            0x4C, 0x00, 0x80, // $800A jmp $8000
        ];
        let prg = image(&[(0x8000, &main)], 0x8000);
        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(report.indirect_y_stores.len(), 1);
        let store = &report.indirect_y_stores[0];
        assert!(
            !store.low_definitions.is_empty(),
            "the loop-carried definitions are still found"
        );
        assert!(
            !store.unresolved_entries.is_empty(),
            "but the root entry reaches the store before any of them runs, so \
             this is not producer-found"
        );
    }

    #[test]
    fn reports_an_inherited_pointer_as_unresolved() {
        // The pointer is never written anywhere, so it is genuinely inherited.
        let main = [0x91, 0x06, 0x60];
        let prg = image(&[(0x8000, &main)], 0x8000);
        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(report.indirect_y_stores.len(), 1);
        assert_eq!(report.stores_with_escapes, 1);
        assert!(!report.indirect_y_stores[0].unresolved_entries.is_empty());
    }

    #[test]
    fn counts_indirect_loads_separately() {
        // lda ($06),y / sta ($06),y / rts
        let main = [0xB1, 0x06, 0x91, 0x06, 0x60];
        let prg = image(&[(0x8000, &main)], 0x8000);
        let report = build_write_surface_report(&prg, "test".into(), &[]).expect("report");
        assert_eq!(report.indirect_loads, 1);
        assert_eq!(report.indirect_y_stores.len(), 1);
        assert_eq!(report.indirect_x_stores.len(), 0);
    }
}
