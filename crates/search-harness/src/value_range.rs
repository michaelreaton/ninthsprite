//! Sound value-set (abstract interpretation) pass over a decoded PRG image.
//!
//! This is the single source of truth for the value analysis the static tools in
//! this crate run on top of [`crate::prg_decode`]. It provides the abstract-value
//! lattice, the register fixpoint, and the store/load reach helpers.
//!
//! SOUNDNESS
//! ---------
//! Every abstract value over-approximates the concrete value set:
//! * the lattice is `Bottom < Set(<=CAP) < Range(lo,hi) < Top`, joined only
//!   upward, so the fixpoint grows monotonically and terminates;
//! * every transfer returns a superset of the concrete result, and anything that
//!   cannot be modelled precisely (a RAM load with memory tracking off, a value
//!   from a callee, `ADC`/`SBC`/`ORA`/`EOR`, a shift through carry) returns `Top`;
//! * registers are `Top` at every decoder root, at every `JSR` target and on the
//!   fall-through after any `JSR`, because the 6502 gives no callee-save
//!   guarantee.
//!
//! So a bound obtained here can only be looser than the truth, never tighter: an
//! over-approximation is a lead to inspect, an under-approximation would be a lie.

// The lattice cases are written out one per arm even where two of them widen to
// the same value: each arm records which lattice element is being handled, and
// collapsing them would hide a case the next transfer function has to consider.
#![allow(clippy::match_same_arms)]
//!
//! Extracted verbatim from `examples/valuerange.rs`, which had grown a second
//! copy inside `examples/dispatch_bound.rs`; a value lattice that drifts between
//! copies silently changes what each analysis can prove.

use std::collections::{BTreeMap, BTreeSet};

use crate::prg_decode::{
    branch_target, previous_instruction, ram_alias, read_inline_table, Decoded, Insn, Mode,
    PrgImage,
};

// ===========================================================================
// PART B - the abstract value-set lattice
// ===========================================================================

/// Cap on the size of a concrete value set before it is widened to a range.
pub const CAP: usize = 64;

/// A sound over-approximation of a byte's value set.
///
/// Ordered as a lattice `Bottom < Set < Range < Top`. Every operation returns a
/// superset of the concrete result; when precision is lost it climbs the
/// lattice, never the reverse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbVal {
    /// Unreachable / no value yet.
    Bottom,
    /// Exactly these values (size `<= CAP`, non-empty).
    Set(BTreeSet<u8>),
    /// Every value in `lo..=hi` (used once a set outgrows `CAP`).
    Range(u8, u8),
    /// Any byte, `0..=255`.
    Top,
}

impl AbVal {
    /// Build from an explicit value set, widening to a range past `CAP`.
    pub fn from_set(s: BTreeSet<u8>) -> AbVal {
        if s.is_empty() {
            AbVal::Bottom
        } else if s.len() <= CAP {
            AbVal::Set(s)
        } else {
            let lo = *s.iter().next().unwrap();
            let hi = *s.iter().next_back().unwrap();
            AbVal::range(lo, hi)
        }
    }
    /// Build a range, normalising the full byte range to [`AbVal::Top`].
    pub fn range(lo: u8, hi: u8) -> AbVal {
        if lo == 0 && hi == 255 {
            AbVal::Top
        } else {
            AbVal::Range(lo, hi)
        }
    }
    /// The singleton value set `{v}`.
    pub fn single(v: u8) -> AbVal {
        AbVal::Set(BTreeSet::from([v]))
    }

    /// Least upper bound. Only ever moves up the lattice.
    #[must_use]
    pub fn join(&self, other: &AbVal) -> AbVal {
        match (self, other) {
            (AbVal::Bottom, x) | (x, AbVal::Bottom) => x.clone(),
            (AbVal::Top, _) | (_, AbVal::Top) => AbVal::Top,
            (AbVal::Set(a), AbVal::Set(b)) => {
                let mut u = a.clone();
                u.extend(b);
                AbVal::from_set(u)
            }
            (AbVal::Set(s), AbVal::Range(lo, hi)) | (AbVal::Range(lo, hi), AbVal::Set(s)) => {
                let smin = *s.iter().next().unwrap();
                let smax = *s.iter().next_back().unwrap();
                AbVal::range(smin.min(*lo), smax.max(*hi))
            }
            (AbVal::Range(a, b), AbVal::Range(c, d)) => AbVal::range((*a).min(*c), (*b).max(*d)),
        }
    }

    /// Concrete offsets to enumerate for reach / table gathering.
    pub fn offsets(&self) -> Vec<u16> {
        match self {
            AbVal::Bottom => vec![],
            AbVal::Set(s) => s.iter().map(|v| u16::from(*v)).collect(),
            AbVal::Range(lo, hi) => (u16::from(*lo)..=u16::from(*hi)).collect(),
            AbVal::Top => (0u16..=255).collect(),
        }
    }
    /// Largest offset this value can contribute to an indexed address.
    pub fn max_offset(&self) -> u16 {
        match self {
            AbVal::Bottom => 0,
            AbVal::Set(s) => u16::from(*s.iter().next_back().unwrap()),
            AbVal::Range(_, hi) => u16::from(*hi),
            AbVal::Top => 255,
        }
    }
    /// A genuinely unbounded index: could be any byte.
    pub fn is_unbounded(&self) -> bool {
        matches!(self, AbVal::Top)
    }
    /// Human-readable rendering for report output.
    pub fn describe(&self) -> String {
        match self {
            AbVal::Bottom => "(unreached)".to_string(),
            AbVal::Top => "0..=255 (unbounded)".to_string(),
            AbVal::Range(lo, hi) => format!("${lo:02X}..=${hi:02X}"),
            AbVal::Set(s) => {
                if s.len() <= 12 {
                    let items: Vec<String> = s.iter().map(|v| format!("${v:02X}")).collect();
                    format!("{{{}}}", items.join(","))
                } else {
                    let lo = *s.iter().next().unwrap();
                    let hi = *s.iter().next_back().unwrap();
                    format!("{{{} values, ${lo:02X}..${hi:02X}}}", s.len())
                }
            }
        }
    }
}

// --- transfer helpers on AbVal (each returns a sound superset) ---

/// Apply a byte function pointwise, widening a range to its enumerated image.
pub fn map_bytes(v: &AbVal, f: impl Fn(u8) -> u8) -> AbVal {
    match v {
        AbVal::Bottom => AbVal::Bottom,
        AbVal::Set(s) => AbVal::from_set(s.iter().map(|b| f(*b)).collect()),
        // Non-monotone byte maps on a range widen to the enumerated image.
        AbVal::Range(lo, hi) => AbVal::from_set((*lo..=*hi).map(f).collect()),
        AbVal::Top => AbVal::from_set((0u8..=255).map(f).collect()),
    }
}

/// `INC`: increment every value, wrapping.
pub fn op_inc(v: &AbVal) -> AbVal {
    match v {
        AbVal::Range(lo, hi) if *hi < 255 => AbVal::range(lo + 1, hi + 1),
        AbVal::Range(_, _) => AbVal::Top,
        AbVal::Top => AbVal::Top,
        other => map_bytes(other, |b| b.wrapping_add(1)),
    }
}
/// `DEC`: decrement every value, wrapping.
pub fn op_dec(v: &AbVal) -> AbVal {
    match v {
        AbVal::Range(lo, hi) if *lo > 0 => AbVal::range(lo - 1, hi - 1),
        AbVal::Range(_, _) => AbVal::Top,
        AbVal::Top => AbVal::Top,
        other => map_bytes(other, |b| b.wrapping_sub(1)),
    }
}
/// `AND #mask`: the result's set bits are a subset of `mask`.
///
/// Computed by enumeration, which is exact: the image of any value set under
/// `& mask` has at most `2^popcount(mask)` members, so a `Top` operand and a
/// one-bit mask still give a two-element answer rather than a range.
pub fn op_and(v: &AbVal, mask: u8) -> AbVal {
    map_bytes(v, |b| b & mask)
}

/// `ORA #mask`: the result's set bits are a superset of `mask`.
pub fn op_ora(v: &AbVal, mask: u8) -> AbVal {
    map_bytes(v, |b| b | mask)
}

/// `EOR #mask`: a bijection, so the answer is as precise as the input.
pub fn op_eor(v: &AbVal, mask: u8) -> AbVal {
    map_bytes(v, |b| b ^ mask)
}

/// `AND` against a value this pass does not know exactly.
///
/// `x & y <= min(x, y)` and clears every bit either operand clears, so the
/// result is bounded by the smaller operand's maximum. Enumerated exactly when
/// both sides are small enough, and bounded otherwise.
pub fn op_and_dyn(a: &AbVal, b: &AbVal) -> AbVal {
    if let (AbVal::Set(x), AbVal::Set(y)) = (a, b) {
        let mut out = BTreeSet::new();
        for p in x {
            for q in y {
                out.insert(p & q);
            }
        }
        return AbVal::from_set(out);
    }
    if matches!(a, AbVal::Bottom) || matches!(b, AbVal::Bottom) {
        return AbVal::Bottom;
    }
    AbVal::range(
        0,
        u8::try_from(a.max_offset().min(b.max_offset())).unwrap_or(u8::MAX),
    )
}
/// `LSR`: logical shift right by one.
pub fn op_lsr(v: &AbVal) -> AbVal {
    match v {
        AbVal::Set(s) => AbVal::from_set(s.iter().map(|b| b >> 1).collect()),
        AbVal::Range(lo, hi) => AbVal::range(lo >> 1, hi >> 1),
        AbVal::Top => AbVal::range(0, 127),
        AbVal::Bottom => AbVal::Bottom,
    }
}
/// `ASL`: arithmetic shift left by one, wrapping out of bit 7.
pub fn op_asl(v: &AbVal) -> AbVal {
    match v {
        AbVal::Set(s) => AbVal::from_set(s.iter().map(|b| b.wrapping_shl(1)).collect()),
        AbVal::Range(lo, hi) if *hi <= 127 => AbVal::range(lo << 1, hi << 1),
        _ => AbVal::Top,
    }
}

// --- comparison / branch edge refinement (all exact on Set, sound on Range) ---

/// Keep only the values below `n` (the taken edge of `BCC`).
pub fn refine_lt(v: &AbVal, n: u8) -> AbVal {
    // keep values < n
    match v {
        AbVal::Set(s) => AbVal::from_set(s.iter().copied().filter(|b| *b < n).collect()),
        AbVal::Range(lo, hi) => {
            if *lo >= n {
                AbVal::Bottom
            } else {
                AbVal::range(*lo, (*hi).min(n - 1))
            }
        }
        AbVal::Top => {
            if n == 0 {
                AbVal::Bottom
            } else {
                AbVal::range(0, n - 1)
            }
        }
        AbVal::Bottom => AbVal::Bottom,
    }
}
/// Keep only the values at or above `n` (the taken edge of `BCS`).
pub fn refine_ge(v: &AbVal, n: u8) -> AbVal {
    match v {
        AbVal::Set(s) => AbVal::from_set(s.iter().copied().filter(|b| *b >= n).collect()),
        AbVal::Range(lo, hi) => {
            if *hi < n {
                AbVal::Bottom
            } else {
                AbVal::range((*lo).max(n), *hi)
            }
        }
        AbVal::Top => AbVal::range(n, 255),
        AbVal::Bottom => AbVal::Bottom,
    }
}
/// Keep only the value `n` (the taken edge of `BEQ`).
pub fn refine_eq(v: &AbVal, n: u8) -> AbVal {
    match v {
        AbVal::Set(s) => {
            if s.contains(&n) {
                AbVal::single(n)
            } else {
                AbVal::Bottom
            }
        }
        AbVal::Range(lo, hi) => {
            if n >= *lo && n <= *hi {
                AbVal::single(n)
            } else {
                AbVal::Bottom
            }
        }
        AbVal::Top => AbVal::single(n),
        AbVal::Bottom => AbVal::Bottom,
    }
}
/// Drop the value `n` (the taken edge of `BNE`).
pub fn refine_ne(v: &AbVal, n: u8) -> AbVal {
    match v {
        AbVal::Set(s) => AbVal::from_set(s.iter().copied().filter(|b| *b != n).collect()),
        AbVal::Range(lo, hi) => {
            if *lo == *hi && *lo == n {
                AbVal::Bottom
            } else if *lo == n {
                AbVal::range(lo + 1, *hi)
            } else if *hi == n {
                AbVal::range(*lo, hi - 1)
            } else {
                AbVal::Range(*lo, *hi)
            }
        }
        other => other.clone(),
    }
}

// ===========================================================================
// PART C - the register value-set fixpoint over the CFG
// ===========================================================================

/// Register file: [A, X, Y].
pub type Regs = [AbVal; 3];
/// Opcodes that write memory (stores and read-modify-writes).
pub const STORE_MNEMONICS: &[&str] = &[
    "STA", "STX", "STY", "INC", "DEC", "ASL", "LSR", "ROL", "ROR",
];

/// Index of the accumulator in [`Regs`].
pub const A: usize = 0;
/// Index of the X register in [`Regs`].
pub const X: usize = 1;
/// Index of the Y register in [`Regs`].
pub const Y: usize = 2;

/// The unconstrained register file, used as the entry state.
pub fn top_regs() -> Regs {
    [AbVal::Top, AbVal::Top, AbVal::Top]
}
/// The unreached register file, used as the initial fixpoint value.
pub fn bottom_regs() -> Regs {
    [AbVal::Bottom, AbVal::Bottom, AbVal::Bottom]
}
/// Pointwise least upper bound of two register files.
pub fn join_regs(a: &Regs, b: &Regs) -> Regs {
    [a[0].join(&b[0]), a[1].join(&b[1]), a[2].join(&b[2])]
}

/// Which register a comparison / sign-setting instruction concerns.
pub fn compared_reg(insn: Insn) -> Option<usize> {
    match insn.mnemonic {
        "CMP" => Some(A),
        "CPX" => Some(X),
        "CPY" => Some(Y),
        _ => None,
    }
}
/// For a BPL/BMI following an op that leaves its result in a known register,
/// which register holds the sign-tested value.
pub fn sign_source_reg(insn: Insn) -> Option<usize> {
    match (insn.mnemonic, insn.mode) {
        ("DEX" | "INX" | "LDX" | "TAX" | "TSX", _) => Some(X),
        ("DEY" | "INY" | "LDY" | "TAY", _) => Some(Y),
        ("LDA" | "AND" | "ORA" | "EOR" | "TXA" | "TYA" | "PLA", _) => Some(A),
        ("LSR" | "ASL" | "ROL" | "ROR", Mode::Acc) => Some(A),
        _ => None,
    }
}

/// A load's value, given the current register state and memory estimate.
///
/// Returns `Top` whenever the source cannot be modelled soundly (a RAM read
/// when memory tracking is off, an MMIO register, an unbounded indirect).
pub fn eval_load(
    prg: &PrgImage<'_>,
    insn: Insn,
    regs: &Regs,
    mem: Option<&BTreeMap<u16, AbVal>>,
) -> AbVal {
    let read_addr = |addr: u16| -> AbVal {
        if let Some(byte) = prg.read(addr) {
            // A fixed ROM byte is a constant.
            AbVal::single(byte)
        } else if let Some(alias) = ram_alias(addr) {
            match mem {
                Some(m) => m.get(&alias).cloned().unwrap_or(AbVal::Top),
                None => AbVal::Top,
            }
        } else {
            // MMIO ($2000-$401F), open bus, etc.
            AbVal::Top
        }
    };
    match insn.mode {
        Mode::Imm => AbVal::single((insn.operand & 0xFF) as u8),
        Mode::Zp | Mode::Abs => read_addr(insn.operand),
        Mode::AbX | Mode::AbY => {
            let idx = if insn.mode == Mode::AbX {
                &regs[X]
            } else {
                &regs[Y]
            };
            let mut acc = AbVal::Bottom;
            for off in idx.offsets() {
                acc = acc.join(&read_addr(insn.operand.wrapping_add(off)));
                if acc == AbVal::Top {
                    break;
                }
            }
            acc
        }
        Mode::ZpX | Mode::ZpY => {
            let idx = if insn.mode == Mode::ZpX {
                &regs[X]
            } else {
                &regs[Y]
            };
            let mut acc = AbVal::Bottom;
            for off in idx.offsets() {
                let addr = (insn.operand + off) & 0x00FF;
                acc = acc.join(&read_addr(addr));
                if acc == AbVal::Top {
                    break;
                }
            }
            acc
        }
        // Indirect: pointer not tracked -> any byte.
        Mode::IzX | Mode::IzY => AbVal::Top,
        _ => AbVal::Top,
    }
}

/// Apply an instruction's effect to the register file (no control transfer).
pub fn apply_regs(
    prg: &PrgImage<'_>,
    insn: Insn,
    mem: Option<&BTreeMap<u16, AbVal>>,
    r: &Regs,
) -> Regs {
    let mut out = r.clone();
    match (insn.mnemonic, insn.mode) {
        ("LDA", _) => out[A] = eval_load(prg, insn, r, mem),
        ("LDX", _) => out[X] = eval_load(prg, insn, r, mem),
        ("LDY", _) => out[Y] = eval_load(prg, insn, r, mem),
        ("TAX", _) => out[X] = r[A].clone(),
        ("TAY", _) => out[Y] = r[A].clone(),
        ("TXA", _) => out[A] = r[X].clone(),
        ("TYA", _) => out[A] = r[Y].clone(),
        ("TSX", _) => out[X] = AbVal::Top,
        ("INX", _) => out[X] = op_inc(&r[X]),
        ("DEX", _) => out[X] = op_dec(&r[X]),
        ("INY", _) => out[Y] = op_inc(&r[Y]),
        ("DEY", _) => out[Y] = op_dec(&r[Y]),
        ("AND", Mode::Imm) => out[A] = op_and(&r[A], (insn.operand & 0xFF) as u8),
        ("ORA", Mode::Imm) => out[A] = op_ora(&r[A], (insn.operand & 0xFF) as u8),
        ("EOR", Mode::Imm) => out[A] = op_eor(&r[A], (insn.operand & 0xFF) as u8),
        // `AND` against memory still narrows A even when the operand is unknown,
        // so it must be modelled: leaving A alone here would be an
        // under-approximation, the one direction this pass may never take.
        ("AND", _) => out[A] = op_and_dyn(&r[A], &eval_load(prg, insn, r, mem)),
        ("LSR", Mode::Acc) => out[A] = op_lsr(&r[A]),
        ("ASL", Mode::Acc) => out[A] = op_asl(&r[A]),
        // Accumulator results we do not model precisely.
        ("ORA" | "EOR" | "ADC" | "SBC", _) => out[A] = AbVal::Top,
        ("ROL" | "ROR", Mode::Acc) => out[A] = AbVal::Top,
        ("PLA", _) => out[A] = AbVal::Top,
        // A JSR runs a callee that may clobber every register.
        ("JSR", _) => out = top_regs(),
        // Stores, compares, flags, INC/DEC of memory, pushes: no register change.
        _ => {}
    }
    out
}

/// Compute the per-instruction entry state (registers) to a fixpoint.
pub fn analyse_registers(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    mem: Option<&BTreeMap<u16, AbVal>>,
) -> BTreeMap<u16, Regs> {
    let mut entry: BTreeMap<u16, Regs> = BTreeMap::new();
    let mut work: Vec<u16> = Vec::new();

    // Seed: every point the analysis cannot see a predecessor state for enters
    // with all registers unknown. That is decoder roots (vectors, dispatch and
    // indirect-jump targets), every JSR target (entered with caller-set
    // registers this flow-sensitive pass does not thread across the call), and
    // any instruction with no intraprocedural predecessor.
    let mut seeds: BTreeSet<u16> = decoded.roots.clone();
    seeds.extend(decoded.calls.values().copied());
    for pc in decoded.insns.keys() {
        let has_pred = decoded.predecessors.get(pc).is_some_and(|p| !p.is_empty());
        if !has_pred {
            seeds.insert(*pc);
        }
    }
    for pc in seeds {
        if decoded.insns.contains_key(&pc) {
            entry.insert(pc, top_regs());
            work.push(pc);
        }
    }

    while let Some(pc) = work.pop() {
        let Some(insn) = decoded.insns.get(&pc).copied() else {
            continue;
        };
        let in_state = entry.get(&pc).cloned().unwrap_or_else(bottom_regs);
        let post = apply_regs(prg, insn, mem, &in_state);

        let succs = decoded.successors.get(&pc).cloned().unwrap_or_default();
        for succ in succs {
            let edge_state = refine_edge(decoded, pc, insn, succ, &post);
            let merged = match entry.get(&succ) {
                Some(existing) => join_regs(existing, &edge_state),
                None => edge_state.clone(),
            };
            if entry.get(&succ) != Some(&merged) {
                entry.insert(succ, merged);
                work.push(succ);
            }
        }
    }
    entry
}

/// Refine the post-state along one out-edge of a conditional branch using the
/// dominating comparison or sign test.
pub fn refine_edge(decoded: &Decoded, pc: u16, insn: Insn, succ: u16, post: &Regs) -> Regs {
    if insn.mode != Mode::Rel {
        return post.clone();
    }
    let taken = branch_target(pc, insn.operand);
    let is_taken = succ == taken;
    let Some(previous) = previous_instruction(&decoded.insns, pc) else {
        return post.clone();
    };
    let mut out = post.clone();

    // cmp/cpx/cpy #N dominating BCC/BCS/BEQ/BNE.
    if previous.mode == Mode::Imm {
        if let Some(reg) = compared_reg(previous) {
            let n = (previous.operand & 0xFF) as u8;
            let refined = match (insn.mnemonic, is_taken) {
                ("BCC", true) | ("BCS", false) => Some(refine_lt(&out[reg], n)),
                ("BCS", true) | ("BCC", false) => Some(refine_ge(&out[reg], n)),
                ("BEQ", true) | ("BNE", false) => Some(refine_eq(&out[reg], n)),
                ("BNE", true) | ("BEQ", false) => Some(refine_ne(&out[reg], n)),
                _ => None,
            };
            if let Some(r) = refined {
                out[reg] = r;
                return out;
            }
        }
    }

    // bpl/bmi testing the sign of the previous op's result register.
    if matches!(insn.mnemonic, "BPL" | "BMI") {
        if let Some(reg) = sign_source_reg(previous) {
            let refined = match (insn.mnemonic, is_taken) {
                ("BPL", true) | ("BMI", false) => refine_lt(&out[reg], 0x80), // bit7 clear
                ("BMI", true) | ("BPL", false) => refine_ge(&out[reg], 0x80), // bit7 set
                _ => out[reg].clone(),
            };
            out[reg] = refined;
        }
    }
    out
}

/// A memory-writing instruction: a store, or a read-modify-write whose mode
/// names a memory operand. `asl a`/`lsr a`/`ror a`/`rol a` (Accumulator mode)
/// touch no memory and are excluded.
pub fn is_memory_store(insn: Insn) -> bool {
    STORE_MNEMONICS.contains(&insn.mnemonic)
        && matches!(
            insn.mode,
            Mode::Zp
                | Mode::Abs
                | Mode::ZpX
                | Mode::ZpY
                | Mode::AbX
                | Mode::AbY
                | Mode::IzX
                | Mode::IzY
        )
}

/// The value an indexed register carries at a store/load, per addressing mode.
pub fn index_value(insn: Insn, regs: &Regs) -> Option<&AbVal> {
    match insn.mode {
        Mode::AbX | Mode::ZpX | Mode::IzX => Some(&regs[X]),
        Mode::AbY | Mode::ZpY | Mode::IzY => Some(&regs[Y]),
        _ => None,
    }
}

/// The concrete set of CPU addresses a store can name, given its index value.
/// Returns `None` for pointer-derived indirect stores, whose target is any RAM.
pub fn store_reach(insn: Insn, regs: &Regs) -> Option<Vec<u16>> {
    match insn.mode {
        Mode::Zp | Mode::Abs => Some(vec![insn.operand]),
        Mode::AbX | Mode::AbY => {
            let idx = index_value(insn, regs).unwrap();
            Some(
                idx.offsets()
                    .into_iter()
                    .map(|o| insn.operand.wrapping_add(o))
                    .collect(),
            )
        }
        Mode::ZpX | Mode::ZpY => {
            let idx = index_value(insn, regs).unwrap();
            Some(
                idx.offsets()
                    .into_iter()
                    .map(|o| (insn.operand + o) & 0x00FF)
                    .collect(),
            )
        }
        Mode::IzX | Mode::IzY => None,
        _ => None,
    }
}

/// The register value written by a store instruction (for value-set of a cell).
pub fn stored_value(
    prg: &PrgImage<'_>,
    insn: Insn,
    regs: &Regs,
    mem: Option<&BTreeMap<u16, AbVal>>,
) -> AbVal {
    match insn.mnemonic {
        "STA" => regs[A].clone(),
        "STX" => regs[X].clone(),
        "STY" => regs[Y].clone(),
        // read-modify-write: value derived from memory we do not track precisely
        "INC" | "DEC" | "ASL" | "LSR" | "ROL" | "ROR" => {
            let _ = (prg, mem);
            AbVal::Top
        }
        _ => AbVal::Top,
    }
}

// ===========================================================================
// PART D - the interprocedural refinement
// ===========================================================================
//
// [`analyse_registers`] is intraprocedural, and that costs it two things:
//
// * every `JSR` sets all three registers to Top, because the 6502 gives no
//   callee-save guarantee and the pass cannot see what the callee does;
// * every `JSR` target is *seeded* at Top, because the pass does not thread
//   caller state across the call.
//
// Both are artifacts of the analysis, not of the program. This part removes
// them, and on SMB1 they are the dominant source of unbounded results: the
// six-store OAM-hide chain at `$C5B9-$C5C8` is unbounded purely because it is
// entered by `jsr` at four separate points inside the run.
//
// PRECONDITION, and the reason this is sound
// ------------------------------------------
// Dropping the Top seed on a routine entry is only sound if EVERY way into that
// entry is modelled. There are exactly three:
//
// 1. a `JSR` - captured by `Decoded::callers`, and complete because the decode
//    is closed under control flow (every call site is itself decoded);
// 2. a fall-through or branch - captured by `Decoded::predecessors`;
// 3. a decoder root - a reset/NMI/IRQ vector, a dispatch-table target or an
//    indirect-jump target. These are NOT predecessor edges, and which dispatch
//    site reaches which root is not modelled here.
//
// So the seed is dropped only for entries that are not in `Decoded::roots`.
// Every root keeps its Top seed, including every dispatch handler. That is the
// conservative direction and it is what keeps this an over-approximation.
//
// A `jsr` to a dispatcher is a TAIL TRANSFER (the dispatcher's two `pla`s pop
// the call frame before the `jmp`), so the handler's `rts` returns to the
// caller of the routine containing the `jsr`, not to the instruction after it.
// `prg_decode` already gives such a `JSR` no successors; here it additionally
// means the handlers' exits are the enclosing routine's exits.

/// What a routine does to one register, as seen by its callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegEffect {
    /// No instruction in the routine or anything it calls writes this register,
    /// so the caller's value survives the call.
    Preserved,
    /// The routine writes it; this is the join over every exit, computed with
    /// the routine entered at Top, so it is caller-independent.
    Set(AbVal),
}

/// Per-routine register effects, keyed by routine entry address.
pub type Summaries = BTreeMap<u16, [RegEffect; 3]>;

/// Instructions in one call frame: reachable from `entry` without descending
/// into an ordinary `JSR`, but following a dispatcher `JSR` into its handlers,
/// because a tail transfer keeps those inside this frame.
fn frame_instructions(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    dispatchers: &BTreeSet<u16>,
    entry: u16,
) -> BTreeSet<u16> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![entry];
    while let Some(pc) = stack.pop() {
        if !decoded.insns.contains_key(&pc) || !seen.insert(pc) {
            continue;
        }
        let insn = decoded.insns[&pc];
        if insn.mnemonic == "JSR" {
            if let Some(&callee) = decoded.calls.get(&pc) {
                if dispatchers.contains(&callee) {
                    stack.extend(read_inline_table(prg, decoded, pc).0);
                }
            }
        }
        if let Some(succs) = decoded.successors.get(&pc) {
            stack.extend(succs.iter().copied());
        }
    }
    seen
}

/// Which register an instruction writes, if any.
fn written_reg(insn: Insn) -> Option<usize> {
    match (insn.mnemonic, insn.mode) {
        ("LDA" | "TXA" | "TYA" | "PLA" | "ORA" | "EOR" | "ADC" | "SBC" | "AND", _) => Some(A),
        ("LSR" | "ASL" | "ROL" | "ROR", Mode::Acc) => Some(A),
        ("LDX" | "TAX" | "TSX" | "INX" | "DEX", _) => Some(X),
        ("LDY" | "TAY" | "INY" | "DEY", _) => Some(Y),
        _ => None,
    }
}

/// Registers each routine may write, including through everything it calls.
///
/// Computed to a fixpoint over the call graph rather than by descent, so a cycle
/// (SMB1 has none, but nothing here depends on that) converges instead of
/// recursing.
fn clobber_sets(
    decoded: &Decoded,
    dispatchers: &BTreeSet<u16>,
    frames: &BTreeMap<u16, BTreeSet<u16>>,
) -> BTreeMap<u16, [bool; 3]> {
    let mut direct: BTreeMap<u16, [bool; 3]> = BTreeMap::new();
    let mut callees: BTreeMap<u16, BTreeSet<u16>> = BTreeMap::new();
    for (entry, body) in frames {
        let mut writes = [false; 3];
        let mut inner = BTreeSet::new();
        for pc in body {
            let insn = decoded.insns[pc];
            if let Some(r) = written_reg(insn) {
                writes[r] = true;
            }
            if insn.mnemonic == "JSR" {
                if let Some(&callee) = decoded.calls.get(pc) {
                    if !dispatchers.contains(&callee) {
                        inner.insert(callee);
                    }
                }
            }
        }
        direct.insert(*entry, writes);
        callees.insert(*entry, inner);
    }
    // A callee this pass has no frame for could do anything.
    let mut out = direct;
    loop {
        let mut changed = false;
        let keys: Vec<u16> = out.keys().copied().collect();
        for entry in keys {
            let mut writes = out[&entry];
            for callee in &callees[&entry] {
                match out.get(callee) {
                    Some(c) => {
                        for r in 0..3 {
                            writes[r] |= c[r];
                        }
                    }
                    None => writes = [true; 3],
                }
            }
            if writes != out[&entry] {
                out.insert(entry, writes);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    out
}

/// Apply a routine's summary to the caller's register state.
fn apply_summary(summary: Option<&[RegEffect; 3]>, before: &Regs) -> Regs {
    let Some(effect) = summary else {
        return top_regs();
    };
    let mut out = before.clone();
    for r in 0..3 {
        if let RegEffect::Set(v) = &effect[r] {
            out[r] = v.clone();
        }
    }
    out
}

/// One flow-sensitive round of the interprocedural fixpoint, at fixed summaries.
fn flow_round(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    dispatchers: &BTreeSet<u16>,
    mem: Option<&BTreeMap<u16, AbVal>>,
    seeds: &BTreeSet<u16>,
    summaries: &Summaries,
    overrides: &BTreeMap<u16, (usize, AbVal)>,
) -> BTreeMap<u16, Regs> {
    let mut entry: BTreeMap<u16, Regs> = BTreeMap::new();
    let mut work: Vec<u16> = Vec::new();
    for pc in seeds {
        if decoded.insns.contains_key(pc) {
            entry.insert(*pc, top_regs());
            work.push(*pc);
        }
    }
    let push_into =
        |target: u16, state: &Regs, entry: &mut BTreeMap<u16, Regs>, work: &mut Vec<u16>| {
            if !decoded.insns.contains_key(&target) {
                return;
            }
            let merged = match entry.get(&target) {
                Some(existing) => join_regs(existing, state),
                None => state.clone(),
            };
            if entry.get(&target) != Some(&merged) {
                entry.insert(target, merged);
                work.push(target);
            }
        };
    while let Some(pc) = work.pop() {
        let Some(insn) = decoded.insns.get(&pc).copied() else {
            continue;
        };
        let in_state = entry.get(&pc).cloned().unwrap_or_else(bottom_regs);

        // A call: the callee is entered with this state, and control resumes
        // here with the callee's summary applied.
        let mut post = apply_regs(prg, insn, mem, &in_state);
        if let Some((reg, value)) = overrides.get(&pc) {
            post[*reg] = value.clone();
        }
        if insn.mnemonic == "JSR" {
            if let Some(&callee) = decoded.calls.get(&pc) {
                let handoff: Vec<u16> = if dispatchers.contains(&callee) {
                    // Tail transfer: the handlers run in this frame.
                    read_inline_table(prg, decoded, pc).0
                } else {
                    vec![callee]
                };
                for target in handoff {
                    push_into(target, &in_state, &mut entry, &mut work);
                }
                post = apply_summary(summaries.get(&callee), &in_state);
            }
        }

        let succs = decoded.successors.get(&pc).cloned().unwrap_or_default();
        for succ in succs {
            let edge_state = refine_edge(decoded, pc, insn, succ, &post);
            push_into(succ, &edge_state, &mut entry, &mut work);
        }
    }
    entry
}

/// The interprocedural register fixpoint.
///
/// Returns the entry state of every instruction and the routine summaries that
/// produced it. Strictly more precise than [`analyse_registers`] and sound for
/// the reason stated above; `interprocedural_is_tighter` checks the first claim
/// on real data rather than asserting it.
#[must_use]
pub fn analyse_registers_interprocedural(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    dispatchers: &BTreeSet<u16>,
    mem: Option<&BTreeMap<u16, AbVal>>,
) -> (BTreeMap<u16, Regs>, Summaries) {
    analyse_registers_pinned(prg, decoded, dispatchers, mem, &BTreeMap::new())
}

/// [`analyse_registers_interprocedural`] with per-instruction register pins.
///
/// `overrides` maps an instruction address to `(register, value)` and replaces
/// that register in the instruction's post-state. This is trace partitioning at
/// a program point: every concrete execution of that instruction produces some
/// value, so analysing each candidate value separately and taking the union of
/// the answers covers every execution. Pinning is only meaningful where the
/// pinned instruction is the sole definition reaching the query site - see
/// [`reaching_defs`].
#[must_use]
pub fn analyse_registers_pinned(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    dispatchers: &BTreeSet<u16>,
    mem: Option<&BTreeMap<u16, AbVal>>,
    overrides: &BTreeMap<u16, (usize, AbVal)>,
) -> (BTreeMap<u16, Regs>, Summaries) {
    let routines: BTreeSet<u16> = decoded
        .callers
        .keys()
        .copied()
        .filter(|entry| decoded.insns.contains_key(entry))
        .collect();
    let mut frames: BTreeMap<u16, BTreeSet<u16>> = BTreeMap::new();
    for entry in &routines {
        frames.insert(
            *entry,
            frame_instructions(prg, decoded, dispatchers, *entry),
        );
    }
    let clobbers = clobber_sets(decoded, dispatchers, &frames);

    // Seeds: every decoder root, plus any instruction with neither a
    // predecessor edge nor a call site. A plain JSR target is NOT seeded - its
    // entry state is built from its call sites, which is the whole point.
    let mut seeds: BTreeSet<u16> = decoded.roots.clone();
    for pc in decoded.insns.keys() {
        let has_pred = decoded.predecessors.get(pc).is_some_and(|p| !p.is_empty());
        let has_caller = decoded.callers.get(pc).is_some_and(|c| !c.is_empty());
        if !has_pred && !has_caller {
            seeds.insert(*pc);
        }
    }

    let mut summaries: Summaries = BTreeMap::new();
    let mut entry: BTreeMap<u16, Regs> = BTreeMap::new();

    // Outer loop: summaries grow monotonically, so re-running the flow analysis
    // with larger summaries can only widen results, and it terminates.
    for _ in 0..32 {
        entry = flow_round(
            prg,
            decoded,
            dispatchers,
            mem,
            &seeds,
            &summaries,
            overrides,
        );

        // Rebuild the summaries from the states just computed.
        let mut next: Summaries = BTreeMap::new();
        for (routine, body) in &frames {
            let clobber = clobbers.get(routine).copied().unwrap_or([true; 3]);
            let mut exits = bottom_regs();
            let mut any_exit = false;
            for pc in body {
                let insn = decoded.insns[pc];
                if matches!(insn.mnemonic, "RTS" | "RTI") {
                    let state = entry.get(pc).cloned().unwrap_or_else(top_regs);
                    exits = join_regs(&exits, &state);
                    any_exit = true;
                }
            }
            let effect = std::array::from_fn(|r| {
                if !clobber[r] {
                    RegEffect::Preserved
                } else if any_exit {
                    RegEffect::Set(exits[r].clone())
                } else {
                    // No modelled exit (the routine only transfers away);
                    // claim nothing about what a caller sees.
                    RegEffect::Set(AbVal::Top)
                }
            });
            next.insert(*routine, effect);
        }
        if next == summaries {
            break;
        }
        summaries = next;
    }
    (entry, summaries)
}

/// Control for [`analyse_registers_interprocedural`]: every site's
/// interprocedural value set must be contained in the intraprocedural one.
///
/// A refinement can only shrink a value set. Any site that widens is a defect in
/// the interprocedural pass, so this returns those sites rather than trusting
/// the claim.
#[must_use]
pub fn interprocedural_is_tighter(
    intra: &BTreeMap<u16, Regs>,
    inter: &BTreeMap<u16, Regs>,
) -> Vec<(u16, usize)> {
    let mut widened = Vec::new();
    for (pc, after) in inter {
        let Some(before) = intra.get(pc) else {
            continue;
        };
        for r in 0..3 {
            if before[r].join(&after[r]) != before[r] {
                widened.push((*pc, r));
            }
        }
    }
    widened
}

/// Joint register/memory fixpoint.
///
/// Registers depend on memory (RAM loads) and memory depends on the registers
/// stored into it, so the two are iterated to a joint least fixpoint. Memory is
/// flow-insensitive: `mem[cell]` over-approximates the value set the reachable
/// program ever stores into that cell.
///
/// ASSUMPTION, documented and true for SMB1: RAM is zero-initialised at boot by
/// `InitializeMemory` before any read, so a cell's value set is exactly what
/// code writes, and a cell never written by decoded code reads as `Top`.
///
/// `dispatchers` selects the register pass: `Some` runs the interprocedural one
/// (and needs the dispatcher set to follow tail transfers), `None` the
/// intraprocedural one.
///
/// Returns the register states, the memory map, and the number of rounds the
/// fixpoint took - callers report the round count, so it is part of the result
/// rather than an internal detail.
#[must_use]
pub fn analyse_joint(
    prg: &PrgImage<'_>,
    decoded: &Decoded,
    dispatchers: Option<&BTreeSet<u16>>,
) -> (BTreeMap<u16, Regs>, BTreeMap<u16, AbVal>, u32) {
    let run = |mem: Option<&BTreeMap<u16, AbVal>>| -> BTreeMap<u16, Regs> {
        match dispatchers {
            Some(set) => analyse_registers_interprocedural(prg, decoded, set, mem).0,
            None => analyse_registers(prg, decoded, mem),
        }
    };
    let mut mem: BTreeMap<u16, AbVal> = BTreeMap::new();
    let mut regs_map = run(None);
    let mut rounds = 0u32;
    loop {
        rounds += 1;
        let mut new_mem: BTreeMap<u16, AbVal> = BTreeMap::new();
        let join_into = |cell: u16, v: &AbVal, m: &mut BTreeMap<u16, AbVal>| {
            let e = m.entry(cell).or_insert(AbVal::Bottom);
            *e = e.join(v);
        };
        for (pc, insn) in &decoded.insns {
            if !is_memory_store(*insn) {
                continue;
            }
            let regs = regs_map.get(pc).cloned().unwrap_or_else(top_regs);
            let value = stored_value(prg, *insn, &regs, Some(&mem));
            if let Some(addrs) = store_reach(*insn, &regs) {
                for a in addrs {
                    if let Some(alias) = ram_alias(a) {
                        join_into(alias, &value, &mut new_mem);
                    }
                }
            } else {
                {
                    // Indirect store. Treating it as "any RAM cell" makes every
                    // cell Top and destroys the whole map, so instead derive the
                    // pages it can reach from the current estimate of its
                    // pointer's HIGH byte. The fixpoint grows from Bottom, so
                    // the pointer estimate only widens and this stays sound; a
                    // high byte the pass cannot bound still falls back to all
                    // RAM.
                    //
                    // Page granularity, not byte: the low byte plus Y can carry
                    // into the next page, so a reachable high byte `h` admits
                    // `h*256 ..= h*256 + 511`.
                    let hi_cell = (insn.operand.wrapping_add(1)) & 0x00FF;
                    let pages = mem.get(&hi_cell).filter(|v| !v.is_unbounded());
                    match pages {
                        Some(p) => {
                            for h in p.offsets() {
                                let base = h << 8;
                                for off in 0u16..512 {
                                    if let Some(alias) = ram_alias(base.wrapping_add(off)) {
                                        join_into(alias, &value, &mut new_mem);
                                    }
                                }
                            }
                        }
                        None => {
                            for alias in 0u16..0x0800 {
                                join_into(alias, &value, &mut new_mem);
                            }
                        }
                    }
                }
            }
        }
        if new_mem == mem {
            break;
        }
        mem = new_mem;
        regs_map = run(Some(&mem));
        if rounds > 24 {
            break; // finite lattice guarantees convergence; guard anyway
        }
    }
    (regs_map, mem, rounds)
}

/// Why a conditioned query is not available at a site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefsUnknown {
    /// A path back from the site reaches a decoder root, so the register's
    /// value there comes from an entry this pass does not model.
    ReachesRoot(u16),
    /// A `jsr` on the path clobbers the register, so the definition is inside a
    /// callee rather than at a single instruction that can be pinned.
    ClobberedByCall(u16),
}

/// Every instruction that defines `reg` and reaches `pc`, or why that set cannot
/// be determined.
///
/// Walks backwards over real edges: predecessor edges, and at a routine entry
/// the `jsr` sites that call it. Stepping back over a `jsr` whose summary does
/// not preserve `reg` means the definition is inside the callee, which is not a
/// pinnable program point, so that is reported rather than guessed. A path that
/// reaches a decoder root is likewise unknown, because which dispatch or vector
/// entered there is not modelled.
///
/// A site with exactly one reaching definition is the case that matters: there,
/// "`reg` equals k at this site" and "the definition produced k" are the same
/// statement, which is what makes pinning at the definition sound.
pub fn reaching_defs(
    decoded: &Decoded,
    summaries: &Summaries,
    pc: u16,
    reg: usize,
) -> Result<BTreeSet<u16>, DefsUnknown> {
    let mut defs = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut work = vec![pc];
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        // A decoder root is a way in that is not a predecessor edge, so the
        // register's value there is unmodelled. This has to include the query
        // site itself: a store that is a dispatch target can be entered
        // directly, with the index coming from whatever dispatched to it.
        if decoded.roots.contains(&cur) {
            return Err(DefsUnknown::ReachesRoot(cur));
        }
        let mut incoming: Vec<u16> = decoded
            .predecessors
            .get(&cur)
            .map(|p| p.iter().copied().collect())
            .unwrap_or_default();
        if let Some(callers) = decoded.callers.get(&cur) {
            incoming.extend(callers.iter().copied());
        }
        if incoming.is_empty() && cur != pc {
            return Err(DefsUnknown::ReachesRoot(cur));
        }
        for prev in incoming {
            let Some(insn) = decoded.insns.get(&prev).copied() else {
                continue;
            };
            // Stepping back over a call's RETURN edge (the fall-through after
            // the jsr): if the callee may write the register, the definition is
            // inside it. Identify that edge by its address rather than by the
            // callee, so a `jsr` whose target happens to be its own fall-through
            // is still treated as a return.
            if insn.mnemonic == "JSR" && cur == prev.wrapping_add(3) {
                let clobbers = decoded.calls.get(&prev).is_none_or(|callee| {
                    summaries
                        .get(callee)
                        .is_none_or(|e| e[reg] != RegEffect::Preserved)
                });
                if clobbers {
                    return Err(DefsUnknown::ClobberedByCall(prev));
                }
            }
            if written_reg(insn) == Some(reg) {
                defs.insert(prev);
            } else {
                work.push(prev);
            }
        }
    }
    Ok(defs)
}

/// Can `insn` at `pc` actually store to `cell` - index included?
///
/// Returns `(reaches, index_was_unbounded)`. The second flag matters: an
/// unbounded index means the fixpoint could not resolve the register, so the
/// store is NOT EXCLUDED rather than shown to reach, and a caller that discards
/// the flag will report an analysis limit as a capability.
///
/// This lives here because it is easy to get wrong by hand. `sta $46,x` cannot
/// reach `$0746`: a zero-page distance must be checked for its page before it
/// is masked to eight bits. And `sta $020F,y` cannot reach `$0016`: an
/// absolute-indexed store spans `base..base+255` with NO wrap, so the distance
/// must be checked before it is truncated, not after.
///
/// The two addressing families differ and that difference is the whole point:
/// zero-page indexed wraps inside page zero, absolute indexed does not wrap at
/// all.
#[must_use]
// `delta` is checked to be <= 255 on the only path that truncates it, so the
// cast cannot lose information; the guard is the point of the function.
#[allow(clippy::cast_possible_truncation)]
pub fn store_reaches(regs: &BTreeMap<u16, Regs>, pc: u16, insn: Insn, cell: u16) -> (bool, bool) {
    let (need, reg) = match insn.mode {
        Mode::Zp | Mode::Abs => return (insn.operand == cell, false),
        Mode::ZpX | Mode::ZpY => {
            // Wraps inside page zero, so a cell above $00FF is unreachable and
            // the eight-bit distance is the right one.
            if cell > 0x00FF {
                return (false, false);
            }
            (
                (cell.wrapping_sub(insn.operand) & 0x00FF) as u8,
                if insn.mode == Mode::ZpY { 2 } else { 1 },
            )
        }
        Mode::AbX | Mode::AbY => {
            // Spans base..base+255 with no wrap: check the distance BEFORE
            // truncating it, or every cell sharing a low byte looks reachable.
            let delta = cell.wrapping_sub(insn.operand);
            if delta > 255 {
                return (false, false);
            }
            (delta as u8, if insn.mode == Mode::AbY { 2 } else { 1 })
        }
        _ => return (false, false),
    };
    match regs.get(&pc).map(|r| r[reg].clone()) {
        Some(AbVal::Top) | None => (true, true),
        Some(AbVal::Set(s)) => (s.contains(&need), false),
        Some(AbVal::Range(lo, hi)) => ((lo..=hi).contains(&need), false),
        Some(AbVal::Bottom) => (false, false),
    }
}
