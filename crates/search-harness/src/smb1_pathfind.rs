//! Crude, fast whole-game SMB1 path search.
//!
//! This is a rolling-horizon beam search. It boots the cartridge, presses
//! Start, and then repeatedly plans a short burst of held inputs, commits part
//! of the best plan, and re-plans from there — steering by the pipe-aware
//! horizontal goal distance in [`crate::smb1_route`] rather than by raw player
//! X, so a branch heading into 8-4's second pipe is scored as gaining ground
//! and a branch that walks past it is scored as losing it.
//!
//! The point of this module is to produce *a* complete path quickly, not a
//! good one. Nothing here is optimised for frames: the committed route is
//! whatever the horizon happened to like. What it does guarantee is that the
//! route is real — every frame is simulated on this repository's own core, and
//! every input is legal on a physical NES controller, so the emitted replay
//! can be handed straight to `measure-smb1-run` for an independent verdict.
//!
//! # Boundaries
//!
//! * Inputs never contain Left+Right or Up+Down. The palette cannot express
//!   them and the emitted replay carries the physical-controller legality
//!   mode, so an impossible input is a load error, not a silent pass.
//! * The search is greedy across commit boundaries. Committed frames are
//!   revisited only by the death rollback and the stall retreat, so a level
//!   needing a setup earlier than either reaches will stall rather than be
//!   solved.
//! * A horizontal distance measures progress, not possibility. SMB1 has
//!   full-height barriers with a pocket in front of them, and following this
//!   gradient downhill walks into one and stays: every move out is a move
//!   backwards, and backwards is what the objective is built to refuse. The
//!   stall retreat exists for this and does not always reach far enough.
//! * Deaths are scored as very bad but are not fatal to the run: SMB1 restarts
//!   the area, and the search simply keeps going from wherever it lands.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use nes_core::{ControllerButton, FrameInput, NesMachine, RamInitMode};
use serde::Serialize;

use crate::frame_driver::{run_frame_with_phase_unobserved, FrameDriverConfig};
use crate::parallel;
use crate::smb1::{
    Smb1FrameState, AREA_NUMBER, GAME_ENGINE_SUBROUTINE, GAME_OVER_MODE, NUMBER_OF_LIVES,
    OPER_MODE, OPER_MODE_TASK, PLAYER_PAGE, PLAYER_X, VICTORY_MODE, WORLD_NUMBER,
};
use crate::smb1_route::{loaded_area_key, Smb1AreaContext, Smb1RouteMap};
use crate::HarnessError;

/// Stable schema identifier for pathfinder reports.
pub const SMB1_PATHFIND_SCHEMA: &str = "nes-smb1-pathfind-run";
/// Current schema revision for [`Smb1PathfindReport`].
pub const SMB1_PATHFIND_SCHEMA_VERSION: u32 = 1;

/// SMB1 operation mode for the attract/title screen.
const TITLE_MODE: u8 = 0;
/// SMB1 operation mode for the running game.
const GAME_MODE: u8 = 1;
/// SMB1 operation task for the active level engine.
const LEVEL_ENGINE_TASK: u8 = 3;
/// SMB1 game-engine routine selector for the death animation.
const DYING_SUBROUTINE: u8 = 11;
/// Frames the boot sequence may spend reaching the level engine.
const BOOT_FRAME_LIMIT: usize = 600;
/// Frames the responsiveness probe holds Right for.
const PLAYER_PROBE_FRAMES: usize = 24;
/// Frames the continue sequence may spend getting back into the level engine.
const CONTINUE_FRAME_LIMIT: usize = 900;
/// Committed bursts retained as rollback points.
///
/// A machine is about twenty-five kilobytes, so five hundred of them is under
/// thirteen megabytes — nothing against what a run costs. Depth is what makes
/// the difference: a hazard that cannot be solved from where it was met is
/// usually solvable from further back, with a longer run-up and different
/// timing, and a shallow history runs out and has to take the death instead.
const MAX_CHECKPOINTS: usize = 512;
/// How much further back each successive retreat goes, in committed frames,
/// when the linear schedule is selected.
///
/// The argument for stepping back a fixed distance is that checkpoints are not
/// a unit of distance — how much ground one covers depends on the commit
/// length in force when it was taken — and that doubling skips: the run-up
/// that clears a hazard is usually a little further back than the last
/// attempt, so 1, 2, 4, 8 tries two short approaches and then leaps past every
/// useful one. That argument is wrong, and measurably so. On the same
/// deterministic run from power-on, capped at six thousand committed frames:
///
/// | schedule | outcome  | committed | simulated  | per committed | areas |
/// |----------|----------|-----------|------------|---------------|-------|
/// | doubling | hit cap  |     6,000 |  6,175,692 |         1,029 |     4 |
/// | 30       | stalled  |     1,125 |  9,315,501 |         8,280 |     1 |
/// | 120      | stalled  |     4,825 | 13,927,697 |         2,886 |     3 |
/// | 480      | stalled  |     1,169 |  4,053,629 |         3,467 |     1 |
///
/// Doubling is the only schedule that did not stall, and it cost eight times
/// less per committed frame than thirty. Every linear value lost, so this is
/// the shape being wrong rather than the constant being badly chosen: a
/// hazard that defeats every opening usually needs a retreat measured in
/// courses, not in run-ups, and a schedule that walks there spends its whole
/// budget on the approaches in between.
pub const REWIND_BACKOFF_FRAMES: usize = 30;
/// Most checkpoints one retreat may drop, when growing by doubling.
const MAX_REWIND_DEPTH: usize = 64;
/// `Player_Y_HighPos` at or above which the player has left the level below.
const BELOW_LEVEL_PAGE: u8 = 2;
/// `Player_X_Speed` at a full run, used to normalise the speed tie-break.
const SMB1_MAX_RUN_SPEED: i8 = 0x28;
/// Rounds spent ignoring the goal once a position is declared stalled.
///
/// Six freed the ledge in 1-2 that nothing else could; the pocket further on
/// wants more room than that, and the rounds are only spent where the search
/// had already stopped making progress.
const ESCAPE_ROUNDS: usize = 12;
/// Displacement, in the escape objective's own units, treated as fully away.
const ESCAPE_REWARD_CEILING: u32 = 8_192;
/// Share of the beam any single opening action may occupy.
///
/// Sorting by score alone lets one opening action own the whole frontier, and
/// at a hazard that action is usually the one that walks into it. Reserving
/// room for the alternatives is what keeps the escape in the beam long enough
/// to pay off.
const BEAM_SHARE_PER_OPENING: usize = 3;

/// Retries a single area gets before the run gives up on it.
///
/// An *area*, not a course: SMB1 shares area data between courses and 1-2
/// alone is three of them — the intro, the underground, and the shared ending
/// course it exits into. The route map's context is the unit the search
/// actually works in, each is a distinct stretch of ground with its own
/// hazards, and the rollback history is anchored at its entry, so that is what
/// a budget and a retreat are measured against.
///
/// A retry drops the route back inside the area it is stuck in and searches
/// forward again under a different seed, each retry dropping back twice as far
/// as the last until it reaches the first position the route held inside the
/// area.
/// Zero restores the previous behaviour, where exhausting the recovery
/// machinery ended the run.
pub const RETRY_ATTEMPTS: usize = 8;
/// Committed frames the first stall retreat drops back, doubling thereafter.
///
/// An area is one to two thousand committed frames, so this reaches the start
/// of one within three or four retries and every retry after that is a whole
/// re-run of it under a new seed. Retreating a run-up is deliberately not what
/// this does: a hazard that has defeated every opening at every checkpoint the
/// rollback machinery holds has already refused the run-ups.
const STALL_RETREAT_FRAMES: usize = 512;
/// Pixels of score jitter a retry may add, per retry.
///
/// The objective is remaining pixels scaled by 1,024 and every tie-break is
/// smaller than that scale, so a jitter of a few pixels reorders the branches
/// that were within a pixel of each other and leaves a real difference alone.
/// It grows with the attempt number because an attempt that failed at one
/// spread has already shown that spread is not enough.
pub const ATTEMPT_JITTER_PX: u32 = 2;
/// Most jitter any attempt may add, in pixels.
const MAX_ATTEMPT_JITTER_PX: u32 = 16;
/// Frames each leaf of a plan is run forward to find out whether its position
/// still has a future.
///
/// Forty-eight is long enough for the answer to differ between a position that
/// is boxed in and one that is not — the player covers about a hundred pixels
/// of open ground in it — and short enough that probing each retained leaf at
/// one depth, under two policies, costs 8.1% across the gate suite.
///
/// Measured on 2-1's pipes, which nothing else had moved: the scenario goes
/// from FAIL at 1,768 committed frames to PASS at 2,648, and gets *cheaper*,
/// 2,709 simulated frames per committed frame down to 2,091, because the
/// rounds it stops spending are the ones it was spending stuck in a pocket.
pub const VIABILITY_PROBE_FRAMES: usize = 48;

/// Consecutive rounds outside the level engine that are not held against the
/// route before the stall counter starts advancing again.
///
/// The end of a course is a sequence the player cannot influence — the walk to
/// the axe or the flagpole, the fanfare, the message — and the goal distance
/// is constant across all of it. Every round of it therefore looks exactly
/// like a stall, and about a dozen of them are enough to trip a limit of
/// twelve, which is how a run threw away a castle it had just finished.
///
/// The allowance is generous enough to cover that sequence several times over
/// and still bounded, so a screen the run genuinely cannot leave ends the run
/// rather than spinning to its deadline.
const WAITING_ROUNDS_ALLOWED: usize = 64;

/// Odd 64-bit constant used to derive an attempt's seed and to mix a
/// fingerprint into it. Any odd constant with well-spread bits will do; this
/// is the usual golden-ratio one.
const SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// One planned action: a controller mask held for a whole number of steps.
///
/// The hold length belongs to the action, not to the search, and that is the
/// difference between a bot that can jump and one that cannot. A jump built
/// out of eight separate four-frame decisions is eight chances for the beam to
/// drop it, and it takes them: being airborne gains no ground, so a branch
/// still holding A on its fourth step scores no better than one that let go
/// and started walking again, and the walker wins the slot. Measured in 1-2,
/// that ceiling is a 47-pixel hop against a pipe that needs about eighty. Made
/// one action, the whole jump is a single branch that is judged only after it
/// lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1Action {
    /// Controller 1 mask, always legal on a physical pad.
    pub buttons: u8,
    /// How many [`Smb1PathfindConfig::hold_frames`] steps the mask is held for.
    pub steps: usize,
}

impl Smb1Action {
    /// Construct one action.
    #[must_use]
    pub const fn new(buttons: u8, steps: usize) -> Self {
        Self { buttons, steps }
    }

    /// Frames this action latches its mask for under one configuration.
    #[must_use]
    pub const fn frames(self, hold_frames: usize) -> usize {
        let steps = if self.steps == 0 { 1 } else { self.steps };
        let hold = if hold_frames == 0 { 1 } else { hold_frames };
        steps * hold
    }
}

/// Tuning for one pathfinder run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Smb1PathfindConfig {
    /// Actions the search may choose between, in preference order.
    pub palette: Vec<Smb1Action>,
    /// Frames in one action step.
    pub hold_frames: usize,
    /// Actions planned ahead before anything is committed.
    pub horizon: usize,
    /// Action steps committed from the front of the best plan.
    pub commit: usize,
    /// Deduplicated states retained per planning depth.
    pub beam_width: usize,
    /// Frame budget for the whole run, including the boot sequence.
    pub max_frames: usize,
    /// How many game overs the run may continue through.
    ///
    /// A game over costs the current course's progress but not the courses
    /// already behind it, so continuing is far cheaper than starting again.
    /// It is bounded so a course nothing can solve cannot loop forever.
    pub continue_budget: usize,
    /// How many fatal plans may be rolled back before deaths are accepted.
    ///
    /// Rolling back is what lets a short horizon survive a pit it could not
    /// see over, but every rollback costs a whole plan, so the budget has to
    /// be small enough that a hazard nothing can solve does not eat the run.
    /// Retreating through the full rollback history once costs roughly
    /// checkpoints times palette size; past that, re-aligning the commit
    /// length is the cheaper move and accepting the death is cheaper still.
    pub backtrack_budget: usize,
    /// CPU instruction safety bound for each frame.
    pub instruction_limit_per_frame: u64,
    /// Frame handoff phase used for every simulated frame.
    pub frame_driver: FrameDriverConfig,
    /// Frames a reference route spent in each area, keyed as the map prints
    /// it. Empty when no reference was supplied.
    pub reference_frames: BTreeMap<String, usize>,
    /// The reference's progress as `(frame, world-X pixels still to go)`,
    /// ascending in frame and descending in distance. Route-independent, so it
    /// stays meaningful when the two routes take different areas.
    pub reference_curve: Vec<(usize, u32)>,
    /// The reference's course profile per area, as `(frames since it entered
    /// that area, pixels it still had to the course end)`. Drawn behind our
    /// own line so the two can be compared where they overlap.
    pub reference_ghosts: BTreeMap<String, Vec<(usize, u32)>>,
    /// How much further back each successive retreat goes, in committed
    /// frames. Zero, the default, doubles the number of checkpoints dropped
    /// instead, which measures better than any linear value tried — see
    /// [`REWIND_BACKOFF_FRAMES`] for the numbers. The linear schedule is kept
    /// selectable so the comparison can be repeated on any build.
    pub rewind_backoff_frames: usize,
    /// World-X pixels a new best must beat the old one by to count as
    /// progress and reset the stall counter.
    ///
    /// Zero, the default, accepts any gain. The idea behind a margin was that
    /// a route pressed against an obstacle creeps a pixel a round and resets
    /// the stall counter with each one, so the escape machinery never fires.
    /// The creeping is real and visible in the samples; it is not what ends
    /// the run. Same deterministic start, capped at ten thousand committed
    /// frames:
    ///
    /// | epsilon | outcome | committed |  simulated | areas | stopped at    |
    /// |---------|---------|-----------|------------|-------|---------------|
    /// | 0       | stalled |     6,529 | 25,589,941 |     5 | 1-3, to-go 91,338 |
    /// | 8       | stalled |     6,561 | 21,745,213 |     5 | 1-3, to-go 91,338 |
    /// | 16      | stalled |     1,125 |  7,995,177 |     1 | 1-1           |
    /// | 32      | stalled |     1,125 |  7,995,177 |     1 | 1-1           |
    ///
    /// A margin of eight spends fifteen per cent fewer simulated frames and
    /// ends in exactly the same place, so it buys a little cost and no reach.
    /// Sixteen and above break 1-1 outright, where honest progress is
    /// sometimes only a few pixels in a round. The knob is kept because the
    /// table cost an hour to produce and the hypothesis is worth not testing
    /// twice.
    pub progress_epsilon_px: u32,
    /// Frames an airborne branch is carried forward to resolve it before
    /// scoring. Zero disables the resolution.
    ///
    /// A branch that walks off a ledge is not dead at the end of a horizon —
    /// SMB1 takes about twenty frames to admit the fall, and longer to lose
    /// the life — so it scores as alive and furthest right, which is exactly
    /// what the objective rewards. The existing penalty only fires once the
    /// player is already below the level, which a fall *between* two
    /// platforms does not reach inside the horizon. Letting an airborne
    /// branch fall for a few frames with the controller released separates
    /// the two cases the score otherwise conflates: over a platform it lands,
    /// over a pit it leaves the level and takes the penalty it had earned all
    /// along.
    ///
    /// Sixty-four is where this stops being a tie-break and starts deciding
    /// runs. Same deterministic start, capped at ten thousand committed
    /// frames:
    ///
    /// | settle | outcome  | committed |  simulated | per committed | areas |
    /// |--------|----------|-----------|------------|---------------|-------|
    /// | 0      | stalled  |     6,529 | 25,589,941 |         3,919 |     5 |
    /// | 24     | stalled  |     4,117 |  9,761,077 |         2,371 |     3 |
    /// | 48     | stalled  |     7,241 | 13,177,665 |         1,820 |     5 |
    /// | 64     | hit cap  |    10,000 |  3,701,932 |           370 |     6 |
    /// | 96     | hit cap  |    10,000 | 13,719,376 |         1,372 |     6 |
    ///
    /// Those figures for a non-zero settle count planning only: the
    /// resolution frames were not tallied anywhere when they were taken.
    /// Re-measured with the accounting fixed, sixty-four costs 8,600,281
    /// frames for the same ten thousand committed — 860 each, of which 56%
    /// is resolution. Against the baseline's 3,919 that is 4.6x, not the
    /// 10.6x the planning-only number suggested.
    ///
    /// Below about forty frames the resolution is too short to reach the
    /// ground from a jump, so it condemns leaps along with stumbles and costs
    /// areas. At sixty-four the search stops thrashing at the 1-3 platform
    /// gap, which had been a hard ceiling, and runs out the frame budget in
    /// 1-4 instead of stalling — ten times fewer simulated frames per
    /// committed frame than resolving nothing.
    pub settle_frames: usize,
    /// Whether a branch keeps its last known goal distance while the area
    /// context is unmapped, rather than taking the ceiling.
    ///
    /// A transition is blind for about 164 frames against a 64-frame horizon,
    /// so under the ceiling every branch entering a pipe was pruned before the
    /// far side existed. Off restores that behaviour for comparison.
    pub carry_through_transitions: bool,
    /// Wall-clock seconds the search may spend before it gives up, or zero
    /// for no limit.
    ///
    /// A frame budget bounds the route, not the work: a search that thrashes
    /// commits nothing and so never reaches its frame budget at all. That is
    /// how a four-scenario suite meant to run in a couple of minutes ran for
    /// ten and had to be killed, which is the opposite of what a fast
    /// iteration loop is for. This bounds the experiment rather than the
    /// route.
    pub deadline_seconds: u64,
    /// Whether resolving an airborne branch stops as soon as it lands.
    ///
    /// Off by default, having been measured and rejected. The argument for it
    /// was that the verdict cannot change once the player is back on the
    /// ground, making the remaining frames pure waste — and that it would
    /// therefore leave every decision untouched. Both halves are wrong.
    /// Holding the input for the full length catches a branch that lands
    /// safely and *then* runs off a ledge twenty frames later; stopping at the
    /// landing never sees that death. The committed routes differ, in input
    /// bytes, which is how the claim was caught: the summaries matched and the
    /// files did not.
    ///
    /// Measured over the same 900 seconds of wall clock:
    ///
    /// | resolution | committed | simulated | per committed | to-go  |
    /// |------------|-----------|-----------|---------------|--------|
    /// | full       |     5,377 | 3,830,932 |           712 | 92,259 |
    /// | until land |     5,633 | 3,694,307 |           655 | 94,077 |
    ///
    /// Stopping early commits more frames and ends 1,818 pixels behind. The
    /// frames are cheaper and worth less, which is a false economy rather than
    /// a saving.
    pub settle_early_exit: bool,
    /// How many beam slots one opening action may reserve, as a divisor of the
    /// beam width. The reservation exists so a promising opening is not
    /// crowded out before it has been explored; it also lets a poor opening
    /// claim width by existing, which is what makes the palette
    /// non-decomposable.
    pub beam_share_per_opening: usize,
    /// Pixels of proven-safe ground the search will run across without
    /// planning, or zero to plan everywhere.
    ///
    /// Zero by default, having been measured and rejected.
    ///
    /// The saving is the whole plan: no beam, no expansions, no resolution —
    /// one emulated frame per committed frame instead of hundreds. It is only
    /// taken where the collision buffer proves unbroken floor and no enemy is
    /// in the window, and it looked like it could not trade anything away
    /// where those hold. Over 420 seconds of wall clock:
    ///
    /// | ahead | committed | per committed | areas |  to-go |
    /// |-------|-----------|---------------|-------|--------|
    /// |     0 |     5,289 |           311 |     3 | 92,259 |
    /// |    64 |     9,907 |           161 |     1 | 96,206 |
    /// |   128 |    10,011 |           154 |     1 | 97,918 |
    ///
    /// Cost halves and reach collapses: nearly twice the committed frames at
    /// half the price each, ending 5,659 pixels further back. Safe to cross is
    /// not the same as worth crossing at a run. The player arrives at whatever
    /// ends the safe stretch already at full speed with no plan for it, and
    /// the ground being solid says nothing about whether running across it was
    /// the right move — a pipe that had to be entered is solid ground to run
    /// over.
    ///
    /// Reported cost alone, this is a clean halving. It is kept selectable
    /// because the terrain test underneath it is sound and may serve a version
    /// that hands the run's end to the planner instead of committing it blind.
    pub free_run_px: u32,
    /// Pixels of proven-safe ground ahead that let a plan use a short horizon,
    /// or zero to plan at full depth everywhere.
    ///
    /// Depth is what a plan needs to see a maneuver through, and on open
    /// ground there is no maneuver: the horizon is spent proving that running
    /// forward stays fine. Halving the horizon globally was measured and is
    /// catastrophic — 289 committed frames against 5,289 — because eight
    /// actions cannot see through a jump. Halving it only where the collision
    /// buffer proves unbroken floor and no enemy is in the window keeps the
    /// depth exactly where the sweep showed it is needed.
    ///
    /// Zero by default, having been measured and rejected — the only change
    /// tried that is worse on cost as well as on reach. Over 420 seconds:
    ///
    /// | ahead | committed | per committed | areas |  to-go |
    /// |-------|-----------|---------------|-------|--------|
    /// |     0 |     5,233 |           300 |     3 | 92,319 |
    /// |    64 |       533 |         2,963 |     1 | 98,039 |
    /// |   128 |     1,693 |         1,017 |     1 | 96,143 |
    ///
    /// The mechanism is that a commit is capped by the length of the plan it
    /// comes from. A shallow plan yields fewer actions, so fewer frames are
    /// committed from it, so more plans are needed per committed frame — and
    /// planning cost is amortised over however much of the plan is used.
    ///
    /// An earlier version of this comment blamed [`accepts_cheap_plan`],
    /// claiming a shallow plan fails its bar and forces the ladder to escalate.
    /// That was invented rather than checked, and it is wrong: that bar is
    /// `effort.horizon * hold_frames`, so it scales with the horizon actually
    /// used and a shallow plan faces a proportionally shallower requirement.
    ///
    /// The terrain proof underneath is sound; what is wrong is the assumption
    /// that a shorter horizon costs less. It costs less per plan and more per
    /// committed frame, which is the only rate that matters.
    pub shallow_on_safe_px: u32,
    /// Pixels ahead to look for a gap when judging an approach, or zero to
    /// judge only on goal distance.
    pub gap_lookahead_px: u32,
    /// Pixels of proven-safe ground that let the search propose a run and
    /// check it, instead of searching for a plan. Zero, the default, always
    /// searches; the proposal was measured and rejected.
    ///
    /// | ahead | committed | per committed | areas | taken | refused |
    /// |-------|-----------|---------------|-------|-------|---------|
    /// |     0 |     5,377 |           332 |     3 |     - |       - |
    /// |    64 |     1,245 |         1,567 |     1 |     4 |       2 |
    /// |   128 |     4,261 |           442 |     3 |     4 |       9 |
    ///
    /// The counts are the finding. Proposals barely fire, because a safe
    /// runway needs unbroken floor and no enemy in the window and that is rare
    /// in 1-1 and 1-2 — so the cost is not the checking. Four accepted
    /// proposals derailed a whole run: they pass the bar and leave the player
    /// somewhere the search cannot recover from. The bar cannot be raised to
    /// exclude them without refusing all thirteen.
    pub propose_px: u32,
    /// Pixels ahead to look for a gap when setting a waypoint sub-goal, or
    /// zero to always measure against the end of the game.
    pub waypoint_px: u32,
    /// Whether the ladder's middle rung is skipped. Off by default.
    ///
    /// The rung is almost never the one that answers. Over a 420-second run
    /// plans are accepted 87 times at the cheap rung and 36 at the full rung,
    /// and once — once — at the middle. Every one of those 36 escalations
    /// still computed it on the way past, at about a quarter of a full plan
    /// each.
    ///
    /// | ladder | committed | per committed | rungs used  | areas |  to-go |
    /// |--------|-----------|---------------|-------------|-------|--------|
    /// | three  |     5,345 |           321 | 87, 1, 36   |     3 | 92,259 |
    /// | two    |     5,777 |           299 | 98, 36      |     4 | 91,703 |
    ///
    /// On that one run it is cheaper and further: 7% less per committed frame
    /// and a fourth area. It was shipped on that basis and the scenario suite
    /// reversed it. Over four scenarios rather than one trajectory:
    ///
    /// | scenario           | three rungs | two rungs |
    /// |--------------------|-------------|-----------|
    /// | 1-1 open ground    |         182 |       166 |
    /// | 1-1 obstacles      |         246 |       220 |
    /// | 1-2 underground    |         776 |       744 |
    /// | 1-2 into 1-3       |         589 |       847 |
    /// | total simulated    |   2,157,028 | 2,434,993 |
    ///
    /// Three scenarios prefer two rungs by a little and the hardest prefers
    /// three by a lot, netting 11% in favour of keeping the middle rung —
    /// which also finishes 1-2-into-1-3 inside its frame budget where two
    /// rungs runs out of clock. That scenario is the one most like the real
    /// task, getting through a course and into the next.
    ///
    /// So the middle rung earns its place exactly where the search is
    /// struggling, which is where the budget goes, and looks like waste
    /// everywhere else. The default is three rungs, and the reversal is the
    /// point: a default shipped on one run was wrong, and four scenarios in
    /// eight minutes said so.
    pub skip_middle_rung: bool,
    /// How much smaller the cheap rung's beam is than the full one.
    ///
    /// The cheap rung answers most plans and costs a fraction of a full one,
    /// so every refusal pays for the cheap attempt and the escalation both.
    /// That looked like a different question from the full beam's size, which
    /// is at its floor: a trade between the cost of the cheap attempt and how
    /// often it saves an expensive one. Measured, it is not:
    ///
    /// | cheap rung        | per committed | rungs   | areas |  to-go |
    /// |-------------------|---------------|---------|-------|--------|
    /// | beam/8, horizon/4 |           299 | 98, 36  |     4 | 91,703 |
    /// | beam/4, horizon/4 |           451 | 56, 34  |     3 | 93,950 |
    /// | beam/2, horizon/4 |           504 | 52, 34  |     3 | 93,950 |
    /// | beam/4, horizon/2 |           592 | 40, 28  |     2 | 95,132 |
    ///
    /// Quadrupling the cheap beam moves escalations from 36 to 34. They are
    /// not caused by the cheap rung being too small to find a good plan; they
    /// are caused by positions that genuinely need depth, and no amount of
    /// breadth substitutes for it. The bigger attempt buys almost nothing and
    /// is paid for everywhere. The divisors stay at 8 and 4.
    pub cheap_beam_divisor: usize,
    /// The same, for the cheap rung's horizon.
    pub cheap_horizon_divisor: usize,
    /// How many times a stalled area may be retried from further back before
    /// the run gives up on it.
    ///
    /// Exhausting the recovery machinery used to be the end of a run, and it
    /// is the outcome most runs reach: no round produces a new best distance,
    /// the escape objective is spent, the commit length is shortened until it
    /// reaches one, and the search stops. All of that recovery happens inside
    /// one trajectory, and the trajectory is deterministic, so a retreat
    /// re-plans from the same state and produces the same plan. Banning the
    /// opening action changes one move out of a handful; commit length is the
    /// only knob that perturbs the whole thing and it can be turned seven
    /// times.
    ///
    /// A retry drops the route back inside the area instead — twice as far
    /// each time, until it reaches the first position the route held inside
    /// the area — and searches forward again under a different seed. Zero
    /// restores the old behaviour exactly.
    ///
    /// The unit is the route map's area context, not the course. 1-2 is three
    /// areas, and each is a separate stretch of ground with its own hazards
    /// and its own rollback history, so each gets its own budget.
    pub retry_attempts: usize,
    /// Pixels of score jitter added per retry, or zero for none.
    ///
    /// The first pass at every area is seed zero and therefore bit-for-bit
    /// the search as it was; only a retry differs. That is deliberate: it
    /// bounds what this can cost on the ground the search already crosses to
    /// nothing at all.
    pub attempt_jitter_px: u32,
    /// Rounds without a new best distance before a position is called stalled.
    pub stall_rounds: usize,
    /// Frames each surviving leaf of a plan is run forward, holding `Run` and
    /// searching nothing, to find out whether its position still has a future.
    /// Zero disables the probe entirely and restores the search exactly.
    ///
    /// Every recovery this search has acts after it is already in the wrong
    /// place, and the goal distance cannot say a place is wrong — only how far
    /// along it is. So the route drops into 2-1's well between two pipes with
    /// the objective improving at every step, because the far side of the pipe
    /// really is nearer the end of the game than the ground before it, and by
    /// the time anything notices, the mistake is several decisions old.
    ///
    /// The probe asks the one question no term asks: run the simplest possible
    /// continuation of this position and see whether the distance improves. In
    /// the well it does not, because the player walks into the pipe and stops.
    /// Carrying right over the pipe it does. The ordering the search needs
    /// comes out of the emulator instead of being asserted, and none of it is
    /// specific to pipes or to 2-1.
    ///
    /// This is not the settle, which resolves an airborne branch to find out
    /// whether it is *dying*. This asks whether a branch that is perfectly safe
    /// is *going anywhere*.
    pub viability_probe_frames: usize,

    /// The longest back-off a run-up solver may take, in frames. Zero is off.
    ///
    /// When the route is pinned — standing still, not dying — the search stops
    /// searching and solves the one maneuver that gets past a wall: back off,
    /// turn, accelerate, jump. Every prefix of that loses ground, so a beam
    /// ranking leaves by remaining distance refuses it at its first frame, and
    /// the whole maneuver is longer than the horizon can see. It is enumerated
    /// and simulated to its end instead of being scored.
    ///
    /// **Zero here, [`RUN_UP_BACKOFF_FRAMES`] from the command line.** A
    /// default configuration is what every existing caller builds, so the
    /// solver does not arrive there by surprise; the two commands that search
    /// — `pathfind-smb1` and the scenario suite — enable it through the
    /// command line's own default, which is the configuration every
    /// measurement was taken with.
    ///
    /// Those measurements: across 32 area entrances spanning every world in
    /// the game, each run twice at an identical frame budget, 31 came out
    /// identical to the pixel and one was 47 pixels worse in a short window
    /// and identical when the window was widened. It *triggered* — recognised
    /// a pin and simulated candidates — in 6 of the 32 and *committed* a
    /// maneuver in exactly 1. At 1-3, whose stall carries 189 rollbacks, it
    /// stayed out entirely and the run was identical frame for frame — a
    /// stall with deaths is a hazard, and the rest of the ladder is for those.
    /// Against that, at 2-1's entrance the search without it exhausts its
    /// recovery ladder and ends inside the area, and with it crosses two more.
    pub run_up_backoff_frames: usize,

    /// Leading prefix frames that advance the PPU with the CPU held in reset.
    ///
    /// The startup contract a converted movie carries in its header. Zero for
    /// a route this search emitted, and zero restores the previous behaviour
    /// exactly.
    pub resume_startup_frames: usize,
}

impl Default for Smb1PathfindConfig {
    fn default() -> Self {
        Self {
            palette: default_palette(),
            hold_frames: 4,
            horizon: 16,
            commit: 8,
            beam_width: 32,
            max_frames: 120_000,
            continue_budget: 8,
            backtrack_budget: 400,
            instruction_limit_per_frame: 2_000_000,
            // Every verified SMB1 measurement in this harness latches input
            // after scanline 20; the exact-boundary default belongs to
            // generic callers and does not reproduce those runs.
            frame_driver: FrameDriverConfig::after_boundary(20, 0)
                .unwrap_or_else(|_| FrameDriverConfig::default()),
            reference_frames: BTreeMap::new(),
            reference_curve: Vec::new(),
            reference_ghosts: BTreeMap::new(),
            rewind_backoff_frames: 0,
            progress_epsilon_px: 0,
            settle_frames: 64,
            carry_through_transitions: true,
            deadline_seconds: 0,
            settle_early_exit: false,
            beam_share_per_opening: BEAM_SHARE_PER_OPENING,
            free_run_px: 0,
            shallow_on_safe_px: 0,
            gap_lookahead_px: 0,
            propose_px: 0,
            waypoint_px: 0,
            skip_middle_rung: false,
            cheap_beam_divisor: 8,
            cheap_horizon_divisor: 4,
            retry_attempts: RETRY_ATTEMPTS,
            attempt_jitter_px: ATTEMPT_JITTER_PX,
            stall_rounds: STALL_ROUNDS,
            viability_probe_frames: VIABILITY_PROBE_FRAMES,
            // Off, so building a default configuration cannot change what an
            // existing caller does. The commands that search turn it on
            // through the command line's own default.
            run_up_backoff_frames: 0,
            resume_startup_frames: 0,
        }
    }
}

/// The legal SMB1 action palette used by the pathfinder.
///
/// None of these can express Left+Right or Up+Down. Steering is one step so it
/// stays responsive; jumps come in three lengths so the search can choose how
/// high to go in a single decision, and the long one is long enough to clear
/// the tall pipe at the end of 1-2. Order is preference order, because it is
/// what breaks ties.
///
/// A held *wait* was tried here and refused. The argument was the one that
/// made jumps work: clearing a tall pipe with a piranha plant means standing
/// against it until the plant retracts, standing still gains no ground, and
/// assembled out of eight one-step choices it is eight chances for the beam to
/// drop it. Adding `Right` held for eight steps changed nothing at all — 80
/// committed frames in ten minutes at 2-1's pipes, the identical 80 the
/// palette without it commits. Whatever stops the search there, it is not that
/// it cannot express a wait, and the extra action costs a tenth of every plan
/// everywhere for it.
#[must_use]
pub fn default_palette() -> Vec<Smb1Action> {
    const RUN: u8 = ControllerButton::RIGHT | ControllerButton::B;
    const RUN_JUMP: u8 = ControllerButton::RIGHT | ControllerButton::B | ControllerButton::A;
    vec![
        Smb1Action::new(RUN, 1),
        Smb1Action::new(RUN_JUMP, 7),
        Smb1Action::new(RUN_JUMP, 4),
        Smb1Action::new(RUN_JUMP, 2),
        Smb1Action::new(ControllerButton::RIGHT, 1),
        Smb1Action::new(ControllerButton::A, 7),
        Smb1Action::new(0, 1),
        Smb1Action::new(ControllerButton::LEFT, 1),
        Smb1Action::new(ControllerButton::LEFT | ControllerButton::B, 3),
        Smb1Action::new(ControllerButton::DOWN, 2),
    ]
}

/// The palette with its least-committed actions removed.
///
/// Measured over a 420-second run, the ten actions divide sharply: running
/// and the long run-jump take 77% of committed decisions, and four actions
/// — down, left, right and idle — take under 2% between them. Planning costs
/// beam x palette x horizon, and the beam reserves slots per opening action,
/// so a rarely-chosen action is expanded and resolved at every depth of every
/// plan for the share it earns.
///
/// The rare actions are not unused, which is the whole question. Cutting them
/// trades expansion work against capability, and the two are not
/// interchangeable: left-with-run stays because backing up for a run-up is how
/// a route beats a hazard it cannot otherwise clear, and down stays because it
/// is the only way into a vertical pipe and 8-4 cannot be finished without
/// one. What goes is plain left, plain right and idle — three ways of not
/// running forward, on an objective that rewards running forward, together
/// taking under 1% of committed decisions.
///
/// Measured against the full palette over 420 seconds of wall clock, the
/// six-action version reached a fourth area on 14.5% more committed route for
/// 6.5% less simulation. This seven-action version keeps the pipe entry that
/// version dropped.
#[must_use]
pub fn lean_palette() -> Vec<Smb1Action> {
    const RUN: u8 = ControllerButton::RIGHT | ControllerButton::B;
    const RUN_JUMP: u8 = ControllerButton::RIGHT | ControllerButton::B | ControllerButton::A;
    vec![
        Smb1Action::new(RUN, 1),
        Smb1Action::new(RUN_JUMP, 7),
        Smb1Action::new(RUN_JUMP, 4),
        Smb1Action::new(RUN_JUMP, 2),
        Smb1Action::new(ControllerButton::A, 7),
        Smb1Action::new(ControllerButton::LEFT | ControllerButton::B, 3),
    ]
}

/// Why a pathfinder run stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1PathfindOutcome {
    /// The run is still going; only a live snapshot carries this.
    InProgress,
    /// The final-world victory transition was reached.
    FinalVictory,
    /// The frame budget ran out first.
    FrameBudgetExhausted,
    /// The wall-clock budget ran out. Distinct from the frame budget because
    /// it means the search was still working, not that it finished the route
    /// it was asked for.
    TimeBudgetExhausted,
    /// SMB1 entered game-over mode and did not come back.
    GameOver,
    /// The search stopped making progress toward the goal.
    Stalled,
    /// The boot sequence never reached the level engine.
    BootFailed,
}

impl Smb1PathfindOutcome {
    /// Stable report spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::FinalVictory => "final_victory",
            Self::FrameBudgetExhausted => "frame_budget_exhausted",
            Self::TimeBudgetExhausted => "time_budget_exhausted",
            Self::GameOver => "game_over",
            Self::Stalled => "stalled",
            Self::BootFailed => "boot_failed",
        }
    }
}

impl fmt::Display for Smb1PathfindOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How often a run reports where it is, in committed frames.
///
/// A whole-game search runs for a long time and, without this, says nothing
/// between one area and the next — which on a course it is struggling with can
/// be many minutes of silence.
pub const PROGRESS_INTERVAL_FRAMES: usize = 600;

/// One committed milestone along the route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1PathfindMilestone {
    /// Frame boundary at which the area context first became current.
    pub frame: usize,
    /// Area context entered.
    pub context: Smb1AreaContext,
    /// Pipe-aware remaining X to the 8-4 axe at that boundary.
    pub x_to_game_end: Option<u32>,
    /// Pipe-aware remaining X to the course's flagpole or axe.
    pub x_to_level_end: Option<u32>,
    /// Whether this is the first time the route entered this area context.
    pub first_entry: bool,
    /// Deaths left on the committed route so far.
    pub deaths: usize,
    /// Fatal plans rolled back so far.
    pub backtracks: usize,
}

/// One committed planning round, recorded so a run can be watched.
///
/// Sampling is per committed round, not per simulated frame, and every field
/// is something the round already computed. A run that simulates twenty
/// million frames commits about ten thousand, so this is a thousandth of a
/// thousandth of the work — the cost does not appear in the timings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1PathfindSample {
    /// Frame boundary at the end of the committed round.
    pub frame: usize,
    /// Area context the round ended in, when the map knows it.
    pub context: Option<Smb1AreaContext>,
    /// Player world-X at the end of the round.
    pub world_x: u32,
    /// Player screen-Y at the end of the round.
    pub player_y: u8,
    /// Remaining X to the course's flagpole or axe.
    pub x_to_level_end: Option<u32>,
    /// Remaining X to the 8-4 axe.
    pub x_to_game_end: Option<u32>,
    /// Whether the round was planned against the goal or against getting away.
    pub escaping: bool,
    /// Action steps the round was allowed to commit.
    pub commit: usize,
    /// Distinct states the final planning frontier held.
    pub frontier: usize,
    /// Lives remaining.
    pub lives: u8,
    /// Deaths left on the route so far.
    pub deaths: usize,
    /// Fatal plans rolled back so far.
    pub backtracks: usize,
    /// Game overs continued through so far.
    pub continues: usize,
}

/// A transition the cartridge's own tables do not describe.
///
/// SMB1 arms a pipe's destination from the enemy stream as the level scrolls,
/// so the same pipe entered at a different scroll position can land somewhere
/// the level designer never intended. That is the mechanism behind the FDS
/// minus world, and 4-2's shortcut into the warp room is the same thing used
/// deliberately.
///
/// The route map knows every legal exit of every area, with its destination,
/// because it decodes them from the ROM. So a context this route reached that
/// is not among the previous context's destinations was not reached the way
/// the cartridge describes, and that is worth stopping for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1UnexpectedTransition {
    /// Committed frame at which the new context was first held.
    pub frame: usize,
    /// The context left.
    pub from: Smb1AreaContext,
    /// The context arrived in, which `from` does not list as a destination.
    pub to: Smb1AreaContext,
    /// Destinations the map does list for `from`, for comparison.
    pub expected: Vec<Smb1AreaContext>,
    /// The whole route from power-on up to the transition. Skipped by
    /// serialisation; a replay belongs in a file the harness can load.
    #[serde(skip)]
    pub route: Vec<FrameInput>,
}

/// Frames the game is watched past a committed plan that ended in a death.
///
/// A death on the last committed frame has no later frame in the plan to be
/// seen on, and a transition can take longer to resolve than the plan had
/// left. Long enough to cover a level-end sequence, and bounded because this
/// runs on every death.
const DEATH_WARP_OBSERVE_FRAMES: usize = 240;

/// A death that left the game somewhere new.
///
/// SMB1 has real death-adjacent transitions — a death landing on the same
/// frame as a flagpole or a level end can leave the game advancing anyway, and
/// wrong-warp states are reached through that kind of overlap. This search
/// runs for hours and dies constantly, so it is well placed to produce one and
/// structurally certain to throw it away: every death is rolled back, the
/// opening that caused it is banned, and the place is remembered as a hazard
/// to steer away from afterwards.
///
/// So a death that advances `WorldNumber` or `AreaNumber` is recorded before
/// the rollback discards it. Recording only — the rollback still happens and
/// no decision changes — because the point is to notice, and a search that
/// started chasing these would be a different and unmeasured search.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1DeathWarp {
    /// Committed frame at which the life was lost.
    pub frame: usize,
    /// `(WorldNumber, AreaNumber)` at the frame the life was lost.
    pub from: (u8, u8),
    /// `(WorldNumber, AreaNumber)` reached afterwards — within the committed
    /// plan, or within the bounded stretch of held-nothing frames watched
    /// past it, because a transition can take longer to resolve than the plan
    /// had left. Those frames are part of the saved route, so the record
    /// replays either way.
    pub to: (u8, u8),
    /// Frames between losing the life and the game advancing.
    pub frames_after_death: usize,
    /// The whole route from power-on up to and including the advance.
    ///
    /// Without this the record is unreproducible and therefore worthless: the
    /// rollback that follows deletes these inputs from the run's own route, so
    /// nothing else in the process still holds them. Skipped by serialisation
    /// because a replay belongs in a file the harness can load.
    #[serde(skip)]
    pub route: Vec<FrameInput>,
}

/// Result of one pathfinder run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1PathfindReport {
    /// Stable schema identifier.
    pub schema: &'static str,
    /// Schema revision.
    pub schema_version: u32,
    /// Why the run stopped.
    pub outcome: Smb1PathfindOutcome,
    /// Frames in the emitted route, boot sequence included.
    pub frames: usize,
    /// Frames simulated across all planning, a direct cost measure.
    pub simulated_frames: usize,
    /// How many times each palette action appears in the committed route.
    ///
    /// The beam reserves slots per opening action, so an action that never
    /// survives into a committed plan is paid for at every depth of every
    /// plan and returns nothing. Planning cost is beam x palette x horizon,
    /// and the palette is the one factor of the three never measured.
    pub action_uses: Vec<usize>,
    /// Plans accepted at each rung of the effort ladder, cheapest first.
    pub rung_uses: Vec<usize>,
    /// Rounds whose plan came from terrain and survived checking, and rounds
    /// whose proposal was checked and refused. A refused proposal is pure
    /// overhead — its check is paid for and the search then plans anyway — so
    /// the split is what says whether the idea failed on quality or on waste.
    pub proposals_taken: usize,
    /// Rounds whose terrain proposal was checked and refused.
    pub proposals_refused: usize,
    /// The most areas the route ever held, and the deepest it ever reached.
    ///
    /// Separate from `milestones`, which describe the route as it stands. A
    /// run can reach world 2 and unwind back to 1-2; reporting only the high
    /// water mark says the search got further than its route did.
    pub explored_areas: usize,
    /// Deepest area context ever entered, held or not.
    pub deepest_context: Option<Smb1AreaContext>,
    /// Frames of `simulated_frames` spent on viability probes.
    ///
    /// Reported separately because the settle was once quoted at ten times its
    /// true benefit precisely because its frames were counted nowhere.
    pub probe_simulated_frames: usize,
    /// Frames of `simulated_frames` spent solving run-up maneuvers.
    pub run_up_simulated_frames: usize,
    /// Run-up maneuvers committed, which is how often the route was pinned
    /// against something and got past it.
    pub run_ups: usize,
    /// Frames of `simulated_frames` spent resolving airborne branches.
    ///
    /// Reported separately because it is the cost of one decision — whether a
    /// branch in the air is already doomed — and knowing its share is what
    /// says whether replacing that decision with something cheaper is worth
    /// doing at all.
    pub settle_simulated_frames: usize,
    /// Distinct area contexts the route entered, in order.
    pub milestones: Vec<Smb1PathfindMilestone>,
    /// Best pipe-aware distance to the 8-4 axe reached anywhere on the
    /// emitted route.
    ///
    /// Taken over the area boundaries *and* the position the route ends at.
    /// The boundaries alone are not the best the route reached: a run that
    /// entered 2-1 at 86,968 and stopped 1,345 pixels into it reported 86,968
    /// as its best against a final of 85,623 — a field named "best" that was
    /// worse than the one beside it, and, since the emitted route is now the
    /// furthest one held, wrong rather than merely oddly named.
    pub best_x_to_game_end: Option<u32>,
    /// Remaining distance at the final boundary.
    pub final_x_to_game_end: Option<u32>,
    /// Internal course identity at the final boundary.
    pub final_context: Option<Smb1AreaContext>,
    /// Transitions the cartridge's own tables do not describe.
    ///
    /// Expected to be empty. A pipe's destination is armed from the enemy
    /// stream as the level scrolls, so one entered at an unusual scroll
    /// position can land somewhere the designer never intended — the mechanism
    /// behind the FDS minus world.
    pub unexpected_transitions: Vec<Smb1UnexpectedTransition>,
    /// Deaths that left the game in a later area than they started in.
    ///
    /// Expected to be empty. It is recorded because a death-adjacent forward
    /// transition is a real SMB1 phenomenon and this search would otherwise
    /// discard one silently: every death is rolled back and the place is then
    /// avoided. A non-empty list is worth stopping for.
    pub death_warps: Vec<Smb1DeathWarp>,
    /// Number of death transitions left on the committed route.
    pub deaths: usize,
    /// Number of times a fatal plan was rolled back and re-planned.
    pub backtracks: usize,
    /// Number of game overs the run continued through.
    pub continues: usize,
    /// Stalled areas retried from further back under a new seed.
    ///
    /// Zero means every area the run reached was crossed, or failed, on the
    /// first pass; a large number means the run spent its clock retrying one
    /// place rather than getting further, which the areas alone do not say.
    pub retries: usize,
    /// One record per committed planning round, for watching the search.
    pub samples: Vec<Smb1PathfindSample>,
    /// Identifier for the run that produced this report.
    ///
    /// Two runs pointed at one film path overwrite each other, and the page
    /// then flips between two different routes with nothing to say why. This
    /// is stamped on the page so that is visible rather than baffling.
    /// Skipped by serialisation: it is not reproducible.
    #[serde(skip)]
    pub run_id: u64,
    /// Milliseconds of wall clock this run has taken so far.
    ///
    /// Skipped by serialisation. A report anyone compares against another has
    /// to be reproducible, and a timing is not; this exists so a live page can
    /// say how old what it is showing is.
    #[serde(skip)]
    pub elapsed_ms: u64,
    /// Milliseconds between the last two live snapshots. Also skipped.
    #[serde(skip)]
    pub snapshot_interval_ms: u64,
    /// Frames a reference route spent in each area, for the report to
    /// compare against. Skipped by serialisation: it is an input, not a
    /// result, and the file it came from is the durable record of it.
    #[serde(skip)]
    pub reference_frames: BTreeMap<String, usize>,
    /// The reference's progress as `(frame, distance still to go)`. Also an
    /// input, so also skipped.
    #[serde(skip)]
    pub reference_curve: Vec<(usize, u32)>,
    /// The reference's course profile per area. Also an input, so also
    /// skipped.
    #[serde(skip)]
    pub reference_ghosts: BTreeMap<String, Vec<(usize, u32)>>,
    /// The route committed so far, so a watcher can save it.
    ///
    /// Skipped by serialisation: the replay is its own artifact and belongs in
    /// a file the harness can load, not inlined in a report.
    #[serde(skip)]
    pub route: Vec<FrameInput>,
    /// The screen as it looked at the last snapshot, 256x240 RGB.
    ///
    /// Skipped by serialisation: it is a quarter of a megabyte of pixels and
    /// belongs in a picture, not in a report anyone has to read or diff.
    #[serde(skip)]
    pub screen: Option<Vec<u8>>,
    /// Boundary on how this report may be read.
    pub evidence_boundary: &'static str,
}

/// A completed pathfinder run and the inputs that produced it.
#[derive(Debug, Clone)]
pub struct Smb1PathfindRun {
    /// Machine state at the last committed frame.
    pub machine: NesMachine,
    /// One legal controller sample per frame of the route.
    pub inputs: Vec<FrameInput>,
    /// Machine-readable summary.
    pub report: Smb1PathfindReport,
}

/// What a plan is being scored for.
///
/// The goal distance is the right thing to steer by and it is flat wherever
/// no branch gains ground — a ledge across a gap with an enemy on the far
/// side, for instance, where standing still is safe and costs nothing. A
/// greedy descent has no reason to leave such a place, and the game does not
/// end there, so the search has to be given a bounded licence to stop caring
/// about the goal and simply get somewhere else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Objective {
    /// Minimise remaining distance to the 8-4 axe.
    Goal,
    /// Maximise displacement from a position the route is stuck at, while
    /// still refusing to die and still preferring the goal among ties.
    Escape { world_x: u32, player_y: u8 },
}

/// A node in the planning beam.
#[derive(Debug, Clone)]
struct PlanNode {
    /// Frames spent resolving this node's airborne state, if any. Counted so
    /// the resolution appears in the run's cost instead of hiding under it.
    settled: usize,
    /// The last goal distance this branch actually knew, carried through any
    /// stretch where the context is unmapped.
    carried: u64,
    machine: NesMachine,
    /// Palette indices, which are already in preference order, so comparing
    /// two plans lexicographically is comparing how preferred they are.
    actions: Vec<usize>,
    score: u64,
}

/// Something worth keeping, handed over the moment it is found.
///
/// The search is the only thing holding an anomaly's inputs — the rollback
/// that follows deletes them from its own route — and a run can be killed at
/// any time, as these runs have been. Waiting until the run ends to write them
/// means a crash loses the one thing that made the anomaly reproducible.
#[derive(Debug, Clone, Copy)]
pub enum Smb1Anomaly<'a> {
    /// A death that left the game in a later area than it started in.
    DeathWarp(&'a Smb1DeathWarp),
    /// A transition the cartridge's own tables do not describe.
    WrongWarp(&'a Smb1UnexpectedTransition),
}

/// Search for a complete route through SMB1 from a clean power-on.
///
/// # Errors
///
/// Returns an error when a frame exceeds its instruction budget, or when the
/// boot sequence cannot reach SMB1's level engine.
pub fn pathfind_smb1(
    machine: NesMachine,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    progress: impl FnMut(&Smb1PathfindMilestone),
) -> Result<Smb1PathfindRun, HarnessError> {
    pathfind_smb1_from(machine, &[], map, config, progress, |_| {}, |_, _| Ok(()))
}

/// Continue a route: replay `prefix` from a clean power-on, then search on.
///
/// A whole-game run is long, and a course the search struggles with is at the
/// end of everything it already solved. Resuming from an emitted route makes
/// that course reachable in seconds instead of minutes, and the result is
/// still one self-contained replay from power-on.
///
/// # Errors
///
/// Same as [`pathfind_smb1`], plus any frame of the prefix exceeding its
/// instruction budget.
pub fn pathfind_smb1_from(
    mut machine: NesMachine,
    prefix: &[FrameInput],
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    mut progress: impl FnMut(&Smb1PathfindMilestone),
    mut watch: impl FnMut(&Smb1PathfindReport),
    keep: impl FnMut(u64, Smb1Anomaly<'_>) -> Result<(), HarnessError>,
) -> Result<Smb1PathfindRun, HarnessError> {
    // Start from the same pristine power-on the emitted replay declares, so
    // replaying the route reproduces this run byte for byte.
    machine.reset_pristine_with_ram_init(RamInitMode::Zero);
    let mut inputs = Vec::new();
    let mut simulated_frames = 0_usize;
    let booted = start_route(&mut machine, prefix, config, &mut inputs)?;
    simulated_frames += inputs.len();
    if !booted {
        return Ok(boot_failed(machine, inputs, simulated_frames, map, config));
    }

    let start = Checkpoint {
        machine: machine.clone(),
        inputs_len: inputs.len(),
        lives: machine.peek_cpu(NUMBER_OF_LIVES),
        banned: BTreeSet::new(),
    };
    // The retreat's floor exists from the first round, before any area has
    // been entered and recorded, so an opening area where every forward plan
    // is fatal still has somewhere to retreat to.
    let history = vec![start.clone()];

    let mut state = RunState {
        settle_simulated_frames: 0,
        probe_simulated_frames: 0,
        run_up_simulated_frames: 0,
        run_ups: 0,
        action_uses: vec![0; config.palette.len()],
        rung_uses: vec![0; 3],
        proposals_taken: 0,
        proposals_refused: 0,
        explored_areas: 0,
        deepest_context: None,
        machine,
        inputs,
        simulated_frames,
        milestones: Vec::new(),
        seen_contexts: BTreeSet::new(),
        deaths: 0,
        backtracks: 0,
        best: u32::MAX,
        stalled_rounds: 0,
        next_heartbeat: 0,
        commit: config.commit.max(1),
        continues: 0,
        current_context: None,
        rewind_frames: config.rewind_backoff_frames.max(1),
        rewind_depth: 1,
        hazards: HazardMemory::new(),
        death_warps: Vec::new(),
        unexpected_transitions: Vec::new(),
        seen_transitions: BTreeSet::new(),
        seen_death_warps: BTreeSet::new(),
        samples: Vec::new(),
        // Truncation is the point: the low bits of the start millisecond make
        // a short identifier that differs between two runs started seconds
        // apart, which is all this has to do.
        run_id: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| u64::try_from(since.as_millis()).unwrap_or(0))
            & 0xff_ffff,
        started: std::time::Instant::now(),
        last_snapshot: std::time::Instant::now(),
        snapshot_interval_ms: 0,
        escape_rounds: 0,
        escape_from: None,
        escaped_here: false,
        history,
        area_entry: start,
        waiting_rounds: 0,
        retries_here: 0,
        retries: 0,
        area_backtracks: 0,
        seed: 0,
        jitter_px: 0,
        best_route: None,
        emitted_best_distance: None,
    };
    record_first_milestone(&mut state, map, &mut progress);
    // Publish before searching, so a view opened on this run shows this run
    // rather than the last one's final frame until the first plan lands.
    watch(&snapshot(&state, map, config));
    let outcome = run_rounds(&mut state, map, config, &mut progress, watch, keep)?;
    let mut finished = state;
    // Emit the best route the run measured, not merely the last one. They
    // differ whenever a retreat or a retry unwound ground, and the report's
    // reach numbers are high-water marks that the shorter route cannot back
    // up. Nothing here is a claim the search did better than it did: the route
    // that is emitted is the one whose areas and distance are reported, and
    // `measure-smb1-run` replays it frame for frame.
    adopt_best_route(&mut finished, map);
    let screen = capture_screen(&finished.machine, config);

    Ok(finish(
        finished.machine,
        finished.inputs,
        finished.simulated_frames,
        finished.milestones,
        finished.deaths,
        finished.backtracks,
        finished.continues,
        finished.retries,
        finished.death_warps.clone(),
        finished.unexpected_transitions.clone(),
        finished.emitted_best_distance,
        finished.samples,
        screen,
        outcome,
        map,
        config,
        finished.settle_simulated_frames,
        finished.probe_simulated_frames,
        finished.explored_areas,
        finished.deepest_context,
        finished.action_uses,
        (finished.proposals_taken, finished.proposals_refused),
        finished.rung_uses,
        (finished.run_ups, finished.run_up_simulated_frames),
    ))
}

/// A committed-route rollback point.
#[derive(Debug, Clone)]
struct Checkpoint {
    machine: NesMachine,
    inputs_len: usize,
    lives: u8,
    banned: BTreeSet<usize>,
}

/// One committed burst of held inputs and the state it produced.
#[derive(Debug, Clone)]
struct CommittedPlan {
    machine: NesMachine,
    inputs: Vec<FrameInput>,
}

/// Run the front of a plan and return the state and inputs it produced.
fn commit_plan(
    machine: &NesMachine,
    plan: &[usize],
    config: &Smb1PathfindConfig,
    commit: usize,
    frame_budget: usize,
) -> Result<CommittedPlan, HarnessError> {
    let mut machine = machine.clone();
    let mut inputs = Vec::new();
    // `commit` counts steps, not actions, because an action is no longer one
    // step: with a seven-step jump in the palette, committing eight actions
    // could latch two hundred frames with no chance to re-plan inside them.
    // Whole actions are still committed — a jump cut in half is not a jump —
    // but the burst stops as soon as the step budget is spent.
    let budget = commit.max(1);
    let mut spent = 0;
    for action in plan.iter().copied() {
        if spent >= budget {
            break;
        }
        let entry = config.palette[action];
        spent += entry.steps.max(1);
        let input = FrameInput::new(entry.buttons, 0);
        for _ in 0..entry.frames(config.hold_frames) {
            if inputs.len() >= frame_budget {
                return Ok(CommittedPlan { machine, inputs });
            }
            run_frame_with_phase_unobserved(
                &mut machine,
                input,
                config.instruction_limit_per_frame,
                config.frame_driver,
            )?;
            inputs.push(input);
        }
    }
    Ok(CommittedPlan { machine, inputs })
}

/// Everything one pathfinder run carries between planning rounds.
struct RunState {
    machine: NesMachine,
    inputs: Vec<FrameInput>,
    simulated_frames: usize,
    /// Frames of that spent resolving airborne branches.
    settle_simulated_frames: usize,
    /// Frames of that spent on viability probes.
    probe_simulated_frames: usize,
    /// Frames spent simulating run-up candidates, billed and reported apart.
    run_up_simulated_frames: usize,
    /// Maneuvers the run-up solver committed.
    run_ups: usize,
    /// How often each palette action has been committed.
    action_uses: Vec<usize>,
    /// Plans accepted at each rung of the effort ladder.
    ///
    /// The ladder starts at an eighth of the beam and a quarter of the
    /// horizon, so a plan accepted at the first rung costs about a
    /// sixteenth of one that escalates to the last. Where the cost actually
    /// goes therefore depends less on what a full plan costs than on how
    /// often the cheap one is refused.
    rung_uses: Vec<usize>,
    /// Rounds whose plan came from terrain and survived checking.
    proposals_taken: usize,
    /// Rounds whose terrain proposal was checked and refused.
    proposals_refused: usize,
    /// The most areas the route ever held at once, and the deepest area it
    /// ever entered. Kept apart from the milestones, which describe only the
    /// route as it currently stands.
    explored_areas: usize,
    deepest_context: Option<Smb1AreaContext>,
    milestones: Vec<Smb1PathfindMilestone>,
    seen_contexts: BTreeSet<Smb1AreaContext>,
    deaths: usize,
    backtracks: usize,
    best: u32,
    stalled_rounds: usize,
    next_heartbeat: usize,
    /// Actions committed per round right now. Rebuilding the history after a
    /// hazard exhausts it drops this by one, which is the point: the search is
    /// deterministic, so retrying from the same state with the same commit
    /// length replays the same failure. Committing a different number of
    /// actions re-aligns every plan boundary after it, and that is what turns
    /// an unsolvable hazard into a solvable one.
    commit: usize,
    /// Continues taken after a game over.
    continues: usize,
    /// Area the route is currently in, so a retreat cannot leave it.
    current_context: Option<Smb1AreaContext>,
    /// How far back the next retreat goes, in committed frames.
    rewind_frames: usize,
    /// How many checkpoints the next retreat drops, under the older schedule.
    rewind_depth: usize,
    /// Where the route has died, and how often.
    hazards: HazardMemory,
    /// Deaths that left the game in a later area than they started in.
    death_warps: Vec<Smb1DeathWarp>,
    /// Transitions the cartridge's own tables do not describe.
    unexpected_transitions: Vec<Smb1UnexpectedTransition>,
    /// Context pairs already recorded, so a retreat that re-enters an area
    /// does not write the same anomaly hundreds of times and bury a different
    /// one underneath it.
    seen_transitions: BTreeSet<(Smb1AreaContext, Smb1AreaContext)>,
    /// The same, for death warps.
    seen_death_warps: BTreeSet<((u8, u8), (u8, u8))>,
    /// One record per committed round.
    samples: Vec<Smb1PathfindSample>,
    /// Identifier for this run, so a shared film path shows a change.
    run_id: u64,
    /// When the run began, for reporting how old a live snapshot is.
    started: std::time::Instant,
    /// When the previous live snapshot was taken.
    last_snapshot: std::time::Instant,
    /// How long the previous gap between snapshots was.
    snapshot_interval_ms: u64,
    /// Rounds left to spend ignoring the goal and simply getting away.
    escape_rounds: usize,
    /// Position the current escape is measured from.
    escape_from: Option<(u32, u8)>,
    /// Whether this stalled position has already been given an escape.
    escaped_here: bool,
    history: Vec<Checkpoint>,
    /// The first position the route held inside the area it is now in, and
    /// the input length there. A retreat floors at exactly this.
    ///
    /// The *first position held*, not the entrance frame, and the difference
    /// is one committed round — up to `commit` steps, about thirty frames.
    /// Checkpoints are taken per round, and the round before this one ended in
    /// the previous area, so the nearest snapshot that is inside this area is
    /// this one. Retreating to the earlier snapshot would go behind the area,
    /// which is the one thing the floor exists to prevent. In practice the gap
    /// is small: a transition is unmapped for about 164 frames, so the first
    /// mapped checkpoint already sits near the start of playable ground.
    ///
    /// Not an `Option`. It was, and the entry was only ever assigned once a
    /// round had committed — so an opening area in which every forward plan is
    /// fatal, which is precisely the case the retries exist for, could exhaust
    /// every other recovery and then find no floor to retreat to. Seeding it
    /// from the position the run starts at removes the failure mode rather
    /// than testing for it.
    area_entry: Checkpoint,
    /// Consecutive rounds spent with the level engine not running.
    ///
    /// Those rounds are neither progress nor a stall: the search has no
    /// decision to make while the game is running an end-of-course sequence or
    /// loading an area, so there is nothing for a recovery to fix. They are
    /// counted only so the allowance can be bounded.
    waiting_rounds: usize,
    /// Retries already spent on the current area.
    retries_here: usize,
    /// Retries spent on any area, for the life of the run.
    retries: usize,
    /// Rollbacks spent in the current area, retries included.
    ///
    /// Separate from `backtracks`, which counts them for the life of the run
    /// and is what the report quotes. Budgeting the lifetime count starves
    /// later ground of a recovery the earlier ground used up: four hundred is
    /// generous for one hazard and nothing across a whole game.
    ///
    /// It is reset when the route enters a new area and at no other time.
    /// Resetting it on a retry as well would hand one area the whole budget
    /// nine times over at the default retry count, which is exactly what the
    /// bound exists to prevent.
    area_backtracks: usize,
    /// Seed for this attempt's tie-break jitter, zero on the first attempt.
    seed: u64,
    /// Pixels of jitter this attempt may add, zero on the first attempt.
    jitter_px: u32,
    /// The best route the run has measured. See `retain_best_route` for what
    /// "best" is allowed to mean, which is the contract this whole field
    /// exists to keep.
    ///
    /// A retreat truncates committed input, so the route a run finishes with
    /// can be shorter than the one it reached. The report already says how far
    /// the search got; without this the emitted replay does not back it up,
    /// and the replay is the claim.
    best_route: Option<BestRoute>,
    /// The best distance measured on the route the run actually emits.
    ///
    /// The report's `best_x_to_game_end` is otherwise taken over area
    /// boundaries and the ending position, and both miss this when the run
    /// ends inside a transition: the ending position has no distance at all
    /// then, and the boundaries never saw the ground gained inside the last
    /// area. Since the retained route is either the emitted route or a prefix
    /// of it, its distance was reached on the emitted route and belongs in the
    /// minimum.
    emitted_best_distance: Option<u32>,
}

/// The best route a run measured, kept whole so it can be emitted.
///
/// The route, the machine at the end of it and the milestones along it all
/// have to travel together: reporting one route's areas beside another route's
/// input bytes is exactly the mismatch this exists to remove.
struct BestRoute {
    inputs: Vec<FrameInput>,
    machine: NesMachine,
    milestones: Vec<Smb1PathfindMilestone>,
    /// Deaths left on this route, as the run counted them when it held it.
    deaths: usize,
    /// Pipe-aware distance to the 8-4 axe where this route ends.
    distance: u32,
}

/// Record where the run starts, and set the first heartbeat from it.
fn record_first_milestone(
    state: &mut RunState,
    map: &Smb1RouteMap,
    progress: &mut impl FnMut(&Smb1PathfindMilestone),
) {
    if let Some(milestone) = record_milestone(map, state, false, progress) {
        state.seen_contexts.insert(milestone.context);
        state.milestones.push(milestone);
    }
    state.next_heartbeat = state.inputs.len() + PROGRESS_INTERVAL_FRAMES;
}

/// Return the first terminal condition for the current round, in priority order.
fn terminal_round_outcome(
    state: &RunState,
    config: &Smb1PathfindConfig,
) -> Option<Smb1PathfindOutcome> {
    if is_victory(&state.machine) {
        return Some(Smb1PathfindOutcome::FinalVictory);
    }
    if config.deadline_seconds > 0 && state.started.elapsed().as_secs() >= config.deadline_seconds {
        return Some(Smb1PathfindOutcome::TimeBudgetExhausted);
    }
    (state.inputs.len() >= config.max_frames).then_some(Smb1PathfindOutcome::FrameBudgetExhausted)
}

/// Plan, commit and roll back until the run reaches an outcome.
fn run_rounds(
    state: &mut RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    progress: &mut impl FnMut(&Smb1PathfindMilestone),
    mut watch: impl FnMut(&Smb1PathfindReport),
    mut keep: impl FnMut(u64, Smb1Anomaly<'_>) -> Result<(), HarnessError>,
) -> Result<Smb1PathfindOutcome, HarnessError> {
    loop {
        if let Some(outcome) = terminal_round_outcome(state, config) {
            return Ok(outcome);
        }
        if try_free_run(state, map, config)? {
            continue;
        }
        // Rollbacks can retreat past every checkpoint the area holds. That is
        // the same exhaustion a stall is, reached by a different route, so it
        // climbs the same ladder in the same order: retreat and re-seed
        // first, re-align the commit length only when the retries are spent.
        // Ordered the other way — which is how this was written — a run with a
        // patient `--stall-rounds` can spend all seven re-alignments before
        // trying the retreat once, which is exactly the expensive behaviour
        // the ladder was reordered to remove.
        if state.history.is_empty() && !stall_retreat(state, config) && !rebuild_history(state) {
            return Ok(Smb1PathfindOutcome::Stalled);
        }
        if try_proposal_here(state, map, config, progress, &mut watch)? {
            continue;
        }
        let Some(checkpoint) = state.history.last() else {
            return Ok(Smb1PathfindOutcome::Stalled);
        };
        // Taken up front so the borrow of the history ends here: everything
        // after this point may record an anomaly, which needs the run mutably.
        let before_machine = checkpoint.machine.clone();
        let before_lives = checkpoint.lives;
        let before_inputs_len = checkpoint.inputs_len;
        let banned = checkpoint.banned.clone();

        let objective = match state.escape_from.filter(|_| state.escape_rounds > 0) {
            Some((world_x, player_y)) => Objective::Escape { world_x, player_y },
            None => Objective::Goal,
        };
        let mut cost = PlanCost::default();
        let planned = plan_with_escalating_effort(
            &before_machine,
            map,
            config,
            &PlanContext {
                banned: &banned,
                objective,
                hazards: &state.hazards,
                seed: state.seed,
                jitter_px: state.jitter_px,
            },
            &mut cost,
            &mut state.rung_uses,
        )?;
        state.simulated_frames += cost.simulated;
        state.settle_simulated_frames += cost.settle;
        state.probe_simulated_frames += cost.probe;
        let (plan, frontier) = (planned.actions, planned.frontier);
        let fatal_from = hazard_bucket(&state.machine);
        if plan.is_empty() {
            state.history.pop();
            continue;
        }
        let attempt = commit_plan(
            &before_machine,
            &plan,
            config,
            state.commit,
            config.max_frames.saturating_sub(before_inputs_len),
        )?;
        state.simulated_frames += attempt.inputs.len();
        let died = attempt.machine.peek_cpu(NUMBER_OF_LIVES) < before_lives
            || attempt.machine.peek_cpu(OPER_MODE) == GAME_OVER_MODE;
        note_anomalies(
            state,
            map,
            config,
            &before_machine,
            &attempt,
            died,
            &mut keep,
        )?;
        if died && state.area_backtracks < config.backtrack_budget {
            if roll_back_fatal_plan(state, map, config, plan[0], &mut watch, &mut keep)? {
                return Ok(Smb1PathfindOutcome::Stalled);
            }
            continue;
        }
        if died {
            state.deaths += 1;
            // Remember where the fatal plan began, not where the body landed:
            // the approach is what has to change next time.
            *state.hazards.entry(fatal_from).or_default() += 1;
            // The area restarts, so the best distance earned before the death
            // is behind a wall of ground that has to be walked again. Judging
            // the next rounds against it declares a stall while the route is
            // doing exactly what it should.
            state.best = u32::MAX;
        }
        note_action_uses(state, &plan);
        state.inputs.extend_from_slice(&attempt.inputs);
        state.machine = attempt.machine;
        record_round(state, map, config, objective, frontier, &mut watch);
        note_milestone(state, map, progress);
        retain_best_route(state, map);
        if state.machine.peek_cpu(OPER_MODE) == GAME_OVER_MODE {
            if !continue_after_game_over(state, config)? && !stall_retreat(state, config) {
                return Ok(Smb1PathfindOutcome::GameOver);
            }
            continue;
        }
        // The checkpoint is taken for every committed round, before anything
        // is decided about stalling.
        //
        // It used to be skipped when the round ended in a stall, on the stated
        // grounds that "both recoveries rewrite the history". One of them does
        // not: arming the escape objective leaves the history alone. So the
        // route advanced by a committed round while the newest checkpoint
        // stayed where it was, and the next round planned from that older
        // machine and appended its result to the longer route. The emitted
        // replay then described a game nobody had played — 10,509 frames that
        // ran 5,691 and died, from a run that reported no deaths and six
        // areas. The rule is simply that a committed round always gets its
        // checkpoint, and the recoveries that rewrite the history do so on
        // top of a consistent one.
        take_checkpoint(state, map, config);
        advance_round_state(state, map, config);
        if state.stalled_rounds >= config.stall_rounds.max(1)
            && !recover_from_stall(state, map, config, &mut keep)?
        {
            return Ok(Smb1PathfindOutcome::Stalled);
        }
    }
}

/// A death warp as the scan saw it: the frame of the death, the frame the
/// later area appeared on, and the two areas.
type DeathWarpSighting = (usize, usize, (u8, u8), (u8, u8));

/// A context change and the route that reproduces it, ending on the frame the
/// new context appeared.
type ContextChange = (usize, Smb1AreaContext, Smb1AreaContext, Vec<FrameInput>);

/// Record a death that left the game in a later area than it started in.
///
/// The rollback that follows is unchanged; this only notices. A search that
/// began chasing these would be a different and unmeasured search, and the
/// immediate need is that one is never discarded without a trace.
fn death_warps(observed: &[(bool, (u8, u8))]) -> Vec<DeathWarpSighting> {
    let mut sightings = Vec::new();
    let mut previous: Option<(u8, u8)> = None;
    let mut died_at: Option<((u8, u8), usize)> = None;
    for (index, (died_here, here)) in observed.iter().copied().enumerate() {
        if died_here {
            // The same-frame case first, and it is the important one: a death
            // landing on the same frame as a level end is the shape of SMB1's
            // known flagpole glitch. Comparing only against later frames would
            // miss precisely the case most worth catching, so the comparison
            // is against where the game was *before* this frame ran.
            if previous.is_some_and(|before| here > before) {
                sightings.push((index, index, previous.expect("checked"), here));
                died_at = None;
            } else {
                died_at = Some((here, index));
            }
        } else if let Some((from, death_index)) = died_at {
            if here > from {
                sightings.push((death_index, index, from, here));
                // A second record needs a second death. The flag is a death
                // *on this observation*, not "has died": a life once lost
                // stays lost, so watching for further advances after one
                // death would turn ordinary progress into a string of
                // fabricated warps.
                died_at = None;
            }
        }
        previous = Some(here);
    }
    sightings
}

/// Replay a committed plan and ask whether a death left the game somewhere new.
fn death_warps_from(
    before: &NesMachine,
    committed: &[FrameInput],
    prefix: &[FrameInput],
    config: &Smb1PathfindConfig,
) -> Result<Vec<Smb1DeathWarp>, HarnessError> {
    let place = |machine: &NesMachine| {
        (
            machine.peek_cpu(WORLD_NUMBER),
            machine.peek_cpu(AREA_NUMBER),
        )
    };
    let mut machine = before.clone();
    let mut lives_before = machine.peek_cpu(NUMBER_OF_LIVES);
    let mut over_before = machine.peek_cpu(OPER_MODE) == GAME_OVER_MODE;
    // A death on the last committed frame has no later frame to be seen on,
    // and a transition can take longer to resolve than the plan had left, so
    // the game is watched for a bounded stretch past the slice holding
    // nothing. Those frames are synthetic and are kept in the saved route so
    // that what is claimed is what replays.
    let idle = FrameInput::new(0, 0);
    let watched: Vec<FrameInput> = committed
        .iter()
        .copied()
        .chain(std::iter::repeat_n(idle, DEATH_WARP_OBSERVE_FRAMES))
        .collect();
    // The state before any committed frame ran, so a death and an advance
    // that land together on the very first frame still have a "where the game
    // was" to be compared against. Without it that frame is its own baseline
    // and the advance cannot be seen — which is the shape a flagpole glitch
    // would take.
    let mut observed = vec![(false, place(&machine))];
    for input in &watched {
        run_frame_with_phase_unobserved(
            &mut machine,
            *input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        // A death on *this* frame rather than "has died at some point": lives
        // do not come back, so a level flag would read every frame after the
        // first death as another death.
        let lives = machine.peek_cpu(NUMBER_OF_LIVES);
        let over = machine.peek_cpu(OPER_MODE) == GAME_OVER_MODE;
        observed.push((
            lives < lives_before || (over && !over_before),
            place(&machine),
        ));
        lives_before = lives;
        over_before = over;
    }
    Ok(death_warps(&observed)
        .into_iter()
        .map(|(death_index, index, from, to)| {
            // Only as far as the transition, so each saved route is exactly
            // what reproduces what is claimed rather than everything that was
            // watched. `observed[0]` is the state before any frame ran, so an
            // index of n was produced by the first n frames.
            let mut route = prefix.to_vec();
            route.extend_from_slice(&watched[..index.min(watched.len())]);
            Smb1DeathWarp {
                frame: prefix.len() + death_index,
                from,
                to,
                frames_after_death: index - death_index,
                route,
            }
        })
        .collect())
}

/// Undo a fatal plan, and notice when undoing has stopped working.
///
/// Returns true when the run has nothing left to try.
///
/// A rollback is a round that gained nothing, by construction, so it counts
/// toward the stall exactly as a committed round that gained nothing does.
///
/// Leaving it out is what kept the recovery machinery unreachable. Measured at
/// 1-2's moving platforms, resuming the position a power-on run stops at: 420
/// seconds produced 10 committed rounds and 47 rollbacks, because every plan
/// that goes forward dies in the gap. The stall counter saw ten rounds, needed
/// twelve, and the escape, the retreat and the commit re-alignment were all
/// sitting behind a counter that could not advance. The run was not being
/// patient with a hazard; it was unable to notice one.
fn roll_back_fatal_plan(
    state: &mut RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    fatal_action: usize,
    watch: &mut impl FnMut(&Smb1PathfindReport),
    keep: &mut impl FnMut(u64, Smb1Anomaly<'_>) -> Result<(), HarnessError>,
) -> Result<bool, HarnessError> {
    backtrack(state, config, fatal_action);
    // A rollback commits nothing, so without this a view watching the run goes
    // silent for as long as the rollbacks last and looks frozen at exactly the
    // moment there is most to see.
    if state.backtracks % FILM_INTERVAL_ROUNDS == 0 {
        watch(&snapshot(state, map, config));
    }
    state.stalled_rounds += 1;
    Ok(state.stalled_rounds >= config.stall_rounds.max(1)
        && !recover_from_stall(state, map, config, keep)?)
}

/// Look at what a committed plan did, before anything discards it.
///
/// Runs on every committed plan including one that is about to be rolled back,
/// because a transition inside a plan that then dies never reaches a
/// checkpoint — and a wrong warp into somewhere fatal is exactly the case that
/// would be lost that way.
fn note_anomalies(
    state: &mut RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    before: &NesMachine,
    attempt: &CommittedPlan,
    died: bool,
    keep: &mut impl FnMut(u64, Smb1Anomaly<'_>) -> Result<(), HarnessError>,
) -> Result<(), HarnessError> {
    // Every frame the scan emulates is billed. It re-runs the commit plus the
    // frames it watches past it, on every committed plan, and a throughput
    // figure that leaves that out reports work the search did not do.
    state.simulated_frames += attempt.inputs.len() + CONTEXT_SETTLE_FRAMES;
    for warp in unexpected_transitions_from(before, &attempt.inputs, &state.inputs, map, config)? {
        // One record per distinct pair: the search retreats through the same
        // transition repeatedly, and a log full of one anomaly hides a
        // second. Every transition in the commit is offered, so a pair already
        // recorded does not hide a new one behind it.
        if state.seen_transitions.insert((warp.from, warp.to)) {
            // Handed over before it is stored, so the inputs reach disk while
            // the process still holds them rather than when the run ends —
            // a run that is killed still leaves its evidence behind.
            keep(state.run_id, Smb1Anomaly::WrongWarp(&warp))?;
            state.unexpected_transitions.push(warp);
        }
    }
    if !died {
        return Ok(());
    }
    // Re-runs the committed frames, which costs a plan's worth of frames and
    // only on a death. Worth it: this is the one chance to keep an anomaly the
    // rollback is about to erase.
    let warps = death_warps_from(before, &attempt.inputs, &state.inputs, config)?;
    // The commit plus the stretch watched past it, all of which was emulated.
    state.simulated_frames += attempt.inputs.len() + DEATH_WARP_OBSERVE_FRAMES;
    // One record per distinct pair, for the same reason as the transitions:
    // the search dies in the same place hundreds of times, and a log full of
    // one anomaly hides a second.
    for warp in warps {
        if state.seen_death_warps.insert((warp.from, warp.to)) {
            keep(state.run_id, Smb1Anomaly::DeathWarp(&warp))?;
            state.death_warps.push(warp);
        }
    }
    Ok(())
}

/// Frames a new area context must hold before a change is believed.
///
/// The three bytes that identify an area are written at different points of a
/// load, so a single frame catches combinations that were never a real area.
const CONTEXT_SETTLE_FRAMES: usize = 4;

/// Observations of the new context a change needs before it is believed.
///
/// The frame it first appears on plus one later frame: one sighting can be a
/// half-written area identity, and unmapped frames in between are the load
/// itself rather than evidence either way.
const CONTEXT_SETTLE_SIGHTINGS: usize = 2;

/// Every context change in a scan, in order, each once its new context has
/// settled.
///
/// All of them rather than the first, because a commit long enough to hold a
/// change the cartridge describes followed by one it does not would otherwise
/// report the legal one and stop, losing the anomaly entirely.
fn context_changes(observed: &[Seen]) -> Vec<(usize, usize, Smb1AreaContext, Smb1AreaContext)> {
    let mut changes = Vec::new();
    let mut previous: Option<Smb1AreaContext> = None;
    for (index, seen) in observed.iter().copied().enumerate() {
        let here = match seen {
            // The game stopped playing, so whatever it was in is finished
            // with: what it comes back to is a fresh baseline rather than
            // somewhere it went.
            Seen::Away => {
                previous = None;
                continue;
            }
            Seen::Playing(None) => continue,
            Seen::Playing(Some(here)) => here,
        };
        let Some(from) = previous else {
            previous = Some(here);
            continue;
        };
        if here == from {
            continue;
        }
        // A change is believed only if the window that follows both fails to
        // contradict it and confirms it. Accepting "nothing disagreed" alone
        // let a single transient frame followed by unmapped load frames — or
        // one on the last frame watched, with nothing after it — through as a
        // real change, and a false wrong-warp record costs more than a late
        // one: the caller watches past the commit so a real change at the end
        // still has frames to be confirmed on.
        let window = observed[index..]
            .iter()
            .copied()
            .take(CONTEXT_SETTLE_FRAMES);
        let contradicted = window
            .clone()
            .any(|later| matches!(later, Seen::Playing(Some(other)) if other != here));
        // Where the change stopped being one sighting and became evidence.
        let confirmed_at = window
            .enumerate()
            .filter(|(_, later)| *later == Seen::Playing(Some(here)))
            .nth(CONTEXT_SETTLE_SIGHTINGS - 1)
            .map(|(offset, _)| index + offset);
        if let (false, Some(confirmed_at)) = (contradicted, confirmed_at) {
            changes.push((index, confirmed_at, from, here));
            previous = Some(here);
        }
        // An unsettled sighting is not adopted as the new baseline: it was
        // never a real area, so the next real change is still measured from
        // the area the game was actually in.
    }
    changes
}

/// What one frame of a scan saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Seen {
    /// Playing, in this area — or in none the route map knows, which is an
    /// ordinary part of a load and says nothing either way.
    Playing(Option<Smb1AreaContext>),
    /// Not playing: a game over or the title screen.
    Away,
}

/// What a frame saw, given the game's mode and the area bytes.
///
/// A game over and the title screen leave the area bytes holding whichever
/// area the game died in, so a continue reloading out of them read as a change
/// from that area to the one it restarts — a fabricated wrong warp with a real
/// one's shape. `Away` ends the run of frames before it instead: the area the
/// game resumes in is a fresh baseline, not somewhere it warped to.
///
/// Suppressing that afterwards was tried twice and lost real transitions both
/// times: skipping the commit took everything else in it, and dropping "the
/// first change out of the area the continue was taken in" ate the first
/// genuine wrong warp out of that area whenever the continue restarted the
/// same one, because a reload into the same context is not a change at all.
fn seen_while_playing(mode: u8, context: Option<Smb1AreaContext>) -> Seen {
    match mode {
        TITLE_MODE | GAME_OVER_MODE => Seen::Away,
        _ => Seen::Playing(context),
    }
}

/// Replay a committed plan and report every area change in it, each with a
/// route that reproduces it.
///
/// Scanned frame by frame rather than compared end to end, because the saved
/// route has to include the frames that caused a change or it cannot
/// reproduce it, and because a commit holding two changes would otherwise be
/// reported as one direct edge between its endpoints.
///
/// Separate from the question of whether a change was expected, so the scan
/// itself can be tested against a change the cartridge does describe: there
/// is no anomaly on hand to test with, and a detector whose only coverage is
/// "it stayed quiet" is one that can lose what it exists to catch.
fn context_changes_from(
    before: &NesMachine,
    committed: &[FrameInput],
    prefix: &[FrameInput],
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
) -> Result<Vec<ContextChange>, HarnessError> {
    let observe = |machine: &NesMachine| {
        seen_while_playing(
            machine.peek_cpu(OPER_MODE),
            map.distance_for_machine(machine)
                .map(|distance| distance.context),
        )
    };
    let mut machine = before.clone();
    let mut observed = vec![observe(&machine)];
    // A few frames past the commit so a change on its last frames has
    // something to be confirmed on. They are held inputs of nothing, and they
    // are kept in the saved route so that what is claimed is what replays.
    let idle = FrameInput::new(0, 0);
    let watched: Vec<FrameInput> = committed
        .iter()
        .copied()
        .chain(std::iter::repeat_n(idle, CONTEXT_SETTLE_FRAMES))
        .collect();
    for input in &watched {
        run_frame_with_phase_unobserved(
            &mut machine,
            *input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        observed.push(observe(&machine));
    }
    Ok(context_changes(&observed)
        .into_iter()
        .map(|(index, confirmed_at, from, to)| {
            let mut route = prefix.to_vec();
            // Through the frame that confirmed the change, not merely the one
            // it first appeared on: a single sighting is what this scan treats
            // as possibly half-written, so a route ending there would stop
            // short of the evidence that made the change believable.
            // `observed[0]` is the state before any watched frame ran, so an
            // index of n was produced by the first n watched frames.
            route.extend_from_slice(&watched[..confirmed_at.min(watched.len())]);
            (prefix.len() + index, from, to, route)
        })
        .collect())
}

/// Report the changes in a committed plan the cartridge does not describe.
///
/// The route map decodes every exit of every area from the ROM, each with its
/// destination, so a context that is not among the previous one's destinations
/// was not reached the way the cartridge describes. SMB1 arms a pipe's
/// destination from the enemy stream as the level scrolls, which is exactly
/// how a pipe entered while the screen is scrolling can land somewhere else —
/// the FDS minus world's mechanism.
fn unexpected_transitions_from(
    before: &NesMachine,
    committed: &[FrameInput],
    prefix: &[FrameInput],
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
) -> Result<Vec<Smb1UnexpectedTransition>, HarnessError> {
    // All of them rather than the first, because the caller keeps one record
    // per distinct pair: stopping at the first would let a transition already
    // recorded hide a new one behind it in the same commit.
    let mut unexpected = Vec::new();
    for (frame, from, to, route) in context_changes_from(before, committed, prefix, map, config)? {
        let Some(node) = map.node(from) else {
            continue;
        };
        let expected: Vec<Smb1AreaContext> = node
            .edges
            .iter()
            .filter_map(|edge| edge.destination)
            .collect();
        if expected.contains(&to) {
            continue;
        }
        unexpected.push(Smb1UnexpectedTransition {
            frame,
            from,
            to,
            expected,
            route,
        });
    }
    Ok(unexpected)
}

/// Retain the current position as a rollback point.
///
/// Entering a new area ends the old one's history. A retreat is for backing
/// off a hazard, and everything before this point is ground the route has
/// already earned — three courses were once unwound one doubling at a time,
/// ending a run behind where it began. Nothing older than the current area can
/// be rewound into, by construction.
fn take_checkpoint(state: &mut RunState, map: &Smb1RouteMap, config: &Smb1PathfindConfig) {
    let context = map
        .distance_for_machine(&state.machine)
        .map(|distance| distance.context);
    let checkpoint = Checkpoint {
        machine: state.machine.clone(),
        inputs_len: state.inputs.len(),
        lives: state.machine.peek_cpu(NUMBER_OF_LIVES),
        banned: BTreeSet::new(),
    };
    if context.is_some() && context != state.current_context {
        state.current_context = context;
        state.history.clear();
        state.rewind_frames = config.rewind_backoff_frames.max(1);
        state.rewind_depth = 1;
        // A new area is progress, so the ground behind is finished with and
        // everything spent crossing it is returned. Rollbacks in particular:
        // budgeting them for the life of the run lets one hard stretch leave
        // every later one with no way to refuse a fatal plan at all.
        //
        // The unit is the route map's area, which is finer than a course:
        // 1-2 is an intro area, an underground area and the shared ending
        // course it exits into. Each is a distinct stretch of ground with its
        // own hazards, and each is where the rollback history is anchored, so
        // each gets its own budget and its own retreat floor.
        state.area_entry = checkpoint.clone();
        state.retries_here = 0;
        state.area_backtracks = 0;
        state.seed = 0;
        state.jitter_px = 0;
    }
    state.history.push(checkpoint);
    if state.history.len() > MAX_CHECKPOINTS {
        state.history.remove(0);
    }
}

/// Drop the record of ground the route no longer holds.
///
/// A retreat truncates the committed inputs, and the milestones have to go
/// with them or the report describes a route that no longer exists. This was
/// wrong for a long time and wrong in the most flattering direction: a run
/// that reached 2-2 and then unwound back into 1-2 still listed nine areas,
/// with the frame numbers of the attempt that had been thrown away, and the
/// route it actually held reached three.
///
/// `seen_contexts` is rebuilt from what survives, because it decides which
/// milestones count as first entries. Left alone, an area the route reaches
/// again after unwinding out of it would never be recorded a second time, so
/// the table would quietly stop reporting real progress.
fn forget_unwound_milestones(state: &mut RunState) {
    let held = state.inputs.len();
    state.milestones.retain(|milestone| milestone.frame <= held);
    state.seen_contexts = state
        .milestones
        .iter()
        .map(|milestone| milestone.context)
        .collect();
}

/// How many checkpoints survive a retreat of `rewind_frames` committed frames.
///
/// Returning zero is a signal, not an accident. An empty history is the only
/// thing that triggers the commit re-alignment in `rebuild_history`, and that
/// re-alignment is what breaks a deterministic loop: the search will otherwise
/// re-plan from the same oldest checkpoint, ban the same openings, retreat to
/// the same place and do it again. Keeping the oldest checkpoint
/// unconditionally looks like it protects ground the route has earned, and
/// costs a run instead — `rebuild_history` restores that position itself
/// before shortening the commit, so nothing is lost by letting the retreat
/// run past it.
fn checkpoints_kept(lens: &[usize], inputs_len: usize, rewind_frames: usize) -> usize {
    let target = inputs_len.saturating_sub(rewind_frames.max(1));
    // History is ascending in `inputs_len`, so this is a prefix.
    lens.iter().filter(|len| **len <= target).count()
}

/// Undo a fatal plan and forbid the opening action that led into it.
///
/// The horizon could not see the death coming, so re-planning from the same
/// checkpoint with the same options would produce the same plan. Banning the
/// opening action forces a different one; when the whole palette has been
/// tried here the mistake was made earlier, so the run steps back a
/// checkpoint and tries again there.
///
/// Returns nothing. An emptied history is not an outcome: it is the signal
/// that triggers the commit re-alignment at the top of the round loop, which
/// is where it is handled.
fn backtrack(state: &mut RunState, config: &Smb1PathfindConfig, fatal_action: usize) {
    state.backtracks += 1;
    state.area_backtracks += 1;
    let Some(checkpoint) = state.history.last_mut() else {
        return;
    };
    checkpoint.banned.insert(fatal_action);
    let exhausted = checkpoint.banned.len() >= config.palette.len();
    if exhausted {
        // Every opening from here has been tried and every one of them dies,
        // so here is not where the mistake was. Retreat, and retreat further
        // each time this keeps happening: the run-up, the timing and the
        // momentum a hazard needs are all set further back than the hazard,
        // and a fixed one-step retreat can only ever offer the same approach
        // again.
        // Retreat by committed frames rather than by checkpoint count, and
        // keep at least one checkpoint: the oldest is the start of this area,
        // and going behind it would unwind ground already earned.
        if config.rewind_backoff_frames == 0 {
            let drop = state
                .rewind_depth
                .max(1)
                .min(state.history.len().saturating_sub(1))
                .max(1);
            state
                .history
                .truncate(state.history.len().saturating_sub(drop));
            state.rewind_depth = state.rewind_depth.saturating_mul(2).min(MAX_REWIND_DEPTH);
        } else {
            let keep = checkpoints_kept(
                &state
                    .history
                    .iter()
                    .map(|checkpoint| checkpoint.inputs_len)
                    .collect::<Vec<_>>(),
                state.inputs.len(),
                state.rewind_frames,
            );
            state.history.truncate(keep);
            state.rewind_frames = state
                .rewind_frames
                .saturating_add(config.rewind_backoff_frames);
        }
    }
    let Some(checkpoint) = state.history.last() else {
        return;
    };
    state.inputs.truncate(checkpoint.inputs_len);
    state.machine = checkpoint.machine.clone();
    forget_unwound_milestones(state);
}

/// Retreat and re-align after the route runs out of ways forward.
///
/// Two things go wrong that look the same from here. A hazard can defeat every
/// opening action at every retained checkpoint, emptying the history; or the
/// route can walk into a place where no forward move exists at all — SMB1's
/// ceilings are full of them, and the goal distance, being horizontal, reads
/// the dead end as the best position available and will not give it up.
///
/// Both need the same answer: go back to the oldest position still retained,
/// forget what was banned there, and plan with a different commit length so
/// the alignment of every later plan boundary changes too. Retreating without
/// re-aligning replays the same failure, because the search is deterministic;
/// re-aligning without retreating leaves the player in the dead end.
///
/// Returns false once there is no shorter commit left to try.
fn rebuild_history(state: &mut RunState) -> bool {
    if state.commit <= 1 {
        return false;
    }
    state.commit -= 1;
    state.stalled_rounds = 0;
    if let Some(oldest) = state.history.first() {
        state.inputs.truncate(oldest.inputs_len);
        state.machine = oldest.machine.clone();
    }
    forget_unwound_milestones(state);
    let checkpoint = Checkpoint {
        machine: state.machine.clone(),
        inputs_len: state.inputs.len(),
        lives: state.machine.peek_cpu(NUMBER_OF_LIVES),
        banned: BTreeSet::new(),
    };
    state.history.clear();
    state.history.push(checkpoint);
    true
}

/// Tally the palette actions this round committed.
fn note_action_uses(state: &mut RunState, plan: &[usize]) {
    for action in plan.iter().take(state.commit) {
        if let Some(count) = state.action_uses.get_mut(*action) {
            *count += 1;
        }
    }
}

/// Whether this round is exempt from the stall counter, and the tally after it.
///
/// Returns `(waiting_rounds, exempt)`. A round with the level engine running
/// is never exempt and returns the allowance in full. A round without it is
/// exempt while the allowance lasts and counted once it is spent — and the
/// allowance is *not* handed back at that moment, only when the engine runs
/// again. Clearing it on exhaustion would renew it every time, so a screen
/// with no way out would accrue one stalled round in every sixty-five rather
/// than one in each: a bound in name only.
fn waiting_tally(waiting: usize, in_engine: bool) -> (usize, bool) {
    if in_engine {
        (0, false)
    } else if waiting < WAITING_ROUNDS_ALLOWED {
        (waiting + 1, true)
    } else {
        (waiting, false)
    }
}

/// Record whether this round gained enough ground to count as progress.
fn note_progress(state: &mut RunState, map: &Smb1RouteMap, config: &Smb1PathfindConfig) {
    // A round in which the level engine is not running is not evidence either
    // way. The end of a course — the walk to the axe or the flagpole, the
    // fanfare, the message — is a sequence the player cannot influence, and
    // the goal distance is constant across all of it, so every round of it
    // looks exactly like a stall. A six-hour run reached 2-4's axe, read the
    // sequence after it as a stall, rolled back to before the axe and spent
    // every retry it had re-running a castle it had already finished.
    //
    // Bounded, so a screen the run genuinely cannot leave still ends it.
    let (waiting, exempt) = waiting_tally(state.waiting_rounds, in_level_engine(&state.machine));
    state.waiting_rounds = waiting;
    if exempt {
        return;
    }
    match goal_distance(map, &state.machine) {
        Some(distance) if distance < state.best => {
            // A gain has to be worth something to count as progress. The
            // objective is horizontal, so a route pressed against an
            // obstacle it cannot pass still creeps a pixel or two a round
            // as it shuffles at the edge — and every one of those resets
            // the stall counter, so the escape and re-alignment machinery
            // never fires. A run ground through twenty-five million
            // simulated frames that way at the first moving platform in
            // 1-3, advancing from world-X 312 to 358 and stopping.
            let meaningful = distance.saturating_add(config.progress_epsilon_px) <= state.best;
            state.best = distance;
            if !meaningful {
                state.stalled_rounds += 1;
                return;
            }
            state.stalled_rounds = 0;
            state.escaped_here = false;
            state.escape_rounds = 0;
            // Recovery is per-obstacle, not a one-way ratchet. Shortening
            // the commit is how the route re-aligns itself past something
            // it is stuck on; leaving it short once ground has been gained
            // means the next obstacle gets fewer re-alignments than the
            // last, and the run ends the first time a new course needs
            // what an earlier one used up. It ended on entering 1-3.
            state.commit = config.commit.max(1);
        }
        _ => state.stalled_rounds += 1,
    }
}

/// The far side of the next gap, as a world-X the route must reach.
///
/// A sub-goal, not a shortcut. The search's objective is the distance to the
/// end of the game, tens of thousands of pixels away, and a horizon of eight
/// actions cannot see a maneuver through toward a target that far — which is
/// why halving the horizon was catastrophic. A waypoint a hundred pixels away
/// is a target a short horizon can reach, so the same depth buys a complete
/// answer instead of a fragment of one.
///
/// Only gaps produce waypoints. Open ground needs no sub-goal, because
/// running forward already serves the far objective; it is precisely where the
/// far objective misleads — at a gap, where the lip is closer to the goal than
/// the safe ground behind it — that a nearer target is worth having.
///
/// Measured and rejected, and the rejection is worth more than the idea was.
/// A waypoint at 96 or 160 pixels loses ground at full horizon, and at a
/// horizon of 8 it commits 289 frames — the identical 289 that a horizon of 8
/// commits with no waypoint at all. The sub-goal does not rescue a short
/// horizon by any amount, so the horizon's failure was never about how far
/// away the target was. Eight actions at four frames span 32 frames, and an
/// SMB1 jump takes longer than that: a plan cannot cross a maneuver in less
/// time than the maneuver takes. The horizon is bounded below by the game's
/// physics, not by anything in this search, and no objective can move it.
fn next_waypoint(machine: &NesMachine, state: &Smb1FrameState, lookahead_px: u32) -> Option<u32> {
    if lookahead_px == 0 || state.player_state != 0 {
        return None;
    }
    let world_x = (u32::from(state.player_page) << 8) | u32::from(state.player_x);
    let feet = u32::from(state.player_y);
    if world_x == 0 && feet == 0 {
        return None;
    }
    let (to_edge, width) = gap_ahead(machine, world_x, feet, lookahead_px)?;
    // The far side, plus a block so the target is ground rather than its lip.
    Some(
        world_x
            .saturating_add(to_edge)
            .saturating_add(width)
            .saturating_add(BLOCK_STEP_PX),
    )
}

/// Record a milestone for this round, and the high-water mark behind it.
///
/// Shared by the searched and the proposed path so the two cannot drift: a
/// proposal that skipped this would be a committed round the report never saw.
fn note_milestone(
    state: &mut RunState,
    map: &Smb1RouteMap,
    progress: &mut impl FnMut(&Smb1PathfindMilestone),
) {
    let heartbeat = state.inputs.len() >= state.next_heartbeat;
    if heartbeat {
        state.next_heartbeat = state.inputs.len() + PROGRESS_INTERVAL_FRAMES;
    }
    if let Some(milestone) = record_milestone(map, state, heartbeat, progress) {
        state.seen_contexts.insert(milestone.context);
        state.milestones.push(milestone);
        if state.milestones.len() > state.explored_areas {
            state.explored_areas = state.milestones.len();
            state.deepest_context = Some(milestone.context);
        }
    }
}

/// Age the escape budget and judge whether this round made progress.
fn advance_round_state(state: &mut RunState, map: &Smb1RouteMap, config: &Smb1PathfindConfig) {
    state.escape_rounds = state.escape_rounds.saturating_sub(1);
    note_progress(state, map, config);
}

/// Try a proposal from the newest checkpoint, if there is one.
fn try_proposal_here(
    state: &mut RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    progress: &mut impl FnMut(&Smb1PathfindMilestone),
    watch: &mut impl FnMut(&Smb1PathfindReport),
) -> Result<bool, HarnessError> {
    let Some(anchor) = state.history.last() else {
        return Ok(false);
    };
    let (machine, inputs_len) = (anchor.machine.clone(), anchor.inputs_len);
    try_proposal(state, &machine, inputs_len, map, config, progress, watch)
}

/// Try the terrain's proposal, and commit it if it survives checking.
///
/// Checking one costs the frames it commits, about thirty; deriving the same
/// plan costs a beam, a palette and a horizon, about ten thousand. An accepted
/// proposal is committed and recorded by the same bookkeeping a searched plan
/// gets, so nothing downstream can tell them apart.
fn try_proposal(
    state: &mut RunState,
    checkpoint_machine: &NesMachine,
    checkpoint_len: usize,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    progress: &mut impl FnMut(&Smb1PathfindMilestone),
    watch: &mut impl FnMut(&Smb1PathfindReport),
) -> Result<bool, HarnessError> {
    let Some(proposal) = propose_from_terrain(state, config) else {
        return Ok(false);
    };
    let budget = config.max_frames.saturating_sub(checkpoint_len);
    let before = goal_distance(map, checkpoint_machine);
    let trial = commit_plan(checkpoint_machine, &proposal, config, state.commit, budget)?;
    state.simulated_frames += trial.inputs.len();
    if !proposal_earns_commit(&trial, before, map) {
        state.proposals_refused += 1;
        return Ok(false);
    }
    state.proposals_taken += 1;
    note_action_uses(state, &proposal);
    state.inputs.extend_from_slice(&trial.inputs);
    state.machine = trial.machine;
    record_round(state, map, config, Objective::Goal, 0, watch);
    note_milestone(state, map, progress);
    note_progress(state, map, config);
    take_checkpoint(state, map, config);
    Ok(true)
}

/// Propose a plan from terrain instead of searching for one.
///
/// A plan costs about ten thousand simulated frames: a beam, a palette and a
/// horizon, three rungs of an effort ladder. Running one candidate sequence
/// costs the frames it commits, about thirty. Where the terrain already says
/// what to do — unbroken floor ahead, nothing in the way — proposing "run"
/// and checking it is three hundred times cheaper than deriving it.
///
/// This is the free run with the missing half restored. Committing on the
/// terrain's word alone was measured and lost two areas: safe to cross is not
/// the same as worth crossing. The difference here is that the proposal is
/// simulated and judged before anything is committed, on the same terms a
/// searched plan is judged, and a proposal that fails is discarded for a real
/// search rather than acted on.
fn propose_from_terrain(state: &RunState, config: &Smb1PathfindConfig) -> Option<Vec<usize>> {
    // The running action, whichever slot it occupies.
    const RUN: u8 = ControllerButton::RIGHT | ControllerButton::B;
    if config.propose_px == 0 || state.escape_rounds > 0 {
        return None;
    }
    if !safe_runway(&state.machine, config.propose_px) {
        return None;
    }
    let run = config
        .palette
        .iter()
        .position(|action| action.buttons == RUN && action.steps == 1)?;
    Some(vec![run; config.commit.max(1)])
}

/// Whether a proposed plan earned the right to be committed.
///
/// Judged the way a searched plan is: it must leave the player alive and gain
/// ground at the rate the terrain promised. A proposal that merely survives is
/// refused, because the whole claim being tested is that this stretch is worth
/// running across.
fn proposal_earns_commit(attempt: &CommittedPlan, before: Option<u32>, map: &Smb1RouteMap) -> bool {
    if in_danger(&attempt.machine) {
        return false;
    }
    let (Some(before), Some(after)) = (before, goal_distance(map, &attempt.machine)) else {
        return false;
    };
    // One pixel per committed frame, the same bar `accepts_cheap_plan` sets.
    before.saturating_sub(after) >= u32::try_from(attempt.inputs.len()).unwrap_or(u32::MAX)
}

/// Take the free run if the terrain proves one is available.
///
/// Checked before the checkpoint is taken, because an escape is by definition
/// not a stretch the terrain has proven safe.
fn try_free_run(
    state: &mut RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
) -> Result<bool, HarnessError> {
    if config.free_run_px == 0
        || state.escape_rounds > 0
        || !safe_runway(&state.machine, config.free_run_px)
    {
        return Ok(false);
    }
    let Some(frames) = free_run(state, config)? else {
        return Ok(false);
    };
    state.simulated_frames += frames;
    take_checkpoint(state, map, config);
    Ok(true)
}

/// Run forward across ground already proven safe, committing every frame.
///
/// Stops early the moment the proof stops holding — the terrain check is
/// re-run as the player advances, so a stretch that was safe when the run
/// began cannot carry him past the point where it no longer is. Returns the
/// frames committed, or `None` if it could not commit any, in which case the
/// caller plans as usual.
fn free_run(
    state: &mut RunState,
    config: &Smb1PathfindConfig,
) -> Result<Option<usize>, HarnessError> {
    const RUN: u8 = ControllerButton::RIGHT | ControllerButton::B;
    let input = FrameInput::new(RUN, 0);
    let mut committed = 0_usize;
    while committed < config.commit.saturating_mul(config.hold_frames) {
        if state.inputs.len() >= config.max_frames {
            break;
        }
        run_frame_with_phase_unobserved(
            &mut state.machine,
            input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        state.inputs.push(input);
        committed += 1;
        if !safe_runway(&state.machine, config.free_run_px) {
            break;
        }
    }
    Ok((committed > 0).then_some(committed))
}

/// What a branch is charged for approaching a gap without the speed to clear it.
///
/// Zero away from a gap, and zero when already moving at a run, so this is
/// silent on open ground and only speaks where the goal distance is actively
/// misleading. The charge is in the same units as the goal distance, so it
/// trades against real ground rather than overriding it: a branch that gains
/// a lot of ground can still be worth a slow approach.
fn approach_cost(machine: &NesMachine, state: &Smb1FrameState, lookahead_px: u32) -> u64 {
    if lookahead_px == 0 || state.player_state != 0 {
        return 0;
    }
    let world_x = (u32::from(state.player_page) << 8) | u32::from(state.player_x);
    let feet = u32::from(state.player_y);
    // SMB1 writes a destination area's identity about thirty frames before it
    // places the player, and in that window page, X and Y all read zero. The
    // scan reads that as standing at world-X 0 with a gap immediately ahead,
    // so without this every pipe transition is charged for approaching a pit
    // that is not there. Measured on a real route, every one of the first
    // reported gaps was this window.
    if world_x == 0 && feet == 0 {
        return 0;
    }
    let Some((distance_to_edge, width)) = gap_ahead(machine, world_x, feet, lookahead_px) else {
        return 0;
    };
    let speed = i64::from(i8::from_ne_bytes([state.player_x_speed])).max(0);
    let missing = (i64::from(SMB1_MAX_RUN_SPEED) - speed).max(0);
    // Weight by how little room is left to build the speed back up, and by how
    // wide the gap is: a narrow gap close by is survivable slowly, a wide one
    // is not.
    let room = lookahead_px.saturating_sub(distance_to_edge.min(lookahead_px));
    u64::try_from(missing).unwrap_or(0) * u64::from(room) * u64::from(width.max(BLOCK_STEP_PX))
        / u64::from(BLOCK_STEP_PX * BLOCK_STEP_PX)
}

/// The next gap in the floor ahead, as `(pixels to its near edge, width)`.
///
/// A horizontal objective rewards being further right and is indifferent to
/// how fast the player is going when he gets there, so the beam will happily
/// walk a branch to the lip of a pit at zero speed — a position from which no
/// jump clears, and from which the only ways out are backwards or dead. The
/// distance to the goal cannot express that, because standing at the lip is
/// genuinely closer to the goal than standing back from it.
///
/// Returns `None` when no gap is found within `max_px`, or when the ground
/// ahead is not knowable — outside the pages the game holds, an unanswerable
/// position is not a gap.
fn gap_ahead(machine: &NesMachine, world_x: u32, feet: u32, max_px: u32) -> Option<(u32, u32)> {
    let mut probe = world_x.saturating_add(BLOCK_STEP_PX);
    while probe <= world_x.saturating_add(max_px) {
        match crate::smb1_route::ground_below(machine, probe, feet, BLOCK_STEP_PX * 2) {
            Some(true) => probe = probe.saturating_add(BLOCK_STEP_PX),
            Some(false) => {
                let edge = probe;
                let mut width = 0_u32;
                // Bounded by the same window as the outer scan. The collision
                // buffer maps a world position to a column modulo its width,
                // so probing past the two pages the game holds wraps and keeps
                // answering — an unbounded scan here never terminates, and the
                // deadline cannot save it because deadlines are checked
                // between rounds and the round never ends.
                while probe <= world_x.saturating_add(max_px)
                    && crate::smb1_route::ground_below(machine, probe, feet, BLOCK_STEP_PX * 2)
                        == Some(false)
                {
                    width = width.saturating_add(BLOCK_STEP_PX);
                    probe = probe.saturating_add(BLOCK_STEP_PX);
                }
                return Some((edge.saturating_sub(world_x), width));
            }
            None => return None,
        }
    }
    None
}

/// Enemy slots SMB1 keeps.
const ENEMY_SLOTS: u16 = 5;

/// Whether the ground ahead is proven safe to run across without planning.
///
/// Most of SMB1 is open ground, and the search plans its way over it: a full
/// beam search, thousands of simulated frames, to decide to run right where
/// there is continuous floor and nothing in the way. Planning is 70-85% of
/// all simulation and its parameters are already at their floor, so the only
/// way left to spend less on it is to not do it — and terrain can prove when
/// that is safe.
///
/// Every condition here is a reason to refuse. The floor must be solid and
/// unbroken for the whole run, read from the buffer the game itself collides
/// against; a cell the game is not holding is unknown, not empty, and unknown
/// refuses. The player must be on the ground and moving forward, not mid-jump
/// or mid-fall where the arc decides where he lands. No enemy may be anywhere
/// in the window or just beyond it, because one walking toward him closes the
/// distance from both sides.
fn safe_runway(machine: &NesMachine, ahead_px: u32) -> bool {
    if machine.peek_cpu(crate::smb1::PLAYER_STATE) != 0 || in_danger(machine) {
        return false;
    }
    let world_x = (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8)
        | u32::from(machine.peek_cpu(crate::smb1::PLAYER_X));
    // The cell at PLAYER_Y is the ground the player stands on, as the
    // calibration against grounded frames established. Adding a block to
    // reach for "below his feet" lands a row past the buffer's thirteen,
    // where every read is None and no ground is ever found.
    let feet = u32::from(machine.peek_cpu(crate::smb1::PLAYER_Y));
    // Sample every block: a gap narrower than one block cannot be stepped in.
    let mut probe = world_x;
    while probe <= world_x.saturating_add(ahead_px) {
        match crate::smb1_route::ground_below(machine, probe, feet, BLOCK_STEP_PX * 2) {
            Some(true) => {}
            // Either a hole, or ground the game is not holding. Both refuse.
            _ => return false,
        }
        probe = probe.saturating_add(BLOCK_STEP_PX);
    }
    !enemy_within(machine, world_x, ahead_px.saturating_add(BLOCK_STEP_PX * 2))
}

/// Whether any live enemy sits within `window_px` ahead of the player.
fn enemy_within(machine: &NesMachine, world_x: u32, window_px: u32) -> bool {
    (0..ENEMY_SLOTS).any(|slot| {
        if machine.peek_cpu(crate::smb1::ENEMY_FLAG + slot) == 0 {
            return false;
        }
        let enemy_x = (u32::from(machine.peek_cpu(crate::smb1::ENEMY_PAGE + slot)) << 8)
            | u32::from(machine.peek_cpu(crate::smb1::ENEMY_X + slot));
        // Behind the player is not a threat to running forward; level with him
        // or ahead within the window is.
        enemy_x.saturating_add(BLOCK_STEP_PX) >= world_x
            && enemy_x <= world_x.saturating_add(window_px)
    })
}

/// One collision block, in pixels.
const BLOCK_STEP_PX: u32 = 16;

/// Rounds without a new best distance before the route retreats and re-aligns.
///
/// A round is a whole plan, and a plan is tens of thousands of simulated
/// frames, so patience here is measured in minutes of wall clock. It also has
/// to be spent somewhere useful: standing still is safe, costs the objective
/// nothing, and is what the search settles into wherever no branch gains
/// ground — a ledge across a gap with an enemy on the far side, for instance.
///
/// Measured at the 1-2 ledge a power-on run stalls at, one round costs about
/// twenty-six seconds, so two dozen rounds is ten minutes of wall clock spent
/// confirming what the first few already showed. The counter resets on any
/// gain at all, so a course being crossed slowly never reaches this; only a
/// position that gains literally nothing does.
const STALL_ROUNDS: usize = 12;

/// NES screen width in pixels.
const SCREEN_WIDTH: u32 = 256;
/// NES screen height in pixels.
const SCREEN_HEIGHT: u32 = 240;
/// Frames rendered before a screen capture is trusted.
const SCREEN_SETTLE_FRAMES: usize = 2;
/// Bytes in one captured screen at three bytes per pixel.
const SCREEN_RGB_BYTES: usize = (SCREEN_WIDTH * SCREEN_HEIGHT * 3) as usize;

/// Rounds between live snapshots handed to a watcher.
///
/// A snapshot costs one rendered frame and one page write against a planning
/// round's tens of thousands of simulated frames, so this is set for how live
/// the view feels rather than for what it costs.
const FILM_INTERVAL_ROUNDS: usize = 2;

/// Capture the screen as the committed route currently has it.
///
/// The search runs with video off because it simulates thousands of frames for
/// every one it keeps. This renders exactly one, on a copy, so the picture
/// costs one frame per snapshot rather than one per branch — about a
/// thousandth of a thousandth of the run.
fn capture_screen(machine: &NesMachine, config: &Smb1PathfindConfig) -> Option<Vec<u8>> {
    let mut viewer = machine.clone();
    viewer.set_video_output_enabled(true);
    // Two frames, not one. The search runs with video off, so the first frame
    // after switching it on can be composed from sprite state the previous
    // frame never finished publishing, and the player goes missing from a
    // picture he is standing in the middle of.
    for _ in 0..SCREEN_SETTLE_FRAMES {
        run_frame_with_phase_unobserved(
            &mut viewer,
            FrameInput::new(0, 0),
            config.instruction_limit_per_frame,
            config.frame_driver,
        )
        .ok()?;
    }
    let mut rgb = vec![0; SCREEN_RGB_BYTES];
    viewer.frame_buffer().write_rgb(&mut rgb).then_some(rgb)
}

/// A report for a run that has not finished, for a live view to render.
fn snapshot(
    state: &RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
) -> Smb1PathfindReport {
    let distance = map.distance_for_machine(&state.machine);
    Smb1PathfindReport {
        reference_ghosts: config.reference_ghosts.clone(),
        action_uses: state.action_uses.clone(),
        schema: SMB1_PATHFIND_SCHEMA,
        schema_version: SMB1_PATHFIND_SCHEMA_VERSION,
        outcome: Smb1PathfindOutcome::InProgress,
        frames: state.inputs.len(),
        simulated_frames: state.simulated_frames,
        settle_simulated_frames: state.settle_simulated_frames,
        probe_simulated_frames: state.probe_simulated_frames,
        run_up_simulated_frames: state.run_up_simulated_frames,
        run_ups: state.run_ups,
        explored_areas: state.explored_areas,
        deepest_context: state.deepest_context,
        rung_uses: state.rung_uses.clone(),
        proposals_taken: state.proposals_taken,
        proposals_refused: state.proposals_refused,
        best_x_to_game_end: best_distance(
            &state.milestones,
            distance
                .and_then(|distance| distance.x_to_game_end)
                .into_iter()
                .chain(state.emitted_best_distance),
        ),
        final_x_to_game_end: distance.and_then(|distance| distance.x_to_game_end),
        final_context: distance.map(|distance| distance.context),
        milestones: state.milestones.clone(),
        death_warps: state.death_warps.clone(),
        unexpected_transitions: state.unexpected_transitions.clone(),
        deaths: state.deaths,
        backtracks: state.backtracks,
        continues: state.continues,
        retries: state.retries,
        samples: state.samples.clone(),
        reference_frames: config.reference_frames.clone(),
        reference_curve: config.reference_curve.clone(),
        route: state.inputs.clone(),
        run_id: state.run_id,
        elapsed_ms: u64::try_from(state.started.elapsed().as_millis()).unwrap_or(u64::MAX),
        snapshot_interval_ms: state.snapshot_interval_ms,
        screen: capture_screen(&state.machine, config),
        evidence_boundary: "live snapshot of a run still in progress",
    }
}

/// The best distance the route reached, over its boundaries and its end.
///
/// A milestone is recorded on entering an area, so the boundaries alone miss
/// every pixel gained inside the last one. That was visible as a report whose
/// `best` was worse than its `final`, which since the emitted route became the
/// furthest one held is a contradiction rather than a quirk of naming.
fn best_distance(
    milestones: &[Smb1PathfindMilestone],
    also: impl IntoIterator<Item = u32>,
) -> Option<u32> {
    milestones
        .iter()
        .filter_map(|milestone| milestone.x_to_game_end)
        .chain(also)
        .min()
}

/// Snapshot one committed round from values it has already computed.
fn sample(
    map: &Smb1RouteMap,
    state: &RunState,
    objective: Objective,
    frontier: usize,
) -> Smb1PathfindSample {
    let distance = map.distance_for_machine(&state.machine);
    Smb1PathfindSample {
        frame: state.inputs.len(),
        context: distance.map(|distance| distance.context),
        world_x: (u32::from(state.machine.peek_cpu(PLAYER_PAGE)) << 8)
            | u32::from(state.machine.peek_cpu(PLAYER_X)),
        player_y: state.machine.peek_cpu(crate::smb1::PLAYER_Y),
        x_to_level_end: distance.and_then(|distance| distance.x_to_level_end),
        x_to_game_end: distance.and_then(|distance| distance.x_to_game_end),
        escaping: matches!(objective, Objective::Escape { .. }),
        commit: state.commit,
        frontier,
        lives: state.machine.peek_cpu(NUMBER_OF_LIVES),
        deaths: state.deaths,
        backtracks: state.backtracks,
        continues: state.continues,
    }
}

/// The longest back-off a run-up tries by default, in frames.
///
/// Eight candidates at twelve frames apart. At full running speed SMB1 covers
/// roughly two and a half pixels a frame, so ninety-six frames is a couple of
/// screens of run-up — more than enough to clear the tallest pipe, and short
/// enough that the whole family costs less than one round of the pocket it is
/// there to escape.
pub const RUN_UP_BACKOFF_FRAMES: usize = 96;

/// Frames between the back-offs a run-up tries.
const RUN_UP_BACKOFF_STEP: usize = 12;

/// Where in the approach the jump is started, in frames.
///
/// The jump is what has to be timed: too early and the arc peaks before the
/// wall, too late and it never leaves the ground in front of it.
const RUN_UP_JUMP_OFFSETS: [usize; 6] = [0, 8, 16, 24, 32, 40];

/// How long the jump button is held. SMB1's jump force is spent by frame
/// fifteen, so this is the full arc with margin and nothing is gained by more.
const RUN_UP_JUMP_HOLD: usize = 24;

/// Approach frames beyond simply returning to where the back-off started.
const RUN_UP_APPROACH_MARGIN: usize = 72;

/// Committed rounds inspected for the pinned signature.
const PINNED_ROUNDS: usize = 6;

/// World-X spread across those rounds that still counts as standing still.
const PINNED_PIXELS: u32 = 4;

/// Goal distance a maneuver has to gain before it is believed, in pixels.
///
/// Above the noise of standing still, and well below the width of the pipe
/// that makes this necessary.
const RUN_UP_GAIN: u32 = 16;

/// One complete run-up, as the frames a controller would produce.
///
/// Back off holding Left with Run, turn and accelerate holding Right with Run,
/// and press A at a fixed offset into the approach. A is off going into that
/// press, so it is a real edge rather than a held button the game ignores.
///
/// `hop_out` jumps at the start of the back-off as well, for the case the
/// back-off itself is blocked — which is the case this exists for.
fn run_up_inputs(backoff: usize, jump_at: usize, hop_out: bool) -> Vec<FrameInput> {
    let left = ControllerButton::LEFT | ControllerButton::B;
    let right = ControllerButton::RIGHT | ControllerButton::B;
    // Backing off by walking assumes there is somewhere to walk. Measured from
    // inside 2-1's well, there is not: the best walking run-up in the family
    // reached 84,942, which is exactly where the search already gets by
    // jumping in place. A well has a wall on both sides, so leaving it is a
    // jump, and the run-up starts on the other side of that.
    // The hop always ends at least one frame before the turn, so the approach
    // jump is a press rather than a button that was already down. Without that
    // a short back-off with the jump at offset zero holds A straight through
    // the turn, and SMB1 reads no jump at all.
    let hop = if hop_out {
        RUN_UP_JUMP_HOLD.min(backoff.saturating_sub(1))
    } else {
        0
    };
    let mut inputs: Vec<FrameInput> = (0..backoff)
        .map(|frame| {
            if frame < hop {
                FrameInput::new(left | ControllerButton::A, 0)
            } else {
                FrameInput::new(left, 0)
            }
        })
        .collect();
    let approach = backoff + RUN_UP_APPROACH_MARGIN;
    for frame in 0..approach {
        let jumping = frame >= jump_at && frame < jump_at + RUN_UP_JUMP_HOLD;
        let buttons = if jumping {
            right | ControllerButton::A
        } else {
            right
        };
        inputs.push(FrameInput::new(buttons, 0));
    }
    inputs
}

/// Whether the route is standing still rather than struggling.
///
/// The measured signature, not an invented one: pinned at world-X 2066 across
/// fifteen committed rounds without moving a pixel, player_y swinging through
/// a full jump arc, zero deaths and zero rollbacks. A stall *with* deaths is a
/// hazard and the rest of the ladder is built for it; this is the case where
/// nothing is going wrong and nothing is happening.
fn pinned(state: &RunState) -> bool {
    pinned_samples(&state.samples)
}

/// The pinned test itself, over the rounds a run has committed.
///
/// Rounds spent chasing the escape objective are left out. That objective
/// deliberately ignores the goal and walks the route backwards — measured on
/// this build at 2-1, world-X 2066 to 1979 with the remaining distance rising
/// from 84,942 to 85,029 — so those rounds say nothing about whether the route
/// is stuck, and counting them hides the pin they are a reaction to.
fn pinned_samples(samples: &[Smb1PathfindSample]) -> bool {
    let window: Vec<&Smb1PathfindSample> = samples
        .iter()
        .rev()
        .filter(|sample| !sample.escaping)
        .take(PINNED_ROUNDS)
        .collect();
    if window.len() < PINNED_ROUNDS {
        return false;
    }
    let first = window[0];
    let (mut low, mut high) = (first.world_x, first.world_x);
    for sample in &window {
        if sample.deaths != first.deaths || sample.backtracks != first.backtracks {
            return false;
        }
        low = low.min(sample.world_x);
        high = high.max(sample.world_x);
    }
    high - low <= PINNED_PIXELS
}

/// Solve the one maneuver that gets past a wall, rather than scoring it.
///
/// A run-up is back off, turn, accelerate, jump. Every prefix of it loses
/// ground, so a beam ranking leaves by remaining distance refuses it at its
/// first frame; and at roughly 150 frames it is longer than the 64 frames the
/// horizon can see, so the part that pays is not visible from where the
/// decision is made. No scale of any term reaches it. That is why this does
/// not touch the scoring at all: each candidate is run to its end and judged
/// only by where it leaves the route.
///
/// Returns whether a maneuver was committed. When none of them gains ground,
/// nothing is committed and the ladder proceeds exactly as it does today.
/// Frames of held nothing a maneuver is given to resolve an airborne ending.
///
/// A landing takes well under this; what it is really for is letting a fall
/// become a death before the candidate is judged.
const RUN_UP_RESOLVE_FRAMES: usize = 48;

/// Whether the game is dying, as opposed to merely somewhere dangerous.
///
/// The death sequence runs before the life is deducted, so a life counter on
/// its own accepts a candidate that is already dead. Being below the level is
/// deliberately not part of this: a pipe is entered by going down.
fn is_dying(machine: &NesMachine) -> bool {
    machine.peek_cpu(GAME_ENGINE_SUBROUTINE) == DYING_SUBROUTINE
        || machine.peek_cpu(OPER_MODE) == GAME_OVER_MODE
}

/// A chosen run-up: the frames to hold, where they leave the game, the state
/// that ending resolves into, and the distance it was accepted for.
///
/// Both machines, because they answer different questions. The route commits
/// the ending and the search continues from it; acceptance is decided on the
/// resolved copy, since a run-up ends in the air by design and an airborne
/// ending has not yet said whether it is a landing or a fall.
type ChosenRunUp = (Vec<FrameInput>, NesMachine, NesMachine, u32);

/// The best complete run-up from here, and the frames spent finding it.
///
/// Separated from the run's state so the solve can be tested against the real
/// emulator without standing up a search: what a run-up has to do is arrive
/// somewhere better alive, and that is decided here.
///
/// Every candidate is simulated to its end and judged only by where it leaves
/// the game. Nothing is scored while it is half done, which is the whole point
/// — every prefix of a run-up loses ground.
fn best_run_up(
    from: &NesMachine,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    room: usize,
) -> Result<(Option<ChosenRunUp>, usize), HarnessError> {
    // `ChosenRunUp` carries the machine the maneuver *ends* on, because that
    // is where the search continues from and the distance it was accepted for.
    // Acceptance is decided on the resolved copy; the two are the same machine
    // whenever nothing needed resolving.
    let Some(baseline) = map
        .distance_for_machine(from)
        .and_then(|distance| distance.x_to_game_end)
    else {
        return Ok((None, 0));
    };
    let lives_before = from.peek_cpu(NUMBER_OF_LIVES);
    let mut spent = 0;
    let mut best: Option<ChosenRunUp> = None;
    for backoff in (RUN_UP_BACKOFF_STEP..=config.run_up_backoff_frames).step_by(RUN_UP_BACKOFF_STEP)
    {
        for jump_at in RUN_UP_JUMP_OFFSETS {
            for hop_out in [false, true] {
                let inputs = run_up_inputs(backoff, jump_at, hop_out);
                if inputs.len() > room {
                    continue;
                }
                let mut machine = from.clone();
                for input in &inputs {
                    run_frame_with_phase_unobserved(
                        &mut machine,
                        *input,
                        config.instruction_limit_per_frame,
                        config.frame_driver,
                    )?;
                }
                // A run-up ends in the air by design, and an airborne ending
                // has not said yet whether it is a landing or a fall. Held
                // nothing on a *copy* until it resolves, so a fall becomes a
                // death before the candidate is judged.
                //
                // On a copy, and not part of the maneuver, because those
                // frames also finish a pipe the maneuver was entering — and
                // the far side of a pipe is a different area whose distance is
                // not what this maneuver achieved. Committing the maneuver and
                // letting the search continue from where it ends is the point;
                // reading the distance past the transition rejected the one
                // candidate that gets out of 2-1's pocket.
                let idle = FrameInput::new(0, 0);
                let mut resolved = machine.clone();
                let mut settled = 0;
                // Airborne *or* below the level: a player who has walked off
                // into a pit is on his way to a death that has not started
                // yet, and "on the ground" is not the same question as "safe".
                // Landed and above the level needs no resolving at all, which
                // is most candidates — but not the one that matters at 2-1,
                // which ends part-way down a pipe and is resolved here.
                while settled < RUN_UP_RESOLVE_FRAMES
                    && !is_dying(&resolved)
                    && (resolved.peek_cpu(crate::smb1::PLAYER_STATE) != 0
                        || resolved.peek_cpu(crate::smb1::PLAYER_Y_HIGH) >= BELOW_LEVEL_PAGE)
                {
                    run_frame_with_phase_unobserved(
                        &mut resolved,
                        idle,
                        config.instruction_limit_per_frame,
                        config.frame_driver,
                    )?;
                    settled += 1;
                }
                spent += settled;
                // Every frame of every candidate is billed, including the ones
                // that go nowhere. A mechanism whose cost is counted nowhere
                // has been quoted at ten times its benefit in this search.
                spent += inputs.len();
                // Dying, rather than "in danger". SMB1 runs a death sequence
                // before the life is deducted, so a life counter alone accepts
                // a candidate that is already dead — but the search's wider
                // danger test also counts being below the level, and a pipe is
                // entered by going *down*. Rejecting that threw away the one
                // maneuver at 2-1 that gets past the pipes and left a worse one
                // that still cleared the gain: 84,941 against 83,982.
                if resolved.peek_cpu(NUMBER_OF_LIVES) < lives_before || is_dying(&resolved) {
                    continue;
                }
                let Some(reached) = map
                    .distance_for_machine(&machine)
                    .and_then(|distance| distance.x_to_game_end)
                else {
                    continue;
                };
                if reached + RUN_UP_GAIN > baseline {
                    continue;
                }
                let better = match best.as_ref() {
                    Some((_, _, _, furthest)) => reached < *furthest,
                    None => true,
                };
                if better {
                    best = Some((inputs, machine, resolved, reached));
                }
            }
        }
    }
    Ok((best, spent))
}

fn solve_run_up(
    state: &mut RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    keep: &mut impl FnMut(u64, Smb1Anomaly<'_>) -> Result<(), HarnessError>,
) -> Result<bool, HarnessError> {
    if config.run_up_backoff_frames == 0 || !pinned(state) {
        return Ok(false);
    }
    let room = config.max_frames.saturating_sub(state.inputs.len());
    let (best, spent) = best_run_up(&state.machine, map, config, room)?;
    state.simulated_frames += spent;
    state.run_up_simulated_frames += spent;
    let Some((inputs, machine, _resolved, _)) = best else {
        return Ok(false);
    };
    // The same scan every other committed plan gets. A maneuver is a hundred
    // frames of gameplay that can cross an area boundary — getting past a pipe
    // may well mean entering one — and a wrong warp inside it would otherwise
    // be the one committed stretch nothing ever looked at.
    let before = state.machine.clone();
    let attempt = CommittedPlan {
        machine: machine.clone(),
        inputs: inputs.clone(),
    };
    note_anomalies(state, map, config, &before, &attempt, false, keep)?;
    state.inputs.extend_from_slice(&inputs);
    state.machine = machine;
    // `best` is the lowest distance the run has reached and progress is
    // measured against it, so it is left to `note_progress` on the next round.
    // Assigning the maneuver's ending distance here would *raise* it whenever
    // the route had been further along before, and a later worse position
    // would then read as a gain.
    state.stalled_rounds = 0;
    take_checkpoint(state, map, config);
    state.run_ups += 1;
    Ok(true)
}

/// React to a route that has stopped gaining ground.
///
/// Simply leaving is tried first: it is one plan, it keeps the route earned so
/// far, and where the goal distance is flat it is the only thing that
/// distinguishes any branch from any other. Retreating is the more expensive
/// answer and comes second. Returns false once neither has anything left.
fn recover_from_stall(
    state: &mut RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    keep: &mut impl FnMut(u64, Smb1Anomaly<'_>) -> Result<(), HarnessError>,
) -> Result<bool, HarnessError> {
    // Pinned against something is answered before anything else, because the
    // answer is known and the alternatives are not. The escape objective's
    // dozen rounds walk the route away from the wall and the record says it
    // returns to the same well; the retreat re-runs a whole area to arrive in
    // the same place. Solving the maneuver costs a fraction of either, and
    // when it finds nothing both are still there, untouched.
    if solve_run_up(state, map, config, keep)? {
        return Ok(true);
    }
    if !state.escaped_here {
        let world_x = (u32::from(state.machine.peek_cpu(PLAYER_PAGE)) << 8)
            | u32::from(state.machine.peek_cpu(PLAYER_X));
        state.escape_from = Some((world_x, state.machine.peek_cpu(crate::smb1::PLAYER_Y)));
        state.escape_rounds = ESCAPE_ROUNDS;
        state.escaped_here = true;
        state.stalled_rounds = 0;
        return Ok(true);
    }
    state.escaped_here = false;
    state.escape_rounds = 0;
    // The retreat comes before the commit re-alignment, which is the reverse
    // of the order these were written in and is what the measurements ask for.
    // Re-aligning is the weakest recovery — the plan doc records it as "not
    // enough on its own" — and it is also the most expensive to exhaust,
    // because there are seven of them and each one has to stall again before
    // the next is tried. Ordered last, a whole run reaches its wall clock
    // without ever trying anything else.
    Ok(stall_retreat(state, config) || rebuild_history(state))
}

/// A run that never reached the level engine, reported as one.
fn boot_failed(
    machine: NesMachine,
    inputs: Vec<FrameInput>,
    simulated_frames: usize,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
) -> Smb1PathfindRun {
    finish(
        machine,
        inputs,
        simulated_frames,
        Vec::new(),
        0,
        0,
        0,
        0,
        Vec::new(),
        Vec::new(),
        None,
        Vec::new(),
        None,
        Smb1PathfindOutcome::BootFailed,
        map,
        config,
        0,
        0,
        0,
        None,
        Vec::new(),
        (0, 0),
        Vec::new(),
        (0, 0),
    )
}

/// Drop the route back inside the stalled area and search it again.
///
/// This is what a run does instead of stopping. Every other recovery the
/// search has happens inside one trajectory — ban an opening, roll back a
/// checkpoint, spend a dozen rounds on an escape objective, shorten the commit
/// length — and a trajectory is deterministic, so each of them is a small
/// perturbation of a plan that will otherwise come out identical. Commit
/// length is the only one that changes the whole trajectory, and it runs out
/// after seven turns.
///
/// A retry changes two things at once: where the route is searching from, and
/// how it breaks ties. It drops back `STALL_RETREAT_FRAMES` committed frames
/// the first time and twice as far each time after, until it reaches the
/// first position the route held inside the area, and every retry searches
/// under a new seed. So the ladder runs from "try this stretch differently" to "run
/// the whole area differently", and it never goes behind the area, because the
/// ground already crossed is not what is stuck.
///
/// The unit is the route map's area, not the course. 1-2 is three areas, each
/// a distinct stretch with its own hazards, and the rollback history is
/// anchored at each one's entry — so that is what the budget counts and what
/// the retreat floors at.
///
/// Bounded by `retry_attempts`: an area that fails every retry is unsolved,
/// and the run's frame and wall-clock budgets still apply on top. Nothing is
/// lost by retreating — the best route the run measured is retained
/// separately and is what the run emits.
fn stall_retreat(state: &mut RunState, config: &Smb1PathfindConfig) -> bool {
    if state.retries_here >= config.retry_attempts {
        return false;
    }
    let entry = state.area_entry.clone();
    state.retries_here += 1;
    state.retries += 1;
    let (seed, jitter_px) = attempt_seed(state.retries_here, config.attempt_jitter_px);
    state.seed = seed;
    state.jitter_px = jitter_px;
    let back = STALL_RETREAT_FRAMES.saturating_mul(
        1_usize
            .checked_shl(u32::try_from(state.retries_here.saturating_sub(1)).unwrap_or(u32::MAX))
            .unwrap_or(usize::MAX),
    );
    let target = state
        .inputs
        .len()
        .saturating_sub(back)
        .max(entry.inputs_len);
    // History is ascending in `inputs_len`, so the newest checkpoint at or
    // before the target is the closest position to it the route can actually
    // restore. Falling back to the course entry covers a history emptied by
    // rollbacks.
    let restore = state
        .history
        .iter()
        .rev()
        .find(|checkpoint| checkpoint.inputs_len <= target)
        .cloned()
        .unwrap_or(entry);
    state.inputs.truncate(restore.inputs_len);
    state.machine = restore.machine.clone();
    forget_unwound_milestones(state);
    state.history.clear();
    state.history.push(Checkpoint {
        banned: BTreeSet::new(),
        ..restore
    });
    state.commit = config.commit.max(1);
    state.best = u32::MAX;
    state.stalled_rounds = 0;
    state.escaped_here = false;
    state.escape_rounds = 0;
    state.escape_from = None;
    // The rollback budget is deliberately *not* renewed here. It bounds an
    // area, and a retry is the same area: renewing it would give one area the
    // budget nine times over at the default retry count, which is the opposite
    // of what the bound exists for — a hazard nothing can solve must not be
    // able to eat the run.
    state.rewind_frames = config.rewind_backoff_frames.max(1);
    state.rewind_depth = 1;
    true
}

/// Replace a run's route with the best one it measured.
///
/// Called once, at the end. `retain_best_route` has been keeping the candidate
/// up to date all along; this is where the swap happens, with the milestones
/// and the death count that belong to that route rather than to the last one.
fn adopt_best_route(state: &mut RunState, map: &Smb1RouteMap) {
    // A finished game is never swapped away. The victory screen is not an
    // area, so the map has no distance for it and the retention below would
    // decline to keep it — leaving the run to emit some earlier position
    // instead of the route that completed the game, which is the one thing
    // this must never do.
    let victory = is_victory(&state.machine);
    if victory {
        // A route that wins reached the axe, and the distance to the axe from
        // the axe is zero. The victory screen is not an area, so the map has
        // no distance for it and every other path here would have to infer one
        // from the retained candidate — which after a retry may be a different
        // branch entirely, leaving a finished game reporting a non-zero best.
        // Winning is the one measurement that needs no inference.
        state.emitted_best_distance = Some(0);
        state.best_route = None;
        return;
    }
    retain_best_route(state, map);
    let Some(best) = state.best_route.take() else {
        return;
    };
    // A transition is unmapped for about 164 frames, so a run whose clock or
    // frame budget expires inside a pipe ends somewhere the map cannot price.
    // Swapping that for the last mapped position throws away the frames that
    // had just carried the route through a flagpole or a pipe — the opposite
    // of emitting the best route measured. Where the ending route extends the
    // retained one and the run is not about to lose it, the ending route is
    // further along by construction and is the one to keep.
    let keep_current = keeps_current_route(
        &state.inputs,
        &best.inputs,
        goal_distance(map, &state.machine),
        best.distance,
        in_danger(&state.machine),
    );
    if keep_current {
        // The retained distance belongs in the report only if it was measured
        // on the route being emitted, which is so exactly when the retained
        // route is a prefix of it. After a retreat it is not, and claiming it
        // would credit the emitted route with ground a discarded one covered.
        if state.inputs.starts_with(&best.inputs) {
            state.emitted_best_distance = Some(best.distance);
        }
        return;
    }
    // Swapping makes the retained route the emitted one, so its distance is
    // on it by definition.
    state.emitted_best_distance = Some(best.distance);
    state.inputs = best.inputs;
    state.machine = best.machine;
    state.milestones = best.milestones;
    state.deaths = best.deaths;
}

/// Whether a newly reached position replaces the retained candidate.
///
/// A strict improvement in distance always does. An *equal* distance does too,
/// when the new route extends the retained one, and that case is the whole
/// reason this is not a one-line comparison: the goal distance has plateaus —
/// the walk to a flagpole, the flagpole sequence and the castle that follows
/// are all one distance — and keeping the earliest point on a plateau means a
/// run that crosses one and then retreats loses every frame it held on it.
/// Protecting the plateau only at shutdown is not enough, because by then the
/// route may have moved off the extension.
///
/// An equal distance on a route that does *not* extend the retained one is
/// refused. That is a different branch that happens to measure the same, and
/// swapping to it would trade a held route for an unrelated one of equal
/// merit for no reason.
fn replaces_retained_route(
    current: &[FrameInput],
    retained: &[FrameInput],
    distance: u32,
    retained_distance: u32,
) -> bool {
    if distance < retained_distance {
        return true;
    }
    distance == retained_distance && current.len() > retained.len() && current.starts_with(retained)
}

/// Whether a run should emit the route it ends on rather than the retained one.
///
/// The ending route qualifies only if it *extends* the retained one — same
/// route carried further. After a retreat it does not, and the retained route
/// is the one ahead.
///
/// Given that, the distance decides, and "no worse" rather than "better" is
/// the bar. The goal distance has plateaus: the walk to a flagpole, the
/// flagpole sequence itself and the castle that follows are all one distance,
/// and retention keeps the *earliest* route at any distance because it only
/// replaces on a strict improvement. Requiring the ending route to be strictly
/// better would therefore roll a run back to the start of the plateau it ended
/// on and throw away every frame since. An unmapped ending — a transition, for
/// about 164 frames — has no distance to compare, and there the extension is
/// the whole answer.
fn keeps_current_route(
    current: &[FrameInput],
    retained: &[FrameInput],
    current_distance: Option<u32>,
    retained_distance: u32,
    danger: bool,
) -> bool {
    if danger || current.len() <= retained.len() || !current.starts_with(retained) {
        return false;
    }
    match current_distance {
        Some(distance) => distance <= retained_distance,
        None => true,
    }
}

/// Keep the best route the run has measured.
///
/// The report already says how far the search got — `explored_areas` and
/// `best_x_to_game_end` are high-water marks that no retreat lowers. The
/// emitted replay was not held to the same standard: a retreat truncates
/// committed input, so a run that reached 1-3 and unwound back into 1-2
/// shipped the shorter route while reporting the longer reach. For a tool
/// whose product is a route, the route is what has to be kept.
///
/// **Best means best measured, and the distinction is the whole contract.**
/// Ranking is on the pipe-aware distance to the 8-4 axe, which is a potential
/// over the whole transition graph and so already says everything a count of
/// areas would have said and none of what such a count would get wrong —
/// entering 1-1's bonus room is an extra area and a detour. Where two
/// positions measure the same, the longer route wins if it *extends* the
/// other, which is what holds the far end of a plateau rather than its start.
/// Where a position has no measurement at all — a transition is unmapped for
/// about 164 frames — it can only be preferred over a measured one by being
/// an extension of it, because that is the only evidence available that it is
/// further along. A diverged branch with no measurement is not preferred over
/// a measured one: it may be better and there is nothing to say so, and
/// trading a route that was measured for one that was not is how a reach claim
/// stops meaning anything.
///
/// A position the run is about to lose is not a place to leave a route. A
/// branch mid-death still measures its area's distance, so without this the
/// retained route could be one that ends in a death animation.
fn retain_best_route(state: &mut RunState, map: &Smb1RouteMap) {
    if in_danger(&state.machine) {
        return;
    }
    let Some(distance) = goal_distance(map, &state.machine) else {
        return;
    };
    let better = match &state.best_route {
        Some(best) => replaces_retained_route(&state.inputs, &best.inputs, distance, best.distance),
        None => true,
    };
    if better {
        state.best_route = Some(BestRoute {
            inputs: state.inputs.clone(),
            machine: state.machine.clone(),
            milestones: state.milestones.clone(),
            deaths: state.deaths,
            distance,
        });
    }
}

/// Continue past a game over and start the next course fresh.
///
/// A game over is not the end of a search, only of three lives. SMB1 offers a
/// continue, taking it is ordinary legal input, and ending here would throw
/// away every course already solved. All the per-obstacle recovery state is
/// reset with it, because none of it describes where the route now is.
fn continue_after_game_over(
    state: &mut RunState,
    config: &Smb1PathfindConfig,
) -> Result<bool, HarnessError> {
    if state.continues >= config.continue_budget || !take_continue(state, config)? {
        return Ok(false);
    }
    state.continues += 1;
    state.best = u32::MAX;
    state.stalled_rounds = 0;
    state.escaped_here = false;
    state.escape_rounds = 0;
    state.commit = config.commit.max(1);
    state.history.clear();
    state.history.push(Checkpoint {
        machine: state.machine.clone(),
        inputs_len: state.inputs.len(),
        lives: state.machine.peek_cpu(NUMBER_OF_LIVES),
        banned: BTreeSet::new(),
    });
    Ok(true)
}

/// Reach the level engine, either by booting or by replaying a prefix.
fn start_route(
    machine: &mut NesMachine,
    prefix: &[FrameInput],
    config: &Smb1PathfindConfig,
    inputs: &mut Vec<FrameInput>,
) -> Result<bool, HarnessError> {
    if prefix.is_empty() {
        return boot_to_level_engine(machine, config, inputs);
    }
    // A movie converted from FCEUX records a reset-held prelude: its leading
    // input frames advance the PPU while the CPU is still in reset. Running
    // them as ordinary frames shifts everything after them by exactly that
    // many frames, and the route silently becomes a different playthrough —
    // measured on the RTA-rules TAS, whose prelude is two frames: replayed as
    // ordinary input its 3,985th frame lands in 1-1 instead of 4-1, and every
    // resume past a warp reported `boot_failed`.
    //
    // Zero for a route this search emitted, so nothing about resuming its own
    // work changes.
    let held = config.resume_startup_frames.min(prefix.len());
    machine.clock_ppu_frames(u16::try_from(held).unwrap_or(u16::MAX));
    inputs.extend_from_slice(&prefix[..held]);
    for input in &prefix[held..] {
        run_frame_with_phase_unobserved(
            machine,
            *input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        inputs.push(*input);
    }
    // A route worth resuming often ends exactly where the level engine is not
    // running: on the message after an axe, which is the most valuable place a
    // run can leave off and the one this used to refuse. Requiring the engine
    // the instant the prefix ends reported `boot_failed` for a twelve-area
    // route that had just finished 2-4. Waiting for it costs idle frames and
    // is bounded the same way the game-over continue is.
    wait_for_level_engine(machine, config, inputs)
}

/// Hold the controller until the level engine is running again.
///
/// Idle input only, so nothing here can steer; the sequences this waits out —
/// the end of a course, an area load — advance on their own. Returns false if
/// the engine does not appear within the bound, which means this is not a
/// position the run knows how to continue from.
///
/// The waiting frames are committed, so they come out of `max_frames`. A
/// resume whose budget is smaller than the sequence it has to wait through
/// will run out inside it and be refused, which looks identical to the failure
/// this exists to fix.
fn wait_for_level_engine(
    machine: &mut NesMachine,
    config: &Smb1PathfindConfig,
    inputs: &mut Vec<FrameInput>,
) -> Result<bool, HarnessError> {
    for _ in 0..CONTINUE_FRAME_LIMIT {
        if in_level_engine(machine) {
            return Ok(true);
        }
        if inputs.len() >= config.max_frames {
            return Ok(false);
        }
        let idle = FrameInput::new(0, 0);
        run_frame_with_phase_unobserved(
            machine,
            idle,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        inputs.push(idle);
    }
    Ok(in_level_engine(machine))
}

/// Take SMB1's continue after a game over and get back into the level engine.
///
/// Only legal controller samples are produced: idle frames and Start presses.
/// Returns false if the level engine is not running again within the bound,
/// which means this is not a game-over screen the run knows how to leave.
fn take_continue(state: &mut RunState, config: &Smb1PathfindConfig) -> Result<bool, HarnessError> {
    for frame in 0..CONTINUE_FRAME_LIMIT {
        if in_level_engine(&state.machine) && player_responds(&state.machine, config)? {
            return Ok(true);
        }
        if state.inputs.len() >= config.max_frames {
            return Ok(false);
        }
        // Continue is the default selection, so a rising edge on Start takes
        // it; alternating gives the ROM that edge.
        let buttons = if frame % 2 == 0 {
            ControllerButton::START
        } else {
            0
        };
        let input = FrameInput::new(buttons, 0);
        run_frame_with_phase_unobserved(
            &mut state.machine,
            input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        state.inputs.push(input);
        state.simulated_frames += 1;
    }
    Ok(in_level_engine(&state.machine) && player_responds(&state.machine, config)?)
}

/// Whether holding Right actually moves the player.
///
/// SMB1's operation mode and task read as the running level engine on the
/// title screen too, so believing them let a run spend three thousand frames
/// planning against a menu and call it a level. The only trustworthy answer is
/// to try: hold Right briefly on a copy of the machine and see whether the
/// player moves. Nothing is committed, so a false answer costs a few frames.
fn player_responds(
    machine: &NesMachine,
    config: &Smb1PathfindConfig,
) -> Result<bool, HarnessError> {
    let before =
        (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8) | u32::from(machine.peek_cpu(PLAYER_X));
    let mut probe = machine.clone();
    let input = FrameInput::new(ControllerButton::RIGHT | ControllerButton::B, 0);
    for _ in 0..PLAYER_PROBE_FRAMES {
        run_frame_with_phase_unobserved(
            &mut probe,
            input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
    }
    let after = (u32::from(probe.peek_cpu(PLAYER_PAGE)) << 8) | u32::from(probe.peek_cpu(PLAYER_X));
    Ok(after != before)
}

/// Press Start until SMB1's level engine is running.
///
/// Only legal controller samples are produced: the boot sequence is idle
/// frames and Start presses, nothing else.
fn boot_to_level_engine(
    machine: &mut NesMachine,
    config: &Smb1PathfindConfig,
    inputs: &mut Vec<FrameInput>,
) -> Result<bool, HarnessError> {
    for frame in 0..BOOT_FRAME_LIMIT {
        if in_level_engine(machine) && player_responds(machine, config)? {
            return Ok(true);
        }
        // Alternate so the title screen sees a rising edge; SMB1 latches Start
        // on the transition, not on the level.
        let buttons = if machine.peek_cpu(OPER_MODE) == TITLE_MODE && frame % 2 == 0 {
            ControllerButton::START
        } else {
            0
        };
        let input = FrameInput::new(buttons, 0);
        run_frame_with_phase_unobserved(
            machine,
            input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        inputs.push(input);
    }
    Ok(in_level_engine(machine) && player_responds(machine, config)?)
}

/// Plan one horizon of actions and return the best action sequence found.
fn plan_actions(
    machine: &NesMachine,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    effort: Effort,
    context: &PlanContext<'_>,
    cost: &mut PlanCost,
) -> Result<Plan, HarnessError> {
    let (banned, objective, hazards) = (context.banned, context.objective, context.hazards);
    if config.palette.is_empty() || effort.beam == 0 || effort.horizon == 0 {
        return Ok(Plan::default());
    }
    let root_area = loaded_area_key(machine);
    // One lookup: this is the same hot path the sample comment warns about.
    let root_carried = u64::from(
        map.distance_for_machine(machine)
            .and_then(|sample| sample.x_to_game_end)
            .unwrap_or(u32::MAX),
    );
    let mut frontier = vec![PlanNode {
        settled: 0,
        machine: machine.clone(),
        actions: Vec::new(),
        carried: root_carried,
        score: score(
            map,
            machine,
            0,
            root_area,
            objective,
            hazards,
            Carry {
                gap_lookahead: config.gap_lookahead_px,
                waypoint_px: config.waypoint_px,
                distance: root_carried,
                enabled: config.carry_through_transitions,
            },
        ),
    }];
    let mut best = frontier[0].clone();
    for depth in 0..effort.horizon {
        let work = frontier
            .iter()
            .enumerate()
            .flat_map(|(parent, _)| {
                (0..config.palette.len())
                    .filter(move |action| depth > 0 || !banned.contains(action))
                    .map(move |action| (parent, action))
            })
            .collect::<Vec<_>>();
        if work.is_empty() {
            break;
        }
        let expanded = parallel::map_ordered(&work, |_, (parent, action)| {
            expand(
                &frontier[*parent],
                *action,
                map,
                config,
                depth,
                root_area,
                objective,
                hazards,
                (context.seed, context.jitter_px),
            )
        })
        .into_iter()
        .collect::<Result<Vec<_>, HarnessError>>()?;
        for (_, action) in &work {
            cost.simulated += config.palette[*action].frames(config.hold_frames);
        }
        // Resolution frames are real emulated frames and were previously not
        // counted anywhere, so every cost figure quoted for a run with the
        // settle enabled understated it.
        let resolved: usize = expanded.iter().map(|node| node.settled).sum();
        cost.simulated += resolved;
        cost.settle += resolved;
        let mut next = expanded;
        if next.is_empty() {
            break;
        }
        next.sort_by(|left, right| {
            left.score
                .cmp(&right.score)
                .then_with(|| left.actions.cmp(&right.actions))
        });
        if next[0].score < best.score {
            best = next[0].clone();
        }
        let mut seen = BTreeSet::new();
        next.retain(|node| seen.insert(fingerprint(&node.machine)));
        frontier = select_beam(next, effort.beam, config.beam_share_per_opening);
    }
    // The viability probe runs on the leaves only, once, after the beam has
    // settled — one probe per retained node at one depth, rather than per node
    // at every depth, which is what keeps it affordable. The escape objective
    // is deliberately exempt: it exists precisely to stop caring whether the
    // goal distance improves, so scoring it on whether the goal distance
    // improves would undo it.
    if config.viability_probe_frames > 0 && objective == Objective::Goal {
        probe_leaves(&mut frontier, map, config, cost)?;
    }
    // Judge a plan by where it ends, not by the best moment inside it.
    //
    // Taking the best node from any depth lets the planner stop early, and
    // early is exactly where a maneuver that has to give ground first looks
    // worst: backing up for a run-up, or holding a jump, costs distance for
    // thirty frames before it earns any. A planner that can stop at frame two
    // will always stop at frame two, re-plan, and oscillate in place. The
    // full-depth leaf has paid for the whole maneuver and been measured after
    // it. The best-seen node stays only as the fallback for a frontier that
    // died out before the horizon.
    let leaf = frontier.first();
    Ok(Plan {
        actions: leaf.map_or(best.actions, |node| node.actions.clone()),
        frontier: frontier.len(),
        distance: leaf.and_then(|node| goal_distance(map, &node.machine)),
        hazard: leaf.is_some_and(|node| in_danger(&node.machine)),
    })
}

/// Where the route has died, and how often.
///
/// The search is deterministic, so after a death the area restarts and the
/// same plan walks into the same hazard for as long as the run lasts. The
/// checkpoints that would have banned an opening action died with the attempt.
/// What survives is this: the place it happened, and a count.
///
/// The count enters the objective, so every death makes the next attempt
/// evaluate that ground differently — variation that is still entirely
/// reproducible, because it is derived from what the run has already done
/// rather than from a random number. The penalty is small and capped: the
/// route through a hazard is often the only route, so this has to change the
/// approach, not forbid it.
type HazardMemory = BTreeMap<(u8, u8, u8, u32), u32>;

/// Pixels of penalty per remembered death in a place.
const HAZARD_PENALTY_PX: u64 = 3;
/// Most deaths in one place that the penalty keeps growing for.
const HAZARD_PENALTY_CAP: u32 = 6;
/// Width of a remembered hazard, in pixels.
const HAZARD_BUCKET_PX: u32 = 16;

/// The bucket a machine's position falls in, for hazard memory.
fn hazard_bucket(machine: &NesMachine) -> (u8, u8, u8, u32) {
    let world_x =
        (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8) | u32::from(machine.peek_cpu(PLAYER_X));
    (
        machine.peek_cpu(WORLD_NUMBER),
        machine.peek_cpu(AREA_NUMBER),
        loaded_area_key(machine),
        world_x / HAZARD_BUCKET_PX,
    )
}

/// What one planning call produced.
#[derive(Debug, Clone, Default)]
struct Plan {
    actions: Vec<usize>,
    frontier: usize,
    /// Remaining distance where the plan ends, when the map knows it.
    distance: Option<u32>,
    /// Whether the plan ends dying, falling out of the level, or game over.
    hazard: bool,
}

/// Everything a planning call needs beyond the machine and the map.
struct PlanContext<'a> {
    /// Opening actions forbidden at this checkpoint by an earlier rollback.
    banned: &'a BTreeSet<usize>,
    /// Whether the plan chases the goal or simply gets away.
    objective: Objective,
    /// Where the route has died before.
    hazards: &'a HazardMemory,
    /// Seed for this attempt's tie-break jitter. Zero means none.
    seed: u64,
    /// Pixels of jitter this attempt may add.
    jitter_px: u32,
}

/// How wide and how deep one planning call is allowed to look.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Effort {
    beam: usize,
    horizon: usize,
}

/// The emulated frames one planning call spent, split by what spent them.
///
/// Bundled because they travel together and because each of them exists to
/// stop a cost being invisible: the settle was once quoted at ten times its
/// true benefit precisely because its frames were counted nowhere.
#[derive(Debug, Default, Clone, Copy)]
struct PlanCost {
    /// Every emulated frame, whatever spent it.
    simulated: usize,
    /// Of those, frames resolving airborne branches.
    settle: usize,
    /// Of those, frames spent on viability probes.
    probe: usize,
}

/// Penalty per pixel the probe failed to gain, in the primary term's own units.
///
/// One pixel of penalty for one pixel not gained. A weaker scale was tried
/// first, on the reasoning that the probe should only ever break a tie: at
/// twenty-four units per pixel the whole penalty was worth 2.25 pixels, it
/// changed not one decision in a fifteen-minute scenario, and the committed
/// route came out identical to the frame.
///
/// That was a misreading of the problem. A pocket is not a tie. The branch
/// that drops into 2-1's well is genuinely *nearer the goal* than the branch
/// that stays out of it — that is what makes it a pocket and why the objective
/// walks into it — so a signal that refuses it has to be able to outweigh real
/// ground. There is no scale at which this is both a tie-break and a fix.
///
/// What bounds it instead is [`PROBE_CREDIT_CEILING`]: the probe can speak for
/// at most that many pixels, whatever it finds, so it can refuse a pocket and
/// still never dominate a course.
const PROBE_PENALTY_WEIGHT: u64 = 1_024;

/// How far a probe is credited for getting, in pixels.
///
/// A probe that gains this much or more is treated as fully viable. Beyond it
/// the extra distance says more about the terrain than about the position, and
/// letting it accumulate would turn a tie-break into an objective.
const PROBE_CREDIT_CEILING: u32 = 96;

/// Score every surviving leaf by whether its position still has a future.
///
/// One probe per retained node at one depth, rather than per node at every
/// depth, which is what keeps this affordable. Two policies of forty-eight
/// frames across a beam of thirty-two is 3,072 frames, about an eighth of a
/// twenty-five thousand frame plan — and the measured price across the gate
/// suite is 8.1%, which is the number to trust over any arithmetic here.
fn probe_leaves(
    frontier: &mut [PlanNode],
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    cost: &mut PlanCost,
) -> Result<(), HarnessError> {
    for node in frontier.iter_mut() {
        let (frames, gain) = viability_gain(&node.machine, map, config)?;
        // Billed before the verdict is read, so a probe that reached no
        // verdict is still paid for.
        cost.simulated += frames;
        cost.probe += frames;
        let Some(gained) = gain else {
            continue;
        };
        let missed = u64::from(PROBE_CREDIT_CEILING.saturating_sub(gained));
        node.score = node.score.saturating_add(missed * PROBE_PENALTY_WEIGHT);
    }
    frontier.sort_by(|left, right| {
        left.score
            .cmp(&right.score)
            .then_with(|| left.actions.cmp(&right.actions))
    });
    Ok(())
}

/// Run the simplest possible continuation of a position and see if it gets
/// anywhere.
///
/// Holds `Run` for `frames`, searching nothing, and returns the pixels of goal
/// distance gained. This is the feasibility signal the objective cannot
/// provide: the goal distance says how far along a position is, and a pocket
/// is a position that is far along and has no future. In 2-1's well between
/// two pipes the probe walks into the pipe and gains nothing; from a branch
/// carrying right over that pipe it lands past it and gains plenty.
///
/// Returns `None` where the answer could not mean anything — an unmapped
/// context, or a position already in danger, which the settle has judged
/// already.
fn viability_gain(
    machine: &NesMachine,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
) -> Result<(usize, Option<u32>), HarnessError> {
    const RUN: u8 = ControllerButton::RIGHT | ControllerButton::B;
    const RUN_JUMP: u8 = ControllerButton::RIGHT | ControllerButton::B | ControllerButton::A;
    if config.viability_probe_frames == 0 || in_danger(machine) {
        return Ok((0, None));
    }
    let Some(before) = goal_distance(map, machine) else {
        return Ok((0, None));
    };
    // Two policies, and the position is credited with the better of them.
    //
    // One is not enough, and the suite said so. Walking forward answers "no
    // future" for every position that simply needs a jump — which is most of
    // an SMB1 course — and with only that policy the opening pipes of 1-1
    // regressed from pass to fail while the pocket scenario was being fixed.
    // A position in front of a pipe *does* have a future; a position in the
    // well between two pipes does not, and it answers no under both, because
    // that is what makes it a pocket.
    let mut best = None;
    let mut spent = 0;
    for buttons in [RUN, RUN_JUMP] {
        let input = FrameInput::new(buttons, 0);
        let mut probed = machine.clone();
        for _ in 0..config.viability_probe_frames {
            run_frame_with_phase_unobserved(
                &mut probed,
                input,
                config.instruction_limit_per_frame,
                config.frame_driver,
            )?;
        }
        spent += config.viability_probe_frames;
        // A probe that dies says nothing about the position it started from:
        // the policy is fixed, and walking forward off a ledge is the policy's
        // fault rather than the position's. The settle already judges dying
        // branches.
        if in_danger(&probed) {
            continue;
        }
        let gained = goal_distance(map, &probed).map_or(0, |after| before.saturating_sub(after));
        best = Some(best.map_or(gained, |seen: u32| seen.max(gained)));
    }
    // The frames come back whatever the verdict is. They were emulated, so
    // they are owed to `simulated_frames`, and a no-verdict result is exactly
    // the case where it is easiest to forget them: the settle was once quoted
    // at ten times its true benefit precisely because its frames were counted
    // nowhere.
    //
    // A verdict of `None` means every policy died, and that is not a verdict
    // of zero. Scoring it as "no future" was wrong and it cost a whole area:
    // where running forward is fatal, which is much of 1-2's underground, the
    // only positions the probe could like were the ones that did not move, so
    // it rewarded timidity and the route stopped crossing ledges it had
    // crossed for weeks. Saying nothing is the honest answer, and it leaves
    // those positions to the terms that were already judging them.
    Ok((spent, best))
}

/// Whether a state is dying, falling out of the level, or already over.
fn in_danger(machine: &NesMachine) -> bool {
    machine.peek_cpu(GAME_ENGINE_SUBROUTINE) == DYING_SUBROUTINE
        || machine.peek_cpu(crate::smb1::PLAYER_Y_HIGH) >= BELOW_LEVEL_PAGE
        || machine.peek_cpu(OPER_MODE) == GAME_OVER_MODE
}

/// Take the best nodes while reserving room for competing opening actions.
fn select_beam(ranked: Vec<PlanNode>, beam_width: usize, share: usize) -> Vec<PlanNode> {
    if ranked.len() <= beam_width {
        return ranked;
    }
    let per_opening = (beam_width / share.max(1)).max(1);
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut kept = Vec::with_capacity(beam_width);
    let mut overflow = Vec::new();
    for node in ranked {
        let opening = node.actions.first().copied().unwrap_or_default();
        let count = counts.entry(opening).or_default();
        if *count < per_opening && kept.len() < beam_width {
            *count += 1;
            kept.push(node);
        } else {
            overflow.push(node);
        }
    }
    // The reservation is a floor, not a cap: any beam slot the quotas left
    // unused still goes to the next best node overall.
    for node in overflow {
        if kept.len() >= beam_width {
            break;
        }
        kept.push(node);
    }
    kept.sort_by(|left, right| {
        left.score
            .cmp(&right.score)
            .then_with(|| left.actions.cmp(&right.actions))
    });
    kept
}

/// Run one held action from a parent node.
#[allow(clippy::too_many_arguments)]
fn expand(
    parent: &PlanNode,
    action: usize,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    depth: usize,
    root_area: u8,
    objective: Objective,
    hazards: &HazardMemory,
    spread: (u64, u32),
) -> Result<PlanNode, HarnessError> {
    let mut machine = parent.machine.clone();
    let entry = config.palette[action];
    let input = FrameInput::new(entry.buttons, 0);
    for _ in 0..entry.frames(config.hold_frames) {
        run_frame_with_phase_unobserved(
            &mut machine,
            input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
    }
    let mut actions = parent.actions.clone();
    actions.push(action);
    let (doomed, settled) = settles_into_danger(&machine, input, config)?;
    let score = if doomed {
        // Score the resolved state, not the hopeful one: this is the position
        // the branch is actually committing to.
        u64::MAX
    } else {
        score(
            map,
            &machine,
            depth + 1,
            root_area,
            objective,
            hazards,
            Carry {
                gap_lookahead: config.gap_lookahead_px,
                waypoint_px: config.waypoint_px,
                distance: parent.carried,
                enabled: config.carry_through_transitions,
            },
        )
        .saturating_add(jitter(spread.0, spread.1, &machine))
    };
    let carried = u64::from(
        map.distance_for_machine(&machine)
            .and_then(|sample| sample.x_to_game_end)
            .unwrap_or(u32::MAX),
    );
    Ok(PlanNode {
        settled,
        carried: if carried == u64::from(u32::MAX) {
            parent.carried
        } else {
            carried
        },
        machine,
        actions,
        score,
    })
}

/// Whether an airborne branch is already doomed, given a few frames to fall.
///
/// Only airborne states are resolved, because a state on the ground has
/// already settled and paying for the frames would be waste on the hot path.
///
/// The branch keeps holding whatever it was holding. Releasing the controller
/// instead was tried and is worse — it drops the player straight down from the
/// apex of a jump, so every legitimate leap over a pit is condemned along with
/// every walk off a ledge, and the search lost two whole areas. The question
/// worth asking is whether *this* branch, continued as committed, is already
/// doomed.
fn settles_into_danger(
    machine: &NesMachine,
    input: FrameInput,
    config: &Smb1PathfindConfig,
) -> Result<(bool, usize), HarnessError> {
    if config.settle_frames == 0 || machine.peek_cpu(crate::smb1::PLAYER_STATE) == 0 {
        return Ok((false, 0));
    }
    let mut settled = machine.clone();
    for frame in 0..config.settle_frames {
        run_frame_with_phase_unobserved(
            &mut settled,
            input,
            config.instruction_limit_per_frame,
            config.frame_driver,
        )?;
        if in_danger(&settled) {
            return Ok((true, frame + 1));
        }
        // Landing answers the question. Running on to a fixed sixty-four
        // frames after the player is back on the ground buys nothing and was
        // most of what this cost: the verdict cannot change once the branch
        // has resolved, so the frames after it are pure waste. Stopping here
        // must leave the search's decisions untouched, which is what makes it
        // checkable — the route should come out identical and only the frame
        // count should move.
        if config.settle_early_exit && settled.peek_cpu(crate::smb1::PLAYER_STATE) == 0 {
            return Ok((false, frame + 1));
        }
    }
    Ok((false, config.settle_frames))
}

/// What a branch still knows about its distance while the context is blind.
#[derive(Debug, Clone, Copy)]
struct Carry {
    /// Pixels ahead to look for a gap when judging an approach.
    gap_lookahead: u32,
    /// Pixels ahead to look for a gap when setting a waypoint sub-goal.
    waypoint_px: u32,
    /// The last goal distance this branch actually measured.
    distance: u64,
    /// Whether to use it, rather than treating a blind context as the worst
    /// position there is.
    enabled: bool,
}

/// Lower-is-better objective built on the pipe-aware goal distance.
///
/// The primary term is remaining X to the 8-4 axe, so an action that enters a
/// pipe leading forward outranks one that keeps walking. Everything else is a
/// tie-break: staying alive first, then the course-local distance, then raw
/// speed, so two branches at the same distance prefer the one carrying
/// momentum into the next plan.
fn score(
    map: &Smb1RouteMap,
    machine: &NesMachine,
    depth: usize,
    root_area: u8,
    objective: Objective,
    hazards: &HazardMemory,
    carry: Carry,
) -> u64 {
    if machine.peek_cpu(OPER_MODE) == VICTORY_MODE {
        return 0;
    }
    let state = Smb1FrameState::from_machine(machine);
    let dying = state.engine_subroutine == DYING_SUBROUTINE;
    let game_over = state.operation_mode == GAME_OVER_MODE;
    // Falling out of the level is fatal but the ROM does not say so for
    // another twenty-odd frames. Without this term the beam fills with the
    // branches that ran furthest right — which, at a pit, are exactly the ones
    // already past the edge — and prunes away the one that jumped.
    let falling_out = state.player_y_high >= BELOW_LEVEL_PAGE;
    // One lookup, both numbers. This is the hot path — it runs on every node
    // of every plan — and asking the map twice for the same sample doubled it.
    let sample = map.distance_for_machine(machine);
    let level_distance = sample.and_then(|sample| sample.x_to_level_end);
    // An unmapped context used to take the ceiling, on the reasoning that it
    // must never outrank a mapped one. That is right for a half-loaded area
    // and catastrophic for a pipe: a transition is unmapped for about 164
    // frames, against a planning horizon of 64, so every branch that entered
    // one scored worst-possible for its whole lookahead and was pruned long
    // before the far side existed. Pipes were only ever taken when they were
    // a level's forced exit.
    //
    // Carrying the last mapped distance through the blind stretch fixes it
    // without asserting where the pipe goes — which matters, because the
    // destination is not a static property of the pipe. SMB1's area pointer
    // is armed by the level parser as it scrolls, so the same pipe entered at
    // different scroll positions can land somewhere else; 4-2 has a known
    // shortcut to the warp room that works exactly this way. A branch that
    // survives the transition lets the emulator say where it actually went.
    // While a gap is in view, the distance to its far side is added to the
    // goal distance, weighted so it dominates locally. Reaching that far side
    // is the whole task at that moment, and on its own the goal distance
    // cannot say so: the lip of the pit is genuinely nearer the end of the
    // game than the ground behind it. Added rather than substituted, so the
    // far objective still breaks ties between branches that clear the gap
    // equally well, and so the term vanishes cleanly when the gap does.
    let waypoint = next_waypoint(machine, &state, carry.waypoint_px).map(|target| {
        let here = (u32::from(state.player_page) << 8) | u32::from(state.player_x);
        u64::from(target.saturating_sub(here)) * 16
    });
    let primary = match (waypoint, sample.and_then(|sample| sample.x_to_game_end)) {
        (Some(to_waypoint), Some(distance)) => u64::from(distance).saturating_add(to_waypoint),
        (None, Some(distance)) => u64::from(distance),
        (Some(to_waypoint), None) if carry.enabled => carry
            .distance
            .saturating_add(depth as u64)
            .saturating_add(to_waypoint),
        // Drift with depth so that, among branches that are all blind, the one
        // that resolves soonest is preferred, and a branch cannot profit by
        // hiding in a transition.
        (None, None) if carry.enabled => carry.distance.saturating_add(depth as u64),
        (_, None) => u64::from(u32::MAX),
    };
    let death_penalty = u64::from(dying) * 4_000_000;
    let falling_penalty = u64::from(falling_out) * 2_000_000;
    let game_over_penalty = u64::from(game_over) * 40_000_000;
    let level_term = u64::from(level_distance.unwrap_or(u32::MAX)) / 64;
    // Player_X_Speed is signed. Comparing it as unsigned scores a backwards
    // sprint better than a forwards one, which is exactly the wrong tie-break
    // at the flat spots where tie-breaks decide everything.
    let forward_speed = i64::from(i8::from_ne_bytes([state.player_x_speed])).max(0);
    let speed_term = u64::try_from(i64::from(SMB1_MAX_RUN_SPEED) - forward_speed).unwrap_or(0);
    // Taking a pipe is worth exactly nothing in X: the distance standing at
    // the pipe and the distance one frame after it are equal, by design. So
    // the search would have no reason to ever go through one. Half a pixel of
    // credit for having actually left the area breaks that tie in favour of
    // the transition without letting it outweigh real ground gained.
    let transition_credit = u64::from(loaded_area_key(machine) != root_area) * 512;
    // Arriving at a gap slowly is worse than being further back and moving.
    // The goal distance cannot say so — the lip of a pit really is closer to
    // the goal than the ground behind it — so terrain says it instead: within
    // a run-up of a gap, charge for whatever speed the player is missing.
    // Away from a gap this is zero, so it changes nothing on open ground.
    let approach_penalty = approach_cost(machine, &state, carry.gap_lookahead);
    let hazard_penalty_base = u64::from(
        hazards
            .get(&hazard_bucket(machine))
            .copied()
            .unwrap_or_default()
            .min(HAZARD_PENALTY_CAP),
    ) * HAZARD_PENALTY_PX
        * 1_024;
    let hazard_penalty = hazard_penalty_base + approach_penalty;
    if let Objective::Escape { world_x, player_y } = objective {
        // Getting away is the whole objective, but not by dying and not
        // backwards when forwards is equally far: the goal distance stays on
        // as the tie-break so an escape that also makes progress wins.
        let here = (u32::from(state.player_page) << 8) | u32::from(state.player_x);
        // Horizontal and vertical displacement count the same. Weighting X
        // more looks natural — the goal is horizontal — but the places worth
        // escaping are not: the pocket in front of 1-2's floor-to-ceiling pipe
        // is left by dropping off the pipe the player is standing on, and an
        // escape that prefers shuffling sideways never does it.
        let moved = here
            .abs_diff(world_x)
            .saturating_add(u32::from(state.player_y.abs_diff(player_y)));
        return u64::from(ESCAPE_REWARD_CEILING.saturating_sub(moved.min(ESCAPE_REWARD_CEILING)))
            .saturating_mul(1_024)
            .saturating_add(death_penalty)
            .saturating_add(falling_penalty)
            .saturating_add(game_over_penalty)
            .saturating_add(hazard_penalty)
            .saturating_add(primary / 1_024);
    }
    primary
        .saturating_mul(1_024)
        .saturating_add(death_penalty)
        .saturating_add(falling_penalty)
        .saturating_add(game_over_penalty)
        .saturating_add(hazard_penalty)
        .saturating_add(level_term)
        .saturating_add(speed_term)
        .saturating_add(depth as u64)
        .saturating_sub(transition_credit)
}

fn goal_distance(map: &Smb1RouteMap, machine: &NesMachine) -> Option<u32> {
    map.distance_for_machine(machine)
        .and_then(|distance| distance.x_to_game_end)
}

/// Identity used to keep the beam from filling with copies of one state.
///
/// Position alone is not a state. Two branches standing on the same pixel, one
/// sprinting right and one having just turned around, are not interchangeable,
/// and treating them as one collapses a beam of thirty-two into a handful of
/// distinct entries — which is both a worse search and, measurably, a mostly
/// idle machine, because the frontier is too small to hand out. Velocity is
/// what separates them, so velocity is part of the key.
/// A bounded, reproducible reordering of branches that were nearly equal.
///
/// A retreat is only worth taking if what follows it can differ from what
/// preceded it, and in a deterministic search re-planning from a restored
/// state produces the identical plan. This is what gives an attempt something
/// to be different about: a few pixels of score, derived by hashing the
/// attempt's seed with the node's own fingerprint, so two branches within a
/// pixel of each other can swap places and a branch that is genuinely better
/// stays better.
///
/// It is a hash, not a random number. A given seed reorders the same states
/// the same way on every machine and every run, which is what keeps an emitted
/// route reproducible — the standard every claim in this harness is held to.
/// Seed zero returns zero, so the first attempt at any course is the search
/// exactly as it was.
fn jitter(seed: u64, jitter_px: u32, machine: &NesMachine) -> u64 {
    if seed == 0 || jitter_px == 0 {
        return 0;
    }
    let (world, area, key, world_x, feet, page, x_speed, motion) = fingerprint(machine);
    let mut mixed = seed;
    for byte in [world, area, key, feet, page, x_speed, motion] {
        mixed = (mixed ^ u64::from(byte)).wrapping_mul(SEED_MIX);
        mixed ^= mixed >> 31;
    }
    mixed = (mixed ^ u64::from(world_x)).wrapping_mul(SEED_MIX);
    mixed ^= mixed >> 29;
    (mixed % u64::from(jitter_px)).saturating_mul(1_024)
}

/// The seed an attempt searches under, and how far it may reorder.
///
/// Attempt zero is seed zero and no spread at all. Later attempts get a
/// distinct seed and a wider spread, because an attempt that failed at one
/// spread has already shown that spread was not enough to get past whatever
/// stopped it.
fn attempt_seed(attempt: usize, jitter_px: u32) -> (u64, u32) {
    // A configured zero means none, and has to mean it here rather than only
    // inside `jitter`. Clamping the product up to a floor of one turned a
    // disabled option into a one-pixel spread on every retry, which is a
    // scoring change under a flag whose documented value is "or zero for
    // none". The floor was never needed: a retry is at least one and a
    // configured spread is at least one, so their product already is.
    if attempt == 0 || jitter_px == 0 {
        return (0, 0);
    }
    let seed = (attempt as u64).wrapping_mul(SEED_MIX) | 1;
    let spread = jitter_px
        .saturating_mul(u32::try_from(attempt).unwrap_or(u32::MAX))
        .min(MAX_ATTEMPT_JITTER_PX);
    (seed, spread)
}

fn fingerprint(machine: &NesMachine) -> (u8, u8, u8, u32, u8, u8, u8, u8) {
    (
        machine.peek_cpu(WORLD_NUMBER),
        machine.peek_cpu(AREA_NUMBER),
        loaded_area_key(machine),
        (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8) | u32::from(machine.peek_cpu(PLAYER_X)),
        machine.peek_cpu(crate::smb1::PLAYER_Y),
        machine.peek_cpu(GAME_ENGINE_SUBROUTINE),
        machine.peek_cpu(crate::smb1::PLAYER_X_SPEED),
        machine.peek_cpu(crate::smb1::PLAYER_Y_SPEED),
    )
}

fn in_level_engine(machine: &NesMachine) -> bool {
    machine.peek_cpu(OPER_MODE) == GAME_MODE
        && machine.peek_cpu(OPER_MODE_TASK) == LEVEL_ENGINE_TASK
}

fn is_victory(machine: &NesMachine) -> bool {
    machine.peek_cpu(OPER_MODE) == VICTORY_MODE
        && machine.peek_cpu(WORLD_NUMBER) == crate::smb1::FINAL_WORLD_NUMBER
}

/// Report where the route is, and keep the milestone list if it is new ground.
fn record_milestone(
    map: &Smb1RouteMap,
    state: &RunState,
    heartbeat: bool,
    progress: &mut impl FnMut(&Smb1PathfindMilestone),
) -> Option<Smb1PathfindMilestone> {
    let distance = map.distance_for_machine(&state.machine)?;
    let first_entry = !state.seen_contexts.contains(&distance.context);
    if !first_entry && !heartbeat {
        return None;
    }
    let milestone = Smb1PathfindMilestone {
        frame: state.inputs.len(),
        context: distance.context,
        x_to_game_end: distance.x_to_game_end,
        x_to_level_end: distance.x_to_level_end,
        first_entry,
        deaths: state.deaths,
        backtracks: state.backtracks,
    };
    progress(&milestone);
    first_entry.then_some(milestone)
}

#[allow(clippy::too_many_arguments)]
fn finish(
    machine: NesMachine,
    inputs: Vec<FrameInput>,
    simulated_frames: usize,
    milestones: Vec<Smb1PathfindMilestone>,
    deaths: usize,
    backtracks: usize,
    continues: usize,
    retries: usize,
    death_warps: Vec<Smb1DeathWarp>,
    unexpected_transitions: Vec<Smb1UnexpectedTransition>,
    emitted_best_distance: Option<u32>,
    samples: Vec<Smb1PathfindSample>,
    screen: Option<Vec<u8>>,
    outcome: Smb1PathfindOutcome,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    settle_simulated_frames: usize,
    probe_simulated_frames: usize,
    explored_areas: usize,
    deepest_context: Option<Smb1AreaContext>,
    action_uses: Vec<usize>,
    proposals: (usize, usize),
    rung_uses: Vec<usize>,
    // Maneuvers the run-up solver committed, and the frames it spent.
    run_ups: (usize, usize),
) -> Smb1PathfindRun {
    let final_distance = map.distance_for_machine(&machine);
    let report = Smb1PathfindReport {
        run_ups: run_ups.0,
        run_up_simulated_frames: run_ups.1,
        explored_areas,
        deepest_context,
        action_uses,
        rung_uses,
        proposals_taken: proposals.0,
        proposals_refused: proposals.1,
        schema: SMB1_PATHFIND_SCHEMA,
        schema_version: SMB1_PATHFIND_SCHEMA_VERSION,
        outcome,
        frames: inputs.len(),
        simulated_frames,
        settle_simulated_frames,
        probe_simulated_frames,
        best_x_to_game_end: best_distance(
            &milestones,
            final_distance
                .and_then(|distance| distance.x_to_game_end)
                .into_iter()
                .chain(emitted_best_distance),
        ),
        final_x_to_game_end: final_distance.and_then(|distance| distance.x_to_game_end),
        final_context: final_distance.map(|distance| distance.context),
        milestones,
        death_warps,
        unexpected_transitions,
        deaths,
        backtracks,
        continues,
        retries,
        samples,
        reference_frames: config.reference_frames.clone(),
        reference_curve: config.reference_curve.clone(),
        reference_ghosts: config.reference_ghosts.clone(),
        route: Vec::new(),
        run_id: 0,
        elapsed_ms: 0,
        snapshot_interval_ms: 0,
        screen,
        evidence_boundary:
            "own-core simulated route with physical-controller-legal inputs; the emitted replay is \
             the claim and `measure-smb1-run` is the independent check.",
    };
    Smb1PathfindRun {
        machine,
        inputs,
        report,
    }
}

/// Plan with the least effort that produces an answer worth committing.
///
/// A beam of thirty-two searched sixteen deep is the right tool for a pit with
/// an enemy on the far side and gross overkill for the open ground that is
/// most of SMB1, where running right is obviously correct and costs about
/// eighteen hundred simulated frames for every frame committed. Effort is
/// therefore earned: the cheapest rung plans first, and the search only pays
/// for a wider and deeper one when the cheap answer does not clearly work.
///
/// A cheap plan is accepted when it ends alive and has gained ground at a rate
/// a walking player would manage. That is a low bar deliberately — on open
/// ground everything clears it, and anywhere it fails is somewhere the full
/// search was going to be needed anyway.
fn plan_with_escalating_effort(
    machine: &NesMachine,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    context: &PlanContext<'_>,
    cost: &mut PlanCost,
    rung_uses: &mut [usize],
) -> Result<Plan, HarnessError> {
    // A plan over ground the terrain has proven safe has nothing to see at
    // depth, so it is given a shallow ladder. The proof is the same one the
    // free run used; what differs is that this still plans.
    let shallow = config.shallow_on_safe_px > 0
        && context.objective == Objective::Goal
        && safe_runway(machine, config.shallow_on_safe_px);
    let ladder = effort_ladder(config, context.objective)
        .into_iter()
        .map(|effort| {
            if shallow {
                Effort {
                    horizon: (effort.horizon / 2).max(1),
                    ..effort
                }
            } else {
                effort
            }
        })
        .collect::<Vec<_>>();
    let before = goal_distance(map, machine);
    for (rung, effort) in ladder.iter().enumerate() {
        let plan = plan_actions(machine, map, config, *effort, context, cost)?;
        let last = rung + 1 == ladder.len();
        if last || accepts_cheap_plan(&plan, before, *effort, config) {
            if let Some(count) = rung_uses.get_mut(rung) {
                *count += 1;
            }
            return Ok(plan);
        }
    }
    Ok(Plan::default())
}

/// The effort rungs, cheapest first.
///
/// An escape is already the expensive case — the search reached it because
/// nothing cheaper was working — so it skips straight to full effort.
fn effort_ladder(config: &Smb1PathfindConfig, objective: Objective) -> Vec<Effort> {
    let full = Effort {
        beam: config.beam_width.max(1),
        horizon: config.horizon.max(1),
    };
    if matches!(objective, Objective::Escape { .. }) {
        return vec![full];
    }
    let cheap = Effort {
        beam: (full.beam / config.cheap_beam_divisor.max(1)).max(1),
        horizon: (full.horizon / config.cheap_horizon_divisor.max(1)).max(2),
    };
    if config.skip_middle_rung {
        return vec![cheap, full];
    }
    vec![
        cheap,
        Effort {
            beam: (full.beam / 2).max(1),
            horizon: (full.horizon / 2).max(2),
        },
        full,
    ]
}

/// Whether a cheap plan is good enough to commit without escalating.
fn accepts_cheap_plan(
    plan: &Plan,
    before: Option<u32>,
    effort: Effort,
    config: &Smb1PathfindConfig,
) -> bool {
    if plan.actions.is_empty() || plan.hazard {
        return false;
    }
    let (Some(before), Some(after)) = (before, plan.distance) else {
        return false;
    };
    // One pixel per planned frame. A walking player makes about two and a
    // running one about two and a half, so this asks only that the plan is
    // going somewhere, not that it is going there well.
    let planned_frames = effort.horizon * config.hold_frames.max(1);
    before.saturating_sub(after) >= u32::try_from(planned_frames).unwrap_or(u32::MAX)
}

/// Record one committed round and hand a live snapshot to the watcher.
fn record_round(
    state: &mut RunState,
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
    objective: Objective,
    frontier: usize,
    watch: &mut impl FnMut(&Smb1PathfindReport),
) {
    state.samples.push(sample(map, state, objective, frontier));
    if state.samples.len() % FILM_INTERVAL_ROUNDS != 0 {
        return;
    }
    let now = std::time::Instant::now();
    state.snapshot_interval_ms =
        u64::try_from(now.duration_since(state.last_snapshot).as_millis()).unwrap_or(u64::MAX);
    state.last_snapshot = now;
    watch(&snapshot(state, map, config));
}

/// Render one live snapshot as a single terminal line.
///
/// The page is the richer view but it needs a browser, and a browser is not
/// always where the run is. This is the same data as one line that can be
/// reprinted in place, so a run can be watched over a terminal with nothing
/// else set up. It reads only what the run already recorded.
#[must_use]
pub fn render_status(report: &Smb1PathfindReport) -> String {
    const BAR: usize = 24;
    let Some(sample) = report.samples.last() else {
        return format!("frame {:>6}  starting", report.frames);
    };
    let course = sample.x_to_level_end.unwrap_or_default();
    let filled = BAR
        .saturating_sub((BAR * course.min(LONGEST_COURSE_X) as usize) / LONGEST_COURSE_X as usize);
    format!(
        "frame {:>6}  {}  [{}{}]  course {:>5}  game {:>6}  beam {:>3}  {}  lives {}  d{} b{} c{} r{}",
        sample.frame,
        sample.context.map_or_else(
            || "  loading  ".to_string(),
            |context| format!("{context:<11}")
        ),
        "#".repeat(filled),
        ".".repeat(BAR - filled),
        course,
        sample.x_to_game_end.unwrap_or_default(),
        sample.frontier,
        if sample.escaping {
            "escaping"
        } else {
            "  goal  "
        },
        sample.lives,
        sample.deaths,
        sample.backtracks,
        sample.continues,
        report.retries,
    )
}

/// Longest SMB1 course, used to give both views one fixed vertical scale.
const LONGEST_COURSE_X: u32 = 6_016;
/// Chart geometry: the canvas, and the gutters its axis labels live in.
/// `Player_X_Speed` at a full run, in sixteenths of a pixel per frame.
const SMB1_MAX_RUN_SPEED_SIXTEENTHS: u32 = 0x28;
/// The denominator those sixteenths are over.
const SMB1_RUN_SPEED_DENOMINATOR: u32 = 16;
const CHART_WIDTH: f64 = 960.0;
const CHART_HEIGHT: f64 = 320.0;
const CHART_LEFT: f64 = 58.0;
const CHART_RIGHT: f64 = 950.0;
const CHART_TOP: f64 = 12.0;
const CHART_BOTTOM: f64 = 282.0;
/// Distance between labelled horizontal gridlines, in world-X pixels.
const CHART_Y_STEP: u32 = 1_000;
/// Labelled ticks along the frame axis.
const CHART_X_TICKS: usize = 6;

/// Draw the chart body: axes, the course-distance line, and its markers.
///
/// The vertical axis is distance remaining in the *current course*, on a fixed
/// scale from zero to the longest course in the game. An axis scaled to
/// whatever a run happened to cover looks identical for every run — a
/// full-height plunge touching both edges — and says nothing about how much is
/// left. Zero at the bottom means the course is finished, so a course being
/// solved has the same shape every time and a death is a jump back up.
///
/// The horizontal axis starts at the first sampled frame rather than at zero,
/// because the frames before it are the boot sequence and drawing them leaves
/// a third of the chart empty for the whole of every run.
fn chart_body(report: &Smb1PathfindReport) -> String {
    let samples = &report.samples;
    let first_frame = samples.first().map_or(0, |sample| sample.frame);
    let last_frame = samples
        .last()
        .map_or(first_frame + 1, |sample| sample.frame)
        .max(first_frame + 1);
    let span = (last_frame - first_frame).max(1);
    #[allow(clippy::cast_precision_loss)]
    let x_of = |frame: usize| {
        CHART_LEFT
            + (CHART_RIGHT - CHART_LEFT) * frame.saturating_sub(first_frame) as f64 / span as f64
    };
    let y_of = |distance: u32| {
        CHART_BOTTOM
            - (CHART_BOTTOM - CHART_TOP) * f64::from(distance.min(LONGEST_COURSE_X))
                / f64::from(LONGEST_COURSE_X)
    };

    let mut body = String::new();
    for step in 0..=LONGEST_COURSE_X / CHART_Y_STEP {
        let distance = step * CHART_Y_STEP;
        let y = y_of(distance);
        let _ = write!(
            body,
            "<line x1=\"{CHART_LEFT}\" y1=\"{y:.1}\" x2=\"{CHART_RIGHT}\" y2=\"{y:.1}\" \
             class=\"grid\"/><text x=\"{:.1}\" y=\"{:.1}\" class=\"tag end\">{}</text>",
            CHART_LEFT - 6.0,
            y + 3.5,
            distance
        );
    }
    // Axis titles sit inside the plot rather than in the gutter: the gutter is
    // only wide enough for the numbers, and a title long enough to be useful
    // was being clipped by the edge of the canvas.
    let _ = write!(
        body,
        "<text x=\"{:.1}\" y=\"{:.1}\" class=\"tag\">pixels to course end</text>",
        CHART_LEFT + 6.0,
        CHART_TOP + 10.0
    );
    for tick in 0..=CHART_X_TICKS {
        let frame = first_frame + span * tick / CHART_X_TICKS;
        let x = x_of(frame);
        let _ = write!(
            body,
            "<line x1=\"{x:.1}\" y1=\"{CHART_BOTTOM}\" x2=\"{x:.1}\" y2=\"{:.1}\" \
             class=\"grid\"/><text x=\"{x:.1}\" y=\"{:.1}\" class=\"tag mid\">{frame}</text>",
            CHART_BOTTOM + 5.0,
            CHART_BOTTOM + 18.0
        );
    }
    for milestone in report.milestones.iter().filter(|m| m.first_entry) {
        let x = x_of(milestone.frame);
        let _ = write!(
            body,
            "<line x1=\"{x:.1}\" y1=\"{CHART_TOP}\" x2=\"{x:.1}\" y2=\"{CHART_BOTTOM}\" \
             class=\"area\"/><text x=\"{:.1}\" y=\"{:.1}\" class=\"tag\">{}</text>",
            x + 3.0,
            CHART_TOP + 22.0,
            area_tag(milestone.context)
        );
    }

    let mut path = String::new();
    let mut marks = String::new();
    let mut previous: Option<&Smb1PathfindSample> = None;
    for sample in samples {
        let Some(distance) = sample.x_to_level_end else {
            continue;
        };
        let (x, y) = (x_of(sample.frame), y_of(distance));
        let _ = write!(
            path,
            "{}{x:.1} {y:.1}",
            if path.is_empty() { "M" } else { " L" }
        );
        if sample.escaping {
            let _ = write!(
                marks,
                "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"2.5\" class=\"escape\"/>"
            );
        }
        for (happened, class) in [
            (previous.is_some_and(|p| p.deaths < sample.deaths), "death"),
            (
                previous.is_some_and(|p| p.continues < sample.continues),
                "continue",
            ),
        ] {
            if happened {
                let _ = write!(
                    marks,
                    "<line x1=\"{x:.1}\" y1=\"{CHART_TOP}\" x2=\"{x:.1}\" \
                     y2=\"{CHART_BOTTOM}\" class=\"{class}\"/>"
                );
            }
        }
        previous = Some(sample);
    }
    // Both overlays go on before our own line, so ours is never hidden.
    let _ = write!(body, "{}", ghost_paths(report, &x_of, &y_of));
    let _ = write!(body, "<path class=\"goal\" d=\"{path}\"/>{marks}");
    body
}

/// Say whether the route still holds everything the search has reached.
fn unwound_note(report: &Smb1PathfindReport) -> String {
    match report.deepest_context {
        Some(deepest) if report.explored_areas > report.milestones.len() => format!(
            "The table is the route as it now stands, not everywhere the search has been. It has \
             reached {} areas and as deep as {}, and retreats have since unwound it back to {}. \
             Ground that has been given up is not progress, and counting it as though it were is \
             how a run that ends in 1-2 gets reported as reaching world 2.",
            report.explored_areas,
            area_label(deepest),
            report.milestones.len()
        ),
        _ => "The table is the route as it now stands; nothing has been unwound.".to_string(),
    }
}

/// Spell out an area for a reader.
///
/// `Display` writes `w1/a4/$60`, which is the key the artifacts are written
/// against and must not change. It is also read as "world 4" at a glance,
/// when it means world 1, area 4 — the 1-4 castle. Everything shown to a
/// person says which number is which.
fn area_label(context: Smb1AreaContext) -> String {
    format!(
        "world {} · area {} (${:02x})",
        context.world + 1,
        context.area_number,
        context.area_key
    )
}

/// The same, short enough for a label inside the chart.
fn area_tag(context: Smb1AreaContext) -> String {
    format!("W{} area {}", context.world + 1, context.area_number)
}

/// The reference's course profile and the geometric floor, per course.
///
/// Each is drawn from the frame we entered a course, not from the frame the
/// reference entered it, so the two curves start together and what separates
/// them is pace rather than how long each took to arrive.
///
/// The floor is the fastest the geometry allows — the course's length at
/// SMB1's top running speed — and no route reaches it, since it charges
/// nothing for jumping, waiting, entering a pipe or watching a flagpole. It
/// is a bound on the chart, not a target.
fn ghost_paths(
    report: &Smb1PathfindReport,
    x_of: &impl Fn(usize) -> f64,
    y_of: &impl Fn(u32) -> f64,
) -> String {
    let mut out = String::new();
    for milestone in report.milestones.iter().filter(|m| m.first_entry) {
        let start = milestone.frame;
        if let Some(ghost) = report.reference_ghosts.get(&milestone.context.to_string()) {
            let mut path = String::new();
            for (offset, left) in ghost {
                let _ = write!(
                    path,
                    "{}{:.1} {:.1}",
                    if path.is_empty() { "M" } else { " L" },
                    x_of(start.saturating_add(*offset)),
                    y_of(*left)
                );
            }
            if !path.is_empty() {
                let _ = write!(out, "<path class=\"ghost\" d=\"{path}\"/>");
            }
        }
        // The floor starts wherever the course starts and falls at SMB1's top
        // running speed until the course ends.
        if let Some(from) = milestone.x_to_level_end {
            let frames = usize::try_from(
                u64::from(from) * u64::from(SMB1_RUN_SPEED_DENOMINATOR)
                    / u64::from(SMB1_MAX_RUN_SPEED_SIXTEENTHS),
            )
            .unwrap_or(0);
            let _ = write!(
                out,
                "<path class=\"floor\" d=\"M{:.1} {:.1} L{:.1} {:.1}\"/>",
                x_of(start),
                y_of(from),
                x_of(start.saturating_add(frames)),
                y_of(0)
            );
        }
    }
    out
}

/// Describe how live the page is and when it last changed.
fn status_line(report: &Smb1PathfindReport) -> String {
    let snapshots = report.samples.len().div_ceil(FILM_INTERVAL_ROUNDS);
    if report.outcome != Smb1PathfindOutcome::InProgress {
        return format!(
            "finished - snapshot {snapshots} is the last; this page no longer updates."
        );
    }
    let elapsed = report.elapsed_ms / 1_000;
    let interval = (report.snapshot_interval_ms / 1_000).max(1);
    format!(
        "live - run {:06x}, snapshot {snapshots}, {elapsed}s in, a new one about every {interval}s",
        report.run_id
    )
}

/// Render the chart, its axes and the run's status as one standalone SVG.
///
/// The status belongs in here rather than in the page because the page no
/// longer reloads: only the images do, so anything that has to stay current
/// has to be inside one of them.
#[must_use]
pub fn render_chart(report: &Smb1PathfindReport) -> String {
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {CHART_WIDTH} {CHART_HEIGHT}\" \
role=\"img\" aria-label=\"Distance remaining in the current course against frames\"><style>\
.bg {{ fill:#111827; }} .goal {{ fill:none; stroke:#5eead4; stroke-width:2; }}\
.escape {{ fill:#fdba74; }} .grid {{ stroke:#374151; stroke-width:1; }}\
.area {{ stroke:#9ca3af; stroke-width:1; stroke-dasharray:3 3; }}\
.death {{ stroke:#fdba74; stroke-width:1.5; }}\
.ghost {{ fill:none; stroke:#c084fc; stroke-width:1.5; stroke-dasharray:5 4; opacity:0.85; }}\
.floor {{ fill:none; stroke:#64748b; stroke-width:1; stroke-dasharray:2 5; }}\
.continue {{ stroke:#5eead4; stroke-width:1.5; stroke-dasharray:2 2; }}\
.tag {{ fill:#9ca3af; font:10px ui-monospace,monospace; }}\
.tag.end {{ text-anchor:end; }} .tag.mid {{ text-anchor:middle; }}\
.status {{ fill:#e5e7eb; font:13px system-ui,sans-serif; }}\
</style><rect class=\"bg\" width=\"{CHART_WIDTH}\" height=\"{CHART_HEIGHT}\"/>\
<text x=\"4\" y=\"{status_y}\" class=\"status\">{status}</text>{body}</svg>",
        status_y = CHART_HEIGHT - 6.0,
        status = escape_xml(&status_line(report)),
        body = chart_body(report),
    )
}

/// Escape the few characters that cannot appear as XML text.
fn escape_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Seconds a live page waits before replacing itself.
const FILM_REFRESH_SECONDS: u32 = 2;

/// One row of the history table.
fn history_rows(report: &Smb1PathfindReport) -> String {
    let entries = report
        .milestones
        .iter()
        .filter(|milestone| milestone.first_entry)
        .collect::<Vec<_>>();
    let mut rows = String::new();
    for (index, entry) in entries.iter().enumerate() {
        // How long this area held the route, and what it bought: the next
        // entry ends it, or the run's current position does.
        let until = entries
            .get(index + 1)
            .map_or(report.frames, |next| next.frame);
        let ends_at = entries.get(index + 1).and_then(|next| next.x_to_game_end);
        let gained = match (entry.x_to_game_end, ends_at.or(report.final_x_to_game_end)) {
            (Some(from), Some(to)) => from.saturating_sub(to).to_string(),
            _ => "-".to_string(),
        };
        let deaths = entries
            .get(index + 1)
            .map_or(report.deaths, |next| next.deaths)
            .saturating_sub(entry.deaths);
        let reference = report
            .reference_frames
            .get(&entry.context.to_string())
            .copied();
        // Stated as a multiple of the reference's time with the direction
        // spelled out, because a bare percentage of a frame count reads as a
        // score and is understood backwards: fewer frames is faster.
        let pace = match reference {
            Some(theirs) if theirs > 0 => format!(
                "{:.2}x",
                f64::from(u32::try_from(until.saturating_sub(entry.frame)).unwrap_or(u32::MAX))
                    / f64::from(u32::try_from(theirs).unwrap_or(1).max(1))
            ),
            _ => "-".to_string(),
        };
        let _ = write!(
            rows,
            "<tr{}><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            if index + 1 == entries.len() {
                " class=\"now\""
            } else {
                ""
            },
            area_label(entry.context),
            entry.frame,
            until.saturating_sub(entry.frame),
            entry
                .x_to_level_end
                .map_or_else(|| "-".to_string(), |value| value.to_string()),
            entry
                .x_to_game_end
                .map_or_else(|| "-".to_string(), |value| value.to_string()),
            gained,
            deaths,
            reference.map_or_else(|| "-".to_string(), |frames| frames.to_string()),
            pace,
        );
    }
    rows
}

/// Frames this route and the reference each spent in the areas both entered.
///
/// Only shared areas are compared. A reference that took a different route
/// through the game has areas this one never saw and vice versa, and adding
/// those to either total would invent a comparison rather than make one.
/// The frame at which the reference still had `distance` of the game left.
///
/// The curve is sampled at area entries, so the answer is interpolated within
/// the leg that spans `distance`. Returns `None` when the reference never got
/// that far, which is the honest answer rather than an extrapolated one.
fn reference_frame_at(curve: &[(usize, u32)], distance: u32) -> Option<usize> {
    let first = curve.first()?;
    if distance >= first.1 {
        return Some(first.0);
    }
    for pair in curve.windows(2) {
        let ((from_frame, from_left), (to_frame, to_left)) = (pair[0], pair[1]);
        if distance <= from_left && distance >= to_left {
            let span = from_left.saturating_sub(to_left);
            if span == 0 {
                return Some(from_frame);
            }
            let through = u64::from(from_left.saturating_sub(distance));
            let frames = (to_frame.saturating_sub(from_frame)) as u64;
            return Some(from_frame + usize::try_from(through * frames / u64::from(span)).ok()?);
        }
    }
    None
}

/// How this route's time compares with the reference's at the same point.
///
/// Both are asked the same route-independent question — how long to get this
/// far — so the answer holds even when the two took different areas.
fn distance_pace(report: &Smb1PathfindReport) -> Option<(usize, usize)> {
    let reached = report.final_x_to_game_end?;
    let theirs = reference_frame_at(&report.reference_curve, reached)?;
    (theirs > 0).then_some((report.frames, theirs))
}

fn shared_pace(report: &Smb1PathfindReport) -> Option<(usize, usize)> {
    let entries = report
        .milestones
        .iter()
        .filter(|milestone| milestone.first_entry)
        .collect::<Vec<_>>();
    let mut ours = 0;
    let mut theirs = 0;
    for (index, entry) in entries.iter().enumerate() {
        let Some(reference) = report.reference_frames.get(&entry.context.to_string()) else {
            continue;
        };
        let until = entries
            .get(index + 1)
            .map_or(report.frames, |next| next.frame);
        ours += until.saturating_sub(entry.frame);
        theirs += reference;
    }
    (theirs > 0).then_some((ours, theirs))
}

/// Render one run as a page that is complete in itself.
///
/// Everything is inlined, and that is the point rather than an oversight. A
/// page on `file://` cannot fetch, and a cache-busting query there names a
/// file that does not exist, so no amount of scripting will pull fresh bytes
/// into a page that stays put: only replacing the document does. What makes a
/// replacement invisible is having nothing else to wait for — one document,
/// no subresources, the same dark ground underneath it and the picture at a
/// fixed size, so the browser paints the new one complete rather than
/// assembling it in view.
#[must_use]
pub fn render_film(report: &Smb1PathfindReport) -> String {
    let live = report.outcome == Smb1PathfindOutcome::InProgress;
    let screen = render_screen(report)
        .map(|png| crate::png::data_uri(&png))
        .unwrap_or_default();
    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">{refresh}\
<title>SMB1 pathfinder run</title><style>\
html {{ background:#0b1120; color-scheme:dark; }}\
body {{ margin:0; background:#0b1120; color:#e5e7eb; font:15px/1.55 system-ui,sans-serif; }}\
main {{ max-width:66rem; margin:auto; padding:1.25rem 1.25rem 3rem; }}\
h1 {{ margin:0 0 .75rem; font-size:1.3rem; border-bottom:1px solid #374151; padding-bottom:.4rem; }}\
.status {{ color:#9ca3af; margin:0 0 .9rem; }}\
.views {{ display:flex; gap:1rem; align-items:flex-start; flex-wrap:wrap; }}\
.screen {{ width:320px; height:300px; flex:0 0 auto; image-rendering:pixelated; \
 border:1px solid #374151; background:#000; }}\
.chart {{ flex:1 1 22rem; min-width:0; border:1px solid #374151; }}\
table {{ border-collapse:collapse; width:100%; margin-top:1.1rem; font-size:.9rem; }}\
th,td {{ border:1px solid #374151; padding:.32rem .55rem; text-align:left; }}\
td:first-child,th:first-child {{ white-space:nowrap; }}\
th {{ color:#9ca3af; font-weight:600; }}\
tr.now td {{ background:#111827; color:#5eead4; }}\
td:nth-child(n+2) {{ text-align:right; font-family:ui-monospace,monospace; }}\
.note {{ color:#9ca3af; font-size:.86rem; margin-top:.9rem; }}\
</style></head><body><main>\
<h1>SMB1 pathfinder run</h1>\
<p class=\"status\">{status} &middot; {frames} committed frames, {simulated} simulated \
({efficiency} per committed) &middot; deaths {deaths}, rollbacks {backtracks}, continues {continues}, area retries {restarts}</p>\
<p class=\"status\">{pace}</p>\
<div class=\"views\">\
<img class=\"screen\" width=\"320\" height=\"300\" alt=\"the game as the route currently has it\" \
src=\"{screen}\">\
<svg class=\"chart\" viewBox=\"0 0 {CHART_WIDTH} {CHART_HEIGHT}\" role=\"img\" \
aria-label=\"Distance remaining in the current course against frames\"><style>\
.goal {{ fill:none; stroke:#5eead4; stroke-width:2; }} .escape {{ fill:#fdba74; }}\
.grid {{ stroke:#374151; stroke-width:1; }}\
.area {{ stroke:#9ca3af; stroke-width:1; stroke-dasharray:3 3; }}\
.death {{ stroke:#fdba74; stroke-width:1.5; }}\
.ghost {{ fill:none; stroke:#c084fc; stroke-width:1.5; stroke-dasharray:5 4; opacity:0.85; }}\
.floor {{ fill:none; stroke:#64748b; stroke-width:1; stroke-dasharray:2 5; }}\
.continue {{ stroke:#5eead4; stroke-width:1.5; stroke-dasharray:2 2; }}\
.tag {{ fill:#9ca3af; font:10px ui-monospace,monospace; }}\
.tag.end {{ text-anchor:end; }} .tag.mid {{ text-anchor:middle; }}\
</style>{chart}</svg></div>\
<table><thead><tr><th>Area</th><th>Entered</th><th>Frames</th><th>To course end</th>\
<th>To game end</th><th>Gained</th><th>Deaths</th><th>Reference</th><th>vs ref</th></tr></thead><tbody>{rows}</tbody></table>\
<p class=\"note\">{unwound}</p>\
<p class=\"note\">A row runs from first entering that area to first entering the next, so it \
includes the end-of-level sequence and the transition into what follows — the flagpole or axe, the \
walk to the castle and the fanfare — and any deaths and retries in between. That is deliberate: \
those cost real time and vary with how the course was finished, so a level that stopped counting \
at the flagpole would understate it and would not be comparable between two routes that ended it \
differently. The reference is measured the same way.</p>\
<p class=\"note\">Read the per-area <em>vs ref</em> column with care where the two routes diverge: \
it compares whatever ground each spent that area on, so an area one route crosses whole and the \
other only enters before dropping into a pipe is not a like-for-like row. The whole-game figure \
above has no such gap, being matched on distance rather than on area.</p>\
<p class=\"note\">The teal line is distance remaining in the current course, on a fixed scale from \
zero to the longest course in the game. Behind it, dashed purple is the reference running the same \
course and dotted grey is the geometric floor — the course's length at SMB1's top running speed. \
Both start from the frame <em>we</em> entered the course, not the frame they did, so what separates \
the curves is pace rather than who arrived first. The floor charges nothing for jumping, waiting, \
entering a pipe or watching a flagpole, so no route reaches it; it is a bound, not a target. Orange \
dots are rounds spent escaping rather than chasing the goal; dashed grey marks a new area, solid \
orange a death, dashed teal a continue. {boundary}</p>\
</main></body></html>",
        refresh = if live {
            format!("<meta http-equiv=\"refresh\" content=\"{FILM_REFRESH_SECONDS}\">")
        } else {
            String::new()
        },
        unwound = unwound_note(report),
        status = status_line(report),
        frames = report.frames,
        simulated = report.simulated_frames,
        efficiency = report
            .simulated_frames
            .checked_div(report.frames.max(1))
            .unwrap_or(0),
        deaths = report.deaths,
        backtracks = report.backtracks,
        continues = report.continues,
        restarts = report.retries,
        pace = distance_pace(report).or_else(|| shared_pace(report)).map_or_else(
            || "No reference supplied; pass one to compare this route's pace against it.".to_string(),
            |(ours, theirs)| format!(
                "Whole game: this route needed {ours} frames to get as far as the reference was \
                 at frame {theirs} — {:.2}x its time, where under 1.00 is faster. Both are asked \
                 the same question, how long to reach this point, so the comparison holds even \
                 where the two take different areas. The reference's own objective still decides \
                 what beating it would be worth.",
                f64::from(u32::try_from(ours).unwrap_or(u32::MAX))
                    / f64::from(u32::try_from(theirs).unwrap_or(1).max(1))
            ),
        ),
        chart = chart_body(report),
        rows = history_rows(report),
        boundary = report.evidence_boundary,
    )
}

/// Encode a run's captured screen as a PNG.
#[must_use]
pub fn render_screen(report: &Smb1PathfindReport) -> Option<Vec<u8>> {
    report
        .screen
        .as_deref()
        .and_then(|rgb| crate::png::encode_rgb(SCREEN_WIDTH, SCREEN_HEIGHT, rgb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "diagnostic; searches RAM for SMB1's fractional vertical position; needs NES_SMB1_ROM"]
    fn find_the_vertical_position_remainder() {
        // The speed model is exact and the position model is not: the game
        // moves three pixels on a frame where the integer speed is minus four.
        // Something fractional carries between them. Rather than guess an
        // address, this watches every byte the game keeps and reports the ones
        // whose behaviour matches a carry — changing every airborne frame, and
        // wrapping on exactly the frames where the position moves one less
        // than the speed.
        const RUN_JUMP: u8 = ControllerButton::RIGHT | ControllerButton::B | ControllerButton::A;
        const RUN: u8 = ControllerButton::RIGHT | ControllerButton::B;
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new(
                "../../tests/fixtures/smb1-scenarios/world1-into-1-2-ending.nesreplay",
            ),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("route");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay).expect("start");
        let driver = FrameDriverConfig::after_boundary(20, 0).expect("phase");
        for input in &loaded.replay.inputs[startup..startup + 900] {
            run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, driver)
                .expect("replay");
        }
        let mut probe = machine.clone();
        run_frame_with_phase_unobserved(&mut probe, FrameInput::new(RUN, 0), 2_000_000, driver)
            .expect("release");
        // Frames where the position moved less than the speed, and frames
        // where it matched, recorded with the whole of RAM each time.
        let mut short_frames: Vec<Vec<u8>> = Vec::new();
        let mut exact_frames: Vec<Vec<u8>> = Vec::new();
        let mut last_y = i32::from(probe.peek_cpu(crate::smb1::PLAYER_Y));
        let (mut sum_speed, mut sum_moved) = (0_i32, 0_i32);
        for frame in 0..24 {
            let input = FrameInput::new(if frame < 16 { RUN_JUMP } else { RUN }, 0);
            run_frame_with_phase_unobserved(&mut probe, input, 2_000_000, driver).expect("frame");
            if probe.peek_cpu(crate::smb1::PLAYER_STATE) == 0 {
                continue;
            }
            let y = i32::from(probe.peek_cpu(crate::smb1::PLAYER_Y));
            let speed = i32::from(i8::from_ne_bytes([
                probe.peek_cpu(crate::smb1::PLAYER_Y_SPEED)
            ]));
            let moved = y - last_y;
            last_y = y;
            sum_speed += speed;
            sum_moved += moved;
            if speed == 0 {
                continue;
            }
            let ram: Vec<u8> = (0..0x0800).map(|a| probe.peek_cpu(a)).collect();
            if moved == speed {
                exact_frames.push(ram);
            } else {
                println!("frame {frame}: moved {moved} with speed {speed}");
                short_frames.push(ram);
            }
        }
        println!(
            "frames that moved short: {}, frames that moved exactly: {}",
            short_frames.len(),
            exact_frames.len()
        );
        println!("summed over the flight: speeds {sum_speed}, actual movement {sum_moved}");
        // A carry byte should hold a large value just before a short move.
        if let (Some(short), Some(exact)) = (short_frames.first(), exact_frames.first()) {
            let mut candidates = Vec::new();
            for address in 0..0x0800_usize {
                let (s, e) = (short[address], exact[address]);
                if s != e && s > 0xC0 {
                    candidates.push((address, s, e));
                }
            }
            println!("candidate carry bytes (high on a short frame):");
            for (address, s, e) in candidates.iter().take(20) {
                println!("  ${address:04x}: short={s:>3} exact={e:>3}");
            }
            println!("  ({} candidates)", candidates.len());
        }
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_closed_form_arc_reproduces_the_game_frame_by_frame_with_smb1() {
        // The whole case for a closed-form arc is that arithmetic can replace
        // emulating a maneuver. That is only worth anything if the arithmetic
        // is exact, so this checks it against the running game every frame of
        // a real jump, for several hold lengths — including one short enough
        // that the player never lands.
        const RUN_JUMP: u8 = ControllerButton::RIGHT | ControllerButton::B | ControllerButton::A;
        const RUN: u8 = ControllerButton::RIGHT | ControllerButton::B;
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new(
                "../../tests/fixtures/smb1-scenarios/world1-into-1-2-ending.nesreplay",
            ),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("route");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay).expect("start");
        let driver = FrameDriverConfig::after_boundary(20, 0).expect("phase");
        for input in &loaded.replay.inputs[startup..startup + 900] {
            run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, driver)
                .expect("replay");
        }
        for hold in [4_usize, 8, 16] {
            let mut probe = machine.clone();
            run_frame_with_phase_unobserved(&mut probe, FrameInput::new(RUN, 0), 2_000_000, driver)
                .expect("release");
            // The model is seeded from the game's first airborne frame rather
            // than from a frame chosen in advance: the launch speed comes from
            // a table indexed by horizontal speed, and the press takes effect
            // a frame after it is made. Seeding a frame early reads the
            // standing player and the model never leaves the ground.
            let mut model: Option<crate::smb1_route::Smb1Vertical> = None;
            // The button state at one frame moves the player on the next, the
            // same latch that makes the launch land a frame late. Stepping the
            // model with this frame's button instead of the previous one keeps
            // the jump alive exactly one frame too long.
            let mut previously_held = false;
            for frame in 0..hold.max(24) {
                let a_held = frame < hold;
                let input = FrameInput::new(if a_held { RUN_JUMP } else { RUN }, 0);
                run_frame_with_phase_unobserved(&mut probe, input, 2_000_000, driver)
                    .expect("frame");
                if probe.peek_cpu(crate::smb1::PLAYER_STATE) == 0 {
                    if model.is_some() {
                        break;
                    }
                    continue;
                }
                let Some(current) = model else {
                    model = Some(crate::smb1_route::Smb1Vertical {
                        y: i32::from(probe.peek_cpu(crate::smb1::PLAYER_Y)),
                        y_speed: i32::from(i8::from_ne_bytes([
                            probe.peek_cpu(crate::smb1::PLAYER_Y_SPEED)
                        ])),
                        force: u32::from(probe.peek_cpu(crate::smb1::PLAYER_Y_MOVE_FORCE)),
                    });
                    previously_held = a_held;
                    continue;
                };
                let stepped = current.step(previously_held);
                previously_held = a_held;
                model = Some(stepped);
                let model = stepped;
                let (game_y, game_speed, game_force) = (
                    i32::from(probe.peek_cpu(crate::smb1::PLAYER_Y)),
                    i32::from(i8::from_ne_bytes([
                        probe.peek_cpu(crate::smb1::PLAYER_Y_SPEED)
                    ])),
                    u32::from(probe.peek_cpu(crate::smb1::PLAYER_Y_MOVE_FORCE)),
                );
                // Speed and the force accumulator are reproduced exactly, and
                // that is the load-bearing half: it is what decides how long
                // the player stays up and therefore how far a jump carries.
                assert_eq!(
                    (model.y_speed, model.force),
                    (game_speed, game_force),
                    "hold {hold}, frame {frame}: vertical speed model diverged"
                );
                // Position is deliberately not asserted, because it is not
                // modelled and no bound on the error has been earned. SMB1
                // does not integrate the integer speed to move the player: a
                // measured arc moves three pixels on a frame where the speed
                // is minus four, and moves one pixel on frames where the speed
                // is zero, in both directions. Something fractional sits
                // between speed and position, and until it is read out of the
                // game rather than guessed at, a landing predicted from this
                // model would be wrong by about three pixels in ten frames of
                // flight — which is the difference between clearing a gap and
                // not.
                let _ = game_y;
            }
        }
    }

    #[test]
    #[ignore = "diagnostic; measures SMB1's jump arc from the running game; needs NES_SMB1_ROM"]
    fn measure_the_jump_arc() {
        const RUN_JUMP: u8 = ControllerButton::RIGHT | ControllerButton::B | ControllerButton::A;
        const RUN: u8 = ControllerButton::RIGHT | ControllerButton::B;
        // The horizon is bounded below by how long a jump takes to simulate.
        // A closed-form arc escapes that bound only if the arithmetic actually
        // reproduces the game, so the constants are read off the game rather
        // than recalled.
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new(
                "../../tests/fixtures/smb1-scenarios/world1-into-1-2-ending.nesreplay",
            ),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("route");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay).expect("start");
        let driver = FrameDriverConfig::after_boundary(20, 0).expect("phase");
        // Replay until the player is running along the ground.
        for input in &loaded.replay.inputs[startup..startup + 900] {
            run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, driver)
                .expect("replay");
        }
        for hold in [8_usize] {
            let mut probe = machine.clone();
            // SMB1's jump is edge-triggered: A must go from released to
            // pressed. Holding it from a frame where it was already down does
            // nothing at all, which is why the first attempt at this never
            // left the ground.
            run_frame_with_phase_unobserved(&mut probe, FrameInput::new(RUN, 0), 2_000_000, driver)
                .expect("release");
            let start_speed = probe.peek_cpu(crate::smb1::PLAYER_X_SPEED);
            println!("--- A held for {hold} frames, entry x-speed {start_speed:#04x} ---");
            let mut airborne = false;
            for frame in 0..64 {
                let input = if frame < hold {
                    FrameInput::new(RUN_JUMP, 0)
                } else {
                    FrameInput::new(RUN, 0)
                };
                run_frame_with_phase_unobserved(&mut probe, input, 2_000_000, driver)
                    .expect("frame");
                let state = probe.peek_cpu(crate::smb1::PLAYER_STATE);
                if state != 0 {
                    airborne = true;
                }
                if frame < 30 {
                    println!(
                        "  f{frame:>2} y={:>3} y_speed={:>4} force={:>3} state={state}",
                        probe.peek_cpu(crate::smb1::PLAYER_Y),
                        i8::from_ne_bytes([probe.peek_cpu(crate::smb1::PLAYER_Y_SPEED)]),
                        probe.peek_cpu(crate::smb1::PLAYER_Y_MOVE_FORCE)
                    );
                }
                if airborne && state == 0 {
                    println!("  landed at frame {frame}");
                    break;
                }
            }
        }
    }

    #[test]
    #[ignore = "diagnostic; reports what the gap scan actually sees on a real route; needs NES_SMB1_ROM"]
    fn report_what_the_gap_scan_sees() {
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new(
                "../../tests/fixtures/smb1-scenarios/world1-into-1-2-ending.nesreplay",
            ),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("route");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay).expect("start");
        let driver = FrameDriverConfig::after_boundary(20, 0).expect("phase");
        let (mut grounded, mut ground_known, mut gaps) = (0_usize, 0_usize, 0_usize);
        let mut charged = 0_usize;
        let mut first = Vec::new();
        for input in &loaded.replay.inputs[startup..] {
            if run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, driver).is_err() {
                break;
            }
            if machine.peek_cpu(crate::smb1::PLAYER_STATE) != 0 {
                continue;
            }
            grounded += 1;
            let world_x = (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8)
                | u32::from(machine.peek_cpu(crate::smb1::PLAYER_X));
            let feet = u32::from(machine.peek_cpu(crate::smb1::PLAYER_Y));
            if crate::smb1_route::ground_below(&machine, world_x, feet, BLOCK_STEP_PX * 2).is_some()
            {
                ground_known += 1;
            }
            if let Some(found) = gap_ahead(&machine, world_x, feet, 96) {
                gaps += 1;
                let cost = approach_cost(&machine, &Smb1FrameState::from_machine(&machine), 96);
                if cost > 0 && first.len() < 5 {
                    first.push((world_x, feet, found));
                }
                if cost > 0 {
                    charged += 1;
                }
            }
        }
        println!("grounded frames: {grounded}");
        println!("of those, ground under the player readable: {ground_known}");
        println!("of those, a gap found within 96px: {gaps}");
        println!("of those, approach_cost charged something: {charged}");
        for (x, y, found) in &first {
            println!("  at world_x={x} feet={y}: {found:?}");
        }
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_gap_scan_terminates_even_where_the_buffer_wraps_with_smb1() {
        // The collision buffer maps a world position to a column modulo its
        // width, so a scan past the pages the game holds wraps and keeps
        // answering instead of running out. Unbounded, this ran for seven
        // hours against a 420-second deadline, because a deadline checked
        // between rounds cannot end a round that never finishes.
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        for lookahead in [0_u32, 16, 96, 4_096] {
            let found = gap_ahead(&machine, 0x0080, 400, lookahead);
            if let Some((distance, width)) = found {
                assert!(distance <= lookahead, "edge past the window it was given");
                assert!(
                    width <= lookahead.saturating_add(BLOCK_STEP_PX),
                    "width unbounded"
                );
            }
        }
    }

    #[test]
    fn a_retreat_steps_back_thirty_frames_at_a_time() {
        // Checkpoints every eight frames, the newest at frame 80.
        let lens: Vec<usize> = (0..=10).map(|n| n * 8).collect();
        // First retreat: thirty frames back from 80 is 50, so everything at
        // or before frame 48 survives — seven checkpoints.
        assert_eq!(checkpoints_kept(&lens, 80, 30), 7);
        // Second: sixty back is 20, leaving those at or before 16.
        assert_eq!(checkpoints_kept(&lens, 80, 60), 3);
        // A retreat always moves: asking for zero still drops the newest.
        assert_eq!(checkpoints_kept(&lens, 80, 0), lens.len() - 1);
        assert_eq!(checkpoints_kept(&[], 80, 30), 0);
    }

    #[test]
    fn a_retreat_past_the_oldest_checkpoint_empties_the_history() {
        // Emptying is what triggers the commit re-alignment that breaks a
        // deterministic loop; a floor of one checkpoint disables it and the
        // search re-plans from the same place until the run stalls.
        let lens = [100_usize, 132, 164];
        assert_eq!(checkpoints_kept(&lens, 164, 30), 2);
        assert_eq!(checkpoints_kept(&lens, 164, 60), 1);
        assert_eq!(checkpoints_kept(&lens, 164, 90), 0);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_first_pass_at_a_course_searches_exactly_as_before_with_smb1() {
        // The whole safety argument for retries is that they cost nothing on
        // the courses the search already solves, and that rests on retry zero
        // being seed zero and seed zero adding nothing at all.
        assert_eq!(attempt_seed(0, ATTEMPT_JITTER_PX), (0, 0));
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        assert_eq!(jitter(0, ATTEMPT_JITTER_PX, &machine), 0);
        // Switching the spread off restores the old search without touching
        // the retry budget, and it has to do so at the source rather than only
        // where the jitter is applied. Clamping the product up to a floor of
        // one made a disabled option give every retry a one-pixel spread, and
        // the test that was here missed it by calling `jitter` directly with a
        // zero spread instead of asking `attempt_seed` for one.
        for retry in 0..6 {
            assert_eq!(
                attempt_seed(retry, 0),
                (0, 0),
                "a configured spread of zero must stay zero at retry {retry}"
            );
        }
        assert_eq!(jitter(attempt_seed(3, ATTEMPT_JITTER_PX).0, 0, &machine), 0);
    }

    #[test]
    fn later_retries_widen_the_spread_and_stay_bounded() {
        // A retry that failed at one spread has shown that spread was not
        // enough, so the spread grows — and it is capped, because jitter wide
        // enough to outrank real ground would stop being a tie-break and start
        // being the objective.
        let spreads: Vec<u32> = (0..12)
            .map(|retry| attempt_seed(retry, ATTEMPT_JITTER_PX).1)
            .collect();
        assert_eq!(spreads[0], 0);
        assert!(
            spreads[1..].windows(2).all(|pair| pair[1] >= pair[0]),
            "spread must not shrink as attempts are spent: {spreads:?}"
        );
        assert!(
            spreads
                .iter()
                .all(|spread| *spread <= MAX_ATTEMPT_JITTER_PX),
            "spread must stay bounded: {spreads:?}"
        );
        // Distinct retries get distinct seeds, or two of them would search
        // identically and the second would be wasted.
        let seeds: std::collections::BTreeSet<u64> = (1..12)
            .map(|retry| attempt_seed(retry, ATTEMPT_JITTER_PX).0)
            .collect();
        assert_eq!(seeds.len(), 11);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn jitter_is_a_reproducible_hash_within_its_stated_bound_with_smb1() {
        // Reproducible, because an emitted route has to replay; bounded,
        // because the objective is pixels scaled by 1,024 and jitter is only
        // allowed to reorder branches that were within a few pixels.
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        let (seed, spread) = attempt_seed(2, ATTEMPT_JITTER_PX);
        let once = jitter(seed, spread, &machine);
        assert_eq!(once, jitter(seed, spread, &machine));
        assert!(
            once < u64::from(spread) * 1_024,
            "jitter {once} exceeded its spread of {spread} pixels"
        );
    }

    #[test]
    fn the_linear_schedule_grows_by_thirty_when_selected() {
        let mut frames = REWIND_BACKOFF_FRAMES;
        let mut schedule = Vec::new();
        for _ in 0..5 {
            schedule.push(frames);
            frames = frames.saturating_add(REWIND_BACKOFF_FRAMES);
        }
        assert_eq!(schedule, vec![30, 60, 90, 120, 150]);
    }

    #[test]
    fn the_reference_is_read_at_the_point_the_route_actually_reached() {
        // Descending distance against ascending frames, as a real route gives.
        let curve = [(0_usize, 1_000_u32), (100, 800), (300, 200)];
        // Before the reference started moving, and exactly on a sample.
        assert_eq!(reference_frame_at(&curve, 1_000), Some(0));
        assert_eq!(reference_frame_at(&curve, 1_200), Some(0));
        assert_eq!(reference_frame_at(&curve, 800), Some(100));
        // Halfway through the first leg by distance is halfway by frame.
        assert_eq!(reference_frame_at(&curve, 900), Some(50));
        // A leg that is 600px over 200 frames: 200px in is a third of it.
        assert_eq!(reference_frame_at(&curve, 600), Some(166));
        // Past where the reference ever got, no answer is invented.
        assert_eq!(reference_frame_at(&curve, 100), None);
        assert_eq!(reference_frame_at(&[], 100), None);
    }

    #[test]
    fn a_stalled_leg_reports_its_start_rather_than_dividing_by_zero() {
        let curve = [(0_usize, 500_u32), (900, 500), (1_000, 100)];
        assert_eq!(reference_frame_at(&curve, 500), Some(0));
    }
    use nes_core::LegalityMode;

    #[test]
    fn the_palette_contains_no_impossible_controller_masks() {
        for action in default_palette() {
            assert!(
                LegalityMode::PHYSICAL_CONTROLLER.is_valid(action.buttons),
                "palette mask {:#04x} is not physically possible",
                action.buttons
            );
            assert!(action.steps >= 1, "an action must last at least one step");
        }
    }

    /// One bounded run, shared by every test that needs it. Booting SMB1 and
    /// planning even a few hundred frames is the expensive part of this
    /// module's suite; running it once keeps the whole suite quick.
    fn short_run() -> &'static Smb1PathfindRun {
        static RUN: std::sync::OnceLock<Smb1PathfindRun> = std::sync::OnceLock::new();
        RUN.get_or_init(build_short_run)
    }

    fn build_short_run() -> Smb1PathfindRun {
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        let config = Smb1PathfindConfig {
            beam_width: 8,
            horizon: 6,
            commit: 3,
            max_frames: 420,
            ..Smb1PathfindConfig::default()
        };
        pathfind_smb1(machine, &map, &config, |_| {}).expect("bounded pathfinder run")
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_bounded_run_boots_the_game_and_walks_toward_the_goal_with_smb1() {
        let run = short_run();
        assert_ne!(run.report.outcome, Smb1PathfindOutcome::BootFailed);
        let start = run
            .report
            .milestones
            .first()
            .expect("the run reached at least one mapped area");
        assert_eq!(start.context.to_string(), "w1/a0/$25");
        // Standing still would leave the distance where it started. Anything
        // less means the route actually moved toward the goal.
        assert!(
            run.report.final_x_to_game_end < start.x_to_game_end,
            "run made no ground: {:?} -> {:?}",
            start.x_to_game_end,
            run.report.final_x_to_game_end
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn resuming_a_route_keeps_it_and_continues_from_its_end_with_smb1() {
        // Resuming has to be exact: the continued run replays the prefix from
        // the same pristine power-on, so the emitted route must still be one
        // self-contained replay whose opening frames are the prefix verbatim.
        let base = short_run();
        let prefix = &base.inputs[..250];
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 machine");
        let config = Smb1PathfindConfig {
            beam_width: 8,
            horizon: 6,
            commit: 3,
            max_frames: 340,
            ..Smb1PathfindConfig::default()
        };
        let resumed = pathfind_smb1_from(
            machine,
            prefix,
            &map,
            &config,
            |_| {},
            |_| {},
            |_, _| Ok(()),
        )
        .expect("resumed pathfinder run");
        assert_eq!(&resumed.inputs[..250], prefix);
        assert!(resumed.inputs.len() > prefix.len());
    }

    #[test]
    fn a_plateau_is_held_at_its_far_end_not_its_start() {
        // The goal distance is flat across a flagpole sequence and the castle
        // that follows. Retention that replaces only on a strict improvement
        // keeps the earliest point on such a plateau, so a run that crosses
        // one and then retreats loses every frame it held on it. Protecting
        // this at shutdown alone is too late: by then the route has moved.
        const HELD: u32 = 90_000;
        let route: Vec<FrameInput> = (0..10).map(|_| FrameInput::new(0, 0)).collect();
        let (shorter, longer) = (&route[..6], &route[..]);

        // A strict improvement always replaces, extension or not.
        assert!(replaces_retained_route(longer, shorter, HELD - 1, HELD));
        assert!(replaces_retained_route(shorter, longer, HELD - 1, HELD));
        // Equal and extending: the far end of the plateau.
        assert!(replaces_retained_route(longer, shorter, HELD, HELD));
        // Equal but not an extension: a different branch that happens to
        // measure the same. Holding a route is worth more than swapping it
        // for an unrelated one of equal merit.
        let diverged: Vec<FrameInput> = (0..12).map(|_| FrameInput::new(1, 0)).collect();
        assert!(!replaces_retained_route(&diverged, shorter, HELD, HELD));
        // Equal and shorter, which is what a retreat leaves behind.
        assert!(!replaces_retained_route(shorter, longer, HELD, HELD));
        // Worse never replaces.
        assert!(!replaces_retained_route(longer, shorter, HELD + 1, HELD));
    }

    #[test]
    fn an_unmeasured_branch_never_displaces_a_measured_route() {
        // A retry deliberately diverges from the route it retreated from, and
        // a transition is unmapped for about 164 frames. A run that ends
        // inside a transition on a diverged branch therefore has no
        // measurement for where it is, while the retained route has one.
        //
        // The retained route is what it emits, and that is the contract rather
        // than a gap in it. The diverged branch may be further along and there
        // is nothing available to say so; trading a route whose distance was
        // measured for one whose was not is how a reach claim stops meaning
        // anything. Retention would already have taken the diverged branch the
        // moment it measured better, so what is refused here is only the case
        // where it never did.
        const HELD: u32 = 90_000;
        let retained: Vec<FrameInput> = (0..8).map(|_| FrameInput::new(0, 0)).collect();
        let diverged: Vec<FrameInput> = (0..12).map(|_| FrameInput::new(1, 0)).collect();
        assert!(!keeps_current_route(
            &diverged, &retained, None, HELD, false
        ));
        assert!(!replaces_retained_route(&diverged, &retained, HELD, HELD));
        // The same branch does win the moment it measures better, which is
        // what keeps the refusal above from costing anything real.
        assert!(replaces_retained_route(
            &diverged,
            &retained,
            HELD - 1,
            HELD
        ));
    }

    #[test]
    fn a_run_ending_inside_a_transition_keeps_the_frames_it_earned() {
        // A transition is unmapped for about 164 frames. A run whose budget
        // expires inside one ends somewhere the map cannot price, and rolling
        // that back to the last mapped position discards exactly the frames
        // that carried the route through a flagpole or a pipe.
        const HELD: u32 = 90_000;
        let route: Vec<FrameInput> = (0..10).map(|_| FrameInput::new(0, 0)).collect();
        let (shorter, longer) = (&route[..6], &route[..]);

        // Unmapped, safe, and extending the retained route: keep it.
        assert!(keeps_current_route(longer, shorter, None, HELD, false));
        // Mapped and further on: keep it.
        assert!(keeps_current_route(
            longer,
            shorter,
            Some(HELD - 1),
            HELD,
            false
        ));
        // Mapped and equal, which is the plateau case: the walk to a flagpole,
        // the flagpole sequence and the castle are all one distance, and
        // retention keeps the earliest route at any distance. Requiring strictly
        // better would roll the run back to the start of the plateau it ended on.
        assert!(keeps_current_route(
            longer,
            shorter,
            Some(HELD),
            HELD,
            false
        ));
        // Mapped and behind — a death, or a transition that went backwards.
        assert!(!keeps_current_route(
            longer,
            shorter,
            Some(HELD + 1),
            HELD,
            false
        ));
        // About to be lost: never leave a route in a death.
        assert!(!keeps_current_route(longer, shorter, None, HELD, true));
        // Unwound by a retreat, so it no longer extends the retained route.
        assert!(!keeps_current_route(shorter, longer, None, HELD, false));
        // Same length is not further along.
        assert!(!keeps_current_route(longer, longer, None, HELD, false));
        // A different route of the same length is not an extension either.
        let diverged: Vec<FrameInput> = (0..10).map(|_| FrameInput::new(1, 0)).collect();
        assert!(!keeps_current_route(&diverged, shorter, None, HELD, false));
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_best_distance_is_never_worse_than_the_final_one_with_smb1() {
        // `best` is taken over the area boundaries and the position the route
        // ends at. Boundaries alone miss every pixel gained inside the last
        // area, which showed up as a report claiming a best of 86,968 beside
        // a final of 85,623 — a field named "best" that was worse than the one
        // next to it.
        assert_eq!(best_distance(&[], Some(85_623)), Some(85_623));
        assert_eq!(best_distance(&[], None), None);
        // A run ending inside a transition has no final distance at all, so
        // without the retained route's own distance the report would fall back
        // to the area boundaries and again claim a best worse than the route
        // it emits.
        assert_eq!(best_distance(&[], [91_992, 84_942]), Some(84_942));
        // A route that wins reached the axe, so its best is zero however far
        // away the last area boundary it crossed was. Inferring it from the
        // retained candidate instead would leave a finished game reporting a
        // non-zero best whenever a retry had diverged from that candidate.
        assert_eq!(best_distance(&[], [0]), Some(0));
        let run = short_run();
        let (best, final_distance) = (
            run.report.best_x_to_game_end,
            run.report.final_x_to_game_end,
        );
        if let (Some(best), Some(reached)) = (best, final_distance) {
            assert!(
                best <= reached,
                "best {best} is worse than the final {reached}"
            );
        }
    }

    #[test]
    fn a_death_that_advances_the_game_is_recognised() {
        // Positive cases first: without them an implementation that always
        // answered "nothing here" would pass, which is exactly the shape of
        // detector that loses the thing it exists to catch.
        //
        // The flagpole-glitch shape: the death and the advance land on the
        // same frame. Compared against where the game was before that frame,
        // so it is seen rather than missed.
        let same_frame = [(false, (0, 0)), (true, (0, 1))];
        assert_eq!(death_warps(&same_frame), vec![(1, 1, (0, 0), (0, 1))]);

        // And the advance resolving some frames after the death.
        let later = [
            (false, (0, 2)),
            (true, (0, 2)),
            (false, (0, 2)),
            (false, (0, 3)),
        ];
        assert_eq!(death_warps(&later), vec![(1, 3, (0, 2), (0, 3))]);
        // A new world counts as well as a later area.
        let world = [(false, (0, 4)), (true, (0, 4)), (false, (1, 0))];
        assert_eq!(death_warps(&world), vec![(1, 2, (0, 4), (1, 0))]);

        // Every one in the watched stretch, not just the first: the caller
        // keeps one record per distinct pair, so stopping at the first would
        // let a pair already recorded hide a new one behind it. Two records
        // need two deaths — the flag is a death on that observation.
        let twice = [
            (false, (0, 2)),
            (true, (0, 2)),
            (false, (0, 3)),
            (true, (0, 3)),
            (false, (0, 4)),
        ];
        assert_eq!(
            death_warps(&twice),
            vec![(1, 2, (0, 2), (0, 3)), (3, 4, (0, 3), (0, 4))]
        );
        // And one death followed by ordinary progress is one record at most,
        // not a fabricated string of them: a life once lost stays lost.
        let one_death_then_progress = [
            (false, (0, 2)),
            (true, (0, 2)),
            (false, (0, 3)),
            (false, (0, 4)),
            (false, (1, 0)),
        ];
        assert_eq!(
            death_warps(&one_death_then_progress),
            vec![(1, 2, (0, 2), (0, 3))]
        );

        // Negatives: the ordinary death restarts the area it happened in.
        assert_eq!(death_warps(&[(false, (0, 2)), (true, (0, 2))]), vec![]);
        // An advance with no death anywhere is an ordinary level completion.
        assert_eq!(death_warps(&[(false, (0, 2)), (false, (0, 3))]), vec![]);
        // An advance *before* a later unrelated death is not a death warp,
        // which is the false positive an end-to-end comparison would make.
        let completed_then_died = [(false, (0, 2)), (false, (0, 3)), (true, (0, 3))];
        assert_eq!(death_warps(&completed_then_died), vec![]);
        // Going backwards is not a warp forward.
        assert_eq!(death_warps(&[(false, (1, 0)), (true, (0, 4))]), vec![]);
        assert_eq!(death_warps(&[]), vec![]);
        // A death and an advance on the very first observation have nothing
        // to be compared against, so the caller has to supply the state
        // before the commit ran — `death_warps_from` does, and this is what
        // goes wrong if it stops.
        assert_eq!(death_warps(&[(true, (0, 1))]), vec![]);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM, NES_SMB1_REPLAY"]
    fn a_converted_movie_resumes_where_it_really_is_with_smb1() {
        // A movie converted from FCEUX carries a reset-held prelude: its
        // leading frames advance the PPU while the CPU is still in reset.
        // Replayed as ordinary input they shift everything after them, and the
        // route quietly becomes a different playthrough — every resume past a
        // warp reported `boot_failed` in 1-1, which is why every scenario in
        // this repository lives in worlds one and two.
        //
        // Both halves are checked here, so the test carries its own proof:
        // honouring the contract lands in world 8, ignoring it does not.
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            &rom_paths::smb1_replay(),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("canonical RTA-rules replay");
        let startup = usize::from(loaded.replay.header.startup_frame_count);
        assert_eq!(startup, 2, "the fixture is the one with a prelude");
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        // Deep into world 8, and only a few frames of search past it: what is
        // under test is where the prefix arrives, not what the search does.
        let taken = 17_000;
        let prefix = &loaded.replay.inputs[..taken];

        let world_reached = |resume_startup_frames: usize| {
            let config = Smb1PathfindConfig {
                beam_width: 4,
                horizon: 4,
                commit: 2,
                settle_frames: 0,
                max_frames: taken + 30,
                resume_startup_frames,
                ..Smb1PathfindConfig::default()
            };
            let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
            let run = pathfind_smb1_from(
                machine,
                prefix,
                &map,
                &config,
                |_| {},
                |_| {},
                |_, _| Ok(()),
            )
            .expect("resumed run");
            run.report.final_context.map(|context| context.world)
        };

        assert_eq!(
            world_reached(startup),
            Some(7),
            "honouring the prelude has to arrive in world 8, where the movie actually is"
        );
        assert_ne!(
            world_reached(0),
            Some(7),
            "ignoring the prelude has to be visibly wrong, or this guard proves nothing"
        );
    }

    /// What simulating the whole default candidate family costs, in frames:
    /// eight back-offs by six jump offsets by two hop-out modes, each
    /// `2 * backoff + 72` frames long.
    fn family_cost() -> usize {
        (RUN_UP_BACKOFF_STEP..=RUN_UP_BACKOFF_FRAMES)
            .step_by(RUN_UP_BACKOFF_STEP)
            .map(|backoff| RUN_UP_JUMP_OFFSETS.len() * 2 * (2 * backoff + RUN_UP_APPROACH_MARGIN))
            .sum()
    }

    #[test]
    #[ignore = "diagnostic; counts how candidate endings resolve; needs NES_SMB1_ROM"]
    fn count_candidate_endings() {
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new(
                "../../tests/fixtures/smb1-scenarios/world2-1-piranha-pipes.nesreplay",
            ),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("pocket route");
        let config = Smb1PathfindConfig {
            run_up_backoff_frames: RUN_UP_BACKOFF_FRAMES,
            ..Smb1PathfindConfig::default()
        };
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("rom");
        machine.reset_pristine_with_ram_init(RamInitMode::Zero);
        for input in &loaded.replay.inputs {
            run_frame_with_phase_unobserved(
                &mut machine,
                *input,
                config.instruction_limit_per_frame,
                config.frame_driver,
            )
            .expect("prefix");
        }
        let lives_before = machine.peek_cpu(NUMBER_OF_LIVES);
        let (mut alive, mut fatal_after, mut dead_at_end) = (0, 0, 0);
        for backoff in
            (RUN_UP_BACKOFF_STEP..=config.run_up_backoff_frames).step_by(RUN_UP_BACKOFF_STEP)
        {
            for jump_at in RUN_UP_JUMP_OFFSETS {
                for hop_out in [false, true] {
                    let inputs = run_up_inputs(backoff, jump_at, hop_out);
                    let mut end = machine.clone();
                    for input in &inputs {
                        run_frame_with_phase_unobserved(
                            &mut end,
                            *input,
                            config.instruction_limit_per_frame,
                            config.frame_driver,
                        )
                        .expect("candidate");
                    }
                    let dying_at_end =
                        end.peek_cpu(NUMBER_OF_LIVES) < lives_before || is_dying(&end);
                    let mut resolved = end.clone();
                    let mut settled = 0;
                    while settled < RUN_UP_RESOLVE_FRAMES
                        && !is_dying(&resolved)
                        && (resolved.peek_cpu(crate::smb1::PLAYER_STATE) != 0
                            || resolved.peek_cpu(crate::smb1::PLAYER_Y_HIGH) >= BELOW_LEVEL_PAGE)
                    {
                        run_frame_with_phase_unobserved(
                            &mut resolved,
                            FrameInput::new(0, 0),
                            config.instruction_limit_per_frame,
                            config.frame_driver,
                        )
                        .expect("resolve");
                        settled += 1;
                    }
                    let dying_after =
                        resolved.peek_cpu(NUMBER_OF_LIVES) < lives_before || is_dying(&resolved);
                    if dying_at_end {
                        dead_at_end += 1;
                    } else if dying_after {
                        fatal_after += 1;
                    } else {
                        alive += 1;
                    }
                }
            }
        }
        println!(
            "COUNTS alive={alive} fatal_only_after_resolve={fatal_after} dead_at_end={dead_at_end}"
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_solver_finds_a_maneuver_out_of_the_pocket_with_smb1() {
        // Drives the real solve — the same `best_run_up` the run calls —
        // rather than re-implementing the enumeration beside it, so the
        // acceptance rule, the fatal-candidate rejection and the frame
        // accounting cannot drift away from what ships.
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new(
                "../../tests/fixtures/smb1-scenarios/world2-1-piranha-pipes.nesreplay",
            ),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("a route that ends in 2-1's pocket");
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        // Explicitly on: the library default is off, and the command line is
        // what turns it on for a real run.
        let config = Smb1PathfindConfig {
            run_up_backoff_frames: RUN_UP_BACKOFF_FRAMES,
            ..Smb1PathfindConfig::default()
        };
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        machine.reset_pristine_with_ram_init(RamInitMode::Zero);
        for input in &loaded.replay.inputs {
            run_frame_with_phase_unobserved(
                &mut machine,
                *input,
                config.instruction_limit_per_frame,
                config.frame_driver,
            )
            .expect("replaying the route into the pocket");
        }
        let baseline = map
            .distance_for_machine(&machine)
            .and_then(|distance| distance.x_to_game_end)
            .expect("the pocket is inside a mapped area");

        let (best, spent) = best_run_up(&machine, &map, &config, usize::MAX).expect("solving");
        let (inputs, ended, resolved, reached) = best.expect(
            "the route is flush against 2-1's pipe and no run-up in the family got past it",
        );
        assert!(spent > 0, "the candidates it simulated have to be billed");
        assert!(
            reached + RUN_UP_GAIN <= baseline,
            "a maneuver was accepted that gains {} pixels, under the {RUN_UP_GAIN} required",
            baseline.saturating_sub(reached)
        );
        // Alive, by the death test rather than a life counter: SMB1 runs a
        // death sequence before the life is deducted. Checked on the machine
        // acceptance actually resolves — landed and above the level, so
        // resolving is a no-op here and the two are the same state. That is
        // itself worth asserting: it is why every candidate in the measured
        // sweep added exactly zero resolve frames.
        // This maneuver ends in the air — it is going down a pipe — so the
        // resolution is not a formality here: it is the thing that separates
        // this from a fall. Acceptance is judged on the resolved state, and
        // that is what is asserted.
        assert_ne!(
            ended.peek_cpu(crate::smb1::PLAYER_STATE),
            0,
            "the escape from this pocket ends airborne; if it stops doing so \
             the resolution below is no longer being exercised"
        );
        assert!(
            !is_dying(&resolved),
            "a maneuver that resolves into a death sequence must never be accepted"
        );
        assert!(
            spent > family_cost(),
            "an airborne ending has to cost resolve frames beyond the family"
        );
        assert_eq!(
            family_cost(),
            17_280,
            "the family's cost is fixed and known"
        );
        // And deliberately *not* the search's wider danger test. The maneuver
        // that gets out of 2-1's pocket goes down a pipe, which puts the
        // player below the level page — the same condition as falling into a
        // pit. Judging a candidate by that threw this one away and committed a
        // worse one that still cleared the gain, 84,941 against 83,982, and
        // cost the reach suite a row.
        assert!(
            in_danger(&ended),
            "the escape from this pocket is a pipe entry; if that stops being \
             true the distinction this test is guarding no longer has a case"
        );
        // The bar is the wall itself: 84,942 is where the search gets to on
        // its own and then stands for thirteen rounds. Walking left inside a
        // well only reaches the other wall.
        assert!(
            reached + RUN_UP_GAIN <= 84_942,
            "the maneuver reaches {reached}, no better than the 84,942 the search already stands at"
        );
        // Replaying what would be committed has to arrive where it claims.
        let mut replayed = machine.clone();
        for input in &inputs {
            run_frame_with_phase_unobserved(
                &mut replayed,
                *input,
                config.instruction_limit_per_frame,
                config.frame_driver,
            )
            .expect("replaying the maneuver");
        }
        assert_eq!(
            map.distance_for_machine(&replayed)
                .and_then(|distance| distance.x_to_game_end),
            Some(reached),
            "the maneuver does not reproduce the distance it was accepted for"
        );

        // Off is off: no candidate simulated, nothing found.
        let (none, unspent) =
            best_run_up(&machine, &map, &Smb1PathfindConfig::default(), usize::MAX)
                .expect("solving with the library default");
        assert!(
            none.is_none() && unspent == 0,
            "the library default has to be off and spend nothing"
        );

        // And a budget with no room for a maneuver commits none of one.
        let (cramped, _) = best_run_up(&machine, &map, &config, 8).expect("solving with no room");
        assert!(
            cramped.is_none(),
            "a maneuver longer than the frames left must not be chosen"
        );
    }

    #[test]
    fn a_run_up_backs_off_then_presses_jump_once() {
        // The maneuver is the whole point, so its shape is checked rather
        // than assumed: back off with Run held, turn and accelerate, and press
        // A as a real edge. A held from before the turn is a button SMB1
        // ignores, and a run-up that never leaves the ground is the failure
        // this is trying to end.
        let inputs = run_up_inputs(24, 8, false);
        assert_eq!(inputs.len(), 24 + 24 + RUN_UP_APPROACH_MARGIN);
        let left = ControllerButton::LEFT | ControllerButton::B;
        let right = ControllerButton::RIGHT | ControllerButton::B;
        assert!(
            inputs[..24].iter().all(|input| input.port1 == left),
            "the back-off has to hold Left with Run"
        );
        assert!(
            inputs[..24]
                .iter()
                .all(|input| input.port1 & ControllerButton::A == 0),
            "A during the back-off would spend the jump before the run-up"
        );
        // The approach starts at 24; the jump is pressed 8 frames into it.
        assert_eq!(inputs[24].port1, right);
        assert_eq!(inputs[24 + 7].port1, right);
        assert_eq!(inputs[24 + 8].port1, right | ControllerButton::A);
        assert_eq!(
            inputs[24 + 8 + RUN_UP_JUMP_HOLD - 1].port1,
            right | ControllerButton::A
        );
        assert_eq!(inputs[24 + 8 + RUN_UP_JUMP_HOLD].port1, right);
        // Exactly one press, so the arc is one jump rather than a stutter.
        let presses = inputs
            .windows(2)
            .filter(|pair| {
                pair[0].port1 & ControllerButton::A == 0 && pair[1].port1 & ControllerButton::A != 0
            })
            .count();
        assert_eq!(presses, 1, "a run-up presses jump once");

        // Hopping out of a well is a second press, and it has to release
        // before the turn or the approach jump is a button already held —
        // which SMB1 reads as no jump at all. The shortest back-off is the
        // case that exposes it.
        let hopped = run_up_inputs(RUN_UP_BACKOFF_STEP, 0, true);
        let jumps = |inputs: &[FrameInput]| {
            inputs
                .windows(2)
                .filter(|pair| {
                    pair[0].port1 & ControllerButton::A == 0
                        && pair[1].port1 & ControllerButton::A != 0
                })
                .count()
        };
        assert_eq!(hopped[0].port1, left | ControllerButton::A);
        assert_eq!(
            hopped[RUN_UP_BACKOFF_STEP - 1].port1,
            left,
            "the hop has to be released before the turn"
        );
        assert_eq!(
            hopped[RUN_UP_BACKOFF_STEP].port1,
            right | ControllerButton::A,
            "and the approach jump is then a real press"
        );
        assert_eq!(jumps(&hopped), 1, "one press after the opening hop");
        // A long back-off leaves the hop its full arc.
        let long = run_up_inputs(96, 16, true);
        assert_eq!(long[RUN_UP_JUMP_HOLD - 1].port1, left | ControllerButton::A);
        assert_eq!(long[RUN_UP_JUMP_HOLD].port1, left);
    }

    #[test]
    fn pinned_is_standing_still_and_not_dying() {
        // The signature is taken from the round record — pinned at world-X
        // 2066 across fifteen committed rounds without moving a pixel, zero
        // deaths, zero rollbacks — because a stall *with* deaths is a hazard
        // and the rest of the ladder is built for those.
        let sample = |world_x, deaths, backtracks| Smb1PathfindSample {
            frame: 0,
            context: None,
            world_x,
            player_y: 0,
            x_to_level_end: None,
            x_to_game_end: None,
            escaping: false,
            commit: 0,
            frontier: 0,
            lives: 3,
            deaths,
            backtracks,
            continues: 0,
        };
        let mut state_samples: Vec<Smb1PathfindSample> =
            (0..PINNED_ROUNDS).map(|_| sample(2066, 0, 0)).collect();
        assert!(pinned_samples(&state_samples));
        // Player_y swinging through a jump arc is not movement; only X counts.
        state_samples[2].player_y = 176;
        assert!(pinned_samples(&state_samples));
        // A few pixels of drift is still standing still.
        state_samples[3].world_x = 2066 + PINNED_PIXELS;
        assert!(pinned_samples(&state_samples));
        // Real ground is not.
        state_samples[3].world_x = 2066 + PINNED_PIXELS + 1;
        assert!(!pinned_samples(&state_samples));
        // A death in the window is a hazard, which the ladder already answers.
        let mut died = vec![sample(2066, 0, 0); PINNED_ROUNDS];
        died[4].deaths = 1;
        assert!(!pinned_samples(&died));
        // So is a rollback.
        let mut rolled = vec![sample(2066, 0, 0); PINNED_ROUNDS];
        rolled[5].backtracks = 3;
        assert!(!pinned_samples(&rolled));
        // Too few rounds to tell is not pinned.
        assert!(!pinned_samples(&vec![
            sample(2066, 0, 0);
            PINNED_ROUNDS - 1
        ]));
        assert!(!pinned_samples(&[]));
        // Escape rounds are not evidence either way: that objective ignores
        // the goal and walks backwards on purpose, so counting its rounds
        // hides the pin it is a reaction to. Measured at 2-1: world-X 2066
        // down to 1979 with the remaining distance rising.
        let mut escaped = vec![sample(2066, 0, 0); PINNED_ROUNDS];
        for world_x in [2041_u32, 1988, 1979] {
            let mut wandering = sample(world_x, 0, 0);
            wandering.escaping = true;
            escaped.push(wandering);
        }
        assert!(
            pinned_samples(&escaped),
            "an escape's own wandering must not hide the pin behind it"
        );
    }

    #[test]
    fn a_reload_out_of_a_game_over_is_not_a_transition() {
        // The regression this exists for: a game over leaves the area bytes
        // holding the area the game died in, so a continue reloading out of
        // them read as a change from that area to the one it restarts. Two
        // attempts to suppress that afterwards both lost real transitions —
        // skipping the commit took everything else in it, and dropping the
        // first change out of that area ate the first genuine wrong warp
        // whenever the continue restarted the same area, because a reload
        // into the same context is not a change at all. The frames are not
        // observed instead, which ends the run of frames before them.
        let ctx = |world, area, key| Smb1AreaContext {
            world,
            area_number: area,
            area_key: key,
        };
        let (died_in, restarted) = (ctx(1, 2, 0x52), ctx(1, 0, 0x25));
        assert_eq!(
            seen_while_playing(GAME_OVER_MODE, Some(died_in)),
            Seen::Away
        );
        assert_eq!(seen_while_playing(TITLE_MODE, Some(died_in)), Seen::Away);
        // Playing, including the victory sequence an axe starts, is observed.
        assert_eq!(
            seen_while_playing(GAME_MODE, Some(died_in)),
            Seen::Playing(Some(died_in))
        );
        assert_eq!(
            seen_while_playing(VICTORY_MODE, Some(died_in)),
            Seen::Playing(Some(died_in))
        );

        // End to end through the scan: frames spanning a game over and the
        // continue after it produce no change, so the area the run resumes in
        // is a fresh baseline rather than a fabricated warp out of the area it
        // died in.
        let across_a_continue: Vec<Seen> = std::iter::repeat_n(Seen::Playing(Some(died_in)), 3)
            .chain(std::iter::repeat_n(Seen::Away, 6))
            .chain(std::iter::repeat_n(Seen::Playing(Some(restarted)), 6))
            .collect();
        assert_eq!(context_changes(&across_a_continue), vec![]);
        // And a real transition after the run has resumed is still reported —
        // including one back out of the area it restarted in, which is the
        // case both earlier attempts silently ate.
        let then_a_transition: Vec<Seen> = across_a_continue
            .iter()
            .copied()
            .chain(std::iter::repeat_n(Seen::Playing(Some(died_in)), 6))
            .collect();
        assert_eq!(
            context_changes(&then_a_transition),
            vec![(15, 16, restarted, died_in)],
            "a transition after a continue must still be reported"
        );
    }

    #[test]
    fn a_context_change_is_believed_only_once_it_settles() {
        // The three bytes identifying an area are written at different points
        // of a load, so a single frame catches combinations that were never a
        // real area. A change has to be seen twice, and contradicted by
        // nothing, before it is acted on.
        // Every frame here is one the game was playing; the not-playing case
        // has its own test.
        fn playing<const N: usize>(contexts: [Option<Smb1AreaContext>; N]) -> Vec<Seen> {
            contexts.into_iter().map(Seen::Playing).collect()
        }
        let ctx = |world, area, key| Smb1AreaContext {
            world,
            area_number: area,
            area_key: key,
        };
        // The second element of each result is the frame the change was
        // confirmed on: the saved route runs through it, because one sighting
        // is what this scan treats as possibly half-written.
        let (a, b, c) = (ctx(0, 0, 0x25), ctx(0, 1, 0x29), ctx(0, 2, 0x52));
        let settled = playing([Some(a), Some(a), Some(b), Some(b), Some(b), Some(b)]);
        assert_eq!(context_changes(&settled), vec![(2, 3, a, b)]);
        // A one-frame flicker back to the old context is not a change.
        let flicker = playing([Some(a), Some(b), Some(a), Some(a), Some(a), Some(a)]);
        assert_eq!(context_changes(&flicker), vec![]);
        // Unmapped frames neither start nor break a change, but they do not
        // confirm one either: a lone sighting followed by the unmapped frames
        // of a load is exactly the half-written identity being guarded
        // against, and is not a change.
        let one_sighting = playing([Some(a), None, Some(b), None, None, None]);
        assert_eq!(context_changes(&one_sighting), vec![]);
        let gapped = playing([Some(a), None, Some(b), None, Some(b), None]);
        assert_eq!(context_changes(&gapped), vec![(2, 4, a, b)]);
        // A sighting on the last frame watched has nothing behind it, so it
        // is not believed; the caller watches past the commit for this.
        assert_eq!(
            context_changes(&playing([Some(a), Some(a), Some(b)])),
            vec![]
        );
        // A transient is not adopted as the baseline, so the change that
        // follows it is still measured from the area the game was in.
        let transient_then_real = playing([Some(a), Some(c), Some(b), Some(b), Some(b), Some(b)]);
        assert_eq!(context_changes(&transient_then_real), vec![(2, 3, a, b)]);
        // Every change, not just the first: a commit holding a crossing the
        // cartridge describes followed by one it does not must report both,
        // or the anomaly is lost behind the ordinary transition.
        let two = playing([
            Some(a),
            Some(b),
            Some(b),
            Some(b),
            Some(b),
            Some(c),
            Some(c),
            Some(c),
            Some(c),
        ]);
        assert_eq!(context_changes(&two), vec![(1, 2, a, b), (5, 6, b, c)]);
        // Two changes closer together than a settle window is not something
        // an area load does — a load holds its new identity for hundreds of
        // frames. If it happened, the first is contradicted and dropped, and
        // the second is still reported, measured from the area before both.
        let crowded = playing([Some(a), Some(b), Some(c), Some(c), Some(c), Some(c)]);
        assert_eq!(context_changes(&crowded), vec![(2, 3, a, c)]);
        assert_eq!(context_changes(&playing([Some(a), Some(a)])), vec![]);
        assert_eq!(context_changes(&[]), vec![]);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_route_saved_with_a_transition_reproduces_it_with_smb1() {
        // The point of recording an anomaly is that someone else can replay
        // it. A route that stops before the frames that caused the transition
        // proves nothing, and that is what the first version of this detector
        // saved. There is no anomaly on hand to test with, so this drives the
        // same scan across a crossing the cartridge does describe: 1-1 into
        // 1-2. What is checked is the machinery — that the change is found,
        // that the route kept with it reaches the destination recorded, and
        // that a legal crossing is not reported as an anomaly.
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new(
                "../../tests/fixtures/smb1-scenarios/world1-into-1-2-ending.nesreplay",
            ),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("route into 1-2");
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        let config = Smb1PathfindConfig::default();
        let inputs = &loaded.replay.inputs[..];
        // The fixture crosses out of 1-1 at frame 3385; the commit under test
        // is a window around that, so the scan has a real change to find and
        // the replay stays short.
        let (prefix, rest) = inputs.split_at(3300);
        let committed = &rest[..300];

        let mut before = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        // The same power-on the search itself starts from; without it the
        // replay does not leave the title screen.
        before.reset_pristine_with_ram_init(RamInitMode::Zero);
        for input in prefix {
            run_frame_with_phase_unobserved(
                &mut before,
                *input,
                config.instruction_limit_per_frame,
                config.frame_driver,
            )
            .expect("replaying the prefix");
        }

        let found = context_changes_from(&before, committed, prefix, &map, &config)
            .expect("scanning the commit");
        let (frame, from, to, route) = found
            .first()
            .cloned()
            .expect("the fixture crosses into 1-2, so a change has to be found");
        assert_ne!(from, to, "a change was reported that changed nothing");
        assert!(
            route.len() > frame,
            "the saved route ends on the frame the change first appeared ({frame}), \
             stopping short of the frames that confirmed it"
        );

        // Replay exactly what would be written to the .nesreplay file and
        // require that it arrives where the record claims.
        let mut replayed = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        replayed.reset_pristine_with_ram_init(RamInitMode::Zero);
        for input in &route {
            run_frame_with_phase_unobserved(
                &mut replayed,
                *input,
                config.instruction_limit_per_frame,
                config.frame_driver,
            )
            .expect("replaying the saved route");
        }
        assert_eq!(
            map.distance_for_machine(&replayed)
                .map(|distance| distance.context),
            Some(to),
            "the saved route does not reach the destination recorded with it"
        );

        // And the same commit, put to the question the search actually asks,
        // is silent: 1-1 into 1-2 is an edge the cartridge describes.
        assert_eq!(
            unexpected_transitions_from(&before, committed, prefix, &map, &config)
                .expect("classifying the commit"),
            vec![],
            "a crossing the cartridge describes was reported as an anomaly"
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn an_ordinary_run_reports_no_anomalies_with_smb1() {
        // End to end against the real game: 1-1 played normally advances the
        // area at its flagpole with no death, and neither detector may fire.
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        let config = Smb1PathfindConfig {
            beam_width: 8,
            horizon: 6,
            commit: 3,
            max_frames: 420,
            ..Smb1PathfindConfig::default()
        };
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        let run = pathfind_smb1(machine, &map, &config, |_| {}).expect("bounded run");
        assert!(
            run.report.death_warps.is_empty(),
            "an ordinary run reported a death warp: {:?}",
            run.report.death_warps
        );
        assert!(
            run.report.unexpected_transitions.is_empty(),
            "an ordinary run reported an unexpected transition: {:?}",
            run.report.unexpected_transitions
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_probe_is_inert_when_it_is_switched_off_with_smb1() {
        // Zero frames must mean no probe at all rather than a probe of length
        // zero, because a probe of length zero gains nothing and would
        // therefore penalise every position equally and maximally.
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        let off = Smb1PathfindConfig {
            viability_probe_frames: 0,
            ..Smb1PathfindConfig::default()
        };
        assert_eq!(
            viability_gain(&machine, &map, &off).expect("probe"),
            (0, None),
            "a probe of zero frames must neither run nor bill"
        );

        // An unmapped position is declined outright, and declined costs
        // nothing: a machine straight off the disc has no area context.
        let on = Smb1PathfindConfig::default();
        assert_eq!(
            viability_gain(&machine, &map, &on).expect("probe"),
            (0, None),
            "an unmapped position must not be probed"
        );

        // Where it does run, every frame it emulates is billed, whatever
        // verdict it reaches. A no-verdict result is the easiest place to lose
        // them, and losing them is how the settle came to be quoted at ten
        // times its true benefit.
        let running = &short_run().machine;
        let (billed, _) = viability_gain(running, &map, &on).expect("probe");
        assert_eq!(
            billed,
            on.viability_probe_frames * 2,
            "both policies must be billed"
        );
    }

    #[test]
    fn the_probe_can_outweigh_real_ground_but_only_so_far() {
        // A pocket is not a tie. The branch that drops into 2-1's well is
        // genuinely nearer the goal than the branch that stays out of it —
        // that is what makes it a pocket — so a signal that refuses it has to
        // be able to outweigh real ground. A first attempt scaled the penalty
        // at 24 units per pixel, worth 2.25 pixels in total, and changed not
        // one decision in a fifteen-minute scenario.
        //
        // What bounds it instead is the credit ceiling: the probe speaks for
        // at most that many pixels however bad the position is.
        let worst = u64::from(PROBE_CREDIT_CEILING) * PROBE_PENALTY_WEIGHT;
        // Worth a real number of pixels, not a rounding error.
        assert!(
            worst >= 64 * 1_024,
            "the probe cannot refuse a pocket: {worst}"
        );
        // And bounded: never worth a whole course.
        assert!(
            worst <= 128 * 1_024,
            "the probe can dominate the objective: {worst}"
        );
        // A probe that gains the ceiling or more is charged nothing at all.
        assert_eq!(PROBE_CREDIT_CEILING.saturating_sub(PROBE_CREDIT_CEILING), 0);
        assert_eq!(
            PROBE_CREDIT_CEILING.saturating_sub(PROBE_CREDIT_CEILING + 40),
            0
        );
    }

    #[test]
    fn the_waiting_allowance_is_a_bound_and_not_a_renewal() {
        // Rounds outside the level engine are exempt from the stall counter,
        // and the exemption has to end. Clearing the tally at the moment it is
        // exhausted returns a fresh allowance every time, so a screen with no
        // way out accrues one stalled round in every sixty-five rather than
        // one in each — a bound in name only. The allowance comes back when
        // the engine does, and at no other time.
        const SPENT: usize = WAITING_ROUNDS_ALLOWED;
        // Exempt while the allowance lasts.
        assert_eq!(waiting_tally(0, false), (1, true));
        assert_eq!(waiting_tally(SPENT - 1, false), (SPENT, true));
        // Spent: counted, and not handed back.
        assert_eq!(waiting_tally(SPENT, false), (SPENT, false));
        assert_eq!(waiting_tally(SPENT + 9, false), (SPENT + 9, false));
        // Returned only by the engine running again.
        assert_eq!(waiting_tally(SPENT, true), (0, false));
        assert_eq!(waiting_tally(3, true), (0, false));
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_route_that_ends_on_a_finished_castle_can_be_resumed_with_smb1() {
        // The most valuable place a run can leave off is the message after an
        // axe, and it is exactly where the level engine is not running — so
        // requiring the engine the instant the prefix ended refused it. The
        // twelve-area route that reached 2-4's axe resumed as `boot_failed`,
        // which is how this was found.
        //
        // The fixture is that route. What is checked is that resuming it is
        // not refused and commits ground past where it ended; where it gets to
        // is the run's business, not this test's.
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new("../../tests/fixtures/smb1-scenarios/world2-after-axe.nesreplay"),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("world-2 route");
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        let prefix = &loaded.replay.inputs[..];
        // Small and short on purpose: what is under test is whether resuming
        // is refused, and one committed round settles that. The prefix is
        // 25,085 frames of replay and everything else is the bill. The budget
        // has to cover the wait as well as the round — the sequence after an
        // axe is a few hundred frames and every one of them is committed.
        let config = Smb1PathfindConfig {
            beam_width: 4,
            horizon: 4,
            commit: 2,
            settle_frames: 0,
            max_frames: prefix.len() + 400,
            ..Smb1PathfindConfig::default()
        };
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        let run = pathfind_smb1_from(
            machine,
            prefix,
            &map,
            &config,
            |_| {},
            |_| {},
            |_, _| Ok(()),
        )
        .expect("resumed run");
        assert_ne!(
            run.report.outcome,
            Smb1PathfindOutcome::BootFailed,
            "resuming a route that ends on a finished castle was refused"
        );
        assert!(
            run.inputs.len() > prefix.len(),
            "the resumed run committed nothing past the route it continued"
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_route_that_stalled_still_replays_frame_for_frame_with_smb1() {
        // The emitted replay is the claim, and a run that recovers from a
        // stall is where that claim came apart. A checkpoint skipped after a
        // committed round left the next plan starting from an older machine
        // and appending its result to a longer route, so a run reporting six
        // areas and no deaths emitted 10,509 frames that ran 5,691 and ended
        // in a game over.
        //
        // It has to be tested somewhere the search actually stalls. Open
        // ground will not do: every round there gains distance and resets the
        // counter, so no recovery ever arms and the test passes against the
        // defect. This resumes the position a power-on run stops at, 1-2's
        // moving platforms, where every plan forward dies.
        //
        // What is checked is not where the route gets to but that replaying
        // it reproduces the machine the run finished on, exactly.
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new("../../tests/fixtures/smb1-scenarios/world1-1-2-ledge.nesreplay"),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("ledge route");
        let cartridge =
            nes_cartridge::Cartridge::from_file(rom_paths::smb1()).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        let prefix = &loaded.replay.inputs[..5_169.min(loaded.replay.inputs.len())];
        let config = Smb1PathfindConfig {
            beam_width: 6,
            horizon: 6,
            commit: 3,
            settle_frames: 0,
            max_frames: prefix.len() + 160,
            // One barren round is a stall here, so the ladder is climbed
            // inside the frame budget instead of inside twenty minutes.
            stall_rounds: 1,
            retry_attempts: 2,
            ..Smb1PathfindConfig::default()
        };
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        let run = pathfind_smb1_from(
            machine,
            prefix,
            &map,
            &config,
            |_| {},
            |_| {},
            |_, _| Ok(()),
        )
        .expect("bounded run");
        assert!(
            run.inputs.len() > prefix.len(),
            "the run committed nothing past the prefix, so nothing was tested"
        );
        let mut replayed = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        replayed.reset_pristine_with_ram_init(RamInitMode::Zero);
        for input in &run.inputs {
            run_frame_with_phase_unobserved(
                &mut replayed,
                *input,
                config.instruction_limit_per_frame,
                config.frame_driver,
            )
            .expect("replay frame");
        }
        assert_eq!(
            fingerprint(&replayed),
            fingerprint(&run.machine),
            "the emitted route does not reproduce the state the run finished in"
        );
    }

    #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_two_engines_search_to_the_same_route_with_smb1() {
        // The SMB1 searches default to the jit, and the whole safety case for
        // that default is that the engine changes how fast frames run and not
        // what they do. That was established by hand — four scenarios and one
        // 4,000-frame trajectory — which is evidence that ages the moment
        // either engine changes.
        //
        // So it is checked here instead. A short search under each engine must
        // emit the same route, byte for byte. A disagreement is a bug in the
        // jit, and this is the thing that will notice it.
        //
        // Gated on the jit feature.
        let rom = rom_paths::smb1();
        let cartridge = nes_cartridge::Cartridge::from_file(&rom).expect("SMB1 cartridge");
        let map = Smb1RouteMap::from_cartridge(&cartridge).expect("SMB1 route map");
        let config = Smb1PathfindConfig {
            beam_width: 8,
            horizon: 6,
            commit: 3,
            max_frames: 700,
            ..Smb1PathfindConfig::default()
        };
        let route = |engine| {
            let mut machine = NesMachine::from_file(&rom).expect("SMB1 NROM image");
            machine
                .set_execution_engine(engine)
                .expect("engine is available");
            pathfind_smb1(machine, &map, &config, |_| {}).expect("bounded run")
        };
        let interpreted = route(nes_core::ExecutionEngine::Interpreter);
        let compiled = route(nes_core::ExecutionEngine::Jit);
        assert!(
            interpreted.inputs.len() > 300,
            "the run was too short to have searched anything"
        );
        // The route, which is what the emitted replay's body is.
        assert_eq!(
            interpreted.inputs, compiled.inputs,
            "the engines searched to different routes"
        );
        // And the state that route arrives in. Comparing the chosen inputs
        // alone would pass a divergence that picked the same moves and ran
        // them differently, which is exactly the kind of bug this is here to
        // catch.
        assert_eq!(
            fingerprint(&interpreted.machine),
            fingerprint(&compiled.machine),
            "the engines ended the same route in different states"
        );
        // And what the run says about itself, which is what any downstream
        // claim is built on.
        let summary = |run: &Smb1PathfindRun| {
            (
                run.report.outcome,
                run.report.frames,
                run.report.simulated_frames,
                run.report.settle_simulated_frames,
                run.report.explored_areas,
                run.report.best_x_to_game_end,
                run.report.final_x_to_game_end,
                run.report.final_context,
                run.report.deaths,
                run.report.backtracks,
                run.report.retries,
            )
        };
        assert_eq!(
            summary(&interpreted),
            summary(&compiled),
            "the engines reported different results for the same route"
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn every_emitted_input_is_possible_on_a_physical_controller_with_smb1() {
        let run = short_run();
        assert!(!run.inputs.is_empty());
        for (frame, input) in run.inputs.iter().enumerate() {
            assert!(
                LegalityMode::PHYSICAL_CONTROLLER.is_valid(input.port1),
                "frame {frame} emitted an impossible port 1 mask {:#04x}",
                input.port1
            );
            assert_eq!(input.port2, 0, "frame {frame} used a second controller");
        }
    }

    #[test]
    fn the_palette_can_run_jump_and_enter_a_pipe() {
        let palette = default_palette();
        let run = ControllerButton::RIGHT | ControllerButton::B;
        let run_jump = run | ControllerButton::A;
        assert!(palette.iter().any(|action| action.buttons == run));
        assert!(palette
            .iter()
            .any(|action| action.buttons == ControllerButton::DOWN));
        // A jump the beam cannot drop halfway has to be one action long
        // enough to actually be a jump. Four frames of A is a hop; the tall
        // pipe at the end of 1-2 needs about thirty.
        let longest_jump = palette
            .iter()
            .filter(|action| action.buttons == run_jump)
            .map(|action| action.frames(4))
            .max()
            .expect("the palette can jump while running");
        assert!(
            longest_jump >= 28,
            "longest running jump is only {longest_jump} frames"
        );
    }
}
