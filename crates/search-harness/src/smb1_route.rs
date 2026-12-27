//! ROM-derived SMB1 area routing graph and pipe-aware horizontal goal distance.
//!
//! Super Mario Bros. does not lay its 32 courses out as one straight line. A
//! course is a sequence of *areas*, and an area is left in one of three ways:
//!
//! * a flagpole or an axe, which advances the internal `AreaNumber` **and**
//!   the internal `LevelNumber`;
//! * a pipe, vine or door that an enemy-stream row-`$0E` object has armed,
//!   which replaces `AreaPointer` outright and advances neither counter;
//! * an "auto-advance" intro area (SMB1 area style 6/7), which advances
//!   `AreaNumber` only when the player leaves it.
//!
//! A horizontal progress heuristic that ignores the second and third cases is
//! wrong wherever SMB1 is interesting: 1-2 ends by pipe into a *shared* ending
//! area that reuses 1-1's data, 2-2 and 7-2 do the same, and 8-4 is a seven-way
//! pipe maze whose only route out passes through an underwater area.
//!
//! This module reads the exact transition structure out of the cartridge and
//! turns it into two distances, both measured in **world-X pixels of remaining
//! horizontal travel**:
//!
//! * [`Smb1GoalDistance::x_to_level_end`] — to the next flagpole or axe, i.e.
//!   the end of the displayed course.
//! * [`Smb1GoalDistance::x_to_game_end`] — to the 8-4 axe, i.e. the end of the
//!   game.
//!
//! Both are shortest-path values over the transition graph, so both already
//! account for pipes: taking 8-4's second pipe is *closer* to the goal than
//! walking past it, and the number says so. Queries are a binary search over a
//! precomputed suffix-minimum table, so the metric is cheap enough to evaluate
//! on every node of a branch search.
//!
//! # Evidence boundary
//!
//! Every number here is static cartridge data. Flagpole and axe positions are
//! the ROM's own object coordinates; the player's collision happens about ten
//! pixels earlier, so the distances are a small, consistent over-estimate at
//! the end of an area. A pipe transition is placed at the enterable pipe the
//! armed pointer governs when one can be matched, and otherwise at the far end
//! of the area it leaves, which is where a room left by a sideways pipe, a
//! vine or a door is left. A transition itself is free in X, so a
//! pipe that skips pages reads as a genuine shortcut; a searcher that also
//! cares about the frames a pipe animation costs must add that itself. Warp
//! zones are not modelled in this revision: the game-end distance is the
//! warpless route.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};
use std::fmt;

use nes_cartridge::Cartridge;
use nes_core::{FrameInput, NesMachine};
use serde::Serialize;

use crate::frame_driver::{run_frame_with_phase_unobserved, FrameDriverConfig};

use crate::smb1::{
    AREA_ADDRESS_OFFSET, AREA_NUMBER, AREA_TYPE, OPER_MODE, OPER_MODE_TASK, PLAYER_PAGE, PLAYER_X,
    WORLD_NUMBER,
};
use crate::smb1_catalog::{
    smb1_rom_tables, smb1_tables_in_window, smb1_window_bytes, Smb1RomCatalogError,
    SMB1_AREA_DATASET_TABLE_LEN, SMB1_AREA_POINTER_TABLE_LEN, SMB1_WORLD_TABLE_LEN,
};

/// Stable schema identifier for the exported route map.
pub const SMB1_ROUTE_MAP_SCHEMA: &str = "nes-smb1-area-route-map";
/// Current schema revision for [`Smb1RouteMap`] exports.
pub const SMB1_ROUTE_MAP_SCHEMA_VERSION: u32 = 1;

/// Width of one SMB1 horizontal page in pixels.
pub const SMB1_PAGE_WIDTH: u32 = 256;

/// Suggested price, in X pixels, of taking a pipe, vine or door when
/// comparing whole routes offline.
///
/// Geometry says a transition is free, which is true of the *map* and false of
/// the *game*: the player climbs onto the pipe, the entry animation runs, and
/// the next area loads. Charging that time is useful when ranking finished
/// routes against each other.
///
/// It is the wrong thing to steer a live search with. A price paid on leaving
/// an area is not paid again once the player has left, so the distance drops
/// by exactly the price the moment a transition completes — which a search
/// that follows the gradient reads as a free gain, and it will then take every
/// pipe it can reach precisely because they were priced. Only a zero price
/// makes the metric a consistent potential: at the transition point the
/// distance before and after are equal, so nothing is won or lost by crossing.
/// That is why the pathfinder steers on pure geometry.
pub const SMB1_DEFAULT_TRANSITION_COST: u32 = 1_024;

/// Hard cap on objects parsed from one area or enemy stream.
const STREAM_OBJECT_LIMIT: usize = 1024;
/// Row nibble marking an enemy-stream area-pointer object.
const ENEMY_ROW_AREA_POINTER: u8 = 0x0E;
/// Row nibble marking an enemy-stream page-change object.
const ENEMY_ROW_PAGE_CHANGE: u8 = 0x0F;
/// Row nibble marking an area-stream page-level object.
const AREA_ROW_PAGE_LEVEL: u8 = 0x0D;
/// Page-level object identifier for the flagpole.
const AREA_OBJECT_FLAGPOLE: u8 = 0x01;
/// Page-level object identifier for the castle axe.
const AREA_OBJECT_AXE: u8 = 0x02;
/// Area styles whose normal exit advances `AreaNumber` without `LevelNumber`.
const AUTO_ADVANCE_STYLES: [u8; 2] = [6, 7];
/// SMB1 operation mode for the running game.
const IN_GAME_MODE: u8 = 1;
/// SMB1 operation task for the active level engine.
const LEVEL_ENGINE_TASK: u8 = 3;
/// Consecutive frames an area context must hold before it is a real context.
const CONTEXT_STABLE_FRAMES: usize = 8;
/// Rows below this are ordinary terrain objects rather than page-level ones.
const AREA_ROW_TERRAIN_LIMIT: u8 = 0x0c;
/// Object family (bits 6-4 of the second byte) that holds SMB1's pipes.
const PIPE_OBJECT_FAMILY: u8 = 0x70;
/// Bit that marks a pipe as enterable rather than scenery.
const PIPE_ENTERABLE_BIT: u8 = 0x08;
/// Width in pixels of an SMB1 vertical pipe.
///
/// A transition is placed at the pipe's far edge rather than its near one so
/// that standing on top of the pipe — which is where the player has to be to
/// enter it — still reads as being before the exit rather than past it. With
/// the near edge, climbing onto the pipe makes the distance jump to whatever
/// comes after it and a search prunes the branch that was about to succeed.
const PIPE_WIDTH: u32 = 32;
/// Widest separation accepted when pairing an armed pointer with the pipe it
/// governs. The level parser runs up to a screen ahead of the player, so the
/// arming object and its pipe are near each other but rarely identical.
const PIPE_MATCH_WINDOW: u32 = 4 * SMB1_PAGE_WIDTH;

/// One internal area routing context.
///
/// SMB1 shares area data between courses — 1-1's last two pages are also the
/// ending of 1-2, 2-2, 4-2 and 7-2 — so an area on its own does not determine
/// where its flagpole leads. The world and the internal `AreaNumber` do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Smb1AreaContext {
    /// Zero-based internal world number (`WorldNumber`).
    pub world: u8,
    /// Internal area index within the world's pointer-table slice.
    pub area_number: u8,
    /// `AreaPointer` with bit 7 cleared; the ROM ignores bit 7 when it
    /// resolves area and enemy data addresses.
    pub area_key: u8,
}

impl fmt::Display for Smb1AreaContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "w{}/a{}/${:02x}",
            self.world + 1,
            self.area_number,
            self.area_key
        )
    }
}

/// How one area is left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1RouteEdgeKind {
    /// An enemy-stream row-`$0E` object armed a new `AreaPointer`; the player
    /// reaches it through a pipe, vine or door.
    ArmedAreaPointer,
    /// The area's flagpole. Advances `AreaNumber` and `LevelNumber`.
    Flagpole,
    /// The castle axe. Advances `AreaNumber` and `LevelNumber`.
    Axe,
    /// An SMB1 style 6/7 intro area, left by walking off its end. Advances
    /// `AreaNumber` only.
    AreaAdvance,
}

impl Smb1RouteEdgeKind {
    /// Whether taking this exit ends the displayed course.
    #[must_use]
    pub const fn advances_level(self) -> bool {
        matches!(self, Self::Flagpole | Self::Axe)
    }

    /// Stable report spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArmedAreaPointer => "armed_area_pointer",
            Self::Flagpole => "flagpole",
            Self::Axe => "axe",
            Self::AreaAdvance => "area_advance",
        }
    }
}

/// One transition out of an area context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RouteEdge {
    /// What kind of transition this is.
    pub kind: Smb1RouteEdgeKind,
    /// World-X inside the source area at which the exit is taken.
    ///
    /// For a flagpole or axe this is the ROM object coordinate. For an armed
    /// area pointer it is the enterable pipe the pointer governs, when one
    /// could be matched, and otherwise the arming position itself.
    pub source_x: u32,
    /// World-X of the enemy-stream row-`$0E` object that armed this exit.
    /// `None` for flagpole, axe and area-advance exits.
    pub armed_x: Option<u32>,
    /// Context entered by this transition, or `None` for the final victory.
    pub destination: Option<Smb1AreaContext>,
    /// World-X at which the destination area is entered.
    pub destination_entry_x: u32,
    /// Remaining X to the end of the displayed course after this transition.
    pub tail_to_level_end: Option<u32>,
    /// Remaining X to the 8-4 axe after this transition.
    pub tail_to_game_end: Option<u32>,
}

/// One area context with its exits and its precomputed distance tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RouteNode {
    /// Which world/area slot this node represents.
    pub context: Smb1AreaContext,
    /// Raw `AreaPointer` byte that selects this area's data.
    pub area_pointer: u8,
    /// Decoded SMB1 area type: 0 water, 1 ground, 2 underground, 3 castle.
    pub area_type: u8,
    /// SMB1 area style from the area-data header, bits 5-3 of byte 0.
    pub area_style: u8,
    /// Number of horizontal pages covered by the area object stream.
    pub page_count: u32,
    /// Flagpole or axe world-X, when the area has one.
    pub level_end_x: Option<u32>,
    /// Exits in ascending `source_x` order.
    pub edges: Vec<Smb1RouteEdge>,
    /// Ascending `(source_x, min over exits at or after it of source_x + tail)`
    /// for the level-end metric. Skipped in reports; it is a query index.
    #[serde(skip)]
    level_suffix: Vec<(u32, u32)>,
    /// Same index for the game-end metric.
    #[serde(skip)]
    game_suffix: Vec<(u32, u32)>,
}

/// A pipe-aware horizontal distance sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1GoalDistance {
    /// Area context the sample was taken in.
    pub context: Smb1AreaContext,
    /// World-X of the player at the sample.
    pub world_x: u32,
    /// Remaining X travel to the next flagpole or axe, `None` when no route
    /// out of this context reaches one.
    pub x_to_level_end: Option<u32>,
    /// Remaining X travel to the 8-4 axe on the warpless route, `None` when
    /// this context cannot reach it.
    pub x_to_game_end: Option<u32>,
    /// Whether the sample fell back to exits the player has already passed.
    /// This happens during a flagpole slide and in a maze castle after a loop
    /// command has sent the player backwards.
    pub behind_all_exits: bool,
}

/// Complete ROM-derived transition graph for one SMB1 cartridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Smb1RouteMap {
    nodes: BTreeMap<Smb1AreaContext, Smb1RouteNode>,
    start: Smb1AreaContext,
    world_areas: Vec<Vec<u8>>,
    transition_cost: u32,
}

/// One area context observed while tracing a replay through the route map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1RouteTraceSample {
    /// Frame boundary at which the context first became current.
    pub frame: usize,
    /// Area context that became current.
    pub context: Smb1AreaContext,
    /// World-X at that boundary.
    pub world_x: u32,
    /// Pipe-aware remaining X to the 8-4 axe.
    pub x_to_game_end: Option<u32>,
    /// Pipe-aware remaining X to the course's flagpole or axe.
    pub x_to_level_end: Option<u32>,
}

/// One point on a route's progress, sampled at a fixed frame stride.
///
/// The transition-only samples answer "where did it go"; this answers "how
/// fast was it moving through a course", which is what a second route has to
/// be drawn against.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct Smb1RouteCurvePoint {
    /// Frame boundary this was taken at.
    pub frame: usize,
    /// Area context current at that boundary, as the map prints it.
    pub area: String,
    /// Pipe-aware remaining X to the course's flagpole or axe.
    pub x_to_level_end: Option<u32>,
    /// Pipe-aware remaining X to the 8-4 axe.
    pub x_to_game_end: Option<u32>,
}

/// One collision block, in pixels.
pub const BLOCK_SIZE_PX: u32 = 16;

/// Read the collision block the game would test at a world position.
///
/// This is the buffer SMB1 collides against, not a re-parse of the ROM's
/// object stream: whatever the game believes is solid here is what this
/// returns, so the two cannot drift apart. Zero is empty; anything else is
/// something the player can stand on or hit.
///
/// Returns `None` when the position is outside the two buffered pages, which
/// is not an error. SMB1 only keeps the pages either side of the player, and
/// asking about anything else is asking about level data the game itself is
/// not holding — a distinction worth preserving, because treating unbuffered
/// ground as empty would read every far-off position as a pit.
#[must_use]
pub fn block_at(machine: &NesMachine, world_x: u32, screen_y: u32) -> Option<u8> {
    use crate::smb1::{
        BLOCK_BUFFER_1, BLOCK_BUFFER_2, BLOCK_BUFFER_COLUMNS, BLOCK_BUFFER_LEN,
        BLOCK_BUFFER_ROW_DIVISOR, BLOCK_SIZE,
    };
    let row = screen_y / BLOCK_BUFFER_ROW_DIVISOR;
    let column = (world_x / u32::from(BLOCK_SIZE)) % u32::from(BLOCK_BUFFER_COLUMNS);
    let index = row * u32::from(BLOCK_BUFFER_COLUMNS) + column;
    if index >= u32::from(BLOCK_BUFFER_LEN) {
        return None;
    }
    let page_is_odd = (world_x / 256) % 2 == 1;
    let base = if page_is_odd {
        BLOCK_BUFFER_2
    } else {
        BLOCK_BUFFER_1
    };
    Some(machine.peek_cpu(base.wrapping_add(u16::try_from(index).ok()?)))
}

/// Whether anything solid is buffered beneath a position, within `depth_px`.
///
/// The question a pit asks. `None` means the answer is not knowable from the
/// buffer — outside the pages the game is holding — and must not be read as
/// "no ground": an unanswerable position is not a pit.
#[must_use]
pub fn ground_below(
    machine: &NesMachine,
    world_x: u32,
    screen_y: u32,
    depth_px: u32,
) -> Option<bool> {
    let mut known = false;
    let mut probe = screen_y;
    while probe < screen_y.saturating_add(depth_px) {
        match block_at(machine, world_x, probe) {
            Some(0) => known = true,
            Some(_) => return Some(true),
            None => {}
        }
        probe = probe.saturating_add(BLOCK_SIZE_PX);
    }
    known.then_some(false)
}

/// SMB1's vertical motion, one frame at a time, in closed form.
///
/// The game does not decrement vertical speed by a constant. It carries a
/// fractional remainder in `Player_Y_MoveForce` and only moves the integer
/// speed when that overflows, which is why a jump decays as "minus five for
/// six frames, then minus four for six" rather than smoothly. Reproducing it
/// therefore needs the accumulator, not a curve fitted to the integer speed —
/// a fitted curve drifts over the forty-two frames a jump lasts, and drifts
/// worst in the frames that decide whether a landing clears a gap.
///
/// The two increments were read off the running game and every transition of a
/// measured arc checks against them exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1Vertical {
    /// Screen Y.
    pub y: i32,
    /// Integer vertical speed; negative is upward.
    pub y_speed: i32,
    /// Fractional remainder, `Player_Y_MoveForce`.
    pub force: u32,
}

/// Force added per frame while the jump button is still held.
pub const SMB1_RISE_FORCE: u32 = 40;
/// Force added per frame once it is released, or while falling.
pub const SMB1_FALL_FORCE: u32 = 144;
/// Fastest SMB1 lets the player fall.
pub const SMB1_TERMINAL_FALL: i32 = 4;

impl Smb1Vertical {
    /// Advance one frame.
    ///
    /// At terminal speed the accumulator is cleared rather than carried, which
    /// the game does too: a falling player at full speed has no remainder.
    ///
    /// `y_speed` and `force` reproduce the game exactly, checked every frame
    /// of real jumps at three hold lengths. `y` does not, and is not to be
    /// trusted: SMB1 does not move the player by integrating the integer
    /// speed. A measured arc moves three pixels on a frame where the speed is
    /// minus four, and one pixel on frames where the speed is zero, in both
    /// directions. Something fractional sits between speed and position that
    /// is not modelled here, so a landing predicted from `y` is wrong by about
    /// three pixels in ten frames of flight — the difference between clearing
    /// a gap and not.
    ///
    /// The exact half is still the load-bearing one: speed decides how long
    /// the player stays up, and so how far a jump carries.
    ///
    /// The missing piece is a fractional carry on the position, and it is
    /// small. Over one flight the integer speeds sum to -71 and the player
    /// actually moves -67: `Player_Y` does track the position, losing about a
    /// pixel every five frames to a remainder this does not model. An earlier
    /// reading of the same data claimed `Player_Y` was a screen coordinate the
    /// camera moved, on the strength of one frame moving two pixels at a speed
    /// of one — but that frame is paired with a neighbour that moves zero, and
    /// the pair nets to exactly the two pixels the speeds call for. It
    /// cancels, and proves nothing.
    ///
    /// So finishing this needs the position remainder itself, not a different
    /// address. `nes-disasm` in this workspace can find what writes `0x00CE`.
    #[must_use]
    pub fn step(self, a_held: bool) -> Self {
        if self.y_speed >= SMB1_TERMINAL_FALL {
            return Self {
                y: self.y + SMB1_TERMINAL_FALL,
                y_speed: SMB1_TERMINAL_FALL,
                force: 0,
            };
        }
        let added = self.force
            + if a_held {
                SMB1_RISE_FORCE
            } else {
                SMB1_FALL_FORCE
            };
        let (force, y_speed) = if added >= 256 {
            (added - 256, self.y_speed + 1)
        } else {
            (added, self.y_speed)
        };
        Self {
            y: self.y + y_speed,
            y_speed,
            force,
        }
    }
}

/// What tracing a replay through the route map showed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RouteTraceReport {
    /// Stable schema identifier.
    pub schema: &'static str,
    /// Schema revision.
    pub schema_version: u32,
    /// Frames executed.
    pub frames: usize,
    /// One sample per distinct area context entered, in order.
    pub samples: Vec<Smb1RouteTraceSample>,
    /// Progress sampled at a fixed stride, empty unless one was asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub curve: Vec<Smb1RouteCurvePoint>,
    /// Contexts the trace entered that the ROM-derived map does not contain.
    /// Any entry here is a defect in the map, not in the replay.
    pub unmapped_contexts: Vec<String>,
    /// Context current at the last executed frame, when the map knows it.
    pub final_context: Option<Smb1AreaContext>,
    /// Internal world/area/area-key at the last executed frame, mapped or not.
    pub final_raw_context: String,
    /// Whether the game-end distance never rose from one context to the next.
    /// SMB1's maze castles can legitimately send a player backwards, so this
    /// is evidence rather than a contract.
    pub monotonic: bool,
    /// Boundary on how this report may be read.
    pub evidence_boundary: &'static str,
}

/// The frame shift a movie needs, and the evidence for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1MovieAlignment {
    /// Frames to skip when positive, idle frames to insert when negative.
    pub shift: i32,
    /// Frames the probe ran for.
    pub probe_frames: usize,
    /// Ground the best candidate covered, in world-X pixels.
    pub covered: u32,
}

impl Smb1MovieAlignment {
    /// The identity alignment, for a movie that needs no probing.
    ///
    /// This repository's own replay container records the exact frame
    /// alignment it was produced at. Probing it can only do harm: the probe
    /// picks the best-scoring of several candidate shifts, and on a short or
    /// early route a wrong one can score well — after which a negative shift
    /// prepends idle frames and desyncs everything following.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            shift: 0,
            probe_frames: 0,
            covered: 0,
        }
    }

    /// Apply this alignment to a movie's inputs.
    #[must_use]
    pub fn apply(self, inputs: &[FrameInput]) -> Vec<FrameInput> {
        match self.shift {
            shift if shift > 0 => inputs
                .get(usize::try_from(shift).unwrap_or(0)..)
                .unwrap_or_default()
                .to_vec(),
            shift if shift < 0 => {
                let lead = usize::try_from(-shift).unwrap_or(0);
                let mut shifted = vec![FrameInput::new(0, 0); lead];
                shifted.extend_from_slice(inputs);
                shifted
            }
            _ => inputs.to_vec(),
        }
    }
}

/// Serializable projection of a [`Smb1RouteMap`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RouteMapReport {
    /// Stable schema identifier.
    pub schema: &'static str,
    /// Schema revision.
    pub schema_version: u32,
    /// Context the game starts in.
    pub start: Smb1AreaContext,
    /// Price in X pixels charged for each pipe, vine or door transition.
    pub transition_cost: u32,
    /// Remaining X from a clean 1-1 start to the 8-4 axe.
    pub start_x_to_game_end: Option<u32>,
    /// Every reachable area context, in stable order.
    pub nodes: Vec<Smb1RouteNode>,
    /// Boundary on how these numbers may be read.
    pub evidence_boundary: &'static str,
}

/// Error returned when a cartridge does not yield an SMB1 route map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Smb1RouteError(pub String);

impl fmt::Display for Smb1RouteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for Smb1RouteError {}

impl From<Smb1RomCatalogError> for Smb1RouteError {
    fn from(error: Smb1RomCatalogError) -> Self {
        Self(error.0)
    }
}

/// Static per-area facts decoded from the cartridge.
#[derive(Debug, Clone, PartialEq, Eq)]
struct AreaData {
    area_pointer: u8,
    area_type: u8,
    area_style: u8,
    page_count: u32,
    flagpole_x: Option<u32>,
    axe_x: Option<u32>,
    enterable_pipes: Vec<u32>,
    pointer_exits: Vec<ArmedPointer>,
}

impl AreaData {
    fn level_end_x(&self) -> Option<u32> {
        self.flagpole_x.or(self.axe_x)
    }

    fn level_end_kind(&self) -> Option<Smb1RouteEdgeKind> {
        if self.flagpole_x.is_some() {
            Some(Smb1RouteEdgeKind::Flagpole)
        } else if self.axe_x.is_some() {
            Some(Smb1RouteEdgeKind::Axe)
        } else {
            None
        }
    }

    fn auto_advance_x(&self) -> Option<u32> {
        AUTO_ADVANCE_STYLES
            .contains(&self.area_style)
            .then(|| self.page_count.saturating_sub(1) * SMB1_PAGE_WIDTH)
    }
}

/// One enemy-stream row-`$0E` area-pointer object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArmedPointer {
    arm_x: u32,
    transition_x: u32,
    destination_key: u8,
    world: u8,
    entrance_page: u8,
}

/// A search node: an area context entered at one specific world-X.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct EntryState {
    context: Smb1AreaContext,
    entry_x: u32,
}

impl Smb1RouteMap {
    /// Build the route map from one SMB1 NROM cartridge.
    ///
    /// # Errors
    ///
    /// Returns an error when the cartridge is not the supported SMB1 NROM
    /// pointer-table family, or when a level stream runs off the end of PRG.
    pub fn from_cartridge(cartridge: &Cartridge) -> Result<Self, Smb1RouteError> {
        Self::from_cartridge_with_transition_cost(cartridge, 0)
    }

    /// Build the route map, charging each pipe, vine or door transition a
    /// fixed price in X pixels.
    ///
    /// See [`SMB1_DEFAULT_TRANSITION_COST`] for why a non-zero price is
    /// usually what a search wants.
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_cartridge`].
    pub fn from_cartridge_with_transition_cost(
        cartridge: &Cartridge,
        transition_cost: u32,
    ) -> Result<Self, Smb1RouteError> {
        // Resolve through the cartridge path first so its mapper and PRG-size
        // checks still run and still produce their own error messages, then
        // build from the same window the FDS path uses. NROM maps its 32 KiB
        // at $8000.
        smb1_rom_tables(cartridge)?;
        Self::from_memory_window(&cartridge.prg_rom, 0x8000, transition_cost)
    }

    /// Build the route map from any CPU-mapped window holding the SMB1 level
    /// data, given the CPU address of its first byte.
    ///
    /// The cartridge is this with `base` at `$8000`. The Famicom Disk System
    /// build of the same game loads its program into writable RAM at `$6000`,
    /// so every table and stream address in it is 8 KiB lower while the data
    /// itself is unchanged. Nothing here knows or cares which it is given: the
    /// route graph is a property of the level data, not of the machine that
    /// holds it, and building both from one code path is what makes the two
    /// maps directly comparable.
    ///
    /// # Errors
    ///
    /// Returns an error when the window is not the supported SMB1 pointer-table
    /// family, or when a level stream runs off the end of the window.
    pub fn from_memory_window(
        prg: &[u8],
        base: u16,
        transition_cost: u32,
    ) -> Result<Self, Smb1RouteError> {
        let tables = smb1_tables_in_window(prg, base)?;
        let read = |address: u16, length: usize| smb1_window_bytes(prg, base, address, length);
        let world_offsets = read(tables.world_addr_offsets, SMB1_WORLD_TABLE_LEN)?;
        let area_offsets = read(tables.area_addr_offsets, SMB1_AREA_POINTER_TABLE_LEN)?;
        let enemy_high_offsets = read(tables.enemy_addr_h_offsets, 4)?;
        let area_high_offsets = read(tables.area_data_h_offsets, 4)?;
        let enemy_low = read(tables.enemy_data_addr_low, SMB1_AREA_DATASET_TABLE_LEN)?;
        let enemy_high = read(tables.enemy_data_addr_high, SMB1_AREA_DATASET_TABLE_LEN)?;
        let area_low = read(tables.area_data_addr_low, SMB1_AREA_DATASET_TABLE_LEN)?;
        let area_high = read(tables.area_data_addr_high, SMB1_AREA_DATASET_TABLE_LEN)?;

        let mut world_areas = Vec::with_capacity(SMB1_WORLD_TABLE_LEN);
        for world in 0..SMB1_WORLD_TABLE_LEN {
            let start = usize::from(world_offsets[world]);
            let end = world_offsets
                .get(world + 1)
                .copied()
                .map_or(SMB1_AREA_POINTER_TABLE_LEN, usize::from);
            if start >= end || end > SMB1_AREA_POINTER_TABLE_LEN {
                return Err(Smb1RouteError(format!(
                    "invalid SMB1 world offset range for world {world}: {start}..{end}"
                )));
            }
            world_areas.push(area_offsets[start..end].to_vec());
        }

        let reader = RomReader {
            prg,
            base,
            enemy_high_offsets: &enemy_high_offsets,
            area_high_offsets: &area_high_offsets,
            enemy_low: &enemy_low,
            enemy_high: &enemy_high,
            area_low: &area_low,
            area_high: &area_high,
        };

        let mut areas: BTreeMap<u8, AreaData> = BTreeMap::new();
        let mut pending: VecDeque<u8> = world_areas.iter().flatten().copied().collect();
        while let Some(area_pointer) = pending.pop_front() {
            let key = area_pointer & 0x7f;
            if areas.contains_key(&key) {
                continue;
            }
            let data = reader.read_area(area_pointer)?;
            for exit in &data.pointer_exits {
                pending.push_back(exit.destination_key);
            }
            areas.insert(key, data);
        }

        let start = Smb1AreaContext {
            world: 0,
            area_number: 0,
            area_key: world_areas[0]
                .first()
                .copied()
                .ok_or_else(|| Smb1RouteError("SMB1 world 1 has no areas".to_string()))?
                & 0x7f,
        };

        let mut map = Self {
            nodes: BTreeMap::new(),
            start,
            world_areas,
            transition_cost,
        };
        map.build_nodes(&areas)?;
        map.solve();
        Ok(map)
    }

    /// Context the game starts in on a clean 1-1 entry.
    #[must_use]
    pub const fn start(&self) -> Smb1AreaContext {
        self.start
    }

    /// Every reachable area context in stable order.
    #[must_use]
    pub fn nodes(&self) -> Vec<&Smb1RouteNode> {
        self.nodes.values().collect()
    }

    /// Look up one area context.
    #[must_use]
    pub fn node(&self, context: Smb1AreaContext) -> Option<&Smb1RouteNode> {
        self.nodes.get(&context)
    }

    /// Pipe-aware distances for one internal state.
    ///
    /// `area_pointer` is the raw `AreaPointer` byte; bit 7 is ignored, exactly
    /// as the ROM's own data-address resolution ignores it.
    #[must_use]
    pub fn distance(
        &self,
        world: u8,
        area_number: u8,
        area_pointer: u8,
        world_x: u32,
    ) -> Option<Smb1GoalDistance> {
        let context = Smb1AreaContext {
            world,
            area_number,
            area_key: area_pointer & 0x7f,
        };
        let node = self.nodes.get(&context)?;
        let (x_to_level_end, level_behind) = query(&node.level_suffix, world_x);
        let (x_to_game_end, game_behind) = query(&node.game_suffix, world_x);
        Some(Smb1GoalDistance {
            context,
            world_x,
            x_to_level_end,
            x_to_game_end,
            behind_all_exits: level_behind || game_behind,
        })
    }

    /// Pipe-aware distances for a live machine, read without disturbing it.
    ///
    /// The area identity comes from `AreaType` and `AreaAddrOffset`, the pair
    /// the ROM writes once per area load. Reading `AreaPointer` here would be
    /// wrong: the level parser rewrites it as soon as it reaches a row-`$0E`
    /// object, so a player still walking through 1-1 would appear to be in the
    /// bonus room the level's pipe merely arms.
    #[must_use]
    pub fn distance_for_machine(&self, machine: &NesMachine) -> Option<Smb1GoalDistance> {
        let world_x =
            (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8) | u32::from(machine.peek_cpu(PLAYER_X));
        // SMB1 writes the destination area's identity before it places the
        // player in it. For about thirty frames after a pipe the context
        // already reads as the new area while page and X still read zero, so
        // this would answer confidently and wrongly: the player priced at
        // world-X 0, the worst position in the area, at exactly the moment
        // the search is judging whether the transition was worth taking. It
        // charged 1-2's ending room 3,168 px it never travelled and credited
        // its underground 21, splitting a leg that summed correctly into two
        // that were each wrong by 2,816.
        //
        // No area places the player at world-X 0 — entries land at 40 or
        // beyond — so zero means not-yet-placed rather than a real position,
        // and no answer beats a wrong one.
        if world_x == 0 {
            return None;
        }
        self.distance(
            machine.peek_cpu(WORLD_NUMBER),
            machine.peek_cpu(AREA_NUMBER),
            loaded_area_key(machine),
            world_x,
        )
    }

    /// Serializable projection for reports and artifacts.
    #[must_use]
    pub fn report(&self) -> Smb1RouteMapReport {
        Smb1RouteMapReport {
            schema: SMB1_ROUTE_MAP_SCHEMA,
            schema_version: SMB1_ROUTE_MAP_SCHEMA_VERSION,
            start: self.start,
            transition_cost: self.transition_cost,
            start_x_to_game_end: self
                .distance(
                    self.start.world,
                    self.start.area_number,
                    self.start.area_key,
                    0,
                )
                .and_then(|distance| distance.x_to_game_end),
            nodes: self.nodes.values().cloned().collect(),
            evidence_boundary:
                "static cartridge transition structure; flagpole/axe coordinates are ROM object \
                 positions and armed-pointer coordinates are parser arm positions, so distances \
                 bound but do not equal executed travel. Warp zones are not modelled.",
        }
    }

    /// Sample the metric at every area transition a movie's inputs produce.
    ///
    /// This is how the map is checked against reality: run a verified clear
    /// through it and the distance should fall, context by context, from the
    /// full length of the game to zero. A context the map does not know is a
    /// hole in the ROM parse.
    #[must_use]
    pub fn trace_inputs(
        &self,
        machine: &mut NesMachine,
        inputs: &[FrameInput],
        instruction_limit_per_frame: u64,
        frame_driver: FrameDriverConfig,
    ) -> Smb1RouteTraceReport {
        self.trace_inputs_sampled(
            machine,
            inputs,
            instruction_limit_per_frame,
            frame_driver,
            None,
        )
    }

    /// Trace, and additionally record progress every `stride` frames.
    ///
    /// The stride costs nothing to collect — the frames are being run anyway —
    /// and it is what lets one route be drawn as a ghost against another.
    #[must_use]
    pub fn trace_inputs_sampled(
        &self,
        machine: &mut NesMachine,
        inputs: &[FrameInput],
        instruction_limit_per_frame: u64,
        frame_driver: FrameDriverConfig,
        stride: Option<usize>,
    ) -> Smb1RouteTraceReport {
        let mut curve: Vec<Smb1RouteCurvePoint> = Vec::new();
        let mut samples: Vec<Smb1RouteTraceSample> = Vec::new();
        let mut unmapped = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut frames = 0_usize;
        let mut current: Option<Smb1AreaContext> = None;
        let mut stable = 0_usize;
        for (frame, input) in inputs.iter().enumerate() {
            if run_frame_with_phase_unobserved(
                machine,
                *input,
                instruction_limit_per_frame,
                frame_driver,
            )
            .is_err()
            {
                break;
            }
            frames = frame + 1;
            if machine.peek_cpu(OPER_MODE) != IN_GAME_MODE
                || machine.peek_cpu(OPER_MODE_TASK) != LEVEL_ENGINE_TASK
            {
                continue;
            }
            let context = Smb1AreaContext {
                world: machine.peek_cpu(WORLD_NUMBER),
                area_number: machine.peek_cpu(AREA_NUMBER),
                area_key: loaded_area_key(machine),
            };
            // The three bytes that make a context are written at different
            // points of an area load and of the end-of-level sequence, so a
            // single-frame sample catches combinations that were never a real
            // area. Requiring the triple to hold still first removes them
            // without hiding a genuine gap in the map.
            if Some(context) == current {
                stable = stable.saturating_add(1);
            } else {
                current = Some(context);
                stable = 1;
            }
            let world_x = (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8)
                | u32::from(machine.peek_cpu(PLAYER_X));
            if let Some(stride) = stride.filter(|stride| *stride > 0) {
                if frames % stride == 0 {
                    if let Some(distance) = self.distance(
                        context.world,
                        context.area_number,
                        context.area_key,
                        world_x,
                    ) {
                        curve.push(Smb1RouteCurvePoint {
                            frame: frames,
                            area: context.to_string(),
                            x_to_level_end: distance.x_to_level_end,
                            x_to_game_end: distance.x_to_game_end,
                        });
                    }
                }
            }
            if stable != CONTEXT_STABLE_FRAMES || !seen.insert(context) {
                continue;
            }
            match self.distance(
                context.world,
                context.area_number,
                context.area_key,
                world_x,
            ) {
                Some(distance) => samples.push(Smb1RouteTraceSample {
                    frame: frames,
                    context,
                    world_x,
                    x_to_game_end: distance.x_to_game_end,
                    x_to_level_end: distance.x_to_level_end,
                }),
                None => {
                    unmapped.insert(context.to_string());
                }
            }
        }
        let monotonic =
            samples.windows(2).all(
                |pair| match (pair[0].x_to_game_end, pair[1].x_to_game_end) {
                    (Some(first), Some(second)) => second <= first,
                    _ => false,
                },
            );
        Smb1RouteTraceReport {
            curve,
            schema: SMB1_ROUTE_MAP_SCHEMA,
            schema_version: SMB1_ROUTE_MAP_SCHEMA_VERSION,
            frames,
            samples,
            final_context: current.filter(|context| self.nodes.contains_key(context)),
            final_raw_context: current
                .map_or_else(|| "none".to_string(), |context| context.to_string()),
            unmapped_contexts: unmapped.into_iter().collect(),
            monotonic,
            evidence_boundary:
                "one sample per first entry into an area context; a repeated context after a death                  or a maze loop is not resampled.",
        }
    }

    /// Find the frame shift a movie needs to sync against this core.
    ///
    /// FM2 files disagree about what happens before the first input frame:
    /// older FCE Ultra movies carry a reset-held prelude that newer tools
    /// write differently, so the same inputs land a few frames early or late
    /// and the run desyncs into a death within a course or two. The shift is
    /// small and there is no field that states it, so it has to be found.
    ///
    /// Each candidate is tried over a short prefix and scored by how much
    /// ground it covers while staying alive, which separates a synced movie
    /// from a desynced one long before the desync becomes a game over. The
    /// probe is bounded, so this costs a fraction of one playthrough.
    #[must_use]
    pub fn align_movie(
        &self,
        machine: &NesMachine,
        inputs: &[FrameInput],
        probe_frames: usize,
        max_shift: usize,
        instruction_limit_per_frame: u64,
        frame_driver: FrameDriverConfig,
    ) -> Smb1MovieAlignment {
        let mut best = Smb1MovieAlignment {
            shift: 0,
            probe_frames,
            covered: 0,
        };
        let shifts = (0..=max_shift)
            .flat_map(|shift| {
                [
                    i32::try_from(shift).unwrap_or(0),
                    -i32::try_from(shift).unwrap_or(0),
                ]
            })
            .collect::<BTreeSet<_>>();
        for shift in shifts {
            let covered = self.probe_alignment(
                machine,
                inputs,
                shift,
                probe_frames,
                instruction_limit_per_frame,
                frame_driver,
            );
            // Ties keep the smaller shift, and zero before either sign of it,
            // so a movie that already syncs is never given a phantom offset.
            if covered > best.covered {
                best = Smb1MovieAlignment {
                    shift,
                    probe_frames,
                    covered,
                };
            }
        }
        best
    }

    /// Ground one candidate shift covers before the probe ends or it dies.
    fn probe_alignment(
        &self,
        machine: &NesMachine,
        inputs: &[FrameInput],
        shift: i32,
        probe_frames: usize,
        instruction_limit_per_frame: u64,
        frame_driver: FrameDriverConfig,
    ) -> u32 {
        let mut machine = machine.clone();
        let mut start = 0;
        let mut best = 0;
        for frame in 0..probe_frames {
            let input = match shift {
                shift if shift > 0 => inputs
                    .get(frame + usize::try_from(shift).unwrap_or(0))
                    .copied(),
                shift if shift < 0 => {
                    let lead = usize::try_from(-shift).unwrap_or(0);
                    if frame < lead {
                        Some(FrameInput::new(0, 0))
                    } else {
                        inputs.get(frame - lead).copied()
                    }
                }
                _ => inputs.get(frame).copied(),
            };
            let Some(input) = input else {
                break;
            };
            if run_frame_with_phase_unobserved(
                &mut machine,
                input,
                instruction_limit_per_frame,
                frame_driver,
            )
            .is_err()
            {
                break;
            }
            if machine.peek_cpu(OPER_MODE) != IN_GAME_MODE {
                continue;
            }
            let Some(distance) = self.distance_for_machine(&machine) else {
                continue;
            };
            let Some(remaining) = distance.x_to_game_end else {
                continue;
            };
            if start == 0 {
                start = remaining;
            }
            best = best.max(start.saturating_sub(remaining));
        }
        best
    }

    fn build_nodes(&mut self, areas: &BTreeMap<u8, AreaData>) -> Result<(), Smb1RouteError> {
        let mut pending: VecDeque<Smb1AreaContext> = VecDeque::new();
        let mut seen: BTreeSet<Smb1AreaContext> = BTreeSet::new();
        pending.push_back(self.start);
        seen.insert(self.start);
        while let Some(context) = pending.pop_front() {
            let data = areas.get(&context.area_key).ok_or_else(|| {
                Smb1RouteError(format!(
                    "SMB1 area ${:02x} was not decoded",
                    context.area_key
                ))
            })?;
            let mut edges = Vec::new();
            for exit in &data.pointer_exits {
                if exit.world != context.world {
                    continue;
                }
                edges.push(Smb1RouteEdge {
                    kind: Smb1RouteEdgeKind::ArmedAreaPointer,
                    source_x: exit.transition_x,
                    armed_x: Some(exit.arm_x),
                    destination: Some(Smb1AreaContext {
                        world: context.world,
                        area_number: context.area_number,
                        area_key: exit.destination_key,
                    }),
                    destination_entry_x: u32::from(exit.entrance_page) * SMB1_PAGE_WIDTH,
                    tail_to_level_end: None,
                    tail_to_game_end: None,
                });
            }
            if let (Some(kind), Some(source_x)) = (data.level_end_kind(), data.level_end_x()) {
                edges.push(Smb1RouteEdge {
                    kind,
                    source_x,
                    armed_x: None,
                    destination: self.advance(context),
                    destination_entry_x: 0,
                    tail_to_level_end: None,
                    tail_to_game_end: None,
                });
            } else if let Some(source_x) = data.auto_advance_x() {
                edges.push(Smb1RouteEdge {
                    kind: Smb1RouteEdgeKind::AreaAdvance,
                    source_x,
                    armed_x: None,
                    destination: self.advance(context),
                    destination_entry_x: 0,
                    tail_to_level_end: None,
                    tail_to_game_end: None,
                });
            }
            edges.sort_by_key(|edge| (edge.source_x, edge.kind.as_str()));
            for edge in &edges {
                if let Some(destination) = edge.destination {
                    if seen.insert(destination) {
                        pending.push_back(destination);
                    }
                }
            }
            self.nodes.insert(
                context,
                Smb1RouteNode {
                    context,
                    area_pointer: data.area_pointer,
                    area_type: data.area_type,
                    area_style: data.area_style,
                    page_count: data.page_count,
                    level_end_x: data.level_end_x(),
                    edges,
                    level_suffix: Vec::new(),
                    game_suffix: Vec::new(),
                },
            );
        }
        Ok(())
    }

    /// Resolve the context entered when an area's `AreaNumber` advances.
    ///
    /// `None` is the final victory: world 8's last slot has no successor.
    fn advance(&self, context: Smb1AreaContext) -> Option<Smb1AreaContext> {
        let world = usize::from(context.world);
        let next_area = usize::from(context.area_number) + 1;
        let slots = self.world_areas.get(world)?;
        if let Some(area_pointer) = slots.get(next_area) {
            return Some(Smb1AreaContext {
                world: context.world,
                area_number: u8::try_from(next_area).ok()?,
                area_key: area_pointer & 0x7f,
            });
        }
        let next_world = world + 1;
        let area_pointer = self.world_areas.get(next_world)?.first()?;
        Some(Smb1AreaContext {
            world: u8::try_from(next_world).ok()?,
            area_number: 0,
            area_key: area_pointer & 0x7f,
        })
    }

    /// Fill every edge tail and build the per-node query indexes.
    ///
    /// Both metrics are shortest paths over the same node set. The node set is
    /// `(context, entry world-X)` because a context's cost depends on where it
    /// was entered — 1-1 entered at page 0 is a whole course away from its own
    /// flagpole, 1-1 entered at page 11 as 1-2's ending is two pages away.
    fn solve(&mut self) {
        let states = self.entry_states();
        let level = self.shortest_paths(&states, Metric::LevelEnd);
        let game = self.shortest_paths(&states, Metric::GameEnd);
        let transition_cost = self.transition_cost;
        for node in self.nodes.values_mut() {
            for edge in &mut node.edges {
                let target = edge.destination.map(|context| EntryState {
                    context,
                    entry_x: edge.destination_entry_x,
                });
                edge.tail_to_level_end = if edge.kind.advances_level() {
                    Some(0)
                } else {
                    target.and_then(|state| level.get(&state).copied())
                };
                edge.tail_to_game_end = match target {
                    None => Some(0),
                    Some(state) => game.get(&state).copied(),
                };
            }
            node.level_suffix =
                suffix_index(&node.edges, transition_cost, |edge| edge.tail_to_level_end);
            node.game_suffix =
                suffix_index(&node.edges, transition_cost, |edge| edge.tail_to_game_end);
        }
    }

    /// Every `(context, entry world-X)` pair the route graph can produce.
    fn entry_states(&self) -> Vec<EntryState> {
        let mut states = BTreeSet::new();
        states.insert(EntryState {
            context: self.start,
            entry_x: 0,
        });
        for node in self.nodes.values() {
            for edge in &node.edges {
                if let Some(context) = edge.destination {
                    states.insert(EntryState {
                        context,
                        entry_x: edge.destination_entry_x,
                    });
                }
            }
        }
        states.into_iter().collect()
    }

    /// Dijkstra on the reverse graph from the metric's sink.
    fn shortest_paths(&self, states: &[EntryState], metric: Metric) -> BTreeMap<EntryState, u32> {
        // Forward relaxations, indexed by the state they leave from. Reverse
        // them once so the sink-rooted Dijkstra can walk predecessors.
        let mut incoming: BTreeMap<Option<EntryState>, Vec<(EntryState, u32)>> = BTreeMap::new();
        for state in states {
            let Some(node) = self.nodes.get(&state.context) else {
                continue;
            };
            for edge in &node.edges {
                if edge.source_x < state.entry_x {
                    continue;
                }
                let cost =
                    (edge.source_x - state.entry_x).saturating_add(self.edge_toll(edge.kind));
                let sink = match metric {
                    Metric::LevelEnd if edge.kind.advances_level() => None,
                    _ => edge.destination.map(|context| EntryState {
                        context,
                        entry_x: edge.destination_entry_x,
                    }),
                };
                incoming.entry(sink).or_default().push((*state, cost));
            }
        }

        let mut distance: BTreeMap<EntryState, u32> = BTreeMap::new();
        let mut queue: BinaryHeap<Reverse<(u32, Option<EntryState>)>> = BinaryHeap::new();
        queue.push(Reverse((0, None)));
        let mut settled: BTreeSet<Option<EntryState>> = BTreeSet::new();
        while let Some(Reverse((cost, state))) = queue.pop() {
            if !settled.insert(state) {
                continue;
            }
            if let Some(state) = state {
                distance.insert(state, cost);
            }
            let Some(predecessors) = incoming.get(&state) else {
                continue;
            };
            for (predecessor, edge_cost) in predecessors {
                let candidate = cost.saturating_add(*edge_cost);
                let known = distance.get(predecessor).copied();
                if known.is_none_or(|known| candidate < known) {
                    distance.insert(*predecessor, candidate);
                    queue.push(Reverse((candidate, Some(*predecessor))));
                }
            }
        }
        distance
    }
}

impl Smb1RouteMap {
    /// Price charged for leaving an area by this kind of exit.
    ///
    /// Only mid-course transitions are charged. A flagpole or an axe is the
    /// destination rather than a detour, and every route ends at the same
    /// number of them, so pricing them would shift every distance by a
    /// constant without changing a single decision.
    const fn edge_toll(&self, kind: Smb1RouteEdgeKind) -> u32 {
        match kind {
            Smb1RouteEdgeKind::ArmedAreaPointer | Smb1RouteEdgeKind::AreaAdvance => {
                self.transition_cost
            }
            Smb1RouteEdgeKind::Flagpole | Smb1RouteEdgeKind::Axe => 0,
        }
    }
}

/// Which sink a shortest-path solve is rooted at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Metric {
    /// The next flagpole or axe.
    LevelEnd,
    /// The final victory.
    GameEnd,
}

/// Build the ascending `(source_x, suffix minimum of source_x + tail)` index.
///
/// A query at world-X `x` wants `min over exits with source_x >= x of
/// (source_x - x + tail)`, which is `min(source_x + tail) - x` over the same
/// exits. Precomputing the suffix minimum turns the query into one binary
/// search, so evaluating the metric on a search frontier stays cheap.
fn suffix_index<F>(edges: &[Smb1RouteEdge], transition_cost: u32, tail: F) -> Vec<(u32, u32)>
where
    F: Fn(&Smb1RouteEdge) -> Option<u32>,
{
    let mut entries = edges
        .iter()
        .filter_map(|edge| {
            let toll = match edge.kind {
                Smb1RouteEdgeKind::ArmedAreaPointer | Smb1RouteEdgeKind::AreaAdvance => {
                    transition_cost
                }
                Smb1RouteEdgeKind::Flagpole | Smb1RouteEdgeKind::Axe => 0,
            };
            tail(edge).map(|tail| {
                (
                    edge.source_x,
                    edge.source_x.saturating_add(tail).saturating_add(toll),
                )
            })
        })
        .collect::<Vec<_>>();
    entries.sort_unstable();
    let mut best = u32::MAX;
    for entry in entries.iter_mut().rev() {
        best = best.min(entry.1);
        entry.1 = best;
    }
    entries
}

/// Evaluate one suffix index at a world-X.
///
/// Returns the distance and whether the answer had to fall back to exits the
/// player has already passed.
fn query(index: &[(u32, u32)], world_x: u32) -> (Option<u32>, bool) {
    if index.is_empty() {
        return (None, false);
    }
    let position = index.partition_point(|(source_x, _)| *source_x < world_x);
    if let Some((_, best)) = index.get(position) {
        return (Some(best.saturating_sub(world_x)), false);
    }
    // Past every exit: the last one is the only one still meaningful, and its
    // suffix minimum is its own total, so this is that exit's tail. Reporting
    // it rather than nothing keeps a flagpole slide and a maze-castle loop
    // comparable instead of unranked.
    let best = index
        .last()
        .map(|(source_x, total)| total.saturating_sub(*source_x));
    (best, true)
}

/// Cartridge access for the SMB1 level and enemy streams.
struct RomReader<'a> {
    prg: &'a [u8],
    /// CPU address of `prg[0]`: `$8000` on the cartridge, `$6000` on the disk.
    base: u16,
    enemy_high_offsets: &'a [u8],
    area_high_offsets: &'a [u8],
    enemy_low: &'a [u8],
    enemy_high: &'a [u8],
    area_low: &'a [u8],
    area_high: &'a [u8],
}

impl RomReader<'_> {
    fn read_area(&self, area_pointer: u8) -> Result<AreaData, Smb1RouteError> {
        let area_type = (area_pointer & 0x60) >> 5;
        let selector = area_pointer & 0x1f;
        let area_index = Self::dataset_index(self.area_high_offsets, area_type, selector)?;
        let enemy_index = Self::dataset_index(self.enemy_high_offsets, area_type, selector)?;
        let area_address = pointer_at(self.area_low, self.area_high, area_index);
        let enemy_address = pointer_at(self.enemy_low, self.enemy_high, enemy_index);
        let header = self.byte(area_address)?;
        let mut data = AreaData {
            area_pointer,
            area_type,
            area_style: (header & 0x38) >> 3,
            page_count: 0,
            flagpole_x: None,
            axe_x: None,
            enterable_pipes: Vec::new(),
            pointer_exits: Vec::new(),
        };
        self.read_area_objects(area_address.wrapping_add(2), &mut data)?;
        data.pointer_exits = self.read_enemy_objects(enemy_address)?;
        match_pointers_to_pipes(&mut data);
        Ok(data)
    }

    /// Walk the area object stream, tracking the page counter exactly as the
    /// ROM's own decoder does, and record the flagpole and axe positions.
    fn read_area_objects(&self, address: u16, data: &mut AreaData) -> Result<(), Smb1RouteError> {
        let mut cursor = address;
        let mut page = 0_u32;
        for _ in 0..STREAM_OBJECT_LIMIT {
            let first = self.byte(cursor)?;
            if first == 0xfd {
                return Ok(());
            }
            let second = self.byte(cursor.wrapping_add(1))?;
            if second & 0x80 != 0 {
                page = page.saturating_add(1);
            }
            let row = first & 0x0f;
            let world_x = page * SMB1_PAGE_WIDTH + u32::from((first & 0xf0) >> 4) * 16;
            if row == AREA_ROW_PAGE_LEVEL {
                if second & 0x40 == 0 {
                    page = u32::from(second & 0x1f);
                } else if second & 0x3f == AREA_OBJECT_FLAGPOLE {
                    data.flagpole_x.get_or_insert(world_x);
                } else if second & 0x3f == AREA_OBJECT_AXE {
                    data.axe_x.get_or_insert(world_x);
                }
            } else if row < AREA_ROW_TERRAIN_LIMIT
                && second & 0x70 == PIPE_OBJECT_FAMILY
                && second & PIPE_ENTERABLE_BIT != 0
            {
                // The ROM's own decoder treats a $7x object whose bit 3 is set
                // as the enterable-pipe escape; every other $7x is scenery.
                data.enterable_pipes.push(world_x);
            }
            data.page_count = data.page_count.max(page + 1);
            cursor = cursor.wrapping_add(2);
        }
        Err(Smb1RouteError(format!(
            "SMB1 area object stream at ${address:04X} exceeded {STREAM_OBJECT_LIMIT} objects"
        )))
    }

    /// Walk the enemy object stream and collect its row-`$0E` area pointers.
    fn read_enemy_objects(&self, address: u16) -> Result<Vec<ArmedPointer>, Smb1RouteError> {
        let mut cursor = address;
        let mut page = 0_u32;
        let mut exits = Vec::new();
        for _ in 0..STREAM_OBJECT_LIMIT {
            let first = self.byte(cursor)?;
            if first == 0xff {
                return Ok(exits);
            }
            let second = self.byte(cursor.wrapping_add(1))?;
            if second & 0x80 != 0 {
                page = page.saturating_add(1);
            }
            let row = first & 0x0f;
            if row == ENEMY_ROW_PAGE_CHANGE {
                page = u32::from(second & 0x3f);
                cursor = cursor.wrapping_add(2);
                continue;
            }
            if row == ENEMY_ROW_AREA_POINTER {
                let third = self.byte(cursor.wrapping_add(2))?;
                let arm_x = page * SMB1_PAGE_WIDTH + u32::from(first & 0xf0);
                exits.push(ArmedPointer {
                    arm_x,
                    transition_x: arm_x,
                    destination_key: second & 0x7f,
                    world: third >> 5,
                    entrance_page: third & 0x1f,
                });
                cursor = cursor.wrapping_add(3);
                continue;
            }
            cursor = cursor.wrapping_add(2);
        }
        Err(Smb1RouteError(format!(
            "SMB1 enemy object stream at ${address:04X} exceeded {STREAM_OBJECT_LIMIT} objects"
        )))
    }

    fn dataset_index(offsets: &[u8], area_type: u8, selector: u8) -> Result<u8, Smb1RouteError> {
        let base = offsets
            .get(usize::from(area_type))
            .copied()
            .ok_or_else(|| {
                Smb1RouteError(format!("SMB1 area type {area_type} has no data partition"))
            })?;
        let index = base
            .checked_add(selector)
            .ok_or_else(|| Smb1RouteError("SMB1 data-set index overflowed a byte".to_string()))?;
        if usize::from(index) >= SMB1_AREA_DATASET_TABLE_LEN {
            return Err(Smb1RouteError(format!(
                "SMB1 data-set index {index} is outside the pointer tables"
            )));
        }
        Ok(index)
    }

    fn byte(&self, address: u16) -> Result<u8, Smb1RouteError> {
        let offset = usize::from(address)
            .checked_sub(usize::from(self.base))
            .ok_or_else(|| {
                Smb1RouteError(format!("SMB1 stream address ${address:04X} is below PRG"))
            })?;
        self.prg.get(offset).copied().ok_or_else(|| {
            Smb1RouteError(format!("SMB1 stream address ${address:04X} is outside PRG"))
        })
    }
}

/// Place each armed pointer where the player can actually take it.
///
/// The enemy stream arms a destination when the level parser reaches the
/// arming object's column, which can be either side of the pipe that uses it,
/// so position alone does not order them. Pairing each pointer with its
/// nearest unclaimed enterable pipe reproduces every transition on SMB1's real
/// routes, including 8-4's seven-way maze. The matched position is the pipe's
/// far edge; see [`PIPE_WIDTH`].
///
/// A pointer with no such pipe is left through something this parser does not
/// recognise — a sideways pipe walked into, a vine, a door — and those are
/// always at the end of the room they leave. The arming position is not:
/// 1-1's bonus room arms its return on page 1 and is left on page 9, and
/// believing the arm would price the whole room at 272 pixels and make a
/// two-thousand-pixel detour look like a shortcut. So an unmatched pointer is
/// placed at the far end of its area, which is the honest estimate and, for a
/// walk-through room, very nearly the exact one.
fn match_pointers_to_pipes(data: &mut AreaData) {
    let far_end = data.page_count.saturating_sub(1) * SMB1_PAGE_WIDTH;
    let mut claimed = vec![false; data.enterable_pipes.len()];
    for exit in &mut data.pointer_exits {
        let best = data
            .enterable_pipes
            .iter()
            .enumerate()
            .filter(|(index, _)| !claimed[*index])
            .min_by_key(|(_, pipe)| pipe.abs_diff(exit.arm_x))
            .filter(|(_, pipe)| pipe.abs_diff(exit.arm_x) <= PIPE_MATCH_WINDOW);
        match best.map(|(index, pipe)| (index, *pipe)) {
            Some((index, pipe)) => {
                claimed[index] = true;
                exit.transition_x = pipe.saturating_add(PIPE_WIDTH);
            }
            None => exit.transition_x = far_end.max(exit.arm_x),
        }
    }
}

/// The `AreaPointer`-shaped identity of the area currently loaded.
#[must_use]
pub fn loaded_area_key(machine: &NesMachine) -> u8 {
    ((machine.peek_cpu(AREA_TYPE) & 0x03) << 5) | (machine.peek_cpu(AREA_ADDRESS_OFFSET) & 0x1f)
}

fn pointer_at(low: &[u8], high: &[u8], index: u8) -> u16 {
    let index = usize::from(index);
    let low = low.get(index).copied().unwrap_or_default();
    let high = high.get(index).copied().unwrap_or_default();
    (u16::from(high) << 8) | u16::from(low)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cartridge() -> Cartridge {
        Cartridge::from_file(rom_paths::smb1()).expect("SMB1 NROM image")
    }

    fn map() -> Smb1RouteMap {
        Smb1RouteMap::from_cartridge(&cartridge()).expect("SMB1 route map")
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_window_path_at_the_cartridge_base_reproduces_the_cartridge_map_with_smb1() {
        // `from_cartridge` now delegates to `from_memory_window` with the base
        // NROM maps its PRG at. The FDS build differs only in that base, so if
        // this equivalence ever breaks the two maps stop being comparable and
        // every cross-build claim built on them becomes unsound. Checked at the
        // zero cost the cartridge constructor defaults to and at the non-zero
        // default, because the cost feeds the suffix arithmetic.
        let cart = cartridge();
        for cost in [0, SMB1_DEFAULT_TRANSITION_COST] {
            let direct = Smb1RouteMap::from_cartridge_with_transition_cost(&cart, cost)
                .expect("cartridge route map");
            let windowed = Smb1RouteMap::from_memory_window(&cart.prg_rom, 0x8000, cost)
                .expect("windowed route map");
            assert_eq!(
                direct.report(),
                windowed.report(),
                "windowed build at $8000 must equal the cartridge build at cost {cost}"
            );
        }
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_window_based_below_its_addresses_is_rejected_with_smb1() {
        // Guards the base arithmetic: a base above the table addresses must
        // fail closed rather than wrap into a bogus offset.
        let cart = cartridge();
        let err =
            Smb1RouteMap::from_memory_window(&cart.prg_rom, 0xF000, SMB1_DEFAULT_TRANSITION_COST);
        assert!(err.is_err(), "a base above the tables must not resolve");
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn one_one_flagpole_matches_the_observed_contact_position_with_smb1() {
        let map = map();
        let node = map
            .node(Smb1AreaContext {
                world: 0,
                area_number: 0,
                area_key: 0x25,
            })
            .expect("1-1 node");
        // A verified own-core clear touches 1-1's flag at page 12, x 86.
        // The ROM object sits ten pixels further right, which is the constant
        // width of the flagpole collision box.
        assert_eq!(node.level_end_x, Some(12 * 256 + 96));
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn one_one_arms_the_shared_bonus_room_and_the_bonus_room_returns_with_smb1() {
        let map = map();
        let node = map
            .node(Smb1AreaContext {
                world: 0,
                area_number: 0,
                area_key: 0x25,
            })
            .expect("1-1 node");
        let pipe = node
            .edges
            .iter()
            .find(|edge| edge.kind == Smb1RouteEdgeKind::ArmedAreaPointer)
            .expect("1-1 arms one bonus room");
        assert_eq!(pipe.destination.map(|context| context.area_key), Some(0x42));
        let bonus = map
            .node(Smb1AreaContext {
                world: 0,
                area_number: 0,
                area_key: 0x42,
            })
            .expect("shared bonus room in world 1");
        let back = bonus
            .edges
            .iter()
            .find(|edge| edge.destination.map(|context| context.area_key) == Some(0x25))
            .expect("bonus room returns to 1-1");
        assert_eq!(back.destination_entry_x, 10 * 256);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn one_two_ends_by_pipe_into_the_shared_ending_area_with_smb1() {
        let map = map();
        // 1-2 is world 1 area 2; its exit pipe arms 1-1's data at page 11,
        // which is where every world's level-two ending flagpole lives.
        let node = map
            .node(Smb1AreaContext {
                world: 0,
                area_number: 2,
                area_key: 0x40,
            })
            .expect("1-2 underground");
        let exit = node
            .edges
            .iter()
            .find(|edge| edge.destination.map(|context| context.area_key) == Some(0x25))
            .expect("1-2 exits into the shared ending");
        assert_eq!(exit.destination_entry_x, 11 * 256);
        // Entering that ending area still advances to 1-3 on its flagpole.
        let ending = map
            .node(Smb1AreaContext {
                world: 0,
                area_number: 2,
                area_key: 0x25,
            })
            .expect("shared ending as 1-2's last area");
        let flagpole = ending
            .edges
            .iter()
            .find(|edge| edge.kind == Smb1RouteEdgeKind::Flagpole)
            .expect("shared ending has a flagpole");
        assert_eq!(
            flagpole.destination,
            Some(Smb1AreaContext {
                world: 0,
                area_number: 3,
                area_key: 0x26,
            })
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn one_two_intro_area_advances_the_area_without_ending_the_level_with_smb1() {
        let map = map();
        let node = map
            .node(Smb1AreaContext {
                world: 0,
                area_number: 1,
                area_key: 0x29,
            })
            .expect("1-2 intro");
        let exit = node.edges.first().expect("intro area has one exit");
        assert_eq!(exit.kind, Smb1RouteEdgeKind::AreaAdvance);
        assert!(!exit.kind.advances_level());
        assert_eq!(exit.destination.map(|context| context.area_key), Some(0x40));
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn eight_four_maze_prefers_the_route_a_verified_clear_takes_with_smb1() {
        let map = map();
        let context = Smb1AreaContext {
            world: 7,
            area_number: 3,
            area_key: 0x65,
        };
        let node = map.node(context).expect("8-4");
        // The ROM arms seven destinations in 8-4. A verified own-core clear
        // passes through pages 0, 7 and 12, then the underwater area, then
        // page 16. The metric must prefer that chain over the loop-backs.
        let best = node
            .edges
            .iter()
            .filter_map(|edge| {
                edge.tail_to_game_end
                    .map(|tail| (edge.source_x.saturating_add(tail), edge))
            })
            .min_by_key(|(total, _)| *total)
            .expect("8-4 has a routed exit")
            .1;
        assert_eq!(best.destination_entry_x, 7 * 256);
        let from_page_seven = map
            .distance(7, 3, 0x65, 7 * 256)
            .expect("8-4 distance at page 7");
        let from_page_zero = map.distance(7, 3, 0x65, 0).expect("8-4 distance at page 0");
        assert!(from_page_seven.x_to_game_end < from_page_zero.x_to_game_end);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_warpless_game_is_a_known_length_with_smb1() {
        // Documentation, the plan and the wiki all quote this number. Pin it
        // so a change to how a transition is placed cannot move it silently.
        let map = map();
        assert_eq!(
            map.distance(0, 0, 0x25, 0)
                .expect("1-1 start")
                .x_to_game_end,
            Some(98_352)
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn game_end_distance_decreases_along_the_warpless_route_with_smb1() {
        let map = map();
        let start = map.distance(0, 0, 0x25, 0).expect("1-1 start");
        let later = map.distance(0, 0, 0x25, 2000).expect("1-1 mid");
        let world_four = map.distance(3, 0, 0x22, 0).expect("4-1 start");
        let world_eight = map.distance(7, 0, 0x30, 0).expect("8-1 start");
        assert!(later.x_to_game_end < start.x_to_game_end);
        assert!(world_four.x_to_game_end < later.x_to_game_end);
        assert!(world_eight.x_to_game_end < world_four.x_to_game_end);
        assert!(start.x_to_game_end.expect("finite") > 0);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn level_end_distance_is_zero_at_the_flagpole_with_smb1() {
        let map = map();
        let at_flag = map.distance(0, 0, 0x25, 12 * 256 + 96).expect("at flag");
        assert_eq!(at_flag.x_to_level_end, Some(0));
        let one_page_short = map.distance(0, 0, 0x25, 12 * 256).expect("near flag");
        assert_eq!(one_page_short.x_to_level_end, Some(96));
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_bonus_room_is_priced_where_it_is_actually_left_with_smb1() {
        // 1-1's bonus room arms its return on page 1 and is left on page 9.
        // Pricing the return at the arming position made the room cost 272
        // pixels and turned a two-thousand-pixel detour into an apparent
        // shortcut — and a search steered by that walked straight into it and
        // stopped. Walking 1-1 end to end is 3,168 pixels and has to be the
        // cheaper answer.
        let map = map();
        let start = map.distance(0, 0, 0x25, 0).expect("1-1 start");
        assert_eq!(start.x_to_level_end, Some(3_168));
        let bonus = map
            .node(Smb1AreaContext {
                world: 0,
                area_number: 0,
                area_key: 0x42,
            })
            .expect("shared bonus room");
        let back = bonus
            .edges
            .iter()
            .find(|edge| edge.destination.map(|context| context.area_key) == Some(0x25))
            .expect("bonus room returns to 1-1");
        assert_eq!(back.armed_x, Some(272));
        assert!(
            back.source_x >= 2_000,
            "the bonus room is left at {}, which is not its far end",
            back.source_x
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_water_level_is_priced_end_to_end_with_smb1() {
        // 2-2 and 7-2 are swum left to right and left through something that
        // is not a vertical pipe, so they hit the same fallback as the bonus
        // room. Pricing their exit at its arming position charged 288 pixels
        // for a thirteen-page level. The level is twelve pages of travel and
        // the number has to say so.
        let map = map();
        let node = map
            .node(Smb1AreaContext {
                world: 1,
                area_number: 2,
                area_key: 0x01,
            })
            .expect("2-2 water");
        let exit = node.edges.first().expect("2-2 has an exit");
        assert_eq!(exit.armed_x, Some(288));
        assert_eq!(exit.source_x, (node.page_count - 1) * SMB1_PAGE_WIDTH);
        assert!(exit.source_x > 3_000, "2-2 exit at {}", exit.source_x);
    }

    #[test]
    #[ignore = "diagnostic; prints the buffer layout so the mapping can be derived; needs NES_SMB1_ROM"]
    fn dump_the_collision_buffer_layout() {
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new("../../tests/fixtures/smb1-scenarios/world1-into-1-3.nesreplay"),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("route");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay).expect("start");
        let frame_driver = FrameDriverConfig::after_boundary(20, 0).expect("phase");
        let mut shown = 0;
        for (frame, input) in loaded.replay.inputs[startup..startup + 3_000]
            .iter()
            .enumerate()
        {
            if crate::run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, frame_driver)
                .is_err()
            {
                break;
            }
            if machine.peek_cpu(OPER_MODE) != IN_GAME_MODE
                || machine.peek_cpu(OPER_MODE_TASK) != LEVEL_ENGINE_TASK
                || machine.peek_cpu(crate::smb1::PLAYER_STATE) != 0
                || frame < 900
                || frame % 200 != 0
            {
                continue;
            }
            let page = machine.peek_cpu(PLAYER_PAGE);
            let x = machine.peek_cpu(PLAYER_X);
            let y = machine.peek_cpu(crate::smb1::PLAYER_Y);
            println!("--- frame {frame}: page {page} x {x} y {y} ---");
            for (name, base) in [("buf1", 0x0500_u16), ("buf2", 0x05D0_u16)] {
                let cells: Vec<u8> = (0..0xD0).map(|i| machine.peek_cpu(base + i)).collect();
                let nonzero: Vec<usize> = cells
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| **c != 0)
                    .map(|(i, _)| i)
                    .collect();
                println!("{name} nonzero indices: {nonzero:?}");
            }
            shown += 1;
            if shown >= 3 {
                break;
            }
        }
    }

    #[test]
    #[ignore = "diagnostic; searches the mapping parameters against real frames; needs NES_SMB1_ROM"]
    fn calibrate_the_collision_buffer_mapping() {
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new("../../tests/fixtures/smb1-scenarios/world1-into-1-3.nesreplay"),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("route");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay).expect("start");
        let frame_driver = FrameDriverConfig::after_boundary(20, 0).expect("phase");
        let mut samples = Vec::new();
        for input in &loaded.replay.inputs[startup..startup + 4_000] {
            if crate::run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, frame_driver)
                .is_err()
            {
                break;
            }
            if machine.peek_cpu(OPER_MODE) != IN_GAME_MODE
                || machine.peek_cpu(OPER_MODE_TASK) != LEVEL_ENGINE_TASK
                || machine.peek_cpu(crate::smb1::PLAYER_STATE) != 0
            {
                continue;
            }
            let cells: Vec<u8> = (0..0x1A0).map(|i| machine.peek_cpu(0x0500 + i)).collect();
            samples.push((
                u32::from(machine.peek_cpu(PLAYER_PAGE)),
                u32::from(machine.peek_cpu(PLAYER_X)),
                u32::from(machine.peek_cpu(crate::smb1::PLAYER_Y)),
                u32::from(machine.peek_cpu(crate::smb1::PLAYER_SIZE)),
                cells,
            ));
        }
        println!("samples: {}", samples.len());
        let mut best = Vec::new();
        for height in [16_u32, 32] {
            for top in [0_u32, 16, 32] {
                for parity_flip in [false, true] {
                    for column_from_page in [false, true] {
                        let mut hits = 0;
                        for (page, x, y, _size, cells) in &samples {
                            let world_x = (page << 8) | x;
                            let feet = y + height;
                            let Some(row) = feet.checked_sub(top).map(|v| v / 16) else {
                                continue;
                            };
                            if row >= 13 {
                                continue;
                            }
                            let column = if column_from_page {
                                (world_x / 16) % 16
                            } else {
                                (x / 16) % 16
                            };
                            let odd = ((world_x / 256) % 2 == 1) != parity_flip;
                            let base = if odd { 0xD0 } else { 0 };
                            let index = base + (row * 16 + column) as usize;
                            if cells.get(index).is_some_and(|c| *c != 0) {
                                hits += 1;
                            }
                        }
                        best.push((hits, height, top, parity_flip, column_from_page));
                    }
                }
            }
        }
        best.sort_by_key(|entry| std::cmp::Reverse(entry.0));
        for (hits, height, top, flip, colpage) in best.iter().take(6) {
            println!(
                "hits {hits}/{} height {height} top {top} parity_flip {flip} column_from_page {colpage}",
                samples.len()
            );
        }
    }

    #[test]
    #[ignore = "diagnostic; measures how long a pipe transition is unmapped; needs NES_SMB1_ROM"]
    fn measure_transition_blindness() {
        let rom = std::fs::read(rom_paths::smb1()).expect("rom");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new("../../tests/fixtures/smb1-scenarios/world1-into-1-3.nesreplay"),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("route");
        let map = map();
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay).expect("start");
        let frame_driver = FrameDriverConfig::after_boundary(20, 0).expect("phase");
        let mut blind_from: Option<usize> = None;
        let mut runs = Vec::new();
        for (frame, input) in loaded.replay.inputs[startup..].iter().enumerate() {
            if crate::run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, frame_driver)
                .is_err()
            {
                break;
            }
            let mapped = machine.peek_cpu(OPER_MODE) == IN_GAME_MODE
                && machine.peek_cpu(OPER_MODE_TASK) == LEVEL_ENGINE_TASK
                && map.distance_for_machine(&machine).is_some();
            match (mapped, blind_from) {
                (false, None) => blind_from = Some(frame),
                (true, Some(start)) => {
                    runs.push((start, frame - start));
                    blind_from = None;
                }
                _ => {}
            }
        }
        runs.sort_by_key(|entry| std::cmp::Reverse(entry.1));
        println!("horizon is 16 actions x 4 frames = 64 frames");
        println!("unmapped stretches, longest first:");
        for (start, length) in runs.iter().take(10) {
            println!("  frame {start:>6}  unmapped for {length:>4} frames");
        }
        println!("total stretches: {}", runs.len());
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_player_not_yet_placed_in_a_new_area_has_no_distance_with_smb1() {
        // SMB1 writes the destination area's identity about thirty frames
        // before it places the player there. In that window the context reads
        // as the new area while page and X still read zero, and pricing it
        // answers confidently and wrongly: the player at world-X 0, the worst
        // position in the area, at exactly the moment the search is judging
        // whether the transition was worth taking. It charged 1-2's ending
        // room 3,168 px it never travelled and its underground 21 for the
        // 2,837 it did, splitting a correct total into two wrong legs.
        //
        // The tracer never saw this — it requires a context to hold still
        // first — so this has to exercise the metric directly, on the frames
        // the pathfinder samples.
        let map = map();
        let rom = std::fs::read(rom_paths::smb1()).expect("SMB1 NROM image");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new("../../tests/fixtures/smb1-scenarios/world1-into-1-3.nesreplay"),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("legal-input route through 1-2");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay)
            .expect("pristine replay start");
        let frame_driver =
            FrameDriverConfig::after_boundary(20, 0).expect("SMB1 input latch phase");
        let mut unplaced_frames = 0_usize;
        for input in &loaded.replay.inputs[startup..] {
            if crate::run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, frame_driver)
                .is_err()
            {
                break;
            }
            if machine.peek_cpu(OPER_MODE) != IN_GAME_MODE
                || machine.peek_cpu(OPER_MODE_TASK) != LEVEL_ENGINE_TASK
            {
                continue;
            }
            let world_x = (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8)
                | u32::from(machine.peek_cpu(PLAYER_X));
            if world_x != 0 {
                continue;
            }
            unplaced_frames += 1;
            // The area is already identified here, so without the guard the
            // metric answers — and answers with the far end of the course.
            assert_eq!(
                map.distance_for_machine(&machine),
                None,
                "a player who has not been placed yet must have no distance"
            );
        }
        assert!(
            unplaced_frames > 0,
            "this route crosses a pipe, so it must pass through the window this guards"
        );
    }

    use super::{block_at, BLOCK_SIZE_PX};

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn unbuffered_ground_is_unknown_rather_than_absent_with_smb1() {
        // The distinction the pit test depends on. A position outside the two
        // pages SMB1 holds cannot be answered, and answering "no ground" there
        // would read every far-off position as a pit and condemn every branch
        // heading toward one.
        let machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 NROM image");
        // Far beyond the two pages the game buffers, on a machine that has not
        // even been driven into a level.
        assert_eq!(ground_below(&machine, 0x9000, 400, 64), None);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_collision_buffer_says_solid_under_the_player_and_empty_at_his_head_with_smb1() {
        // The pit test this is meant to serve is only as good as the mapping
        // from a world position to a cell, and that mapping is the sort of
        // thing that looks right and is off by a row. So it is checked against
        // the running game: wherever the player is standing, the cell under
        // his feet must be solid and the cell at his head must not be, on
        // every grounded frame of a real route. One wrong shift fails this
        // immediately rather than quietly mispricing every jump later.
        let rom = std::fs::read(rom_paths::smb1()).expect("SMB1 NROM image");
        let loaded = crate::movie::load_movie_file(
            std::path::Path::new("../../tests/fixtures/smb1-scenarios/world1-into-1-3.nesreplay"),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("legal-input route this search produced");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay)
            .expect("pristine replay start");
        let frame_driver =
            FrameDriverConfig::after_boundary(20, 0).expect("SMB1 input latch phase");
        let mut grounded = 0_usize;
        let mut solid_below = 0_usize;
        let mut clear_at_head = 0_usize;
        for input in &loaded.replay.inputs[startup..startup + 4_000] {
            if crate::run_frame_with_phase_unobserved(&mut machine, *input, 2_000_000, frame_driver)
                .is_err()
            {
                break;
            }
            if machine.peek_cpu(OPER_MODE) != IN_GAME_MODE
                || machine.peek_cpu(OPER_MODE_TASK) != LEVEL_ENGINE_TASK
                || machine.peek_cpu(crate::smb1::PLAYER_STATE) != 0
            {
                continue;
            }
            let world_x = (u32::from(machine.peek_cpu(PLAYER_PAGE)) << 8)
                | u32::from(machine.peek_cpu(PLAYER_X));
            let feet = u32::from(machine.peek_cpu(crate::smb1::PLAYER_Y));
            grounded += 1;
            if block_at(&machine, world_x, feet).is_some_and(|block| block != 0) {
                solid_below += 1;
            }
            if block_at(&machine, world_x, feet.saturating_sub(BLOCK_SIZE_PX)) == Some(0) {
                clear_at_head += 1;
            }
        }
        assert!(grounded > 500, "route should spend time on the ground");
        // Not every grounded frame qualifies — the player can be on an enemy,
        // on a moving platform the buffer does not hold, or straddling a
        // boundary — so this asserts a strong majority rather than perfection.
        assert!(
            solid_below * 10 >= grounded * 8,
            "expected ground under the player on most grounded frames, got {solid_below}/{grounded}"
        );
        assert!(
            clear_at_head * 10 >= grounded * 8,
            "expected clear space at the player's head, got {clear_at_head}/{grounded}"
        );
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM, NES_SMB1_REPLAY"]
    fn a_verified_clear_walks_the_map_downhill_with_smb1() {
        // The map is checked against a run this repository did not produce:
        // a legal-input clear of the whole game. Replaying its opening through
        // the map has to reproduce 1-1, the shared bonus room, 1-2's intro and
        // 1-2's underground in that order, with the distance falling at every
        // one. Only the opening is replayed here so the suite stays fast; the
        // whole-run check is `smb1-route-map --trace`.
        let map = map();
        let rom = std::fs::read(rom_paths::smb1()).expect("SMB1 NROM image");
        let loaded = crate::movie::load_movie_file(
            &rom_paths::smb1_replay(),
            &rom,
            nes_core::LegalityMode::PHYSICAL_CONTROLLER,
        )
        .expect("legal-input baseline clear");
        let mut machine = NesMachine::from_file(rom_paths::smb1()).expect("SMB1 machine");
        let startup = crate::prepare_replay_start(&mut machine, &loaded.replay)
            .expect("pristine replay start");
        let frame_driver =
            FrameDriverConfig::after_boundary(20, 0).expect("SMB1 input latch phase");
        let report = map.trace_inputs(
            &mut machine,
            &loaded.replay.inputs[startup..startup + 2_600],
            2_000_000,
            frame_driver,
        );
        let contexts = report
            .samples
            .iter()
            .map(|sample| sample.context.to_string())
            .collect::<Vec<_>>();
        assert_eq!(
            contexts,
            vec!["w1/a0/$25", "w1/a0/$42", "w1/a1/$29", "w1/a2/$40"]
        );
        assert!(report.unmapped_contexts.is_empty());
        assert!(report.monotonic, "distance rose along a verified clear");
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn the_metric_is_continuous_across_a_transition_with_smb1() {
        // A search follows this gradient, so the distance measured standing at
        // a pipe must equal the distance measured one frame after the pipe has
        // been taken. Any gap is a free gain or a free loss the search will
        // chase. This is why the transition price defaults to zero.
        let map = map();
        let node = map
            .node(Smb1AreaContext {
                world: 0,
                area_number: 2,
                area_key: 0x40,
            })
            .expect("1-2 underground");
        let exit = node
            .edges
            .iter()
            .find(|edge| edge.destination.map(|context| context.area_key) == Some(0x25))
            .expect("1-2 exit pipe");
        let before = map
            .distance(0, 2, 0x40, exit.source_x)
            .expect("standing at the exit pipe")
            .x_to_game_end
            .expect("routed");
        let after = map
            .distance(0, 2, 0x25, exit.destination_entry_x)
            .expect("just through the exit pipe")
            .x_to_game_end
            .expect("routed");
        assert_eq!(before, after);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn a_priced_transition_is_not_continuous_with_smb1() {
        // The counterpart to the check above, kept so the reason the default
        // is zero cannot be quietly forgotten. With a price, crossing the same
        // pipe drops the distance by exactly that price.
        let priced = Smb1RouteMap::from_cartridge_with_transition_cost(&cartridge(), 1_024)
            .expect("priced route map");
        let node = priced
            .node(Smb1AreaContext {
                world: 0,
                area_number: 2,
                area_key: 0x40,
            })
            .expect("1-2 underground");
        let exit = node
            .edges
            .iter()
            .find(|edge| edge.destination.map(|context| context.area_key) == Some(0x25))
            .expect("1-2 exit pipe");
        let before = priced
            .distance(0, 2, 0x40, exit.source_x)
            .expect("at the pipe")
            .x_to_game_end
            .expect("routed");
        let after = priced
            .distance(0, 2, 0x25, exit.destination_entry_x)
            .expect("through the pipe")
            .x_to_game_end
            .expect("routed");
        assert_eq!(before - after, 1_024);
    }

    #[test]
    #[ignore = "needs NES_SMB1_ROM"]
    fn every_context_with_an_exit_can_reach_the_final_axe_with_smb1() {
        let map = map();
        let mut dead_ends = Vec::new();
        for node in map.nodes() {
            let distance = map
                .distance(
                    node.context.world,
                    node.context.area_number,
                    node.area_pointer,
                    0,
                )
                .expect("reachable node has a distance");
            if node.edges.is_empty() {
                dead_ends.push(node.context.to_string());
                continue;
            }
            assert!(
                distance.x_to_game_end.is_some(),
                "context {} has exits but cannot reach the final axe",
                node.context
            );
        }
        // World 4's vine bonus area is the one area SMB1 leaves through engine
        // state rather than level data: walking off its right edge returns the
        // player through `AltEntranceControl`, which this ROM-derived map does
        // not model. It is reachable from both 4-1 and 4-2, so it appears once
        // per context. Anything else with no exit would be a parsing defect.
        assert_eq!(
            dead_ends,
            vec!["w4/a0/$2f".to_string(), "w4/a2/$2f".to_string()]
        );
    }
}
